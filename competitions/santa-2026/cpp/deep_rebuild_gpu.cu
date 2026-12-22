// Santa 2026 — Dual CPU/CUDA Deep Rebuild Annealing Engine (Track A)
// Compiles cleanly on both:
//   CPU (macOS/Linux): g++ -O3 -std=c++17 -march=native -x c++ cpp/deep_rebuild_gpu.cu -o bin/deep_rebuild_cpu
//   GPU (Kaggle T4):   nvcc -O3 -arch=sm_75 -std=c++17 cpp/deep_rebuild_gpu.cu -o deep_rebuild_gpu
//
// Core moves on value-set state (with Thm5 64-way bit-parallel knockout & 48-reg guide scheduler):
//   1. Depth-2 Lateral Rebuild (2,2)/(1,2) Split via 4-hash Bloom Filter Oracle (512MB on GPU, 64MB on CPU)
//      Finds X = d1 o d2 where d1, d2 are up to 2 ops from surviving set K (<= 4 new values).
//   2. Cost-Neutral Horner-3 Cascade: X = r0 +- A * (r1 +- B * C), accepting |new| <= |removed|
//      followed immediately by full Thm5 knockout to drop unrelated helpers.
//   3. Value-set Swap / Cone-Cut / Near-Miss / Plateau + Slack Annealing to drift across basins.
//
// I/O protocol (stdin -> stdout, identical to vwalk/genesis):
//   stdin:  <id> <limit> <nstart> <s0..> <nt> <t0..> <nprog> \n <op a b d>\n ...
//   stdout: <nprog> \n <op a b d>\n ...

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __host__ __device__
#else
#define HD
#endif

typedef unsigned long long u64;
typedef uint32_t u32;
typedef __uint128_t u128;

static const int NR = 48;
static u64 LIMIT = 0;

// -------------------- Arithmetic helpers --------------------
HD static inline bool applyOp(char op, u64 a, u64 b, u64 limit, u64 &out) {
    switch (op) {
        case '+': {
            u64 s = a + b;
            if (s < a || s > limit) return false;
            out = s;
            return true;
        }
        case '-':
            if (a <= b) return false;
            out = a - b;
            return true;
        case '*': {
            u128 p = (u128)a * b;
            if (p > limit) return false;
            out = (u64)p;
            return true;
        }
        case '/':
            if (b == 0 || a % b != 0) return false;
            out = a / b;
            return true;
    }
    return false;
}

struct Inv { u64 y; char op; bool xFirst; };
HD static inline int invOps(u64 t, u64 x, u64 limit, Inv *o) {
    int n = 0;
    if (t > x) o[n++] = {t - x, '+', true};
    if (x > t) o[n++] = {x - t, '-', true};
    if (t + x > t && t + x <= limit) o[n++] = {t + x, '-', false};
    if (x > 1 && t % x == 0) o[n++] = {t / x, '*', true};
    if (t > 0 && x % t == 0 && x / t > 1) o[n++] = {x / t, '/', true};
    if (x > 1) {
        u128 p = (u128)t * x;
        if (p <= limit) o[n++] = {(u64)p, '/', false};
    }
    return n;
}

// 4-hash Bloom filter mixing functions (splitmix64-derived)
HD static inline u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

HD static inline void bloomHashes(u64 v, u64 mask, u64 &h1, u64 &h2, u64 &h3, u64 &h4) {
    u64 a = mix64(v);
    u64 b = mix64(v ^ 0x517cc1b727220a95ULL);
    h1 = a & mask;
    h2 = (a >> 32) & mask;
    h3 = b & mask;
    h4 = (b >> 32) & mask;
}

// -------------------- GPU Bloom Oracle (CUDA) --------------------
struct HitPair {
    u64 d1;
    u64 d2;
    u32 u1_idx;   // index into S1 (or 0xFFFFFFFF if directly from K)
    u32 k1_idx;   // index into K  (or 0xFFFFFFFF if d1 directly in S1)
    u32 kind;     // 0: d1 in S1 & d2 in D2(S1 o K), 1: d1 in D2(S1 o K) & d2 in D2(S1 o K)
};

#ifdef __CUDACC__
static const u64 BLOOM_BITS = 1ULL << 32;            // 512 MB = 2^32 bits
static const u64 BLOOM_MASK = BLOOM_BITS - 1ULL;
static const size_t BLOOM_WORDS = (size_t)(BLOOM_BITS / 32ULL);
static const int MAX_GPU_HITS = 2048;

__device__ static inline void bloomSetGPU(u32 *bloom, u64 v) {
    u64 h1, h2, h3, h4;
    bloomHashes(v, BLOOM_MASK, h1, h2, h3, h4);
    atomicOr(&bloom[h1 >> 5], 1u << (h1 & 31));
    atomicOr(&bloom[h2 >> 5], 1u << (h2 & 31));
    atomicOr(&bloom[h3 >> 5], 1u << (h3 & 31));
    atomicOr(&bloom[h4 >> 5], 1u << (h4 & 31));
}

__device__ static inline bool bloomHasGPU(const u32 *bloom, u64 v) {
    u64 h1, h2, h3, h4;
    bloomHashes(v, BLOOM_MASK, h1, h2, h3, h4);
    if (!(bloom[h1 >> 5] & (1u << (h1 & 31)))) return false;
    if (!(bloom[h2 >> 5] & (1u << (h2 & 31)))) return false;
    if (!(bloom[h3 >> 5] & (1u << (h3 & 31)))) return false;
    if (!(bloom[h4 >> 5] & (1u << (h4 & 31)))) return false;
    return true;
}

// Insert all S1 x K results into 512MB Bloom filter
__global__ void kBuildBloomD2(const u64 *s1, int ns1, const u64 *K, int nK, u64 limit, u32 *bloom) {
    u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)ns1 * (u64)nK;
    if (tid >= total) return;
    int i = (int)(tid / (u64)nK);
    int j = (int)(tid % (u64)nK);
    u64 a = s1[i], b = K[j], o;
    if (applyOp('+', a, b, limit, o)) bloomSetGPU(bloom, o);
    if (a != b) bloomSetGPU(bloom, a > b ? a - b : b - a);
    if (applyOp('*', a, b, limit, o)) bloomSetGPU(bloom, o);
    if (applyOp('/', a, b, limit, o)) bloomSetGPU(bloom, o);
    if (applyOp('/', b, a, limit, o)) bloomSetGPU(bloom, o);
}

// Query (1,2): X = d1 o d2 where d1 in S1, d2 in D2 (<= 3 new values: d1, u2, d2)
__global__ void kQuerySplit12(u64 X, const u64 *s1, int ns1, u64 limit,
                              const u32 *bloom, HitPair *hits, int *hitCount) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ns1) return;
    u64 d1 = s1[i];
    if (d1 == X) return;
    Inv iv[6];
    int n = invOps(X, d1, limit, iv);
    for (int q = 0; q < n; q++) {
        u64 d2 = iv[q].y;
        if (d2 == 0 || d2 == X || d2 == d1) continue;
        if (bloomHasGPU(bloom, d2)) {
            int pos = atomicAdd(hitCount, 1);
            if (pos < MAX_GPU_HITS) {
                hits[pos] = {d1, d2, (u32)i, 0xFFFFFFFFu, 0u};
            }
        }
    }
}

// Query (2,2): X = d1 o d2 where d1 = s1[i] op K[j] (in D2), d2 in D2 (<= 4 new values)
__global__ void kQuerySplit22(u64 X, const u64 *s1, int ns1, const u64 *K, int nK, u64 limit,
                              const u32 *bloom, HitPair *hits, int *hitCount, int stride, int offset) {
    u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 idx = tid * (u64)stride + (u64)offset;
    u64 total = (u64)ns1 * (u64)nK;
    if (idx >= total || *hitCount >= MAX_GPU_HITS) return;
    int i = (int)(idx / (u64)nK);
    int j = (int)(idx % (u64)nK);
    u64 a = s1[i], b = K[j];
    u64 cands[5];
    int nc = 0;
    u64 o;
    if (applyOp('+', a, b, limit, o)) cands[nc++] = o;
    if (a != b) cands[nc++] = (a > b ? a - b : b - a);
    if (applyOp('*', a, b, limit, o)) cands[nc++] = o;
    if (applyOp('/', a, b, limit, o)) cands[nc++] = o;
    if (applyOp('/', b, a, limit, o)) cands[nc++] = o;

    Inv iv[6];
    for (int c = 0; c < nc; c++) {
        u64 d1 = cands[c];
        if (d1 == X) continue;
        int n = invOps(X, d1, limit, iv);
        for (int q = 0; q < n; q++) {
            u64 d2 = iv[q].y;
            if (d2 == 0 || d2 == X || d2 == d1) continue;
            if (bloomHasGPU(bloom, d2)) {
                int pos = atomicAdd(hitCount, 1);
                if (pos < MAX_GPU_HITS) {
                    hits[pos] = {d1, d2, (u32)i, (u32)j, 1u};
                }
            }
        }
    }
}

struct GpuCtx {
    u32 *d_bloom = nullptr;
    u64 *d_s1 = nullptr;
    u64 *d_K = nullptr;
    HitPair *d_hits = nullptr;
    int *d_hitCount = nullptr;
    size_t cap_s1 = 0, cap_K = 0;
    bool ok = false;

    void init() {
        int devCount = 0;
        if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount <= 0) return;
        if (cudaMalloc(&d_bloom, BLOOM_WORDS * sizeof(u32)) != cudaSuccess) return;
        if (cudaMalloc(&d_hits, MAX_GPU_HITS * sizeof(HitPair)) != cudaSuccess) return;
        if (cudaMalloc(&d_hitCount, sizeof(int)) != cudaSuccess) return;
        ok = true;
    }
    void ensure(size_t ns1, size_t nK) {
        if (ns1 > cap_s1) {
            if (d_s1) cudaFree(d_s1);
            cap_s1 = std::max(ns1, (size_t)65536);
            cudaMalloc(&d_s1, cap_s1 * sizeof(u64));
        }
        if (nK > cap_K) {
            if (d_K) cudaFree(d_K);
            cap_K = std::max(nK, (size_t)512);
            cudaMalloc(&d_K, cap_K * sizeof(u64));
        }
    }
    void release() {
        if (d_bloom) cudaFree(d_bloom);
        if (d_s1) cudaFree(d_s1);
        if (d_K) cudaFree(d_K);
        if (d_hits) cudaFree(d_hits);
        if (d_hitCount) cudaFree(d_hitCount);
        ok = false;
    }
};
static GpuCtx GPU;
#else
// CPU fallback Bloom filter (64 MB = 2^29 bits)
static const u64 BLOOM_BITS_CPU = 1ULL << 29;
static const u64 BLOOM_MASK_CPU = BLOOM_BITS_CPU - 1ULL;
static std::vector<u32> CPU_BLOOM;
static inline void bloomSetCPU(u64 v) {
    u64 h1, h2, h3, h4;
    bloomHashes(v, BLOOM_MASK_CPU, h1, h2, h3, h4);
    CPU_BLOOM[h1 >> 5] |= 1u << (h1 & 31);
    CPU_BLOOM[h2 >> 5] |= 1u << (h2 & 31);
    CPU_BLOOM[h3 >> 5] |= 1u << (h3 & 31);
    CPU_BLOOM[h4 >> 5] |= 1u << (h4 & 31);
}
static inline bool bloomHasCPU(u64 v) {
    u64 h1, h2, h3, h4;
    bloomHashes(v, BLOOM_MASK_CPU, h1, h2, h3, h4);
    if (!(CPU_BLOOM[h1 >> 5] & (1u << (h1 & 31)))) return false;
    if (!(CPU_BLOOM[h2 >> 5] & (1u << (h2 & 31)))) return false;
    if (!(CPU_BLOOM[h3 >> 5] & (1u << (h3 & 31)))) return false;
    if (!(CPU_BLOOM[h4 >> 5] & (1u << (h4 & 31)))) return false;
    return true;
}
#endif

// -------------------- Value-Set State & Journal --------------------
static std::mt19937_64 rng(1);
static std::vector<u64> STARTS, TARGETS;
static std::unordered_set<u64> TSET;

struct Der { char op; int a, b; };
struct Node {
    u64 v;
    bool start, target, alive;
    std::vector<Der> ders;
};

struct Set {
    std::vector<Node> N;
    std::unordered_map<u64, int> idx;
    int ns = 0, nalive = 0;
    int find(u64 v) const {
        auto it = idx.find(v);
        return (it == idx.end() || !N[it->second].alive) ? -1 : it->second;
    }
};

struct JE { int kind, i, sz; std::vector<Der> saved; };
static std::vector<JE> JRN;
static bool JON = false;
static int JNALIVE = 0;
static void jBegin(const Set &S) { JRN.clear(); JON = true; JNALIVE = S.nalive; }
static void jUndo(Set &S) {
    for (size_t k = JRN.size(); k-- > 0;) {
        JE &e = JRN[k];
        if (e.kind == 0) S.N[e.i].alive = (e.sz != 0);
        else if (e.kind == 1) S.N[e.i].ders.resize(e.sz);
        else S.N[e.i].ders.swap(e.saved);
    }
    S.nalive = JNALIVE;
    JRN.clear();
    JON = false;
}
static void jCommit() { JRN.clear(); JON = false; }

static void deriveAll(Set &S, int i) {
    auto &nd = S.N[i];
    if (nd.start) return;
    if (JON) { JRN.push_back({2, i, 0, {}}); JRN.back().saved.swap(nd.ders); }
    else nd.ders.clear();
    Inv iv[6];
    for (size_t a = 0; a < S.N.size(); a++) {
        if (!S.N[a].alive || (int)a == i) continue;
        int n = invOps(nd.v, S.N[a].v, LIMIT, iv);
        for (int q = 0; q < n; q++) {
            int b = S.find(iv[q].y);
            if (b < 0 || b == i) continue;
            Der d{iv[q].op, iv[q].xFirst ? (int)a : b, iv[q].xFirst ? b : (int)a};
            if ((d.op == '+' || d.op == '*') && d.a > d.b) continue;
            nd.ders.push_back(d);
        }
        u64 o;
        if (applyOp('+', S.N[a].v, S.N[a].v, LIMIT, o) && o == nd.v) nd.ders.push_back({'+', (int)a, (int)a});
        if (applyOp('*', S.N[a].v, S.N[a].v, LIMIT, o) && o == nd.v) nd.ders.push_back({'*', (int)a, (int)a});
    }
    std::sort(nd.ders.begin(), nd.ders.end(), [](const Der &x, const Der &y) {
        return x.op != y.op ? x.op < y.op : x.a != y.a ? x.a < y.a : x.b < y.b;
    });
    nd.ders.erase(std::unique(nd.ders.begin(), nd.ders.end(), [](const Der &x, const Der &y) {
        return x.op == y.op && x.a == y.a && x.b == y.b;
    }), nd.ders.end());
}

static int addVal(Set &S, u64 z) {
    int i;
    auto it = S.idx.find(z);
    if (it != S.idx.end()) {
        i = it->second;
        if (S.N[i].alive) return i;
        S.N[i].alive = true;
    } else {
        i = (int)S.N.size();
        S.N.push_back({z, false, TSET.count(z) > 0, true, {}});
        S.idx.emplace(z, i);
    }
    if (JON) JRN.push_back({0, i, 0, {}});
    S.nalive++;
    deriveAll(S, i);
    Inv iv[6];
    for (size_t y = 0; y < S.N.size(); y++) {
        auto &ny = S.N[y];
        if (!ny.alive || ny.start || (int)y == i) continue;
        size_t osz = ny.ders.size();
        int n = invOps(ny.v, z, LIMIT, iv);
        for (int q = 0; q < n; q++) {
            int w = S.find(iv[q].y);
            if (w < 0 || w == (int)y) continue;
            Der d{iv[q].op, iv[q].xFirst ? i : w, iv[q].xFirst ? w : i};
            if ((d.op == '+' || d.op == '*') && d.a > d.b) std::swap(d.a, d.b);
            ny.ders.push_back(d);
        }
        u64 o;
        if (applyOp('+', z, z, LIMIT, o) && o == ny.v) ny.ders.push_back({'+', i, i});
        if (applyOp('*', z, z, LIMIT, o) && o == ny.v) ny.ders.push_back({'*', i, i});
        if (JON && ny.ders.size() != osz) JRN.push_back({1, (int)y, (int)osz, {}});
    }
    return i;
}

static void killVal(Set &S, int i) {
    if (S.N[i].alive && !S.N[i].start) {
        if (JON) JRN.push_back({0, i, 1, {}});
        S.N[i].alive = false;
        S.nalive--;
    }
}

// -------------------- Horn Closure & Thm5 Bit-Parallel Knockout --------------------
static std::vector<int> ORD, PEND;
static std::vector<char> GEN;

static bool closure(const Set &S, int excl = -1, bool needAllTargets = true) {
    size_t n = S.N.size();
    GEN.assign(n, 0);
    ORD.clear();
    PEND.clear();
    for (size_t i = 0; i < n; i++) {
        if (!S.N[i].alive || (int)i == excl) continue;
        if (S.N[i].start) { GEN[i] = 1; ORD.push_back((int)i); }
        else PEND.push_back((int)i);
    }
    bool ch = true;
    while (ch && !PEND.empty()) {
        ch = false;
        size_t w = 0;
        for (size_t k = 0; k < PEND.size(); k++) {
            int i = PEND[k];
            bool ok = false;
            for (auto &d : S.N[i].ders) {
                if (GEN[d.a] && GEN[d.b] && d.a != excl && d.b != excl && S.N[d.a].alive && S.N[d.b].alive) {
                    ok = true;
                    break;
                }
            }
            if (ok) { GEN[i] = 1; ORD.push_back(i); ch = true; }
            else PEND[w++] = i;
        }
        PEND.resize(w);
    }
    if (!needAllTargets) return true;
    for (u64 t : TARGETS) {
        auto it = S.idx.find(t);
        if (it == S.idx.end() || !GEN[it->second]) return false;
    }
    return true;
}

static void pruneUngen(Set &S) {
    for (size_t i = S.ns; i < S.N.size(); i++) if (S.N[i].alive && !S.N[i].start && !GEN[i]) killVal(S, (int)i);
}

static std::vector<u64> GM, SELF;
static u64 batchRemovable(const Set &S, const int *cand, int k) {
    size_t n = S.N.size();
    GM.assign(n, 0);
    SELF.assign(n, 0);
    u64 all = (k == 64) ? ~0ULL : ((1ULL << k) - 1ULL);
    for (int j = 0; j < k; j++) SELF[cand[j]] |= (1ULL << j);
    for (size_t i = 0; i < n; i++) if (S.N[i].alive && S.N[i].start) GM[i] = all;
    bool ch = true;
    while (ch) {
        ch = false;
        for (size_t q = 0; q < ORD.size(); q++) {
            int i = ORD[q];
            if (S.N[i].start) continue;
            u64 m = 0;
            for (auto &d : S.N[i].ders) {
                m |= GM[d.a] & GM[d.b];
                if (m == all) break;
            }
            m &= ~SELF[i];
            if (m != GM[i]) { GM[i] = m; ch = true; }
        }
    }
    u64 r = all;
    for (u64 t : TARGETS) r &= GM[S.idx.at(t)];
    return r;
}

static void knockout(Set &S, const std::vector<int> &protect = {}) {
    std::vector<int> c, rem;
    while (true) {
        if (!closure(S, -1)) return;
        pruneUngen(S);
        c.clear(); rem.clear();
        for (size_t i = S.ns; i < S.N.size(); i++) {
            if (S.N[i].alive && !S.N[i].target) {
                if (!protect.empty() && std::find(protect.begin(), protect.end(), (int)i) != protect.end()) continue;
                c.push_back((int)i);
            }
        }
        for (size_t o = 0; o < c.size(); o += 64) {
            int k = (int)std::min<size_t>(64, c.size() - o);
            u64 m = batchRemovable(S, c.data() + o, k);
            while (m) {
                int j = __builtin_ctzll(m);
                m &= m - 1;
                rem.push_back(c[o + j]);
            }
        }
        if (rem.empty()) return;
        killVal(S, rem[rng() % rem.size()]);
    }
}

// -------------------- 48-Register Guide Scheduler & Exact Replay Verifier --------------------
struct Prog {
    std::vector<std::array<int, 4>> p;
    std::vector<char> ops;
};

static bool verifyProg(const Prog &pr) {
    u64 R[NR];
    bool has[NR] = {false};
    std::unordered_set<u64> seen;
    for (size_t i = 0; i < STARTS.size(); i++) {
        R[i] = STARTS[i];
        has[i] = true;
        seen.insert(STARTS[i]);
    }
    for (size_t k = 0; k < pr.p.size(); k++) {
        int a = pr.p[k][1], b = pr.p[k][2], d = pr.p[k][3];
        if (a < 0 || a >= NR || b < 0 || b >= NR || d < 0 || d >= NR) return false;
        if (!has[a] || !has[b]) return false;
        u64 o;
        if (!applyOp(pr.ops[k], R[a], R[b], LIMIT, o)) return false;
        R[d] = o;
        has[d] = true;
        seen.insert(o);
    }
    for (u64 t : TARGETS) if (!seen.count(t)) return false;
    return true;
}

static std::unordered_map<u64, int> GUIDE_POS;

static bool scheduleSet(const Set &S, int tries, Prog &out) {
    if (!closure(S, -1)) return false;
    size_t n = S.N.size();
    std::vector<int> pos(n, -1);
    for (size_t k = 0; k < ORD.size(); k++) pos[ORD[k]] = (int)k;

    for (int t = 0; t < std::max(1, tries); t++) {
        std::vector<Der> ch(n, Der{0, -1, -1});
        std::vector<char> need(n, 0);
        std::vector<int> st;
        for (u64 tv : TARGETS) {
            int i = S.idx.at(tv);
            if (!need[i]) { need[i] = 1; st.push_back(i); }
        }
        bool okDer = true;
        while (!st.empty()) {
            int i = st.back(); st.pop_back();
            if (S.N[i].start) continue;
            std::vector<const Der *> ok;
            for (auto &d : S.N[i].ders) {
                if (S.N[d.a].alive && S.N[d.b].alive && pos[d.a] >= 0 && pos[d.b] >= 0 && pos[d.a] < pos[i] && pos[d.b] < pos[i])
                    ok.push_back(&d);
            }
            if (ok.empty()) { okDer = false; break; }
            const Der *best = nullptr;
            int bs = 1 << 30;
            for (auto *d : ok) {
                int sc = ((!need[d->a]) + (!need[d->b])) * 16;
                if (t == 0) {
                    auto ia = GUIDE_POS.find(S.N[d->a].v), ib = GUIDE_POS.find(S.N[d->b].v);
                    sc += (ia == GUIDE_POS.end() ? 8 : 0) + (ib == GUIDE_POS.end() ? 8 : 0);
                } else {
                    sc += (int)(rng() % 16);
                }
                if (sc < bs) { bs = sc; best = d; }
            }
            ch[i] = *best;
            for (int u : {best->a, best->b}) if (!need[u]) { need[u] = 1; st.push_back(u); }
        }
        if (!okDer) continue;

        std::vector<std::vector<int>> usersOf(n);
        std::vector<int> pend(n, 0), remUses(n, 0), reg(n, -1);
        int total = 0;
        for (size_t i = S.ns; i < n; i++) if (need[i]) {
            total++;
            usersOf[ch[i].a].push_back((int)i);
            if (ch[i].b != ch[i].a) usersOf[ch[i].b].push_back((int)i);
        }
        for (size_t i = 0; i < n; i++) remUses[i] = (int)usersOf[i].size();

        int fr[NR], nf = 0;
        bool used[NR] = {false};
        for (int i = 0; i < S.ns; i++) { reg[i] = i; used[i] = true; }
        for (int r = NR - 1; r >= 0; r--) if (!used[r]) fr[nf++] = r;
        for (int i = 0; i < S.ns; i++) if (remUses[i] == 0) fr[nf++] = reg[i];

        std::vector<int> ready;
        for (size_t i = S.ns; i < n; i++) if (need[i]) {
            int a = ch[i].a, b = ch[i].b;
            pend[i] = (!S.N[a].start) + (b != a && !S.N[b].start);
            if (!pend[i]) ready.push_back((int)i);
        }
        out.p.clear(); out.ops.clear();
        bool ok = true;
        bool useGuide = (t == 0 && !GUIDE_POS.empty());

        for (int s = 0; s < total; s++) {
            if (ready.empty()) { ok = false; break; }
            int bi = -1, bs = 1 << 30;
            for (size_t k = 0; k < ready.size(); k++) {
                int i = ready[k];
                int a = ch[i].a, b = ch[i].b;
                int freed = (remUses[a] == 1) + (b != a && remUses[b] == 1);
                // guard: skip candidates that need a register when none is available and none is freed
                if (nf + freed == 0) continue;
                int grow = (usersOf[i].empty() ? 0 : 1) - freed;
                int sc;
                if (useGuide) {
                    auto it = GUIDE_POS.find(S.N[i].v);
                    int gp = (it != GUIDE_POS.end()) ? it->second : 10000;
                    sc = (nf <= 3 ? grow * 50000 : 0) + gp;
                } else {
                    sc = grow * 8 + (t > 1 ? (int)(rng() % 8) : 0);
                }
                if (sc < bs) { bs = sc; bi = (int)k; }
            }
            if (bi < 0) { ok = false; break; }
            int i = ready[bi];
            ready[bi] = ready.back();
            ready.pop_back();
            int a = ch[i].a, b = ch[i].b, ra = reg[a], rb = reg[b];
            if (--remUses[a] == 0) fr[nf++] = ra;
            if (b != a && --remUses[b] == 0) fr[nf++] = rb;
            if (nf == 0) { ok = false; break; }
            int d = fr[--nf];
            reg[i] = d;
            out.p.push_back({0, ra, rb, d});
            out.ops.push_back(ch[i].op);
            if (usersOf[i].empty()) fr[nf++] = d;
            for (int u : usersOf[i]) if (--pend[u] == 0) ready.push_back(u);
        }
        if (ok && verifyProg(out)) return true;
    }
    return false;
}

// -------------------- Fast Open-Addressing Hash Set for S1 --------------------
struct U64Set {
    std::vector<u64> tab;
    size_t mask = 0, cnt = 0;
    void reset(size_t need) {
        size_t cap = 16;
        while (cap < need * 2) cap <<= 1;
        tab.assign(cap, 0);
        mask = cap - 1;
        cnt = 0;
    }
    inline bool insert(u64 v) {
        if (!v || cnt * 4 >= mask * 3) return false;
        size_t h = (size_t)mix64(v) & mask;
        while (tab[h]) {
            if (tab[h] == v) return false;
            h = (h + 1) & mask;
        }
        tab[h] = v;
        cnt++;
        return true;
    }
    inline bool has(u64 v) const {
        if (!v) return false;
        size_t h = (size_t)mix64(v) & mask;
        while (tab[h]) {
            if (tab[h] == v) return true;
            h = (h + 1) & mask;
        }
        return false;
    }
};

// Build S1(K): all 1-op values from K not already in K
static void buildS1(const std::vector<u64> &K, const U64Set &Kset,
                    std::vector<u64> &S1, U64Set &S1set, size_t maxS1 = 65536) {
    S1.clear();
    size_t est = std::min(maxS1, 3 * K.size() * K.size() + 64);
    S1set.reset(est);
    auto push = [&](u64 v) {
        if (v == 0 || Kset.has(v)) return;
        if (S1.size() >= maxS1) return;
        if (S1set.insert(v)) S1.push_back(v);
    };
    for (size_t i = 0; i < K.size(); i++) {
        u64 a = K[i], o;
        for (size_t j = i; j < K.size(); j++) {
            u64 b = K[j];
            if (applyOp('+', a, b, LIMIT, o)) push(o);
            if (a != b) push(a > b ? a - b : b - a);
            if (applyOp('*', a, b, LIMIT, o)) push(o);
            if (applyOp('/', a, b, LIMIT, o)) push(o);
            if (applyOp('/', b, a, LIMIT, o)) push(o);
            if (S1.size() >= maxS1) return;
        }
    }
}

// Verify if target val d2 is derivable as u2 o k2 (u2 in S1, k2 in K); returns u2 (or 0 if false positive)
static u64 verifyD2(u64 d2, const std::vector<u64> &K, const U64Set &Kset, const U64Set &S1set) {
    if (Kset.has(d2)) return d2;
    if (S1set.has(d2)) return d2;
    Inv iv[6];
    for (u64 k : K) {
        int n = invOps(d2, k, LIMIT, iv);
        for (int q = 0; q < n; q++) {
            u64 u = iv[q].y;
            if (S1set.has(u)) return u;
        }
    }
    return 0;
}

// Cut exact MFFC (Maximum Fanout-Free Cone) of node X:
// Temporarily treat X as a fixed start -> Thm5 knockout removes ONLY ancestors exclusively supporting X,
// while preserving X and all of X's descendants! Then K = closure(S, excl=X) is the exact cycle-free
// surviving basis from which X can be re-derived. Records removed ancestor values in `cutSet` so
// regrow MUST find a genuinely different algebraic path (no trivial self-restoration!).
static int cutMFFC(Set &S, int xNode, std::vector<u64> &K, U64Set &Kset, U64Set &cutSet) {
    std::vector<u64> beforeAlive;
    beforeAlive.reserve(S.nalive);
    for (size_t i = S.ns; i < S.N.size(); i++) if (S.N[i].alive) beforeAlive.push_back(S.N[i].v);

    int before = S.nalive;
    bool origStart = S.N[xNode].start;
    S.N[xNode].start = true;
    knockout(S, {xNode});
    S.N[xNode].start = origStart;
    int freed = before - S.nalive;

    cutSet.reset(std::max<size_t>(16, (size_t)freed + 8));
    for (u64 v : beforeAlive) if (S.find(v) < 0) cutSet.insert(v);

    // Cycle-free surviving basis K = everything generable WITHOUT using xNode
    closure(S, xNode, false);
    K.clear();
    Kset.reset(S.nalive + S.ns + 16);
    for (size_t i = 0; i < S.N.size(); i++) {
        if (S.N[i].alive && (int)i != xNode && GEN[i]) {
            K.push_back(S.N[i].v);
            Kset.insert(S.N[i].v);
        }
    }
    return freed;
}

// -------------------- Move A: GPU/CPU Deep Rebuild (1,2) & (2,2) Split --------------------
static long STAT_D2_TRY = 0, STAT_D2_HITS = 0, STAT_D2_ACC = 0, STAT_D2_DEEP = 0;

static bool deepRebuildMove(Set &S, int targetNode, int maxSlackAdd, bool allowSplit22) {
    STAT_D2_TRY++;
    u64 X = S.N[targetNode].v;

    // Cut X's exclusive ancestor cone (MFFC) while keeping X and all X's descendants intact!
    std::vector<u64> K;
    U64Set Kset, cutSet;
    int freed = cutMFFC(S, targetNode, K, Kset, cutSet);
    if (K.size() < 2) return false;

    int maxNewAllowed = std::min(4, freed + maxSlackAdd);
    if (maxNewAllowed < 1) return false;
    // Skip trivial freed==0 unless slack allows injecting a fresh derivation
    if (freed == 0 && maxSlackAdd <= 0) return false;

    // Build S1(K)
    std::vector<u64> S1;
    U64Set S1set;
#ifdef __CUDACC__
    const size_t MAX_S1 = 65536;
#else
    const size_t MAX_S1 = 24576;
#endif
    buildS1(K, Kset, S1, S1set, MAX_S1);
    if (S1.empty()) return false;

    // Quick 1-new / 2-new (S1 o S1) check first — forbidding pure restoration of cutSet!
    Inv iv[6];
    // 1-new: X = u o k (u in S1, k in K)
    if (maxNewAllowed >= 1) {
        std::vector<u64> c1;
        for (u64 k : K) {
            int n = invOps(X, k, LIMIT, iv);
            for (int q = 0; q < n; q++) {
                u64 u = iv[q].y;
                if (u && u != X && !Kset.has(u) && !cutSet.has(u) && S1set.has(u) && S.find(u) < 0) c1.push_back(u);
            }
        }
        if (!c1.empty() && (freed > 1 || (rng() % 100 < 60))) {
            addVal(S, c1[rng() % c1.size()]);
            if (closure(S, -1)) { STAT_D2_ACC++; return true; }
            return false;
        }
    }

    // 2-new (1,1): X = u1 o u2 (u1, u2 in S1)
    if (maxNewAllowed >= 2) {
        std::vector<std::pair<u64, u64>> c11;
        for (size_t i = 0; i < S1.size() && c11.size() < 256; i++) {
            u64 u1 = S1[i];
            if (S.find(u1) >= 0) continue;
            int n = invOps(X, u1, LIMIT, iv);
            for (int q = 0; q < n; q++) {
                u64 u2 = iv[q].y;
                if (u2 && u2 != X && u2 != u1 && S1set.has(u2) && S.find(u2) < 0) {
                    if (cutSet.has(u1) && cutSet.has(u2)) continue;  // forbid pure self-restore
                    c11.push_back({u1, u2});
                }
            }
        }
        if (!c11.empty() && (freed > 2 || (rng() % 100 < 50))) {
            auto pr = c11[rng() % c11.size()];
            addVal(S, pr.first);
            addVal(S, pr.second);
            if (closure(S, -1)) { STAT_D2_ACC++; return true; }
            return false;
        }
    }

    if (maxNewAllowed < 3) return false;

    // Collect Bloom hits for (1,2) [<=3 new] and (2,2) [<=4 new]
    std::vector<HitPair> hostHits;
#ifdef __CUDACC__
    if (GPU.ok) {
        int ns1 = (int)S1.size(), nK = (int)K.size();
        GPU.ensure(ns1, nK);
        cudaMemcpy(GPU.d_s1, S1.data(), ns1 * sizeof(u64), cudaMemcpyHostToDevice);
        cudaMemcpy(GPU.d_K, K.data(), nK * sizeof(u64), cudaMemcpyHostToDevice);
        cudaMemset(GPU.d_bloom, 0, BLOOM_WORDS * sizeof(u32));

        u64 total = (u64)ns1 * (u64)nK;
        int blk = 256;
        int grd = (int)std::min<u64>((total + blk - 1) / blk, 65535ULL);
        // Handle large grids cleanly if total > 65535*256
        if ((u64)grd * blk >= total) {
            kBuildBloomD2<<<grd, blk>>>(GPU.d_s1, ns1, GPU.d_K, nK, LIMIT, GPU.d_bloom);
        } else {
            int fullGrd = (int)((total + blk - 1) / blk);
            kBuildBloomD2<<<fullGrd, blk>>>(GPU.d_s1, ns1, GPU.d_K, nK, LIMIT, GPU.d_bloom);
        }

        int zero = 0;
        cudaMemcpy(GPU.d_hitCount, &zero, sizeof(int), cudaMemcpyHostToDevice);
        int g12 = (ns1 + blk - 1) / blk;
        kQuerySplit12<<<g12, blk>>>(X, GPU.d_s1, ns1, LIMIT, GPU.d_bloom, GPU.d_hits, GPU.d_hitCount);

        int nHits = 0;
        cudaMemcpy(&nHits, GPU.d_hitCount, sizeof(int), cudaMemcpyDeviceToHost);

        if (allowSplit22 && maxNewAllowed >= 4 && nHits < 64) {
            // Sample or sweep full (2,2) space on GPU
            int stride = (total > 8000000ULL) ? (int)(total / 8000000ULL) : 1;
            int offset = (int)(rng() % (u64)stride);
            u64 work = (total + stride - 1) / stride;
            int g22 = (int)((work + blk - 1) / blk);
            kQuerySplit22<<<g22, blk>>>(X, GPU.d_s1, ns1, GPU.d_K, nK, LIMIT,
                                        GPU.d_bloom, GPU.d_hits, GPU.d_hitCount, stride, offset);
            cudaMemcpy(&nHits, GPU.d_hitCount, sizeof(int), cudaMemcpyDeviceToHost);
        }
        int take = std::min(nHits, MAX_GPU_HITS);
        if (take > 0) {
            hostHits.resize(take);
            cudaMemcpy(hostHits.data(), GPU.d_hits, take * sizeof(HitPair), cudaMemcpyDeviceToHost);
        }
    }
#else
    // CPU Bloom Oracle (fast on L <= 150 where |S1| * |K| <= ~2M)
    if (CPU_BLOOM.empty()) CPU_BLOOM.resize((size_t)(BLOOM_BITS_CPU / 32ULL), 0);
    else std::fill(CPU_BLOOM.begin(), CPU_BLOOM.end(), 0);

    size_t s1Cap = std::min<size_t>(S1.size(), 12000);
    for (size_t i = 0; i < s1Cap; i++) {
        u64 a = S1[i], o;
        for (u64 b : K) {
            if (applyOp('+', a, b, LIMIT, o)) bloomSetCPU(o);
            if (a != b) bloomSetCPU(a > b ? a - b : b - a);
            if (applyOp('*', a, b, LIMIT, o)) bloomSetCPU(o);
            if (applyOp('/', a, b, LIMIT, o)) bloomSetCPU(o);
            if (applyOp('/', b, a, LIMIT, o)) bloomSetCPU(o);
        }
    }
    // Query (1,2)
    for (size_t i = 0; i < S1.size() && hostHits.size() < 256; i++) {
        u64 d1 = S1[i];
        int n = invOps(X, d1, LIMIT, iv);
        for (int q = 0; q < n; q++) {
            u64 d2 = iv[q].y;
            if (d2 && d2 != X && d2 != d1 && bloomHasCPU(d2)) {
                hostHits.push_back({d1, d2, (u32)i, 0xFFFFFFFFu, 0u});
            }
        }
    }
    // Query sampled (2,2) on CPU if needed
    if (allowSplit22 && maxNewAllowed >= 4 && hostHits.size() < 32) {
        size_t budget = 150000;
        for (size_t t = 0; t < budget && hostHits.size() < 128; t++) {
            u32 i = (u32)(rng() % s1Cap);
            u32 j = (u32)(rng() % K.size());
            u64 a = S1[i], b = K[j], o;
            u64 cands[5]; int nc = 0;
            if (applyOp('+', a, b, LIMIT, o)) cands[nc++] = o;
            if (a != b) cands[nc++] = (a > b ? a - b : b - a);
            if (applyOp('*', a, b, LIMIT, o)) cands[nc++] = o;
            if (applyOp('/', a, b, LIMIT, o)) cands[nc++] = o;
            if (applyOp('/', b, a, LIMIT, o)) cands[nc++] = o;
            for (int c = 0; c < nc; c++) {
                u64 d1 = cands[c];
                if (d1 == X) continue;
                int n = invOps(X, d1, LIMIT, iv);
                for (int q = 0; q < n; q++) {
                    u64 d2 = iv[q].y;
                    if (d2 && d2 != X && d2 != d1 && bloomHasCPU(d2)) {
                        hostHits.push_back({d1, d2, i, j, 1u});
                    }
                }
            }
        }
    }
#endif

    if (hostHits.empty()) return false;
    STAT_D2_HITS += (long)hostHits.size();
    std::shuffle(hostHits.begin(), hostHits.end(), rng);

    // Exact verification of Bloom hits (preferring fewer new values)
    std::vector<u64> bestAdd;
    int bestCost = 999;
    int checked = 0;
    for (const auto &h : hostHits) {
        if (++checked > 256 && bestCost <= maxNewAllowed) break;
        u64 u2 = verifyD2(h.d2, K, Kset, S1set);
        if (!u2) continue;  // Bloom false positive

        std::vector<u64> add;
        auto pushU = [&](u64 v) {
            if (!v || v == X || Kset.has(v)) return;
            if (std::find(add.begin(), add.end(), v) == add.end()) add.push_back(v);
        };
        if (h.kind == 0) {
            pushU(h.d1);
        } else {
            pushU(S1[h.u1_idx]);
            pushU(h.d1);
        }
        pushU(u2);
        pushU(h.d2);

        // Require at least one genuinely new value not in cutSet (no pure self-restore!)
        bool hasFresh = false;
        for (u64 v : add) if (!cutSet.has(v)) { hasFresh = true; break; }
        if (!hasFresh) continue;

        if ((int)add.size() <= maxNewAllowed && (int)add.size() < bestCost) {
            bestCost = (int)add.size();
            bestAdd = add;
            if (bestCost <= 2) break;
        }
    }

    if (bestAdd.empty()) return false;
    for (u64 v : bestAdd) addVal(S, v);
    if (!closure(S, -1)) return false;
    STAT_D2_ACC++;
    STAT_D2_DEEP++;
    return true;
}

// -------------------- Move B: Cost-Neutral Horner-3 Cascade --------------------
// Searches X = r0 +- A * (r1 +- B * C) where r0, A, r1 in K, B in K U S1, C in K U S1.
static long STAT_H3_TRY = 0, STAT_H3_ACC = 0;

static bool horner3Move(Set &S, int targetNode, int maxSlackAdd) {
    STAT_H3_TRY++;
    u64 X = S.N[targetNode].v;
    std::vector<u64> K;
    U64Set Kset, cutSet;
    int freed = cutMFFC(S, targetNode, K, Kset, cutSet);
    int maxNewAllowed = std::min(4, freed + maxSlackAdd);
    if (K.size() < 3 || maxNewAllowed < 1) return false;
    std::vector<u64> S1;
    U64Set S1set;
    buildS1(K, Kset, S1, S1set, 32768);

    // Collect valid outer quotients Q = |X +- r0| / A  (r0, A in K, A >= 2)
    struct Outer { u64 Q, prod, r0, A; };
    std::vector<Outer> outers;
    std::vector<u64> Ks = K;
    std::shuffle(Ks.begin(), Ks.end(), rng);
    for (u64 A : Ks) {
        if (A < 2 || A > X) continue;
        for (u64 r0 : K) {
            if (X > r0 && (X - r0) % A == 0) {
                u64 Q = (X - r0) / A;
                if (Q >= 2) outers.push_back({Q, X - r0, r0, A});
            }
            if (X + r0 > X && X + r0 <= LIMIT && (X + r0) % A == 0) {
                u64 Q = (X + r0) / A;
                if (Q >= 2) outers.push_back({Q, X + r0, r0, A});
            }
            if (r0 > X && (r0 - X) % A == 0) {
                u64 Q = (r0 - X) / A;
                if (Q >= 2) outers.push_back({Q, r0 - X, r0, A});
            }
            if (outers.size() >= 1024) break;
        }
        if (outers.size() >= 1024) break;
    }
    if (outers.empty()) return false;
    std::shuffle(outers.begin(), outers.end(), rng);

    std::vector<u64> bestAdd;
    int bestCost = maxNewAllowed + 1;

    // For each outer Q, check Q = r1 +- P where P = B * C (B in K, C in K U S1)
    for (size_t oi = 0; oi < std::min<size_t>(outers.size(), 256); oi++) {
        const auto &ou = outers[oi];
        // Quick check: Q already in K or S1!
        if (Kset.has(ou.Q) || S1set.has(ou.Q)) {
            std::vector<u64> add;
            if (!Kset.has(ou.Q)) add.push_back(ou.Q);
            if (!Kset.has(ou.prod) && ou.prod != X) add.push_back(ou.prod);
            if ((int)add.size() < bestCost) {
                bestCost = (int)add.size();
                bestAdd = add;
                if (bestCost <= 2) break;
            }
        }
        for (u64 r1 : K) {
            u64 Ps[3]; int nP = 0;
            if (ou.Q > r1) Ps[nP++] = ou.Q - r1;
            if (ou.Q + r1 > ou.Q && ou.Q + r1 <= LIMIT) Ps[nP++] = ou.Q + r1;
            if (r1 > ou.Q) Ps[nP++] = r1 - ou.Q;
            for (int pi = 0; pi < nP; pi++) {
                u64 P = Ps[pi];
                if (P < 2) continue;
                // Case 1: P in K or S1 -> new values: {P?, Q?, prod?} <= 3!
                if (Kset.has(P) || S1set.has(P)) {
                    std::vector<u64> add;
                    auto pu = [&](u64 v) { if (v && v != X && !Kset.has(v) && std::find(add.begin(), add.end(), v) == add.end()) add.push_back(v); };
                    pu(P); pu(ou.Q); pu(ou.prod);
                    if ((int)add.size() < bestCost) { bestCost = (int)add.size(); bestAdd = add; }
                }
                // Case 2: P = B * C with B in K (B>=2), C in S1 -> new values: {C, P, Q, prod} <= 4!
                if (bestCost > 3) {
                    for (u64 B : K) {
                        if (B < 2 || P % B != 0) continue;
                        u64 C = P / B;
                        if (C >= 2 && (Kset.has(C) || S1set.has(C))) {
                            std::vector<u64> add;
                            auto pu = [&](u64 v) { if (v && v != X && !Kset.has(v) && std::find(add.begin(), add.end(), v) == add.end()) add.push_back(v); };
                            pu(C); pu(P); pu(ou.Q); pu(ou.prod);
                            if ((int)add.size() < bestCost) { bestCost = (int)add.size(); bestAdd = add; }
                        }
                    }
                }
            }
        }
    }
    if (bestAdd.empty() || (int)bestAdd.size() > maxNewAllowed) return false;
    bool hasFresh = false;
    for (u64 v : bestAdd) if (!cutSet.has(v)) { hasFresh = true; break; }
    if (!hasFresh) return false;
    for (u64 v : bestAdd) addVal(S, v);
    if (!closure(S, -1)) return false;
    STAT_H3_ACC++;
    return true;
}

// -------------------- Move C: Fast Value-Set Swap & Near-Miss Plateau Walk --------------------
static bool swapMove(Set &S) {
    std::vector<int> al;
    for (size_t i = 0; i < S.N.size(); i++) if (S.N[i].alive) al.push_back((int)i);
    if (al.size() < 3) return false;
    int y = al[rng() % al.size()];
    if (S.N[y].start) return false;
    Inv iv[6];
    for (int t = 0; t < 24; t++) {
        int w = al[rng() % al.size()];
        if (w == y) continue;
        int n = invOps(S.N[y].v, S.N[w].v, LIMIT, iv);
        if (!n) continue;
        u64 z = iv[rng() % n].y;
        if (z == 0 || S.find(z) >= 0) continue;
        // check z derivable from al
        bool ok = false;
        for (int a : al) {
            int m = invOps(z, S.N[a].v, LIMIT, iv);
            for (int q = 0; q < m; q++) if (S.find(iv[q].y) >= 0) { ok = true; break; }
            if (ok) break;
        }
        if (ok) {
            addVal(S, z);
            return true;
        }
    }
    return false;
}

// -------------------- Main Driver --------------------
int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    double secs = (argc > 1) ? atof(argv[1]) : 30.0;
    u64 seed = (argc > 2) ? strtoull(argv[2], nullptr, 10) : 1ULL;
    int maxSlack = (argc > 3) ? atoi(argv[3]) : 2;
    int schedTries = (argc > 4) ? atoi(argv[4]) : 96;
    rng.seed(seed);

#ifdef __CUDACC__
    GPU.init();
#endif

    std::string pid;
    int nstart, nt, nprog;
    if (!(std::cin >> pid >> LIMIT >> nstart)) return 1;
    STARTS.resize(nstart);
    for (int i = 0; i < nstart; i++) std::cin >> STARTS[i];
    std::cin >> nt;
    TARGETS.resize(nt);
    TSET.clear();
    for (int i = 0; i < nt; i++) { std::cin >> TARGETS[i]; TSET.insert(TARGETS[i]); }
    std::cin >> nprog;

    Prog initProg;
    initProg.p.resize(nprog);
    initProg.ops.resize(nprog);
    for (int i = 0; i < nprog; i++) {
        std::string op;
        int a, b, d;
        std::cin >> op >> a >> b >> d;
        initProg.ops[i] = op[0];
        initProg.p[i] = {0, a, b, d};
    }

    // Build initial Value-Set from program and record guide positions
    Set S;
    S.ns = nstart;
    u64 R[NR];
    GUIDE_POS.clear();
    for (int i = 0; i < nstart; i++) {
        R[i] = STARTS[i];
        S.N.push_back({STARTS[i], true, TSET.count(STARTS[i]) > 0, true, {}});
        S.idx[STARTS[i]] = i;
        GUIDE_POS[STARTS[i]] = -nstart + i;
    }
    for (int k = 0; k < nprog; k++) {
        u64 o;
        if (!applyOp(initProg.ops[k], R[initProg.p[k][1]], R[initProg.p[k][2]], LIMIT, o)) {
            std::cerr << "INIT REPLAY FAIL\n";
            return 2;
        }
        R[initProg.p[k][3]] = o;
        if (S.find(o) < 0) {
            addVal(S, o);
            GUIDE_POS[o] = k;
        }
    }
    knockout(S);

    Prog bestProg = initProg;
    int bestLen = nprog;
    int bestSetLen = S.nalive;
    int initLen = nprog;
    long schedFail = 0;

    // Immediately check if initial knockout already reduced length!
    if (S.nalive < bestLen) {
        Prog cand;
        if (scheduleSet(S, schedTries, cand) && (int)cand.p.size() < bestLen) {
            bestProg = cand;
            bestLen = (int)cand.p.size();
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    long iter = 0, acc = 0, wins = 0;
    double temp = 0.55;

    while (true) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= secs) break;
        iter++;
        double frac = el / std::max(1e-6, secs);
        double curT = std::max(0.12, temp * (1.0 - 0.7 * frac));

        int curLen = S.nalive;
        int roll = (int)(rng() % 100);

        jBegin(S);
        bool moved = false;
        std::vector<int> prot;

        if (roll < 35) {
            // GPU/CPU Deep Rebuild (1,2) & (2,2) split — bias 70% toward targets & large values (rich MFFC!)
            std::vector<int> cands;
            bool preferBig = (rng() % 100 < 70);
            for (size_t i = S.ns; i < S.N.size(); i++) {
                if (!S.N[i].alive) continue;
                if (!preferBig || S.N[i].target || S.N[i].v >= (1ULL << 16)) cands.push_back((int)i);
            }
            if (cands.empty()) for (size_t i = S.ns; i < S.N.size(); i++) if (S.N[i].alive) cands.push_back((int)i);
            if (!cands.empty()) {
                int x = cands[rng() % cands.size()];
                int slackAdd = (S.nalive < bestSetLen + maxSlack && (rng() % 100 < 40)) ? 1 : 0;
                moved = deepRebuildMove(S, x, slackAdd, true);
                if (moved) knockout(S);
            }
        } else if (roll < 55) {
            // Cost-Neutral Horner-3 Cascade + Thm5 knockout — bias toward targets & large values
            std::vector<int> cands;
            for (size_t i = S.ns; i < S.N.size(); i++) {
                if (S.N[i].alive && (S.N[i].target || S.N[i].v >= (1ULL << 16))) cands.push_back((int)i);
            }
            if (!cands.empty()) {
                int x = cands[rng() % cands.size()];
                int slackAdd = (S.nalive < bestSetLen + maxSlack && (rng() % 100 < 35)) ? 1 : 0;
                moved = horner3Move(S, x, slackAdd);
                if (moved) knockout(S);
            }
        } else if (roll < 92) {
            // Fast swap + knockout (plateau drift)
            moved = swapMove(S);
            if (moved) knockout(S);
        } else {
            // Controlled slack kick (grow by 1 useful helper without immediately knocking it out)
            if (S.nalive < bestSetLen + maxSlack) {
                moved = swapMove(S);
            }
        }

        if (!moved || !closure(S, -1)) {
            jUndo(S);
            continue;
        }

        int newLen = S.nalive;
        int delta = newLen - curLen;
        bool accept = false;
        if (newLen <= bestSetLen + maxSlack) {
            if (delta <= 0) accept = true;
            else if (std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-delta / curT)) accept = true;
        }

        if (accept) {
            jCommit();
            acc++;
            if (newLen < bestSetLen) bestSetLen = newLen;
            if (newLen < bestLen) {
                Prog cand;
                if (scheduleSet(S, schedTries, cand) && (int)cand.p.size() < bestLen) {
                    bestProg = cand;
                    bestLen = (int)cand.p.size();
                    wins++;
                    // Update guide positions from new best
                    GUIDE_POS.clear();
                    u64 Rg[NR];
                    for (int i = 0; i < nstart; i++) { Rg[i] = STARTS[i]; GUIDE_POS[STARTS[i]] = -nstart + i; }
                    for (size_t k = 0; k < bestProg.p.size(); k++) {
                        u64 o;
                        applyOp(bestProg.ops[k], Rg[bestProg.p[k][1]], Rg[bestProg.p[k][2]], LIMIT, o);
                        Rg[bestProg.p[k][3]] = o;
                        if (!GUIDE_POS.count(o)) GUIDE_POS[o] = (int)k;
                    }
                    std::cerr << "[WIN] " << pid << " t=" << el << "s len=" << bestLen
                              << " (init=" << initLen << ", d=" << (bestLen - initLen) << ")\n";
                } else {
                    schedFail++;
                }
            }
        } else {
            jUndo(S);
        }
    }

    std::cerr << "[SUMMARY] " << pid
              << " mode="
#ifdef __CUDACC__
              << (GPU.ok ? "CUDA" : "CPU_FALLBACK")
#else
              << "CPU"
#endif
              << " init=" << initLen << " best=" << bestLen << " minSet=" << bestSetLen
              << " wins=" << wins << " iter=" << iter << " acc=" << acc
              << " d2=" << STAT_D2_ACC << "/" << STAT_D2_TRY << "(deep=" << STAT_D2_DEEP << ",hits=" << STAT_D2_HITS << ")"
              << " h3=" << STAT_H3_ACC << "/" << STAT_H3_TRY
              << " schedFail=" << schedFail << "\n";

    std::cout << bestProg.p.size() << "\n";
    for (size_t k = 0; k < bestProg.p.size(); k++) {
        std::cout << bestProg.ops[k] << " " << bestProg.p[k][1] << " " << bestProg.p[k][2] << " " << bestProg.p[k][3] << "\n";
    }
#ifdef __CUDACC__
    GPU.release();
#endif
    return 0;
}
