// Santa 2026 — Deep Multiplicative Hub Teardown, Multi-Lineage Cone Transplant & Slack-Annealed Engine (bin/genesis_ruin)
//
// Paradigm:
//   1) Periodic Forced Deep Ruin Shockwaves (every 50 iters or stag >= 140), cycling 3 phases:
//        Phase A: Prefix Toolkit Cut (45-75% ruin preserving core_set & topological prefix, TABU tenure=28)
//        Phase B: Long-Lifespan / Register-Wall {*, /} Multiplicative Hub Cluster Ruin (25-45% ruin)
//        Phase C: Multi-Lineage Correlated Sub-Cone Transplant (4-12 targets, protected Thm5 knockout)
//   2) Multi-Target Regrowth with 1-op Set Cover, Target-to-Target 2-op Composite/Quotient Bridges,
//      Bilinear Near-Miss (g*w +- r), Hcub Cumulative Convex Bit-Cost Reduction, 2-step Chain & Fallback.
//   3) Post-Knockout Shockwave Slack Gate (+8..+12) + 24-Step Inner Annealing & 1-for-2 / 2-for-3 Polish.
//   4) Unconditional nfree+freed==0 OOR Guard + 384-try (8-mode incl. pure guide_prog & Target Cone Serialization)
//      + Local Backtracking DFS Rescue Scheduler (dfsRescue48, 6000 nodes/DAG).
//
// Compile:
//   g++ -O3 -std=c++20 -march=native cpp/genesis_ruin.cpp -o bin/genesis_ruin
//
// CLI (100% compatible with farm.py / toolbox.json / multi-lineage stdin):
//   bin/genesis_ruin <secs> <seed> [ruin_pct=35] [slack_cap=5] [T0=0.65]
//   Env: VW_CPU=1 uses CLOCK_PROCESS_CPUTIME_ID; GENESIS_STATS=1 prints 1-line summary stats to stderr.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using u64 = unsigned long long;
using u128 = __uint128_t;

static constexpr int NR = 48;
static u64 LIMIT = 0;
static std::mt19937_64 rng(1);
static const bool USECPU = (std::getenv("VW_CPU") && std::atoi(std::getenv("VW_CPU")) != 0);
static const bool GENESIS_STATS = (std::getenv("GENESIS_STATS") && std::atoi(std::getenv("GENESIS_STATS")) != 0);

static inline double nowSec() {
    if (USECPU) {
        timespec ts;
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
        return ts.tv_sec + ts.tv_nsec * 1e-9;
    }
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static inline u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline double log2Fast(u64 v) {
    if (v <= 1) return 0.0;
    int b = 63 - __builtin_clzll(v);
    static constexpr double FRAC[16] = {
        0.0000, 0.0875, 0.1699, 0.2479, 0.3219, 0.3923, 0.4594, 0.5236,
        0.5850, 0.6439, 0.7004, 0.7549, 0.8074, 0.8580, 0.9069, 0.9542
    };
    int m = (b >= 4) ? (int)((v >> (b - 4)) & 15) : (int)((v << (4 - b)) & 15);
    return (double)b + FRAC[m];
}

static inline bool applyOp(char op, u64 a, u64 b, u64 &out) {
    switch (op) {
        case '+': {
            u64 s = a + b;
            if (s < a || s > LIMIT) return false;
            out = s;
            return true;
        }
        case '-':
            if (a <= b) return false;
            out = a - b;
            return true;
        case '*': {
            u128 p = (u128)a * (u128)b;
            if (p == 0 || p > (u128)LIMIT) return false;
            out = (u64)p;
            return true;
        }
        case '/':
            if (b == 0 || a % b != 0) return false;
            out = a / b;
            return out >= 1;
    }
    return false;
}

struct Inv {
    u64 y;
    char op;
    bool xFirst;
};

static inline int invs(u64 t, u64 x, Inv *o) {
    int n = 0;
    if (x == 0) return 0;
    if (t > x) o[n++] = {t - x, '+', true};
    if (x > t) o[n++] = {x - t, '-', true};
    if (t + x > t && t + x <= LIMIT) o[n++] = {t + x, '-', false};
    if (x > 1 && t % x == 0 && t / x >= 1) o[n++] = {t / x, '*', true};
    if (t > 0 && x % t == 0 && x / t > 1) o[n++] = {x / t, '/', true};
    if (x > 1) {
        u128 p = (u128)t * (u128)x;
        if (p <= (u128)LIMIT) o[n++] = {(u64)p, '/', false};
    }
    return n;
}

struct Der {
    char op;
    int a, b;
};

struct Node {
    u64 v;
    bool start, target, alive;
    std::vector<Der> ders;
};

struct Set {
    std::vector<Node> N;
    std::unordered_map<u64, int> idx;
    int ns = 0;
    int nalive = 0; // alive non-start nodes

    inline int find(u64 v) const {
        auto it = idx.find(v);
        return (it == idx.end() || !N[it->second].alive) ? -1 : it->second;
    }
};

struct Prog {
    std::vector<std::array<int, 4>> p;
    std::vector<char> ops;
    size_t size() const { return p.size(); }
};

static std::vector<u64> STARTS, TARGETS;
static std::unordered_set<u64> TSET;
static std::unordered_map<u64, int> TIDX;
static std::unordered_set<u64> CORE_SET;

// Exact independent verifier matching src/santa/verify.py
static bool verifyProg(const Prog &pr, int *out_peak = nullptr) {
    if (pr.p.size() != pr.ops.size() || pr.p.size() > 4096) return false;
    u64 R[NR] = {0};
    bool def[NR] = {false};
    for (size_t i = 0; i < STARTS.size(); ++i) {
        if (i >= NR) return false;
        R[i] = STARTS[i];
        def[i] = true;
    }
    int m = (int)pr.p.size();
    std::vector<int> last_read(NR, -1);
    for (int s = 0; s < m; ++s) {
        int a = pr.p[s][1], b = pr.p[s][2], d = pr.p[s][3];
        if (a < 0 || a >= NR || b < 0 || b >= NR || d < 0 || d >= NR) return false;
        last_read[a] = s;
        last_read[b] = s;
    }
    std::unordered_set<u64> seen;
    seen.reserve(m + STARTS.size() + 8);
    bool live_reg[NR] = {false};
    int cur_live = 0;
    for (size_t i = 0; i < STARTS.size(); ++i) {
        seen.insert(STARTS[i]);
        if (last_read[i] >= 0) {
            live_reg[i] = true;
            cur_live++;
        }
    }
    int peak = cur_live;
    for (int s = 0; s < m; ++s) {
        int a = pr.p[s][1], b = pr.p[s][2], d = pr.p[s][3];
        if (!def[a] || !def[b]) return false;
        u64 out = 0;
        if (!applyOp(pr.ops[s], R[a], R[b], out) || out < 1 || out > LIMIT) return false;
        if (last_read[a] == s && live_reg[a]) { live_reg[a] = false; cur_live--; }
        if (b != a && last_read[b] == s && live_reg[b]) { live_reg[b] = false; cur_live--; }
        R[d] = out;
        def[d] = true;
        seen.insert(out);
        if (last_read[d] > s) {
            if (!live_reg[d]) { live_reg[d] = true; cur_live++; }
        } else {
            if (live_reg[d]) { live_reg[d] = false; cur_live--; }
        }
        if (cur_live > peak) peak = cur_live;
    }
    for (u64 t : TARGETS) if (!seen.count(t)) return false;
    if (out_peak) *out_peak = peak;
    return peak <= NR;
}

// ---------- Undo Journal & Tabu ----------
struct JE {
    int kind; // 0: alive flag was sz, 1: ders size was sz, 2: ders swapped
    int i, sz;
    std::vector<Der> saved;
};

static std::vector<JE> JRN;
static bool JON = false;
static int JNALIVE = 0;
static std::unordered_map<u64, long> TABU;
static long ACC = 0;
static long TENURE = 28;

static inline bool isTabu(u64 z) {
    if (TENURE <= 0) return false;
    auto it = TABU.find(z);
    return it != TABU.end() && (ACC - it->second) < TENURE;
}

static void jBegin(const Set &S) {
    JRN.clear();
    JON = true;
    JNALIVE = S.nalive;
}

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

static void deriveAll(Set &S, int i) {
    auto &nd = S.N[i];
    if (nd.start) return;
    if (JON) {
        JRN.push_back({2, i, 0, {}});
        JRN.back().saved.swap(nd.ders);
    } else {
        nd.ders.clear();
    }
    Inv iv[6];
    for (size_t a = 0; a < S.N.size(); ++a) {
        if (!S.N[a].alive || (int)a == i) continue;
        int n = invs(nd.v, S.N[a].v, iv);
        for (int q = 0; q < n; ++q) {
            int b = S.find(iv[q].y);
            if (b < 0 || b == i) continue;
            Der d{iv[q].op, iv[q].xFirst ? (int)a : b, iv[q].xFirst ? b : (int)a};
            if ((d.op == '+' || d.op == '*') && d.a > d.b) continue;
            nd.ders.push_back(d);
        }
        u64 o = 0;
        if (applyOp('+', S.N[a].v, S.N[a].v, o) && o == nd.v) nd.ders.push_back({'+', (int)a, (int)a});
        if (applyOp('*', S.N[a].v, S.N[a].v, o) && o == nd.v) nd.ders.push_back({'*', (int)a, (int)a});
        if (applyOp('/', S.N[a].v, S.N[a].v, o) && o == nd.v) nd.ders.push_back({'/', (int)a, (int)a});
    }
    std::sort(nd.ders.begin(), nd.ders.end(), [](const Der &x, const Der &y) {
        return x.op != y.op ? x.op < y.op : (x.a != y.a ? x.a < y.a : x.b < y.b);
    });
    nd.ders.erase(std::unique(nd.ders.begin(), nd.ders.end(), [](const Der &x, const Der &y) {
        return x.op == y.op && x.a == y.a && x.b == y.b;
    }), nd.ders.end());
}

static int addVal(Set &S, u64 z) {
    if (z < 1 || z > LIMIT) return -1;
    int i;
    auto it = S.idx.find(z);
    if (it != S.idx.end()) {
        i = it->second;
        if (S.N[i].alive) return i;
        S.N[i].alive = true;
    } else {
        i = (int)S.N.size();
        S.N.push_back({z, false, (bool)TSET.count(z), true, {}});
        S.idx.emplace(z, i);
    }
    if (JON) JRN.push_back({0, i, 0, {}});
    S.nalive++;
    deriveAll(S, i);
    Inv iv[6];
    for (size_t y = 0; y < S.N.size(); ++y) {
        auto &ny = S.N[y];
        if (!ny.alive || ny.start || (int)y == i) continue;
        size_t osz = ny.ders.size();
        int n = invs(ny.v, z, iv);
        for (int q = 0; q < n; ++q) {
            int w = S.find(iv[q].y);
            if (w < 0 || w == (int)y) continue;
            Der d{iv[q].op, iv[q].xFirst ? i : w, iv[q].xFirst ? w : i};
            if ((d.op == '+' || d.op == '*') && d.a > d.b) std::swap(d.a, d.b);
            ny.ders.push_back(d);
        }
        u64 o = 0;
        if (applyOp('+', z, z, o) && o == ny.v) ny.ders.push_back({'+', i, i});
        if (applyOp('*', z, z, o) && o == ny.v) ny.ders.push_back({'*', i, i});
        if (applyOp('/', z, z, o) && o == ny.v) ny.ders.push_back({'/', i, i});
        if (JON && ny.ders.size() != osz) JRN.push_back({1, (int)y, (int)osz, {}});
    }
    return i;
}

static void killVal(Set &S, int i) {
    if (i >= S.ns && S.N[i].alive && !S.N[i].start) {
        if (JON) JRN.push_back({0, i, 1, {}});
        S.N[i].alive = false;
        S.nalive--;
    }
}

static bool isMultHub(const Set &S, int i) {
    for (const auto &d : S.N[i].ders) {
        if (d.op == '*' || d.op == '/') return true;
    }
    return false;
}

// ---------- Horn Closure & Bit-Parallel Thm5 Exclusion Knockout ----------
static std::vector<int> ORD;
static std::vector<char> GEN;
static std::vector<int> PEND;

static bool closure(const Set &S, const std::vector<char> *excl_mask = nullptr, bool needAllTargets = true) {
    size_t n = S.N.size();
    GEN.assign(n, 0);
    ORD.clear();
    for (int i = 0; i < S.ns; ++i) {
        GEN[i] = 1;
        ORD.push_back(i);
    }
    PEND.clear();
    for (size_t i = S.ns; i < n; ++i) {
        if (S.N[i].alive && (!excl_mask || !(*excl_mask)[i])) PEND.push_back((int)i);
    }
    bool ch = true;
    while (ch && !PEND.empty()) {
        ch = false;
        size_t w = 0;
        for (size_t k = 0; k < PEND.size(); ++k) {
            int i = PEND[k];
            bool ok = false;
            for (const auto &d : S.N[i].ders) {
                if (GEN[d.a] && GEN[d.b] && S.N[d.a].alive && S.N[d.b].alive &&
                    (!excl_mask || (!(*excl_mask)[d.a] && !(*excl_mask)[d.b]))) {
                    ok = true;
                    break;
                }
            }
            if (ok) {
                GEN[i] = 1;
                ORD.push_back(i);
                ch = true;
            } else {
                PEND[w++] = i;
            }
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
    for (size_t i = S.ns; i < S.N.size(); ++i) {
        if (S.N[i].alive && !GEN[i]) killVal(S, (int)i);
    }
}

static std::vector<u64> GM, SELF;
static u64 batchRemovable(const Set &S, const int *cand, int k) {
    size_t n = S.N.size();
    GM.assign(n, 0);
    SELF.assign(n, 0);
    u64 all = (k == 64) ? ~0ULL : ((1ULL << k) - 1ULL);
    for (int j = 0; j < k; ++j) SELF[cand[j]] |= (1ULL << j);
    for (int i = 0; i < S.ns; ++i) GM[i] = all;
    bool ch = true;
    while (ch) {
        ch = false;
        for (size_t q = S.ns; q < ORD.size(); ++q) {
            int i = ORD[q];
            u64 m = 0;
            for (const auto &d : S.N[i].ders) {
                m |= (GM[d.a] & GM[d.b]);
                if (m == all) break;
            }
            m &= ~SELF[i];
            if (m != GM[i]) {
                GM[i] = m;
                ch = true;
            }
        }
    }
    u64 r = all;
    for (u64 t : TARGETS) r &= GM[S.idx.at(t)];
    return r;
}

static void knockout(Set &S, const std::vector<int> &protect = {}) {
    std::vector<int> c, rem;
    std::vector<char> prot_flag;
    if (!protect.empty()) {
        prot_flag.assign(S.N.size(), 0);
        for (int p : protect) if (p >= 0 && (size_t)p < prot_flag.size()) prot_flag[p] = 1;
    }
    while (true) {
        if (!closure(S, nullptr, true)) return;
        pruneUngen(S);
        c.clear();
        rem.clear();
        for (size_t i = S.ns; i < S.N.size(); ++i) {
            if (S.N[i].alive && !S.N[i].target &&
                (prot_flag.empty() || i >= prot_flag.size() || !prot_flag[i])) {
                c.push_back((int)i);
            }
        }
        for (size_t o = 0; o < c.size(); o += 64) {
            int k = (int)std::min<size_t>(64, c.size() - o);
            u64 m = batchRemovable(S, c.data() + o, k);
            while (m) {
                int j = __builtin_ctzll(m);
                m &= (m - 1);
                rem.push_back(c[o + j]);
            }
        }
        if (rem.empty()) return;
        killVal(S, rem[rng() % rem.size()]);
    }
}

// ---------- Fast Open-Addressing P1 Hash Table ----------
static std::vector<u64> HT;
static int HB = 0;
static size_t HM = 0, HN = 0;

static inline size_t hpos(u64 v) {
    return (size_t)((v * 0x9E3779B97F4A7C15ULL) >> (64 - HB));
}
static inline void htIns(u64 v) {
    if (v == 0 || HN * 4 > HM * 3) return;
    size_t h = hpos(v);
    while (HT[h] && HT[h] != v) h = (h + 1) & HM;
    if (!HT[h]) HN++;
    HT[h] = v;
}
static inline bool htHas(u64 v) {
    if (v == 0 || HT.empty()) return false;
    size_t h = hpos(v);
    while (HT[h]) {
        if (HT[h] == v) return true;
        h = (h + 1) & HM;
    }
    return false;
}
static void buildP1(const Set &S, const std::vector<int> &G, std::vector<u64> *sorted_out = nullptr) {
    size_t gn = std::max<size_t>(G.size(), 8);
    size_t need = 3 * gn * gn + 64;
    HB = 5;
    while (((size_t)1 << HB) < 2 * need) HB++;
    HM = ((size_t)1 << HB) - 1;
    HT.assign(HM + 1, 0);
    HN = 0;
    for (size_t x = 0; x < G.size(); ++x) {
        u64 a = S.N[G[x]].v, o;
        for (size_t y = x; y < G.size(); ++y) {
            u64 b = S.N[G[y]].v;
            if (applyOp('+', a, b, o)) htIns(o);
            if (applyOp('*', a, b, o)) htIns(o);
            if (a != b) htIns(a > b ? a - b : b - a);
            if (applyOp('/', a, b, o)) htIns(o);
            if (applyOp('/', b, a, o)) htIns(o);
        }
    }
    if (sorted_out) {
        sorted_out->clear();
        sorted_out->reserve(HN + G.size());
        for (int g : G) sorted_out->push_back(S.N[g].v);
        for (u64 v : HT) if (v) sorted_out->push_back(v);
        std::sort(sorted_out->begin(), sorted_out->end());
        sorted_out->erase(std::unique(sorted_out->begin(), sorted_out->end()), sorted_out->end());
    }
}

// ---------- Piecewise Convex ScaleLadder for Hcub Multi-Target Regrowth ----------
struct ScaleLadder {
    u64 vals[8];
    int n = 0;
    int pick_idx[64][3];
    int pick_n[64];

    void build(const Set &S, const std::vector<int> &G) {
        std::vector<u64> tmp;
        tmp.reserve(G.size());
        for (int g : G) if (S.N[g].v > 1) tmp.push_back(S.N[g].v);
        std::sort(tmp.begin(), tmp.end());
        tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
        int m = (int)tmp.size();
        n = 0;
        if (m <= 8) {
            for (int i = 0; i < m; ++i) vals[n++] = tmp[i];
        } else {
            for (int k = 0; k < 8; ++k) {
                int idx = (k * (m - 1)) / 7;
                if (n == 0 || tmp[idx] != vals[n - 1]) vals[n++] = tmp[idx];
            }
        }
        for (int b = 0; b < 64; ++b) {
            pick_n[b] = 0;
            if (n == 0) continue;
            if (n <= 3) {
                for (int i = 0; i < n; ++i) pick_idx[b][pick_n[b]++] = i;
                continue;
            }
            int half = std::max(1, b / 2);
            int b1 = 0, b2 = 0, b3 = 0;
            int d1 = 1000, d2 = 1000, d3 = 1000;
            for (int i = 0; i < n; ++i) {
                int ub = 63 - __builtin_clzll(vals[i]);
                int dh = std::abs(ub - half);
                if (dh < d1) { d2 = d1; b2 = b1; d1 = dh; b1 = i; }
                else if (dh < d2) { d2 = dh; b2 = i; }
                int db = std::abs(ub - b);
                if (db < d3) { d3 = db; b3 = i; }
            }
            pick_idx[b][pick_n[b]++] = b1;
            if (b2 != b1) pick_idx[b][pick_n[b]++] = b2;
            if (b3 != b1 && b3 != b2) pick_idx[b][pick_n[b]++] = b3;
        }
    }

    static inline double psiFromBits(double bits) {
        if (bits <= 12.0) return 1.5 + 0.05 * bits;
        if (bits <= 22.0) return 2.1 + 0.13 * (bits - 12.0);
        return 3.4 + 0.26 * (bits - 22.0);
    }

    inline double psi(const Set &S, u64 z, u64 extra_u = 0) const {
        if (z == 0 || S.find(z) >= 0) return 0.0;
        if (htHas(z)) return 1.0;
        double best_bits = log2Fast(z + 1);
        int b = 63 - __builtin_clzll(z);
        for (int k = 0; k < pick_n[b]; ++k) {
            u64 u = vals[pick_idx[b][k]];
            if (u <= 1 || u > z) continue;
            u64 q = (z + (u >> 1)) / u;
            u64 r = ((u128)q * u >= z) ? (u64)((u128)q * u - z) : (u64)(z - (u128)q * u);
            double v = log2Fast(r + 1) + log2Fast(q + 1);
            if (v < best_bits) best_bits = v;
        }
        if (extra_u > 1 && extra_u <= z) {
            u64 q = (z + (extra_u >> 1)) / extra_u;
            u64 r = ((u128)q * extra_u >= z) ? (u64)((u128)q * extra_u - z) : (u64)(z - (u128)q * extra_u);
            double v = log2Fast(r + 1) + log2Fast(q + 1);
            if (v < best_bits) best_bits = v;
        }
        return psiFromBits(best_bits);
    }

    inline double psiWithOnly(u64 z, u64 extra_u, double base_psi) const {
        if (base_psi <= 1.0 || extra_u <= 1 || extra_u > z) return base_psi;
        u64 q = (z + (extra_u >> 1)) / extra_u;
        u64 r = ((u128)q * extra_u >= z) ? (u64)((u128)q * extra_u - z) : (u64)(z - (u128)q * extra_u);
        double p = psiFromBits(log2Fast(r + 1) + log2Fast(q + 1));
        return (p < base_psi) ? p : base_psi;
    }
};

static inline double evalDivisorSet(const Set &S, u64 t, u64 x, const ScaleLadder &lad, u64 &out_q, u64 &out_r, u64 extra_u = 0) {
    if (x <= 1) return 1e9;
    if (x > (t >> 1)) {
        u64 r = (x >= t) ? (x - t) : (t - x);
        if (r >= (t >> 1)) return 1e9;
        out_q = 1;
        out_r = r;
        if (r == 0) return 0.0;
        if (S.find(r) >= 0) return 1.0;
        if (htHas(r)) return 2.0;
        return 2.5 + 0.22 * log2Fast(r + 1);
    }
    u64 q0 = t / x;
    u64 r0 = t - q0 * x;
    u64 q = q0, r = r0;
    if (r0 > (x >> 1)) {
        u128 prod = (u128)(q0 + 1) * x;
        if (prod <= (u128)LIMIT) {
            q = q0 + 1;
            r = (u64)(prod - t);
        }
    }
    out_q = q;
    out_r = r;
    return 1.0 + (r > 0 ? 1.0 : 0.0) + lad.psi(S, q, extra_u) + lad.psi(S, r, extra_u);
}

// ---------- Order-Guided + Cone-Serialization + Local DFS Rescue Scheduler (<= 48 regs) ----------
static void extractOrigSteps(const Prog &guide, std::unordered_map<u64, int> &orig_step) {
    orig_step.clear();
    u64 R[NR] = {0};
    for (size_t i = 0; i < STARTS.size() && i < NR; ++i) {
        R[i] = STARTS[i];
        orig_step[STARTS[i]] = 0;
    }
    for (size_t s = 0; s < guide.size(); ++s) {
        u64 out = 0;
        int a = guide.p[s][1], b = guide.p[s][2], d = guide.p[s][3];
        if (applyOp(guide.ops[s], R[a], R[b], out)) {
            R[d] = out;
            if (!orig_step.count(out)) orig_step[out] = (int)s + 1;
        }
    }
}

struct AcyclicDAG {
    std::vector<Der> ch;
    std::vector<char> need;
    std::vector<std::vector<int>> usersOf;
    std::vector<uint64_t> tmask;
    std::array<int, 64> init_cone_rem;
    int total = 0;
};

static bool buildAcyclicDAG(const Set &S, const std::vector<int> &pos,
                            const std::unordered_map<u64, int> &orig_step,
                            int jitter_amt, AcyclicDAG &dag, int dag_style = 0) {
    size_t n = S.N.size();
    dag.ch.assign(n, Der{0, -1, -1});
    dag.need.assign(n, 0);
    dag.usersOf.assign(n, {});
    dag.tmask.assign(n, 0ULL);
    dag.init_cone_rem.fill(0);
    dag.total = 0;

    std::vector<int> st;
    for (u64 tv : TARGETS) {
        auto it = S.idx.find(tv);
        if (it == S.idx.end() || !S.N[it->second].alive || pos[it->second] < 0) return false;
        int i = it->second;
        if (!dag.need[i]) { dag.need[i] = 1; st.push_back(i); }
    }
    while (!st.empty()) {
        int i = st.back();
        st.pop_back();
        if (S.N[i].start) continue;
        const Der *best_d = nullptr;
        int bs = std::numeric_limits<int>::max();
        for (const auto &d : S.N[i].ders) {
            if (S.N[d.a].alive && S.N[d.b].alive &&
                pos[d.a] >= 0 && pos[d.b] >= 0 && pos[d.a] < pos[i] && pos[d.b] < pos[i]) {
                int extra_need = (!dag.need[d.a]) + (!dag.need[d.b]);
                bool orig_a = orig_step.count(S.N[d.a].v) > 0;
                bool orig_b = orig_step.count(S.N[d.b].v) > 0;
                int span_pen = (dag_style == 1) ? ((pos[i] - pos[d.a]) + (pos[i] - pos[d.b])) / 4 : 0;
                int sc = extra_need * (dag_style == 2 ? 28 : 16) - (orig_a + orig_b) * 3 + span_pen +
                         (jitter_amt > 0 ? (int)(rng() % jitter_amt) : 0);
                if (sc < bs) { bs = sc; best_d = &d; }
            }
        }
        if (!best_d) return false;
        dag.ch[i] = *best_d;
        for (int u : {best_d->a, best_d->b}) {
            if (!dag.need[u]) { dag.need[u] = 1; st.push_back(u); }
        }
    }
    for (size_t i = S.ns; i < n; ++i) {
        if (!dag.need[i]) continue;
        dag.total++;
        dag.usersOf[dag.ch[i].a].push_back((int)i);
        if (dag.ch[i].b != dag.ch[i].a) dag.usersOf[dag.ch[i].b].push_back((int)i);
    }
    // Propagate exact target ancestor-cone bitmask backward in reverse ORD
    for (size_t ti = 0; ti < TARGETS.size() && ti < 64; ++ti) {
        int i = S.idx.at(TARGETS[ti]);
        dag.tmask[i] |= (1ULL << ti);
    }
    for (int idx = (int)ORD.size() - 1; idx >= 0; --idx) {
        int u = ORD[idx];
        if (u < S.ns || !dag.need[u]) continue;
        uint64_t tm = dag.tmask[u];
        dag.tmask[dag.ch[u].a] |= tm;
        dag.tmask[dag.ch[u].b] |= tm;
        uint64_t m = tm;
        while (m) {
            int ti = __builtin_ctzll(m);
            m &= m - 1;
            dag.init_cone_rem[ti]++;
        }
    }
    return true;
}

struct DfsCtx {
    const Set &S;
    const AcyclicDAG &dag;
    const std::vector<int> &hint_alap;
    std::vector<int> remUses, pend, reg;
    std::vector<u64> node_hash;
    std::array<int, 64> cone_rem;
    std::unordered_set<u64> seen_states;
    int fr[NR];
    int nfree = 0;
    int live = 0;
    int nodes_visited = 0;
    int max_nodes = 6000;
    Prog *out = nullptr;

    bool rec(int step, std::vector<int> &ready, u64 shash) {
        if (step == dag.total) return true;
        if (ready.empty() || nodes_visited >= max_nodes) return false;
        nodes_visited++;

        u64 skey = splitmix64(shash ^ ((u64)step * 0x9e3779b97f4a7c15ULL));
        if (!seen_states.insert(skey).second) return false;

        // Find smallest active target cone for tie-breaking
        int t_focus = -1, min_cone = 1000000;
        for (int ti = 0; ti < (int)TARGETS.size() && ti < 64; ++ti) {
            if (cone_rem[ti] > 0 && cone_rem[ti] < min_cone) {
                min_cone = cone_rem[ti];
                t_focus = ti;
            }
        }

        struct Cand {
            int rpos;
            int sc;
            int grow;
        };
        std::vector<Cand> cands;
        cands.reserve(ready.size());
        for (size_t k = 0; k < ready.size(); ++k) {
            int i = ready[k];
            int a = dag.ch[i].a, b = dag.ch[i].b;
            int freed = (remUses[a] == 1) + (b != a && remUses[b] == 1);
            if (nfree + freed == 0) continue; // Unconditional OOR guard!
            int grow = (dag.usersOf[i].empty() ? 0 : 1) - freed;
            bool in_focus = (t_focus >= 0) && (((dag.tmask[i] >> t_focus) & 1ULL) != 0);
            int sc;
            if (live >= 44 && grow < 0) {
                sc = -300000 + grow * 2000 + (in_focus ? -6000 : 0) + hint_alap[i];
            } else if (live <= 42) {
                sc = (in_focus ? -50000 : 0) + grow * 1200 + (dag.usersOf[i].empty() ? -15000 : 0) + hint_alap[i] * 4;
            } else {
                sc = grow * 18000 + (in_focus ? -16000 : 0) + hint_alap[i] * 8;
            }
            cands.push_back({(int)k, sc, grow});
        }
        if (cands.empty()) return false;

        int branch_lim = (live >= 45) ? 3 : ((live >= 42) ? 2 : 1);
        if ((int)cands.size() > branch_lim) {
            std::partial_sort(cands.begin(), cands.begin() + branch_lim, cands.end(),
                              [](const Cand &x, const Cand &y) { return x.sc < y.sc; });
            cands.resize(branch_lim);
        } else {
            std::sort(cands.begin(), cands.end(),
                      [](const Cand &x, const Cand &y) { return x.sc < y.sc; });
        }

        // Save free-register stack once at this recursion level (192 bytes)
        int saved_fr[NR];
        int saved_nfree = nfree;
        int saved_live = live;
        std::memcpy(saved_fr, fr, sizeof(int) * saved_nfree);

        for (const auto &c : cands) {
            int rpos = c.rpos;
            int i = ready[rpos];
            int a = dag.ch[i].a, b = dag.ch[i].b;
            int ra = reg[a], rb = reg[b];
            int old_rem_a = remUses[a], old_rem_b = remUses[b], old_reg_i = reg[i];

            // Remove i from ready via swap-with-back
            int swapped_back = ready.back();
            ready[rpos] = swapped_back;
            ready.pop_back();

            if (--remUses[a] == 0) { fr[nfree++] = ra; live--; }
            if (b != a && --remUses[b] == 0) { fr[nfree++] = rb; live--; }

            int d = 0;
            if (dag.usersOf[i].empty()) {
                d = fr[nfree - 1];
            } else {
                d = fr[--nfree];
                live++;
            }
            reg[i] = d;
            out->p.push_back({0, ra, rb, d});
            out->ops.push_back(dag.ch[i].op);

            int added_ready = 0;
            for (int u : dag.usersOf[i]) {
                if (--pend[u] == 0) { ready.push_back(u); added_ready++; }
            }
            uint64_t m = dag.tmask[i];
            while (m) { int ti = __builtin_ctzll(m); m &= m - 1; cone_rem[ti]--; }

            if (rec(step + 1, ready, shash ^ node_hash[i])) return true;

            // Exact undo
            m = dag.tmask[i];
            while (m) { int ti = __builtin_ctzll(m); m &= m - 1; cone_rem[ti]++; }
            while (added_ready-- > 0) ready.pop_back();
            for (int u : dag.usersOf[i]) pend[u]++;
            out->p.pop_back();
            out->ops.pop_back();
            reg[i] = old_reg_i;
            remUses[a] = old_rem_a;
            remUses[b] = old_rem_b;
            nfree = saved_nfree;
            live = saved_live;
            std::memcpy(fr, saved_fr, sizeof(int) * saved_nfree);

            // Restore i into ready at exact rpos
            ready.push_back(swapped_back);
            ready[rpos] = i;

            if (nodes_visited >= max_nodes) break;
        }
        return false;
    }
};

static bool dfsRescue48(const Set &S, const std::vector<int> &pos,
                        const std::unordered_map<u64, int> &orig_step,
                        int max_step, Prog &out, int max_nodes_per_dag = 6000) {
    size_t n = S.N.size();
    std::vector<u64> nhash(n);
    for (size_t i = 0; i < n; ++i) nhash[i] = splitmix64((u64)i * 0x517cc1b727220a95ULL + S.N[i].v);

    for (int attempt = 0; attempt < 6; ++attempt) {
        AcyclicDAG dag;
        if (!buildAcyclicDAG(S, pos, orig_step, attempt == 0 ? 0 : 12, dag, attempt % 3)) continue;

        std::vector<int> hint_orig(n, -1), hint_asap(n, 0), hint_alap(n, max_step);
        for (size_t i = 0; i < n; ++i) {
            if (!dag.need[i] && !S.N[i].start) continue;
            if (S.N[i].start) { hint_orig[i] = 0; hint_asap[i] = 0; }
            else {
                auto it = orig_step.find(S.N[i].v);
                if (it != orig_step.end()) hint_orig[i] = it->second;
            }
        }
        for (int u : ORD) {
            if (u < S.ns || !dag.need[u]) continue;
            if (hint_orig[u] >= 0) hint_asap[u] = hint_orig[u];
            else hint_asap[u] = std::max(hint_asap[dag.ch[u].a], hint_asap[dag.ch[u].b]);
        }
        for (int idx = (int)ORD.size() - 1; idx >= 0; --idx) {
            int u = ORD[idx];
            if (u < S.ns || !dag.need[u]) continue;
            if (hint_orig[u] >= 0) hint_alap[u] = hint_orig[u];
            else if (dag.usersOf[u].empty()) hint_alap[u] = hint_asap[u];
            else {
                int mn = max_step;
                for (int v : dag.usersOf[u]) mn = std::min(mn, hint_alap[v]);
                hint_alap[u] = std::max(hint_asap[u], mn);
            }
        }

        DfsCtx ctx{S, dag, hint_alap, std::vector<int>(n, 0), std::vector<int>(n, 0),
                   std::vector<int>(n, -1), nhash, dag.init_cone_rem, {}, {}, 0, 0, 0, max_nodes_per_dag, &out};
        ctx.seen_states.reserve(max_nodes_per_dag * 2);

        for (size_t i = 0; i < n; ++i) ctx.remUses[i] = (int)dag.usersOf[i].size();
        bool used[NR] = {false};
        for (int i = 0; i < S.ns; ++i) { ctx.reg[i] = i; used[i] = true; ctx.live++; }
        for (int r = NR - 1; r >= 0; --r) if (!used[r]) ctx.fr[ctx.nfree++] = r;
        for (int i = 0; i < S.ns; ++i) if (ctx.remUses[i] == 0) { ctx.fr[ctx.nfree++] = ctx.reg[i]; ctx.live--; }

        std::vector<int> ready;
        for (size_t i = S.ns; i < n; ++i) {
            if (!dag.need[i]) continue;
            int a = dag.ch[i].a, b = dag.ch[i].b;
            ctx.pend[i] = (!S.N[a].start) + (b != a && !S.N[b].start);
            if (ctx.pend[i] == 0) ready.push_back((int)i);
        }

        out.p.clear();
        out.ops.clear();
        out.p.reserve(dag.total);
        out.ops.reserve(dag.total);

        if (ctx.rec(0, ready, 0ULL) && verifyProg(out)) return true;
    }
    return false;
}

static bool scheduleRescue48(const Set &S, const Prog &guide, int tries, Prog &out,
                             bool allow_dfs = true, long *dfs_wins_counter = nullptr) {
    if (!closure(S, nullptr, true)) return false;
    size_t n = S.N.size();
    std::vector<int> pos(n, -1);
    for (size_t k = 0; k < ORD.size(); ++k) pos[ORD[k]] = (int)k;

    std::unordered_map<u64, int> orig_step;
    extractOrigSteps(guide, orig_step);
    int max_step = (int)guide.size() + 4;

    AcyclicDAG dag;
    for (int t = 0; t < std::max(1, tries); ++t) {
        if (!buildAcyclicDAG(S, pos, orig_step, (t > 2 ? 12 : 0), dag, (t >= 3 ? (t % 3) : 0))) continue;

        std::vector<int> hint_orig(n, -1), hint_asap(n, 0), hint_alap(n, max_step);
        for (size_t i = 0; i < n; ++i) {
            if (!dag.need[i] && !S.N[i].start) continue;
            if (S.N[i].start) {
                hint_orig[i] = 0;
                hint_asap[i] = 0;
            } else {
                auto it = orig_step.find(S.N[i].v);
                if (it != orig_step.end()) hint_orig[i] = it->second;
            }
        }
        for (int u : ORD) {
            if (u < S.ns || !dag.need[u]) continue;
            if (hint_orig[u] >= 0) hint_asap[u] = hint_orig[u];
            else hint_asap[u] = std::max(hint_asap[dag.ch[u].a], hint_asap[dag.ch[u].b]);
        }
        for (int idx = (int)ORD.size() - 1; idx >= 0; --idx) {
            int u = ORD[idx];
            if (u < S.ns || !dag.need[u]) continue;
            if (hint_orig[u] >= 0) hint_alap[u] = hint_orig[u];
            else if (dag.usersOf[u].empty()) hint_alap[u] = hint_asap[u];
            else {
                int mn = max_step;
                for (int v : dag.usersOf[u]) mn = std::min(mn, hint_alap[v]);
                hint_alap[u] = std::max(hint_asap[u], mn);
            }
        }

        std::vector<int> remUses(n, 0), pend(n, 0), reg(n, -1);
        for (size_t i = 0; i < n; ++i) remUses[i] = (int)dag.usersOf[i].size();
        int fr[NR];
        int nfree = 0;
        bool used[NR] = {false};
        int live = 0;
        for (int i = 0; i < S.ns; ++i) { reg[i] = i; used[i] = true; live++; }
        for (int r = NR - 1; r >= 0; --r) if (!used[r]) fr[nfree++] = r;
        for (int i = 0; i < S.ns; ++i) if (remUses[i] == 0) { fr[nfree++] = reg[i]; live--; }

        std::vector<int> ready;
        for (size_t i = S.ns; i < n; ++i) {
            if (!dag.need[i]) continue;
            int a = dag.ch[i].a, b = dag.ch[i].b;
            pend[i] = (!S.N[a].start) + (b != a && !S.N[b].start);
            if (pend[i] == 0) ready.push_back((int)i);
        }

        auto cone_rem = dag.init_cone_rem;
        out.p.clear();
        out.ops.clear();
        out.p.reserve(dag.total);
        out.ops.reserve(dag.total);
        bool ok = true;
        int mode = t % 8;

        for (int step = 0; step < dag.total; ++step) {
            if (ready.empty()) { ok = false; break; }

            int t_focus = -1;
            if (mode == 5 || mode == 6 || mode == 7) {
                int min_c = 1000000;
                int second_focus = -1, second_c = 1000000;
                for (int ti = 0; ti < (int)TARGETS.size() && ti < 64; ++ti) {
                    int c = cone_rem[ti];
                    if (c > 0) {
                        if (c < min_c) {
                            second_c = min_c; second_focus = t_focus;
                            min_c = c; t_focus = ti;
                        } else if (c < second_c) {
                            second_c = c; second_focus = ti;
                        }
                    }
                }
                if (mode == 6 && second_focus >= 0 && second_c <= min_c + 2 && (rng() & 1)) {
                    t_focus = second_focus;
                }
            }

            int bi = -1;
            int bs = std::numeric_limits<int>::max();
            for (size_t k = 0; k < ready.size(); ++k) {
                int i = ready[k];
                int a = dag.ch[i].a, b = dag.ch[i].b;
                int freed = (remUses[a] == 1) + (b != a && remUses[b] == 1);
                if (nfree + freed == 0) continue; // UNCONDITIONAL OOR Death Guard (even for sink targets)!

                int grow = (dag.usersOf[i].empty() ? 0 : 1) - freed;
                bool is_new = (hint_orig[i] < 0);
                int sc = 0;

                if (t == 0) {
                    // Pure guide_prog order-preserving pass (no forced early reordering of old grow<0 nodes!)
                    sc = hint_alap[i] * 16 + (live >= 47 && grow < 0 ? -300000 + grow * 2000 : 0);
                } else if (mode == 0) {
                    if (live >= 44 && grow < 0) sc = -300000 + grow * 2000 + hint_alap[i];
                    else if (is_new && dag.usersOf[i].empty() && live <= 42) sc = -50000 + hint_alap[i];
                    else sc = hint_alap[i] * 16 + (live >= 43 ? grow * 12000 : 0) + (t >= 8 ? (int)(rng() % 24) : 0);
                } else if (mode == 1) {
                    if (live >= 44 && grow < 0) sc = -300000 + grow * 2000 + hint_asap[i];
                    else if (is_new && dag.usersOf[i].empty() && live <= 42) sc = -50000 + hint_asap[i];
                    else sc = hint_asap[i] * 16 + (live >= 43 ? grow * 12000 : 0) + (t >= 8 ? (int)(rng() % 24) : 0);
                } else if (mode == 2) {
                    int h = (hint_alap[i] + hint_asap[i]) / 2;
                    if (live >= 44 && grow < 0) sc = -300000 + grow * 2000 + h;
                    else if (is_new && dag.usersOf[i].empty() && live <= 42) sc = -50000 + h;
                    else sc = h * 12 + (live >= 42 ? grow * 8000 : grow * 64) + (int)(rng() % 48);
                } else if (mode == 3) {
                    if (live >= 44 && grow < 0) sc = -300000 + grow * 2000 + (int)dag.usersOf[i].size() * 4;
                    else sc = grow * 400 - (dag.usersOf[i].empty() && live <= 42 ? 80 : 0) +
                              (int)dag.usersOf[i].size() * 6 + (int)(rng() % 64);
                } else if (mode == 4) {
                    int min_up = 4;
                    for (int u : dag.usersOf[i]) if (pend[u] < min_up) min_up = pend[u];
                    if (live >= 44 && grow < 0) sc = -300000 + grow * 2000 + min_up * 16;
                    else sc = grow * 500 + min_up * 24 + (int)dag.usersOf[i].size() * 10 + (int)(rng() % 64);
                } else if (mode == 5 || mode == 6) {
                    // Target Cone Serialization: finish smallest uncompleted target cones first!
                    bool in_focus = (t_focus >= 0) && (((dag.tmask[i] >> t_focus) & 1ULL) != 0);
                    int min_c = 100000;
                    uint64_t m = dag.tmask[i];
                    while (m) {
                        int ti = __builtin_ctzll(m);
                        m &= m - 1;
                        if (cone_rem[ti] > 0 && cone_rem[ti] < min_c) min_c = cone_rem[ti];
                    }
                    if (min_c == 100000) min_c = 0;
                    if (live >= 44 && grow < 0) {
                        sc = -300000 + grow * 2000 + (in_focus ? -4000 : 0) + min_c;
                    } else {
                        sc = (in_focus ? -60000 : 0) + min_c * 300 +
                             grow * (live >= 40 ? 15000 : 500) +
                             (dag.usersOf[i].empty() && live <= 42 ? -15000 : 0) +
                             (int)(rng() % (mode == 5 ? 32 : 96));
                    }
                } else {
                    // Mode 7: Hybrid guide_prog ALAP + Target Cone Serialization
                    bool in_focus = (t_focus >= 0) && (((dag.tmask[i] >> t_focus) & 1ULL) != 0);
                    if (live >= 44 && grow < 0) {
                        sc = -300000 + grow * 2000 + (in_focus ? -3000 : 0) + hint_alap[i];
                    } else {
                        sc = hint_alap[i] * 8 + (in_focus ? -20000 : 0) +
                             grow * (live >= 42 ? 12000 : 200) + (int)(rng() % 48);
                    }
                }
                if (sc < bs) { bs = sc; bi = (int)k; }
            }
            if (bi < 0) { ok = false; break; }

            int i = ready[bi];
            ready[bi] = ready.back();
            ready.pop_back();
            int a = dag.ch[i].a, b = dag.ch[i].b;
            int ra = reg[a], rb = reg[b];
            if (--remUses[a] == 0) { fr[nfree++] = ra; live--; }
            if (b != a && --remUses[b] == 0) { fr[nfree++] = rb; live--; }
            int d = 0;
            if (dag.usersOf[i].empty()) {
                if (nfree == 0) { ok = false; break; }
                d = fr[nfree - 1];
            } else {
                if (nfree == 0) { ok = false; break; }
                d = fr[--nfree];
                live++;
            }
            reg[i] = d;
            out.p.push_back({0, ra, rb, d});
            out.ops.push_back(dag.ch[i].op);
            for (int u : dag.usersOf[i]) if (--pend[u] == 0) ready.push_back(u);
            uint64_t m = dag.tmask[i];
            while (m) { int ti = __builtin_ctzll(m); m &= m - 1; cone_rem[ti]--; }
        }

        if (ok && verifyProg(out)) return true;
    }

    if (allow_dfs && dfsRescue48(S, pos, orig_step, max_step, out, 6000)) {
        if (dfs_wins_counter) (*dfs_wins_counter)++;
        return true;
    }
    return false;
}

// ---------- Multi-Target Joint Regrowth (1-op Cover + Target Chaining + Bilinear + Hcub Cumulative + 2-Step + Fallback) ----------
static bool regrowMultiTarget(Set &S, const std::unordered_set<u64> &cut_forbid, int max_add_budget, double deadline = 1e18) {
    closure(S, nullptr, false);
    std::vector<int> G, G_targets, lost, lost_targets;
    std::vector<u64> W_sorted;
    ScaleLadder lad;
    Inv iv[6], iv2[6];
    int hcub_streak = 0;
    size_t prev_lost_t = TARGETS.size() + 1;

    auto inG = [&](u64 v) -> bool {
        int idx = S.find(v);
        return idx >= 0 && idx < (int)GEN.size() && GEN[idx];
    };
    auto inGOrP1 = [&](u64 v) -> bool {
        return v == 0 || inG(v) || htHas(v);
    };
    auto ensureVal = [&](u64 v) -> bool {
        if (v == 0 || v > LIMIT || inG(v)) return false;
        int idx = S.find(v);
        if (idx < 0) {
            addVal(S, v);
            return true;
        }
        deriveAll(S, idx);
        return false;
    };

    for (int step = 0; step < max_add_budget; ++step) {
        if ((step & 7) == 7 && nowSec() >= deadline) return false;

        bool allT = true;
        for (u64 t : TARGETS) {
            auto it = S.idx.find(t);
            if (it == S.idx.end() || !S.N[it->second].alive || !GEN[it->second]) {
                allT = false;
                break;
            }
        }
        if (allT) return true;

        // Ensure all targets are alive in S
        for (u64 t : TARGETS) {
            int ti = S.find(t);
            if (ti < 0) {
                addVal(S, t);
                closure(S, nullptr, false);
            }
        }

        G.clear();
        G_targets.clear();
        lost.clear();
        lost_targets.clear();
        for (size_t i = 0; i < S.N.size(); ++i) {
            if (!S.N[i].alive) continue;
            if (GEN[i]) {
                G.push_back((int)i);
                if (S.N[i].target) G_targets.push_back((int)i);
            } else {
                lost.push_back((int)i);
                if (S.N[i].target) lost_targets.push_back((int)i);
            }
        }
        if (lost_targets.empty()) return closure(S, nullptr, true);
        if (lost_targets.size() < prev_lost_t) {
            prev_lost_t = lost_targets.size();
            hcub_streak = 0;
        }

        buildP1(S, G, nullptr);

        // Refresh derivations if any lost node is directly in P1(G)
        bool refreshed = false;
        for (int y : lost) {
            if (htHas(S.N[y].v)) {
                deriveAll(S, y);
                refreshed = true;
            }
        }
        if (refreshed) {
            closure(S, nullptr, false);
            bool done_now = true;
            for (u64 t : TARGETS) if (!GEN[S.idx.at(t)]) { done_now = false; break; }
            if (done_now) return true;
        }

        // 1) Multi-Target 1-new Helper Set Cover (weighted 3x targets, 1x intermediates)
        std::unordered_map<u64, int> cover_score;
        cover_score.reserve(1024);
        for (int y : lost) {
            u64 yv = S.N[y].v;
            int w_bonus = S.N[y].target ? 3 : 1;
            for (int g : G) {
                int n = invs(yv, S.N[g].v, iv);
                for (int q = 0; q < n; ++q) {
                    u64 z = iv[q].y;
                    if (z >= 1 && z <= LIMIT && !cut_forbid.count(z) && S.find(z) < 0 && !isTabu(z) && htHas(z)) {
                        cover_score[z] += w_bonus;
                    }
                }
            }
        }
        if (!cover_score.empty()) {
            int best_sc = 0, ties = 0;
            u64 best_z = 0;
            for (const auto &kv : cover_score) {
                if (kv.second > best_sc) { best_sc = kv.second; best_z = kv.first; ties = 1; }
                else if (kv.second == best_sc && (int)(rng() % (++ties)) == 0) best_z = kv.first;
            }
            if (best_z) {
                addVal(S, best_z);
                closure(S, nullptr, false);
                continue;
            }
        }

        // Lazily build sorted W = G U P1(G) only when Stage 1 1-op cover misses!
        W_sorted.clear();
        W_sorted.reserve(HN + G.size());
        for (int g : G) W_sorted.push_back(S.N[g].v);
        for (u64 v : HT) if (v) W_sorted.push_back(v);
        std::sort(W_sorted.begin(), W_sorted.end());
        W_sorted.erase(std::unique(W_sorted.begin(), W_sorted.end()), W_sorted.end());

        // 2) Direct Target-to-Target 2-op Composite Offset & Quotient Bridges
        //    Reconstructs T_j = T_i +- w (w in P1), T_j = T_i +- (g o z), T_j = q*T_i +- r, T_j = q*(T_i +- c)
        bool added_tbridge = false;
        if (!G_targets.empty()) {
            int best_cost = 100;
            std::vector<u64> best_adds;
            for (int tj_idx : lost_targets) {
                u64 tj = S.N[tj_idx].v;
                for (int ti_idx : G_targets) {
                    u64 ti = S.N[ti_idx].v;
                    if (ti == tj) continue;
                    u64 diff = (tj > ti) ? (tj - ti) : (ti - tj);

                    // 2a) T_j = T_i +- diff, with diff in P1(G)
                    if (diff >= 1 && diff <= LIMIT && !cut_forbid.count(diff) && !inG(diff) && htHas(diff)) {
                        if (1 < best_cost) { best_cost = 1; best_adds = {diff}; }
                        continue;
                    }

                    // 2b) T_j = T_i +- (g o z), with g in G, z in P1(G) (2 added nodes)
                    if (best_cost > 2 && diff >= 2 && !cut_forbid.count(diff)) {
                        for (int g : G) {
                            int n = invs(diff, S.N[g].v, iv);
                            for (int q = 0; q < n; ++q) {
                                u64 z = iv[q].y;
                                if (z >= 1 && z <= LIMIT && !cut_forbid.count(z) && !isTabu(z) && !inG(z) && htHas(z)) {
                                    best_cost = 2;
                                    best_adds = {z, diff};
                                    break;
                                }
                            }
                            if (best_cost <= 2) break;
                        }
                    }

                    // 2c) Quotient target bridge: T_j = q*T_i +- r OR T_j = q*(T_i +- c)
                    if (tj > ti && ti >= 2 && best_cost > 2) {
                        u64 q0 = (tj + (ti >> 1)) / ti;
                        for (u64 q : {q0 > 2 ? q0 - 1 : 2ULL, q0, q0 + 1}) {
                            if (q < 2) continue;
                            bool q_in = inG(q);
                            if (!q_in && !htHas(q)) continue;
                            u128 prod128 = (u128)q * (u128)ti;
                            if (prod128 <= (u128)LIMIT) {
                                u64 prod = (u64)prod128;
                                u64 rem = (prod >= tj) ? (prod - tj) : (tj - prod);
                                if (inGOrP1(rem) && !cut_forbid.count(prod)) {
                                    std::vector<u64> adds;
                                    if (!q_in) adds.push_back(q);
                                    if (rem > 0 && !inG(rem)) adds.push_back(rem);
                                    if (prod != tj && !inG(prod)) adds.push_back(prod);
                                    if (!adds.empty() && (int)adds.size() < best_cost) {
                                        best_cost = (int)adds.size();
                                        best_adds = std::move(adds);
                                    }
                                }
                            }
                            // T_j = q * (T_i +- c) (e.g., T10 = 2310 * (T1 - 2309))
                            if (tj % q == 0) {
                                u64 inner = tj / q;
                                if (inner != ti) {
                                    u64 c = (inner > ti) ? (inner - ti) : (ti - inner);
                                    if (inGOrP1(c) && !cut_forbid.count(inner)) {
                                        std::vector<u64> adds;
                                        if (!q_in) adds.push_back(q);
                                        if (!inG(c)) adds.push_back(c);
                                        if (!inG(inner)) adds.push_back(inner);
                                        if (!adds.empty() && (int)adds.size() < best_cost) {
                                            best_cost = (int)adds.size();
                                            best_adds = std::move(adds);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 2d) Bilinear target difference: diff = g * w +- r (e.g., T#27 = T#21 + a*b + c)
                    if (best_cost > 3 && diff >= 8 && !cut_forbid.count(diff)) {
                        size_t glim = std::min<size_t>(G.size(), 36);
                        for (size_t gi = 0; gi < glim; ++gi) {
                            u64 gv = S.N[G[gi]].v;
                            if (gv < 2 || gv >= diff) continue;
                            u64 q = diff / gv;
                            auto it = std::lower_bound(W_sorted.begin(), W_sorted.end(), q);
                            int p = (int)(it - W_sorted.begin());
                            int lo = std::max(0, p - 3), hi = std::min((int)W_sorted.size() - 1, p + 3);
                            for (int wi = lo; wi <= hi; ++wi) {
                                u64 wv = W_sorted[wi];
                                if (wv < 2) continue;
                                u128 prod128 = (u128)gv * (u128)wv;
                                if (prod128 > (u128)LIMIT) break;
                                u64 prod = (u64)prod128;
                                u64 rem = (prod >= diff) ? (prod - diff) : (diff - prod);
                                if (!inGOrP1(rem)) continue;
                                if (cut_forbid.count(prod)) continue;
                                std::vector<u64> adds;
                                if (!inG(wv)) adds.push_back(wv);
                                if (rem > 0 && !inG(rem)) adds.push_back(rem);
                                if (prod != diff && !inG(prod)) adds.push_back(prod);
                                if (!inG(diff)) adds.push_back(diff);
                                if (!adds.empty() && (int)adds.size() < best_cost && step + (int)adds.size() <= max_add_budget) {
                                    best_cost = (int)adds.size();
                                    best_adds = std::move(adds);
                                }
                            }
                        }
                    }
                }
            }
            if (!best_adds.empty() && step + (int)best_adds.size() <= max_add_budget) {
                for (size_t k = 0; k < best_adds.size(); ++k) {
                    if (ensureVal(best_adds[k]) && k > 0) step++;
                }
                added_tbridge = true;
            }
        }
        if (added_tbridge) {
            closure(S, nullptr, false);
            continue;
        }

        // 3) Multi-Target Bilinear Near-Miss (y = g * w +- r, g in G, w in W, r in G U P1(G))
        bool added_bilinear = false;
        {
            std::vector<int> scan_list = lost_targets;
            for (int y : lost) {
                if (!S.N[y].target && scan_list.size() < lost_targets.size() + 6) scan_list.push_back(y);
            }
            std::vector<int> Gs = G;
            std::shuffle(Gs.begin(), Gs.end(), rng);
            size_t glim = std::min<size_t>(Gs.size(), 52);

            int best_adds_cnt = 100;
            std::vector<u64> best_adds;
            for (int y : scan_list) {
                u64 yv = S.N[y].v;
                if (yv < 8) continue;
                for (size_t gi = 0; gi < glim; ++gi) {
                    u64 gv = S.N[Gs[gi]].v;
                    if (gv < 2 || gv >= yv) continue;
                    u64 q = yv / gv;
                    auto it = std::lower_bound(W_sorted.begin(), W_sorted.end(), q);
                    int p = (int)(it - W_sorted.begin());
                    int lo = std::max(0, p - 5), hi = std::min((int)W_sorted.size() - 1, p + 5);
                    for (int wi = lo; wi <= hi; ++wi) {
                        u64 wv = W_sorted[wi];
                        if (wv < 2) continue;
                        u128 prod128 = (u128)gv * (u128)wv;
                        if (prod128 > (u128)LIMIT) break;
                        u64 prod = (u64)prod128;
                        u64 rem = (prod >= yv) ? (prod - yv) : (yv - prod);
                        if (!inGOrP1(rem)) continue;
                        if (cut_forbid.count(prod)) continue;
                        std::vector<u64> adds;
                        if (!inG(wv)) adds.push_back(wv);
                        if (rem > 0 && !inG(rem)) adds.push_back(rem);
                        if (prod != yv && !inG(prod)) adds.push_back(prod);
                        if (!adds.empty() && (int)adds.size() < best_adds_cnt && step + (int)adds.size() <= max_add_budget) {
                            best_adds_cnt = (int)adds.size();
                            best_adds = std::move(adds);
                            if (best_adds_cnt == 1) break;
                        }
                    }
                    if (best_adds_cnt == 1) break;
                }
                if (best_adds_cnt == 1) break;
            }
            if (!best_adds.empty()) {
                for (size_t k = 0; k < best_adds.size(); ++k) {
                    if (ensureVal(best_adds[k]) && k > 0) step++;
                }
                added_bilinear = true;
            }
        }
        if (added_bilinear) {
            closure(S, nullptr, false);
            continue;
        }

        // 4) Hcub Multi-Target Cumulative Convex Bit-Cost Reduction (bounded streak so we never stall without closing!)
        bool added_hcub = false;
        if (hcub_streak < 2 && lost_targets.size() >= 2) {
            lad.build(S, G);
            struct Goal { u64 val; double w; };
            std::vector<Goal> goals;
            goals.reserve(lost_targets.size() + 12);
            for (int y : lost_targets) goals.push_back({S.N[y].v, 1.0});
            // Include smallest pairwise target differences |T_j - T_i| with already-generated targets
            if (!G_targets.empty()) {
                std::vector<u64> diffs;
                for (int y : lost_targets) {
                    u64 tj = S.N[y].v;
                    u64 best_d = ~0ULL;
                    for (int g : G_targets) {
                        u64 ti = S.N[g].v;
                        u64 d = (tj > ti) ? (tj - ti) : (ti - tj);
                        if (d > 1 && d < best_d) best_d = d;
                    }
                    if (best_d < (tj >> 1)) diffs.push_back(best_d);
                }
                std::sort(diffs.begin(), diffs.end());
                diffs.erase(std::unique(diffs.begin(), diffs.end()), diffs.end());
                for (size_t k = 0; k < std::min<size_t>(diffs.size(), 10); ++k) {
                    goals.push_back({diffs[k], 0.55});
                }
            }

            int ng = (int)goals.size();
            std::vector<double> base_E(ng, 1e9), base_qp(ng, 0.0), base_rp(ng, 0.0);
            std::vector<u64> best_q(ng, 0), best_r(ng, 0);
            for (int f = 0; f < ng; ++f) {
                u64 yv = goals[f].val;
                for (int g : G) {
                    u64 q = 0, r = 0;
                    double e = evalDivisorSet(S, yv, S.N[g].v, lad, q, r);
                    if (e < base_E[f]) {
                        base_E[f] = e;
                        best_q[f] = q;
                        best_r[f] = r;
                    }
                }
                if (base_E[f] > 1e8) base_E[f] = 1.5 + 0.22 * log2Fast(yv + 1);
                base_qp[f] = lad.psi(S, best_q[f]);
                base_rp[f] = lad.psi(S, best_r[f]);
            }

            // Build diverse candidate pool of P1(G) values (exact quotients/remainders + log-stratified sample)
            std::vector<u64> p1_cands;
            p1_cands.reserve(384);
            std::unordered_set<u64> seen_c;
            auto pushCand = [&](u64 z) {
                if (z <= 1 || z > LIMIT || S.find(z) >= 0 || cut_forbid.count(z) || isTabu(z)) return;
                if (seen_c.insert(z).second) p1_cands.push_back(z);
            };
            for (int f = 0; f < ng; ++f) {
                if (htHas(best_q[f])) pushCand(best_q[f]);
                if (htHas(best_r[f])) pushCand(best_r[f]);
            }
            if (!W_sorted.empty()) {
                size_t ws = W_sorted.size();
                size_t want = 320;
                if (ws <= want) {
                    for (u64 z : W_sorted) pushCand(z);
                } else {
                    for (size_t k = 0; k < want; ++k) {
                        size_t idx = (k * ws) / want + (rng() % std::max<size_t>(1, ws / want));
                        if (idx < ws) pushCand(W_sorted[idx]);
                    }
                }
            }

            struct Scored { double gain; u64 z; };
            std::array<Scored, 3> top3 = {{{0.0, 0}, {0.0, 0}, {0.0, 0}}};
            for (u64 z : p1_cands) {
                double gain = 0.0;
                for (int f = 0; f < ng; ++f) {
                    u64 yv = goals[f].val;
                    u64 q = 0, r = 0;
                    double ez = evalDivisorSet(S, yv, z, lad, q, r, z);
                    double g1 = (ez < base_E[f]) ? (base_E[f] - ez) : 0.0;
                    double nq = lad.psiWithOnly(best_q[f], z, base_qp[f]);
                    double nr = lad.psiWithOnly(best_r[f], z, base_rp[f]);
                    double g2 = 0.5 * std::max(0.0, (base_qp[f] + base_rp[f]) - (nq + nr));
                    gain += goals[f].w * (g1 + g2);
                }
                if (gain > top3[2].gain) {
                    top3[2] = {gain, z};
                    if (top3[2].gain > top3[1].gain) std::swap(top3[2], top3[1]);
                    if (top3[1].gain > top3[0].gain) std::swap(top3[1], top3[0]);
                }
            }
            double min_gain = std::max(1.0, 0.35 * (double)lost_targets.size());
            if (top3[0].z != 0 && top3[0].gain > min_gain) {
                u64 pick = top3[0].z;
                int r100 = (int)(rng() % 100);
                if (r100 >= 65 && r100 < 90 && top3[1].z != 0 && top3[1].gain > 0.7 * top3[0].gain) pick = top3[1].z;
                else if (r100 >= 90 && top3[2].z != 0 && top3[2].gain > 0.6 * top3[0].gain) pick = top3[2].z;
                addVal(S, pick);
                hcub_streak++;
                added_hcub = true;
            }
        }
        if (added_hcub) {
            closure(S, nullptr, false);
            continue;
        }
        // Ensure ScaleLadder is built for Stage 6 even if Stage 4 was skipped
        lad.build(S, G);

        // 5) 2-Step Chain Regrowth (z1 in P1(G) -> z2 = z1 o g -> y = z2 o w)
        bool added_d2 = false;
        long bud = 24000;
        std::vector<int> Gs = G;
        std::shuffle(Gs.begin(), Gs.end(), rng);
        for (int y : lost_targets) {
            u64 yv = S.N[y].v;
            for (int w : Gs) {
                int n = invs(yv, S.N[w].v, iv);
                for (int q = 0; q < n && !added_d2; ++q) {
                    u64 z2 = iv[q].y;
                    if (!z2 || z2 > LIMIT || cut_forbid.count(z2) || S.find(z2) >= 0 || isTabu(z2)) continue;
                    for (int g : Gs) {
                        int m = invs(z2, S.N[g].v, iv2);
                        bud -= m;
                        for (int r = 0; r < m; ++r) {
                            u64 z1 = iv2[r].y;
                            if (z1 && z1 <= LIMIT && z1 != z2 && !cut_forbid.count(z1) && S.find(z1) < 0 && htHas(z1)) {
                                addVal(S, z1);
                                addVal(S, z2);
                                step++;
                                added_d2 = true;
                                break;
                            }
                        }
                        if (added_d2 || bud < 0) break;
                    }
                }
                if (added_d2 || bud < 0) break;
            }
            if (added_d2 || bud < 0) break;
        }
        if (added_d2) {
            closure(S, nullptr, false);
            continue;
        }

        // 6) Nearest-Bilinear Subgoal Decomposition (closes any 55-bit target in 3-5 ops instead of 35 binary doublings!)
        //    Find best (g in G, w in W) minimizing residual cost psi(|t_need - g*w|), emit w & g*w, and add residual r to S!
        //    (Pick smallest ungenerated lost node first so subgoals resolve bottom-up immediately!)
        u64 t_need = ~0ULL;
        for (int y : lost) {
            if (!S.N[y].target && S.N[y].v < t_need) t_need = S.N[y].v;
        }
        if (t_need == ~0ULL) {
            for (int y : lost_targets) {
                if (S.N[y].v < t_need) t_need = S.N[y].v;
            }
        }
        if (t_need == ~0ULL) break;

        // First check if a close generated target or value gives a much smaller additive residual
        u64 best_sub_w = 0, best_sub_prod = 0, best_sub_r = 0;
        double best_sub_cost = 1e18;
        int best_sub_kind = 0; // 1 = bilinear (g*w +- r), 2 = additive (g +- r)

        for (int g : G) {
            u64 gv = S.N[g].v;
            if (gv == t_need) continue;
            u64 diff = (gv > t_need) ? (gv - t_need) : (t_need - gv);
            if (diff < (t_need >> 2) && diff >= 1 && !cut_forbid.count(diff)) {
                double sc = 1.0 + lad.psi(S, diff);
                if (sc < best_sub_cost) {
                    best_sub_cost = sc;
                    best_sub_r = diff;
                    best_sub_kind = 2;
                }
            }
            if (gv >= 2 && gv < t_need && !W_sorted.empty()) {
                u64 q = t_need / gv;
                auto it = std::lower_bound(W_sorted.begin(), W_sorted.end(), q);
                int p = (int)(it - W_sorted.begin());
                int lo = std::max(0, p - 2), hi = std::min((int)W_sorted.size() - 1, p + 2);
                for (int wi = lo; wi <= hi; ++wi) {
                    u64 wv = W_sorted[wi];
                    if (wv < 2 || cut_forbid.count(wv)) continue;
                    u128 prod128 = (u128)gv * (u128)wv;
                    if (prod128 > (u128)LIMIT) break;
                    u64 prod = (u64)prod128;
                    if (cut_forbid.count(prod)) continue;
                    u64 rem = (prod >= t_need) ? (prod - t_need) : (t_need - prod);
                    if (rem >= (t_need >> 1)) continue; // must make genuine progress!
                    double sc = (S.find(wv) < 0 ? 1.0 : 0.0) + (prod != t_need ? 1.0 : 0.0) +
                                (rem > 0 ? lad.psi(S, rem) : 0.0);
                    if (sc < best_sub_cost) {
                        best_sub_cost = sc;
                        best_sub_w = wv;
                        best_sub_prod = prod;
                        best_sub_r = rem;
                        best_sub_kind = 1;
                    }
                }
            }
        }

        if (best_sub_kind == 1 && best_sub_prod >= 1 && best_sub_prod <= LIMIT) {
            bool did_any = false;
            if (!inG(best_sub_w) && step < max_add_budget) {
                if (ensureVal(best_sub_w)) step++;
                did_any = true;
            }
            if (best_sub_prod != t_need && !inG(best_sub_prod) && step < max_add_budget) {
                if (ensureVal(best_sub_prod)) step++;
                did_any = true;
            }
            if (best_sub_r >= 1 && !inG(best_sub_r) && !cut_forbid.count(best_sub_r) && step < max_add_budget) {
                ensureVal(best_sub_r);
                did_any = true;
            }
            if (did_any) {
                closure(S, nullptr, false);
                continue;
            }
        } else if (best_sub_kind == 2 && best_sub_r >= 1 && !inG(best_sub_r)) {
            ensureVal(best_sub_r);
            closure(S, nullptr, false);
            continue;
        }

        // Last-resort guaranteed binary-doubling fallback
        u64 best_g = 1;
        for (int g : G) {
            u64 v = S.N[g].v;
            if (v >= 1 && v < t_need && v > best_g) best_g = v;
        }
        if (!inG(1ULL) && !G.empty()) {
            ensureVal(1ULL);
            closure(S, nullptr, false);
            continue;
        }
        u64 nxt = (best_g <= (t_need >> 1)) ? (best_g + best_g) : (t_need - best_g);
        if (nxt >= 1 && nxt <= LIMIT && !inG(nxt)) {
            ensureVal(nxt);
            closure(S, nullptr, false);
            continue;
        }
        break;
    }
    return closure(S, nullptr, true);
}

// ---------- 3-Phase Deep Ruin Shockwaves ----------

// Forward declaration for post-ruin tight compression
static bool tryKforKMinus1(Set &S, int k_kill, double deadline);

// Phase A: Prefix Toolkit Cut (45-75% / upper-layer ruin), preserving top 30%-68% of ORD + core_set anchors
static bool ruinPhaseA_PrefixCut(Set &S, int shock_slack, std::vector<u64> &killed_mults, double deadline) {
    if (!closure(S, nullptr, true)) return false;
    int start_na = S.nalive;
    if (start_na < 10) return false;

    // Spectrum: deep prefix cut (30%..52% kept) and upper-layer teardown (52%..74% kept)
    int keep_pct = (rng() % 3 == 0) ? (30 + (int)(rng() % 23)) : (52 + (int)(rng() % 23));
    size_t keep_k = std::max<size_t>(S.ns + 4, (ORD.size() * (size_t)keep_pct) / 100);
    size_t core_lim = (ORD.size() * 75) / 100;

    std::unordered_set<u64> forbid;
    int killed = 0;
    for (size_t k = keep_k; k < ORD.size(); ++k) {
        int u = ORD[k];
        if (u < S.ns || !S.N[u].alive || S.N[u].target) continue;
        if (k < core_lim && CORE_SET.count(S.N[u].v)) continue;
        bool mult = isMultHub(S, u);
        if (!mult && (rng() % 100) < 35) continue;
        if (mult) {
            forbid.insert(S.N[u].v);
            killed_mults.push_back(S.N[u].v);
        }
        killVal(S, u);
        killed++;
    }
    if (killed < 3) return false;

    closure(S, nullptr, false);
    int dropped = 0;
    for (size_t i = S.ns; i < S.N.size(); ++i) {
        if (S.N[i].alive && !S.N[i].target && !GEN[i] && (rng() % 100) < 35) {
            if (isMultHub(S, (int)i)) killed_mults.push_back(S.N[i].v);
            killVal(S, (int)i);
            dropped++;
        }
    }

    int budget = std::max(72, 2 * (killed + dropped) + shock_slack + 32);
    if (!regrowMultiTarget(S, forbid, budget, deadline)) return false;
    pruneUngen(S);
    knockout(S);
    if (S.nalive > start_na + shock_slack && S.nalive <= start_na + shock_slack + 10) {
        for (int p = 0; p < 6 && S.nalive > start_na + shock_slack && nowSec() < deadline; ++p) {
            Set tmp = S;
            if (tryKforKMinus1(tmp, 2, deadline) && tmp.nalive < S.nalive) S = std::move(tmp);
        }
    }
    return S.nalive <= start_na + shock_slack;
}

// Phase B: Long-Lifespan / Register-Wall {*, /} Multiplicative Hub Cluster Ruin (25-45% ruin)
static bool ruinPhaseB_LifespanMultCluster(Set &S, int ruin_pct, int shock_slack, std::vector<u64> &killed_mults, double deadline) {
    if (!closure(S, nullptr, true)) return false;
    int start_na = S.nalive;
    size_t n = S.N.size();
    std::vector<int> pos(n, -1);
    for (size_t k = 0; k < ORD.size(); ++k) pos[ORD[k]] = (int)k;

    std::vector<int> max_user_pos(n, -1);
    std::vector<std::vector<int>> users_of(n);
    for (size_t i = S.ns; i < n; ++i) {
        if (!S.N[i].alive || pos[i] < 0) continue;
        for (const auto &d : S.N[i].ders) {
            if (S.N[d.a].alive && S.N[d.b].alive && pos[d.a] < pos[i] && pos[d.b] < pos[i]) {
                users_of[d.a].push_back((int)i);
                if (d.b != d.a) users_of[d.b].push_back((int)i);
                if (pos[i] > max_user_pos[d.a]) max_user_pos[d.a] = pos[i];
                if (pos[i] > max_user_pos[d.b]) max_user_pos[d.b] = pos[i];
                break;
            }
        }
    }

    std::vector<std::pair<int, int>> mult_spans;
    int n_hubs = 0;
    size_t min_seed_pos = (ORD.size() * 35) / 100;
    for (size_t i = S.ns; i < n; ++i) {
        if (!S.N[i].alive || S.N[i].target || pos[i] < 0) continue;
        n_hubs++;
        if (isMultHub(S, (int)i) && (size_t)pos[i] >= min_seed_pos) {
            int sp = (max_user_pos[i] > pos[i]) ? (max_user_pos[i] - pos[i]) : 1;
            mult_spans.push_back({sp, (int)i});
        }
    }
    if (n_hubs < 6) return false;

    int eff_pct = std::max(8, std::min(35, ruin_pct - 16 + (int)(rng() % 19) - 9));
    int k_kill = (rng() & 1)
        ? (4 + (int)(rng() % 6))
        : std::max(6, std::min(18, (n_hubs * eff_pct) / 100));

    std::sort(mult_spans.begin(), mult_spans.end(), std::greater<std::pair<int, int>>());
    std::vector<int> cut;
    std::vector<char> in_cut(n, 0);
    if (!mult_spans.empty()) {
        size_t top_k = std::min<size_t>(mult_spans.size(), std::max<size_t>(8, mult_spans.size() / 2));
        int s1 = mult_spans[rng() % top_k].second;
        cut.push_back(s1);
        in_cut[s1] = 1;
    } else {
        for (size_t i = S.ns; i < n; ++i) {
            if (S.N[i].alive && !S.N[i].target) { cut.push_back((int)i); in_cut[i] = 1; break; }
        }
    }

    for (int step = 1; step < k_kill; ++step) {
        std::vector<int> up_nb;
        for (int c : cut) {
            for (int u : users_of[c]) {
                if (u >= S.ns && S.N[u].alive && !S.N[u].target && !in_cut[u]) up_nb.push_back(u);
            }
        }
        int pick = -1;
        if (!up_nb.empty()) {
            pick = up_nb[rng() % up_nb.size()];
        } else {
            for (const auto &kv : mult_spans) {
                if (!in_cut[kv.second]) { pick = kv.second; break; }
            }
        }
        if (pick < 0) break;
        cut.push_back(pick);
        in_cut[pick] = 1;
    }

    std::unordered_set<u64> forbid;
    for (int u : cut) {
        forbid.insert(S.N[u].v);
        if (isMultHub(S, u)) killed_mults.push_back(S.N[u].v);
        killVal(S, u);
    }
    closure(S, nullptr, false);
    int dropped = 0;
    for (size_t i = S.ns; i < n; ++i) {
        if (S.N[i].alive && !S.N[i].target && !GEN[i] && (rng() % 100) < 35) {
            if (isMultHub(S, (int)i)) killed_mults.push_back(S.N[i].v);
            killVal(S, (int)i);
            dropped++;
        }
    }

    int budget = std::max(60, 2 * ((int)cut.size() + dropped) + shock_slack + 24);
    if (!regrowMultiTarget(S, forbid, budget, deadline)) return false;
    pruneUngen(S);
    knockout(S);
    if (S.nalive > start_na + shock_slack && S.nalive <= start_na + shock_slack + 10) {
        for (int p = 0; p < 6 && S.nalive > start_na + shock_slack && nowSec() < deadline; ++p) {
            Set tmp = S;
            if (tryKforKMinus1(tmp, 2, deadline) && tmp.nalive < S.nalive) S = std::move(tmp);
        }
    }
    return S.nalive <= start_na + shock_slack;
}

// Phase C: Multi-Lineage Correlated Sub-Cone Transplant (4..12 targets) + Protected Thm5 Knockout
static bool ruinPhaseC_TransplantSubCone(Set &S, const Set &donor, int shock_slack,
                                         std::vector<u64> &killed_mults, double deadline) {
    if (TARGETS.size() < 4 || TARGETS.size() > 64) return false;
    int start_na = S.nalive;

    // 1. Build acyclic DAG of donor & compute donor target cone masks
    if (!closure(donor, nullptr, true)) return false;
    std::vector<int> pos_d(donor.N.size(), -1);
    for (size_t k = 0; k < ORD.size(); ++k) pos_d[ORD[k]] = (int)k;
    std::unordered_map<u64, int> empty_step;
    AcyclicDAG dag_d;
    if (!buildAcyclicDAG(donor, pos_d, empty_step, 4, dag_d)) return false;

    // 2. Pick a correlated target subset T_sub of size 4..12 from donor (prefer compact cones!)
    int k_lo = std::min<int>(4, (int)TARGETS.size() - 1);
    int k_hi = std::min<int>(10, (int)TARGETS.size() - 1);
    int k_want = k_lo + (int)(rng() % std::max(1, k_hi - k_lo + 1));

    uint64_t tsub_mask = 0ULL;
    std::vector<std::pair<int, uint64_t>> hub_masks;
    for (size_t i = donor.ns; i < donor.N.size(); ++i) {
        if (!dag_d.need[i] || donor.N[i].target) continue;
        int pc = __builtin_popcountll(dag_d.tmask[i]);
        if (pc >= k_lo && pc <= k_hi) hub_masks.push_back({pc, dag_d.tmask[i]});
    }
    if (!hub_masks.empty()) {
        // Favor smaller-to-medium sub-cones (4..8 targets) so grafting collapses cleanly within +8..+12!
        std::sort(hub_masks.begin(), hub_masks.end());
        size_t lim = std::min<size_t>(hub_masks.size(), std::max<size_t>(4, hub_masks.size() / 2));
        tsub_mask = hub_masks[rng() % lim].second;
    } else {
        int t0 = (int)(rng() % TARGETS.size());
        tsub_mask = (1ULL << t0);
        std::vector<std::pair<int, int>> ov;
        for (int ti = 0; ti < (int)TARGETS.size(); ++ti) {
            if (ti == t0) continue;
            int shared = 0;
            uint64_t both = (1ULL << t0) | (1ULL << ti);
            for (size_t i = donor.ns; i < donor.N.size(); ++i) {
                if (dag_d.need[i] && (dag_d.tmask[i] & both) == both) shared++;
            }
            ov.push_back({shared, ti});
        }
        std::sort(ov.begin(), ov.end(), std::greater<std::pair<int, int>>());
        for (int j = 0; j < k_want - 1 && j < (int)ov.size(); ++j) {
            tsub_mask |= (1ULL << ov[j].second);
        }
    }

    // 3. Collect donor_cone values for T_sub
    std::vector<u64> donor_cone;
    for (size_t i = donor.ns; i < donor.N.size(); ++i) {
        if (dag_d.need[i] && (dag_d.tmask[i] & tsub_mask) != 0ULL && !donor.N[i].target) {
            donor_cone.push_back(donor.N[i].v);
        }
    }
    if (donor_cone.empty()) return false;

    // 4. Build acyclic DAG of S and kill T_sub-exclusive (and optionally semi-shared) non-target ancestors in S
    if (!closure(S, nullptr, true)) return false;
    std::vector<int> pos_s(S.N.size(), -1);
    for (size_t k = 0; k < ORD.size(); ++k) pos_s[ORD[k]] = (int)k;
    AcyclicDAG dag_s;
    if (!buildAcyclicDAG(S, pos_s, empty_step, 4, dag_s)) return false;

    bool cut_semishared = (rng() % 100) < 65;
    std::unordered_set<u64> forbid;
    int killed = 0;
    for (size_t i = S.ns; i < S.N.size(); ++i) {
        if (!S.N[i].alive || S.N[i].target || !dag_s.need[i]) continue;
        uint64_t tm = dag_s.tmask[i];
        if (tm == 0ULL) continue;
        int in_sub = __builtin_popcountll(tm & tsub_mask);
        int tot_u = __builtin_popcountll(tm);
        bool kill_me = (in_sub == tot_u) ||
                       (cut_semishared && in_sub * 10 >= tot_u * 6 && !CORE_SET.count(S.N[i].v));
        if (kill_me) {
            if (isMultHub(S, (int)i)) {
                forbid.insert(S.N[i].v);
                killed_mults.push_back(S.N[i].v);
            }
            killVal(S, (int)i);
            killed++;
        }
    }

    // 5. Inject donor_cone into S (protecting only a subset or full donor_cone in first pass)
    std::vector<int> prot_donor;
    prot_donor.reserve(donor_cone.size());
    int new_injected = 0;
    for (u64 v : donor_cone) {
        bool existed = (S.find(v) >= 0);
        int idx = addVal(S, v);
        if (idx >= 0) {
            prot_donor.push_back(idx);
            if (!existed) new_injected++;
        }
    }
    if (new_injected == 0 && killed == 0) return false;

    // 6. Close any remaining targets if semi-shared hubs were torn down
    if (!closure(S, nullptr, true)) {
        if (!regrowMultiTarget(S, forbid, 24, deadline)) return false;
    }
    pruneUngen(S);
    knockout(S, prot_donor);
    knockout(S);
    return S.nalive <= start_na + shock_slack;
}

// ---------- Inner 24-Step Compression & 1-for-2 / 2-for-3 Polish After Shockwave ----------
static bool tryKforKMinus1(Set &S, int k_kill, double deadline) {
    std::vector<int> hubs;
    for (size_t i = S.ns; i < S.N.size(); ++i) {
        if (S.N[i].alive && !S.N[i].target) hubs.push_back((int)i);
    }
    if ((int)hubs.size() < k_kill) return false;

    std::unordered_set<u64> forbid;
    std::vector<int> cut{hubs[rng() % hubs.size()]};
    for (int c = 1; c < k_kill; ++c) {
        std::vector<int> nb;
        int last = cut.back();
        for (const auto &d : S.N[last].ders) {
            for (int u : {d.a, d.b}) if (u >= S.ns && S.N[u].alive && !S.N[u].target) nb.push_back(u);
        }
        for (size_t y = S.ns; y < S.N.size(); ++y) {
            if (S.N[y].alive && !S.N[y].target) {
                for (const auto &d : S.N[y].ders) if (d.a == last || d.b == last) { nb.push_back((int)y); break; }
            }
        }
        nb.erase(std::remove_if(nb.begin(), nb.end(), [&](int u) {
            return std::find(cut.begin(), cut.end(), u) != cut.end();
        }), nb.end());
        if (nb.empty()) break;
        cut.push_back(nb[rng() % nb.size()]);
    }
    if ((int)cut.size() < 2) return false;
    for (int u : cut) {
        forbid.insert(S.N[u].v);
        killVal(S, u);
    }
    int tight_bud = (int)cut.size() - 1;
    if (!regrowMultiTarget(S, forbid, tight_bud, deadline)) return false;
    pruneUngen(S);
    knockout(S);
    return true;
}

static bool tryBilinearInject(Set &S) {
    std::vector<int> al, nonS;
    for (size_t i = 0; i < S.N.size(); ++i) {
        if (S.N[i].alive) {
            al.push_back((int)i);
            if ((int)i >= S.ns) nonS.push_back((int)i);
        }
    }
    if (nonS.empty() || al.size() < 2) return false;
    int y = nonS[rng() % nonS.size()];
    u64 t = S.N[y].v;
    for (int tr = 0; tr < 36; ++tr) {
        u64 A = S.N[al[rng() % al.size()]].v;
        if (A < 2 || A >= t) continue;
        u64 q = t / A;
        for (u64 B : {q, q + 1}) {
            if (B < 2 || S.find(B) < 0) continue;
            u128 P128 = (u128)A * (u128)B;
            if (P128 > (u128)LIMIT || (u64)P128 == t) continue;
            u64 p = (u64)P128;
            u64 R = (p > t) ? (p - t) : (t - p);
            if (R == 0 || isTabu(p)) continue;
            bool pIn = (S.find(p) >= 0), rIn = (S.find(R) >= 0);
            if (pIn && rIn) continue;
            bool r_der = rIn;
            if (!r_der) {
                Inv iv[6];
                for (int g : al) {
                    int n = invs(R, S.N[g].v, iv);
                    for (int k = 0; k < n; ++k) if (S.find(iv[k].y) >= 0) { r_der = true; break; }
                    if (r_der) break;
                }
            }
            if (!r_der) continue;
            std::vector<int> prot;
            if (!pIn) prot.push_back(addVal(S, p));
            if (!rIn) prot.push_back(addVal(S, R));
            if (closure(S, nullptr, true)) {
                pruneUngen(S);
                knockout(S, prot);
                return true;
            }
            return false;
        }
    }
    return false;
}

static bool trySharedHelperInject(Set &S, bool do_knockout) {
    std::vector<int> al, nonS;
    for (size_t i = 0; i < S.N.size(); ++i) {
        if (S.N[i].alive) {
            al.push_back((int)i);
            if ((int)i >= S.ns) nonS.push_back((int)i);
        }
    }
    if (nonS.empty()) return false;
    int y = nonS[rng() % nonS.size()];
    Inv iv[6], iv2[6];
    for (int tr = 0; tr < 32; ++tr) {
        int w = al[rng() % al.size()];
        if (w == y) continue;
        int n = invs(S.N[y].v, S.N[w].v, iv);
        if (!n) continue;
        u64 z = iv[rng() % n].y;
        if (z < 1 || z > LIMIT || S.find(z) >= 0 || isTabu(z)) continue;
        bool z_der = false;
        for (int a : al) {
            int m = invs(z, S.N[a].v, iv2);
            for (int k = 0; k < m; ++k) if (S.find(iv2[k].y) >= 0) { z_der = true; break; }
            if (z_der) break;
        }
        if (!z_der) continue;
        int zi = addVal(S, z);
        if (closure(S, nullptr, true)) {
            if (do_knockout) knockout(S, {zi});
            return true;
        }
        return false;
    }
    return false;
}

// ---------- Multi-Basin Set Crossover ----------
static bool basinCrossover(Set &S, const Set &other, int max_cap) {
    std::vector<u64> cand_vals;
    for (size_t i = other.ns; i < other.N.size(); ++i) {
        if (other.N[i].alive && !other.N[i].target && S.find(other.N[i].v) < 0) {
            cand_vals.push_back(other.N[i].v);
        }
    }
    if (cand_vals.size() < 3) return false;
    std::shuffle(cand_vals.begin(), cand_vals.end(), rng);
    size_t take = std::min<size_t>(cand_vals.size(), 6 + (rng() % std::min<size_t>(16, cand_vals.size())));
    std::vector<int> prot;
    for (size_t k = 0; k < take; ++k) {
        int idx = addVal(S, cand_vals[k]);
        if (idx >= 0) prot.push_back(idx);
    }
    if (!closure(S, nullptr, true)) return false;
    pruneUngen(S);
    knockout(S, prot);
    knockout(S);
    return S.nalive <= max_cap;
}

// ---------- Build Set from Program ----------
static bool progToSet(const Prog &pr, Set &S) {
    S = Set{};
    S.ns = (int)STARTS.size();
    for (int i = 0; i < S.ns; ++i) {
        S.N.push_back({STARTS[i], true, (bool)TSET.count(STARTS[i]), true, {}});
        S.idx.emplace(STARTS[i], i);
    }
    u64 R[NR] = {0};
    for (int i = 0; i < S.ns && i < NR; ++i) R[i] = STARTS[i];
    for (size_t k = 0; k < pr.size(); ++k) {
        u64 o = 0;
        int a = pr.p[k][1], b = pr.p[k][2], d = pr.p[k][3];
        if (a < 0 || a >= NR || b < 0 || b >= NR || d < 0 || d >= NR) return false;
        if (!applyOp(pr.ops[k], R[a], R[b], o)) return false;
        R[d] = o;
        if (!S.idx.count(o)) {
            int idx = (int)S.N.size();
            S.N.push_back({o, false, (bool)TSET.count(o), true, {}});
            S.idx.emplace(o, idx);
            S.nalive++;
        }
    }
    for (u64 t : TARGETS) {
        auto it = S.idx.find(t);
        if (it == S.idx.end()) return false;
        S.N[it->second].target = true;
    }
    for (size_t i = S.ns; i < S.N.size(); ++i) deriveAll(S, (int)i);
    return closure(S, nullptr, true);
}

static void compactSet(Set &S) {
    Set C;
    C.ns = S.ns;
    for (size_t i = 0; i < S.N.size(); ++i) {
        if (S.N[i].alive) {
            C.idx.emplace(S.N[i].v, (int)C.N.size());
            C.N.push_back({S.N[i].v, S.N[i].start, S.N[i].target, true, {}});
        }
    }
    C.nalive = (int)C.N.size() - C.ns;
    for (size_t i = C.ns; i < C.N.size(); ++i) deriveAll(C, (int)i);
    S = std::move(C);
}

struct InputRec {
    std::string id;
    u64 limit;
    std::vector<u64> starts;
    std::vector<u64> targets;
    Prog prog;
};

int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    double secs = argc > 1 ? std::atof(argv[1]) : 15.0;
    u64 seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1ULL;
    int ruin_pct = argc > 3 ? std::atoi(argv[3]) : 35;
    int slack_cap = argc > 4 ? std::atoi(argv[4]) : 5;
    double T0 = argc > 5 ? std::atof(argv[5]) : 0.65;

    rng.seed(seed * 0x9E3779B97F4A7C15ULL + 17ULL);

    std::vector<std::string> order;
    std::unordered_map<std::string, std::vector<InputRec>> groups;

    std::string pid;
    u64 lim = 0;
    int ns = 0;
    while (std::cin >> pid >> lim >> ns) {
        InputRec rec;
        rec.id = pid;
        rec.limit = lim;
        rec.starts.resize(ns);
        for (int i = 0; i < ns; ++i) std::cin >> rec.starts[i];
        int nt = 0;
        std::cin >> nt;
        rec.targets.resize(nt);
        for (int i = 0; i < nt; ++i) std::cin >> rec.targets[i];
        int L = 0;
        std::cin >> L;
        rec.prog.p.resize(L);
        rec.prog.ops.resize(L);
        for (int i = 0; i < L; ++i) {
            std::string op_s;
            int a = 0, b = 0, d = 0;
            std::cin >> op_s >> a >> b >> d;
            rec.prog.ops[i] = op_s.empty() ? '+' : op_s[0];
            rec.prog.p[i] = {0, a, b, d};
        }
        if (!groups.count(pid)) order.push_back(pid);
        groups[pid].push_back(std::move(rec));
    }

    for (const auto &id : order) {
        auto &recs = groups[id];
        if (recs.empty()) continue;

        LIMIT = recs[0].limit;
        STARTS = recs[0].starts;
        TARGETS = recs[0].targets;
        TSET.clear();
        TIDX.clear();
        for (size_t ti = 0; ti < TARGETS.size(); ++ti) {
            TSET.insert(TARGETS[ti]);
            TIDX[TARGETS[ti]] = (int)ti;
        }

        std::vector<Prog> lineages;
        std::vector<Set> basin_sets;
        for (auto &r : recs) {
            if (verifyProg(r.prog)) {
                Set s_tmp;
                if (progToSet(r.prog, s_tmp)) {
                    pruneUngen(s_tmp);
                    knockout(s_tmp);
                    lineages.push_back(r.prog);
                    basin_sets.push_back(std::move(s_tmp));
                }
            }
        }
        if (lineages.empty()) continue;

        // Identify multi-lineage core_set (non-start, non-target values shared across >= 2 basins)
        CORE_SET.clear();
        if (basin_sets.size() >= 2) {
            std::unordered_map<u64, int> freq;
            for (const auto &bs : basin_sets) {
                for (size_t i = bs.ns; i < bs.N.size(); ++i) {
                    if (bs.N[i].alive && !bs.N[i].target) freq[bs.N[i].v]++;
                }
            }
            int thresh = (basin_sets.size() >= 4) ? 2 : 2;
            for (const auto &kv : freq) {
                if (kv.second >= thresh) CORE_SET.insert(kv.first);
            }
        }

        size_t best_idx = 0;
        for (size_t k = 1; k < lineages.size(); ++k) {
            if (lineages[k].size() < lineages[best_idx].size()) best_idx = k;
        }
        Prog best_prog = lineages[best_idx];
        int bestN = (int)best_prog.size();
        int initBestN = bestN;

        Set S = basin_sets[best_idx];
        Set best_set = S;
        int bestSetN = S.nalive;

        long iters = 0, accepts = 0, ruin_ok = 0, ruin_a = 0, ruin_b = 0, ruin_c = 0, cross_ok = 0, wins = 0;
        long sched_fails = 0, strict_sched_fails = 0, strict_sched_tries = 0, dfs_wins = 0;

        auto tryRecordWin = [&](const Set &candS) {
            if (candS.nalive < bestN) {
                strict_sched_tries++;
                Prog cand_p;
                if (scheduleRescue48(candS, best_prog, 384, cand_p, true, &dfs_wins) && (int)cand_p.size() < bestN) {
                    best_prog = cand_p;
                    bestN = (int)cand_p.size();
                    best_set = candS;
                    bestSetN = candS.nalive;
                    wins++;
                    if (basin_sets.size() < 12) basin_sets.push_back(candS);
                    return true;
                } else {
                    sched_fails++;
                    strict_sched_fails++;
                }
            }
            return false;
        };

        // Immediate check if Horn knockout on any initial basin already shrank below bestN!
        for (size_t bi = 0; bi < basin_sets.size(); ++bi) {
            if (basin_sets[bi].nalive < bestN) {
                tryRecordWin(basin_sets[bi]);
            }
        }

        double t_start = nowSec();
        double deadline = t_start + secs;
        TABU.clear();
        ACC = 0;
        TENURE = 28;

        int cur = S.nalive;
        int minCur = cur;
        int stag = 0;
        int shock_phase = 0;
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        while (true) {
            if ((++iters & 15) == 0) {
                if (nowSec() >= deadline) break;
            }
            double frac = std::min(1.0, (nowSec() - t_start) / std::max(0.01, secs));
            double T = T0 * (1.0 - 0.72 * frac);

            // Periodic Forced Deep Ruin Shockwave every 50 iterations OR when stag >= 140
            if ((iters % 50 == 0) || (stag >= 140)) {
                stag = 0;
                // Anchor shockwave on best_set (65%) or current S / alternate basin (35%)
                if ((rng() % 100) < 65) {
                    S = best_set;
                } else if (basin_sets.size() >= 2 && (rng() % 100) < 50) {
                    S = basin_sets[rng() % basin_sets.size()];
                }
                cur = S.nalive;

                int shock_slack = std::max(slack_cap + 4, 9 + (int)(rng() % 4)); // +9..+12 allowed right after shockwave
                int phase = shock_phase % 3;
                shock_phase++;
                if (phase == 2 && basin_sets.size() < 2) phase = (shock_phase & 1);

                std::vector<u64> killed_mults;
                Set candS = S;
                JON = false;
                JRN.clear();
                bool shock_ok = false;
                if (phase == 0) {
                    shock_ok = ruinPhaseA_PrefixCut(candS, shock_slack, killed_mults, deadline);
                    if (shock_ok) ruin_a++;
                } else if (phase == 1) {
                    shock_ok = ruinPhaseB_LifespanMultCluster(candS, ruin_pct, shock_slack, killed_mults, deadline);
                    if (shock_ok) ruin_b++;
                } else {
                    // Prefer compact donor basins (within bestN + 65, i.e., alt lineages & prefix-cut basins)
                    std::vector<size_t> compact_donors;
                    for (size_t di = 0; di < basin_sets.size(); ++di) {
                        if (di != best_idx && basin_sets[di].nalive <= bestN + 65) compact_donors.push_back(di);
                    }
                    size_t donor_idx = 0;
                    if (!compact_donors.empty() && (rng() % 100) < 85) {
                        donor_idx = compact_donors[rng() % compact_donors.size()];
                    } else {
                        donor_idx = rng() % basin_sets.size();
                        if (basin_sets.size() >= 2 && donor_idx == best_idx) {
                            donor_idx = (donor_idx + 1 + (rng() % (basin_sets.size() - 1))) % basin_sets.size();
                        }
                    }
                    shock_ok = ruinPhaseC_TransplantSubCone(candS, basin_sets[donor_idx], shock_slack, killed_mults, deadline);
                    if (shock_ok) { cross_ok++; ruin_c++; }
                }

                if (shock_ok && closure(candS, nullptr, true)) {
                    S = std::move(candS);
                    for (u64 mv : killed_mults) TABU[mv] = ACC;
                    ACC++;
                    ruin_ok++;
                    cur = S.nalive;
                    if (cur < minCur) minCur = cur;
                    if (cur < bestSetN) { best_set = S; bestSetN = cur; }
                    if (tryRecordWin(S)) stag = 0;

                    // 24-Step Inner Annealing & 1-for-2 / 2-for-3 Compression Polish
                    for (int in_st = 0; in_st < 24 && nowSec() < deadline; ++in_st) {
                        jBegin(S);
                        bool in_ok = false;
                        int mtype = in_st % 4;
                        if (mtype == 0) {
                            in_ok = tryKforKMinus1(S, 2, deadline);
                        } else if (mtype == 1) {
                            in_ok = tryKforKMinus1(S, 3, deadline);
                        } else if (mtype == 2) {
                            in_ok = tryBilinearInject(S);
                        } else {
                            in_ok = trySharedHelperInject(S, true);
                        }
                        if (!in_ok || !closure(S, nullptr, true)) {
                            jUndo(S);
                            continue;
                        }
                        int nw = S.nalive;
                        int d = nw - cur;
                        bool in_acc = (d <= 0) || (nw <= bestN + slack_cap && u01(rng) < std::exp(-(double)d / 0.22));
                        if (!in_acc) {
                            jUndo(S);
                            continue;
                        }
                        for (const auto &e : JRN) {
                            if (e.kind == 0 && e.sz == 1 && !S.N[e.i].alive) TABU[S.N[e.i].v] = ACC;
                        }
                        ACC++;
                        JON = false;
                        JRN.clear();
                        accepts++;
                        cur = nw;
                        if (cur < minCur) minCur = cur;
                        if (cur < bestSetN) { best_set = S; bestSetN = cur; }
                        if (tryRecordWin(S)) stag = 0;
                    }
                    if (S.N.size() > (size_t)(4 * (S.nalive + S.ns) + 256)) compactSet(S);
                    continue;
                } else {
                    cur = S.nalive;
                }
            }

            // Regular Annealing Iteration
            jBegin(S);
            bool ok_move = false;
            int roll = (int)(rng() % 100);

            if (roll < 36) {
                // Move 1: Connected K=2..4 Hub Cut + Multi-Target Regrowth & Knockout
                int k_nodes = (roll < 12) ? 2 : ((roll < 26) ? 3 : 4);
                std::vector<int> hubs;
                for (size_t i = S.ns; i < S.N.size(); ++i) {
                    if (S.N[i].alive && !S.N[i].target) hubs.push_back((int)i);
                }
                if (!hubs.empty()) {
                    std::unordered_set<u64> forbid;
                    std::vector<int> cut{hubs[rng() % hubs.size()]};
                    for (int c = 1; c < k_nodes; ++c) {
                        std::vector<int> nb;
                        int last = cut.back();
                        for (const auto &d : S.N[last].ders) {
                            for (int u : {d.a, d.b}) if (u >= S.ns && S.N[u].alive && !S.N[u].target) nb.push_back(u);
                        }
                        for (size_t y = S.ns; y < S.N.size(); ++y) {
                            if (S.N[y].alive && !S.N[y].target) {
                                for (const auto &d : S.N[y].ders) if (d.a == last || d.b == last) { nb.push_back((int)y); break; }
                            }
                        }
                        nb.erase(std::remove_if(nb.begin(), nb.end(), [&](int u) {
                            return std::find(cut.begin(), cut.end(), u) != cut.end();
                        }), nb.end());
                        if (nb.empty()) break;
                        cut.push_back(nb[rng() % nb.size()]);
                    }
                    for (int u : cut) {
                        forbid.insert(S.N[u].v);
                        killVal(S, u);
                    }
                    if (regrowMultiTarget(S, forbid, (int)cut.size() + slack_cap + 2, deadline)) {
                        pruneUngen(S);
                        knockout(S);
                        ok_move = true;
                    }
                }
            } else if (roll < 68) {
                // Move 2: Bilinear Near-Miss Anchor Injection (y = A*B +- R) + Global Horn Knockout
                ok_move = tryBilinearInject(S);
            } else if (roll < 82 && basin_sets.size() >= 2) {
                // Move 3: Multi-Basin Set Crossover + Protected Horn Knockout Collapse
                const Set &other = basin_sets[rng() % basin_sets.size()];
                if (basinCrossover(S, other, std::max(bestN + slack_cap, cur))) {
                    cross_ok++;
                    ok_move = true;
                }
            } else {
                // Move 4: Shared 1-op Helper Bridge + Knockout (or Uphill Kick)
                ok_move = trySharedHelperInject(S, roll < 94);
            }

            if (!ok_move || !closure(S, nullptr, true)) {
                jUndo(S);
                stag++;
                continue;
            }

            int nw = S.nalive;
            int d = nw - cur;
            int eff_cap = std::max(bestN + slack_cap, cur);
            bool accept = (nw <= eff_cap) &&
                          (d <= 0 || (nw <= bestN + slack_cap && u01(rng) < std::exp(-(double)d / std::max(T, 0.05))));
            if (!accept) {
                jUndo(S);
                stag++;
                continue;
            }

            for (const auto &e : JRN) {
                if (e.kind == 0 && e.sz == 1 && !S.N[e.i].alive) TABU[S.N[e.i].v] = ACC;
            }
            ACC++;
            JON = false;
            JRN.clear();
            accepts++;
            if (nw < cur) stag = 0; else stag++;
            cur = nw;
            if (cur < minCur) minCur = cur;

            if (cur < bestSetN) {
                best_set = S;
                bestSetN = cur;
            }

            if (tryRecordWin(S)) stag = 0;

            if (S.N.size() > (size_t)(4 * (S.nalive + S.ns) + 256)) compactSet(S);
        }

        double elapsed = nowSec() - t_start;
        if (GENESIS_STATS || true) {
            std::fprintf(
                stderr,
                "genesis_ruin %s basins=%zu init=%d best_len=%d gain=%d min_set=%d iters=%ld acc=%ld ruin_acc=%ld(A=%ld,B=%ld,C=%ld) xover_acc=%ld wins=%ld sched_fail=%ld strict_sched_fail=%ld/%ld dfs_wins=%ld time=%.2fs\n",
                id.c_str(), basin_sets.size(), initBestN, bestN, initBestN - bestN,
                minCur, iters, accepts, ruin_ok, ruin_a, ruin_b, ruin_c, cross_ok, wins,
                sched_fails, strict_sched_fails, strict_sched_tries, dfs_wins, elapsed
            );
        }

        std::printf("%s %zu", id.c_str(), best_prog.size());
        for (size_t k = 0; k < best_prog.size(); ++k) {
            std::printf(" %c %d %d %d",
                        best_prog.ops[k],
                        best_prog.p[k][1],
                        best_prog.p[k][2],
                        best_prog.p[k][3]);
        }
        std::printf("\n");
        std::fflush(stdout);
    }
    return 0;
}
