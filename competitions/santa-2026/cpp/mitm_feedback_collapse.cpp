// Deep Multiplicative-Hub Ruin + Incremental Radix-Sorted M2 Two-Pointer & Shift-Quotient
// Target-Feedback Collapse Engine (C++20, -O3 -std=c++20 -march=native)
//
// CLI:
//   bin/mitm_feedback_collapse <secs_budget> <seed> [ruin_min_pct=25] [ruin_max_pct=48] [max_slack=5] [--ortho-litmus]
//
// Reads ALL lineage records from stdin (groups by puzzle id, supports multi-lineage ElitePool).
// Outputs best verified program per puzzle to stdout and telemetry to stderr.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using u64 = uint64_t;
using u32 = uint32_t;
using u16 = uint16_t;
using u8 = uint8_t;
using u128 = __uint128_t;

static constexpr int NR = 48;
static constexpr u32 M2_BLOOM_BITS = 1u << 27;       // 16 MB bit Bloom filter
static constexpr u32 M2_BLOOM_MASK = M2_BLOOM_BITS - 1;
static constexpr u32 MD_BLOOM_BITS = 1u << 23;       // 1 MB bit Bloom filter for M2_delta
static constexpr u32 MD_BLOOM_MASK = MD_BLOOM_BITS - 1;
static constexpr u32 M1_BLOOM_SIZE = 1u << 18;       // 256 KB gen Bloom for M1
static constexpr u32 M1_BLOOM_MASK = M1_BLOOM_SIZE - 1;

static u64 LIMIT = 0;
static std::vector<u64> STARTS, TARGETS;
static std::unordered_set<u64> TSET;
static std::unordered_map<u64, int> TIDX;
static std::mt19937_64 rng(1);

static inline double nowSec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static inline int bitLen(u64 x) { return x == 0 ? 0 : (64 - __builtin_clzll(x)); }
static inline u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline bool applyOp(char op, u64 a, u64 b, u64 &out) {
    if (op == '+') { u128 s = (u128)a + b; if (s > LIMIT) return false; out = (u64)s; return true; }
    if (op == '-') { if (a <= b) return false; out = a - b; return true; }
    if (op == '*') { u128 p = (u128)a * b; if (p > LIMIT) return false; out = (u64)p; return true; }
    if (op == '/') { if (b == 0 || a % b != 0) return false; out = a / b; return out >= 1 && out <= LIMIT; }
    return false;
}

struct Inv { char op; u64 y; bool xFirst; };
static inline int invs(u64 z, u64 x, Inv out[6]) {
    int n = 0;
    if (z > x) out[n++] = {'+', z - x, true};
    if ((u128)z + x <= LIMIT) out[n++] = {'-', z + x, false};
    if (x > z) out[n++] = {'-', x - z, true};
    if (x > 0 && z % x == 0) out[n++] = {'*', z / x, true};
    if (z > 0 && (u128)z * x <= LIMIT) out[n++] = {'/', z * x, false};
    if (z > 0 && x % z == 0) out[n++] = {'/', x / z, true};
    return n;
}

// ---------- Program & Independent 48-Reg Verifier ----------
struct Prog {
    std::vector<std::array<int, 3>> p; // {a, b, d}
    std::vector<char> ops;
    size_t size() const { return p.size(); }
    void clear() { p.clear(); ops.clear(); }
};

static bool verifyProg(const Prog &pr, int *out_peak = nullptr) {
    if (pr.size() > 4096 || (int)STARTS.size() > NR) return false;
    u64 R[NR] = {0};
    bool valid[NR] = {false};
    int ns = (int)STARTS.size();
    std::unordered_set<u64> seen;
    for (int i = 0; i < ns; ++i) { R[i] = STARTS[i]; valid[i] = true; seen.insert(STARTS[i]); }
    int last_read[NR];
    std::fill(last_read, last_read + NR, -1);
    for (int s = 0; s < (int)pr.size(); ++s) {
        int a = pr.p[s][0], b = pr.p[s][1], d = pr.p[s][2];
        if (a < 0 || a >= NR || b < 0 || b >= NR || d < 0 || d >= NR) return false;
        last_read[a] = s;
        last_read[b] = s;
    }
    bool live_reg[NR] = {false};
    int cur_live = 0;
    for (int i = 0; i < ns; ++i) if (last_read[i] >= 0) { live_reg[i] = true; cur_live++; }
    int peak = cur_live;
    for (int s = 0; s < (int)pr.size(); ++s) {
        int a = pr.p[s][0], b = pr.p[s][1], d = pr.p[s][2];
        if (!valid[a] || !valid[b]) return false;
        u64 v = 0;
        if (!applyOp(pr.ops[s], R[a], R[b], v) || v == 0) return false;
        if (last_read[a] == s && live_reg[a]) { live_reg[a] = false; cur_live--; }
        if (b != a && last_read[b] == s && live_reg[b]) { live_reg[b] = false; cur_live--; }
        R[d] = v; valid[d] = true;
        seen.insert(v);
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

// ---------- Value-Set DAG Representation ----------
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
    inline int find(u64 v) const {
        auto it = idx.find(v);
        return (it != idx.end() && N[it->second].alive) ? it->second : -1;
    }
    u64 stateHash() const {
        u64 h = 0;
        for (size_t i = ns; i < N.size(); ++i)
            if (N[i].alive) h ^= splitmix64(N[i].v);
        return h;
    }
};

// ---------- Zero-Allocation Undo Journal for 20x Faster Horn Micro-Descent ----------
struct JEntry { int kind; int i, sz; std::vector<Der> saved; };
static std::vector<JEntry> JRN;
static bool JON = false;
static int JNALIVE = 0;

static inline void jBegin(const Set &S) { JRN.clear(); JON = true; JNALIVE = S.nalive; }
static inline void jCommit() { JRN.clear(); JON = false; }
static inline void jUndo(Set &S) {
    for (size_t k = JRN.size(); k-- > 0;) {
        auto &e = JRN[k];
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
    if (JON) { JRN.push_back({2, i, 0, {}}); JRN.back().saved.swap(nd.ders); }
    else nd.ders.clear();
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
    for (size_t y = S.ns; y < S.N.size(); ++y) {
        auto &ny = S.N[y];
        if (!ny.alive || ny.start || (int)y == i) continue;
        size_t osz = ny.ders.size();
        int n = invs(ny.v, z, iv);
        for (int q = 0; q < n; ++q) {
            int w = S.find(iv[q].y);
            if (w < 0 || w == (int)y) continue;
            Der d{iv[q].op, iv[q].xFirst ? i : w, iv[q].xFirst ? w : i};
            if ((d.op == '+' || d.op == '*') && d.a > d.b) std::swap(d.a, d.b);
            bool dup = false;
            for (const auto &e : ny.ders) if (e.op == d.op && e.a == d.a && e.b == d.b) { dup = true; break; }
            if (!dup) ny.ders.push_back(d);
        }
        u64 o = 0;
        if (applyOp('+', z, z, o) && o == ny.v) ny.ders.push_back({'+', i, i});
        if (applyOp('*', z, z, o) && o == ny.v) ny.ders.push_back({'*', i, i});
        if (applyOp('/', z, z, o) && o == ny.v) ny.ders.push_back({'/', i, i});
        if (JON && ny.ders.size() != osz) JRN.push_back({1, (int)y, (int)osz, {}});
    }
    return i;
}

static inline void killVal(Set &S, int i) {
    if (i >= S.ns && S.N[i].alive && !S.N[i].start) {
        if (JON) JRN.push_back({0, i, 1, {}});
        S.N[i].alive = false;
        S.nalive--;
    }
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

// ---------- Horn Closure & 64-Way Bit-Parallel Thm5 Knockout ----------
static std::vector<int> ORD, PEND;
static std::vector<char> GEN;
static std::vector<u64> GM, SELF;

static bool closure(const Set &S, bool needAllTargets = true) {
    size_t n = S.N.size();
    GEN.assign(n, 0);
    ORD.clear();
    for (int i = 0; i < S.ns; ++i) { GEN[i] = 1; ORD.push_back(i); }
    PEND.clear();
    for (size_t i = S.ns; i < n; ++i) if (S.N[i].alive) PEND.push_back((int)i);
    bool ch = true;
    while (ch && !PEND.empty()) {
        ch = false;
        size_t w = 0;
        for (size_t k = 0; k < PEND.size(); ++k) {
            int i = PEND[k];
            bool ok = false;
            for (const auto &d : S.N[i].ders) {
                if (GEN[d.a] && GEN[d.b] && S.N[d.a].alive && S.N[d.b].alive) { ok = true; break; }
            }
            if (ok) { GEN[i] = 1; ORD.push_back(i); ch = true; }
            else PEND[w++] = i;
        }
        PEND.resize(w);
    }
    if (!needAllTargets) return true;
    for (u64 t : TARGETS) {
        int id = S.find(t);
        if (id < 0 || !GEN[id]) return false;
    }
    return true;
}

static void pruneUngen(Set &S) {
    for (size_t i = S.ns; i < S.N.size(); ++i)
        if (S.N[i].alive && !GEN[i]) killVal(S, (int)i);
}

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
                if (S.N[d.a].alive && S.N[d.b].alive) {
                    m |= (GM[d.a] & GM[d.b]);
                    if (m == all) break;
                }
            }
            m &= ~SELF[i];
            if (m != GM[i]) { GM[i] = m; ch = true; }
        }
    }
    u64 r = all;
    for (u64 t : TARGETS) r &= GM[S.idx.at(t)];
    return r;
}

static int knockout(Set &S, double deadline = 1e18, int prot1 = -1, int prot2 = -1) {
    int dropped = 0;
    std::vector<int> c, rem;
    int rounds = 0;
    while (true) {
        if ((++rounds & 7) == 0 && nowSec() >= deadline) return dropped;
        if (!closure(S, true)) return dropped;
        int before = S.nalive;
        pruneUngen(S);
        dropped += before - S.nalive;
        c.clear(); rem.clear();
        for (size_t i = S.ns; i < S.N.size(); ++i)
            if (S.N[i].alive && !S.N[i].target && (int)i != prot1 && (int)i != prot2) c.push_back((int)i);
        for (size_t o = 0; o < c.size(); o += 64) {
            int k = (int)std::min<size_t>(64, c.size() - o);
            u64 m = batchRemovable(S, c.data() + o, k);
            while (m) {
                int j = __builtin_ctzll(m);
                m &= (m - 1);
                rem.push_back(c[o + j]);
            }
        }
        if (rem.empty()) return dropped;
        killVal(S, rem[rng() % rem.size()]);
        dropped++;
    }
}

// Fast Full-{+,-,*,/} 1-Op Bridge CSE + 64-Way Thm5 Horn Collapse (< 6ms)
// Finds z in M1(S) \ S that creates new 1-op derivations for >= 2 nodes in S (especially newly rebuilt MITM nodes
// bridging into surviving DAG V), injects z, and runs 64-way Thm5 knockout to collapse redundant hubs & priv1 chains!
struct BridgeHT {
    static constexpr size_t CAP = 1u << 17; // 131072 slots
    static constexpr size_t MASK = CAP - 1;
    std::vector<u64> key;
    std::vector<u32> gen;
    std::vector<u16> sc, last_w;
    std::vector<size_t> used_slots;
    u32 cur_gen = 1;
    BridgeHT() : key(CAP, 0), gen(CAP, 0), sc(CAP, 0), last_w(CAP, 0) { used_slots.reserve(32768); }
    void clear() {
        used_slots.clear();
        if (++cur_gen == 0) { std::fill(gen.begin(), gen.end(), 0); cur_gen = 1; }
    }
    inline void insert(u64 v) {
        if (used_slots.size() > (CAP * 3) / 4) return;
        size_t h = (size_t)(splitmix64(v) & MASK);
        while (gen[h] == cur_gen) {
            if (key[h] == v) return;
            h = (h + 1) & MASK;
        }
        gen[h] = cur_gen; key[h] = v; sc[h] = 0; last_w[h] = 0xFFFF;
        used_slots.push_back(h);
    }
    inline void hit(u64 v, u16 w, u16 weight) {
        size_t h = (size_t)(splitmix64(v) & MASK);
        while (gen[h] == cur_gen) {
            if (key[h] == v) {
                if (last_w[h] != w) { last_w[h] = w; sc[h] = (u16)std::min<int>(65000, (int)sc[h] + weight); }
                return;
            }
            h = (h + 1) & MASK;
        }
    }
};
static BridgeHT BHT;

static int bridgeCollapse(Set &S, double deadline, int max_rounds = 10) {
    int total_saved = 0;
    for (int round = 0; round < max_rounds && nowSec() < deadline; ++round) {
        if (!closure(S, true)) break;
        std::vector<int> alive;
        alive.reserve(S.nalive + S.ns);
        for (size_t i = 0; i < S.N.size(); ++i) if (S.N[i].alive) alive.push_back((int)i);
        int na = (int)alive.size();

        BHT.clear();
        for (int p = 0; p < na; ++p) {
            u64 a = S.N[alive[p]].v;
            for (int q = p; q < na; ++q) {
                u64 b = S.N[alive[q]].v;
                if ((u128)a + b <= LIMIT && S.find(a + b) < 0) BHT.insert(a + b);
                if (a > b) {
                    if (S.find(a - b) < 0) BHT.insert(a - b);
                    if (b >= 2 && a % b == 0 && S.find(a / b) < 0) BHT.insert(a / b);
                } else if (b > a) {
                    if (S.find(b - a) < 0) BHT.insert(b - a);
                    if (a >= 2 && b % a == 0 && S.find(b / a) < 0) BHT.insert(b / a);
                }
                if (a >= 2 && b >= 2 && (u128)a * b <= LIMIT && S.find(a * b) < 0) BHT.insert(a * b);
            }
        }
        Inv iv[6];
        for (int wi = 0; wi < na; ++wi) {
            int w = alive[wi];
            if (S.N[w].start) continue;
            u16 wt = (S.N[w].ders.size() <= 2) ? 3 : 1;
            u64 vw = S.N[w].v;
            for (int ci = 0; ci < na; ++ci) {
                if (ci == wi) continue;
                int ni = invs(vw, S.N[alive[ci]].v, iv);
                for (int k = 0; k < ni; ++k) BHT.hit(iv[k].y, (u16)wi, wt);
            }
        }
        std::vector<std::pair<int, u64>> cands;
        cands.reserve(256);
        for (size_t slot : BHT.used_slots) {
            if (BHT.sc[slot] >= 3) cands.push_back({(int)BHT.sc[slot], BHT.key[slot]});
        }
        if (cands.empty()) break;
        size_t topk = std::min<size_t>(cands.size(), 16);
        std::partial_sort(cands.begin(), cands.begin() + topk, cands.end(),
                          [](const auto &x, const auto &y) { return x.first > y.first; });
        cands.resize(topk);

        bool improved = false;
        int best_sz = S.nalive;
        Set best_S;
        for (const auto &kv : cands) {
            if (nowSec() >= deadline) break;
            Set tmp = S;
            int zid = addVal(tmp, kv.second);
            knockout(tmp, deadline, zid);
            if (tmp.nalive < best_sz && closure(tmp, true)) {
                best_sz = tmp.nalive;
                best_S = std::move(tmp);
                improved = true;
                if (S.nalive - best_sz >= 2) break; // big collapse found, immediately iterate!
            }
        }
        if (improved) {
            total_saved += S.nalive - best_sz;
            S = std::move(best_S);
        } else {
            break;
        }
    }
    return total_saved;
}

// In-loop {+,-} signed-pair CSE: finds common depth-2 signed pairs x +- y shared across >=2 nodes
static int additivePairCSE(Set &S, double deadline) {
    if (nowSec() >= deadline || !closure(S, true)) return 0;
    size_t n = S.N.size();
    std::vector<int> pos(n, -1);
    for (size_t k = 0; k < ORD.size(); ++k) pos[ORD[k]] = (int)k;

    // Pick one acyclic additive derivation per node when available
    struct ADer { char op; int a, b; bool ok; };
    std::vector<ADer> ad(n, {0, -1, -1, false});
    for (size_t i = S.ns; i < n; ++i) {
        if (!S.N[i].alive || pos[i] < 0) continue;
        for (const auto &d : S.N[i].ders) {
            if ((d.op == '+' || d.op == '-') && pos[d.a] >= 0 && pos[d.b] >= 0 && pos[d.a] < pos[i] && pos[d.b] < pos[i]) {
                ad[i] = {d.op, d.a, d.b, true};
                break;
            }
        }
    }
    // Expand 2-hop additive expressions: w = (+- x) + (+- y) + (+- z) and tally 2-term sub-sums
    std::unordered_map<u64, int> pair_cnt;
    pair_cnt.reserve(512);
    for (size_t w = S.ns; w < n; ++w) {
        if (!ad[w].ok) continue;
        // Collect signed terms of w up to 3 terms
        std::array<std::pair<int, int>, 3> terms; // {node, sign(+1/-1)}
        int nt = 0;
        int a = ad[w].a, b = ad[w].b;
        int sb = (ad[w].op == '+') ? 1 : -1;
        if (ad[a].ok) {
            terms[nt++] = {ad[a].a, 1};
            terms[nt++] = {ad[a].b, ad[a].op == '+' ? 1 : -1};
            terms[nt++] = {b, sb};
        } else if (ad[b].ok) {
            terms[nt++] = {a, 1};
            terms[nt++] = {ad[b].a, sb};
            terms[nt++] = {ad[b].b, ad[b].op == '+' ? sb : -sb};
        } else continue;

        for (int p = 0; p < nt; ++p) {
            for (int q = p + 1; q < nt; ++q) {
                u64 vx = S.N[terms[p].first].v, vy = S.N[terms[q].first].v;
                int sx = terms[p].second, sy = terms[q].second;
                u64 cand = 0;
                if (sx == sy) {
                    if ((u128)vx + vy <= LIMIT) cand = vx + vy;
                } else {
                    cand = (vx > vy) ? (vx - vy) : (vy > vx ? vy - vx : 0);
                }
                if (cand >= 1 && cand <= LIMIT && S.find(cand) < 0) pair_cnt[cand]++;
            }
        }
    }
    std::vector<std::pair<int, u64>> top;
    for (const auto &kv : pair_cnt) if (kv.second >= 2) top.push_back({kv.second, kv.first});
    if (top.empty()) return 0;
    std::sort(top.begin(), top.end(), [](const auto &x, const auto &y) { return x.first > y.first; });
    if (top.size() > 4) top.resize(4);

    int total_saved = 0;
    for (const auto &kv : top) {
        if (nowSec() >= deadline) break;
        Set tmp = S;
        int before = tmp.nalive;
        int zid = addVal(tmp, kv.second);
        knockout(tmp, deadline, zid);
        if (tmp.nalive < before && closure(tmp, true)) {
            total_saved += before - tmp.nalive;
            S = std::move(tmp);
        }
    }
    return total_saved;
}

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
        int a = pr.p[k][0], b = pr.p[k][1], d = pr.p[k][2];
        if (a < 0 || a >= NR || b < 0 || b >= NR || d < 0 || d >= NR) return false;
        if (!applyOp(pr.ops[k], R[a], R[b], o)) return false;
        R[d] = o;
        if (!S.idx.count(o)) {
            int id = (int)S.N.size();
            S.N.push_back({o, false, (bool)TSET.count(o), true, {}});
            S.idx.emplace(o, id);
            S.nalive++;
        }
    }
    for (u64 t : TARGETS) {
        auto it = S.idx.find(t);
        if (it == S.idx.end()) return false;
        S.N[it->second].target = true;
    }
    for (size_t i = S.ns; i < S.N.size(); ++i) deriveAll(S, (int)i);
    return closure(S, true);
}

// ---------- AcyclicDAG Extraction & 384-try guide_prog + DFS + Remat Rescue Scheduler ----------
struct AcyclicDAG {
    std::vector<Der> ch;
    std::vector<char> need;
    std::vector<std::vector<int>> usersOf;
    std::vector<u64> tmask;
    std::array<int, 64> init_cone_rem{};
    int total = 0;
};

static void extractOrigSteps(const Prog &guide, std::unordered_map<u64, int> &orig_step) {
    orig_step.clear();
    u64 R[NR] = {0};
    for (int i = 0; i < (int)STARTS.size() && i < NR; ++i) { R[i] = STARTS[i]; orig_step[STARTS[i]] = -1; }
    for (int k = 0; k < (int)guide.size(); ++k) {
        u64 o = 0;
        if (!applyOp(guide.ops[k], R[guide.p[k][0]], R[guide.p[k][1]], o)) break;
        R[guide.p[k][2]] = o;
        if (!orig_step.count(o)) orig_step[o] = k;
    }
}

static bool buildAcyclicDAG(const Set &S, const std::vector<int> &pos,
                            const std::unordered_map<u64, int> &orig_step,
                            int jitter_amt, AcyclicDAG &dag, int style) {
    size_t n = S.N.size();
    dag.ch.assign(n, {0, -1, -1});
    dag.need.assign(n, 0);
    dag.usersOf.assign(n, {});
    dag.tmask.assign(n, 0);
    dag.init_cone_rem.fill(0);
    dag.total = 0;

    std::vector<int> st;
    for (u64 t : TARGETS) {
        int i = S.find(t);
        if (i < 0) return false;
        if (!dag.need[i]) { dag.need[i] = 1; st.push_back(i); }
    }
    while (!st.empty()) {
        int i = st.back(); st.pop_back();
        if (S.N[i].start) continue;
        const Der *best_d = nullptr;
        int bs = std::numeric_limits<int>::max();
        for (const auto &d : S.N[i].ders) {
            if (S.N[d.a].alive && S.N[d.b].alive &&
                pos[d.a] >= 0 && pos[d.b] >= 0 && pos[d.a] < pos[i] && pos[d.b] < pos[i]) {
                int extra_need = (!dag.need[d.a]) + (!dag.need[d.b]);
                bool oa = orig_step.count(S.N[d.a].v) > 0, ob = orig_step.count(S.N[d.b].v) > 0;
                int span = (style == 1) ? ((pos[i] - pos[d.a]) + (pos[i] - pos[d.b])) / 4 : 0;
                int sc = extra_need * (style == 2 ? 28 : 16) - (oa + ob) * 3 + span +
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
    for (size_t ti = 0; ti < TARGETS.size() && ti < 64; ++ti) {
        int i = S.find(TARGETS[ti]);
        if (i >= 0) dag.tmask[i] |= (1ULL << ti);
    }
    for (int idx = (int)ORD.size() - 1; idx >= 0; --idx) {
        int u = ORD[idx];
        if (u < S.ns || !dag.need[u]) continue;
        u64 tm = dag.tmask[u];
        dag.tmask[dag.ch[u].a] |= tm;
        dag.tmask[dag.ch[u].b] |= tm;
        u64 m = tm;
        while (m) { int ti = __builtin_ctzll(m); m &= m - 1; dag.init_cone_rem[ti]++; }
    }
    return true;
}

static void computeDagHints(const Set &S, const AcyclicDAG &dag,
                            const std::unordered_map<u64, int> &orig_step, int max_step,
                            std::vector<int> &h_orig, std::vector<int> &h_asap, std::vector<int> &h_alap) {
    size_t n = S.N.size();
    h_orig.assign(n, -1);
    for (size_t i = 0; i < n; ++i) {
        if (!S.N[i].alive) continue;
        auto it = orig_step.find(S.N[i].v);
        if (it != orig_step.end()) h_orig[i] = it->second;
    }
    h_asap.assign(n, 0);
    for (int u : ORD) {
        if (u < S.ns || !dag.need[u]) continue;
        if (h_orig[u] >= 0) h_asap[u] = h_orig[u];
        else h_asap[u] = std::max(h_asap[dag.ch[u].a], h_asap[dag.ch[u].b]) + 1;
    }
    h_alap.assign(n, max_step);
    for (int k = (int)ORD.size() - 1; k >= 0; --k) {
        int u = ORD[k];
        if (u < S.ns || !dag.need[u]) continue;
        if (h_orig[u] >= 0) h_alap[u] = h_orig[u];
        else if (dag.usersOf[u].empty()) h_alap[u] = h_asap[u];
        else {
            int mn = max_step;
            for (int v : dag.usersOf[u]) mn = std::min(mn, h_alap[v]);
            h_alap[u] = std::max(h_asap[u], mn);
        }
    }
}

struct DfsCtx {
    int ns;
    const AcyclicDAG &dag;
    const std::vector<int> &h_alap;
    std::vector<int> remUses, pend, reg;
    std::vector<u64> nhash;
    std::array<int, 64> cone_rem;
    std::unordered_set<u64> seen;
    int fr[NR], nfree = 0, live = 0, visited = 0, max_nodes = 6000;
    double deadline = 1e18;
    Prog *out = nullptr;

    bool rec(int step, std::vector<int> &ready, u64 shash) {
        if (step == dag.total) return true;
        if (ready.empty() || visited >= max_nodes) return false;
        if ((++visited & 255) == 0 && nowSec() >= deadline) return false;
        if (!seen.insert(splitmix64(shash ^ ((u64)step * 0x9e3779b97f4a7c15ULL))).second) return false;

        int t_focus = -1, min_c = 1000000;
        for (int ti = 0; ti < (int)TARGETS.size() && ti < 64; ++ti)
            if (cone_rem[ti] > 0 && cone_rem[ti] < min_c) { min_c = cone_rem[ti]; t_focus = ti; }

        struct Cand { int rpos, sc; };
        std::vector<Cand> cands;
        cands.reserve(ready.size());
        for (size_t k = 0; k < ready.size(); ++k) {
            int i = ready[k];
            int a = dag.ch[i].a, b = dag.ch[i].b;
            int freed = (remUses[a] == 1) + (b != a && remUses[b] == 1);
            if (nfree + freed == 0) continue; // Unconditional OOR guard
            int grow = (dag.usersOf[i].empty() ? 0 : 1) - freed;
            bool inf = (t_focus >= 0) && (((dag.tmask[i] >> t_focus) & 1ULL) != 0);
            int sc = (live >= 44 && grow < 0)
                ? (-300000 + grow * 2000 + (inf ? -6000 : 0) + h_alap[i])
                : (live <= 42 ? ((inf ? -50000 : 0) + grow * 1200 + (dag.usersOf[i].empty() ? -15000 : 0) + h_alap[i] * 4)
                              : (grow * 18000 + (inf ? -16000 : 0) + h_alap[i] * 8));
            cands.push_back({(int)k, sc});
        }
        if (cands.empty()) return false;
        int blim = (live >= 45) ? 3 : ((live >= 42) ? 2 : 1);
        if ((int)cands.size() > blim) {
            std::partial_sort(cands.begin(), cands.begin() + blim, cands.end(),
                              [](const Cand &x, const Cand &y) { return x.sc < y.sc; });
            cands.resize(blim);
        } else {
            std::sort(cands.begin(), cands.end(), [](const Cand &x, const Cand &y) { return x.sc < y.sc; });
        }
        int sfr[NR], snf = nfree, sl = live;
        std::memcpy(sfr, fr, sizeof(int) * snf);

        for (const auto &c : cands) {
            int rpos = c.rpos, i = ready[rpos];
            int a = dag.ch[i].a, b = dag.ch[i].b;
            int ra = reg[a], rb = reg[b];
            int ora = remUses[a], orb = remUses[b], ori = reg[i];
            int sw = ready.back(); ready[rpos] = sw; ready.pop_back();
            if (--remUses[a] == 0) { fr[nfree++] = ra; live--; }
            if (b != a && --remUses[b] == 0) { fr[nfree++] = rb; live--; }
            int d = dag.usersOf[i].empty() ? fr[nfree - 1] : (live++, fr[--nfree]);
            reg[i] = d;
            out->p.push_back({ra, rb, d});
            out->ops.push_back(dag.ch[i].op);
            int added = 0;
            for (int u : dag.usersOf[i]) if (--pend[u] == 0) { ready.push_back(u); added++; }
            u64 m = dag.tmask[i]; while (m) { int ti = __builtin_ctzll(m); m &= m - 1; cone_rem[ti]--; }

            if (rec(step + 1, ready, shash ^ nhash[i])) return true;

            m = dag.tmask[i]; while (m) { int ti = __builtin_ctzll(m); m &= m - 1; cone_rem[ti]++; }
            while (added-- > 0) ready.pop_back();
            for (int u : dag.usersOf[i]) pend[u]++;
            out->p.pop_back(); out->ops.pop_back();
            reg[i] = ori; remUses[a] = ora; remUses[b] = orb;
            nfree = snf; live = sl; std::memcpy(fr, sfr, sizeof(int) * snf);
            ready.push_back(sw); ready[rpos] = i;
            if (visited >= max_nodes) break;
        }
        return false;
    }
};

static bool scheduleExplicitDAG48(int ns, const AcyclicDAG &dag,
                                  const std::vector<int> &h_orig,
                                  const std::vector<int> &h_asap,
                                  const std::vector<int> &h_alap,
                                  int tries, Prog &out, double deadline, bool do_dfs) {
    size_t n = dag.ch.size();
    for (int t = 0; t < tries; ++t) {
        if ((t & 7) == 0 && nowSec() >= deadline) return false;
        std::vector<int> remUses(n, 0), pend(n, 0), reg(n, -1);
        for (size_t i = 0; i < n; ++i) remUses[i] = (int)dag.usersOf[i].size();
        int fr[NR], nfree = 0, live = 0;
        bool used[NR] = {false};
        for (int i = 0; i < ns; ++i) { reg[i] = i; used[i] = true; live++; }
        for (int r = NR - 1; r >= 0; --r) if (!used[r]) fr[nfree++] = r;
        for (int i = 0; i < ns; ++i) if (remUses[i] == 0) { fr[nfree++] = reg[i]; live--; }

        std::vector<int> ready;
        for (size_t i = ns; i < n; ++i) {
            if (!dag.need[i]) continue;
            int a = dag.ch[i].a, b = dag.ch[i].b;
            pend[i] = (a >= ns) + (b != a && b >= ns);
            if (pend[i] == 0) ready.push_back((int)i);
        }
        auto cone_rem = dag.init_cone_rem;
        out.clear(); out.p.reserve(dag.total); out.ops.reserve(dag.total);
        bool ok = true;
        int mode = t % 8;

        for (int step = 0; step < dag.total; ++step) {
            if (ready.empty()) { ok = false; break; }
            int t_focus = -1;
            if (mode >= 5) {
                int mc = 1000000, sf = -1, sc2 = 1000000;
                for (int ti = 0; ti < (int)TARGETS.size() && ti < 64; ++ti) {
                    int c = cone_rem[ti];
                    if (c > 0) {
                        if (c < mc) { sc2 = mc; sf = t_focus; mc = c; t_focus = ti; }
                        else if (c < sc2) { sc2 = c; sf = ti; }
                    }
                }
                if (mode == 6 && sf >= 0 && sc2 <= mc + 2 && (rng() & 1)) t_focus = sf;
            }
            int bi = -1, bs = std::numeric_limits<int>::max();
            for (size_t k = 0; k < ready.size(); ++k) {
                int i = ready[k];
                int a = dag.ch[i].a, b = dag.ch[i].b;
                int freed = (remUses[a] == 1) + (b != a && remUses[b] == 1);
                if (nfree + freed == 0) continue; // Unconditional OOR guard!
                int grow = (dag.usersOf[i].empty() ? 0 : 1) - freed;
                bool is_new = (h_orig[i] < 0);
                int sc = 0;
                if (t == 0) {
                    // Pure guide_prog order-preserving pass (no forced early reordering of old grow<0 nodes!)
                    sc = h_alap[i] * 16 + (live >= 47 && grow < 0 ? -300000 + grow * 2000 : 0);
                } else if (mode == 0) {
                    if (live >= 44 && grow < 0) sc = -300000 + grow * 2000 + h_alap[i];
                    else if (is_new && dag.usersOf[i].empty() && live <= 42) sc = -50000 + h_alap[i];
                    else sc = h_alap[i] * 16 + (live >= 43 ? grow * 12000 : 0) + (t >= 8 ? (int)(rng() % 24) : 0);
                } else if (mode == 1) {
                    if (live >= 44 && grow < 0) sc = -300000 + grow * 2000 + h_asap[i];
                    else if (is_new && dag.usersOf[i].empty() && live <= 42) sc = -50000 + h_asap[i];
                    else sc = h_asap[i] * 16 + (live >= 43 ? grow * 12000 : 0) + (t >= 8 ? (int)(rng() % 24) : 0);
                } else if (mode == 2) {
                    int h = (h_alap[i] + h_asap[i]) / 2;
                    if (live >= 44 && grow < 0) sc = -300000 + grow * 2000 + h;
                    else sc = h * 12 + (live >= 42 ? grow * 8000 : grow * 64) + (int)(rng() % 48);
                } else if (mode == 3) {
                    if (live >= 44 && grow < 0) sc = -300000 + grow * 2000 + (int)dag.usersOf[i].size() * 4;
                    else sc = grow * 400 - (dag.usersOf[i].empty() && live <= 42 ? 80 : 0) +
                              (int)dag.usersOf[i].size() * 6 + (int)(rng() % 64);
                } else if (mode == 4) {
                    int mup = 4;
                    for (int u : dag.usersOf[i]) if (pend[u] < mup) mup = pend[u];
                    if (live >= 44 && grow < 0) sc = -300000 + grow * 2000 + mup * 16;
                    else sc = grow * 500 + mup * 24 + (int)dag.usersOf[i].size() * 10 + (int)(rng() % 64);
                } else if (mode == 5 || mode == 6) {
                    bool inf = (t_focus >= 0) && (((dag.tmask[i] >> t_focus) & 1ULL) != 0);
                    int mc = 100000;
                    u64 m = dag.tmask[i];
                    while (m) { int ti = __builtin_ctzll(m); m &= m - 1; if (cone_rem[ti] > 0 && cone_rem[ti] < mc) mc = cone_rem[ti]; }
                    if (mc == 100000) mc = 0;
                    if (live >= 44 && grow < 0) sc = -300000 + grow * 2000 + (inf ? -4000 : 0) + mc;
                    else sc = (inf ? -60000 : 0) + mc * 300 + grow * (live >= 40 ? 15000 : 500) +
                              (dag.usersOf[i].empty() && live <= 42 ? -15000 : 0) + (int)(rng() % (mode == 5 ? 32 : 96));
                } else {
                    bool inf = (t_focus >= 0) && (((dag.tmask[i] >> t_focus) & 1ULL) != 0);
                    if (live >= 44 && grow < 0) sc = -300000 + grow * 2000 + (inf ? -3000 : 0) + h_alap[i];
                    else sc = h_alap[i] * 8 + (inf ? -20000 : 0) + grow * (live >= 42 ? 12000 : 200) + (int)(rng() % 48);
                }
                if (sc < bs) { bs = sc; bi = (int)k; }
            }
            if (bi < 0) { ok = false; break; }
            int i = ready[bi]; ready[bi] = ready.back(); ready.pop_back();
            int a = dag.ch[i].a, b = dag.ch[i].b;
            int ra = reg[a], rb = reg[b];
            if (--remUses[a] == 0) { fr[nfree++] = ra; live--; }
            if (b != a && --remUses[b] == 0) { fr[nfree++] = rb; live--; }
            if (nfree == 0) { ok = false; break; }
            int d = dag.usersOf[i].empty() ? fr[nfree - 1] : (live++, fr[--nfree]);
            reg[i] = d;
            out.p.push_back({ra, rb, d});
            out.ops.push_back(dag.ch[i].op);
            for (int u : dag.usersOf[i]) if (--pend[u] == 0) ready.push_back(u);
            u64 m = dag.tmask[i]; while (m) { int ti = __builtin_ctzll(m); m &= m - 1; cone_rem[ti]--; }
        }
        if (ok && (int)out.size() == dag.total) return true;
    }

    if (do_dfs && nowSec() < deadline) {
        DfsCtx ctx{ns, dag, h_alap, {}, {}, {}, {}, dag.init_cone_rem, {}, {}};
        ctx.remUses.resize(n); ctx.pend.assign(n, 0); ctx.reg.assign(n, -1); ctx.nhash.resize(n);
        for (size_t i = 0; i < n; ++i) {
            ctx.remUses[i] = (int)dag.usersOf[i].size();
            ctx.nhash[i] = splitmix64(i * 0x517cc1b727220a95ULL + 17ULL);
        }
        bool used[NR] = {false};
        for (int i = 0; i < ns; ++i) { ctx.reg[i] = i; used[i] = true; ctx.live++; }
        for (int r = NR - 1; r >= 0; --r) if (!used[r]) ctx.fr[ctx.nfree++] = r;
        for (int i = 0; i < ns; ++i) if (ctx.remUses[i] == 0) { ctx.fr[ctx.nfree++] = ctx.reg[i]; ctx.live--; }
        std::vector<int> ready;
        for (size_t i = ns; i < n; ++i) {
            if (!dag.need[i]) continue;
            int a = dag.ch[i].a, b = dag.ch[i].b;
            ctx.pend[i] = (a >= ns) + (b != a && b >= ns);
            if (ctx.pend[i] == 0) ready.push_back((int)i);
        }
        out.clear(); out.p.reserve(dag.total); out.ops.reserve(dag.total);
        ctx.deadline = deadline; ctx.out = &out;
        if (ctx.rec(0, ready, 0) && (int)out.size() == dag.total) return true;
    }
    return false;
}

static bool tryRematerializeSplit48(const Set &S, const std::vector<int> &pos,
                                    const std::unordered_map<u64, int> &orig_step,
                                    int max_step, int bestN, Prog &out, double deadline) {
    if (S.nalive > bestN - 2 || nowSec() >= deadline) return false;
    size_t n = S.N.size();
    int max_remat = std::min(2, bestN - 1 - S.nalive);
    for (int att = 0; att < 5 && nowSec() < deadline; ++att) {
        AcyclicDAG bdag;
        if (!buildAcyclicDAG(S, pos, orig_step, att == 0 ? 0 : 8, bdag, att % 3)) continue;
        if (bdag.total > bestN - 2) continue;
        std::vector<int> ho, ha, hl;
        computeDagHints(S, bdag, orig_step, max_step, ho, ha, hl);
        std::vector<int> remUses(n, 0), pend(n, 0), def_step(n, -1), live_at(bdag.total, 0);
        std::vector<std::vector<int>> use_steps(n);
        for (size_t i = 0; i < n; ++i) remUses[i] = (int)bdag.usersOf[i].size();
        int live = 0;
        for (int i = 0; i < S.ns; ++i) if (remUses[i] > 0) live++;
        std::vector<int> ready;
        for (size_t i = S.ns; i < n; ++i) {
            if (!bdag.need[i]) continue;
            int a = bdag.ch[i].a, b = bdag.ch[i].b;
            pend[i] = (a >= S.ns) + (b != a && b >= S.ns);
            if (pend[i] == 0) ready.push_back((int)i);
        }
        int peak = live;
        for (int step = 0; step < bdag.total && !ready.empty(); ++step) {
            int bi = 0, bs = std::numeric_limits<int>::max();
            for (size_t k = 0; k < ready.size(); ++k) {
                int i = ready[k];
                int a = bdag.ch[i].a, b = bdag.ch[i].b;
                int freed = (remUses[a] == 1) + (b != a && remUses[b] == 1);
                int grow = (bdag.usersOf[i].empty() ? 0 : 1) - freed;
                int sc = (live >= 45 && grow < 0 ? -200000 + grow * 2000 : 0) + hl[i] * 10 + grow * (live >= 42 ? 8000 : 100);
                if (sc < bs) { bs = sc; bi = (int)k; }
            }
            int i = ready[bi]; ready[bi] = ready.back(); ready.pop_back();
            int a = bdag.ch[i].a, b = bdag.ch[i].b;
            use_steps[a].push_back(step);
            if (b != a) use_steps[b].push_back(step);
            if (--remUses[a] == 0) live--;
            if (b != a && --remUses[b] == 0) live--;
            if (!bdag.usersOf[i].empty()) live++;
            def_step[i] = step; live_at[step] = live;
            if (live > peak) peak = live;
            for (int u : bdag.usersOf[i]) if (--pend[u] == 0) ready.push_back(u);
        }
        if (peak <= NR || peak > NR + max_remat + 2) continue;
        int t_lo = bdag.total, t_hi = -1;
        for (int s = 0; s < bdag.total; ++s) if (live_at[s] > NR) { t_lo = std::min(t_lo, s); t_hi = std::max(t_hi, s); }
        if (t_hi < t_lo) continue;

        struct RC { int u; Der d; int late_first, cov, span; bool small_or_start; };
        std::vector<RC> rcs;
        for (size_t u = S.ns; u < n; ++u) {
            if (!bdag.need[u] || use_steps[u].size() < 2) continue;
            if (def_step[u] >= t_lo || use_steps[u].back() <= t_hi) continue;
            int early_last = def_step[u], late_first = -1;
            bool has_mid = false;
            for (int us : use_steps[u]) {
                if (us <= t_lo) early_last = us;
                else if (us <= t_hi) { has_mid = true; break; }
                else if (late_first < 0) late_first = us;
            }
            if (has_mid || late_first < 0 || early_last == def_step[u]) continue;
            Der bd{0, -1, -1}; bool bss = false;
            for (const auto &d : S.N[u].ders) {
                if (!S.N[d.a].alive || !S.N[d.b].alive) continue;
                bool aok = (d.a < S.ns || bdag.need[d.a]) && def_step[d.a] < late_first && !use_steps[d.a].empty() && use_steps[d.a].back() >= late_first;
                bool bok = (d.b < S.ns || bdag.need[d.b]) && def_step[d.b] < late_first && !use_steps[d.b].empty() && use_steps[d.b].back() >= late_first;
                if (aok && bok) {
                    bool ss = (d.a < S.ns && d.b < S.ns) || (bitLen(S.N[u].v) <= 16);
                    if (bd.a < 0 || (ss && !bss)) { bd = d; bss = ss; }
                }
            }
            if (bd.a < 0) continue;
            rcs.push_back({(int)u, bd, late_first, std::min(t_hi, late_first - 1) - std::max(t_lo, early_last) + 1,
                           use_steps[u].back() - def_step[u], bss});
        }
        std::sort(rcs.begin(), rcs.end(), [](const RC &x, const RC &y) {
            if (x.small_or_start != y.small_or_start) return x.small_or_start > y.small_or_start;
            return x.cov != y.cov ? x.cov > y.cov : x.span > y.span;
        });
        int k_need = std::min(max_remat, std::max(1, peak - NR));
        for (int kt = k_need; kt <= max_remat && (int)rcs.size() >= kt; ++kt) {
            AcyclicDAG rdag = bdag; auto rho = ho, rha = ha, rhl = hl;
            std::unordered_set<int> used_u; int app = 0;
            for (const auto &rc : rcs) {
                if (app >= kt) break;
                if (used_u.count(rc.u) || used_u.count(rc.d.a) || used_u.count(rc.d.b)) continue;
                int u = rc.u, ul = (int)rdag.ch.size();
                rdag.ch.push_back(rc.d); rdag.need.push_back(1); rdag.usersOf.push_back({}); rdag.tmask.push_back(rdag.tmask[u]); rdag.total++;
                std::vector<int> early;
                for (int v : rdag.usersOf[u]) {
                    if (def_step[v] >= rc.late_first) {
                        if (rdag.ch[v].a == u) rdag.ch[v].a = ul;
                        if (rdag.ch[v].b == u) rdag.ch[v].b = ul;
                        rdag.usersOf[ul].push_back(v);
                    } else early.push_back(v);
                }
                if (early.empty() || rdag.usersOf[ul].empty()) continue;
                rdag.usersOf[u] = std::move(early);
                rdag.usersOf[rc.d.a].push_back(ul);
                if (rc.d.b != rc.d.a) rdag.usersOf[rc.d.b].push_back(ul);
                u64 m = rdag.tmask[ul]; while (m) { int ti = __builtin_ctzll(m); m &= m - 1; rdag.init_cone_rem[ti]++; }
                rho.push_back(rc.late_first); rha.push_back(std::max(0, rc.late_first - 1)); rhl.push_back(rc.late_first);
                used_u.insert(u); app++;
            }
            if (app > 0 && rdag.total < bestN &&
                scheduleExplicitDAG48(S.ns, rdag, rho, rha, rhl, 96, out, deadline, true) &&
                (int)out.size() < bestN && verifyProg(out)) return true;
        }
    }
    return false;
}

static bool scheduleRescue48(const Set &S, const Prog &guide, int tries, Prog &out,
                             int bestN, double deadline, bool allow_dfs,
                             long *dfs_wins = nullptr, long *remat_wins = nullptr) {
    if (!closure(S, true)) return false;
    size_t n = S.N.size();
    std::vector<int> pos(n, -1);
    for (size_t k = 0; k < ORD.size(); ++k) pos[ORD[k]] = (int)k;
    std::unordered_map<u64, int> orig_step;
    extractOrigSteps(guide, orig_step);
    int max_step = (int)guide.size() + 4;

    AcyclicDAG dag;
    std::vector<int> ho, ha, hl;
    int chunk = 32;
    int ndags = std::max(1, (tries + chunk - 1) / chunk);
    for (int di = 0; di < ndags && nowSec() < deadline; ++di) {
        if (!buildAcyclicDAG(S, pos, orig_step, di == 0 ? 0 : 12, dag, di == 0 ? 0 : (di % 3))) continue;
        computeDagHints(S, dag, orig_step, max_step, ho, ha, hl);
        int lt = std::min(chunk, tries - di * chunk);
        if (scheduleExplicitDAG48(S.ns, dag, ho, ha, hl, lt, out, deadline, false)) return true;
    }
    if (allow_dfs && nowSec() < deadline) {
        for (int att = 0; att < 5 && nowSec() < deadline; ++att) {
            if (!buildAcyclicDAG(S, pos, orig_step, att == 0 ? 0 : 12, dag, att % 3)) continue;
            computeDagHints(S, dag, orig_step, max_step, ho, ha, hl);
            if (scheduleExplicitDAG48(S.ns, dag, ho, ha, hl, 0, out, deadline, true)) {
                if (dfs_wins) (*dfs_wins)++;
                return true;
            }
        }
    }
    if (allow_dfs && S.nalive <= bestN - 2 && nowSec() < deadline) {
        if (tryRematerializeSplit48(S, pos, orig_step, max_step, bestN, out, deadline)) {
            if (remat_wins) (*remat_wins)++;
            return true;
        }
    }
    return false;
}

// ---------- Elite Pool (up to 8 Orthogonal Lineages, Internal Jaccard < 0.75) ----------
struct Elite {
    Prog prog;
    Set S;
    std::vector<u64> ivals;
    int len = 0;
};

static std::vector<u64> extractInternalVals(const Set &S) {
    std::vector<u64> v;
    for (size_t i = S.ns; i < S.N.size(); ++i)
        if (S.N[i].alive && !S.N[i].target) v.push_back(S.N[i].v);
    std::sort(v.begin(), v.end());
    return v;
}

static double jaccardSorted(const std::vector<u64> &a, const std::vector<u64> &b) {
    if (a.empty() && b.empty()) return 1.0;
    size_t i = 0, j = 0, inter = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) { inter++; i++; j++; }
        else if (a[i] < b[j]) i++;
        else j++;
    }
    size_t uni = a.size() + b.size() - inter;
    return uni == 0 ? 1.0 : (double)inter / (double)uni;
}

static void insertElite(std::vector<Elite> &pool, const Prog &pr, const Set &S) {
    Elite e{pr, S, extractInternalVals(S), (int)pr.size()};
    int most_sim = -1; double max_j = -1.0;
    for (size_t i = 0; i < pool.size(); ++i) {
        double j = jaccardSorted(e.ivals, pool[i].ivals);
        if (j > max_j) { max_j = j; most_sim = (int)i; }
    }
    if (max_j >= 0.75) {
        if (e.len < pool[most_sim].len) pool[most_sim] = std::move(e);
        return;
    }
    if (pool.size() < 8) {
        pool.push_back(std::move(e));
    } else {
        int worst = 0;
        for (size_t i = 1; i < pool.size(); ++i)
            if (pool[i].len > pool[worst].len) worst = (int)i;
        if (e.len < pool[worst].len) pool[worst] = std::move(e);
    }
    std::sort(pool.begin(), pool.end(), [](const Elite &x, const Elite &y) { return x.len < y.len; });
}

// ---------- Tabu Table ----------
struct TabuTable {
    std::unordered_map<u64, long> exp;
    void add(u64 v, long iter, int tenure) {
        if (TSET.count(v)) return;
        exp[v] = std::max(exp[v], iter + tenure);
    }
    inline bool has(u64 v, long iter) const {
        auto it = exp.find(v);
        return it != exp.end() && iter < it->second;
    }
    void gc(long iter) {
        for (auto it = exp.begin(); it != exp.end();) {
            if (iter >= it->second) it = exp.erase(it);
            else ++it;
        }
    }
};

// ---------- Core Module 1: 25%~48% Deep Multiplicative-Hub & Vertical Cluster Ruin ----------
static bool ruinDeepCluster(const Set &curS, const Prog &cur_prog,
                            const std::vector<Elite> &pool,
                            TabuTable &tabu, long iter,
                            int ruin_min_pct, int ruin_max_pct,
                            Set &V_out, std::vector<int> &T_miss_out,
                            bool &grafted_out) {
    grafted_out = false;
    if (!closure(curS, true)) return false;
    size_t n = curS.N.size();
    std::vector<int> pos(n, -1);
    for (size_t k = 0; k < ORD.size(); ++k) pos[ORD[k]] = (int)k;
    std::unordered_map<u64, int> orig_step;
    extractOrigSteps(cur_prog, orig_step);

    AcyclicDAG dag;
    if (!buildAcyclicDAG(curS, pos, orig_step, 4, dag, 0)) return false;

    int nt = (int)TARGETS.size();
    if (nt < 3) return false;
    std::vector<int> priv1(nt, 0);
    std::vector<int> mul_hubs;
    for (size_t u = curS.ns; u < n; ++u) {
        if (!dag.need[u]) continue;
        u64 tm = dag.tmask[u];
        int pc = __builtin_popcountll(tm);
        if (pc == 1 && !curS.N[u].target) {
            priv1[__builtin_ctzll(tm)]++;
        }
        bool is_mul = (dag.ch[u].op == '*' || dag.ch[u].op == '/');
        if (is_mul && pc >= 2 && pc <= std::max(14, nt / 2)) {
            mul_hubs.push_back((int)u);
        }
    }

    // Bias toward 25%..36% (65%) and 37%..48% (35%) while staying strictly inside [ruin_min_pct, ruin_max_pct]
    int span_pct = std::max(1, ruin_max_pct - ruin_min_pct + 1);
    int pct = ruin_min_pct + (int)(rng() % span_pct);
    if ((rng() % 100) < 65 && ruin_max_pct > ruin_min_pct + 6) {
        pct = ruin_min_pct + (int)(rng() % std::max(1, span_pct / 2));
    }
    int target_drop = std::max(8, curS.nalive * pct / 100);
    int max_drop = std::max(target_drop + 4, curS.nalive * ruin_max_pct / 100);
    int max_tsub = std::min(14, std::max(5, nt - 2));

    std::vector<char> removed(n, 0);
    u64 tsub_mask = 0;

    // Strictly mandatory upward-closed cone + 100%-private nodes (never cascades semi-shared hubs uncontrollably)
    auto closeMandatory = [&]() -> int {
        std::vector<int> q;
        for (size_t u = curS.ns; u < n; ++u) if (removed[u]) q.push_back((int)u);
        size_t head = 0;
        bool ch = true;
        while (ch) {
            ch = false;
            while (head < q.size()) {
                int u = q[head++];
                if (curS.N[u].target) {
                    auto it = TIDX.find(curS.N[u].v);
                    if (it != TIDX.end() && it->second < 64) tsub_mask |= (1ULL << it->second);
                }
                for (int w : dag.usersOf[u]) {
                    if (!removed[w]) { removed[w] = 1; q.push_back(w); }
                }
            }
            for (size_t u = curS.ns; u < n; ++u) {
                if (!dag.need[u] || removed[u]) continue;
                u64 tm = dag.tmask[u];
                if (tm != 0 && (tm & ~tsub_mask) == 0) {
                    removed[u] = 1;
                    q.push_back((int)u);
                    ch = true;
                }
            }
        }
        int cnt = 0;
        for (size_t u = curS.ns; u < n; ++u) if (removed[u]) cnt++;
        return cnt;
    };

    // Selectively demolish 1..4 semi-shared {*,/} hubs (>=50% overlap with tsub_mask) until target_drop (within max_drop & max_tsub)
    auto demolishSemiShared = [&]() -> int {
        int cur_cnt = closeMandatory();
        int semi_lim = 2 + (int)(rng() % 3);
        int demolished = 0;
        for (size_t u = curS.ns; u < n && demolished < semi_lim && cur_cnt < target_drop + 4; ++u) {
            if (!dag.need[u] || removed[u]) continue;
            if (dag.ch[u].op != '*' && dag.ch[u].op != '/') continue;
            u64 tm = dag.tmask[u];
            int tot = __builtin_popcountll(tm);
            int hit = __builtin_popcountll(tm & tsub_mask);
            if (tot < 2 || tot > 12 || hit * 2 < tot) continue;
            auto b_rem = removed; u64 b_tm = tsub_mask;
            removed[u] = 1;
            int nc = closeMandatory();
            if (nc <= max_drop && __builtin_popcountll(tsub_mask) <= max_tsub) {
                cur_cnt = nc;
                demolished++;
            } else {
                removed = std::move(b_rem);
                tsub_mask = b_tm;
            }
        }
        return cur_cnt;
    };

    bool hub_mode = (!mul_hubs.empty() && (rng() % 100) < 40);
    if (hub_mode) {
        int kh = 1 + (int)(rng() % 3);
        for (int s = 0; s < kh && !mul_hubs.empty(); ++s) {
            int best_h = -1; double best_w = -1.0;
            for (int r = 0; r < 8; ++r) {
                int h = mul_hubs[rng() % mul_hubs.size()];
                if (removed[h]) continue;
                u64 tm = dag.tmask[h];
                if (__builtin_popcountll(tm | tsub_mask) > max_tsub) continue;
                int psum = 1;
                while (tm) { int ti = __builtin_ctzll(tm); tm &= tm - 1; psum += priv1[ti]; }
                double w = (double)psum / (1.0 + 0.5 * __builtin_popcountll(dag.tmask[h]));
                if (w > best_w) { best_w = w; best_h = h; }
            }
            if (best_h < 0) break;
            auto backup_rem = removed;
            u64 backup_tm = tsub_mask;
            removed[best_h] = 1;
            int cnt = closeMandatory();
            if (cnt > target_drop + 4 || __builtin_popcountll(tsub_mask) > max_tsub) {
                removed = std::move(backup_rem);
                tsub_mask = backup_tm;
                continue;
            }
            if (cnt >= target_drop) break;
        }
    }

    // Grow T_sub by priv1-weighted / high-yield targets until reaching target_drop (and >=5 targets)
    int cur_dropped = closeMandatory();
    int max_t_cur = std::min(max_tsub, std::max(5, 4 + target_drop / 5));
    for (int step = 0; step < max_t_cur && __builtin_popcountll(tsub_mask) < max_t_cur &&
                       (cur_dropped < target_drop || __builtin_popcountll(tsub_mask) < 5); ++step) {
        int best_ti = -1; double best_sc = -1e18;
        for (int ti = 0; ti < nt && ti < 64; ++ti) {
            if ((tsub_mask >> ti) & 1ULL) continue;
            // Strongly prefer bloated targets (high priv1) + shared {*,/} hubs with T_sub!
            double sc = 0.5 + 3.8 * priv1[ti];
            if (tsub_mask) {
                int shared_mul = 0, shared_add = 0;
                for (size_t u = curS.ns; u < n; ++u) {
                    if (dag.need[u] && ((dag.tmask[u] >> ti) & 1ULL) && (dag.tmask[u] & tsub_mask)) {
                        int pc = __builtin_popcountll(dag.tmask[u]);
                        if (pc <= 10) {
                            if (dag.ch[u].op == '*' || dag.ch[u].op == '/') shared_mul++;
                            else shared_add++;
                        }
                    }
                }
                sc += 1.6 * shared_mul + 0.5 * shared_add;
                u64 T = TARGETS[ti];
                int bt = bitLen(T);
                u64 m = tsub_mask;
                double prox = 0.0;
                while (m) {
                    int tj = __builtin_ctzll(m); m &= m - 1;
                    if (std::abs(bt - bitLen(TARGETS[tj])) <= 2) prox += 0.4;
                    u64 diff = (T > TARGETS[tj]) ? (T - TARGETS[tj]) : (TARGETS[tj] - T);
                    if (diff < std::max(T, TARGETS[tj]) / 8) prox += 0.9;
                }
                sc += prox;
            }
            sc += (double)(rng() % 1000) * 0.005;
            if (sc > best_sc) { best_sc = sc; best_ti = ti; }
        }
        if (best_ti < 0) break;
        auto backup_rem = removed;
        u64 backup_tm = tsub_mask;
        tsub_mask |= (1ULL << best_ti);
        int tid = curS.find(TARGETS[best_ti]);
        if (tid >= 0) removed[tid] = 1;
        int cnt = closeMandatory();
        if (cnt > max_drop && cur_dropped >= std::max(6, target_drop / 2)) {
            removed = std::move(backup_rem);
            tsub_mask = backup_tm;
            break;
        }
        cur_dropped = cnt;
    }
    cur_dropped = demolishSemiShared();

    if (cur_dropped < 4 || tsub_mask == 0) return false;

    // Register 1..3 demolished {*,/} hubs in TabuTable (tenure 18..32)
    std::vector<u64> dem_mul;
    for (size_t u = curS.ns; u < n; ++u) {
        if (removed[u] && !curS.N[u].target && (dag.ch[u].op == '*' || dag.ch[u].op == '/'))
            dem_mul.push_back(curS.N[u].v);
    }
    if (!dem_mul.empty()) {
        int ntabu = std::min((int)dem_mul.size(), 1 + (int)(rng() % 3));
        for (int k = 0; k < ntabu; ++k) {
            u64 v = dem_mul[rng() % dem_mul.size()];
            tabu.add(v, iter, 18 + (int)(rng() % 15));
        }
    }

    // Build surviving residual Set V = G \ C
    V_out = Set{};
    V_out.ns = curS.ns;
    for (int i = 0; i < curS.ns; ++i) {
        V_out.N.push_back({curS.N[i].v, true, curS.N[i].target, true, {}});
        V_out.idx.emplace(curS.N[i].v, i);
    }
    for (size_t u = curS.ns; u < n; ++u) {
        if (curS.N[u].alive && dag.need[u] && !removed[u]) {
            int id = (int)V_out.N.size();
            V_out.N.push_back({curS.N[u].v, false, curS.N[u].target, true, {}});
            V_out.idx.emplace(curS.N[u].v, id);
            V_out.nalive++;
        }
    }
    for (size_t i = V_out.ns; i < V_out.N.size(); ++i) deriveAll(V_out, (int)i);
    closure(V_out, false);
    pruneUngen(V_out);
    compactSet(V_out);

    T_miss_out.clear();
    for (int ti = 0; ti < nt; ++ti)
        if (V_out.find(TARGETS[ti]) < 0) T_miss_out.push_back(ti);
    if (T_miss_out.empty()) return false;

    // Cross-Basin Hub-Cluster Grafting (45% prob when >=2 orthogonal elites exist)
    if (pool.size() >= 2 && (rng() % 100) < 45) {
        auto cur_iv = extractInternalVals(curS);
        std::vector<int> ortho;
        for (size_t i = 0; i < pool.size(); ++i) {
            if (jaccardSorted(cur_iv, pool[i].ivals) < 0.70) ortho.push_back((int)i);
        }
        if (!ortho.empty()) {
            const Elite &alt = pool[ortho[rng() % ortho.size()]];
            if (closure(alt.S, true)) {
                size_t an = alt.S.N.size();
                std::vector<int> apos(an, -1);
                for (size_t k = 0; k < ORD.size(); ++k) apos[ORD[k]] = (int)k;
                std::unordered_map<u64, int> aos;
                extractOrigSteps(alt.prog, aos);
                AcyclicDAG adag;
                if (buildAcyclicDAG(alt.S, apos, aos, 0, adag, 0)) {
                    // Sort T_miss by topological position in B_alt (earlier = smaller self-contained cone!) with light noise
                    std::vector<int> t_shuf = T_miss_out;
                    std::sort(t_shuf.begin(), t_shuf.end(), [&](int a, int b) {
                        int ia = alt.S.find(TARGETS[a]), ib = alt.S.find(TARGETS[b]);
                        int pa = (ia >= 0 ? apos[ia] : 9999) + (int)(rng() % 30);
                        int pb = (ib >= 0 ? apos[ib] : 9999) + (int)(rng() % 30);
                        return pa < pb;
                    });
                    bool full_bridge = ((rng() % 100) < 45);
                    size_t take_t = full_bridge
                        ? t_shuf.size()
                        : std::max<size_t>(2, (t_shuf.size() * (35 + (rng() % 31))) / 100);
                    take_t = std::min(take_t, t_shuf.size());

                    // Add earliest-topo targets from B_alt one-by-one while grafted subcone <= max_graft
                    int max_graft = std::max(28, curS.nalive * 45 / 100);
                    std::vector<char> vis(an, 0);
                    std::vector<int> sub;
                    for (size_t k = 0; k < take_t; ++k) {
                        int tid = alt.S.find(TARGETS[t_shuf[k]]);
                        if (tid < 0 || !adag.need[tid] || vis[tid]) continue;
                        std::vector<int> delta;
                        std::vector<char> dvis = vis;
                        std::vector<int> stk = {tid};
                        dvis[tid] = 1;
                        while (!stk.empty()) {
                            int u = stk.back(); stk.pop_back();
                            if (V_out.find(alt.S.N[u].v) >= 0) continue;
                            if (!alt.S.N[u].target && tabu.has(alt.S.N[u].v, iter) && !full_bridge) continue;
                            delta.push_back(u);
                            int a = adag.ch[u].a, b = adag.ch[u].b;
                            if (a >= 0 && !dvis[a]) { dvis[a] = 1; stk.push_back(a); }
                            if (b >= 0 && !dvis[b]) { dvis[b] = 1; stk.push_back(b); }
                        }
                        if ((int)(sub.size() + delta.size()) <= max_graft || sub.empty()) {
                            vis = std::move(dvis);
                            sub.insert(sub.end(), delta.begin(), delta.end());
                        }
                    }
                    if (!sub.empty() && (int)sub.size() <= std::max(max_graft, curS.nalive * 70 / 100)) {
                        std::sort(sub.begin(), sub.end(), [&](int x, int y) { return apos[x] < apos[y]; });
                        for (int u : sub) addVal(V_out, alt.S.N[u].v);
                        closure(V_out, false);
                        pruneUngen(V_out);
                        compactSet(V_out);
                        grafted_out = true;
                        T_miss_out.clear();
                        for (int ti = 0; ti < nt; ++ti)
                            if (V_out.find(TARGETS[ti]) < 0) T_miss_out.push_back(ti);
                    }
                }
            }
        }
    }
    return true;
}

// ---------- Core Module 2: Radix-Sorted M2 Two-Pointer + Shift-Quotient Incremental Regrowth ----------
struct M1Ent {
    u64 val;
    u16 va, vb;
    u8 op, pen; // op: 0:+, 1:-, 2:*, 3:/
};
struct M2Ent {
    u64 val;
    u32 m1_idx; // bit 31 set => index into m1_delta, else index into m1
    u16 vc;
    u8 op2, pen; // op2: 0:m1+vc, 1:m1-vc, 2:vc-m1, 3:m1*vc, 4:m1/vc, 5:vc/m1
};

template <typename T>
static void radixSortVal(std::vector<T> &vec, std::vector<T> &tmp, std::vector<u32> &cnt, u64 lim) {
    if (vec.size() <= 1024) {
        std::sort(vec.begin(), vec.end(), [](const T &x, const T &y) { return x.val < y.val; });
        return;
    }
    int lb = bitLen(lim);
    if (lb > 56) {
        std::sort(vec.begin(), vec.end(), [](const T &x, const T &y) { return x.val < y.val; });
        return;
    }
    static constexpr u32 RAD = 1u << 14, RMASK = RAD - 1;
    int passes = (lb + 13) / 14;
    tmp.resize(vec.size());
    cnt.resize(RAD);
    for (int p = 0; p < passes; ++p) {
        int sh = p * 14;
        std::memset(cnt.data(), 0, RAD * sizeof(u32));
        for (const auto &e : vec) cnt[(e.val >> sh) & RMASK]++;
        u32 sum = 0;
        for (u32 b = 0; b < RAD; ++b) { u32 c = cnt[b]; cnt[b] = sum; sum += c; }
        for (const auto &e : vec) tmp[cnt[(e.val >> sh) & RMASK]++] = e;
        vec.swap(tmp);
    }
}

struct MitmWS {
    std::vector<u64> v_vals;
    std::vector<u8> v_pen;
    std::unordered_map<u64, u16> v_map;

    std::vector<M1Ent> m1, m1_d;
    std::vector<u64> m1_vals, m1d_vals;
    std::vector<u32> bloom_m1;
    u32 gen_m1 = 1;

    std::vector<M2Ent> m2, m2_tmp, m2_d, m2d_tmp;
    std::vector<u64> m2_vals, m2d_vals;
    std::vector<u64> bloom_m2, bloom_md;
    std::vector<u32> rcnt;

    MitmWS() {
        bloom_m1.assign(M1_BLOOM_SIZE, 0);
        bloom_m2.assign(M2_BLOOM_BITS >> 6, 0);
        bloom_md.assign(MD_BLOOM_BITS >> 6, 0);
        m1.reserve(16384); m1_d.reserve(4096);
        m2.reserve(1200000); m2_tmp.reserve(1200000); m2_vals.reserve(1200000);
        m2_d.reserve(32000); m2d_tmp.reserve(32000); m2d_vals.reserve(32000);
        rcnt.resize(1u << 14);
    }

    inline void setB2(u64 v) { u32 h = (u32)(splitmix64(v) & M2_BLOOM_MASK); bloom_m2[h >> 6] |= (1ULL << (h & 63)); }
    inline bool hasB2(u64 v) const { u32 h = (u32)(splitmix64(v) & M2_BLOOM_MASK); return (bloom_m2[h >> 6] >> (h & 63)) & 1ULL; }
    inline void setBD(u64 v) { u32 h = (u32)(splitmix64(v) & MD_BLOOM_MASK); bloom_md[h >> 6] |= (1ULL << (h & 63)); }
    inline bool hasBD(u64 v) const { u32 h = (u32)(splitmix64(v) & MD_BLOOM_MASK); return (bloom_md[h >> 6] >> (h & 63)) & 1ULL; }

    inline int findV(u64 v) const { auto it = v_map.find(v); return it == v_map.end() ? -1 : (int)it->second; }
    inline int findM1(u64 v) const {
        if (bloom_m1[splitmix64(v) & M1_BLOOM_MASK] != gen_m1) return -1;
        auto it = std::lower_bound(m1_vals.begin(), m1_vals.end(), v);
        return (it != m1_vals.end() && *it == v) ? (int)(it - m1_vals.begin()) : -1;
    }
    inline int findM1D(u64 v) const {
        if (m1d_vals.empty()) return -1;
        auto it = std::lower_bound(m1d_vals.begin(), m1d_vals.end(), v);
        return (it != m1d_vals.end() && *it == v) ? (int)(it - m1d_vals.begin()) : -1;
    }
    inline int findM2(u64 v) const {
        if (m2_vals.empty() || !hasB2(v)) return -1;
        auto it = std::lower_bound(m2_vals.begin(), m2_vals.end(), v);
        return (it != m2_vals.end() && *it == v) ? (int)(it - m2_vals.begin()) : -1;
    }
    inline int findM2D(u64 v) const {
        if (m2d_vals.empty() || !hasBD(v)) return -1;
        auto it = std::lower_bound(m2d_vals.begin(), m2d_vals.end(), v);
        return (it != m2d_vals.end() && *it == v) ? (int)(it - m2d_vals.begin()) : -1;
    }

    void initFromSet(const Set &V, const Prog &guide, const TabuTable &tabu, long iter, int m2_cap) {
        // 1) Compute reg_pen(v) from guide_prog liveness profile
        std::unordered_map<u64, u8> pen_map;
        {
            u64 R[NR] = {0};
            int last_read[NR]; std::fill(last_read, last_read + NR, -1);
            for (int s = 0; s < (int)guide.size(); ++s) {
                last_read[guide.p[s][0]] = s; last_read[guide.p[s][1]] = s;
            }
            std::vector<int> live_at(guide.size() + 1, 0);
            std::unordered_map<u64, int> last_u;
            bool live[NR] = {false}; int cur = 0;
            for (int i = 0; i < (int)STARTS.size() && i < NR; ++i) {
                R[i] = STARTS[i]; last_u[R[i]] = (int)guide.size();
                if (last_read[i] >= 0) { live[i] = true; cur++; }
            }
            live_at[0] = cur;
            for (int s = 0; s < (int)guide.size(); ++s) {
                int a = guide.p[s][0], b = guide.p[s][1], d = guide.p[s][2];
                last_u[R[a]] = std::max(last_u[R[a]], s);
                last_u[R[b]] = std::max(last_u[R[b]], s);
                u64 out = 0;
                if (!applyOp(guide.ops[s], R[a], R[b], out)) break;
                if (last_read[a] == s && live[a]) { live[a] = false; cur--; }
                if (b != a && last_read[b] == s && live[b]) { live[b] = false; cur--; }
                R[d] = out;
                if (last_read[d] > s) { if (!live[d]) { live[d] = true; cur++; } }
                else { if (live[d]) { live[d] = false; cur--; } }
                live_at[s + 1] = cur;
            }
            // Suffix max of live_at
            int nsteps = (int)guide.size();
            std::vector<int> suf_max(nsteps + 2, 0);
            for (int s = nsteps; s >= 0; --s) suf_max[s] = std::max(live_at[s], suf_max[s + 1]);
            for (const auto &kv : last_u) {
                int lu = std::min(nsteps, kv.second);
                int mx = suf_max[lu];
                pen_map[kv.first] = (mx >= 44) ? 1 : 0;
            }
        }

        v_vals.clear(); v_pen.clear(); v_map.clear();
        for (size_t i = 0; i < V.N.size(); ++i) {
            if (!V.N[i].alive) continue;
            u64 val = V.N[i].v;
            u16 id = (u16)v_vals.size();
            v_vals.push_back(val);
            v_pen.push_back(V.N[i].start ? 0 : (pen_map.count(val) ? pen_map[val] : 0));
            v_map[val] = id;
        }
        int nv = (int)v_vals.size();

        // 2) Build M1(V)
        m1.clear();
        for (int i = 0; i < nv; ++i) {
            u64 a = v_vals[i]; u8 pa = v_pen[i];
            for (int j = i; j < nv; ++j) {
                u64 b = v_vals[j]; u8 p = (u8)(pa + v_pen[j]);
                if (p > 2) continue;
                auto push1 = [&](u64 v, u8 op, int x, int y) {
                    if (v < 1 || v > LIMIT || v_map.count(v) || tabu.has(v, iter)) return;
                    m1.push_back({v, (u16)x, (u16)y, op, p});
                };
                if ((u128)a + b <= LIMIT) push1(a + b, 0, i, j);
                if (a > b) {
                    push1(a - b, 1, i, j);
                    if (b >= 2 && a % b == 0) push1(a / b, 3, i, j);
                } else if (b > a) {
                    push1(b - a, 1, j, i);
                    if (a >= 2 && b % a == 0) push1(b / a, 3, j, i);
                }
                if (a >= 2 && b >= 2 && (u128)a * b <= LIMIT) push1(a * b, 2, i, j);
            }
        }
        std::sort(m1.begin(), m1.end(), [](const M1Ent &x, const M1Ent &y) {
            return x.val != y.val ? x.val < y.val : (x.pen != y.pen ? x.pen < y.pen : x.op < y.op);
        });
        if (++gen_m1 == 0) { std::memset(bloom_m1.data(), 0, bloom_m1.size() * sizeof(u32)); gen_m1 = 1; }
        m1_vals.clear();
        size_t w1 = 0;
        for (size_t i = 0; i < m1.size(); ++i) {
            if (w1 == 0 || m1[i].val != m1[w1 - 1].val) {
                m1[w1++] = m1[i];
                m1_vals.push_back(m1[i].val);
                bloom_m1[splitmix64(m1[i].val) & M1_BLOOM_MASK] = gen_m1;
            }
        }
        m1.resize(w1);

        // 3) Build Radix-Sorted M2(V) up to m2_cap (concentrated in [1, min(LIMIT, 2*max_T)]!)
        u64 max_t = 1;
        for (u64 t : TARGETS) if (t > max_t) max_t = t;
        u64 m2_val_lim = ((u128)max_t * 2 <= LIMIT) ? (max_t * 2) : LIMIT;

        m2.clear();
        size_t n1 = m1.size();
        size_t est_raw = n1 * (size_t)nv * 3;
        size_t target_raw = (size_t)m2_cap * 19 / 10;
        std::vector<u32> sel_m1;
        if (est_raw <= target_raw || nv == 0) {
            sel_m1.resize(n1);
            std::iota(sel_m1.begin(), sel_m1.end(), 0u);
        } else {
            size_t n1_budget = std::min(n1, std::max<size_t>(2200, target_raw / ((size_t)nv * 3)));
            size_t split_idx = (size_t)(std::lower_bound(m1_vals.begin(), m1_vals.end(), (1ULL << 26)) - m1_vals.begin());
            size_t low_take = std::min(split_idx, n1_budget * 5 / 10);
            size_t hi_cnt = n1 - split_idx;
            size_t hi_take = std::min(hi_cnt, n1_budget - low_take);
            sel_m1.reserve(low_take + hi_take);
            if (low_take > 0) {
                double st = (double)split_idx / (double)low_take;
                for (size_t k = 0; k < low_take; ++k) sel_m1.push_back((u32)std::min(split_idx - 1, (size_t)(k * st)));
            }
            if (hi_take > 0) {
                double st = (double)hi_cnt / (double)hi_take;
                for (size_t k = 0; k < hi_take; ++k) sel_m1.push_back((u32)(split_idx + std::min(hi_cnt - 1, (size_t)(k * st))));
            }
        }

        for (u32 i : sel_m1) {
            u64 mv = m1[i].val; u8 mp = m1[i].pen;
            if (mp >= 2) continue;
            for (int j = 0; j < nv; ++j) {
                u8 tp = (u8)(mp + v_pen[j]);
                if (tp > 2) continue;
                u64 cv = v_vals[j];
                if ((u128)mv + cv <= m2_val_lim) m2.push_back({mv + cv, i, (u16)j, 0, tp});
                if (mv > cv) {
                    if (mv - cv <= m2_val_lim) m2.push_back({mv - cv, i, (u16)j, 1, tp});
                    if (cv >= 2 && mv % cv == 0 && mv / cv <= m2_val_lim) m2.push_back({mv / cv, i, (u16)j, 4, tp});
                } else if (cv > mv) {
                    if (cv - mv <= m2_val_lim) m2.push_back({cv - mv, i, (u16)j, 2, tp});
                    if (mv >= 2 && cv % mv == 0 && cv / mv <= m2_val_lim) m2.push_back({cv / mv, i, (u16)j, 5, tp});
                }
                if (cv >= 2 && mv >= 2 && (u128)mv * cv <= m2_val_lim) m2.push_back({mv * cv, i, (u16)j, 3, tp});
            }
        }
        radixSortVal(m2, m2_tmp, rcnt, LIMIT);
        std::memset(bloom_m2.data(), 0, bloom_m2.size() * sizeof(u64));
        m2_vals.clear();
        size_t w2 = 0, p1 = 0;
        for (size_t i = 0; i < m2.size(); ++i) {
            u64 v = m2[i].val;
            if (w2 > 0 && v == m2[w2 - 1].val) continue;
            if (v_map.count(v) || tabu.has(v, iter)) continue;
            while (p1 < m1_vals.size() && m1_vals[p1] < v) p1++;
            if (p1 < m1_vals.size() && m1_vals[p1] == v) continue;
            m2[w2++] = m2[i];
            m2_vals.push_back(v);
            setB2(v);
        }
        m2.resize(w2);
        if ((int)m2.size() > m2_cap) {
            double step = (double)m2.size() / (double)m2_cap;
            std::memset(bloom_m2.data(), 0, bloom_m2.size() * sizeof(u64));
            m2_vals.clear();
            size_t wk = 0;
            for (int k = 0; k < m2_cap; ++k) {
                size_t idx = std::min(m2.size() - 1, (size_t)(k * step));
                if (wk > 0 && m2[idx].val == m2[wk - 1].val) continue;
                m2[wk++] = m2[idx];
                m2_vals.push_back(m2[idx].val);
                setB2(m2[idx].val);
            }
            m2.resize(wk);
        }

        // Clear incremental slices
        m1_d.clear(); m1d_vals.clear();
        m2_d.clear(); m2d_vals.clear();
        std::memset(bloom_md.data(), 0, bloom_md.size() * sizeof(u64));
    }

    // Incrementally add newly committed nodes to V and update small M1_delta + M2_delta (~20k, <0.2ms!)
    void addNodesIncremental(const std::vector<u64> &new_vals, const TabuTable &tabu, long iter) {
        std::vector<u16> added_ids;
        for (u64 v : new_vals) {
            if (v < 1 || v > LIMIT || v_map.count(v)) continue;
            u16 id = (u16)v_vals.size();
            v_vals.push_back(v);
            v_pen.push_back(0);
            v_map[v] = id;
            added_ids.push_back(id);
        }
        if (added_ids.empty()) return;

        int nv = (int)v_vals.size();
        std::vector<M1Ent> fresh_m1;
        fresh_m1.reserve(added_ids.size() * nv * 3);
        for (u16 ni : added_ids) {
            u64 a = v_vals[ni];
            for (int j = 0; j < nv; ++j) {
                u64 b = v_vals[j];
                auto push1 = [&](u64 v, u8 op, u16 x, u16 y) {
                    if (v < 1 || v > LIMIT || v_map.count(v) || tabu.has(v, iter) || findM1(v) >= 0) return;
                    fresh_m1.push_back({v, x, y, op, v_pen[j]});
                };
                if ((u128)a + b <= LIMIT) push1(a + b, 0, ni, (u16)j);
                if (a > b) {
                    push1(a - b, 1, ni, (u16)j);
                    if (b >= 2 && a % b == 0) push1(a / b, 3, ni, (u16)j);
                } else if (b > a) {
                    push1(b - a, 1, (u16)j, ni);
                    if (a >= 2 && b % a == 0) push1(b / a, 3, (u16)j, ni);
                }
                if (a >= 2 && b >= 2 && (u128)a * b <= LIMIT) push1(a * b, 2, ni, (u16)j);
            }
        }
        // Keep ALL fresh M1_delta entries (stratified downsample ONLY if > 6000; NEVER chop off large target sums!)
        std::sort(fresh_m1.begin(), fresh_m1.end(), [](const M1Ent &x, const M1Ent &y) { return x.val < y.val; });
        for (const auto &e : fresh_m1) {
            if (findM1D(e.val) < 0 && (m1_d.empty() || m1_d.back().val != e.val)) m1_d.push_back(e);
        }
        std::sort(m1_d.begin(), m1_d.end(), [](const M1Ent &x, const M1Ent &y) { return x.val < y.val; });
        m1_d.erase(std::unique(m1_d.begin(), m1_d.end(), [](const M1Ent &x, const M1Ent &y) { return x.val == y.val; }), m1_d.end());
        if (m1_d.size() > 6000) {
            double step = (double)m1_d.size() / 6000.0;
            size_t wk = 0;
            for (int k = 0; k < 6000; ++k) m1_d[wk++] = m1_d[std::min(m1_d.size() - 1, (size_t)(k * step))];
            m1_d.resize(wk);
        }
        m1d_vals.resize(m1_d.size());
        for (size_t i = 0; i < m1_d.size(); ++i) m1d_vals[i] = m1_d[i].val;

        // Build M2_delta (<= 10,000 entries, <0.2ms): (m1_d op V) U (sample(m1) op added_ids)
        m2_d.clear();
        size_t n1d = m1_d.size();
        size_t max_m1d_use = std::min<size_t>(n1d, 180);
        double st_d = (n1d > max_m1d_use) ? ((double)n1d / (double)max_m1d_use) : 1.0;
        for (size_t k = 0; k < max_m1d_use; ++k) {
            u32 idx = (n1d > max_m1d_use) ? std::min<u32>((u32)n1d - 1, (u32)(k * st_d)) : (u32)k;
            u64 mv = m1_d[idx].val;
            u32 tag = idx | 0x80000000U;
            for (int j = 0; j < nv; ++j) {
                u64 cv = v_vals[j];
                if ((u128)mv + cv <= LIMIT) m2_d.push_back({mv + cv, tag, (u16)j, 0, 0});
                if (mv > cv) m2_d.push_back({mv - cv, tag, (u16)j, 1, 0});
                else if (cv > mv) m2_d.push_back({cv - mv, tag, (u16)j, 2, 0});
                if (cv >= 2 && mv >= 2 && (u128)mv * cv <= LIMIT) m2_d.push_back({mv * cv, tag, (u16)j, 3, 0});
            }
        }
        size_t n1_old = m1.size();
        size_t use_old = std::min<size_t>(n1_old, 1500);
        double st_o = (n1_old > use_old) ? ((double)n1_old / (double)use_old) : 1.0;
        for (u16 ni : added_ids) {
            u64 cv = v_vals[ni];
            for (size_t k = 0; k < use_old; ++k) {
                u32 idx = (n1_old > use_old) ? std::min<u32>((u32)n1_old - 1, (u32)(k * st_o)) : (u32)k;
                u64 mv = m1[idx].val;
                if ((u128)mv + cv <= LIMIT) m2_d.push_back({mv + cv, idx, ni, 0, 0});
                if (mv > cv) m2_d.push_back({mv - cv, idx, ni, 1, 0});
                else if (cv > mv) m2_d.push_back({cv - mv, idx, ni, 2, 0});
                if (cv >= 2 && mv >= 2 && (u128)mv * cv <= LIMIT) m2_d.push_back({mv * cv, idx, ni, 3, 0});
            }
        }
        radixSortVal(m2_d, m2d_tmp, rcnt, LIMIT);
        std::memset(bloom_md.data(), 0, bloom_md.size() * sizeof(u64));
        m2d_vals.clear();
        size_t wd = 0;
        for (size_t i = 0; i < m2_d.size(); ++i) {
            u64 v = m2_d[i].val;
            if (wd > 0 && v == m2_d[wd - 1].val) continue;
            if (v_map.count(v) || tabu.has(v, iter)) continue;
            m2_d[wd++] = m2_d[i];
            m2d_vals.push_back(v);
            setBD(v);
        }
        m2_d.resize(wd);
        if (m2_d.size() > 10000) {
            double step = (double)m2_d.size() / 10000.0;
            std::memset(bloom_md.data(), 0, bloom_md.size() * sizeof(u64));
            m2d_vals.clear();
            size_t wk = 0;
            for (int k = 0; k < 10000; ++k) {
                size_t idx = std::min(m2_d.size() - 1, (size_t)(k * step));
                if (wk > 0 && m2_d[idx].val == m2_d[wk - 1].val) continue;
                m2_d[wk++] = m2_d[idx];
                m2d_vals.push_back(m2_d[idx].val);
                setBD(m2_d[idx].val);
            }
            m2_d.resize(wk);
        }
    }
};

struct CandRecipe {
    int ti = -1;
    u8 nvals = 0;
    u8 reg_pen = 0;
    u64 vals[8]; // new values to add (in topological order, ending with TARGETS[ti])
};

static inline void pushRecVal(CandRecipe &r, const MitmWS &ws, u64 v) {
    if (v == 0 || ws.findV(v) >= 0) return;
    for (int k = 0; k < (int)r.nvals; ++k) if (r.vals[k] == v) return;
    if (r.nvals < 8) r.vals[r.nvals++] = v;
}
static inline void addM1ToRec(CandRecipe &r, const MitmWS &ws, u32 idx_tagged) {
    bool is_d = (idx_tagged & 0x80000000U) != 0;
    u32 idx = idx_tagged & 0x7FFFFFFFU;
    const M1Ent &e = is_d ? ws.m1_d[idx] : ws.m1[idx];
    r.reg_pen = (u8)std::min(255, (int)r.reg_pen + e.pen);
    pushRecVal(r, ws, e.val);
}
static inline void addM2ToRec(CandRecipe &r, const MitmWS &ws, u32 idx, bool is_delta) {
    const M2Ent &e = is_delta ? ws.m2_d[idx] : ws.m2[idx];
    addM1ToRec(r, ws, e.m1_idx);
    r.reg_pen = (u8)std::min(255, (int)r.reg_pen + e.pen);
    pushRecVal(r, ws, e.val);
}

// Two-pointer linear scan on sorted M for a + b == T and a - b == T
static void scanTwoPtrAdd(const std::vector<u64> &M, u64 T, int max_hits,
                          std::vector<std::pair<u32, u32>> &sums,
                          std::vector<std::pair<u32, u32>> &diffs) {
    sums.clear(); diffs.clear();
    size_t n = M.size();
    if (n < 2) return;
    if (T >= M[0] * 2 && T <= M[n - 1] * 2) {
        size_t lo = 0;
        auto it = std::lower_bound(M.begin(), M.end(), T);
        size_t hi = (it == M.end()) ? (n - 1) : (size_t)(it - M.begin());
        while (lo <= hi && (int)sums.size() < max_hits) {
            u64 s = M[lo] + M[hi];
            if (s == T) { sums.push_back({(u32)lo, (u32)hi}); lo++; if (!hi) break; hi--; }
            else if (s < T) lo++;
            else { if (!hi) break; hi--; }
        }
    }
    if (T > 0 && M[n - 1] > T) {
        size_t hi = (size_t)(std::lower_bound(M.begin(), M.end(), M[0] + T) - M.begin()), lo = 0;
        while (hi < n && (int)diffs.size() < max_hits) {
            u64 d = M[hi] - M[lo];
            if (d == T) { diffs.push_back({(u32)hi, (u32)lo}); lo++; hi++; }
            else if (d < T) hi++;
            else { lo++; if (lo == hi) hi++; }
        }
    }
}

static bool regrowMitmFeedback(Set &candS, const Prog &guide, std::vector<int> T_miss,
                               const std::vector<Elite> &pool,
                               MitmWS &ws, const TabuTable &tabu, long iter,
                               int m2_cap, int budget_cap, double deadline,
                               long &mitm_hits_out) {
    if (T_miss.empty()) return true;
    ws.initFromSet(candS, guide, tabu, iter, m2_cap);

    // Pre-extract AcyclicDAGs ONLY for genuinely orthogonal elites (Jaccard < 0.75 vs curS)
    struct AltDag { const Elite *el; AcyclicDAG dag; std::vector<int> pos; };
    std::vector<AltDag> alt_dags;
    if (pool.size() >= 2) {
        auto cur_iv = extractInternalVals(candS);
        for (const auto &el : pool) {
            if (alt_dags.size() >= 3) break;
            if (jaccardSorted(cur_iv, el.ivals) >= 0.65) continue;
            if (!closure(el.S, true)) continue;
            size_t an = el.S.N.size();
            std::vector<int> apos(an, -1);
            for (size_t k = 0; k < ORD.size(); ++k) apos[ORD[k]] = (int)k;
            std::unordered_map<u64, int> aos;
            extractOrigSteps(el.prog, aos);
            AcyclicDAG adag;
            if (buildAcyclicDAG(el.S, apos, aos, 0, adag, 0)) {
                alt_dags.push_back({&el, std::move(adag), std::move(apos)});
            }
        }
    }

    std::vector<std::pair<u32, u32>> h_sum, h_diff;
    std::vector<std::pair<u64, int>> inter_pairs;
    inter_pairs.reserve(4096);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    // Pre-scan static M1/M2/Shift-Quotient/Two-Pointer ONCE for all T_i in T_miss (10x faster!)
    std::array<std::vector<CandRecipe>, 64> static_cands;
    std::vector<u16> vr_small, vd_list;
    for (size_t i = 0; i < ws.v_vals.size(); ++i) {
        u64 v = ws.v_vals[i];
        if (v >= 1 && v <= (1ULL << 20)) vr_small.push_back((u16)i);
        if (v >= 2 && v <= (1ULL << 21)) vd_list.push_back((u16)i);
    }
    std::sort(vr_small.begin(), vr_small.end(), [&](u16 a, u16 b) { return ws.v_vals[a] < ws.v_vals[b]; });
    if (vr_small.size() > 28) vr_small.resize(28);

    // Target-pair proximity bonus: targets whose |Ti - Tj| is in V or M1 trigger 1..2 op cascades!
    std::array<int, 64> pair_bonus{};
    for (size_t a = 0; a < T_miss.size(); ++a) {
        for (size_t b = a + 1; b < T_miss.size(); ++b) {
            int ia = T_miss[a], ib = T_miss[b];
            u64 ta = TARGETS[ia], tb = TARGETS[ib];
            u64 d = (ta > tb) ? (ta - tb) : (tb - ta);
            if (ws.findV(d) >= 0 || ws.findM1(d) >= 0) {
                if (ia < 64) pair_bonus[ia]++;
                if (ib < 64) pair_bonus[ib]++;
            }
        }
    }

    auto addStatic = [&](int ti, CandRecipe &r) {
        if (r.nvals == 0 || r.nvals > 6 || ti < 0 || ti >= 64) return;
        auto &vec = static_cands[ti];
        if (vec.size() >= 24 && r.nvals >= vec.back().nvals) return;
        mitm_hits_out++;
        vec.push_back(r);
    };

    for (int ti : T_miss) {
        if (nowSec() >= deadline) return false;
        u64 T = TARGETS[ti];
        if (ws.findV(T) >= 0) continue;
        int best_c = 99;
        auto pushS = [&](CandRecipe &r) {
            if (r.nvals == 0 || r.nvals > 6) return;
            if ((int)r.nvals < best_c) best_c = r.nvals;
            addStatic(ti, r);
        };

        // 1) 1-op M1 & 2-op M2
        int i1 = ws.findM1(T);
        if (i1 >= 0) { CandRecipe r; r.ti = ti; addM1ToRec(r, ws, (u32)i1); pushS(r); }
        int i2 = ws.findM2(T);
        if (i2 >= 0) { CandRecipe r; r.ti = ti; addM2ToRec(r, ws, (u32)i2, false); pushS(r); }

        // 1b) 100% COMPLETE 2-op (M1 op V == T) & 3-op (M2 op V == T) via exact inverse from T!
        Inv iv[6];
        for (size_t vi = 0; vi < ws.v_vals.size(); ++vi) {
            u64 vv = ws.v_vals[vi];
            u8 vp = ws.v_pen[vi];
            int ni = invs(T, vv, iv);
            for (int q = 0; q < ni; ++q) {
                u64 y = iv[q].y;
                if (y < 1 || y > LIMIT) continue;
                int j1 = ws.findM1(y);
                if (j1 >= 0) {
                    CandRecipe r; r.ti = ti; r.reg_pen = vp;
                    addM1ToRec(r, ws, (u32)j1); pushRecVal(r, ws, T); pushS(r);
                    continue;
                }
                int j2 = ws.findM2(y);
                if (j2 >= 0) {
                    CandRecipe r; r.ti = ti; r.reg_pen = vp;
                    addM2ToRec(r, ws, (u32)j2, false); pushRecVal(r, ws, T); pushS(r);
                }
            }
        }

        // 1c) 100% COMPLETE 3-op M1 +- M1 == T (10us!) and M1 * M1 +- {0, V, M1, M2} hyperbola (3..6 ops, 80us!)
        if (best_c >= 3 && ws.m1_vals.size() >= 2) {
            scanTwoPtrAdd(ws.m1_vals, T, 8, h_sum, h_diff);
            for (const auto &pr : h_sum) {
                CandRecipe r; r.ti = ti;
                addM1ToRec(r, ws, pr.first); addM1ToRec(r, ws, pr.second); pushRecVal(r, ws, T); pushS(r);
            }
            for (const auto &pr : h_diff) {
                CandRecipe r; r.ti = ti;
                addM1ToRec(r, ws, pr.first); addM1ToRec(r, ws, pr.second); pushRecVal(r, ws, T); pushS(r);
            }
            size_t n1 = ws.m1_vals.size();
            size_t lo = 0, hi = n1 - 1;
            int hmul = 0;
            while (lo <= hi && hmul < 14) {
                u64 a = ws.m1_vals[lo];
                if (a < 2) { lo++; continue; }
                while (hi > lo && (u128)a * ws.m1_vals[hi] > T) hi--;
                size_t kend = std::min(n1 - 1, hi + 1);
                for (size_t k = hi; k <= kend && hmul < 14; ++k) {
                    u128 prod = (u128)a * ws.m1_vals[k];
                    if (prod > LIMIT) continue;
                    u64 p = (u64)prod;
                    u64 rem = (p >= T) ? (p - T) : (T - p);
                    if (rem == 0 || ws.findV(rem) >= 0) {
                        CandRecipe r; r.ti = ti; addM1ToRec(r, ws, (u32)lo); addM1ToRec(r, ws, (u32)k);
                        if (rem != 0) pushRecVal(r, ws, p);
                        pushRecVal(r, ws, T); pushS(r); hmul++;
                    } else {
                        int r1 = ws.findM1(rem);
                        if (r1 >= 0) {
                            CandRecipe r; r.ti = ti; addM1ToRec(r, ws, (u32)lo); addM1ToRec(r, ws, (u32)k);
                            pushRecVal(r, ws, p); addM1ToRec(r, ws, (u32)r1); pushRecVal(r, ws, T);
                            pushS(r); hmul++;
                        } else if (best_c >= 5 && ws.hasB2(rem)) {
                            int r2 = ws.findM2(rem);
                            if (r2 >= 0) {
                                CandRecipe r; r.ti = ti; addM1ToRec(r, ws, (u32)lo); addM1ToRec(r, ws, (u32)k);
                                pushRecVal(r, ws, p); addM2ToRec(r, ws, (u32)r2, false); pushRecVal(r, ws, T);
                                pushS(r); hmul++;
                            }
                        }
                    }
                }
                lo++;
            }
        }

        // 2) Shift-Quotient (T +- v_r) / v_d in V U M1 U M2
        auto checkQ = [&](u64 num, u64 vd, u8 bp, bool has_vr) {
            if (num == 0 || num % vd != 0) return;
            u64 Q = num / vd;
            if (Q < 1 || Q > LIMIT) return;
            if (ws.findV(Q) >= 0) {
                CandRecipe r; r.ti = ti; r.reg_pen = bp;
                if (has_vr) pushRecVal(r, ws, num);
                pushRecVal(r, ws, T); pushS(r); return;
            }
            int q1 = ws.findM1(Q);
            if (q1 >= 0) {
                CandRecipe r; r.ti = ti; r.reg_pen = bp;
                addM1ToRec(r, ws, (u32)q1);
                if (has_vr) pushRecVal(r, ws, num);
                pushRecVal(r, ws, T); pushS(r); return;
            }
            int q2 = ws.findM2(Q);
            if (q2 >= 0) {
                CandRecipe r; r.ti = ti; r.reg_pen = bp;
                addM2ToRec(r, ws, (u32)q2, false);
                if (has_vr) pushRecVal(r, ws, num);
                pushRecVal(r, ws, T); pushS(r);
            }
        };
        for (u16 di : vd_list) {
            u64 vd = ws.v_vals[di]; u8 pd = ws.v_pen[di];
            for (u16 ri : vr_small) {
                u64 vr = ws.v_vals[ri];
                if ((u128)T + vr <= LIMIT) checkQ(T + vr, vd, (u8)(pd + ws.v_pen[ri]), true);
                if (T > vr) checkQ(T - vr, vd, (u8)(pd + ws.v_pen[ri]), true);
            }
        }

        // 2b) Nearest-Quotient MITM Scanner: +-20 nearest Q in sorted M1 & M2 around T/v_d!
        for (size_t di = 0; di < ws.v_vals.size(); ++di) {
            u64 vd = ws.v_vals[di];
            if (vd < 2 || vd > T) continue;
            u64 q0 = T / vd;
            u8 pd = ws.v_pen[di];
            if (!ws.m1_vals.empty()) {
                auto it = std::lower_bound(ws.m1_vals.begin(), ws.m1_vals.end(), q0);
                size_t idx0 = (size_t)(it - ws.m1_vals.begin());
                size_t lo = (idx0 > 16) ? (idx0 - 16) : 0;
                size_t hi = std::min(ws.m1_vals.size(), idx0 + 16);
                for (size_t k = lo; k < hi; ++k) {
                    u128 pr128 = (u128)ws.m1_vals[k] * vd;
                    if (pr128 > LIMIT) continue;
                    u64 p = (u64)pr128;
                    u64 rem = (p >= T) ? (p - T) : (T - p);
                    if (rem == 0) {
                        CandRecipe r; r.ti = ti; r.reg_pen = pd; addM1ToRec(r, ws, (u32)k); pushRecVal(r, ws, T); pushS(r);
                    } else if (ws.findV(rem) >= 0) {
                        CandRecipe r; r.ti = ti; r.reg_pen = pd; addM1ToRec(r, ws, (u32)k); pushRecVal(r, ws, p); pushRecVal(r, ws, T); pushS(r);
                    } else {
                        int r1 = ws.findM1(rem);
                        if (r1 >= 0) {
                            CandRecipe r; r.ti = ti; r.reg_pen = pd; addM1ToRec(r, ws, (u32)k); pushRecVal(r, ws, p);
                            addM1ToRec(r, ws, (u32)r1); pushRecVal(r, ws, T); pushS(r);
                        } else if (ws.hasB2(rem)) {
                            int r2 = ws.findM2(rem);
                            if (r2 >= 0) {
                                CandRecipe r; r.ti = ti; r.reg_pen = pd; addM1ToRec(r, ws, (u32)k); pushRecVal(r, ws, p);
                                addM2ToRec(r, ws, (u32)r2, false); pushRecVal(r, ws, T); pushS(r);
                            }
                        }
                    }
                }
            }
            if (!ws.m2_vals.empty()) {
                auto it = std::lower_bound(ws.m2_vals.begin(), ws.m2_vals.end(), q0);
                size_t idx0 = (size_t)(it - ws.m2_vals.begin());
                size_t lo = (idx0 > 20) ? (idx0 - 20) : 0;
                size_t hi = std::min(ws.m2_vals.size(), idx0 + 20);
                for (size_t k = lo; k < hi; ++k) {
                    u128 pr128 = (u128)ws.m2_vals[k] * vd;
                    if (pr128 > LIMIT) continue;
                    u64 p = (u64)pr128;
                    u64 rem = (p >= T) ? (p - T) : (T - p);
                    if (rem == 0) {
                        CandRecipe r; r.ti = ti; r.reg_pen = pd; addM2ToRec(r, ws, (u32)k, false); pushRecVal(r, ws, T); pushS(r);
                    } else if (ws.findV(rem) >= 0) {
                        CandRecipe r; r.ti = ti; r.reg_pen = pd; addM2ToRec(r, ws, (u32)k, false); pushRecVal(r, ws, p); pushRecVal(r, ws, T); pushS(r);
                    } else {
                        int r1 = ws.findM1(rem);
                        if (r1 >= 0) {
                            CandRecipe r; r.ti = ti; r.reg_pen = pd; addM2ToRec(r, ws, (u32)k, false); pushRecVal(r, ws, p);
                            addM1ToRec(r, ws, (u32)r1); pushRecVal(r, ws, T); pushS(r);
                        } else if (best_c >= 6 && ws.hasB2(rem)) {
                            int r2 = ws.findM2(rem);
                            if (r2 >= 0) {
                                CandRecipe r; r.ti = ti; r.reg_pen = pd; addM2ToRec(r, ws, (u32)k, false); pushRecVal(r, ws, p);
                                addM2ToRec(r, ws, (u32)r2, false); pushRecVal(r, ws, T); pushS(r);
                            }
                        }
                    }
                }
            }
        }

        // 3) 4-op Signed Sum & Exact Product: |T +- m1| or T / m1 in M2 (ALL M1 up to 12k via 16MB Bloom!)
        if (best_c >= 3 && !ws.m2_vals.empty()) {
            size_t n1 = ws.m1.size();
            int h4 = 0;
            for (size_t idx = 0; idx < n1 && h4 < 12; ++idx) {
                u64 mv = ws.m1[idx].val;
                u64 q1 = ((u128)T + mv <= LIMIT) ? (T + mv) : 0;
                if (q1 >= 1 && ws.hasB2(q1)) {
                    int j2 = ws.findM2(q1);
                    if (j2 >= 0) {
                        CandRecipe r; r.ti = ti; addM1ToRec(r, ws, (u32)idx); addM2ToRec(r, ws, (u32)j2, false); pushRecVal(r, ws, T);
                        pushS(r); h4++;
                    }
                }
                u64 q2 = (T > mv) ? (T - mv) : (mv > T ? mv - T : 0);
                if (q2 >= 1 && ws.hasB2(q2)) {
                    int j2 = ws.findM2(q2);
                    if (j2 >= 0) {
                        CandRecipe r; r.ti = ti; addM1ToRec(r, ws, (u32)idx); addM2ToRec(r, ws, (u32)j2, false); pushRecVal(r, ws, T);
                        pushS(r); h4++;
                    }
                }
                if (mv >= 2 && T % mv == 0) {
                    u64 q3 = T / mv;
                    if (ws.hasB2(q3)) {
                        int j2 = ws.findM2(q3);
                        if (j2 >= 0) {
                            CandRecipe r; r.ti = ti; addM1ToRec(r, ws, (u32)idx); addM2ToRec(r, ws, (u32)j2, false); pushRecVal(r, ws, T);
                            pushS(r); h4++;
                        }
                    }
                }
            }
        }

        // 4) 5-op Linear Two-Pointer Complete Scan on M2 +- M2 == T & M1 * M2 +- {0, V, M1} == T (0.5ms!)
        if (best_c >= 4 && !ws.m2_vals.empty()) {
            scanTwoPtrAdd(ws.m2_vals, T, 10, h_sum, h_diff);
            for (const auto &pr : h_sum) {
                CandRecipe r; r.ti = ti;
                addM2ToRec(r, ws, pr.first, false); addM2ToRec(r, ws, pr.second, false); pushRecVal(r, ws, T);
                pushS(r);
            }
            for (const auto &pr : h_diff) {
                CandRecipe r; r.ti = ti;
                addM2ToRec(r, ws, pr.first, false); addM2ToRec(r, ws, pr.second, false); pushRecVal(r, ws, T);
                pushS(r);
            }
            // M1 * M2 +- {0, V, M1} == T hyperbola scan (0.1ms! Covers 40b targets at 4..6 ops!)
            size_t n1 = ws.m1_vals.size(), n2 = ws.m2_vals.size();
            if (n1 >= 1 && n2 >= 1) {
                size_t lo = 0, hi = n2 - 1;
                int hhyp = 0;
                while (lo < n1 && hhyp < 12) {
                    u64 a = ws.m1_vals[lo];
                    if (a < 2) { lo++; continue; }
                    if (a > T) break;
                    while (hi > 0 && (u128)a * ws.m2_vals[hi] > T) hi--;
                    size_t kend = std::min(n2 - 1, hi + 1);
                    for (size_t k = hi; k <= kend && hhyp < 12; ++k) {
                        u128 prod = (u128)a * ws.m2_vals[k];
                        if (prod > LIMIT) continue;
                        u64 p = (u64)prod;
                        u64 rem = (p >= T) ? (p - T) : (T - p);
                        if (rem == 0 || ws.findV(rem) >= 0) {
                            CandRecipe r; r.ti = ti;
                            addM1ToRec(r, ws, (u32)lo); addM2ToRec(r, ws, (u32)k, false);
                            if (rem != 0) pushRecVal(r, ws, p);
                            pushRecVal(r, ws, T);
                            pushS(r); hhyp++;
                        } else if (best_c >= 6) {
                            int r1 = ws.findM1(rem);
                            if (r1 >= 0) {
                                CandRecipe r; r.ti = ti;
                                addM1ToRec(r, ws, (u32)lo); addM2ToRec(r, ws, (u32)k, false);
                                pushRecVal(r, ws, p); addM1ToRec(r, ws, (u32)r1); pushRecVal(r, ws, T);
                                pushS(r); hhyp++;
                            }
                        }
                    }
                    lo++;
                }
            }
        }
        if (ti < 64 && static_cands[ti].size() > 16) {
            std::partial_sort(static_cands[ti].begin(), static_cands[ti].begin() + 16, static_cands[ti].end(),
                              [](const CandRecipe &a, const CandRecipe &b) { return a.nvals < b.nvals; });
            static_cands[ti].resize(16);
        }
    }

    std::vector<CandRecipe> cands;
    cands.reserve(1024);
    std::vector<u64> all_added;
    all_added.reserve(64);

    for (int wave = 0; !T_miss.empty(); ++wave) {
        if (nowSec() >= deadline) return false;
        if (candS.nalive + (int)T_miss.size() > budget_cap) return false;

        cands.clear();
        // 1) Re-evaluate cached static candidates with updated V (marginal cost shrinks automatically!)
        for (int ti : T_miss) {
            if (ws.findV(TARGETS[ti]) >= 0) continue;
            u64 T = TARGETS[ti];
            if (ti < 64) {
                for (const auto &sr : static_cands[ti]) {
                    CandRecipe r; r.ti = ti; r.reg_pen = sr.reg_pen;
                    for (int k = 0; k < (int)sr.nvals; ++k) pushRecVal(r, ws, sr.vals[k]);
                    if (r.nvals > 0) cands.push_back(r);
                }
            }
            // 1b) Cross-Basin Donor Recipes from orthogonal elites (<= 5 new nodes from current V, Tabu-free!)
            for (const auto &ad : alt_dags) {
                int tid = ad.el->S.find(T);
                if (tid < 0 || !ad.dag.need[tid]) continue;
                std::vector<int> sub;
                std::vector<char> vis(ad.el->S.N.size(), 0);
                std::vector<int> stk = {tid};
                vis[tid] = 1;
                bool ok = true;
                while (!stk.empty()) {
                    int u = stk.back(); stk.pop_back();
                    u64 uv = ad.el->S.N[u].v;
                    if (ws.findV(uv) >= 0) continue;
                    if (uv != T && tabu.has(uv, iter)) { ok = false; break; }
                    sub.push_back(u);
                    if (sub.size() > 5) { ok = false; break; }
                    int a = ad.dag.ch[u].a, b = ad.dag.ch[u].b;
                    if (a >= 0 && !vis[a]) { vis[a] = 1; stk.push_back(a); }
                    if (b >= 0 && !vis[b]) { vis[b] = 1; stk.push_back(b); }
                }
                if (ok && !sub.empty() && sub.size() <= 5) {
                    std::sort(sub.begin(), sub.end(), [&](int x, int y) { return ad.pos[x] < ad.pos[y]; });
                    CandRecipe r; r.ti = ti;
                    for (int u : sub) pushRecVal(r, ws, ad.el->S.N[u].v);
                    if (r.nvals > 0) cands.push_back(r);
                }
            }
            // 2) On waves > 0, check fast incremental M1_delta, M2_delta, and ALL newly added V nodes!
            if (wave > 0) {
                int i1d = ws.findM1D(T);
                if (i1d >= 0) {
                    CandRecipe r; r.ti = ti; addM1ToRec(r, ws, (u32)i1d | 0x80000000U);
                    if (r.nvals > 0) { mitm_hits_out++; cands.push_back(r); }
                }
                int i2d = ws.findM2D(T);
                if (i2d >= 0) {
                    CandRecipe r; r.ti = ti; addM2ToRec(r, ws, (u32)i2d, true);
                    if (r.nvals > 0) { mitm_hits_out++; cands.push_back(r); }
                }
                // Check ALL newly added nodes (including earlier solved targets T_new!) for Target-to-Target cascades!
                for (u64 nv_val : all_added) {
                    if (nv_val >= 2 && T % nv_val == 0) {
                        u64 Q = T / nv_val;
                        if (ws.findV(Q) >= 0) { CandRecipe r; r.ti = ti; pushRecVal(r, ws, T); if (r.nvals > 0) { mitm_hits_out++; cands.push_back(r); } }
                        else {
                            int q1 = ws.findM1(Q); if (q1 >= 0) { CandRecipe r; r.ti = ti; addM1ToRec(r, ws, (u32)q1); pushRecVal(r, ws, T); mitm_hits_out++; cands.push_back(r); }
                            int q1d = ws.findM1D(Q); if (q1d >= 0) { CandRecipe r; r.ti = ti; addM1ToRec(r, ws, (u32)q1d | 0x80000000U); pushRecVal(r, ws, T); mitm_hits_out++; cands.push_back(r); }
                        }
                    }
                    u64 qs[2] = { ((u128)T + nv_val <= LIMIT) ? (T + nv_val) : 0, (T > nv_val) ? (T - nv_val) : (nv_val > T ? nv_val - T : 0) };
                    for (int s = 0; s < 2; ++s) {
                        u64 q = qs[s];
                        if (q < 1 || q > LIMIT) continue;
                        int j1 = ws.findM1(q);
                        if (j1 >= 0) { CandRecipe r; r.ti = ti; addM1ToRec(r, ws, (u32)j1); pushRecVal(r, ws, T); if (r.nvals > 0) { mitm_hits_out++; cands.push_back(r); } }
                        int j1d = ws.findM1D(q);
                        if (j1d >= 0) { CandRecipe r; r.ti = ti; addM1ToRec(r, ws, (u32)j1d | 0x80000000U); pushRecVal(r, ws, T); if (r.nvals > 0) { mitm_hits_out++; cands.push_back(r); } }
                        int j2 = ws.findM2(q);
                        if (j2 >= 0) { CandRecipe r; r.ti = ti; addM2ToRec(r, ws, (u32)j2, false); pushRecVal(r, ws, T); if (r.nvals > 0) { mitm_hits_out++; cands.push_back(r); } }
                        int j2d = ws.findM2D(q);
                        if (j2d >= 0) { CandRecipe r; r.ti = ti; addM2ToRec(r, ws, (u32)j2d, true); pushRecVal(r, ws, T); if (r.nvals > 0) { mitm_hits_out++; cands.push_back(r); } }
                        // For high-bit target diffs (q < T / 2), also check M1 +- M1 == q (4 ops!) and M2 op V == q (4 ops!)
                        if (q < T / 2 && ws.m1_vals.size() >= 2) {
                            scanTwoPtrAdd(ws.m1_vals, q, 2, h_sum, h_diff);
                            for (const auto &pr : h_sum) {
                                CandRecipe r; r.ti = ti; addM1ToRec(r, ws, pr.first); addM1ToRec(r, ws, pr.second);
                                pushRecVal(r, ws, q); pushRecVal(r, ws, T);
                                if (r.nvals > 0 && r.nvals <= 5) { mitm_hits_out++; cands.push_back(r); }
                            }
                            for (const auto &pr : h_diff) {
                                CandRecipe r; r.ti = ti; addM1ToRec(r, ws, pr.first); addM1ToRec(r, ws, pr.second);
                                pushRecVal(r, ws, q); pushRecVal(r, ws, T);
                                if (r.nvals > 0 && r.nvals <= 5) { mitm_hits_out++; cands.push_back(r); }
                            }
                        }
                    }
                }
                // M1_delta +- M1 / M2 (<0.05ms!)
                int hd = 0;
                for (size_t i = 0; i < ws.m1_d.size() && hd < 6; ++i) {
                    u64 mv = ws.m1_d[i].val;
                    u32 tag = (u32)i | 0x80000000U;
                    u64 qs[2] = { ((u128)T + mv <= LIMIT) ? (T + mv) : 0, (T > mv) ? (T - mv) : (mv > T ? mv - T : 0) };
                    for (int s = 0; s < 2 && hd < 6; ++s) {
                        u64 q = qs[s];
                        if (q < 1 || q > LIMIT) continue;
                        int j1 = ws.findM1(q);
                        if (j1 >= 0) { CandRecipe r; r.ti = ti; addM1ToRec(r, ws, tag); addM1ToRec(r, ws, (u32)j1); pushRecVal(r, ws, T); if (r.nvals > 0) { mitm_hits_out++; cands.push_back(r); hd++; } continue; }
                        int j2 = ws.findM2(q);
                        if (j2 >= 0) { CandRecipe r; r.ti = ti; addM1ToRec(r, ws, tag); addM2ToRec(r, ws, (u32)j2, false); pushRecVal(r, ws, T); if (r.nvals > 0) { mitm_hits_out++; cands.push_back(r); hd++; } }
                    }
                }
                // M2_delta +- M2 via 16MB Bloom filter (<0.1ms!)
                int h4 = 0;
                for (size_t i = 0; i < ws.m2d_vals.size() && h4 < 4; ++i) {
                    u64 dv = ws.m2d_vals[i];
                    u64 qs[2] = { ((u128)T + dv <= LIMIT) ? (T + dv) : 0, (T > dv) ? (T - dv) : (dv > T ? dv - T : 0) };
                    for (int s = 0; s < 2 && h4 < 4; ++s) {
                        u64 q = qs[s];
                        if (q < 1 || q > LIMIT || !ws.hasB2(q)) continue;
                        int j2 = ws.findM2(q);
                        if (j2 >= 0) {
                            CandRecipe r; r.ti = ti;
                            addM2ToRec(r, ws, (u32)i, true); addM2ToRec(r, ws, (u32)j2, false); pushRecVal(r, ws, T);
                            if (r.nvals > 0 && r.nvals <= 5) { mitm_hits_out++; cands.push_back(r); h4++; }
                        }
                    }
                }
            }
        }

        // Remove any T_miss already in V
        for (size_t k = 0; k < T_miss.size();) {
            if (ws.findV(TARGETS[T_miss[k]]) >= 0) { T_miss[k] = T_miss.back(); T_miss.pop_back(); }
            else ++k;
        }
        if (T_miss.empty()) break;

        // 3) Steiner Shared-Intermediate Selection
        std::vector<u64> commit_vals;
        if (!cands.empty()) {
            inter_pairs.clear();
            for (const auto &r : cands) {
                for (int k = 0; k < (int)r.nvals; ++k) inter_pairs.push_back({r.vals[k], r.ti});
            }
            std::sort(inter_pairs.begin(), inter_pairs.end());
            inter_pairs.erase(std::unique(inter_pairs.begin(), inter_pairs.end()), inter_pairs.end());

            std::unordered_map<u64, int> thits;
            thits.reserve(inter_pairs.size() * 2 + 16);
            for (const auto &pr : inter_pairs) thits[pr.first]++;

            int best_ci = 0; double best_sc = 1e18;
            for (size_t i = 0; i < cands.size(); ++i) {
                const auto &r = cands[i];
                int sh = 0;
                for (int k = 0; k < (int)r.nvals; ++k) {
                    int h = thits[r.vals[k]];
                    if (h > 1) sh += (h - 1);
                }
                double pb = (r.ti >= 0 && r.ti < 64 && pair_bonus[r.ti] > 0) ? 0.35 : 0.0;
                double sc = (double)r.nvals + 0.15 * (double)r.reg_pen - 0.55 * (double)sh - pb + 0.18 * u01(rng);
                if (sc < best_sc) { best_sc = sc; best_ci = (int)i; }
            }
            const auto &win = cands[best_ci];
            for (int k = 0; k < (int)win.nvals; ++k) commit_vals.push_back(win.vals[k]);
        } else {
            // 5-op+ Shift / Residual Fallback: pick closest target to M2 and synthesize residual greedily from V
            int best_ti = T_miss[0]; u64 best_rem = std::numeric_limits<u64>::max();
            int best_m2i = -1;
            for (int ti : T_miss) {
                u64 T = TARGETS[ti];
                if (!ws.m2_vals.empty()) {
                    auto it = std::lower_bound(ws.m2_vals.begin(), ws.m2_vals.end(), T);
                    for (int off = -1; off <= 0; ++off) {
                        if (off == -1 && it == ws.m2_vals.begin()) continue;
                        if (off == 0 && it == ws.m2_vals.end()) continue;
                        auto it2 = (off == -1) ? std::prev(it) : it;
                        u64 d = (*it2 > T) ? (*it2 - T) : (T - *it2);
                        if (d < best_rem) { best_rem = d; best_ti = ti; best_m2i = (int)(it2 - ws.m2_vals.begin()); }
                    }
                }
            }
            u64 T = TARGETS[best_ti];
            u64 cur = 0;
            if (best_m2i >= 0) {
                CandRecipe r; r.ti = best_ti;
                addM2ToRec(r, ws, (u32)best_m2i, false);
                for (int k = 0; k < (int)r.nvals; ++k) commit_vals.push_back(r.vals[k]);
                cur = ws.m2_vals[best_m2i];
            } else {
                cur = ws.v_vals[0];
            }
            int guard = 0;
            while (cur != T && guard++ < 16) {
                u64 rem = (T > cur) ? (T - cur) : (cur - T);
                int r1 = ws.findM1(rem);
                if (r1 >= 0) { commit_vals.push_back(ws.m1[r1].val); commit_vals.push_back(T); cur = T; break; }
                int r2 = ws.findM2(rem);
                if (r2 >= 0) {
                    CandRecipe r; r.ti = best_ti; addM2ToRec(r, ws, (u32)r2, false);
                    for (int k = 0; k < (int)r.nvals; ++k) commit_vals.push_back(r.vals[k]);
                    commit_vals.push_back(T); cur = T; break;
                }
                u64 best_v = ws.v_vals[0], best_d = (rem > best_v ? rem - best_v : best_v - rem);
                for (u64 v : ws.v_vals) {
                    u64 d = (rem > v) ? (rem - v) : (v - rem);
                    if (d < best_d) { best_d = d; best_v = v; }
                }
                u64 nxt = (T > cur) ? ((u128)cur + best_v <= LIMIT ? cur + best_v : cur)
                                    : (cur > best_v ? cur - best_v : cur);
                if (nxt == cur) return false;
                commit_vals.push_back(nxt);
                cur = nxt;
            }
            if (cur != T) return false;
        }

        // Commit chosen nodes into candS and incrementally update WS
        static bool wdbg = (std::getenv("MITM_WDBG") != nullptr);
        if (wdbg && iter == 1) {
            std::fprintf(stderr, "  W%d rem=%zu cands=%zu add=%zu nalive=%d vals=", wave, T_miss.size(), cands.size(), commit_vals.size(), candS.nalive);
            for (u64 v : commit_vals) std::fprintf(stderr, "%llu(b%d) ", (unsigned long long)v, bitLen(v));
            std::fprintf(stderr, "\n");
        }
        for (u64 v : commit_vals) {
            addVal(candS, v);
            all_added.push_back(v);
        }
        ws.addNodesIncremental(commit_vals, tabu, iter);

        for (size_t k = 0; k < T_miss.size();) {
            if (candS.find(TARGETS[T_miss[k]]) >= 0) { T_miss[k] = T_miss.back(); T_miss.pop_back(); }
            else ++k;
        }
    }
    return closure(candS, true);
}

// Pass-2 Backwash Shrink: re-synthesizes bloated private cones (priv1 >= 2) against FULL candS \ priv(T_i)
// using 1..4-op M1 / Shift-Quotient / M1+-M1 / M1*M1+-V / Nearest-Quotient (M1*vd)+-M1 + 64-way Thm5 knockout!
static int privConeShrink(Set &S, double deadline, int max_passes = 4) {
    int saved = 0;
    for (int pass = 0; pass < max_passes && nowSec() < deadline; ++pass) {
        if (!closure(S, true)) break;
        size_t n = S.N.size();
        std::vector<int> pos(n, -1);
        for (size_t k = 0; k < ORD.size(); ++k) pos[ORD[k]] = (int)k;
        std::unordered_map<u64, int> empty_os;
        AcyclicDAG dag;
        if (!buildAcyclicDAG(S, pos, empty_os, 0, dag, 0)) break;

        int nt = (int)TARGETS.size();
        std::vector<std::vector<int>> pnodes(nt);
        for (size_t u = S.ns; u < n; ++u) {
            if (!dag.need[u] || S.N[u].target) continue;
            u64 tm = dag.tmask[u];
            if (tm && (tm & (tm - 1)) == 0) {
                int ti = __builtin_ctzll(tm);
                if (ti < nt) pnodes[ti].push_back((int)u);
            }
        }
        // Sort targets by largest private cone first (highest immediate savings!)
        std::vector<int> t_ord;
        for (int ti = 0; ti < nt; ++ti) if (pnodes[ti].size() >= 2) t_ord.push_back(ti);
        std::sort(t_ord.begin(), t_ord.end(), [&](int a, int b) { return pnodes[a].size() > pnodes[b].size(); });

        bool any = false;
        for (int ti : t_ord) {
            if (nowSec() >= deadline) break;
            int tid = S.find(TARGETS[ti]);
            if (tid < 0) continue;
            // Also include non-start nodes whose ONLY alive users are inside pnodes[ti] U {tid}
            int old_cost = (int)pnodes[ti].size() + 1;
            std::vector<char> excl(n, 0);
            for (int u : pnodes[ti]) excl[u] = 1;
            excl[tid] = 1;

            std::vector<u64> vr;
            std::unordered_set<u64> vset;
            vr.reserve(S.nalive + S.ns);
            for (size_t i = 0; i < n; ++i) {
                if (S.N[i].alive && !excl[i]) { vr.push_back(S.N[i].v); vset.insert(S.N[i].v); }
            }
            u64 T = TARGETS[ti];
            std::vector<u64> m1v;
            m1v.reserve(vr.size() * vr.size());
            int nv = (int)vr.size();
            for (int i = 0; i < nv; ++i) {
                u64 a = vr[i];
                for (int j = i; j < nv; ++j) {
                    u64 b = vr[j];
                    if ((u128)a + b <= LIMIT) m1v.push_back(a + b);
                    if (a > b) { m1v.push_back(a - b); if (b >= 2 && a % b == 0) m1v.push_back(a / b); }
                    else if (b > a) { m1v.push_back(b - a); if (a >= 2 && b % a == 0) m1v.push_back(b / a); }
                    if (a >= 2 && b >= 2 && (u128)a * b <= LIMIT) m1v.push_back(a * b);
                }
            }
            std::sort(m1v.begin(), m1v.end());
            m1v.erase(std::unique(m1v.begin(), m1v.end()), m1v.end());
            auto inM1 = [&](u64 x) {
                auto it = std::lower_bound(m1v.begin(), m1v.end(), x);
                return it != m1v.end() && *it == x;
            };

            std::vector<u64> best_add;
            int best_sz = old_cost;
            // 1-op
            if (inM1(T)) { best_add = {T}; best_sz = 1; }
            // 2-op: invs(T, v) in M1
            if (best_sz > 2) {
                Inv iv[6];
                for (u64 v : vr) {
                    int ni = invs(T, v, iv);
                    for (int k = 0; k < ni; ++k) {
                        if (inM1(iv[k].y)) { best_add = {iv[k].y, T}; best_sz = 2; break; }
                    }
                    if (best_sz <= 2) break;
                }
            }
            // 3-op: M1 +- M1 == T
            if (best_sz > 3) {
                std::vector<std::pair<u32, u32>> hs, hd;
                scanTwoPtrAdd(m1v, T, 2, hs, hd);
                if (!hs.empty()) { best_add = {m1v[hs[0].first], m1v[hs[0].second], T}; best_sz = 3; }
                else if (!hd.empty()) { best_add = {m1v[hd[0].first], m1v[hd[0].second], T}; best_sz = 3; }
            }
            // 3..4-op: M1 * M1 +- {0, V} == T
            if (best_sz > 3 && m1v.size() >= 2) {
                size_t lo = 0, hi = m1v.size() - 1;
                while (lo <= hi && best_sz > 3) {
                    u64 a = m1v[lo];
                    if (a < 2) { lo++; continue; }
                    while (hi > lo && (u128)a * m1v[hi] > T) hi--;
                    size_t kend = std::min(m1v.size() - 1, hi + 1);
                    for (size_t k = hi; k <= kend; ++k) {
                        u128 pr = (u128)a * m1v[k];
                        if (pr > LIMIT) continue;
                        u64 p = (u64)pr;
                        u64 rem = (p >= T) ? (p - T) : (T - p);
                        if (rem == 0 && 3 < best_sz) { best_add = {a, m1v[k], T}; best_sz = 3; }
                        else if (rem > 0 && vset.count(rem) && 4 < best_sz) { best_add = {a, m1v[k], p, T}; best_sz = 4; }
                    }
                    lo++;
                }
            }
            // 2..4-op: Nearest-Quotient (M1 * vd) +- {0, V, M1} == T (catches shifted-quotient in 50us!)
            if (best_sz > 3 && !m1v.empty()) {
                for (u64 vd : vr) {
                    if (vd < 2 || vd > T) continue;
                    u64 q0 = T / vd;
                    auto it = std::lower_bound(m1v.begin(), m1v.end(), q0);
                    size_t idx0 = (size_t)(it - m1v.begin());
                    size_t lo = (idx0 > 12) ? (idx0 - 12) : 0;
                    size_t hi = std::min(m1v.size(), idx0 + 12);
                    for (size_t k = lo; k < hi; ++k) {
                        u128 pr = (u128)m1v[k] * vd;
                        if (pr > LIMIT) continue;
                        u64 p = (u64)pr;
                        u64 rem = (p >= T) ? (p - T) : (T - p);
                        if (rem == 0 && 2 < best_sz) { best_add = {m1v[k], T}; best_sz = 2; }
                        else if (rem > 0 && vset.count(rem) && 3 < best_sz) { best_add = {m1v[k], p, T}; best_sz = 3; }
                        else if (rem > 0 && 4 < best_sz && inM1(rem)) { best_add = {m1v[k], p, rem, T}; best_sz = 4; }
                    }
                    if (best_sz <= 3) break;
                }
            }
            // 4-op: invs(T, v) in (M1 +- M1) (when old_cost >= 5!)
            if (best_sz > 4 && old_cost >= 5 && m1v.size() >= 2) {
                std::vector<std::pair<u32, u32>> hs, hd;
                for (u64 v : vr) {
                    if (v < (T >> 4)) continue; // focus on same-scale target/hub anchors
                    u64 q = (T > v) ? (T - v) : (v - T);
                    if (q < 1 || q > LIMIT) continue;
                    scanTwoPtrAdd(m1v, q, 1, hs, hd);
                    if (!hs.empty()) { best_add = {m1v[hs[0].first], m1v[hs[0].second], q, T}; best_sz = 4; break; }
                    if (!hd.empty()) { best_add = {m1v[hd[0].first], m1v[hd[0].second], q, T}; best_sz = 4; break; }
                }
            }
            if (best_sz < old_cost && !best_add.empty()) {
                Set tmp = S;
                for (int u : pnodes[ti]) killVal(tmp, u);
                killVal(tmp, tid);
                for (u64 v : best_add) addVal(tmp, v);
                knockout(tmp, deadline);
                if (tmp.nalive < S.nalive && closure(tmp, true)) {
                    saved += S.nalive - tmp.nalive;
                    S = std::move(tmp);
                    any = true;
                    break;
                }
            }
        }
        if (!any) break;
    }
    return saved;
}

// Zero-Allocation Journaled Horn-Closure Micro-Descent (~30-50ms for 400-800 steps!):
// Rapidly drains a freshly MITM-rebuilt or cross-basin hybridized orthogonal DAG to its true local floor!
static int hornMicroDescent(Set &S, double deadline, int steps = 500) {
    int start_n = S.nalive;
    Set best_S = S;
    int best_n = start_n;
    std::vector<u64> p1_pool;
    p1_pool.reserve(512);
    int no_imp = 0;

    auto rebuildP1 = [&]() {
        if (!closure(S, true)) { p1_pool.clear(); return; }
        std::vector<int> alive;
        alive.reserve(S.nalive + S.ns);
        for (size_t i = 0; i < S.N.size(); ++i) if (S.N[i].alive) alive.push_back((int)i);
        int na = (int)alive.size();
        BHT.clear();
        for (int p = 0; p < na; ++p) {
            u64 a = S.N[alive[p]].v;
            for (int q = p; q < na; ++q) {
                u64 b = S.N[alive[q]].v;
                if ((u128)a + b <= LIMIT && S.find(a + b) < 0) BHT.insert(a + b);
                if (a > b) {
                    if (S.find(a - b) < 0) BHT.insert(a - b);
                    if (b >= 2 && a % b == 0 && S.find(a / b) < 0) BHT.insert(a / b);
                } else if (b > a) {
                    if (S.find(b - a) < 0) BHT.insert(b - a);
                    if (a >= 2 && b % a == 0 && S.find(b / a) < 0) BHT.insert(b / a);
                }
                if (a >= 2 && b >= 2 && (u128)a * b <= LIMIT && S.find(a * b) < 0) BHT.insert(a * b);
            }
        }
        Inv iv[6];
        for (int wi = 0; wi < na; ++wi) {
            int w = alive[wi];
            if (S.N[w].start) continue;
            u16 wt = (S.N[w].ders.size() <= 2) ? 3 : 1;
            u64 vw = S.N[w].v;
            for (int ci = 0; ci < na; ++ci) {
                if (ci == wi) continue;
                int ni = invs(vw, S.N[alive[ci]].v, iv);
                for (int k = 0; k < ni; ++k) BHT.hit(iv[k].y, (u16)wi, wt);
            }
        }
        std::vector<std::pair<int, u64>> scs;
        scs.reserve(1024);
        for (size_t slot : BHT.used_slots) if (BHT.sc[slot] >= 1) scs.push_back({(int)BHT.sc[slot], BHT.key[slot]});
        size_t k = std::min<size_t>(scs.size(), 256);
        if (k > 0) {
            std::partial_sort(scs.begin(), scs.begin() + k, scs.end(), [](const auto &x, const auto &y) { return x.first > y.first; });
        }
        p1_pool.clear();
        for (size_t i = 0; i < k; ++i) p1_pool.push_back(scs[i].second);
    };

    bool dirty = true;
    int dirty_cnt = 0;
    for (int st = 0; st < steps && nowSec() < deadline && no_imp < 180; ++st) {
        if (dirty || (st % 50) == 0) {
            if (S.N.size() > (size_t)(S.nalive + S.ns + 120)) compactSet(S);
            rebuildP1();
            dirty = false;
            dirty_cnt = 0;
        }
        if (p1_pool.empty()) break;

        int prev_n = S.nalive;
        jBegin(S);
        bool two_kick = ((rng() % 100) < 25) && p1_pool.size() >= 2;
        u64 z1 = p1_pool[rng() % p1_pool.size()];
        int id1 = addVal(S, z1);
        int id2 = -1;
        if (two_kick) {
            u64 z2 = p1_pool[rng() % p1_pool.size()];
            if (z2 != z1) id2 = addVal(S, z2);
        }
        // CRITICAL: Protect newly injected bridge node(s) during knockout so OLD redundant nodes are killed!
        knockout(S, deadline, id1, id2);
        bool ok = closure(S, true);
        if (ok && S.nalive < prev_n) {
            jCommit();
            no_imp = 0;
            dirty = true;
            if (S.nalive < best_n) { best_n = S.nalive; best_S = S; }
        } else if (ok && S.nalive == prev_n && (rng() % 100) < 60) {
            jCommit();
            no_imp++;
            if (++dirty_cnt >= 5) dirty = true;
        } else if (ok && S.nalive == prev_n + 1 && S.nalive <= best_n + 2 && (rng() % 100) < 14) {
            jCommit(); // rare +1 Horn bridge step to unlock -2..-3 collapse!
            no_imp++;
            dirty = true;
        } else {
            jUndo(S);
            no_imp++;
        }
    }
    if (best_n < S.nalive) S = std::move(best_S);
    compactSet(S);
    return start_n - S.nalive;
}

// ---------- Multi-Lineage Main Driver ----------
struct InputRec {
    std::string id;
    u64 limit;
    std::vector<u64> starts, targets;
    Prog prog;
};

int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    double secs = 15.0;
    u64 seed = 1ULL;
    int ruin_min_pct = 25, ruin_max_pct = 48, max_slack = 5;
    bool ortho_litmus = false;

    std::vector<std::string> pos_args;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ortho-litmus") ortho_litmus = true;
        else pos_args.push_back(a);
    }
    if (pos_args.size() > 0) secs = std::atof(pos_args[0].c_str());
    if (pos_args.size() > 1) seed = std::strtoull(pos_args[1].c_str(), nullptr, 10);
    if (pos_args.size() > 2) ruin_min_pct = std::atoi(pos_args[2].c_str());
    if (pos_args.size() > 3) ruin_max_pct = std::atoi(pos_args[3].c_str());
    if (pos_args.size() > 4) max_slack = std::atoi(pos_args[4].c_str());
    ruin_min_pct = std::clamp(ruin_min_pct, 10, 55);
    ruin_max_pct = std::clamp(ruin_max_pct, ruin_min_pct, 60);
    max_slack = std::clamp(max_slack, 0, 8);

    rng.seed(seed * 0x9E3779B97F4A7C15ULL + 137ULL);

    // Read ALL lineage records from stdin (never stop after 1 line!)
    std::vector<std::string> order;
    std::unordered_map<std::string, std::vector<InputRec>> groups;
    std::string pid; u64 lim = 0; int ns = 0;
    while (std::cin >> pid >> lim >> ns) {
        InputRec rec;
        rec.id = pid; rec.limit = lim; rec.starts.resize(ns);
        for (int i = 0; i < ns; ++i) std::cin >> rec.starts[i];
        int nt = 0; std::cin >> nt;
        rec.targets.resize(nt);
        for (int i = 0; i < nt; ++i) std::cin >> rec.targets[i];
        int L = 0; std::cin >> L;
        rec.prog.p.resize(L); rec.prog.ops.resize(L);
        for (int i = 0; i < L; ++i) {
            std::string op_s; int a = 0, b = 0, d = 0;
            std::cin >> op_s >> a >> b >> d;
            rec.prog.ops[i] = op_s.empty() ? '+' : op_s[0];
            rec.prog.p[i] = {a, b, d};
        }
        if (!groups.count(pid)) order.push_back(pid);
        groups[pid].push_back(std::move(rec));
    }

    MitmWS ws;
    for (const auto &id : order) {
        auto &recs = groups[id];
        if (recs.empty()) continue;

        double t0 = nowSec();
        double deadline = t0 + secs;

        LIMIT = recs[0].limit;
        STARTS = recs[0].starts;
        TARGETS = recs[0].targets;
        TSET.clear(); TIDX.clear();
        for (size_t ti = 0; ti < TARGETS.size(); ++ti) {
            TSET.insert(TARGETS[ti]);
            TIDX[TARGETS[ti]] = (int)ti;
        }

        // If --ortho-litmus and >=2 lineages, drop the shortest lineage (best.in)
        if (ortho_litmus && recs.size() >= 2) {
            std::sort(recs.begin(), recs.end(), [](const InputRec &a, const InputRec &b) {
                return a.prog.size() < b.prog.size();
            });
            size_t min_len = recs[0].prog.size();
            size_t first_longer = 1;
            while (first_longer < recs.size() && recs[first_longer].prog.size() == min_len) first_longer++;
            if (first_longer < recs.size()) recs.erase(recs.begin(), recs.begin() + first_longer);
            else recs.erase(recs.begin());
        }

        std::vector<Elite> pool;
        for (const auto &r : recs) {
            if (!verifyProg(r.prog)) continue;
            Set s_tmp;
            if (!progToSet(r.prog, s_tmp)) continue;
            pruneUngen(s_tmp);
            knockout(s_tmp, deadline);
            insertElite(pool, r.prog, s_tmp);
        }
        if (pool.empty()) continue;

        Prog best_prog = pool[0].prog;
        int init_len = (int)best_prog.size();
        int best_len = init_len;

        // Immediate check if initial Thm5 knockout already shrunk any elite below best_len
        long sched_fail = 0, strict_sched_fail = 0, strict_sched_tries = 0;
        long dfs_wins = 0, remat_wins = 0, thm5_drops = 0;
        for (auto &el : pool) {
            if (el.S.nalive < best_len) {
                Prog cp;
                strict_sched_tries++;
                if (scheduleRescue48(el.S, el.prog, 384, cp, best_len, deadline, true, &dfs_wins, &remat_wins) &&
                    (int)cp.size() < best_len && verifyProg(cp)) {
                    best_prog = cp; best_len = (int)cp.size();
                    el.prog = cp; el.len = best_len;
                } else {
                    strict_sched_fail++; sched_fail++;
                }
            }
        }

        Set curS = pool[0].S;
        Prog cur_prog = pool[0].prog;
        TabuTable tabu;
        long iters = 0, ruin_acc = 0, mitm_hits = 0, graft_acc = 0;
        int stag = 0, elite_cursor = 0;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        bool dbg = (std::getenv("MITM_DBG") != nullptr);

        // Core Module 1: 25%~48% Deep Multiplicative-Hub Ruin + Tabu + Cross-Basin Graft
        while (nowSec() < deadline) {
            iters++;
            if ((iters & 15) == 0) tabu.gc(iters);

            // Periodically drain newly accepted basin curS to its local floor!
            if (ruin_acc > 0 && (iters % 5) == 0) {
                Set polS = curS;
                int b0 = polS.nalive;
                double pdl = std::min(deadline, nowSec() + 0.25);
                privConeShrink(polS, pdl, 4);
                bridgeCollapse(polS, pdl, 8);
                hornMicroDescent(polS, pdl, 1200);
                privConeShrink(polS, pdl, 4);
                thm5_drops += std::max(0, b0 - polS.nalive);
                if (polS.nalive < best_len && closure(polS, true)) {
                    strict_sched_tries++;
                    Prog cp;
                    if (scheduleRescue48(polS, cur_prog, 384, cp, best_len, std::min(deadline, nowSec() + 1.5), true, &dfs_wins, &remat_wins) &&
                        (int)cp.size() < best_len && verifyProg(cp)) {
                        best_prog = cp; best_len = (int)cp.size();
                        curS = polS; cur_prog = cp;
                        insertElite(pool, cp, polS);
                        stag = 0;
                    } else { strict_sched_fail++; sched_fail++; }
                } else if (polS.nalive < (int)cur_prog.size() && closure(polS, true)) {
                    Prog cp;
                    if (scheduleRescue48(polS, cur_prog, 24, cp, 999999, std::min(deadline, nowSec() + 0.15), false) && verifyProg(cp)) {
                        curS = std::move(polS); cur_prog = std::move(cp);
                        insertElite(pool, cur_prog, curS);
                    } else sched_fail++;
                }
            }

            // Switch basin from ElitePool on stagnation
            if (stag >= 18) {
                stag = 0;
                elite_cursor = (elite_cursor + 1) % (int)pool.size();
                curS = pool[elite_cursor].S;
                cur_prog = pool[elite_cursor].prog;
            }

            bool deep_tier = ((iters % 8) == 0 || stag >= 10);
            int m2_cap = deep_tier ? 1200000 : 500000;

            Set candS;
            std::vector<int> T_miss;
            bool grafted = false;
            double ti0 = nowSec();
            if (!ruinDeepCluster(curS, cur_prog, pool, tabu, iters, ruin_min_pct, ruin_max_pct, candS, T_miss, grafted)) {
                stag++;
                continue;
            }
            int v_after_ruin = candS.nalive;
            int n_miss = (int)T_miss.size();

            int cur_len = (int)cur_prog.size();
            int budget_cap = cur_len + max_slack + (grafted ? 55 : 22); // headroom for hybrid Thm5 + Backwash + Bridge collapse
            double ti1 = nowSec();
            bool rg_ok = T_miss.empty() ? closure(candS, true)
                                        : regrowMitmFeedback(candS, cur_prog, T_miss, pool, ws, tabu, iters, m2_cap, budget_cap, deadline, mitm_hits);
            double ti2 = nowSec();
            if (dbg && iters <= 12) {
                std::fprintf(stderr, "DBG it=%ld cur=%d ruin_V=%d drop=%d miss=%d grafted=%d rg_ok=%d after_rg=%d cap=%d m1=%zu m2=%zu t_ruin=%.1fms t_rg=%.1fms\n",
                    iters, cur_len, v_after_ruin, cur_len - v_after_ruin, n_miss, (int)grafted, (int)rg_ok, candS.nalive, budget_cap,
                    ws.m1.size(), ws.m2.size(), (ti1-ti0)*1000.0, (ti2-ti1)*1000.0);
            }
            if (!rg_ok) {
                stag++;
                continue;
            }

            // Core Module 3: 64-way Thm5 Knockout + Pass-2 Backwash Shrink + {+,-} CSE + Full-Op Bridge CSE + Horn Micro-Descent
            int before_ko = candS.nalive;
            knockout(candS, deadline);
            // Multi-order knockout when hybrid graft produced large overlap!
            if (grafted && candS.nalive > best_len) {
                Set best_ko = candS;
                for (int rep = 0; rep < 3 && nowSec() < deadline; ++rep) {
                    Set alt_ko = candS;
                    knockout(alt_ko, deadline);
                    if (alt_ko.nalive < best_ko.nalive) best_ko = std::move(alt_ko);
                }
                candS = std::move(best_ko);
            }
            if (candS.nalive <= cur_len + max_slack + 26) {
                privConeShrink(candS, deadline, 8);
                additivePairCSE(candS, deadline);
                bridgeCollapse(candS, deadline, (candS.nalive <= best_len + 12) ? 14 : 8);
                if (candS.nalive <= cur_len + max_slack + 18) {
                    double md_dl = std::min(deadline, nowSec() + (candS.nalive <= best_len + 6 ? 0.12 : 0.055));
                    hornMicroDescent(candS, md_dl, (candS.nalive <= best_len + 6) ? 650 : 300);
                    privConeShrink(candS, deadline, 4);
                    bridgeCollapse(candS, deadline, 8);
                }
                // Multi-order Thm5 knockout when near best_len to catch extra -1..-2 drops
                if (candS.nalive <= best_len + 2) {
                    Set best_ko = candS;
                    for (int rep = 0; rep < 3 && nowSec() < deadline; ++rep) {
                        Set alt_ko = candS;
                        knockout(alt_ko, deadline);
                        if (alt_ko.nalive < best_ko.nalive) best_ko = std::move(alt_ko);
                    }
                    candS = std::move(best_ko);
                }
            }
            thm5_drops += std::max(0, before_ko - candS.nalive);
            if (dbg && iters <= 12) {
                std::fprintf(stderr, "  -> after_mod3=%d (dropped=%d, best=%d, cur=%d)\n",
                    candS.nalive, before_ko - candS.nalive, best_len, cur_len);
            }
            if (!closure(candS, true)) { stag++; continue; }

            int new_len = candS.nalive;
            if (new_len > std::min(cur_len + max_slack, best_len + max_slack + 2)) { stag++; continue; }
            if (candS.stateHash() == curS.stateHash()) { stag++; continue; }

            if (new_len < best_len) {
                // Strict DAG reduction: 384-try guide_prog + DFS + 1-op remat rescue!
                strict_sched_tries++;
                Prog cand_p;
                double sched_dl = std::min(deadline, nowSec() + 1.5);
                if (scheduleRescue48(candS, cur_prog, 384, cand_p, best_len, sched_dl, true, &dfs_wins, &remat_wins) &&
                    (int)cand_p.size() < best_len && verifyProg(cand_p)) {
                    best_prog = cand_p;
                    best_len = (int)cand_p.size();
                    compactSet(candS);
                    curS = candS;
                    cur_prog = cand_p;
                    insertElite(pool, cand_p, candS);
                    ruin_acc++;
                    if (grafted) graft_acc++;
                    stag = 0;
                } else {
                    strict_sched_fail++;
                    sched_fail++;
                    stag++;
                }
            } else {
                // Metropolis uphill / lateral acceptance calibrated for +2..+5 deep-ruin basin escapes
                double frac = std::clamp((nowSec() - t0) / std::max(0.1, secs), 0.0, 1.0);
                double temp = 2.20 - 1.50 * frac + (stag >= 8 ? 0.90 : 0.0);
                int delta = new_len - cur_len;
                bool accept = (delta <= 0) || (u01(rng) < std::exp(-(double)delta / std::max(0.25, temp)));
                if (accept) {
                    Prog cand_p;
                    double sched_dl = std::min(deadline, nowSec() + 0.15);
                    if (scheduleRescue48(candS, cur_prog, 24, cand_p, 999999, sched_dl, false) &&
                        verifyProg(cand_p)) {
                        compactSet(candS);
                        curS = std::move(candS);
                        cur_prog = std::move(cand_p);
                        insertElite(pool, cur_prog, curS);
                        ruin_acc++;
                        if (grafted) graft_acc++;
                        if (delta < 0) stag = std::max(0, stag - 2);
                        else stag++;
                    } else {
                        sched_fail++;
                        stag++;
                    }
                } else {
                    stag++;
                }
            }
        }

        // Emit best verified program to stdout
        std::cout << id << " " << best_prog.size();
        for (size_t k = 0; k < best_prog.size(); ++k) {
            std::cout << " " << best_prog.ops[k] << " " << best_prog.p[k][0]
                      << " " << best_prog.p[k][1] << " " << best_prog.p[k][2];
        }
        std::cout << "\n" << std::flush;

        double elapsed = nowSec() - t0;
        std::fprintf(
            stderr,
            "mitm_collapse %s basins=%zu init=%d best=%d gain=%d iters=%ld ruin_acc=%ld mitm_hits=%ld graft_acc=%ld thm5_drops=%ld sched_fail=%ld strict_sched_fail=%ld/%ld dfs_wins=%ld remat_wins=%ld time=%.2fs\n",
            id.c_str(), pool.size(), init_len, best_len, init_len - best_len,
            iters, ruin_acc, mitm_hits, graft_acc, thm5_drops,
            sched_fail, strict_sched_fail, strict_sched_tries, dfs_wins, remat_wins, elapsed
        );
    }
    return 0;
}
