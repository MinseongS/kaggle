// Santa 2026 — Relation-First Arborescence Genesis Constructor
// Pure blank-slate C++20 multi-target generator: reads ONLY (starts, targets, value_limit) from stdin.
// NEVER reads external solutions. Enforces n_live <= 48 invariant inside every beam state (schedFail == 0).
//
// Phase 0: Blank-slate common divisor + gcd(q, r) pre-shift factor & acyclic (T_i < T_j) arborescence discovery.
// Phase 1: Parent-pinned (pin_refcnt[48]) n_live <= 48 multi-goal Hcub beam search with immediate cascade emission.
// Phase 2: Topological-order arborescence closer (CloserCtx with pinned parent slots) + pruneDead + verifyProg.
//
// CLI: bin/rel_arborescence_construct <secs_budget> <seed> [beam_width=14] [branch_k=6] [jitter=0.35] [--multi-out K]
// Input (stdin):  pid limit ns s1..sns nt t1..tnt
// Output (stdout): pid len op i j d ...  (1 best line per puzzle, or up to K lines with --multi-out K)
// Env: VW_CPU=1 uses CLOCK_PROCESS_CPUTIME_ID for time budgeting.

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
using i64 = long long;
using u128 = __uint128_t;
using i128 = __int128_t;

static constexpr int NR = 48;
static constexpr int MAX_PIN_TOTAL = 20;
static constexpr int MAX_HUBS = 8;
static u64 LIMIT = 0;
static bool USE_CPU = false;

static inline double nowSec() {
    if (USE_CPU) {
        timespec ts;
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
        return ts.tv_sec + ts.tv_nsec * 1e-9;
    }
    static auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

static inline bool applyOp(char op, u64 a, u64 b, u64 &out) {
    switch (op) {
        case '+': {
            u128 s = (u128)a + b;
            if (s > LIMIT) return false;
            out = (u64)s;
            return true;
        }
        case '-':
            if (a <= b) return false;
            out = a - b;
            return true;
        case '*': {
            u128 p = (u128)a * b;
            if (p > LIMIT) return false;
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

struct Inv {
    u64 y;
    char op;
    bool xFirst;
};

static inline int invs(u64 t, u64 a, Inv *out) {
    int n = 0;
    if (t > a) out[n++] = {t - a, '+', true};
    if (a > t) out[n++] = {a - t, '-', true};
    {
        u128 s = (u128)t + a;
        if (s <= LIMIT) out[n++] = {(u64)s, '-', false};
    }
    if (a > 1 && t % a == 0) {
        u64 q = t / a;
        if (q >= 1) out[n++] = {q, '*', true};
    }
    if (t > 0 && a % t == 0) {
        u64 q = a / t;
        if (q >= 1) out[n++] = {q, '/', true};
    }
    if (a > 1) {
        u128 p = (u128)t * a;
        if (p <= LIMIT) out[n++] = {(u64)p, '/', false};
    }
    return n;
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

static inline u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// ---------- Fast generation-counted flat hash maps ----------
template <typename ValT, size_t CAP>
struct FlatMap {
    static_assert((CAP & (CAP - 1)) == 0, "CAP must be power of two");
    static constexpr size_t MASK = CAP - 1;
    std::vector<u64> key;
    std::vector<ValT> val;
    std::vector<uint32_t> gen;
    uint32_t g = 1;

    FlatMap() : key(CAP, 0), val(CAP), gen(CAP, 0) {}

    inline void clear() {
        ++g;
        if (g == 0) {
            std::fill(gen.begin(), gen.end(), 0);
            g = 1;
        }
    }

    static inline size_t idx0(u64 k) {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        return (size_t)k & MASK;
    }

    inline bool find(u64 k, ValT &out) const {
        size_t i = idx0(k);
        while (gen[i] == g) {
            if (key[i] == k) {
                out = val[i];
                return true;
            }
            i = (i + 1) & MASK;
        }
        return false;
    }

    inline bool contains(u64 k) const {
        size_t i = idx0(k);
        while (gen[i] == g) {
            if (key[i] == k) return true;
            i = (i + 1) & MASK;
        }
        return false;
    }

    inline bool insert(u64 k, ValT v) {
        size_t i = idx0(k);
        while (gen[i] == g) {
            if (key[i] == k) return false;
            i = (i + 1) & MASK;
        }
        gen[i] = g;
        key[i] = k;
        val[i] = v;
        return true;
    }

    inline void orAssign(u64 k, ValT mask) {
        size_t i = idx0(k);
        while (gen[i] == g) {
            if (key[i] == k) {
                val[i] |= mask;
                return;
            }
            i = (i + 1) & MASK;
        }
        gen[i] = g;
        key[i] = k;
        val[i] = mask;
    }
};

// Static reusable maps (single-threaded per process)
static FlatMap<int, 256> R_MAP;              // value -> register index
static FlatMap<int, 16384> P1_MAP;           // value -> index in P1_LIST
static FlatMap<uint64_t, 32768> N1_MAP;      // value -> bitmask of active goals
static FlatMap<uint32_t, (1u << 21)> P2_MAP; // value -> packed P2 derivation (closer only)

struct P1Entry {
    u64 val;
    uint8_t i, j;
    char op;
};

struct Instr {
    char op;
    uint8_t i, j, d;
};

static std::vector<u64> STARTS;
static std::vector<u64> TARGETS;
static int NT = 0;

// Exact local verifier matching src/santa/verify.py
static bool verifyProg(const std::vector<Instr> &prog) {
    if (prog.size() > 4096) return false;
    u64 R[NR];
    bool def[NR];
    memset(def, 0, sizeof(def));
    for (size_t i = 0; i < STARTS.size(); i++) {
        R[i] = STARTS[i];
        def[i] = true;
    }
    uint64_t need = (NT == 64) ? ~0ULL : ((1ULL << NT) - 1ULL);
    for (size_t i = 0; i < STARTS.size(); i++) {
        for (int ti = 0; ti < NT; ti++) {
            if (TARGETS[ti] == STARTS[i]) need &= ~(1ULL << ti);
        }
    }
    for (const auto &ins : prog) {
        if (ins.i >= NR || ins.j >= NR || ins.d >= NR) return false;
        if (!def[ins.i] || !def[ins.j]) return false;
        u64 v = 0;
        if (!applyOp(ins.op, R[ins.i], R[ins.j], v)) return false;
        if (v == 0 || v > LIMIT) return false;
        R[ins.d] = v;
        def[ins.d] = true;
        for (int ti = 0; ti < NT; ti++) {
            if ((need & (1ULL << ti)) && TARGETS[ti] == v) need &= ~(1ULL << ti);
        }
    }
    return need == 0;
}

// Backward register-liveness dead-code elimination (preserves <= 48 regs and 100% validity)
static void pruneDead(std::vector<Instr> &prog) {
    for (int pass = 0; pass < 3; pass++) {
        int M = (int)prog.size();
        if (M == 0) return;
        u64 R[NR];
        bool def[NR];
        memset(def, 0, sizeof(def));
        for (size_t i = 0; i < STARTS.size(); i++) {
            R[i] = STARTS[i];
            def[i] = true;
        }
        uint64_t start_hit = 0;
        for (size_t i = 0; i < STARTS.size(); i++) {
            for (int ti = 0; ti < NT; ti++) {
                if (TARGETS[ti] == STARTS[i]) start_hit |= (1ULL << ti);
            }
        }
        std::vector<int> t_count(NT, 0);
        std::vector<uint64_t> hit_mask(M, 0);
        for (int k = 0; k < M; k++) {
            u64 v = 0;
            applyOp(prog[k].op, R[prog[k].i], R[prog[k].j], v);
            R[prog[k].d] = v;
            def[prog[k].d] = true;
            for (int ti = 0; ti < NT; ti++) {
                if (!(start_hit & (1ULL << ti)) && TARGETS[ti] == v) {
                    hit_mask[k] |= (1ULL << ti);
                    t_count[ti]++;
                }
            }
        }
        std::vector<uint8_t> keep(M, 0);
        bool live[NR];
        memset(live, 0, sizeof(live));
        uint64_t need = ((NT == 64) ? ~0ULL : ((1ULL << NT) - 1ULL)) & ~start_hit;
        std::vector<int> rem_occ = t_count;
        for (int k = M - 1; k >= 0; k--) {
            uint64_t hm = hit_mask[k];
            bool must_keep = live[prog[k].d];
            if (!must_keep && (hm & need)) {
                uint64_t m = hm & need;
                while (m) {
                    int ti = __builtin_ctzll(m);
                    m &= m - 1;
                    if (rem_occ[ti] == 1) {
                        must_keep = true;
                        break;
                    }
                }
            }
            if (hm) {
                uint64_t m = hm;
                while (m) {
                    int ti = __builtin_ctzll(m);
                    m &= m - 1;
                    rem_occ[ti]--;
                }
            }
            if (must_keep) {
                keep[k] = 1;
                need &= ~hm;
                live[prog[k].d] = false;
                live[prog[k].i] = true;
                live[prog[k].j] = true;
            }
        }
        std::vector<Instr> next;
        next.reserve(M);
        for (int k = 0; k < M; k++) {
            if (keep[k]) next.push_back(prog[k]);
        }
        if (next.size() == prog.size()) break;
        prog.swap(next);
    }
}

// =====================================================================
// Phase 0: Blank-Slate Multi-Target Relation & Divisor Forest Discovery
// =====================================================================
enum EdgeKind : uint8_t {
    EDGE_ROOT = 0,     // Direct target T_j
    EDGE_ROOT_DIV = 1, // T_j = hub * (T_j / hub)
    EDGE_SINGLE = 2,   // T_j = d * (qp * T_i ± rp)
    EDGE_PAIR = 3      // T_j = (a * T_i + b * T_k) ± r
};

struct TargetEdge {
    EdgeKind kind = EDGE_ROOT;
    int par1 = -1;       // original target index of parent 1
    int par2 = -1;       // original target index of parent 2 (EDGE_PAIR)
    int hub_idx = -1;    // index into G_hubs (if EDGE_ROOT_DIV or EDGE_SINGLE with d in G_hubs)
    u64 d = 1;           // pre-shift factor (1 or gcd(q, r) or hub)
    u64 qp = 1;          // reduced quotient (q / d) or T_j / hub
    u64 rp = 0;          // reduced remainder (r / d) or pair remainder r
    char sign = '+';     // '+' or '-' for ± rp (or ± r in EDGE_PAIR)
    int8_t ca = 0;       // coeff a in [-6..6] for EDGE_PAIR
    int8_t cb = 0;       // coeff b in [-6..6] for EDGE_PAIR
    double base_cost = 0.0;
};

struct GoalItem {
    u64 val;
    double weight;
    int8_t is_hub;   // hub index >= 0 if G_hub, else -1
    int8_t is_tgt;   // target index >= 0 if raw target, else -1
};

struct DiscoveryData {
    std::unordered_map<u64, uint8_t> small_cost; // <= 10^6 reachable in <= 2 ops
    std::vector<int> topo_order;                 // original target indices sorted ascending by TARGETS[ti]
    std::vector<u64> G_hubs;                     // up to 8 selected common divisor / shift-gcd hubs
    std::vector<int> G_hits;                     // hit count per hub
    std::vector<std::vector<TargetEdge>> cand_edges; // per original target index ti
    std::vector<double> root_cost;               // direct convex bit-cost per ti

    inline double convexBitCost(u64 v) const {
        if (v == 0) return 0.0;
        if (v <= 1000000ULL) {
            auto it = small_cost.find(v);
            if (it != small_cost.end()) return (double)it->second;
        }
        double b = log2Fast(v + 1);
        if (b <= 8.0) return 0.55 + 0.14 * b;
        if (b <= 12.0) return 1.67 + 0.11 * (b - 8.0);
        if (b <= 22.0) return 2.11 + 0.14 * (b - 12.0);
        if (b <= 30.0) return 3.51 + 0.25 * (b - 22.0);
        return 5.51 + 0.38 * (b - 30.0);
    }

    static inline int smallMulOps(int abs_c) {
        static constexpr int OPS[7] = {0, 0, 1, 2, 2, 3, 3};
        return (abs_c >= 0 && abs_c <= 6) ? OPS[abs_c] : 4;
    }
};

struct SelectedForest {
    std::vector<int> topo_order;         // original target indices in ascending value order
    std::vector<u64> hubs;               // active hubs (subset of G_hubs used by edges or injected)
    std::vector<TargetEdge> edge;        // edge[ti] for ti in 0..NT-1 (with hub_idx remapped to hubs)
    std::vector<uint8_t> init_child_cnt; // number of forest children per target ti
    std::vector<uint8_t> init_hub_uses;  // number of forest uses per hub h
    std::vector<std::vector<int>> children; // children[ti] = list of child target indices
    std::vector<GoalItem> M_vals;        // <= 64 essential synthesis goals
    bool is_pure_hcub = false;
};

static DiscoveryData discoverArborescence() {
    DiscoveryData D;
    // 0a) Build S_small <= 10^6 within 2 ops of STARTS U {1}
    D.small_cost.reserve(8192);
    D.small_cost[1] = 1; // s0 / s0
    for (u64 s : STARTS) {
        if (s <= 1000000ULL) D.small_cost[s] = 0;
    }
    std::vector<u64> s0;
    for (auto &kv : D.small_cost) s0.push_back(kv.first);
    std::vector<std::pair<u64, uint8_t>> add1;
    for (size_t i = 0; i < s0.size(); i++) {
        for (size_t j = i; j < s0.size(); j++) {
            u64 a = s0[i], b = s0[j];
            uint8_t c = (uint8_t)(std::max(D.small_cost[a], D.small_cost[b]) + 1);
            if (c > 2) continue;
            auto pushV = [&](u64 v) {
                if (v >= 1 && v <= 1000000ULL) add1.push_back({v, c});
            };
            if (a + b <= 1000000ULL) pushV(a + b);
            if ((u128)a * b <= 1000000ULL) pushV(a * b);
            if (a > b) {
                pushV(a - b);
                if (a % b == 0) pushV(a / b);
            } else if (b > a) {
                pushV(b - a);
                if (b % a == 0) pushV(b / a);
            }
        }
    }
    for (auto &[v, c] : add1) {
        auto it = D.small_cost.find(v);
        if (it == D.small_cost.end() || c < it->second) D.small_cost[v] = c;
    }
    std::vector<u64> s1;
    for (auto &kv : D.small_cost) {
        if (kv.second <= 1) s1.push_back(kv.first);
    }
    for (size_t i = 0; i < s1.size() && D.small_cost.size() < 20000; i++) {
        for (size_t j = i; j < s1.size() && D.small_cost.size() < 20000; j++) {
            u64 a = s1[i], b = s1[j];
            auto tryIns = [&](u64 v) {
                if (v >= 1 && v <= 1000000ULL && D.small_cost.find(v) == D.small_cost.end()) {
                    D.small_cost[v] = 2;
                }
            };
            if (a + b <= 1000000ULL) tryIns(a + b);
            if ((u128)a * b <= 1000000ULL) tryIns(a * b);
            if (a > b) {
                tryIns(a - b);
                if (a % b == 0) tryIns(a / b);
            } else if (b > a) {
                tryIns(b - a);
                if (b % a == 0) tryIns(b / a);
            }
        }
    }

    // Topological order: strictly ascending target values
    D.topo_order.resize(NT);
    std::iota(D.topo_order.begin(), D.topo_order.end(), 0);
    std::sort(D.topo_order.begin(), D.topo_order.end(),
              [](int a, int b) {
                  if (TARGETS[a] != TARGETS[b]) return TARGETS[a] < TARGETS[b];
                  return a < b;
              });

    // 0b) Common divisors & gcd(q, r) pre-shift factors
    std::unordered_map<u64, int> strong_ehits;
    std::unordered_set<u64> g_cand;
    for (int pi = 0; pi < NT; pi++) {
        u64 ti = TARGETS[D.topo_order[pi]];
        for (int pj = pi + 1; pj < NT; pj++) {
            u64 tj = TARGETS[D.topo_order[pj]];
            if (ti == tj) continue;
            u64 g = std::gcd(ti, tj);
            if (g > 16) g_cand.insert(g);

            u64 q0 = tj / ti;
            for (u64 q = q0; q <= q0 + 1; q++) {
                if (q < 1 || q > (1ULL << 22)) continue;
                if ((u128)q * ti > LIMIT) continue;
                u64 prod = q * ti;
                u64 r = (prod >= tj) ? (prod - tj) : (tj - prod);
                u64 d = std::gcd(q, r);
                if (d > 16) {
                    u64 qp = q / d;
                    u64 rp = r / d;
                    u64 diff_rd = (rp >= d) ? (rp - d) : (d - rp);
                    bool is_strong = (diff_rd <= 64 && qp <= 64) ||
                                     (log2Fast(qp + 1) + log2Fast(rp + 1) <= std::min(22.0, log2Fast(tj + 1) - 16.0));
                    if (is_strong) {
                        g_cand.insert(d);
                        strong_ehits[d]++;
                    }
                }
            }
        }
    }
    // Pairwise GCD of candidate divisors to surface 3-way composite hubs
    std::vector<u64> gc_vec(g_cand.begin(), g_cand.end());
    if (gc_vec.size() <= 400) {
        for (size_t i = 0; i < gc_vec.size(); i++) {
            for (size_t j = i + 1; j < gc_vec.size(); j++) {
                u64 g = std::gcd(gc_vec[i], gc_vec[j]);
                if (g > 16) g_cand.insert(g);
            }
        }
    }

    struct HubCand {
        double score;
        u64 g;
        int th;
        int eh;
    };
    std::vector<HubCand> hcands;
    for (u64 g : g_cand) {
        if (g > LIMIT / 2) continue;
        int th = 0;
        for (int i = 0; i < NT; i++) {
            if (TARGETS[i] % g == 0 && TARGETS[i] > g) th++;
        }
        int eh = 0;
        auto it = strong_ehits.find(g);
        if (it != strong_ehits.end()) eh = it->second;
        if (th + eh >= 2 || (eh >= 1 && g >= 256)) {
            double net_bits = std::max(0.0, log2Fast(g) - 4.0);
            double sc = (th + 1.5 * eh) * net_bits;
            if (sc > 1.0) hcands.push_back({sc, g, th, eh});
        }
    }
    std::sort(hcands.begin(), hcands.end(), [](const HubCand &a, const HubCand &b) {
        if (a.score != b.score) return a.score > b.score;
        return a.g > b.g;
    });

    std::vector<int> hub_th;
    std::unordered_map<u64, int> hub_map;
    for (const auto &hc : hcands) {
        // Skip redundant proper divisor of an already-selected hub covering identical targets with no shift-edge hits
        bool redundant = false;
        if (hc.eh == 0) {
            for (size_t k = 0; k < D.G_hubs.size(); k++) {
                if (D.G_hubs[k] % hc.g == 0 && hub_th[k] == hc.th) {
                    redundant = true;
                    break;
                }
            }
        }
        if (redundant) continue;
        hub_map[hc.g] = (int)D.G_hubs.size();
        D.G_hubs.push_back(hc.g);
        D.G_hits.push_back(std::max(2, hc.th + hc.eh));
        hub_th.push_back(hc.th);
        if ((int)D.G_hubs.size() >= MAX_HUBS) break;
    }

    // 0c) Build candidate incoming DAG edges per target
    D.cand_edges.resize(NT);
    D.root_cost.resize(NT, 0.0);

    for (int pj = 0; pj < NT; pj++) {
        int j = D.topo_order[pj];
        u64 tj = TARGETS[j];
        double rc = D.convexBitCost(tj);
        D.root_cost[j] = rc;

        auto &elist = D.cand_edges[j];
        // (i) Direct root edge
        {
            TargetEdge e;
            e.kind = EDGE_ROOT;
            e.base_cost = rc;
            elist.push_back(e);
        }
        // (i-b) Hub division root edge: T_j = g * (T_j / g)
        for (int h = 0; h < (int)D.G_hubs.size(); h++) {
            u64 g = D.G_hubs[h];
            if (tj > g && tj % g == 0) {
                TargetEdge e;
                e.kind = EDGE_ROOT_DIV;
                e.hub_idx = h;
                e.d = g;
                e.qp = tj / g;
                e.base_cost = D.convexBitCost(g) / (double)D.G_hits[h] + D.convexBitCost(e.qp) + 1.0;
                if (e.base_cost < rc + 1.5) elist.push_back(e);
            }
        }
        // (ii) Single-parent edges: T_i -> T_j (strictly T_i < T_j)
        for (int pi = 0; pi < pj; pi++) {
            int i = D.topo_order[pi];
            u64 ti = TARGETS[i];
            if (ti >= tj) continue;
            u64 q0 = tj / ti;
            for (u64 q = q0; q <= q0 + 1; q++) {
                if (q < 1 || q > (1ULL << 22)) continue;
                if ((u128)q * ti > LIMIT) continue;
                u64 prod = q * ti;
                u64 r = (prod >= tj) ? (prod - tj) : (tj - prod);
                char sgn = (prod >= tj) ? '-' : '+';

                // Raw unfactored edge: T_j = q * T_i ± r
                {
                    double cq = (q <= 1) ? 0.0 : (D.convexBitCost(q) + 1.0);
                    double cr = (r == 0) ? 0.0 : (D.convexBitCost(r) + 1.0);
                    double cost = cq + cr + 0.35;
                    if (cost < rc + 0.8) {
                        TargetEdge e;
                        e.kind = EDGE_SINGLE;
                        e.par1 = i;
                        e.hub_idx = -1;
                        e.d = 1;
                        e.qp = q;
                        e.rp = r;
                        e.sign = sgn;
                        e.base_cost = cost;
                        elist.push_back(e);
                    }
                }

                // Factored shift-gcd edge: T_j = d * ((q/d)*T_i ± (r/d))
                u64 d = std::gcd(q, r);
                if (d > 16) {
                    u64 qp = q / d;
                    u64 rp = r / d;
                    auto it = hub_map.find(d);
                    int hidx = (it != hub_map.end()) ? it->second : -1;
                    double cq = (qp <= 1) ? 0.0 : (D.convexBitCost(qp) + 1.0);
                    double cr = 0.0;
                    if (rp > 0) {
                        u64 diff_rd = (rp >= d) ? (rp - d) : (d - rp);
                        if (diff_rd <= 64) {
                            cr = 1.5 + D.convexBitCost(diff_rd);
                        } else {
                            cr = D.convexBitCost(rp) + 1.0;
                        }
                    }
                    double cd = (hidx >= 0) ? (D.convexBitCost(d) / (double)D.G_hits[hidx] + 1.0)
                                            : (D.convexBitCost(d) + 1.0);
                    double cost = cq + cr + cd + 0.35;
                    if (cost < rc + 1.0) {
                        TargetEdge e;
                        e.kind = EDGE_SINGLE;
                        e.par1 = i;
                        e.hub_idx = hidx;
                        e.d = d;
                        e.qp = qp;
                        e.rp = rp;
                        e.sign = sgn;
                        e.base_cost = cost;
                        elist.push_back(e);
                    }
                }
            }
        }
        // (iii) Two-parent linear edges: (T_i, T_k) -> T_j, a,b in [-6..6] \ {0}
        double log_tj = log2Fast(tj + 1);
        if (log_tj > 16.0) {
            for (int pi = 0; pi < pj; pi++) {
                int i = D.topo_order[pi];
                u64 ti = TARGETS[i];
                if (ti >= tj) continue;
                for (int pk = pi + 1; pk < pj; pk++) {
                    int k = D.topo_order[pk];
                    u64 tk = TARGETS[k];
                    if (tk >= tj) continue;
                    for (int a = -6; a <= 6; a++) {
                        if (a == 0) continue;
                        u64 abs_a = (u64)std::abs(a);
                        if ((u128)abs_a * ti > LIMIT) continue;
                        i128 rem = (i128)tj - (i128)a * (i128)ti;
                        i64 b0 = (i64)std::llround((double)rem / (double)tk);
                        for (int b = (int)b0 - 1; b <= (int)b0 + 1; b++) {
                            if (b == 0 || std::abs(b) > 6) continue;
                            u64 abs_b = (u64)std::abs(b);
                            if ((u128)abs_b * tk > LIMIT) continue;
                            i128 val = (i128)a * (i128)ti + (i128)b * (i128)tk;
                            if (val <= 0 || val > (i128)LIMIT) continue;
                            u64 uval = (u64)val;
                            u64 r = (uval >= tj) ? (uval - tj) : (tj - uval);
                            if (log2Fast(r + 1) < log_tj - 14.0) {
                                char sgn = (uval >= tj) ? '-' : '+';
                                double cost = DiscoveryData::smallMulOps((int)abs_a) +
                                              DiscoveryData::smallMulOps((int)abs_b) + 1.0 +
                                              (r > 0 ? D.convexBitCost(r) + 1.0 : 0.0) + 0.6;
                                if (cost < rc + 0.5) {
                                    TargetEdge e;
                                    e.kind = EDGE_PAIR;
                                    e.par1 = i;
                                    e.par2 = k;
                                    e.ca = (int8_t)a;
                                    e.cb = (int8_t)b;
                                    e.rp = r;
                                    e.sign = sgn;
                                    e.base_cost = cost;
                                    elist.push_back(e);
                                }
                            }
                        }
                    }
                }
            }
        }
        std::sort(elist.begin(), elist.end(),
                  [](const TargetEdge &a, const TargetEdge &b) { return a.base_cost < b.base_cost; });
        if (elist.size() > 24) elist.resize(24);
    }
    return D;
}

static SelectedForest selectForest(const DiscoveryData &D, u64 seed, double jitter, bool pure_hcub_mode) {
    SelectedForest F;
    F.topo_order = D.topo_order;
    F.is_pure_hcub = pure_hcub_mode;
    F.edge.resize(NT);
    F.init_child_cnt.assign(NT, 0);
    F.children.resize(NT);

    std::mt19937_64 rng(seed == 0 ? 1ULL : splitmix64(seed ^ 0x51a7e123ULL));
    std::uniform_real_distribution<double> jdist(-jitter * 0.45, jitter * 0.45);

    // Candidate best edge per target (with jitter)
    struct TChoice {
        int ti;
        double savings;
        TargetEdge best_e;
    };
    std::vector<TChoice> choices;
    choices.reserve(NT);

    for (int ti = 0; ti < NT; ti++) {
        TargetEdge best_e;
        best_e.kind = EDGE_ROOT;
        best_e.base_cost = D.root_cost[ti];
        double best_sc = D.root_cost[ti];

        for (const auto &e : D.cand_edges[ti]) {
            if (pure_hcub_mode && (e.kind == EDGE_SINGLE || e.kind == EDGE_PAIR)) continue;
            double sc = e.base_cost;
            if (seed != 0 && jitter > 0.0 && e.kind != EDGE_ROOT) {
                sc *= (1.0 + jdist(rng));
            }
            if (sc < best_sc) {
                best_sc = sc;
                best_e = e;
            }
        }
        choices.push_back({ti, D.root_cost[ti] - best_sc, best_e});
    }

    // Greedily accept edges in order of highest net savings while keeping total pinned registers <= MAX_PIN_TOTAL (20)
    // and pinned parent targets <= 14 (leaving room for hubs + >= 28 unpinned registers)
    std::sort(choices.begin(), choices.end(),
              [](const TChoice &a, const TChoice &b) { return a.savings > b.savings; });

    bool pinned_par[64];
    bool pinned_hub[16];
    memset(pinned_par, 0, sizeof(pinned_par));
    memset(pinned_hub, 0, sizeof(pinned_hub));
    int n_par_pins = 0;
    int n_hub_pins = 0;
    constexpr int MAX_PAR_PINS = 8;
    constexpr int MAX_HUB_PINS = 6;

    auto canFit = [&](const TargetEdge &e) -> bool {
        int add_p = 0, add_h = 0;
        if (e.kind == EDGE_ROOT_DIV) {
            if (e.hub_idx >= 0 && !pinned_hub[e.hub_idx]) add_h++;
        } else if (e.kind == EDGE_SINGLE) {
            if (e.par1 >= 0 && !pinned_par[e.par1]) add_p++;
            if (e.hub_idx >= 0 && !pinned_hub[e.hub_idx]) add_h++;
        } else if (e.kind == EDGE_PAIR) {
            if (e.par1 >= 0 && !pinned_par[e.par1]) add_p++;
            if (e.par2 >= 0 && e.par2 != e.par1 && !pinned_par[e.par2]) add_p++;
        }
        return (n_par_pins + add_p <= MAX_PAR_PINS) &&
               (n_hub_pins + add_h <= MAX_HUB_PINS) &&
               (n_par_pins + n_hub_pins + add_p + add_h <= MAX_PIN_TOTAL);
    };

    auto commitEdge = [&](int ti, const TargetEdge &e) {
        F.edge[ti] = e;
        if (e.kind == EDGE_ROOT_DIV) {
            if (e.hub_idx >= 0 && !pinned_hub[e.hub_idx]) { pinned_hub[e.hub_idx] = true; n_hub_pins++; }
        } else if (e.kind == EDGE_SINGLE) {
            if (e.par1 >= 0 && !pinned_par[e.par1]) { pinned_par[e.par1] = true; n_par_pins++; }
            if (e.hub_idx >= 0 && !pinned_hub[e.hub_idx]) { pinned_hub[e.hub_idx] = true; n_hub_pins++; }
        } else if (e.kind == EDGE_PAIR) {
            if (e.par1 >= 0 && !pinned_par[e.par1]) { pinned_par[e.par1] = true; n_par_pins++; }
            if (e.par2 >= 0 && !pinned_par[e.par2]) { pinned_par[e.par2] = true; n_par_pins++; }
        }
    };

    for (const auto &ch : choices) {
        bool high_value = (ch.best_e.kind == EDGE_ROOT || ch.best_e.kind == EDGE_ROOT_DIV ||
                           ch.savings >= 0.85 ||
                           (ch.best_e.kind == EDGE_SINGLE && ch.best_e.par1 >= 0 && pinned_par[ch.best_e.par1]));
        if (high_value && canFit(ch.best_e)) {
            commitEdge(ch.ti, ch.best_e);
        } else {
            // Find best alternative edge that fits current pin budget (reusing already-pinned parents/hubs or ROOT)
            TargetEdge fallback;
            fallback.kind = EDGE_ROOT;
            fallback.base_cost = D.root_cost[ch.ti];
            for (const auto &e : D.cand_edges[ch.ti]) {
                if (pure_hcub_mode && (e.kind == EDGE_SINGLE || e.kind == EDGE_PAIR)) continue;
                bool reuse_or_div = (e.kind == EDGE_ROOT || e.kind == EDGE_ROOT_DIV ||
                                     (e.kind == EDGE_SINGLE && e.par1 >= 0 && pinned_par[e.par1]) ||
                                     (D.root_cost[ch.ti] - e.base_cost >= 0.85));
                if (reuse_or_div && canFit(e) && e.base_cost < fallback.base_cost) {
                    fallback = e;
                }
            }
            commitEdge(ch.ti, fallback);
        }
    }

    // Compact active hubs and remap hub_idx
    int remap_hub[16];
    memset(remap_hub, -1, sizeof(remap_hub));
    for (int h = 0; h < (int)D.G_hubs.size(); h++) {
        if (pinned_hub[h] || (pure_hcub_mode && (int)F.hubs.size() < 4)) {
            remap_hub[h] = (int)F.hubs.size();
            F.hubs.push_back(D.G_hubs[h]);
        }
    }
    F.init_hub_uses.assign(F.hubs.size(), 0);
    for (int ti = 0; ti < NT; ti++) {
        auto &e = F.edge[ti];
        if (e.hub_idx >= 0) {
            e.hub_idx = remap_hub[e.hub_idx];
            if (e.hub_idx >= 0) F.init_hub_uses[e.hub_idx]++;
        }
        if (e.kind == EDGE_SINGLE && e.par1 >= 0) {
            F.init_child_cnt[e.par1]++;
            F.children[e.par1].push_back(ti);
        } else if (e.kind == EDGE_PAIR) {
            if (e.par1 >= 0) { F.init_child_cnt[e.par1]++; F.children[e.par1].push_back(ti); }
            if (e.par2 >= 0 && e.par2 != e.par1) { F.init_child_cnt[e.par2]++; F.children[e.par2].push_back(ti); }
        }
    }

    // 0d) Build essential synthesis goal set M_vals (<= 64)
    std::unordered_set<u64> seen_m;
    auto addM = [&](u64 v, double w, int8_t h_id = -1, int8_t t_id = -1) {
        if (v <= 1 || F.M_vals.size() >= 64) return;
        if (seen_m.insert(v).second) {
            F.M_vals.push_back({v, w, h_id, t_id});
        }
    };
    // 1. Active G_hubs (highest priority w = 2.5)
    for (int h = 0; h < (int)F.hubs.size(); h++) {
        addM(F.hubs[h], 2.5, (int8_t)h, -1);
    }
    // 2. Root targets (or T_r / g for ROOT_DIV), prioritizing parents with children
    for (int ti : F.topo_order) {
        const auto &e = F.edge[ti];
        double w = (F.init_child_cnt[ti] > 0) ? 1.65 : 1.0;
        if (e.kind == EDGE_ROOT) {
            addM(TARGETS[ti], w, -1, (int8_t)ti);
        } else if (e.kind == EDGE_ROOT_DIV) {
            addM(e.qp, w, -1, -1);
        } else if (F.init_child_cnt[ti] > 0) {
            // Non-root intermediate parent: still useful to encourage building early
            addM(TARGETS[ti], 1.2, -1, (int8_t)ti);
        }
    }
    // 3. Multi-occurrence or large (> 2^12) edge multipliers qp & un-hubbed shift factors d
    std::unordered_map<u64, int> qp_cnt;
    for (int ti = 0; ti < NT; ti++) {
        const auto &e = F.edge[ti];
        if (e.kind == EDGE_SINGLE) {
            if (e.qp > 1) qp_cnt[e.qp]++;
            if (e.d > 1 && e.hub_idx < 0) addM(e.d, 1.8, -1, -1);
        }
    }
    for (auto &[q, cnt] : qp_cnt) {
        if (cnt >= 2 || q > (1ULL << 12)) {
            addM(q, (cnt >= 2) ? 1.5 : 1.15, -1, -1);
        }
    }

    return F;
}

// =====================================================================
// Phase 1: Parent-Pinned n_live <= 48 BeamState & Helpers
// =====================================================================
struct BeamState {
    u64 R[NR];
    uint8_t evict_prio[NR]; // 0 = immediate reuse candidate, 1 = normal
    uint8_t pin_refcnt[NR]; // > 0 => NEVER overwrite or place in scratch!
    uint16_t last_write[NR];
    uint8_t n_live;
    uint8_t n_pinned;
    uint64_t U_mask;
    uint64_t M_mask;        // remaining goals in forest.M_vals
    int8_t target_reg[64];  // register holding pinned parent target ti, else -1
    int8_t hub_reg[16];     // register holding pinned hub h, else -1
    uint8_t child_rem[64];  // remaining unfinished children of target ti
    uint8_t hub_rem[16];    // remaining unfinished uses of hub h
    std::vector<Instr> prog;
    int stall;
    double best_rem_sum;
    double rank_score;
};

static inline void decrementPin(BeamState &S, int reg) {
    if (reg < 0 || reg >= NR) return;
    if (S.pin_refcnt[reg] > 0) {
        S.pin_refcnt[reg]--;
        if (S.pin_refcnt[reg] == 0) {
            if (S.n_pinned > 0) S.n_pinned--;
            if (S.n_live >= 38) S.evict_prio[reg] = 0;
        }
    }
}

// Mark target ti completed (release its parents/hub pin counts; optionally pin reg_written if ti has remaining children)
static void markTargetDone(BeamState &S, const SelectedForest &F, int ti, int reg_written, bool allow_pin_self) {
    if (!(S.U_mask & (1ULL << ti))) return;
    S.U_mask &= ~(1ULL << ti);

    // Release parent / hub pins that were waiting for ti
    const auto &e = F.edge[ti];
    if (e.kind == EDGE_ROOT_DIV) {
        if (e.hub_idx >= 0 && S.hub_rem[e.hub_idx] > 0) {
            S.hub_rem[e.hub_idx]--;
            if (S.hub_reg[e.hub_idx] >= 0) {
                decrementPin(S, S.hub_reg[e.hub_idx]);
                if (S.hub_rem[e.hub_idx] == 0) S.hub_reg[e.hub_idx] = -1;
            }
        }
    } else if (e.kind == EDGE_SINGLE) {
        if (e.par1 >= 0 && S.child_rem[e.par1] > 0) {
            S.child_rem[e.par1]--;
            if (S.target_reg[e.par1] >= 0) {
                decrementPin(S, S.target_reg[e.par1]);
                if (S.child_rem[e.par1] == 0) S.target_reg[e.par1] = -1;
            }
        }
        if (e.hub_idx >= 0 && S.hub_rem[e.hub_idx] > 0) {
            S.hub_rem[e.hub_idx]--;
            if (S.hub_reg[e.hub_idx] >= 0) {
                decrementPin(S, S.hub_reg[e.hub_idx]);
                if (S.hub_rem[e.hub_idx] == 0) S.hub_reg[e.hub_idx] = -1;
            }
        }
    } else if (e.kind == EDGE_PAIR) {
        if (e.par1 >= 0 && S.child_rem[e.par1] > 0) {
            S.child_rem[e.par1]--;
            if (S.target_reg[e.par1] >= 0) {
                decrementPin(S, S.target_reg[e.par1]);
                if (S.child_rem[e.par1] == 0) S.target_reg[e.par1] = -1;
            }
        }
        if (e.par2 >= 0 && e.par2 != e.par1 && S.child_rem[e.par2] > 0) {
            S.child_rem[e.par2]--;
            if (S.target_reg[e.par2] >= 0) {
                decrementPin(S, S.target_reg[e.par2]);
                if (S.child_rem[e.par2] == 0) S.target_reg[e.par2] = -1;
            }
        }
    }

    // Pin ti itself if it still has unfinished children and we are allowed to pin reg_written
    if (allow_pin_self && reg_written >= 0 && S.child_rem[ti] > 0 && S.target_reg[ti] < 0) {
        if (S.pin_refcnt[reg_written] > 0 || S.n_pinned < MAX_PIN_TOTAL) {
            if (S.pin_refcnt[reg_written] == 0) S.n_pinned++;
            S.pin_refcnt[reg_written] = (uint8_t)std::min(255, (int)S.pin_refcnt[reg_written] + (int)S.child_rem[ti]);
            S.target_reg[ti] = (int8_t)reg_written;
            S.evict_prio[reg_written] = 1;
        }
    }
}

// Helper: build R_MAP and P1_LIST/P1_MAP from state.R
static void buildP1(const u64 R[NR], std::vector<int> &live_regs, std::vector<P1Entry> &p1_list, u64 &max_p1) {
    R_MAP.clear();
    P1_MAP.clear();
    live_regs.clear();
    p1_list.clear();
    max_p1 = 0;
    for (int r = 0; r < NR; r++) {
        if (R[r] != 0) {
            if (R_MAP.insert(R[r], r)) {
                live_regs.push_back(r);
            }
        }
    }
    int nl = (int)live_regs.size();
    auto tryAdd = [&](char op, int ri, int rj) {
        if ((int)p1_list.size() >= 4000) return;
        u64 out = 0;
        if (!applyOp(op, R[ri], R[rj], out)) return;
        if (R_MAP.contains(out)) return;
        if (P1_MAP.insert(out, (int)p1_list.size())) {
            p1_list.push_back({out, (uint8_t)ri, (uint8_t)rj, op});
            if (out > max_p1) max_p1 = out;
        }
    };
    for (int a = 0; a < nl; a++) {
        int ri = live_regs[a];
        u64 va = R[ri];
        tryAdd('+', ri, ri);
        tryAdd('*', ri, ri);
        if (va > 1) tryAdd('/', ri, ri);
        for (int b = a + 1; b < nl; b++) {
            int rj = live_regs[b];
            u64 vb = R[rj];
            tryAdd('+', ri, rj);
            tryAdd('*', ri, rj);
            if (va > vb) {
                tryAdd('-', ri, rj);
                if (va % vb == 0) tryAdd('/', ri, rj);
            } else if (vb > va) {
                tryAdd('-', rj, ri);
                if (vb % va == 0) tryAdd('/', rj, ri);
            }
        }
    }
}

struct ScaleLadder {
    u64 vals[8];
    int n = 0;
    int pick_idx[64][3];
    int pick_n[64];

    void build(const u64 R[NR], const std::vector<int> &live_regs) {
        u64 tmp[NR];
        int m = 0;
        for (int r : live_regs) {
            if (R[r] > 1) tmp[m++] = R[r];
        }
        std::sort(tmp, tmp + m);
        n = 0;
        if (m <= 8) {
            for (int i = 0; i < m; i++) vals[n++] = tmp[i];
        } else {
            for (int k = 0; k < 8; k++) {
                int idx = (k * (m - 1)) / 7;
                if (n == 0 || tmp[idx] != vals[n - 1]) vals[n++] = tmp[idx];
            }
        }
        for (int b = 0; b < 64; b++) {
            pick_n[b] = 0;
            if (n == 0) continue;
            if (n <= 3) {
                for (int i = 0; i < n; i++) pick_idx[b][pick_n[b]++] = i;
                continue;
            }
            int half = std::max(1, b / 2);
            int best1 = 0, best2 = 0, best3 = 0;
            int d1 = 1000, d2 = 1000, d3 = 1000;
            for (int i = 0; i < n; i++) {
                int ub = 63 - __builtin_clzll(vals[i]);
                int dh = std::abs(ub - half);
                if (dh < d1) {
                    d2 = d1; best2 = best1;
                    d1 = dh; best1 = i;
                } else if (dh < d2) {
                    d2 = dh; best2 = i;
                }
                int db = std::abs(ub - b);
                if (db < d3) {
                    d3 = db; best3 = i;
                }
            }
            pick_idx[b][pick_n[b]++] = best1;
            if (best2 != best1) pick_idx[b][pick_n[b]++] = best2;
            if (best3 != best1 && best3 != best2) pick_idx[b][pick_n[b]++] = best3;
        }
    }

    inline double psiFromBits(double bits) const {
        if (bits <= 12.0) return 1.5 + 0.05 * bits;
        if (bits <= 22.0) return 2.1 + 0.13 * (bits - 12.0);
        return 3.4 + 0.26 * (bits - 22.0);
    }

    inline double psi(u64 z, u64 extra_u = 0) const {
        if (z == 0 || R_MAP.contains(z)) return 0.0;
        if (P1_MAP.contains(z)) return 1.0;
        double best_bits = log2Fast(z + 1);
        int b = 63 - __builtin_clzll(z);
        for (int k = 0; k < pick_n[b]; k++) {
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

static inline double evalDivisor(u64 t, u64 x, const ScaleLadder &lad, u64 &out_q, u64 &out_r, u64 extra_u = 0) {
    if (x <= 1) return 1e9;
    if (x > (t >> 1)) {
        u64 r = (x >= t) ? (x - t) : (t - x);
        if (r >= (t >> 1)) return 1e9;
        out_q = 1;
        out_r = r;
        if (r == 0) return 0.0;
        if (R_MAP.contains(r)) return 1.0;
        if (P1_MAP.contains(r)) return 2.0;
        return 2.5 + 0.22 * log2Fast(r + 1);
    }
    u64 q0 = t / x;
    u64 r0 = t - q0 * x;
    u64 q = q0;
    u64 r = r0;
    if (r0 > (x >> 1)) {
        u128 prod = (u128)(q0 + 1) * x;
        if (prod <= LIMIT) {
            q = q0 + 1;
            r = (u64)(prod - t);
        }
    }
    out_q = q;
    out_r = r;
    return 1.0 + (r > 0 ? 1.0 : 0.0) + lad.psi(q, extra_u) + lad.psi(r, extra_u);
}

static bool isUsefulForRemaining(u64 v, uint64_t U_mask) {
    if (v <= 16) return true;
    uint64_t m = U_mask;
    while (m) {
        int ti = __builtin_ctzll(m);
        m &= m - 1;
        u64 t = TARGETS[ti];
        if (v < t && t % v == 0) return true;
        u64 diff = (t > v) ? (t - v) : (v - t);
        if (diff <= (t >> 10)) return true;
    }
    return false;
}

// Pick unpinned destination register (NEVER overwrites pin_refcnt[r] > 0!)
static int chooseDestReg(const BeamState &S, bool &reused_evict0,
                         int avoid1 = -1, int avoid2 = -1, int avoid3 = -1) {
    reused_evict0 = false;
    auto forbidden = [&](int r) {
        return S.pin_refcnt[r] > 0 || r == avoid1 || r == avoid2 || r == avoid3;
    };
    if (S.n_live >= 40) {
        for (int r = 0; r < NR; r++) {
            if (S.R[r] != 0 && S.evict_prio[r] == 0 && !forbidden(r)) {
                reused_evict0 = true;
                return r;
            }
        }
    }
    for (int r = 0; r < NR; r++) {
        if (S.R[r] == 0 && !forbidden(r)) return r;
    }
    for (int r = 0; r < NR; r++) {
        if (S.evict_prio[r] == 0 && !forbidden(r)) {
            reused_evict0 = true;
            return r;
        }
    }

    int bucket_cnt[16];
    memset(bucket_cnt, 0, sizeof(bucket_cnt));
    for (int r = 0; r < NR; r++) {
        if (S.R[r] != 0) {
            int b = (S.R[r] <= 1) ? 0 : ((63 - __builtin_clzll(S.R[r])) >> 2);
            bucket_cnt[b]++;
        }
    }
    u64 min_u = ~0ULL;
    {
        uint64_t m = S.U_mask;
        while (m) {
            int ti = __builtin_ctzll(m);
            m &= m - 1;
            if (TARGETS[ti] < min_u) min_u = TARGETS[ti];
        }
    }
    int best_div_hits[NR];
    memset(best_div_hits, 0, sizeof(best_div_hits));
    {
        uint64_t m = S.U_mask;
        while (m) {
            int ti = __builtin_ctzll(m);
            m &= m - 1;
            u64 t = TARGETS[ti];
            int best_r = -1;
            double best_s = 1e18;
            for (int r = 0; r < NR; r++) {
                u64 x = S.R[r];
                if (x <= 1 || x > t) continue;
                u64 q = (t + (x >> 1)) / x;
                u64 rem = ((u128)q * x >= t) ? (u64)((u128)q * x - t) : (u64)(t - (u128)q * x);
                double sc = log2Fast(q + 1) + log2Fast(rem + 1);
                if (sc < best_s) {
                    best_s = sc;
                    best_r = r;
                }
            }
            if (best_r >= 0) best_div_hits[best_r]++;
        }
    }
    int best_evict = -1;
    double lowest_u = 1e18;
    for (int r = 0; r < NR; r++) {
        if (forbidden(r)) continue;
        u64 v = S.R[r];
        double u = 0.0;
        if (v == 1) u += 4.5;
        else if (v <= 16) u += 1.5;
        u += 5.0 * best_div_hits[r];
        int b = (v <= 1) ? 0 : ((63 - __builtin_clzll(v)) >> 2);
        if (bucket_cnt[b] == 1) u += 2.5;
        if (min_u != ~0ULL && v >= (min_u >> 1) && best_div_hits[r] == 0) {
            u -= 3.5;
        }
        u += 0.005 * S.last_write[r];
        if (u < lowest_u) {
            lowest_u = u;
            best_evict = r;
        }
    }
    if (best_evict < 0) {
        // Fallback: any unpinned register
        for (int r = 0; r < NR; r++) {
            if (S.pin_refcnt[r] == 0) return r;
        }
        return 0;
    }
    return best_evict;
}

static inline void emitInstr(BeamState &S, const SelectedForest &F,
                             char op, uint8_t i, uint8_t j, uint8_t d, u64 out,
                             bool allow_auto_pin = true) {
    bool was_empty = (S.R[d] == 0);
    S.prog.push_back({op, i, j, d});
    S.R[d] = out;
    if (was_empty) S.n_live++;
    S.last_write[d] = (uint16_t)S.prog.size();

    // Update M_mask
    uint64_t mm = S.M_mask;
    while (mm) {
        int mi = __builtin_ctzll(mm);
        mm &= mm - 1;
        if (F.M_vals[mi].val == out) S.M_mask &= ~(1ULL << mi);
    }

    // Pin hub if out matches an active unpinned hub
    if (allow_auto_pin) {
        for (int h = 0; h < (int)F.hubs.size(); h++) {
            if (F.hubs[h] == out && S.hub_rem[h] > 0 && S.hub_reg[h] < 0) {
                if (S.pin_refcnt[d] > 0 || S.n_pinned < MAX_PIN_TOTAL) {
                    if (S.pin_refcnt[d] == 0) S.n_pinned++;
                    S.pin_refcnt[d] = (uint8_t)std::min(255, (int)S.pin_refcnt[d] + (int)S.hub_rem[h]);
                    S.hub_reg[h] = (int8_t)d;
                }
            }
        }
    }

    bool hit_target = false;
    uint64_t m = S.U_mask;
    while (m) {
        int ti = __builtin_ctzll(m);
        m &= m - 1;
        if (TARGETS[ti] == out) {
            markTargetDone(S, F, ti, (int)d, allow_auto_pin);
            hit_target = true;
        }
    }
    if (S.pin_refcnt[d] > 0) {
        S.evict_prio[d] = 1;
    } else if (hit_target && S.n_live >= 40 && !isUsefulForRemaining(out, S.U_mask)) {
        S.evict_prio[d] = 0;
    } else {
        S.evict_prio[d] = 1;
    }
}

// Helper: emit |coeff| * R[src] for |coeff| in [1..6] into dst (0..3 ops, overflow already verified)
static uint8_t emitSmallMul(BeamState &S, const SelectedForest &F, uint8_t src, int abs_c, uint8_t dst,
                            bool allow_auto_pin) {
    u64 v = S.R[src];
    if (abs_c == 1) return src;
    if (abs_c == 2) {
        emitInstr(S, F, '+', src, src, dst, v * 2, allow_auto_pin);
        return dst;
    }
    if (abs_c == 3) {
        emitInstr(S, F, '+', src, src, dst, v * 2, allow_auto_pin);
        emitInstr(S, F, '+', dst, src, dst, v * 3, allow_auto_pin);
        return dst;
    }
    if (abs_c == 4) {
        emitInstr(S, F, '+', src, src, dst, v * 2, allow_auto_pin);
        emitInstr(S, F, '+', dst, dst, dst, v * 4, allow_auto_pin);
        return dst;
    }
    if (abs_c == 5) {
        emitInstr(S, F, '+', src, src, dst, v * 2, allow_auto_pin);
        emitInstr(S, F, '+', dst, dst, dst, v * 4, allow_auto_pin);
        emitInstr(S, F, '+', dst, src, dst, v * 5, allow_auto_pin);
        return dst;
    }
    // abs_c == 6
    emitInstr(S, F, '+', src, src, dst, v * 2, allow_auto_pin);
    emitInstr(S, F, '+', dst, src, dst, v * 3, allow_auto_pin);
    emitInstr(S, F, '+', dst, dst, dst, v * 6, allow_auto_pin);
    return dst;
}

// Try immediate cascading emission of ready arborescence children (1..5 ops)
static bool tryCascadeChildren(BeamState &S, const SelectedForest &F,
                               const std::vector<P1Entry> &p1_list, u64 max_p1) {
    auto findInRorP1 = [&](u64 val, int &out_reg, int &out_p1) -> bool {
        out_reg = -1;
        out_p1 = -1;
        if (R_MAP.find(val, out_reg)) return true;
        if (val <= max_p1 && P1_MAP.find(val, out_p1)) return true;
        return false;
    };

    for (int ti : F.topo_order) {
        if (!(S.U_mask & (1ULL << ti))) continue;
        const auto &e = F.edge[ti];
        u64 tj = TARGETS[ti];

        if (e.kind == EDGE_ROOT_DIV && e.hub_idx >= 0) {
            int r_g = -1;
            if (!R_MAP.find(e.d, r_g)) continue;
            int r_q = -1, p1_q = -1;
            if (!findInRorP1(e.qp, r_q, p1_q)) continue;
            bool reused = false;
            if (r_q < 0) {
                const P1Entry &pe = p1_list[p1_q];
                r_q = chooseDestReg(S, reused, r_g);
                emitInstr(S, F, pe.op, pe.i, pe.j, (uint8_t)r_q, pe.val);
            }
            if (!(S.U_mask & (1ULL << ti))) return true;
            int rd = chooseDestReg(S, reused, r_g, r_q);
            emitInstr(S, F, '*', (uint8_t)r_g, (uint8_t)r_q, (uint8_t)rd, tj);
            return true;
        }

        if (e.kind == EDGE_SINGLE && e.par1 >= 0) {
            int r_par = -1;
            if (!R_MAP.find(TARGETS[e.par1], r_par)) continue;
            int r_d = -1;
            if (e.d > 1) {
                if (!R_MAP.find(e.d, r_d)) continue;
            }
            // Check qp in {1} U R U P1
            int r_q = -1, p1_q = -1;
            if (e.qp > 1 && !findInRorP1(e.qp, r_q, p1_q)) continue;
            // Check rp in {0} U R U P1, or (e.d > 1 && |rp - d| in R U P1)
            int r_r = -1, p1_r = -1;
            bool rp_via_d = false;
            char rp_d_op = '-';
            int r_delta = -1, p1_delta = -1;
            if (e.rp > 0) {
                if (!findInRorP1(e.rp, r_r, p1_r)) {
                    if (e.d > 1) {
                        u64 diff = (e.rp > e.d) ? (e.rp - e.d) : (e.d - e.rp);
                        if (diff > 0 && findInRorP1(diff, r_delta, p1_delta)) {
                            rp_via_d = true;
                            rp_d_op = (e.rp > e.d) ? '+' : '-';
                        } else {
                            continue;
                        }
                    } else {
                        continue;
                    }
                }
            }

            // All operands ready! Emit safely without clobbering r_par, r_d, or intermediates.
            // Note: emit any P1 entries BEFORE mutating registers they read, so check source safety!
            // If we need both p1_q and p1_r (or p1_delta), compute them into distinct unpinned regs
            // avoiding sources of the second P1 entry.
            bool reused = false;
            int cur_reg = r_par;
            u64 cur_val = TARGETS[e.par1];

            // Pre-emit rp first if both qp and rp need P1 (or guard P1 sources)
            if (p1_q >= 0) {
                const P1Entry &pq = p1_list[p1_q];
                int av1 = r_par, av2 = r_d, av3 = -1;
                if (p1_r >= 0) { av2 = p1_list[p1_r].i; av3 = p1_list[p1_r].j; }
                else if (p1_delta >= 0) { av2 = p1_list[p1_delta].i; av3 = p1_list[p1_delta].j; }
                r_q = chooseDestReg(S, reused, av1, av2, av3);
                if (r_q == r_d || r_q == r_r || r_q == r_delta) {
                    // Safety fallback: re-verify
                    continue;
                }
                emitInstr(S, F, pq.op, pq.i, pq.j, (uint8_t)r_q, pq.val);
                if (S.R[r_par] != TARGETS[e.par1]) return true;
            }
            if (e.qp > 1) {
                u64 mul_val = e.qp * TARGETS[e.par1];
                int av1 = r_d;
                int av2 = (r_r >= 0) ? r_r : (p1_r >= 0 ? p1_list[p1_r].i : (p1_delta >= 0 ? p1_list[p1_delta].i : -1));
                int av3 = (r_delta >= 0) ? r_delta : (p1_r >= 0 ? p1_list[p1_r].j : (p1_delta >= 0 ? p1_list[p1_delta].j : -1));
                int r_m = chooseDestReg(S, reused, av1, av2, av3);
                if (r_m == r_d || r_m == av2 || r_m == av3) continue;
                emitInstr(S, F, '*', (uint8_t)r_q, (uint8_t)r_par, (uint8_t)r_m, mul_val);
                cur_reg = r_m;
                cur_val = mul_val;
            }
            if (e.rp > 0) {
                if (rp_via_d) {
                    if (r_delta < 0) {
                        const P1Entry &pd = p1_list[p1_delta];
                        // verify pd.i, pd.j still hold original values? Instead check R_MAP!
                        u64 dv = 0;
                        if (!applyOp(pd.op, S.R[pd.i], S.R[pd.j], dv) || dv != pd.val) return true;
                        r_delta = chooseDestReg(S, reused, cur_reg, r_d);
                        emitInstr(S, F, pd.op, pd.i, pd.j, (uint8_t)r_delta, pd.val);
                    }
                    r_r = chooseDestReg(S, reused, cur_reg, r_d);
                    u64 rv = 0;
                    if (!applyOp(rp_d_op, S.R[r_d], S.R[r_delta], rv) || rv != e.rp) return true;
                    emitInstr(S, F, rp_d_op, (uint8_t)r_d, (uint8_t)r_delta, (uint8_t)r_r, e.rp);
                } else if (r_r < 0) {
                    const P1Entry &pr = p1_list[p1_r];
                    u64 rv = 0;
                    if (!applyOp(pr.op, S.R[pr.i], S.R[pr.j], rv) || rv != pr.val) return true;
                    r_r = chooseDestReg(S, reused, cur_reg, r_d);
                    emitInstr(S, F, pr.op, pr.i, pr.j, (uint8_t)r_r, pr.val);
                }
                u64 next_val = 0;
                if (!applyOp(e.sign, cur_val, e.rp, next_val)) return true;
                int r_next = chooseDestReg(S, reused, r_d);
                emitInstr(S, F, e.sign, (uint8_t)cur_reg, (uint8_t)r_r, (uint8_t)r_next, next_val);
                cur_reg = r_next;
                cur_val = next_val;
            }
            if (e.d > 1) {
                if (S.R[r_d] != e.d) return true;
                u64 fin = 0;
                if (!applyOp('*', e.d, cur_val, fin) || fin != tj) return true;
                int r_fin = chooseDestReg(S, reused, r_d);
                emitInstr(S, F, '*', (uint8_t)r_d, (uint8_t)cur_reg, (uint8_t)r_fin, tj);
            }
            return true;
        }

        if (e.kind == EDGE_PAIR && e.par1 >= 0 && e.par2 >= 0) {
            int r_p1 = -1, r_p2 = -1;
            if (!R_MAP.find(TARGETS[e.par1], r_p1)) continue;
            if (!R_MAP.find(TARGETS[e.par2], r_p2)) continue;
            int r_r = -1, p1_r = -1;
            if (e.rp > 0 && !findInRorP1(e.rp, r_r, p1_r)) continue;

            bool reused = false;
            if (e.rp > 0 && r_r < 0) {
                const P1Entry &pr = p1_list[p1_r];
                r_r = chooseDestReg(S, reused, r_p1, r_p2);
                emitInstr(S, F, pr.op, pr.i, pr.j, (uint8_t)r_r, pr.val);
                if (S.R[r_p1] != TARGETS[e.par1] || S.R[r_p2] != TARGETS[e.par2]) return true;
            }
            int ra = r_p1;
            if (std::abs(e.ca) > 1) {
                int dst = chooseDestReg(S, reused, r_p1, r_p2, r_r);
                ra = emitSmallMul(S, F, (uint8_t)r_p1, std::abs(e.ca), (uint8_t)dst, true);
            }
            int rb = r_p2;
            if (std::abs(e.cb) > 1) {
                int dst = chooseDestReg(S, reused, ra, r_p2, r_r);
                rb = emitSmallMul(S, F, (uint8_t)r_p2, std::abs(e.cb), (uint8_t)dst, true);
            }
            u64 comb = 0;
            char cop = '+';
            int lhs = ra, rhs = rb;
            if (e.ca > 0 && e.cb > 0) { cop = '+'; }
            else if (e.ca > 0 && e.cb < 0) { cop = '-'; }
            else { cop = '-'; lhs = rb; rhs = ra; }
            if (!applyOp(cop, S.R[lhs], S.R[rhs], comb)) return true;
            int rc = chooseDestReg(S, reused, r_r);
            emitInstr(S, F, cop, (uint8_t)lhs, (uint8_t)rhs, (uint8_t)rc, comb);
            if (e.rp > 0) {
                u64 fin = 0;
                if (!applyOp(e.sign, comb, S.R[r_r], fin) || fin != tj) return true;
                int rf = chooseDestReg(S, reused);
                emitInstr(S, F, e.sign, (uint8_t)rc, (uint8_t)r_r, (uint8_t)rf, tj);
            }
            return true;
        }
    }
    return false;
}

// Complete any target already in R, 1-op in P1(R), or ready to cascade via arborescence edge
static void completeImmediate(BeamState &S, const SelectedForest &F) {
    // 1. Pin/clear any hub or target already present in R
    for (int r = 0; r < NR; r++) {
        if (S.R[r] == 0) continue;
        for (int h = 0; h < (int)F.hubs.size(); h++) {
            if (F.hubs[h] == S.R[r] && S.hub_rem[h] > 0 && S.hub_reg[h] < 0) {
                if (S.pin_refcnt[r] > 0 || S.n_pinned < MAX_PIN_TOTAL) {
                    if (S.pin_refcnt[r] == 0) S.n_pinned++;
                    S.pin_refcnt[r] = (uint8_t)std::min(255, (int)S.pin_refcnt[r] + (int)S.hub_rem[h]);
                    S.hub_reg[h] = (int8_t)r;
                }
            }
        }
        uint64_t m = S.U_mask;
        while (m) {
            int ti = __builtin_ctzll(m);
            m &= m - 1;
            if (TARGETS[ti] == S.R[r]) {
                markTargetDone(S, F, ti, r, true);
                if (S.pin_refcnt[r] == 0 && S.n_live >= 40 && !isUsefulForRemaining(S.R[r], S.U_mask)) {
                    S.evict_prio[r] = 0;
                }
            }
        }
        uint64_t mm = S.M_mask;
        while (mm) {
            int mi = __builtin_ctzll(mm);
            mm &= mm - 1;
            if (F.M_vals[mi].val == S.R[r]) S.M_mask &= ~(1ULL << mi);
        }
    }
    if (S.U_mask == 0) return;

    std::vector<int> live_regs;
    std::vector<P1Entry> p1_list;
    u64 max_p1 = 0;
    int guard = 0;
    while (S.U_mask != 0 && guard++ < 64) {
        buildP1(S.R, live_regs, p1_list, max_p1);
        // Priority 1: direct 1-op target hit in P1(R)
        int found_idx = -1;
        uint64_t m = S.U_mask;
        while (m) {
            int ti = __builtin_ctzll(m);
            m &= m - 1;
            int idx = -1;
            if (P1_MAP.find(TARGETS[ti], idx)) {
                found_idx = idx;
                break;
            }
        }
        if (found_idx >= 0) {
            const P1Entry &e = p1_list[found_idx];
            bool reused = false;
            int d = chooseDestReg(S, reused);
            emitInstr(S, F, e.op, e.i, e.j, (uint8_t)d, e.val);
            continue;
        }
        // Priority 2: ready arborescence child cascade
        if (tryCascadeChildren(S, F, p1_list, max_p1)) {
            continue;
        }
        break;
    }
}

// =====================================================================
// Phase 2: Topological-Order Arborescence Closer (Guaranteed n_live <= 48)
// =====================================================================
struct CNode {
    u64 val;
    uint8_t kind;     // 0 = base reg (a = reg idx), 1 = op(a, b)
    char op;
    int a, b;
    int ops;
    int regs_req;
};

struct CloserCtx {
    const u64 *R = nullptr;
    std::vector<int> base_regs;
    std::vector<uint8_t> scratch;
    std::vector<uint8_t> pin_slots; // extra unpinned slots reserved for newly built parents (disjoint from base_regs & scratch!)
    std::vector<P1Entry> p1_list;
    std::vector<std::pair<u64, int>> p1_sorted;
    std::vector<u64> p2_vals;
    u64 max_p1 = 0;
    u64 max_p2 = 0;
    std::vector<CNode> pool;
    ScaleLadder lad;

    static inline uint32_t packP2(int a_reg, int p1_idx, int op_code, int mode) {
        return ((uint32_t)a_reg) | ((uint32_t)p1_idx << 6) | ((uint32_t)op_code << 19) | ((uint32_t)mode << 21);
    }
    static inline char opFromCode(int c) {
        static constexpr char OPS[4] = {'+', '-', '*', '/'};
        return OPS[c & 3];
    }

    // Reserve MIN_SCRATCH (=5) scratch regs + extra_pin_slots (NEVER touching pin_refcnt[r] > 0!)
    void init(const BeamState &S, int extra_pin_slots = 0) {
        R = S.R;
        scratch.clear();
        pin_slots.clear();
        base_regs.clear();
        bool reserved[NR];
        memset(reserved, 0, sizeof(reserved));

        constexpr int MIN_SCRATCH = 5;
        int need_total = MIN_SCRATCH + std::max(0, extra_pin_slots);
        // Cap so we always keep at least 16 base_regs (and never touch pinned regs)
        int unpinned_cnt = 0;
        for (int r = 0; r < NR; r++) if (S.pin_refcnt[r] == 0) unpinned_cnt++;
        need_total = std::min(need_total, std::max(MIN_SCRATCH, unpinned_cnt - 4));

        std::vector<uint8_t> picked;
        picked.reserve(need_total);

        // 1. Empty slots first
        for (int r = 0; r < NR && (int)picked.size() < need_total; r++) {
            if (S.R[r] == 0 && S.pin_refcnt[r] == 0) {
                picked.push_back((uint8_t)r);
                reserved[r] = true;
            }
        }
        // 2. evict_prio == 0 unpinned slots next
        for (int r = 0; r < NR && (int)picked.size() < need_total; r++) {
            if (!reserved[r] && S.pin_refcnt[r] == 0 && S.evict_prio[r] == 0) {
                picked.push_back((uint8_t)r);
                reserved[r] = true;
            }
        }
        // 3. Lowest utility unpinned slots
        if ((int)picked.size() < need_total) {
            std::vector<std::pair<double, int>> cand;
            int bucket_cnt[16];
            memset(bucket_cnt, 0, sizeof(bucket_cnt));
            for (int r = 0; r < NR; r++) {
                if (!reserved[r] && S.R[r] != 0) {
                    int b = (S.R[r] <= 1) ? 0 : ((63 - __builtin_clzll(S.R[r])) >> 2);
                    bucket_cnt[b]++;
                }
            }
            for (int r = 0; r < NR; r++) {
                if (reserved[r] || S.R[r] == 0 || S.pin_refcnt[r] > 0) continue;
                u64 v = S.R[r];
                double u = 0.0;
                if (v == 1) u += 10.0;
                else if (v <= 16) u += 3.0;
                int b = (v <= 1) ? 0 : ((63 - __builtin_clzll(v)) >> 2);
                if (bucket_cnt[b] == 1) u += 4.0;
                u += 0.01 * S.last_write[r];
                cand.push_back({u, r});
            }
            std::sort(cand.begin(), cand.end());
            for (auto &[u, r] : cand) {
                if ((int)picked.size() >= need_total) break;
                picked.push_back((uint8_t)r);
                reserved[r] = true;
            }
        }

        // First MIN_SCRATCH go to scratch, remaining go to pin_slots
        for (size_t k = 0; k < picked.size(); k++) {
            if ((int)k < MIN_SCRATCH) scratch.push_back(picked[k]);
            else pin_slots.push_back(picked[k]);
        }

        // Build R_MAP and P1 over base_regs only (all pinned regs + remaining unreserved live regs)
        R_MAP.clear();
        P1_MAP.clear();
        p1_list.clear();
        max_p1 = 0;
        for (int r = 0; r < NR; r++) {
            if (!reserved[r] && S.R[r] != 0) {
                if (R_MAP.insert(S.R[r], r)) {
                    base_regs.push_back(r);
                }
            }
        }
        int nb = (int)base_regs.size();
        auto addP1 = [&](char op, int ri, int rj) {
            if ((int)p1_list.size() >= 4000) return;
            u64 out = 0;
            if (!applyOp(op, R[ri], R[rj], out)) return;
            if (R_MAP.contains(out)) return;
            if (P1_MAP.insert(out, (int)p1_list.size())) {
                p1_list.push_back({out, (uint8_t)ri, (uint8_t)rj, op});
                if (out > max_p1) max_p1 = out;
            }
        };
        for (int a = 0; a < nb; a++) {
            int ri = base_regs[a];
            u64 va = R[ri];
            addP1('+', ri, ri);
            addP1('*', ri, ri);
            if (va > 1) addP1('/', ri, ri);
            for (int b = a + 1; b < nb; b++) {
                int rj = base_regs[b];
                u64 vb = R[rj];
                addP1('+', ri, rj);
                addP1('*', ri, rj);
                if (va > vb) {
                    addP1('-', ri, rj);
                    if (va % vb == 0) addP1('/', ri, rj);
                } else if (vb > va) {
                    addP1('-', rj, ri);
                    if (vb % va == 0) addP1('/', rj, ri);
                }
            }
        }

        p1_sorted.resize(p1_list.size());
        for (size_t k = 0; k < p1_list.size(); k++) {
            p1_sorted[k] = {p1_list[k].val, (int)k};
        }
        std::sort(p1_sorted.begin(), p1_sorted.end());

        P2_MAP.clear();
        p2_vals.clear();
        p2_vals.reserve(500000);
        max_p2 = 0;
        int p2_cnt = 0;
        constexpr int P2_CAP = 850000;
        auto addP2 = [&](u64 out, uint32_t packed) {
            if (p2_cnt >= P2_CAP) return;
            if (R_MAP.contains(out) || P1_MAP.contains(out)) return;
            if (P2_MAP.insert(out, packed)) {
                p2_vals.push_back(out);
                p2_cnt++;
                if (out > max_p2) max_p2 = out;
            }
        };
        int np1 = (int)p1_list.size();
        for (int k = 0; k < np1 && p2_cnt < P2_CAP; k++) {
            u64 w = p1_list[k].val;
            u64 out;
            if (applyOp('+', w, w, out)) addP2(out, packP2(0, k, 0, 2));
            if (applyOp('*', w, w, out)) addP2(out, packP2(0, k, 2, 2));
            for (int a = 0; a < nb && p2_cnt < P2_CAP; a++) {
                int ra = base_regs[a];
                u64 va = R[ra];
                if (applyOp('+', va, w, out)) addP2(out, packP2(ra, k, 0, 0));
                if (applyOp('*', va, w, out)) addP2(out, packP2(ra, k, 2, 0));
                if (va > w) {
                    addP2(va - w, packP2(ra, k, 1, 0));
                    if (va % w == 0) addP2(va / w, packP2(ra, k, 3, 0));
                } else if (w > va) {
                    addP2(w - va, packP2(ra, k, 1, 1));
                    if (w % va == 0) addP2(w / va, packP2(ra, k, 3, 1));
                }
            }
        }
        std::sort(p2_vals.begin(), p2_vals.end());
        lad.build(R, base_regs);
    }

    int mkLeaf(int reg) {
        pool.push_back({R[reg], 0, 0, reg, -1, 0, 0});
        return (int)pool.size() - 1;
    }

    int mkOp(char op, int a, int b) {
        u64 out = 0;
        applyOp(op, pool[a].val, pool[b].val, out);
        if (a == b) {
            int ops = pool[a].ops + 1;
            int rr = std::max(1, pool[a].regs_req);
            pool.push_back({out, 1, op, a, b, ops, rr});
            return (int)pool.size() - 1;
        }
        int ops = pool[a].ops + pool[b].ops + 1;
        int ra = pool[a].regs_req, rb = pool[b].regs_req;
        int rr;
        if (ra == 0 && rb == 0) rr = 1;
        else if (ra == 0) rr = rb;
        else if (rb == 0) rr = ra;
        else rr = (ra == rb) ? (ra + 1) : std::max(ra, rb);
        pool.push_back({out, 1, op, a, b, ops, rr});
        return (int)pool.size() - 1;
    }

    int mkP1(int p1_idx) {
        const P1Entry &e = p1_list[p1_idx];
        return mkOp(e.op, mkLeaf(e.i), mkLeaf(e.j));
    }

    int mkP2(uint32_t packed) {
        int a_reg = (int)(packed & 63);
        int p1_idx = (int)((packed >> 6) & 8191);
        int op_code = (int)((packed >> 19) & 3);
        int mode = (int)((packed >> 21) & 3);
        char op = opFromCode(op_code);
        int n1 = mkP1(p1_idx);
        if (mode == 2) return mkOp(op, n1, n1);
        int la = mkLeaf(a_reg);
        return (mode == 0) ? mkOp(op, la, n1) : mkOp(op, n1, la);
    }

    int searchMITM(u64 t, int max_d, int max_regs, bool allow_p1_scan = true) {
        int r = -1;
        if (R_MAP.find(t, r)) return mkLeaf(r);
        if (max_d < 1 || max_regs < 1) return -1;
        int p1i = -1;
        if (P1_MAP.find(t, p1i)) return mkP1(p1i);
        if (max_d < 2) return -1;
        uint32_t p2p = 0;
        if (P2_MAP.find(t, p2p)) return mkP2(p2p);
        if (max_d < 3) return -1;

        Inv iv[6];
        for (int ra : base_regs) {
            int m = invs(t, R[ra], iv);
            for (int q = 0; q < m; q++) {
                if (iv[q].y > max_p2) continue;
                if (P2_MAP.find(iv[q].y, p2p)) {
                    int na = mkLeaf(ra);
                    int n2 = mkP2(p2p);
                    return iv[q].xFirst ? mkOp(iv[q].op, na, n2) : mkOp(iv[q].op, n2, na);
                }
            }
        }
        if (!allow_p1_scan || max_regs < 2) return -1;

        int np1 = (int)p1_list.size();
        for (int k = 0; k < np1; k++) {
            u64 w1 = p1_list[k].val;
            int m = invs(t, w1, iv);
            for (int q = 0; q < m; q++) {
                if (iv[q].y > max_p1) continue;
                int k2 = -1;
                if (P1_MAP.find(iv[q].y, k2)) {
                    int n1 = mkP1(k);
                    int n2 = mkP1(k2);
                    return iv[q].xFirst ? mkOp(iv[q].op, n1, n2) : mkOp(iv[q].op, n2, n1);
                }
            }
        }
        if (max_d < 4) return -1;

        for (int k = 0; k < np1; k++) {
            u64 w1 = p1_list[k].val;
            int m = invs(t, w1, iv);
            for (int q = 0; q < m; q++) {
                if (iv[q].y > max_p2) continue;
                if (P2_MAP.find(iv[q].y, p2p)) {
                    int n1 = mkP1(k);
                    int n2 = mkP2(p2p);
                    return iv[q].xFirst ? mkOp(iv[q].op, n1, n2) : mkOp(iv[q].op, n2, n1);
                }
            }
        }
        return -1;
    }

    inline double quickEst(u64 z) const {
        if (z == 0 || R_MAP.contains(z)) return 0.0;
        if (P1_MAP.contains(z)) return 1.0;
        if (P2_MAP.contains(z)) return 2.0;
        int b = 63 - __builtin_clzll(z);
        if (b <= 15) return 2.6;
        return 2.6 + 0.27 * (b - 15);
    }

    int searchStructuredFast(u64 t, int max_regs, int &best_ops) {
        int best_root = -1;
        if (max_regs < 2) return -1;
        int np1 = (int)p1_sorted.size();

        if (best_ops > 4) {
            for (int ra : base_regs) {
                u64 x = R[ra];
                if (x <= 1 || x > (t >> 1)) continue;
                for (int rb : base_regs) {
                    u64 r = R[rb];
                    if (t > r && (t - r) % x == 0) {
                        u64 q = (t - r) / x;
                        int p1i = -1;
                        uint32_t p2p = 0;
                        if (q <= max_p1 && P1_MAP.find(q, p1i) && 3 < best_ops) {
                            int nr = mkOp('+', mkOp('*', mkP1(p1i), mkLeaf(ra)), mkLeaf(rb));
                            if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                        } else if (q <= max_p2 && P2_MAP.find(q, p2p) && 4 < best_ops) {
                            int nr = mkOp('+', mkOp('*', mkP2(p2p), mkLeaf(ra)), mkLeaf(rb));
                            if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                        }
                    }
                    if ((u128)t + r <= LIMIT && (t + r) % x == 0) {
                        u64 q = (t + r) / x;
                        int p1i = -1;
                        uint32_t p2p = 0;
                        if (q <= max_p1 && P1_MAP.find(q, p1i) && 3 < best_ops) {
                            int nr = mkOp('-', mkOp('*', mkP1(p1i), mkLeaf(ra)), mkLeaf(rb));
                            if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                        } else if (q <= max_p2 && P2_MAP.find(q, p2p) && 4 < best_ops) {
                            int nr = mkOp('-', mkOp('*', mkP2(p2p), mkLeaf(ra)), mkLeaf(rb));
                            if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                        }
                    }
                }
                if (best_ops > 5) {
                    u64 rem = t % x;
                    for (int k = 0; k < np1; k++) {
                        u64 r = p1_list[k].val;
                        u64 rmod = r % x;
                        if (rmod == rem && t > r) {
                            u64 q = (t - r) / x;
                            int p1i = -1;
                            uint32_t p2p = 0;
                            if (q <= max_p1 && P1_MAP.find(q, p1i) && 4 < best_ops) {
                                int nr = mkOp('+', mkOp('*', mkP1(p1i), mkLeaf(ra)), mkP1(k));
                                if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                            } else if (q <= max_p2 && P2_MAP.find(q, p2p) && 5 < best_ops) {
                                int nr = mkOp('+', mkOp('*', mkP2(p2p), mkLeaf(ra)), mkP1(k));
                                if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                            }
                        }
                        if ((rmod + rem == x || (rmod == 0 && rem == 0)) && (u128)t + r <= LIMIT) {
                            u64 q = (t + r) / x;
                            int p1i = -1;
                            uint32_t p2p = 0;
                            if (q <= max_p1 && P1_MAP.find(q, p1i) && 4 < best_ops) {
                                int nr = mkOp('-', mkOp('*', mkP1(p1i), mkLeaf(ra)), mkP1(k));
                                if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                            } else if (q <= max_p2 && P2_MAP.find(q, p2p) && 5 < best_ops) {
                                int nr = mkOp('-', mkOp('*', mkP2(p2p), mkLeaf(ra)), mkP1(k));
                                if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                            }
                        }
                    }
                }
            }
        }

        if (best_ops > 5 && np1 > 0) {
            for (int k = 0; k < np1; k++) {
                u64 x = p1_list[k].val;
                if (x <= 1 || x > (t >> 1)) continue;
                u64 rem = t % x;
                for (int rb : base_regs) {
                    u64 b = R[rb];
                    u64 bmod = b % x;
                    if (bmod == rem && t > b) {
                        u64 q = (t - b) / x;
                        uint32_t p2p = 0;
                        if (q <= max_p2 && P2_MAP.find(q, p2p)) {
                            int nr = mkOp('+', mkOp('*', mkP2(p2p), mkP1(k)), mkLeaf(rb));
                            if (pool[nr].regs_req <= max_regs && pool[nr].ops < best_ops) {
                                best_ops = pool[nr].ops; best_root = nr;
                            }
                        }
                    }
                    if ((bmod + rem == x || (bmod == 0 && rem == 0)) && (u128)t + b <= LIMIT) {
                        u64 q = (t + b) / x;
                        uint32_t p2p = 0;
                        if (q <= max_p2 && P2_MAP.find(q, p2p)) {
                            int nr = mkOp('-', mkOp('*', mkP2(p2p), mkP1(k)), mkLeaf(rb));
                            if (pool[nr].regs_req <= max_regs && pool[nr].ops < best_ops) {
                                best_ops = pool[nr].ops; best_root = nr;
                            }
                        }
                    }
                }
                if (best_ops <= 5) break;
            }
        }

        if (best_ops > 4 && np1 > 0) {
            for (int i = 0; i < np1; i++) {
                u64 vx = p1_sorted[i].first;
                if (vx <= 1 || vx > t) break;
                u64 q_want = t / vx;
                auto it = std::lower_bound(p1_sorted.begin() + i, p1_sorted.end(), std::make_pair(q_want, -1));
                int pos = (int)(it - p1_sorted.begin());
                int lo = std::max(i, pos - 32);
                int hi = std::min(np1 - 1, pos + 32);
                for (int j = lo; j <= hi; j++) {
                    u64 vy = p1_sorted[j].first;
                    u128 prod = (u128)vx * vy;
                    if (prod > LIMIT) continue;
                    u64 p = (u64)prod;
                    if (p == t) {
                        if (3 < best_ops) {
                            int nr = mkOp('*', mkP1(p1_sorted[i].second), mkP1(p1_sorted[j].second));
                            if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                        }
                        continue;
                    }
                    u64 r = (p > t) ? (p - t) : (t - p);
                    char sign = (p > t) ? '-' : '+';
                    int reg_r = -1, p1_r = -1;
                    uint32_t p2_r = 0;
                    if (R_MAP.find(r, reg_r) && 4 < best_ops) {
                        int nr = mkOp(sign, mkOp('*', mkP1(p1_sorted[i].second), mkP1(p1_sorted[j].second)), mkLeaf(reg_r));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    } else if (best_ops > 5 && r <= max_p1 && P1_MAP.find(r, p1_r)) {
                        int nr = mkOp(sign, mkOp('*', mkP1(p1_sorted[i].second), mkP1(p1_sorted[j].second)), mkP1(p1_r));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    } else if (best_ops > 6 && r <= max_p2 && P2_MAP.find(r, p2_r)) {
                        int nr = mkOp(sign, mkOp('*', mkP1(p1_sorted[i].second), mkP1(p1_sorted[j].second)), mkP2(p2_r));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    }
                }
            }
        }

        int np2 = (int)p2_vals.size();
        if (best_ops > 4 && np2 > 0) {
            Inv iv[6];
            for (int ra : base_regs) {
                u64 vx = R[ra];
                if (vx <= 1 || vx > t) continue;
                u64 q_want = t / vx;
                auto it = std::lower_bound(p2_vals.begin(), p2_vals.end(), q_want);
                int pos = (int)(it - p2_vals.begin());
                int lo = std::max(0, pos - 1200);
                int hi = std::min(np2 - 1, pos + 1200);
                for (int j = lo; j <= hi; j++) {
                    u64 vq = p2_vals[j];
                    u128 prod = (u128)vx * vq;
                    if (prod > LIMIT) break;
                    u64 p = (u64)prod;
                    if (p == t) {
                        if (3 < best_ops) {
                            uint32_t p2q = 0; P2_MAP.find(vq, p2q);
                            int nr = mkOp('*', mkP2(p2q), mkLeaf(ra));
                            if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                        }
                        continue;
                    }
                    u64 r = (p > t) ? (p - t) : (t - p);
                    char sign = (p > t) ? '-' : '+';
                    int reg_r = -1, p1_r = -1;
                    uint32_t p2_r = 0;
                    if (R_MAP.find(r, reg_r) && 4 < best_ops) {
                        uint32_t p2q = 0; P2_MAP.find(vq, p2q);
                        int nr = mkOp(sign, mkOp('*', mkP2(p2q), mkLeaf(ra)), mkLeaf(reg_r));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    } else if (best_ops > 5 && r <= max_p1 && P1_MAP.find(r, p1_r)) {
                        uint32_t p2q = 0; P2_MAP.find(vq, p2q);
                        int nr = mkOp(sign, mkOp('*', mkP2(p2q), mkLeaf(ra)), mkP1(p1_r));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    } else if (best_ops > 6 && r <= max_p2 && P2_MAP.find(r, p2_r)) {
                        uint32_t p2q = 0; P2_MAP.find(vq, p2q);
                        int nr = mkOp(sign, mkOp('*', mkP2(p2q), mkLeaf(ra)), mkP2(p2_r));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    } else if (best_ops > 7 && std::abs(j - pos) <= 10) {
                        bool found3 = false;
                        for (int rb : base_regs) {
                            int m = invs(r, R[rb], iv);
                            for (int q = 0; q < m; q++) {
                                if (iv[q].y > max_p2) continue;
                                if (P2_MAP.find(iv[q].y, p2_r)) {
                                    uint32_t p2q = 0; P2_MAP.find(vq, p2q);
                                    int nm = mkOp('*', mkP2(p2q), mkLeaf(ra));
                                    int nd3 = iv[q].xFirst ? mkOp(iv[q].op, mkLeaf(rb), mkP2(p2_r))
                                                           : mkOp(iv[q].op, mkP2(p2_r), mkLeaf(rb));
                                    int nr = mkOp(sign, nm, nd3);
                                    if (pool[nr].regs_req <= max_regs && pool[nr].ops < best_ops) {
                                        best_ops = pool[nr].ops; best_root = nr;
                                    }
                                    found3 = true; break;
                                }
                            }
                            if (found3) break;
                        }
                    }
                }
            }
        }

        if (best_ops > 5 && np1 > 0 && np2 > 0) {
            for (int i = 0; i < np1; i++) {
                u64 vx = p1_sorted[i].first;
                if (vx <= 1 || vx > t) break;
                u64 q_want = t / vx;
                auto it = std::lower_bound(p2_vals.begin(), p2_vals.end(), q_want);
                int pos = (int)(it - p2_vals.begin());
                int win = (best_ops <= 6) ? 16 : 48;
                int lo = std::max(0, pos - win);
                int hi = std::min(np2 - 1, pos + win);
                for (int j = lo; j <= hi; j++) {
                    u64 vq = p2_vals[j];
                    u128 prod = (u128)vx * vq;
                    if (prod > LIMIT) break;
                    u64 p = (u64)prod;
                    if (p == t) {
                        if (4 < best_ops) {
                            uint32_t p2q = 0; P2_MAP.find(vq, p2q);
                            int nr = mkOp('*', mkP2(p2q), mkP1(p1_sorted[i].second));
                            if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                        }
                        continue;
                    }
                    u64 r = (p > t) ? (p - t) : (t - p);
                    char sign = (p > t) ? '-' : '+';
                    int reg_r = -1, p1_r = -1;
                    uint32_t p2_r = 0;
                    if (R_MAP.find(r, reg_r) && 5 < best_ops) {
                        uint32_t p2q = 0; P2_MAP.find(vq, p2q);
                        int nr = mkOp(sign, mkOp('*', mkP2(p2q), mkP1(p1_sorted[i].second)), mkLeaf(reg_r));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    } else if (best_ops > 6 && r <= max_p1 && P1_MAP.find(r, p1_r)) {
                        uint32_t p2q = 0; P2_MAP.find(vq, p2q);
                        int nr = mkOp(sign, mkOp('*', mkP2(p2q), mkP1(p1_sorted[i].second)), mkP1(p1_r));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    } else if (best_ops > 7 && r <= max_p2 && P2_MAP.find(r, p2_r)) {
                        uint32_t p2q = 0; P2_MAP.find(vq, p2q);
                        int nr = mkOp(sign, mkOp('*', mkP2(p2q), mkP1(p1_sorted[i].second)), mkP2(p2_r));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    }
                }
                if (best_ops <= 5) break;
            }
        }

        if (best_ops > 5 && np2 > 0) {
            int i = 0, j = np2 - 1;
            while (i <= j) {
                u64 vi = p2_vals[i], vj = p2_vals[j];
                u128 prod = (u128)vi * vj;
                if (prod > LIMIT) { j--; continue; }
                u64 p = (u64)prod;
                if (p == t) {
                    if (5 < best_ops) {
                        uint32_t p2i = 0, p2j = 0;
                        P2_MAP.find(vi, p2i); P2_MAP.find(vj, p2j);
                        int nr = mkOp('*', mkP2(p2i), mkP2(p2j));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    }
                    break;
                }
                u64 r = (p > t) ? (p - t) : (t - p);
                char sign = (p > t) ? '-' : '+';
                int reg_r = -1, p1_r = -1;
                uint32_t p2_r = 0;
                if (best_ops > 6 && R_MAP.find(r, reg_r)) {
                    uint32_t p2i = 0, p2j = 0;
                    P2_MAP.find(vi, p2i); P2_MAP.find(vj, p2j);
                    int nr = mkOp(sign, mkOp('*', mkP2(p2i), mkP2(p2j)), mkLeaf(reg_r));
                    if (pool[nr].regs_req <= max_regs && pool[nr].ops < best_ops) {
                        best_ops = pool[nr].ops; best_root = nr;
                    }
                } else if (best_ops > 7 && r <= max_p1 && P1_MAP.find(r, p1_r)) {
                    uint32_t p2i = 0, p2j = 0;
                    P2_MAP.find(vi, p2i); P2_MAP.find(vj, p2j);
                    int nr = mkOp(sign, mkOp('*', mkP2(p2i), mkP2(p2j)), mkP1(p1_r));
                    if (pool[nr].regs_req <= max_regs && pool[nr].ops < best_ops) {
                        best_ops = pool[nr].ops; best_root = nr;
                    }
                } else if (best_ops > 8 && r <= max_p2 && P2_MAP.find(r, p2_r)) {
                    uint32_t p2i = 0, p2j = 0;
                    P2_MAP.find(vi, p2i); P2_MAP.find(vj, p2j);
                    int nr = mkOp(sign, mkOp('*', mkP2(p2i), mkP2(p2j)), mkP2(p2_r));
                    if (pool[nr].regs_req <= max_regs && pool[nr].ops < best_ops) {
                        best_ops = pool[nr].ops; best_root = nr;
                    }
                }
                if (p < t) i++; else j--;
            }
        }
        return best_root;
    }

    int buildPlan(u64 t, int depth, int max_regs, int op_bound = 1 << 28) {
        int mitm_d = (depth == 0) ? 4 : 3;
        bool scan_p1 = (depth == 0) || (depth == 1 && t <= (max_p1 << 1));
        int direct = searchMITM(t, mitm_d, max_regs, scan_p1);
        if (direct >= 0) return (pool[direct].ops < op_bound) ? direct : -1;
        if (depth >= 4 || max_regs < 2 || op_bound <= 4) return -1;

        int best_root = -1;
        int best_ops = op_bound;
        if (depth == 0) {
            int fast_r = searchStructuredFast(t, max_regs, best_ops);
            if (fast_r >= 0) best_root = fast_r;
            if (best_ops <= 7) return best_root;
        }

        struct Split {
            double est;
            int x_kind;
            int x_id;
            u64 q, r;
            char sign;
        };
        std::vector<Split> mul_splits, add_splits;
        mul_splits.reserve(256);
        add_splits.reserve(64);

        auto considerX = [&](u64 x, int x_kind, int x_id, double x_cost) {
            if (x <= 1) return;
            if (x > t) {
                u64 r = x - t;
                if (r < (t >> 1)) {
                    add_splits.push_back({x_cost + 1.0 + quickEst(r), x_kind, x_id, 1, r, '-'});
                }
                return;
            }
            u64 q0 = t / x;
            u64 r0 = t - q0 * x;
            if (q0 == 1) {
                if (r0 < (t >> 1)) {
                    add_splits.push_back({x_cost + (r0 > 0 ? 1.0 + quickEst(r0) : 0.0), x_kind, x_id, 1, r0, '+'});
                }
            } else if (q0 >= 2) {
                mul_splits.push_back({x_cost + 1.0 + quickEst(q0) + (r0 > 0 ? 1.0 + quickEst(r0) : 0.0),
                                      x_kind, x_id, q0, r0, '+'});
            }
            if (r0 > 0) {
                u128 up = (u128)(q0 + 1) * x;
                if (up <= LIMIT) {
                    u64 q1 = q0 + 1;
                    u64 r1 = (u64)(up - t);
                    if (q1 == 1) {
                        if (r1 < (t >> 1)) {
                            add_splits.push_back({x_cost + 1.0 + quickEst(r1), x_kind, x_id, 1, r1, '-'});
                        }
                    } else {
                        mul_splits.push_back({x_cost + 1.0 + quickEst(q1) + 1.0 + quickEst(r1),
                                              x_kind, x_id, q1, r1, '-'});
                    }
                }
            }
        };

        for (int ra : base_regs) considerX(R[ra], 0, ra, 0.0);
        int np1 = (int)p1_list.size();
        for (int k = 0; k < np1; k++) considerX(p1_list[k].val, 1, k, 1.0);

        int km = (depth == 0) ? 14 : (depth == 1 ? 5 : (depth == 2 ? 2 : 1));
        int ka = (depth == 0) ? 4 : (depth == 1 ? 2 : 1);
        km = std::min(km, (int)mul_splits.size());
        ka = std::min(ka, (int)add_splits.size());
        if (km > 0) {
            std::partial_sort(mul_splits.begin(), mul_splits.begin() + km, mul_splits.end(),
                              [](const Split &a, const Split &b) { return a.est < b.est; });
        }
        if (ka > 0) {
            std::partial_sort(add_splits.begin(), add_splits.begin() + ka, add_splits.end(),
                              [](const Split &a, const Split &b) { return a.est < b.est; });
        }
        std::vector<Split> cand;
        cand.reserve(km + ka);
        for (int i = 0; i < km; i++) cand.push_back(mul_splits[i]);
        for (int i = 0; i < ka; i++) cand.push_back(add_splits[i]);
        std::sort(cand.begin(), cand.end(), [](const Split &a, const Split &b) { return a.est < b.est; });

        for (const Split &sp : cand) {
            if (sp.est > best_ops + 1.5) continue;
            size_t snap = pool.size();
            int nx = (sp.x_kind == 0) ? mkLeaf(sp.x_id) : mkP1(sp.x_id);
            int nm = nx;
            if (sp.q > 1) {
                int q_bound = best_ops - pool[nx].ops - 1 - (sp.r > 0 ? 1 : 0);
                if (q_bound <= 0) { pool.resize(snap); continue; }
                int nq = buildPlan(sp.q, depth + 1, max_regs, q_bound);
                if (nq < 0) { pool.resize(snap); continue; }
                nm = mkOp('*', nq, nx);
                if (pool[nm].regs_req > max_regs || pool[nm].ops >= best_ops) { pool.resize(snap); continue; }
            }
            int root = nm;
            if (sp.r > 0) {
                int r_bound = best_ops - pool[nm].ops - 1;
                if (r_bound <= 0) { pool.resize(snap); continue; }
                int nr = buildPlan(sp.r, depth + 1, max_regs - 1, r_bound);
                if (nr < 0) { pool.resize(snap); continue; }
                root = mkOp(sp.sign, nm, nr);
                if (pool[root].regs_req > max_regs) { pool.resize(snap); continue; }
            }
            if (pool[root].ops < best_ops) {
                best_ops = pool[root].ops;
                best_root = root;
            } else {
                pool.resize(snap);
            }
        }
        return best_root;
    }

    uint8_t emitTree(int nid, int s_off, BeamState &S, const SelectedForest &F,
                     int root_dest = -1, bool allow_auto_pin = false) {
        const CNode &nd = pool[nid];
        if (nd.kind == 0) return (uint8_t)nd.a;
        const CNode &ca = pool[nd.a];
        const CNode &cb = pool[nd.b];
        uint8_t dest = (root_dest >= 0) ? (uint8_t)root_dest : scratch[s_off];
        if (nd.a == nd.b) {
            uint8_t ra = emitTree(nd.a, s_off, S, F, -1, allow_auto_pin);
            uint8_t d = (root_dest >= 0) ? (uint8_t)root_dest : ((ca.kind == 0) ? dest : ra);
            emitInstr(S, F, nd.op, ra, ra, d, nd.val, allow_auto_pin);
            return d;
        }
        if (ca.kind == 0 && cb.kind == 0) {
            emitInstr(S, F, nd.op, (uint8_t)ca.a, (uint8_t)cb.a, dest, nd.val, allow_auto_pin);
            return dest;
        }
        if (ca.kind == 0) {
            uint8_t rb = emitTree(nd.b, s_off, S, F, -1, allow_auto_pin);
            uint8_t d = (root_dest >= 0) ? (uint8_t)root_dest : rb;
            emitInstr(S, F, nd.op, (uint8_t)ca.a, rb, d, nd.val, allow_auto_pin);
            return d;
        }
        if (cb.kind == 0) {
            uint8_t ra = emitTree(nd.a, s_off, S, F, -1, allow_auto_pin);
            uint8_t d = (root_dest >= 0) ? (uint8_t)root_dest : ra;
            emitInstr(S, F, nd.op, ra, (uint8_t)cb.a, d, nd.val, allow_auto_pin);
            return d;
        }
        if (ca.regs_req >= cb.regs_req) {
            uint8_t ra = emitTree(nd.a, s_off, S, F, -1, allow_auto_pin);
            uint8_t rb = emitTree(nd.b, s_off + 1, S, F, -1, allow_auto_pin);
            uint8_t d = (root_dest >= 0) ? (uint8_t)root_dest : ra;
            emitInstr(S, F, nd.op, ra, rb, d, nd.val, allow_auto_pin);
            return d;
        } else {
            uint8_t rb = emitTree(nd.b, s_off, S, F, -1, allow_auto_pin);
            uint8_t ra = emitTree(nd.a, s_off + 1, S, F, -1, allow_auto_pin);
            uint8_t d = (root_dest >= 0) ? (uint8_t)root_dest : rb;
            emitInstr(S, F, nd.op, ra, rb, d, nd.val, allow_auto_pin);
            return d;
        }
    }

    uint8_t emitBinaryFallback(u64 t, BeamState &S, const SelectedForest &F, int root_dest = -1) {
        uint8_t s0 = (root_dest >= 0) ? (uint8_t)root_dest : scratch[0];
        uint8_t s1 = scratch[1];
        int src = base_regs.empty() ? 0 : base_regs[0];
        int one_reg = -1;
        for (int r : base_regs) {
            if (S.R[r] == 1) { one_reg = r; break; }
        }
        if (one_reg < 0) {
            emitInstr(S, F, '/', (uint8_t)src, (uint8_t)src, s1, 1, false);
            one_reg = s1;
        }
        if (t == 1) {
            if (root_dest >= 0 && one_reg != root_dest) {
                emitInstr(S, F, '/', (uint8_t)one_reg, (uint8_t)one_reg, (uint8_t)root_dest, 1, false);
                return (uint8_t)root_dest;
            }
            return (uint8_t)one_reg;
        }
        emitInstr(S, F, '/', (uint8_t)one_reg, (uint8_t)one_reg, s0, 1, false);
        int hb = 63 - __builtin_clzll(t);
        u64 acc = 1;
        for (int b = hb - 1; b >= 0; b--) {
            acc = acc + acc;
            emitInstr(S, F, '+', s0, s0, s0, acc, false);
            if ((t >> b) & 1ULL) {
                acc = acc + 1;
                emitInstr(S, F, '+', s0, (uint8_t)one_reg, s0, acc, false);
            }
        }
        return s0;
    }

    // Close the single cheapest remaining root/parent/target into S (used on stall)
    bool closeCheapestTarget(BeamState &S, const SelectedForest &F) {
        if (S.U_mask == 0) return false;
        init(S, 1);
        int dest_slot = pin_slots.empty() ? -1 : (int)pin_slots[0];
        int max_regs = (int)scratch.size();

        int best_ti = -1;
        int best_ops = 1 << 29;
        std::vector<CNode> best_pool;
        int best_root = -1;

        uint64_t m = S.U_mask;
        while (m) {
            int ti = __builtin_ctzll(m);
            m &= m - 1;
            pool.clear();
            int root = buildPlan(TARGETS[ti], 0, max_regs);
            if (root >= 0) {
                // Slightly prefer parent targets so their children unlock!
                int eff_ops = pool[root].ops - (S.child_rem[ti] > 0 ? 1 : 0);
                if (eff_ops < best_ops) {
                    best_ops = eff_ops;
                    best_ti = ti;
                    best_root = root;
                    best_pool = pool;
                }
            }
        }
        if (best_ti >= 0) {
            pool.swap(best_pool);
            int d = (S.child_rem[best_ti] > 0 && dest_slot >= 0) ? dest_slot : -1;
            uint8_t r_out = emitTree(best_root, 0, S, F, d, false);
            if (S.child_rem[best_ti] > 0 && d >= 0 && r_out == (uint8_t)d && S.target_reg[best_ti] < 0) {
                if (S.pin_refcnt[d] == 0 && S.n_pinned < MAX_PIN_TOTAL) {
                    S.n_pinned++;
                    S.pin_refcnt[d] = S.child_rem[best_ti];
                    S.target_reg[best_ti] = (int8_t)d;
                    S.evict_prio[d] = 1;
                }
            }
            return true;
        }
        u64 best_t = ~0ULL;
        m = S.U_mask;
        while (m) {
            int ti = __builtin_ctzll(m);
            m &= m - 1;
            if (TARGETS[ti] < best_t) best_t = TARGETS[ti];
        }
        emitBinaryFallback(best_t, S, F);
        return true;
    }

    // Topological-Order Arborescence Closer (zero clobbering, 100% n_live <= 48)
    void closeAllArborescence(BeamState &S, const SelectedForest &F) {
        if (S.U_mask == 0) return;

        // Wave 1: Close unbuilt active hubs AND high-value root/parent targets first so they ENTER base_regs & P1/P2!
        {
            std::vector<int> need_hubs;
            for (int h = 0; h < (int)F.hubs.size(); h++) {
                if (S.hub_reg[h] >= 0 || S.hub_rem[h] == 0) continue;
                bool has_shift_use = false;
                for (int ti = 0; ti < NT; ti++) {
                    if ((S.U_mask & (1ULL << ti)) && F.edge[ti].kind == EDGE_SINGLE && F.edge[ti].hub_idx == h) {
                        has_shift_use = true;
                        break;
                    }
                }
                if (S.hub_rem[h] >= 2 || has_shift_use) need_hubs.push_back(h);
            }
            // High-value unbuilt parents (topological order, capped at <= 5): fanout >= 2 or shift-gcd parent
            std::vector<int> need_parents;
            for (int ti : F.topo_order) {
                if (!(S.U_mask & (1ULL << ti))) continue;
                if (S.child_rem[ti] == 0 || S.target_reg[ti] >= 0) continue;
                bool is_shift_par = false;
                for (int ci : F.children[ti]) {
                    if ((S.U_mask & (1ULL << ci)) && F.edge[ci].kind == EDGE_SINGLE && F.edge[ci].d > 1) {
                        is_shift_par = true;
                        break;
                    }
                }
                if (S.child_rem[ti] >= 2 || is_shift_par) {
                    need_parents.push_back(ti);
                    if ((int)need_parents.size() >= 5) break;
                }
            }

            int wave1_slots = (int)need_hubs.size() + (int)need_parents.size();
            if (wave1_slots > 0) {
                init(S, std::min(8, wave1_slots));
                int max_regs = (int)scratch.size();
                size_t p_idx = 0;
                for (int h : need_hubs) {
                    if (p_idx >= pin_slots.size() || S.n_pinned >= MAX_PIN_TOTAL) break;
                    int existing = -1;
                    if (R_MAP.find(F.hubs[h], existing)) {
                        if (S.pin_refcnt[existing] == 0) S.n_pinned++;
                        S.pin_refcnt[existing] = (uint8_t)std::min(255, (int)S.pin_refcnt[existing] + (int)S.hub_rem[h]);
                        S.hub_reg[h] = (int8_t)existing;
                        continue;
                    }
                    pool.clear();
                    int root = buildPlan(F.hubs[h], 0, max_regs);
                    if (root >= 0 && pool[root].ops <= 5) {
                        uint8_t d = pin_slots[p_idx++];
                        uint8_t r_out = emitTree(root, 0, S, F, (int)d, false);
                        if (r_out == d) {
                            S.n_pinned++;
                            S.pin_refcnt[d] = S.hub_rem[h];
                            S.hub_reg[h] = (int8_t)d;
                            S.evict_prio[d] = 1;
                        }
                    }
                }
                for (int ti : need_parents) {
                    if (!(S.U_mask & (1ULL << ti))) continue;
                    if (p_idx >= pin_slots.size() || S.n_pinned >= MAX_PIN_TOTAL) break;
                    u64 t = TARGETS[ti];
                    pool.clear();
                    int root = buildPlan(t, 0, max_regs);
                    if (root >= 0) {
                        uint8_t d = pin_slots[p_idx++];
                        uint8_t r_out = emitTree(root, 0, S, F, (int)d, false);
                        if (r_out == d && S.child_rem[ti] > 0 && S.target_reg[ti] < 0) {
                            S.n_pinned++;
                            S.pin_refcnt[d] = S.child_rem[ti];
                            S.target_reg[ti] = (int8_t)d;
                            S.evict_prio[d] = 1;
                        }
                    }
                }
            }
        }
        if (S.U_mask == 0) return;

        // Step 2: Simulate exact max concurrent future parent pin slots needed during topological sweep
        int max_future_pins = 0;
        {
            uint8_t sim_rem[64];
            memcpy(sim_rem, S.child_rem, sizeof(sim_rem));
            int cur_pins = 0;
            bool sim_pinned[64];
            memset(sim_pinned, 0, sizeof(sim_pinned));
            for (int ti : F.topo_order) {
                if (!(S.U_mask & (1ULL << ti))) continue;
                const auto &e = F.edge[ti];
                if (e.kind == EDGE_SINGLE && e.par1 >= 0 && sim_rem[e.par1] > 0) {
                    sim_rem[e.par1]--;
                    if (sim_rem[e.par1] == 0 && sim_pinned[e.par1]) { sim_pinned[e.par1] = false; cur_pins--; }
                } else if (e.kind == EDGE_PAIR) {
                    if (e.par1 >= 0 && sim_rem[e.par1] > 0) {
                        sim_rem[e.par1]--;
                        if (sim_rem[e.par1] == 0 && sim_pinned[e.par1]) { sim_pinned[e.par1] = false; cur_pins--; }
                    }
                    if (e.par2 >= 0 && e.par2 != e.par1 && sim_rem[e.par2] > 0) {
                        sim_rem[e.par2]--;
                        if (sim_rem[e.par2] == 0 && sim_pinned[e.par2]) { sim_pinned[e.par2] = false; cur_pins--; }
                    }
                }
                if (sim_rem[ti] > 0 && S.target_reg[ti] < 0) {
                    sim_pinned[ti] = true;
                    cur_pins++;
                    if (cur_pins > max_future_pins) max_future_pins = cur_pins;
                }
            }
        }

        // Step 3: Build CloserCtx ONCE with all live pinned hubs/parents in base_regs + capped pin_slots (<= 3) + 5 scratch
        init(S, std::min(3, max_future_pins));
        int prev_reg = -1;
        if (scratch.size() >= 5) {
            prev_reg = scratch.back();
            scratch.pop_back();
        }
        int max_regs = (int)scratch.size(); // >= 4 scratch regs!

        bool have_prev = false;
        u64 prev_val = 0;

        auto allocPinSlot = [&]() -> int {
            for (uint8_t s : pin_slots) {
                if (S.pin_refcnt[s] == 0) return (int)s;
            }
            return -1;
        };

        // Step 4: Sweep remaining targets in strict topological order (roots -> children)
        for (int ti : F.topo_order) {
            if (!(S.U_mask & (1ULL << ti))) continue;
            u64 t = TARGETS[ti];
            bool need_pin = (S.child_rem[ti] > 0 && S.target_reg[ti] < 0);
            int dest_pin = need_pin ? allocPinSlot() : -1;
            int final_dest = (dest_pin >= 0) ? dest_pin : prev_reg;

            // Track best plan across {Direct, Differential, Hub-Div, Edge-Single, Edge-Pair}
            enum PlanType { PT_NONE, PT_DIRECT, PT_DIFF, PT_HUBDIV, PT_SINGLE, PT_PAIR };
            PlanType best_pt = PT_NONE;
            int best_ops = 1 << 28;

            // (1) Direct synthesis plan
            std::vector<CNode> direct_pool;
            int direct_root = -1;
            {
                pool.clear();
                direct_root = buildPlan(t, 0, max_regs);
                if (direct_root >= 0) {
                    best_pt = PT_DIRECT;
                    best_ops = pool[direct_root].ops;
                    direct_pool = pool;
                }
            }

            // (2) Differential chaining: t = prev_val + delta
            std::vector<CNode> diff_pool;
            int diff_root = -1;
            if (prev_reg >= 0 && have_prev && t > prev_val) {
                u64 delta = t - prev_val;
                pool.clear();
                int dr = buildPlan(delta, 0, max_regs, best_ops - 1);
                if (dr >= 0 && pool[dr].ops + 1 < best_ops) {
                    best_pt = PT_DIFF;
                    best_ops = pool[dr].ops + 1;
                    diff_root = dr;
                    diff_pool = pool;
                }
            }

            // (3) Live hub exact division: t = hub * (t / hub)
            std::vector<CNode> hub_pool;
            int hub_root = -1;
            int hub_reg_use = -1;
            for (int h = 0; h < (int)F.hubs.size(); h++) {
                u64 g = F.hubs[h];
                if (t <= g || t % g != 0) continue;
                int rg = S.hub_reg[h];
                if (rg < 0) R_MAP.find(g, rg);
                if (rg < 0 || S.R[rg] != g) continue;
                u64 q = t / g;
                pool.clear();
                int qr = buildPlan(q, 0, max_regs, best_ops - 1);
                if (qr >= 0 && pool[qr].ops + 1 < best_ops) {
                    best_pt = PT_HUBDIV;
                    best_ops = pool[qr].ops + 1;
                    hub_root = qr;
                    hub_reg_use = rg;
                    hub_pool = pool;
                }
            }

            // (4a) Fast cross-parent bilinear search across ALL currently live pinned parents:
            //      t = T_p * (R / P1 / P2) ± (R / P1 / P2)  (2..6 ops, regs_req <= 2, <0.05ms!)
            std::vector<CNode> pp_q_pool, pp_r_pool;
            int pp_q_root = -1, pp_r_root = -1;
            int pp_rpar = -1;
            char pp_sign = '+';
            u64 pp_qval = 1, pp_rval = 0;
            if (best_ops > 2) {
                int np1s = (int)p1_sorted.size();
                int np2s = (int)p2_vals.size();
                for (int pi = 0; pi < NT; pi++) {
                    int rp = S.target_reg[pi];
                    if (rp < 0) continue;
                    u64 vp = S.R[rp];
                    if (vp <= 1 || vp >= t) continue;

                    // Additive: t = vp + r
                    {
                        u64 r = t - vp;
                        int reg_r = -1, p1_r = -1;
                        uint32_t p2_r = 0;
                        if (R_MAP.find(r, reg_r) && 1 < best_ops) {
                            pool.clear();
                            pp_r_root = mkLeaf(reg_r); pp_r_pool = pool;
                            pp_q_root = -1; pp_qval = 1; pp_rval = r; pp_sign = '+'; pp_rpar = rp;
                            best_pt = PT_SINGLE; best_ops = 1;
                        } else if (2 < best_ops && r <= max_p1 && P1_MAP.find(r, p1_r)) {
                            pool.clear();
                            pp_r_root = mkP1(p1_r); pp_r_pool = pool;
                            pp_q_root = -1; pp_qval = 1; pp_rval = r; pp_sign = '+'; pp_rpar = rp;
                            best_pt = PT_SINGLE; best_ops = 2;
                        } else if (3 < best_ops && r <= max_p2 && P2_MAP.find(r, p2_r)) {
                            pool.clear();
                            pp_r_root = mkP2(p2_r); pp_r_pool = pool;
                            pp_q_root = -1; pp_qval = 1; pp_rval = r; pp_sign = '+'; pp_rpar = rp;
                            best_pt = PT_SINGLE; best_ops = 3;
                        }
                    }

                    u64 q_want = t / vp;
                    if (q_want < 1) continue;

                    // Helper lambda to test (q_val, q_ops, q_kind, q_id)
                    // q_kind: 0=base_reg, 1=p1_idx, 2=p2_packed
                    auto tryParentQ = [&](u64 vq, int q_ops, int q_kind, uint32_t q_id) {
                        u128 prod = (u128)vp * vq;
                        if (prod > LIMIT) return;
                        u64 p = (u64)prod;
                        if (p == t) {
                            int tot = q_ops + 1;
                            if (tot < best_ops) {
                                pool.clear();
                                pp_q_root = (q_kind == 0) ? mkLeaf((int)q_id) : (q_kind == 1 ? mkP1((int)q_id) : mkP2(q_id));
                                pp_q_pool = pool;
                                pp_r_root = -1; pp_qval = vq; pp_rval = 0; pp_sign = '+'; pp_rpar = rp;
                                best_pt = PT_SINGLE; best_ops = tot;
                            }
                            return;
                        }
                        u64 r = (p > t) ? (p - t) : (t - p);
                        char sgn = (p > t) ? '-' : '+';
                        int reg_r = -1, p1_r = -1;
                        uint32_t p2_r = 0;
                        if (q_ops + 2 < best_ops && R_MAP.find(r, reg_r)) {
                            pool.clear();
                            pp_q_root = (q_kind == 0) ? mkLeaf((int)q_id) : (q_kind == 1 ? mkP1((int)q_id) : mkP2(q_id));
                            pp_q_pool = pool;
                            pool.clear();
                            pp_r_root = mkLeaf(reg_r); pp_r_pool = pool;
                            pp_qval = vq; pp_rval = r; pp_sign = sgn; pp_rpar = rp;
                            best_pt = PT_SINGLE; best_ops = q_ops + 2;
                        } else if (q_ops + 3 < best_ops && r <= max_p1 && P1_MAP.find(r, p1_r)) {
                            pool.clear();
                            pp_q_root = (q_kind == 0) ? mkLeaf((int)q_id) : (q_kind == 1 ? mkP1((int)q_id) : mkP2(q_id));
                            pp_q_pool = pool;
                            pool.clear();
                            pp_r_root = mkP1(p1_r); pp_r_pool = pool;
                            pp_qval = vq; pp_rval = r; pp_sign = sgn; pp_rpar = rp;
                            best_pt = PT_SINGLE; best_ops = q_ops + 3;
                        } else if (q_ops + 4 < best_ops && r <= max_p2 && P2_MAP.find(r, p2_r)) {
                            pool.clear();
                            pp_q_root = (q_kind == 0) ? mkLeaf((int)q_id) : (q_kind == 1 ? mkP1((int)q_id) : mkP2(q_id));
                            pp_q_pool = pool;
                            pool.clear();
                            pp_r_root = mkP2(p2_r); pp_r_pool = pool;
                            pp_qval = vq; pp_rval = r; pp_sign = sgn; pp_rpar = rp;
                            best_pt = PT_SINGLE; best_ops = q_ops + 4;
                        }
                    };

                    // q in base_regs
                    for (int rb : base_regs) {
                        u64 vq = R[rb];
                        if (vq >= 2 && (u128)vq * vp <= LIMIT) tryParentQ(vq, 0, 0, (uint32_t)rb);
                    }
                    // q in P1 near q_want
                    if (np1s > 0 && best_ops > 3) {
                        auto it = std::lower_bound(p1_sorted.begin(), p1_sorted.end(), std::make_pair(q_want, -1));
                        int pos = (int)(it - p1_sorted.begin());
                        int lo = std::max(0, pos - 24);
                        int hi = std::min(np1s - 1, pos + 24);
                        for (int j = lo; j <= hi; j++) {
                            if (p1_sorted[j].first >= 2) tryParentQ(p1_sorted[j].first, 1, 1, (uint32_t)p1_sorted[j].second);
                        }
                    }
                    // q in P2 near q_want
                    if (np2s > 0 && best_ops > 4) {
                        auto it = std::lower_bound(p2_vals.begin(), p2_vals.end(), q_want);
                        int pos = (int)(it - p2_vals.begin());
                        int lo = std::max(0, pos - 160);
                        int hi = std::min(np2s - 1, pos + 160);
                        for (int j = lo; j <= hi; j++) {
                            u64 vq = p2_vals[j];
                            if (vq < 2) continue;
                            if ((u128)vq * vp > LIMIT) break;
                            uint32_t p2q = 0;
                            if (P2_MAP.find(vq, p2q)) tryParentQ(vq, 2, 2, p2q);
                        }
                    }
                }
            }

            // (4b) Selected forest edge: EDGE_SINGLE or EDGE_PAIR
            const auto &e = F.edge[ti];
            std::vector<CNode> sq_pool, sr_pool, sd_pool;
            int sq_root = -1, sr_root = -1, sd_root = -1;
            int s_rpar = -1, s_rd = -1;
            bool s_rp_via_d = false;
            char s_rp_d_op = '-';
            u64 s_d = 1, s_qp = 1, s_rp = 0;
            char s_sign = '+';
            if (best_pt == PT_SINGLE && pp_rpar >= 0) {
                sq_pool.swap(pp_q_pool); sq_root = pp_q_root;
                sr_pool.swap(pp_r_pool); sr_root = pp_r_root;
                s_rpar = pp_rpar; s_rd = -1;
                s_d = 1; s_qp = pp_qval; s_rp = pp_rval; s_sign = pp_sign;
            }
            if (e.kind == EDGE_SINGLE && e.par1 >= 0) {
                int rpar = S.target_reg[e.par1];
                if (rpar < 0) R_MAP.find(TARGETS[e.par1], rpar);
                if (rpar >= 0 && S.R[rpar] == TARGETS[e.par1]) {
                    bool ok = true;
                    int ops = 0;
                    std::vector<CNode> lq_pool, lr_pool, ld_pool;
                    int lq_root = -1, lr_root = -1, ld_root = -1;

                    // q' part
                    if (e.qp > 1) {
                        pool.clear();
                        lq_root = buildPlan(e.qp, 0, max_regs, best_ops - 1);
                        if (lq_root < 0) ok = false;
                        else { ops += pool[lq_root].ops + 1; lq_pool = pool; }
                    }
                    // d part
                    int rd = -1;
                    if (ok && e.d > 1) {
                        if (e.hub_idx >= 0 && S.hub_reg[e.hub_idx] >= 0 && S.R[S.hub_reg[e.hub_idx]] == e.d) {
                            rd = S.hub_reg[e.hub_idx];
                        } else {
                            R_MAP.find(e.d, rd);
                        }
                        if (rd >= 0 && S.R[rd] == e.d) {
                            ops += 1;
                        } else {
                            rd = -1;
                            int rem_b = best_ops - ops - 1;
                            if (rem_b <= 0) ok = false;
                            else {
                                pool.clear();
                                ld_root = buildPlan(e.d, 0, max_regs - 1, rem_b);
                                if (ld_root < 0) ok = false;
                                else { ops += pool[ld_root].ops + 1; ld_pool = pool; }
                            }
                        }
                    }
                    // r' part
                    bool via_d = false;
                    char d_op = '-';
                    if (ok && e.rp > 0) {
                        int r_regs = (e.qp > 1) ? (max_regs - 1) : max_regs;
                        int rem_b = best_ops - ops - 1;
                        if (rem_b <= 0) ok = false;
                        else {
                            int best_r_ops = rem_b;
                            pool.clear();
                            int rr_direct = buildPlan(e.rp, 0, r_regs, best_r_ops);
                            if (rr_direct >= 0) {
                                best_r_ops = pool[rr_direct].ops;
                                lr_root = rr_direct;
                                lr_pool = pool;
                            }
                            // Check |rp - d| shortcut when d is live!
                            if (rd >= 0 && e.d > 1) {
                                u64 diff = (e.rp > e.d) ? (e.rp - e.d) : (e.d - e.rp);
                                if (diff > 0) {
                                    pool.clear();
                                    int rr_diff = buildPlan(diff, 0, r_regs, best_r_ops - 1);
                                    if (rr_diff >= 0 && pool[rr_diff].ops + 1 < best_r_ops) {
                                        best_r_ops = pool[rr_diff].ops + 1;
                                        lr_root = rr_diff;
                                        lr_pool = pool;
                                        via_d = true;
                                        d_op = (e.rp > e.d) ? '+' : '-';
                                    }
                                }
                            }
                            if (lr_root < 0) ok = false;
                            else ops += best_r_ops + 1;
                        }
                    }
                    if (ok && ops < best_ops) {
                        best_pt = PT_SINGLE;
                        best_ops = ops;
                        sq_pool.swap(lq_pool); sq_root = lq_root;
                        sr_pool.swap(lr_pool); sr_root = lr_root;
                        sd_pool.swap(ld_pool); sd_root = ld_root;
                        s_rpar = rpar; s_rd = rd;
                        s_rp_via_d = via_d; s_rp_d_op = d_op;
                        s_d = e.d; s_qp = e.qp; s_rp = e.rp; s_sign = e.sign;
                    }
                }
            }

            std::vector<CNode> pr_pool;
            int pr_root = -1;
            int p_rp1 = -1, p_rp2 = -1;
            if (e.kind == EDGE_PAIR && e.par1 >= 0 && e.par2 >= 0) {
                int rp1 = S.target_reg[e.par1];
                if (rp1 < 0) R_MAP.find(TARGETS[e.par1], rp1);
                int rp2 = S.target_reg[e.par2];
                if (rp2 < 0) R_MAP.find(TARGETS[e.par2], rp2);
                if (rp1 >= 0 && rp2 >= 0 && S.R[rp1] == TARGETS[e.par1] && S.R[rp2] == TARGETS[e.par2]) {
                    int base_p_ops = DiscoveryData::smallMulOps(std::abs(e.ca)) +
                                     DiscoveryData::smallMulOps(std::abs(e.cb)) + 1;
                    if (e.rp == 0) {
                        if (base_p_ops < best_ops) {
                            best_pt = PT_PAIR;
                            best_ops = base_p_ops;
                            p_rp1 = rp1; p_rp2 = rp2;
                            pr_root = -1;
                        }
                    } else if (base_p_ops + 1 < best_ops) {
                        pool.clear();
                        int rr = buildPlan(e.rp, 0, max_regs - 1, best_ops - base_p_ops - 1);
                        if (rr >= 0 && base_p_ops + pool[rr].ops + 1 < best_ops) {
                            best_pt = PT_PAIR;
                            best_ops = base_p_ops + pool[rr].ops + 1;
                            p_rp1 = rp1; p_rp2 = rp2;
                            pr_root = rr;
                            pr_pool = pool;
                        }
                    }
                }
            }

            // Emit the winning plan!
            uint8_t r_out = scratch[0];
            if (best_pt == PT_SINGLE) {
                uint8_t cur_r = (uint8_t)s_rpar;
                u64 cur_v = S.R[s_rpar];
                int r_off = 0;
                if (s_qp > 1) {
                    pool.swap(sq_pool);
                    uint8_t rq = emitTree(sq_root, 0, S, F, -1, false);
                    cur_v = s_qp * S.R[s_rpar];
                    uint8_t md = (s_rp == 0 && s_d == 1 && final_dest >= 0) ? (uint8_t)final_dest : scratch[0];
                    emitInstr(S, F, '*', rq, (uint8_t)s_rpar, md, cur_v, false);
                    cur_r = md;
                    r_off = 1;
                }
                if (s_rp > 0) {
                    pool.swap(sr_pool);
                    uint8_t rr = emitTree(sr_root, r_off, S, F, -1, false);
                    if (s_rp_via_d) {
                        uint8_t rtmp = scratch[r_off];
                        emitInstr(S, F, s_rp_d_op, (uint8_t)s_rd, rr, rtmp, s_rp, false);
                        rr = rtmp;
                    }
                    u64 next_v = 0;
                    applyOp(s_sign, cur_v, s_rp, next_v);
                    uint8_t idest = (s_d == 1 && final_dest >= 0) ? (uint8_t)final_dest : scratch[0];
                    emitInstr(S, F, s_sign, cur_r, rr, idest, next_v, false);
                    cur_r = idest;
                    cur_v = next_v;
                }
                if (s_d > 1) {
                    uint8_t rd_use;
                    if (s_rd >= 0) {
                        rd_use = (uint8_t)s_rd;
                    } else {
                        pool.swap(sd_pool);
                        rd_use = emitTree(sd_root, 1, S, F, -1, false);
                    }
                    uint8_t fdest = (final_dest >= 0) ? (uint8_t)final_dest : scratch[0];
                    emitInstr(S, F, '*', rd_use, cur_r, fdest, t, false);
                    r_out = fdest;
                } else {
                    r_out = cur_r;
                }
            } else if (best_pt == PT_PAIR) {
                uint8_t ra = emitSmallMul(S, F, (uint8_t)p_rp1, std::abs(e.ca), scratch[0], false);
                uint8_t rb = emitSmallMul(S, F, (uint8_t)p_rp2, std::abs(e.cb), scratch[1], false);
                char cop = (e.ca > 0 && e.cb > 0) ? '+' : '-';
                uint8_t lhs = (e.ca < 0 && e.cb > 0) ? rb : ra;
                uint8_t rhs = (e.ca < 0 && e.cb > 0) ? ra : rb;
                u64 comb = 0;
                applyOp(cop, S.R[lhs], S.R[rhs], comb);
                uint8_t cdest = (e.rp == 0 && final_dest >= 0) ? (uint8_t)final_dest : scratch[0];
                emitInstr(S, F, cop, lhs, rhs, cdest, comb, false);
                if (e.rp > 0) {
                    pool.swap(pr_pool);
                    uint8_t rr = emitTree(pr_root, 1, S, F, -1, false);
                    uint8_t fdest = (final_dest >= 0) ? (uint8_t)final_dest : scratch[0];
                    emitInstr(S, F, e.sign, cdest, rr, fdest, t, false);
                    r_out = fdest;
                } else {
                    r_out = cdest;
                }
            } else if (best_pt == PT_HUBDIV) {
                pool.swap(hub_pool);
                uint8_t rq = emitTree(hub_root, 0, S, F, -1, false);
                uint8_t fdest = (final_dest >= 0) ? (uint8_t)final_dest : scratch[0];
                emitInstr(S, F, '*', (uint8_t)hub_reg_use, rq, fdest, t, false);
                r_out = fdest;
            } else if (best_pt == PT_DIFF) {
                pool.swap(diff_pool);
                uint8_t rd = emitTree(diff_root, 0, S, F, -1, false);
                uint8_t fdest = (final_dest >= 0) ? (uint8_t)final_dest : (uint8_t)prev_reg;
                emitInstr(S, F, '+', (uint8_t)prev_reg, rd, fdest, t, false);
                r_out = fdest;
            } else if (best_pt == PT_DIRECT) {
                pool.swap(direct_pool);
                r_out = emitTree(direct_root, 0, S, F, final_dest, false);
            } else {
                r_out = emitBinaryFallback(t, S, F, final_dest);
            }

            // Pin dest_pin if ti has remaining children!
            if (dest_pin >= 0 && r_out == (uint8_t)dest_pin && S.child_rem[ti] > 0 && S.target_reg[ti] < 0) {
                if (S.pin_refcnt[dest_pin] == 0) S.n_pinned++;
                S.pin_refcnt[dest_pin] = S.child_rem[ti];
                S.target_reg[ti] = (int8_t)dest_pin;
                S.evict_prio[dest_pin] = 1;
            }
            if (prev_reg >= 0 && r_out == (uint8_t)prev_reg) {
                have_prev = true;
                prev_val = t;
            }
        }
    }
};

// =====================================================================
// Phase 1 Multi-Goal Hcub Evaluation + Beam Search
// =====================================================================
struct EvalResult {
    std::vector<P1Entry> p1_list;
    std::vector<double> scores;
    double rem_sum = 0.0;
};

struct ActiveGoal {
    u64 val;
    double w;
    bool is_target;
};

static int buildActiveGoals(const BeamState &S, const SelectedForest &F, ActiveGoal *goals) {
    int ng = 0;
    auto addGoal = [&](u64 v, double w, bool is_tgt) {
        if (v <= 1 || ng >= 64) return;
        if (R_MAP.contains(v)) return;
        for (int i = 0; i < ng; i++) {
            if (goals[i].val == v) {
                if (w > goals[i].w) goals[i].w = w;
                return;
            }
        }
        goals[ng++] = {v, w, is_tgt};
    };

    // 1. Unbuilt active G_hubs (weight 2.5)
    for (int h = 0; h < (int)F.hubs.size(); h++) {
        if (S.hub_rem[h] > 0 && S.hub_reg[h] < 0) {
            addGoal(F.hubs[h], 2.5, false);
        }
    }
    // 2. Unfinished root targets / ROOT_DIV quotients (weight 1.65 for parents, 1.0 for leaves)
    for (int ti : F.topo_order) {
        if (!(S.U_mask & (1ULL << ti))) continue;
        const auto &e = F.edge[ti];
        double w = (S.child_rem[ti] > 0) ? 1.65 : 1.0;
        if (e.kind == EDGE_ROOT) {
            addGoal(TARGETS[ti], w, true);
        } else if (e.kind == EDGE_ROOT_DIV) {
            addGoal(e.qp, w, false);
        }
    }
    // 3. Active child-edge subgoals whose parent(s) are ALREADY live in R!
    for (int ti : F.topo_order) {
        if (!(S.U_mask & (1ULL << ti))) continue;
        const auto &e = F.edge[ti];
        if (e.kind == EDGE_SINGLE && e.par1 >= 0 && R_MAP.contains(TARGETS[e.par1])) {
            if (e.d > 1 && !R_MAP.contains(e.d)) addGoal(e.d, 2.0, false);
            if (e.qp > 1) addGoal(e.qp, 1.2, false);
            if (e.rp > 0) {
                if (e.d > 1 && R_MAP.contains(e.d)) {
                    u64 diff = (e.rp > e.d) ? (e.rp - e.d) : (e.d - e.rp);
                    if (diff <= 64) addGoal(diff, 1.4, false);
                    else addGoal(e.rp, 1.1, false);
                } else {
                    addGoal(e.rp, 1.1, false);
                }
            }
        } else if (e.kind == EDGE_PAIR && e.par1 >= 0 && e.par2 >= 0 &&
                   R_MAP.contains(TARGETS[e.par1]) && R_MAP.contains(TARGETS[e.par2])) {
            if (e.rp > 0) addGoal(e.rp, 1.2, false);
        }
    }
    // 4. Remaining essential M_vals (shared/large qp, un-hubbed d)
    uint64_t mm = S.M_mask;
    while (mm && ng < 64) {
        int mi = __builtin_ctzll(mm);
        mm &= mm - 1;
        addGoal(F.M_vals[mi].val, F.M_vals[mi].weight, F.M_vals[mi].is_tgt >= 0);
    }
    // 5. Fallback: remaining raw targets
    if (ng == 0) {
        uint64_t m = S.U_mask;
        while (m && ng < 64) {
            int ti = __builtin_ctzll(m);
            m &= m - 1;
            addGoal(TARGETS[ti], 1.0, true);
        }
    }
    return ng;
}

static void evaluateState(const BeamState &S, const SelectedForest &F,
                          EvalResult &out, std::mt19937_64 &rng, double jitter) {
    std::vector<int> live_regs;
    u64 max_p1 = 0;
    buildP1(S.R, live_regs, out.p1_list, max_p1);
    int np1 = (int)out.p1_list.size();
    out.scores.assign(np1, 0.0);
    out.rem_sum = 0.0;
    if (np1 == 0 || S.U_mask == 0) return;

    ActiveGoal goals[64];
    int n_goals = buildActiveGoals(S, F, goals);
    if (n_goals == 0) return;

    // Direct Depth-1 hit bonus for non-target essential goals (G_hubs, subgoals, qp, rp)
    uint64_t has_d1_mask = 0;
    for (int gi = 0; gi < n_goals; gi++) {
        int p1i = -1;
        if (goals[gi].val <= max_p1 && P1_MAP.find(goals[gi].val, p1i)) {
            out.scores[p1i] += 18.0 * goals[gi].w;
            has_d1_mask |= (1ULL << gi);
        }
    }

    // Component 1: ExactHcub (Depth 2-3 reverse search over active goals)
    uint64_t has_d2_mask = 0;
    uint64_t has_d3_mask = 0;
    std::vector<uint64_t> d2_gmask(np1, 0);
    std::vector<uint64_t> d3_chain_mask(np1, 0);
    std::vector<uint64_t> d3_bal_mask(np1, 0);

    N1_MAP.clear();
    std::vector<u64> n1_vals;
    n1_vals.reserve(n_goals * 128);

    Inv iv[6];
    for (int gi = 0; gi < n_goals; gi++) {
        uint64_t gbit = 1ULL << gi;
        if (has_d1_mask & gbit) continue;
        u64 t = goals[gi].val;
        bool d2 = false;
        for (int ra : live_regs) {
            int m = invs(t, S.R[ra], iv);
            for (int q = 0; q < m; q++) {
                u64 w = iv[q].y;
                int p1i = -1;
                if (w <= max_p1 && P1_MAP.find(w, p1i)) {
                    d2 = true;
                    d2_gmask[p1i] |= gbit;
                }
                if (!N1_MAP.contains(w)) n1_vals.push_back(w);
                N1_MAP.orAssign(w, gbit);
            }
        }
        if (d2) has_d2_mask |= gbit;
    }

    for (int k = 0; k < np1; k++) {
        uint64_t gm = d2_gmask[k];
        if (!gm) continue;
        int cnt = 0;
        while (gm) {
            int gi = __builtin_ctzll(gm);
            gm &= gm - 1;
            out.scores[k] += 12.0 * goals[gi].w;
            cnt++;
        }
        if (cnt >= 2) out.scores[k] += 1.5 * (cnt - 1);
    }

    uint64_t all_g = (n_goals == 64) ? ~0ULL : ((1ULL << n_goals) - 1ULL);
    uint64_t not_d2 = all_g & ~(has_d1_mask | has_d2_mask);
    if (not_d2 != 0) {
        for (u64 w : n1_vals) {
            uint64_t wm = 0;
            N1_MAP.find(w, wm);
            uint64_t active_m = wm & not_d2;
            if (active_m == 0) continue;
            for (int rb : live_regs) {
                u64 b = S.R[rb];
                if (w > b) {
                    u64 y = w - b;
                    int p1i = -1;
                    if (y <= max_p1 && P1_MAP.find(y, p1i)) { d3_chain_mask[p1i] |= active_m; has_d3_mask |= active_m; }
                } else if (b > w) {
                    u64 y = b - w;
                    int p1i = -1;
                    if (y <= max_p1 && P1_MAP.find(y, p1i)) { d3_chain_mask[p1i] |= active_m; has_d3_mask |= active_m; }
                }
                if (w < max_p1 && b < max_p1) {
                    u128 s = (u128)w + b;
                    if (s <= max_p1) {
                        int p1i = -1;
                        if (P1_MAP.find((u64)s, p1i)) { d3_chain_mask[p1i] |= active_m; has_d3_mask |= active_m; }
                    }
                }
                if (b > 1 && w % b == 0) {
                    u64 y = w / b;
                    int p1i = -1;
                    if (y <= max_p1 && P1_MAP.find(y, p1i)) { d3_chain_mask[p1i] |= active_m; has_d3_mask |= active_m; }
                }
                if (w > 0 && b >= w && b % w == 0) {
                    u64 y = b / w;
                    int p1i = -1;
                    if (y <= max_p1 && P1_MAP.find(y, p1i)) { d3_chain_mask[p1i] |= active_m; has_d3_mask |= active_m; }
                }
                if (b > 1 && w <= max_p1 / b) {
                    u64 y = w * b;
                    int p1i = -1;
                    if (P1_MAP.find(y, p1i)) { d3_chain_mask[p1i] |= active_m; has_d3_mask |= active_m; }
                }
            }
        }

        for (int gi = 0; gi < n_goals; gi++) {
            uint64_t gbit = 1ULL << gi;
            if ((has_d1_mask | has_d2_mask) & gbit) continue;
            u64 t = goals[gi].val;
            for (int k = 0; k < np1; k++) {
                u64 c = out.p1_list[k].val;
                bool hit = false;
                if (t > c) {
                    u64 y = t - c;
                    if (y <= max_p1 && P1_MAP.contains(y)) hit = true;
                } else if (c > t) {
                    u64 y = c - t;
                    if (y <= max_p1 && P1_MAP.contains(y)) hit = true;
                }
                if (!hit && t < max_p1 && c < max_p1 && (u128)t + c <= max_p1) {
                    if (P1_MAP.contains(t + c)) hit = true;
                }
                if (!hit && c > 1 && t % c == 0) {
                    u64 y = t / c;
                    if (y <= max_p1 && P1_MAP.contains(y)) hit = true;
                }
                if (!hit && t > 0 && c >= t && c % t == 0) {
                    u64 y = c / t;
                    if (y <= max_p1 && P1_MAP.contains(y)) hit = true;
                }
                if (!hit && c > 1 && t <= max_p1 / c) {
                    if (P1_MAP.contains(t * c)) hit = true;
                }
                if (hit) {
                    d3_bal_mask[k] |= gbit;
                    has_d3_mask |= gbit;
                }
            }
        }

        for (int k = 0; k < np1; k++) {
            uint64_t cm = d3_chain_mask[k];
            uint64_t bm = d3_bal_mask[k] & ~cm;
            while (cm) {
                int gi = __builtin_ctzll(cm);
                cm &= cm - 1;
                out.scores[k] += 4.5 * goals[gi].w;
            }
            while (bm) {
                int gi = __builtin_ctzll(bm);
                bm &= bm - 1;
                out.scores[k] += 3.5 * goals[gi].w;
            }
        }
    }

    // Component 2: Weighted ScaleHcub cumulative convex bit-distance reduction over active goals
    ScaleLadder lad;
    lad.build(S.R, live_regs);

    int far_g[64];
    double base_E[64];
    u64 subgoals[256];
    int n_sub = 0;
    int n_far = 0;

    for (int gi = 0; gi < n_goals; gi++) {
        uint64_t gbit = 1ULL << gi;
        if (has_d1_mask & gbit) { out.rem_sum += 1.0 * goals[gi].w; continue; }
        if (has_d2_mask & gbit) { out.rem_sum += 2.0 * goals[gi].w; continue; }
        if (has_d3_mask & gbit) { out.rem_sum += 3.0 * goals[gi].w; continue; }
        u64 t = goals[gi].val;
        double e1 = 1e9, e2 = 1e9;
        u64 q1 = 0, r1 = 0, q2 = 0, r2 = 0;
        for (int ra : live_regs) {
            u64 q = 0, r = 0;
            double e = evalDivisor(t, S.R[ra], lad, q, r);
            if (e < e1) { e2 = e1; q2 = q1; r2 = r1; e1 = e; q1 = q; r1 = r; }
            else if (e < e2) { e2 = e; q2 = q; r2 = r; }
        }
        if (e1 > 1e8) e1 = 1.5 + 0.15 * log2Fast(t + 1);
        far_g[n_far] = gi;
        base_E[n_far] = e1;
        n_far++;
        out.rem_sum += std::max(3.5, e1) * goals[gi].w;

        if (q1 > 1 && n_sub < 256) subgoals[n_sub++] = q1;
        if (r1 > 0 && n_sub < 256) subgoals[n_sub++] = r1;
        if (e2 < 1e8) {
            if (q2 > 1 && n_sub < 256) subgoals[n_sub++] = q2;
            if (r2 > 0 && n_sub < 256) subgoals[n_sub++] = r2;
        }
    }

    if (n_far > 0) {
        u64 sorted_R[NR];
        int n_sr = 0;
        for (int ra : live_regs) sorted_R[n_sr++] = S.R[ra];
        std::sort(sorted_R, sorted_R + n_sr);

        u64 best_q[64], best_r[64];
        double base_q_psi[64], base_r_psi[64];
        for (int f = 0; f < n_far; f++) {
            u64 t = goals[far_g[f]].val;
            double e1 = 1e9;
            u64 q1 = 0, r1 = 0;
            for (int ra : live_regs) {
                u64 q = 0, r = 0;
                double e = evalDivisor(t, S.R[ra], lad, q, r);
                if (e < e1) { e1 = e; q1 = q; r1 = r; }
            }
            best_q[f] = q1;
            best_r[f] = r1;
            base_q_psi[f] = (q1 > 1) ? lad.psi(q1) : 0.0;
            base_r_psi[f] = (r1 > 0) ? lad.psi(r1) : 0.0;
        }

        int bit_cnt[64];
        memset(bit_cnt, 0, sizeof(bit_cnt));
        for (int ra : live_regs) {
            int b = (S.R[ra] <= 1) ? 0 : (63 - __builtin_clzll(S.R[ra]));
            bit_cnt[b]++;
        }

        u64 start_gcd = STARTS[0];
        for (size_t i = 1; i < STARTS.size(); i++) start_gcd = std::gcd(start_gcd, STARTS[i]);
        int div_by_2 = 0, div_by_3 = 0, div_by_5 = 0, div_by_sg = 0;
        for (int ra : live_regs) {
            u64 rv = S.R[ra];
            if (rv % 2 == 0) div_by_2++;
            if (rv % 3 == 0) div_by_3++;
            if (rv % 5 == 0) div_by_5++;
            if (start_gcd > 1 && rv % start_gcd == 0) div_by_sg++;
        }
        bool need_odd = (live_regs.size() >= 2 && div_by_2 * 3 >= (int)live_regs.size() * 2);
        bool need_non3 = (live_regs.size() >= 3 && div_by_3 * 3 >= (int)live_regs.size() * 2);
        bool need_non5 = (live_regs.size() >= 3 && div_by_5 * 3 >= (int)live_regs.size() * 2);
        bool need_break_sg = (start_gcd > 1 && div_by_sg * 2 >= (int)live_regs.size());

        for (int k = 0; k < np1; k++) {
            u64 c = out.p1_list[k].val;
            int cb = (c <= 1) ? 0 : (63 - __builtin_clzll(c));
            if (c == 1) {
                if (bit_cnt[0] == 0 && S.n_live < 36) out.scores[k] += 2.5 * n_far * 0.1;
                continue;
            }
            bool breaks_gcd = (need_break_sg && std::gcd(c, start_gcd) == 1) || (need_odd && (c & 1));
            int near_cnt = 0;
            u64 tol = std::max<u64>(2ULL, c >> 5);
            for (int j = 0; j < n_sr; j++) {
                u64 rv = sorted_R[j];
                u64 diff = (rv > c) ? (rv - c) : (c - rv);
                if (diff <= tol) near_cnt++;
            }
            if (near_cnt >= 2 && !breaks_gcd) continue;
            if (bit_cnt[cb] >= 3 && S.n_live < 44 && !breaks_gcd) continue;

            double gain = 0.0;
            for (int f = 0; f < n_far; f++) {
                const ActiveGoal &ag = goals[far_g[f]];
                u64 q = 0, r = 0;
                double ec = evalDivisor(ag.val, c, lad, q, r, c);
                if (ec < base_E[f]) {
                    gain += ag.w * (base_E[f] - ec);
                }
                double nq = lad.psiWithOnly(best_q[f], c, base_q_psi[f]);
                double nr = lad.psiWithOnly(best_r[f], c, base_r_psi[f]);
                double diff_qr = (base_q_psi[f] + base_r_psi[f]) - (nq + nr);
                if (diff_qr > 0.0) {
                    gain += 0.6 * ag.w * diff_qr;
                }
            }
            if (bit_cnt[cb] == 0 && cb >= 1 && cb <= 28 && S.n_live < 44) {
                gain += 0.45 * n_far * 0.1;
            }
            if (need_break_sg) {
                if (std::gcd(c, start_gcd) == 1) gain += 1.6 * n_far * 0.1;
                else if (c % start_gcd == 0) gain *= 0.25;
            }
            if (need_odd && (c & 1)) gain += 0.8 * n_far * 0.1;
            if (need_non3 && (c % 3 != 0)) gain += 0.4 * n_far * 0.1;
            if (need_non5 && (c % 5 != 0)) gain += 0.3 * n_far * 0.1;
            out.scores[k] += gain;
        }

        for (int s = 0; s < n_sub; s++) {
            u64 g = subgoals[s];
            int p1i = -1;
            if (g <= max_p1 && P1_MAP.find(g, p1i)) out.scores[p1i] += 2.5;
            for (int ra : live_regs) {
                int m = invs(g, S.R[ra], iv);
                for (int q = 0; q < m; q++) {
                    if (iv[q].y <= max_p1 && P1_MAP.find(iv[q].y, p1i)) out.scores[p1i] += 1.2;
                }
            }
        }
    }

    // Component 3: Register pressure penalty + jitter
    bool has_evict0 = false;
    if (S.n_live >= 40) {
        for (int r = 0; r < NR; r++) {
            if (S.R[r] != 0 && S.pin_refcnt[r] == 0 && S.evict_prio[r] == 0) {
                has_evict0 = true;
                break;
            }
        }
    }
    double reg_pen = (S.n_live >= 42 && !has_evict0) ? (-0.4 * (S.n_live - 41)) : 0.0;
    std::uniform_real_distribution<double> udist(0.0, jitter);
    for (int k = 0; k < np1; k++) {
        out.scores[k] += reg_pen;
        if (jitter > 0.0) out.scores[k] += udist(rng);
    }
}

static inline u64 liveSetHash(const u64 R[NR]) {
    u64 h = 0;
    for (int r = 0; r < NR; r++) {
        if (R[r] != 0) h ^= splitmix64(R[r]);
    }
    return h;
}

static double quickRemEst(const BeamState &S, const SelectedForest &F) {
    if (S.U_mask == 0) return 0.0;
    R_MAP.clear();
    P1_MAP.clear();
    std::vector<int> live_regs;
    live_regs.reserve(NR);
    for (int r = 0; r < NR; r++) {
        if (S.R[r] != 0) {
            if (R_MAP.insert(S.R[r], r)) live_regs.push_back(r);
        }
    }
    ScaleLadder lad;
    lad.build(S.R, live_regs);

    double sum = 0.0;
    // Estimate cost over remaining targets using their arborescence decomposition!
    for (int ti : F.topo_order) {
        if (!(S.U_mask & (1ULL << ti))) continue;
        const auto &e = F.edge[ti];
        if (e.kind == EDGE_ROOT) {
            u64 t = TARGETS[ti];
            double e1 = 1e9;
            for (int ra : live_regs) {
                u64 q = 0, r = 0;
                double ev = evalDivisor(t, S.R[ra], lad, q, r);
                if (ev < e1) e1 = ev;
            }
            if (e1 > 1e8) e1 = 1.5 + 0.20 * log2Fast(t + 1);
            sum += std::max(2.0, e1);
        } else if (e.kind == EDGE_ROOT_DIV) {
            double c = 1.0 + (R_MAP.contains(e.d) ? 0.0 : lad.psi(e.d)) + lad.psi(e.qp);
            sum += c;
        } else if (e.kind == EDGE_SINGLE) {
            double c = 0.0;
            if (e.qp > 1) c += 1.0 + lad.psi(e.qp);
            if (e.rp > 0) {
                if (e.d > 1 && R_MAP.contains(e.d)) {
                    u64 diff = (e.rp > e.d) ? (e.rp - e.d) : (e.d - e.rp);
                    c += 1.0 + std::min(lad.psi(e.rp), 1.0 + lad.psi(diff));
                } else {
                    c += 1.0 + lad.psi(e.rp);
                }
            }
            if (e.d > 1) c += 1.0 + (R_MAP.contains(e.d) ? 0.0 : 0.4 * lad.psi(e.d));
            sum += std::max(1.5, c);
        } else if (e.kind == EDGE_PAIR) {
            double c = DiscoveryData::smallMulOps(std::abs(e.ca)) +
                       DiscoveryData::smallMulOps(std::abs(e.cb)) + 1.0 +
                       (e.rp > 0 ? 1.0 + lad.psi(e.rp) : 0.0);
            sum += c;
        }
    }
    // Also reward completing active hubs early
    for (int h = 0; h < (int)F.hubs.size(); h++) {
        if (S.hub_rem[h] > 0 && S.hub_reg[h] < 0 && !R_MAP.contains(F.hubs[h])) {
            sum += 0.8 * lad.psi(F.hubs[h]);
        }
    }
    return sum;
}

static std::vector<Instr> runBeamAttempt(const SelectedForest &F, u64 seed,
                                         int beam_width, int branch_k, double jitter,
                                         double deadline, int len_cutoff) {
    std::mt19937_64 rng(seed == 0 ? 1ULL : splitmix64(seed));
    double eff_jitter = (seed == 0) ? 0.0 : jitter;

    BeamState init;
    memset(init.R, 0, sizeof(init.R));
    memset(init.evict_prio, 1, sizeof(init.evict_prio));
    memset(init.pin_refcnt, 0, sizeof(init.pin_refcnt));
    memset(init.last_write, 0, sizeof(init.last_write));
    memset(init.target_reg, -1, sizeof(init.target_reg));
    memset(init.hub_reg, -1, sizeof(init.hub_reg));
    memset(init.child_rem, 0, sizeof(init.child_rem));
    memset(init.hub_rem, 0, sizeof(init.hub_rem));
    for (int ti = 0; ti < NT; ti++) init.child_rem[ti] = F.init_child_cnt[ti];
    for (size_t h = 0; h < F.hubs.size(); h++) init.hub_rem[h] = F.init_hub_uses[h];

    init.n_live = 0;
    init.n_pinned = 0;
    for (size_t i = 0; i < STARTS.size(); i++) {
        init.R[i] = STARTS[i];
        init.n_live++;
    }
    init.U_mask = (NT == 64) ? ~0ULL : ((1ULL << NT) - 1ULL);
    init.M_mask = (F.M_vals.size() == 64) ? ~0ULL : ((1ULL << F.M_vals.size()) - 1ULL);
    init.stall = 0;
    init.best_rem_sum = 1e18;
    init.rank_score = 0.0;
    completeImmediate(init, F);

    std::vector<Instr> best_prog;
    if (init.U_mask == 0) {
        best_prog = init.prog;
        pruneDead(best_prog);
        return best_prog;
    }

    init.best_rem_sum = quickRemEst(init, F);
    init.rank_score = (double)init.prog.size() + 0.9 * init.best_rem_sum;

    std::vector<BeamState> beam;
    beam.push_back(std::move(init));
    CloserCtx closer;
    EvalResult ev;

    double beam_deadline = deadline - 0.06;
    int max_steps = std::max(120, NT * 12);
    int last_snap_nlive = -1;

    for (int step = 0; step < max_steps && !beam.empty(); step++) {
        if (nowSec() >= beam_deadline) break;

        std::vector<BeamState> next_beam;
        next_beam.reserve(beam.size() * branch_k);

        for (size_t bi = 0; bi < beam.size(); bi++) {
            if (bi > 0 && nowSec() >= beam_deadline) break;
            BeamState &st = beam[bi];
            int rem_cnt = __builtin_popcountll(st.U_mask);
            if (rem_cnt == 0) {
                std::vector<Instr> cand = st.prog;
                pruneDead(cand);
                if (best_prog.empty() || cand.size() < best_prog.size()) best_prog.swap(cand);
                continue;
            }
            if ((int)st.prog.size() >= len_cutoff) continue;

            if (rem_cnt <= 3) {
                BeamState closed = st;
                closer.closeAllArborescence(closed, F);
                pruneDead(closed.prog);
                if (best_prog.empty() || closed.prog.size() < best_prog.size()) best_prog.swap(closed.prog);
                continue;
            }

            // Snapshot close-all once backbone is rich
            if (bi == 0 && (st.n_live == 36 || st.n_live == 41 || st.n_live == 44)) {
                if (st.n_live != last_snap_nlive) {
                    last_snap_nlive = st.n_live;
                    BeamState snap = st;
                    closer.closeAllArborescence(snap, F);
                    pruneDead(snap.prog);
                    if (best_prog.empty() || snap.prog.size() < best_prog.size()) best_prog.swap(snap.prog);
                }
            }

            if (st.stall > 6 && st.n_live >= 24) {
                if (bi == 0) {
                    BeamState snap = st;
                    closer.closeAllArborescence(snap, F);
                    pruneDead(snap.prog);
                    if (best_prog.empty() || snap.prog.size() < best_prog.size()) best_prog.swap(snap.prog);
                }
                BeamState bridged = st;
                closer.closeCheapestTarget(bridged, F);
                completeImmediate(bridged, F);
                bridged.stall = 0;
                double rsum = quickRemEst(bridged, F);
                bridged.best_rem_sum = rsum;
                bridged.rank_score = (double)bridged.prog.size() + 0.9 * rsum;
                if (bridged.U_mask == 0) {
                    pruneDead(bridged.prog);
                    if (best_prog.empty() || bridged.prog.size() < best_prog.size()) best_prog.swap(bridged.prog);
                } else {
                    next_beam.push_back(std::move(bridged));
                }
                continue;
            }

            evaluateState(st, F, ev, rng, eff_jitter);
            int np1 = (int)ev.p1_list.size();
            if (np1 == 0) {
                BeamState closed = st;
                closer.closeAllArborescence(closed, F);
                pruneDead(closed.prog);
                if (best_prog.empty() || closed.prog.size() < best_prog.size()) best_prog.swap(closed.prog);
                continue;
            }

            std::vector<int> order(np1);
            std::iota(order.begin(), order.end(), 0);
            int K = std::min(np1, branch_k);
            std::partial_sort(order.begin(), order.begin() + K, order.end(),
                              [&](int a, int b) { return ev.scores[a] > ev.scores[b]; });

            uint64_t prev_U = st.U_mask;
            uint64_t prev_M = st.M_mask;
            for (int c_idx = 0; c_idx < K; c_idx++) {
                const P1Entry &e = ev.p1_list[order[c_idx]];
                BeamState child = st;
                bool reused = false;
                int d = chooseDestReg(child, reused);
                emitInstr(child, F, e.op, e.i, e.j, (uint8_t)d, e.val);
                completeImmediate(child, F);

                if (child.U_mask == 0) {
                    pruneDead(child.prog);
                    if (best_prog.empty() || child.prog.size() < best_prog.size()) best_prog.swap(child.prog);
                    continue;
                }

                double rsum = quickRemEst(child, F);
                if (child.U_mask != prev_U || child.M_mask != prev_M ||
                    rsum + 0.05 < child.best_rem_sum || child.n_live < 24) {
                    child.stall = 0;
                    if (rsum < child.best_rem_sum) child.best_rem_sum = rsum;
                } else {
                    child.stall++;
                }
                child.rank_score = (double)child.prog.size() + 0.9 * rsum;
                next_beam.push_back(std::move(child));
            }
        }

        if (next_beam.empty()) break;

        std::sort(next_beam.begin(), next_beam.end(),
                  [](const BeamState &a, const BeamState &b) { return a.rank_score < b.rank_score; });

        std::vector<BeamState> pruned;
        pruned.reserve(beam_width);
        std::unordered_set<u64> seen;
        seen.reserve(next_beam.size() * 2 + 16);
        for (auto &cand : next_beam) {
            u64 key = splitmix64(cand.U_mask) ^ liveSetHash(cand.R);
            if (seen.insert(key).second) {
                pruned.push_back(std::move(cand));
                if ((int)pruned.size() >= beam_width) break;
            }
        }
        beam.swap(pruned);
    }

    if (!beam.empty()) {
        BeamState closed = beam[0];
        closer.closeAllArborescence(closed, F);
        pruneDead(closed.prog);
        if (best_prog.empty() || closed.prog.size() < best_prog.size()) best_prog.swap(closed.prog);
    }
    return best_prog;
}

static std::vector<u64> valueSet(const std::vector<Instr> &prog) {
    u64 R[NR];
    memset(R, 0, sizeof(R));
    for (size_t i = 0; i < STARTS.size(); i++) R[i] = STARTS[i];
    std::vector<u64> vals;
    vals.reserve(prog.size());
    for (const auto &ins : prog) {
        u64 out = 0;
        applyOp(ins.op, R[ins.i], R[ins.j], out);
        R[ins.d] = out;
        vals.push_back(out);
    }
    std::sort(vals.begin(), vals.end());
    vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
    return vals;
}

static double jaccard(const std::vector<u64> &a, const std::vector<u64> &b) {
    size_t i = 0, j = 0, inter = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) { inter++; i++; j++; }
        else if (a[i] < b[j]) i++;
        else j++;
    }
    size_t uni = a.size() + b.size() - inter;
    return uni ? (double)inter / (double)uni : 1.0;
}

int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    const char *env_cpu = std::getenv("VW_CPU");
    USE_CPU = (env_cpu && std::atoi(env_cpu) != 0);

    double secs_budget = 3.0;
    u64 base_seed = 0;
    int beam_width = 14;
    int branch_k = 6;
    double jitter = 0.35;
    int multi_out = 0;

    std::vector<std::string> pos;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--multi-out" && i + 1 < argc) {
            multi_out = std::atoi(argv[++i]);
        } else {
            pos.push_back(arg);
        }
    }
    if (pos.size() >= 1) secs_budget = std::atof(pos[0].c_str());
    if (pos.size() >= 2) base_seed = std::strtoull(pos[1].c_str(), nullptr, 10);
    if (pos.size() >= 3) beam_width = std::max(1, std::atoi(pos[2].c_str()));
    if (pos.size() >= 4) branch_k = std::max(1, std::atoi(pos[3].c_str()));
    if (pos.size() >= 5) jitter = std::atof(pos[4].c_str());

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string pid;
        ss >> pid >> LIMIT;
        int ns = 0;
        ss >> ns;
        STARTS.resize(ns);
        for (int i = 0; i < ns; i++) ss >> STARTS[i];
        ss >> NT;
        TARGETS.resize(NT);
        for (int i = 0; i < NT; i++) ss >> TARGETS[i];

        double t_start = nowSec();
        double t_end = t_start + secs_budget;

        // Phase 0: Blank-slate relation & divisor arborescence discovery (< 15ms)
        DiscoveryData disc = discoverArborescence();
        double t_disc = nowSec() - t_start;

        struct Sol {
            std::vector<Instr> prog;
            std::vector<u64> vset;
        };
        std::vector<Sol> pool;

        int target_attempts = (multi_out > 0) ? std::max(multi_out + 2, 6) : 1000000;
        int attempt = 0;
        while (attempt < target_attempts) {
            double now = nowSec();
            if (attempt > 0 && now + 0.08 >= t_end) break;
            double attempt_deadline = t_end;
            if (multi_out > 0) {
                double rem_t = std::max(0.10, t_end - now);
                int rem_a = std::max(1, target_attempts - attempt);
                attempt_deadline = std::min(t_end, now + rem_t / rem_a);
            } else {
                double slice = std::max(0.75, secs_budget / 4.0);
                attempt_deadline = std::min(t_end, now + slice);
            }

            u64 sd = base_seed + (u64)attempt;
            double cur_jitter = jitter;
            if (sd > 0) {
                static constexpr double JMULT[8] = {0.5, 1.0, 1.6, 2.2, 0.8, 1.4, 2.5, 1.2};
                cur_jitter = jitter * JMULT[attempt % 8];
            }
            // Last attempt (or every 4th in single-out mode) is a pure-Hcub + G_hubs fallback seed!
            bool pure_hcub = (multi_out > 0) ? (attempt == target_attempts - 1) : ((attempt % 4) == 3);
            SelectedForest forest = selectForest(disc, (attempt == 0 && base_seed == 0) ? 0ULL : sd,
                                                 cur_jitter, pure_hcub);

            int cutoff = 4096;
            if (multi_out == 0 && !pool.empty()) {
                cutoff = (int)pool[0].prog.size() + 8;
            }
            auto prog = runBeamAttempt(forest, sd, beam_width, branch_k, cur_jitter, attempt_deadline, cutoff);
            if (!prog.empty() && verifyProg(prog)) {
                auto vs = valueSet(prog);
                pool.push_back({std::move(prog), std::move(vs)});
                if (multi_out == 0 && pool.size() > 1) {
                    if (pool.back().prog.size() < pool[0].prog.size()) {
                        std::swap(pool[0], pool.back());
                    }
                    pool.pop_back();
                }
            }
            attempt++;
            if (multi_out == 0 && nowSec() >= t_end) break;
        }

        // Fallback safety if somehow pool is empty
        if (pool.empty()) {
            SelectedForest forest = selectForest(disc, 0, 0.0, true);
            BeamState st;
            memset(st.R, 0, sizeof(st.R));
            memset(st.evict_prio, 1, sizeof(st.evict_prio));
            memset(st.pin_refcnt, 0, sizeof(st.pin_refcnt));
            memset(st.last_write, 0, sizeof(st.last_write));
            memset(st.target_reg, -1, sizeof(st.target_reg));
            memset(st.hub_reg, -1, sizeof(st.hub_reg));
            memset(st.child_rem, 0, sizeof(st.child_rem));
            memset(st.hub_rem, 0, sizeof(st.hub_rem));
            for (int ti = 0; ti < NT; ti++) st.child_rem[ti] = forest.init_child_cnt[ti];
            for (size_t h = 0; h < forest.hubs.size(); h++) st.hub_rem[h] = forest.init_hub_uses[h];
            st.n_live = 0;
            st.n_pinned = 0;
            for (size_t i = 0; i < STARTS.size(); i++) { st.R[i] = STARTS[i]; st.n_live++; }
            st.U_mask = (NT == 64) ? ~0ULL : ((1ULL << NT) - 1ULL);
            st.M_mask = (forest.M_vals.size() == 64) ? ~0ULL : ((1ULL << forest.M_vals.size()) - 1ULL);
            completeImmediate(st, forest);
            CloserCtx closer;
            closer.closeAllArborescence(st, forest);
            pruneDead(st.prog);
            auto vs = valueSet(st.prog);
            pool.push_back({std::move(st.prog), std::move(vs)});
        }

        double elapsed = nowSec() - t_start;
        if (multi_out <= 0) {
            const auto &best = pool[0].prog;
            fprintf(stderr, "%s len %zu attempts %d hubs %zu disc %.3fs time %.3fs\n",
                    pid.c_str(), best.size(), attempt, disc.G_hubs.size(), t_disc, elapsed);
            printf("%s %zu", pid.c_str(), best.size());
            for (const auto &ins : best) {
                printf(" %c %d %d %d", ins.op, (int)ins.i, (int)ins.j, (int)ins.d);
            }
            printf("\n");
            fflush(stdout);
        } else {
            std::sort(pool.begin(), pool.end(),
                      [](const Sol &a, const Sol &b) { return a.prog.size() < b.prog.size(); });
            std::vector<int> chosen;
            for (size_t i = 0; i < pool.size() && (int)chosen.size() < multi_out; i++) {
                bool dup = false;
                for (int c : chosen) {
                    if (jaccard(pool[i].vset, pool[c].vset) > 0.999) { dup = true; break; }
                }
                if (!dup) chosen.push_back((int)i);
            }
            for (size_t i = 0; i < pool.size() && (int)chosen.size() < multi_out; i++) {
                if (std::find(chosen.begin(), chosen.end(), (int)i) == chosen.end()) {
                    chosen.push_back((int)i);
                }
            }
            fprintf(stderr, "%s multi %zu/%zu best %zu worst %zu hubs %zu disc %.3fs time %.3fs\n",
                    pid.c_str(), chosen.size(), pool.size(), pool[chosen.front()].prog.size(),
                    pool[chosen.back()].prog.size(), disc.G_hubs.size(), t_disc, elapsed);
            for (int idx : chosen) {
                const auto &p = pool[idx].prog;
                printf("%s %zu", pid.c_str(), p.size());
                for (const auto &ins : p) {
                    printf(" %c %d %d %d", ins.op, (int)ins.i, (int)ins.j, (int)ins.d);
                }
                printf("\n");
            }
            fflush(stdout);
        }
    }
    return 0;
}
