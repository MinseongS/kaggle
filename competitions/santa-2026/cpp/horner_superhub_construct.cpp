// Santa 2026 — Pure Blank-Slate 2-Stage Horner Reverse-Peel & Steiner Super-Hub Arborescence Constructor
// Pure blank-slate C++20 multi-target generator: reads ONLY (starts, targets, value_limit) from stdin.
// NEVER reads external solutions. Enforces n_live <= 48 invariant inside every beam/closer state (schedFail == 0).
//
// Phase 0a: Extended small toolkit S_2 (<= 4096, <= 2^18) + 1/2-stage reverse Horner & rational lift peel
//           + O(N log N) sorted sliding-window collision detection for 2-stage Horner edges, rational-div edges,
//           non-target Steiner super-hubs (MAX_HUBS = 14), shift-gcd edges, and 2-parent linear edges ([-8..8]).
// Phase 0b: Interval Max-Clique dynamic pin forest selection (max concurrent_pins[t] <= 24, no static MAX_PAR_PINS=8 cap).
// Phase 1:  Parent/hub-pinned n_live <= 48 multi-goal Hcub beam search with immediate cascade for all edge kinds
//           (EDGE_HORNER2, EDGE_RATIONAL_DIV, EDGE_STEINER_HUB, EDGE_SINGLE, EDGE_PAIR, EDGE_ROOT_DIV)
//           and preservation of completed target registers while n_live < 42.
// Phase 2:  Joint Quotient Super-Hub promotion pass (promoteSteinerSuperHubs, up to 6 rounds) + priority bilinear
//           hub-target closing (m * |H +- T_done| +- delta) + topological-order arborescence closer + pruneDead + verifyProg.
//
// CLI: bin/horner_superhub_construct <secs_budget> <seed> [beam_width=16] [branch_k=7] [jitter=0.35] [--multi-out K]
// Input (stdin):   pid limit ns s1..sns nt t1..tnt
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
static constexpr int MAX_CONCURRENT_PINS = 24; // Always keep >= 24 unpinned working registers
static constexpr int MAX_HUBS = 14;
static constexpr int MAX_ACTIVE_HUBS = 24;     // Up to 14 Phase-0 hubs + up to 6 Phase-2 promoted hubs
static constexpr u64 S2_MAX_VAL = (1ULL << 18);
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
static std::unordered_set<u64> TARGET_SET;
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
    for (int pass = 0; pass < 4; pass++) {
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
// Phase 0a: Extended Small Toolkit S_2 + 2-Stage Horner Reverse Peel &
//           Steiner Super-Hub Discovery (discoverHornerSuperHubForest)
// =====================================================================
enum EdgeKind : uint8_t {
    EDGE_ROOT = 0,         // Direct target T_j
    EDGE_ROOT_DIV = 1,     // T_j = hub * (T_j / hub)
    EDGE_SINGLE = 2,       // T_j = d * (qp * T_i +- rp)
    EDGE_PAIR = 3,         // T_j = (a * T_i + b * T_k) +- r, a,b in [-8..8]\{0}
    EDGE_HORNER2 = 4,      // T_j = m1 * (m2 * (c0 * T_i + s0 * d0) + s2 * d2) + s1 * d1  (T_i < T_j)
    EDGE_RATIONAL_DIV = 5, // T_j = (m1 * (m2 * (c0 * T_i + s0 * d0) + s2 * d2) + s1 * d1) / c_div  (T_i < T_j, c_div > 1)
    EDGE_STEINER_HUB = 6   // T_j = (m1 * (m2 * (H + s0 * d0) + s2 * d2) + s1 * d1) / c_div  (H = hubs[hub_idx])
};

struct TargetEdge {
    EdgeKind kind = EDGE_ROOT;
    int par1 = -1;       // original target index of parent 1
    int par2 = -1;       // original target index of parent 2 (EDGE_PAIR)
    int hub_idx = -1;    // index into G_hubs / F.hubs
    // EDGE_SINGLE / EDGE_ROOT_DIV / EDGE_PAIR fields
    u64 d = 1;           // pre-shift factor (1 or gcd(q, r) or hub)
    u64 qp = 1;          // reduced quotient (q / d) or T_j / hub
    u64 rp = 0;          // reduced remainder (r / d) or pair remainder r
    char sign = '+';     // '+' or '-'
    int8_t ca = 0;       // coeff a in [-8..8] for EDGE_PAIR
    int8_t cb = 0;       // coeff b in [-8..8] for EDGE_PAIR
    // EDGE_HORNER2 / EDGE_RATIONAL_DIV / EDGE_STEINER_HUB fields:
    // T_j = (m1 * (m2 * (c0 * base + s0 * d0) + s2 * d2) + s1 * d1) / c_div
    u64 c0 = 1;
    u64 d0 = 0;
    u64 m2 = 1;
    u64 d2 = 0;
    u64 m1 = 1;
    u64 d1 = 0;
    u64 c_div = 1;
    int8_t s0 = +1;
    int8_t s2 = +1;
    int8_t s1 = +1;
    double base_cost = 0.0;
};

struct GoalItem {
    u64 val;
    double weight;
    int8_t is_hub;   // hub index >= 0 if G_hub, else -1
    int8_t is_tgt;   // target index >= 0 if raw target, else -1
};

// Verify forward Horner/Rational/Steiner chain exactness & LIMIT safety
static inline bool verifyHornerChain(u64 base_val, const TargetEdge &e, u64 expected_tj) {
    u64 x = base_val;
    if (e.c0 > 1) {
        if (!applyOp('*', x, e.c0, x)) return false;
    }
    if (e.d0 > 0) {
        if (!applyOp(e.s0 > 0 ? '+' : '-', x, e.d0, x)) return false;
    }
    if (e.m2 > 1) {
        if (!applyOp('*', x, e.m2, x)) return false;
    }
    if (e.d2 > 0) {
        if (!applyOp(e.s2 > 0 ? '+' : '-', x, e.d2, x)) return false;
    }
    if (e.m1 > 1) {
        if (!applyOp('*', x, e.m1, x)) return false;
    }
    if (e.d1 > 0) {
        if (!applyOp(e.s1 > 0 ? '+' : '-', x, e.d1, x)) return false;
    }
    if (e.c_div > 1) {
        if (!applyOp('/', x, e.c_div, x)) return false;
    }
    return x == expected_tj;
}

struct DiscoveryData {
    std::unordered_map<u64, uint8_t> small_cost; // <= 2^18 exact min-op toolkit S_2 (|S_2| <= 4096)
    std::vector<u64> M_mult;                     // S_2 \cap [2, 8192], |M| <= 650
    std::vector<int> topo_order;                 // original target indices sorted ascending by TARGETS[ti]
    std::vector<int> topo_pos;                   // topo_pos[ti] = index in topo_order
    std::vector<u64> G_hubs;                     // up to MAX_HUBS=14 selected Steiner/divisor hubs
    std::vector<int> G_hits;                     // hit count per hub
    std::vector<uint8_t> G_is_steiner;           // 1 if promoted via Steiner super-hub peel, 0 if GCD/shift
    std::vector<std::vector<TargetEdge>> cand_edges; // per original target index ti
    std::vector<double> root_cost;               // calibrated convex bit-cost per ti

    inline double convexBitCost(u64 v) const {
        if (v == 0) return 0.0;
        if (v <= S2_MAX_VAL) {
            auto it = small_cost.find(v);
            if (it != small_cost.end()) return (double)it->second;
        }
        double b = log2Fast(v + 1);
        if (b <= 8.0) return 0.80 + 0.18 * b;
        if (b <= 14.0) return 2.24 + 0.22 * (b - 8.0);
        if (b <= 22.0) return 3.56 + 0.25 * (b - 14.0);
        if (b <= 32.0) return 5.56 + 0.26 * (b - 22.0);
        return 8.16 + 0.30 * (b - 32.0);
    }

    // Calibrated constant cost inside Horner/Steiner/Single edges (mild sharing discount ONLY for genuine S_2 constants)
    inline double amortConstCost(u64 v) const {
        if (v == 0) return 0.0;
        if (v <= S2_MAX_VAL) {
            auto it = small_cost.find(v);
            if (it != small_cost.end()) {
                static constexpr double AM[6] = {0.0, 0.60, 1.30, 2.10, 3.00, 3.80};
                return AM[std::min<int>(5, it->second)];
            }
        }
        return convexBitCost(v);
    }

    inline bool inS2(u64 v) const {
        return v <= S2_MAX_VAL && small_cost.find(v) != small_cost.end();
    }

    static inline int smallMulOps(int abs_c) {
        static constexpr int OPS[9] = {0, 0, 1, 2, 2, 3, 3, 4, 3};
        return (abs_c >= 0 && abs_c <= 8) ? OPS[abs_c] : 5;
    }
};

struct SelectedForest {
    std::vector<int> topo_order;
    std::vector<int> topo_pos;
    std::vector<u64> hubs;
    std::vector<TargetEdge> edge;
    std::vector<uint8_t> init_child_cnt;
    std::vector<uint8_t> init_hub_uses;
    std::vector<std::vector<int>> children;
    std::vector<GoalItem> M_vals;
    const DiscoveryData *disc = nullptr;
    int max_concurrent_pins = 0;
    bool is_pure_hcub = false;
};

struct RevEntry {
    u64 val;
    int16_t tgt;
    uint8_t kind;   // 0: c*T_j, 1: 1-stage Horner, 2: 2-stage Horner
    uint8_t c_div;
    int8_t s1, s2;
    u64 m1, d1;
    u64 m2, d2;
    float est_ops;
};

static DiscoveryData discoverHornerSuperHubForest() {
    DiscoveryData D;
    // 0a-1) Build extended small toolkit S_2 subset [1, 2^18], |S_2| <= 4096
    D.small_cost.reserve(8192);
    for (u64 s : STARTS) {
        if (s >= 1 && s <= S2_MAX_VAL) D.small_cost[s] = 0;
    }
    if (D.small_cost.find(1) == D.small_cost.end()) {
        D.small_cost[1] = 1; // s0 / s0
    }

    auto collectLayer = [&](uint8_t max_c) {
        std::vector<u64> v;
        for (const auto &kv : D.small_cost) {
            if (kv.second <= max_c) v.push_back(kv.first);
        }
        std::sort(v.begin(), v.end());
        return v;
    };

    auto applyPairInsert = [&](u64 a, u64 b, uint8_t c, std::vector<std::pair<u64, uint8_t>> &buf) {
        auto pushV = [&](u64 v) {
            if (v >= 1 && v <= S2_MAX_VAL) buf.push_back({v, c});
        };
        if (a + b <= S2_MAX_VAL) pushV(a + b);
        if ((u128)a * b <= S2_MAX_VAL) pushV(a * b);
        if (a > b) {
            pushV(a - b);
            if (a % b == 0) pushV(a / b);
        } else if (b > a) {
            pushV(b - a);
            if (b % a == 0) pushV(b / a);
        }
    };

    auto commitBuf = [&](std::vector<std::pair<u64, uint8_t>> &buf, size_t cap) {
        std::sort(buf.begin(), buf.end(), [](const auto &x, const auto &y) {
            if (x.second != y.second) return x.second < y.second;
            return x.first < y.first;
        });
        for (const auto &[v, c] : buf) {
            auto it = D.small_cost.find(v);
            if (it != D.small_cost.end()) {
                if (c < it->second) it->second = c;
            } else if (D.small_cost.size() < cap) {
                D.small_cost[v] = c;
            }
        }
        buf.clear();
    };

    std::vector<std::pair<u64, uint8_t>> buf;
    buf.reserve(16384);

    // Cost 1: op(S_0, S_0)
    std::vector<u64> L0 = collectLayer(0);
    for (size_t i = 0; i < L0.size(); i++) {
        for (size_t j = i; j < L0.size(); j++) {
            applyPairInsert(L0[i], L0[j], 1, buf);
        }
    }
    commitBuf(buf, 4096);

    // Cost 2: op(L1, L0) + op(a, a) for a in L1
    std::vector<u64> L1 = collectLayer(1);
    for (u64 a : L1) {
        uint8_t ca = D.small_cost[a];
        if (a + a <= S2_MAX_VAL) buf.push_back({a + a, (uint8_t)(ca + 1)});
        if ((u128)a * a <= S2_MAX_VAL) buf.push_back({a * a, (uint8_t)(ca + 1)});
        for (u64 b : L0) {
            applyPairInsert(a, b, (uint8_t)(ca + 1), buf);
        }
    }
    commitBuf(buf, 4096);

    // Cost 3a: op(L1, L1) — captures products like 644 = 23*28, 741 = 19*39!
    for (size_t i = 0; i < L1.size(); i++) {
        if (D.small_cost[L1[i]] != 1) continue;
        for (size_t j = i + 1; j < L1.size(); j++) {
            if (D.small_cost[L1[j]] != 1) continue;
            applyPairInsert(L1[i], L1[j], 3, buf);
        }
    }
    commitBuf(buf, 4096);

    // Cost 3b: op(L2, L0) + op(a, a) for a in L2
    std::vector<u64> L2 = collectLayer(2);
    for (u64 a : L2) {
        if (D.small_cost[a] != 2) continue;
        if (a + a <= S2_MAX_VAL) buf.push_back({a + a, 3});
        if ((u128)a * a <= S2_MAX_VAL) buf.push_back({a * a, 3});
        for (u64 b : L0) {
            applyPairInsert(a, b, 3, buf);
        }
    }
    commitBuf(buf, 4096);

    // For sparse 2-start puzzles (e.g. scored_0764), expand cost 4 = op(L2, L1) up to 3072 entries
    if (D.small_cost.size() < 1500) {
        for (u64 a : L2) {
            if (D.small_cost[a] != 2) continue;
            for (u64 b : L1) {
                if (D.small_cost[b] != 1) continue;
                applyPairInsert(a, b, 4, buf);
            }
        }
        commitBuf(buf, 3072);
    }

    // Build M = S_2 \cap [2, 8192] (|M| <= 650), sorted by (cost, val)
    {
        std::vector<std::pair<uint8_t, u64>> m_cand;
        for (const auto &kv : D.small_cost) {
            if (kv.first >= 2 && kv.first <= 8192) {
                m_cand.push_back({kv.second, kv.first});
            }
        }
        std::sort(m_cand.begin(), m_cand.end());
        if (m_cand.size() > 650) m_cand.resize(650);
        D.M_mult.reserve(m_cand.size());
        for (const auto &[c, v] : m_cand) D.M_mult.push_back(v);
    }
    std::vector<u64> M2;
    for (u64 m : D.M_mult) {
        if (m >= 2 && m <= 2048) M2.push_back(m);
    }
    if (M2.size() > 360) M2.resize(360);

    // Build C_div = {1..16} U (S_1 \cap [2, 64])
    std::vector<u64> C_div;
    for (u64 sd = 1; sd <= 16; sd++) C_div.push_back(sd);
    for (u64 v : L1) {
        if (v >= 2 && v <= 64) C_div.push_back(v);
    }
    std::sort(C_div.begin(), C_div.end());
    C_div.erase(std::unique(C_div.begin(), C_div.end()), C_div.end());
    if (C_div.size() > 36) C_div.resize(36);

    // Build combined 1-stage peel multiplier set: M_mult U [2..1024]
    std::vector<u64> M1_all = D.M_mult;
    for (u64 m = 2; m <= 1024; m++) M1_all.push_back(m);
    std::sort(M1_all.begin(), M1_all.end());
    M1_all.erase(std::unique(M1_all.begin(), M1_all.end()), M1_all.end());

    // Topological order: strictly ascending target values
    D.topo_order.resize(NT);
    std::iota(D.topo_order.begin(), D.topo_order.end(), 0);
    std::sort(D.topo_order.begin(), D.topo_order.end(),
              [](int a, int b) {
                  if (TARGETS[a] != TARGETS[b]) return TARGETS[a] < TARGETS[b];
                  return a < b;
              });
    D.topo_pos.resize(NT, 0);
    for (int p = 0; p < NT; p++) D.topo_pos[D.topo_order[p]] = p;

    D.cand_edges.resize(NT);
    D.root_cost.resize(NT, 0.0);
    for (int j = 0; j < NT; j++) D.root_cost[j] = D.convexBitCost(TARGETS[j]);

    // 0a-2) Collect Reverse 2-Stage Horner & Rational Lift Entries
    std::vector<RevEntry> rev_all;
    rev_all.reserve(NT * 1500);

    for (int j = 0; j < NT; j++) {
        u64 tj = TARGETS[j];
        float rc_j = (float)D.root_cost[j];

        // (1) Rational lift: c * T_j
        for (u64 c : C_div) {
            if ((u128)c * tj > LIMIT) continue;
            float eops = (c == 1) ? 0.0f : ((float)D.amortConstCost(c) + 1.0f);
            rev_all.push_back({c * tj, (int16_t)j, 0, (uint8_t)c, +1, +1, 1, 0, 1, 0, eops});
        }

        // (2) 1-stage Horner peel: T_j = m1 * H1 + s1 * d1
        std::vector<RevEntry> h1_list;
        h1_list.reserve(768);
        for (u64 m1 : M1_all) {
            if (m1 >= tj) continue;
            bool m1_in_s2 = D.inS2(m1);
            float cm1 = (float)D.amortConstCost(m1);
            u64 q0 = tj / m1;
            for (u64 q = q0; q <= q0 + 1; q++) {
                if (q < 2 || (u128)m1 * q > LIMIT) continue;
                u64 prod = m1 * q;
                u64 d1 = (tj >= prod) ? (tj - prod) : (prod - tj);
                int8_t s1 = (tj >= prod) ? +1 : -1;
                bool ok_d1 = m1_in_s2 ? (d1 == 0 || D.inS2(d1))
                                      : (d1 == 0 || (d1 <= 16 && D.inS2(d1)));
                if (ok_d1) {
                    float eops = cm1 + 1.0f + (d1 > 0 ? ((float)D.amortConstCost(d1) + 1.0f) : 0.0f);
                    if (eops < rc_j + 0.8f) {
                        h1_list.push_back({q, (int16_t)j, 1, 1, s1, +1, m1, d1, 1, 0, eops});
                    }
                }
            }
        }
        // Keep best entry per unique H1 value
        std::sort(h1_list.begin(), h1_list.end(), [](const RevEntry &a, const RevEntry &b) {
            if (a.val != b.val) return a.val < b.val;
            return a.est_ops < b.est_ops;
        });
        std::vector<RevEntry> h1_uniq;
        h1_uniq.reserve(h1_list.size());
        for (const auto &e : h1_list) {
            if (h1_uniq.empty() || h1_uniq.back().val != e.val) h1_uniq.push_back(e);
        }
        for (const auto &e : h1_uniq) rev_all.push_back(e);

        // (3) 2-stage Horner peel on top 96 lowest-cost H1 entries
        std::sort(h1_uniq.begin(), h1_uniq.end(), [](const RevEntry &a, const RevEntry &b) {
            if (a.est_ops != b.est_ops) return a.est_ops < b.est_ops;
            return a.d1 < b.d1;
        });
        int top_h1 = std::min((int)h1_uniq.size(), 96);
        std::vector<RevEntry> h2_list;
        h2_list.reserve(1024);
        for (int idx = 0; idx < top_h1; idx++) {
            const RevEntry &e1 = h1_uniq[idx];
            if (e1.val < 32) continue;
            for (u64 m2 : M2) {
                if (m2 >= e1.val) continue;
                float cm2 = (float)D.amortConstCost(m2);
                u64 q0 = e1.val / m2;
                for (u64 q = q0; q <= q0 + 1; q++) {
                    if (q < 8 || (u128)m2 * q > LIMIT) continue;
                    u64 prod = m2 * q;
                    u64 d2 = (e1.val >= prod) ? (e1.val - prod) : (prod - e1.val);
                    int8_t s2 = (e1.val >= prod) ? +1 : -1;
                    if (d2 == 0 || D.inS2(d2)) {
                        float eops = e1.est_ops + cm2 + 1.0f + (d2 > 0 ? ((float)D.amortConstCost(d2) + 1.0f) : 0.0f);
                        if (eops < rc_j - 0.50f) {
                            h2_list.push_back({q, (int16_t)j, 2, 1, e1.s1, s2, e1.m1, e1.d1, m2, d2, eops});
                        }
                    }
                }
            }
        }
        // Deduplicate & cap H2 per target at 1200 lowest est_ops
        std::sort(h2_list.begin(), h2_list.end(), [](const RevEntry &a, const RevEntry &b) {
            if (a.val != b.val) return a.val < b.val;
            return a.est_ops < b.est_ops;
        });
        std::vector<RevEntry> h2_uniq;
        h2_uniq.reserve(std::min((size_t)1200, h2_list.size()));
        for (const auto &e : h2_list) {
            if (h2_uniq.empty() || h2_uniq.back().val != e.val) h2_uniq.push_back(e);
        }
        if (h2_uniq.size() > 1200) {
            std::partial_sort(h2_uniq.begin(), h2_uniq.begin() + 1200, h2_uniq.end(),
                              [](const RevEntry &a, const RevEntry &b) { return a.est_ops < b.est_ops; });
            h2_uniq.resize(1200);
        }
        for (const auto &e : h2_uniq) rev_all.push_back(e);
    }

    // 0a-3) Sort rev_all by val ascending & O(N log N) sliding window collision detection
    std::sort(rev_all.begin(), rev_all.end(), [](const RevEntry &a, const RevEntry &b) {
        if (a.val != b.val) return a.val < b.val;
        if (a.kind != b.kind) return a.kind < b.kind;
        return a.est_ops < b.est_ops;
    });

    const int NRV = (int)rev_all.size();
    constexpr u64 SLIDE_MAX_DELTA = 16384ULL;

    // Candidate Steiner super-hubs discovered from multi-target collisions
    struct SteinerHit {
        int tgt;
        TargetEdge edge;
        double savings;
    };
    struct SteinerHubCand {
        u64 val;
        double net_gain;
        int reach;
        std::vector<SteinerHit> hits;
    };
    std::vector<SteinerHubCand> steiner_cands;
    std::unordered_set<u64> tested_hub_vals;
    tested_hub_vals.reserve(16384);

    auto makeEdgeFromRev = [&](int par_tgt, int hub_idx, u64 c0, u64 d0, int8_t s0, const RevEntry &er, double cost) {
        TargetEdge e;
        if (hub_idx >= 0) {
            e.kind = EDGE_STEINER_HUB;
            e.hub_idx = hub_idx;
        } else if (er.c_div > 1) {
            e.kind = EDGE_RATIONAL_DIV;
            e.par1 = par_tgt;
        } else {
            e.kind = EDGE_HORNER2;
            e.par1 = par_tgt;
        }
        e.c0 = c0;
        e.d0 = d0;
        e.s0 = s0;
        e.m2 = er.m2;
        e.d2 = er.d2;
        e.s2 = er.s2;
        e.m1 = er.m1;
        e.d1 = er.d1;
        e.s1 = er.s1;
        e.c_div = er.c_div;
        e.base_cost = cost;
        return e;
    };

    // Sliding window pass: (i) directed 2-stage Horner & Rational-Div target->target edges,
    //                      (ii) non-target Steiner super-hub H* promotion
    for (int a = 0; a < NRV; a++) {
        const RevEntry &ea = rev_all[a];
        u64 va = ea.val;
        u64 max_d = std::min(SLIDE_MAX_DELTA, va >> 2);

        // (i) Forward pair scan [a+1 ..] within max_d (capped at 48 steps)
        int steps = 0;
        for (int b = a + 1; b < NRV && steps < 48; b++, steps++) {
            const RevEntry &eb = rev_all[b];
            u64 delta = eb.val - va;
            if (delta > max_d) break;
            if (ea.tgt == eb.tgt) continue;
            if (!(delta == 0 || D.inS2(delta))) continue;

            double dcost = (delta == 0) ? 0.0 : (D.amortConstCost(delta) + 1.0);
            // Case 1: ea is raw/lifted target T_i -> eb is child T_j (T_i < T_j)
            if (ea.kind == 0 && TARGETS[ea.tgt] < TARGETS[eb.tgt]) {
                double c0_cost = (ea.c_div > 1) ? (D.amortConstCost(ea.c_div) + 1.0) : 0.0;
                double tot = c0_cost + dcost + (double)eb.est_ops + 0.30;
                if (tot < D.root_cost[eb.tgt] + 0.3) {
                    TargetEdge e = makeEdgeFromRev(ea.tgt, -1, ea.c_div, delta, +1, eb, tot);
                    if (verifyHornerChain(TARGETS[ea.tgt], e, TARGETS[eb.tgt])) {
                        D.cand_edges[eb.tgt].push_back(e);
                    }
                }
            }
            // Case 2: eb is raw/lifted target T_i -> ea is child T_j (T_i < T_j)
            if (eb.kind == 0 && TARGETS[eb.tgt] < TARGETS[ea.tgt]) {
                double c0_cost = (eb.c_div > 1) ? (D.amortConstCost(eb.c_div) + 1.0) : 0.0;
                double tot = c0_cost + dcost + (double)ea.est_ops + 0.30;
                if (tot < D.root_cost[ea.tgt] + 0.3) {
                    TargetEdge e = makeEdgeFromRev(eb.tgt, -1, eb.c_div, delta, -1, ea, tot);
                    if (verifyHornerChain(TARGETS[eb.tgt], e, TARGETS[ea.tgt])) {
                        D.cand_edges[ea.tgt].push_back(e);
                    }
                }
            }
        }

        // (ii) Evaluate va as a non-target Steiner Super-Hub H* if va >= 4096 and not a target/start
        if (va >= 4096 && (ea.kind == 1 || ea.c_div > 1) &&
            TARGET_SET.find(va) == TARGET_SET.end() &&
            tested_hub_vals.insert(va).second) {
            u64 h_max_d = std::min<u64>(2048ULL, va >> 2);
            // Expand left & right around index a
            int lo = a;
            while (lo > 0 && a - lo < 36 && va - rev_all[lo - 1].val <= h_max_d) lo--;
            int hi = a;
            while (hi + 1 < NRV && hi - a < 36 && rev_all[hi + 1].val - va <= h_max_d) hi++;

            // Best edge per distinct target in window [lo, hi]
            double best_save[64];
            int best_idx[64];
            for (int t = 0; t < NT; t++) { best_save[t] = -1e9; best_idx[t] = -1; }
            uint64_t hit_mask = 0;

            for (int k = lo; k <= hi; k++) {
                const RevEntry &ek = rev_all[k];
                if (ek.kind >= 2) continue; // Only 0/1-stage exact peel for high-SNR Steiner super-hubs
                u64 delta = (ek.val >= va) ? (ek.val - va) : (va - ek.val);
                if (!(delta == 0 || D.inS2(delta))) continue;
                int8_t s0 = (ek.val >= va) ? +1 : -1;
                double dcost = (delta == 0) ? 0.0 : (D.amortConstCost(delta) + 1.0);
                double ecost = dcost + (double)ek.est_ops;
                double save = D.root_cost[ek.tgt] - ecost;
                if (save >= 1.2 && save > best_save[ek.tgt]) {
                    TargetEdge test_e = makeEdgeFromRev(-1, 0, 1, delta, s0, ek, ecost);
                    if (verifyHornerChain(va, test_e, TARGETS[ek.tgt])) {
                        best_save[ek.tgt] = save;
                        best_idx[ek.tgt] = k;
                        hit_mask |= (1ULL << ek.tgt);
                    }
                }
            }
            int reach = __builtin_popcountll(hit_mask);
            if (reach >= 2) {
                double sum_save = 0.0;
                std::vector<SteinerHit> hits;
                hits.reserve(reach);
                uint64_t m = hit_mask;
                while (m) {
                    int ti = __builtin_ctzll(m);
                    m &= m - 1;
                    const RevEntry &ek = rev_all[best_idx[ti]];
                    u64 delta = (ek.val >= va) ? (ek.val - va) : (va - ek.val);
                    int8_t s0 = (ek.val >= va) ? +1 : -1;
                    double ecost = (delta == 0 ? 0.0 : (D.amortConstCost(delta) + 1.0)) + (double)ek.est_ops;
                    TargetEdge te = makeEdgeFromRev(-1, 0, 1, delta, s0, ek, ecost);
                    sum_save += best_save[ti];
                    hits.push_back({ti, te, best_save[ti]});
                }
                double net_gain = sum_save - D.convexBitCost(va);
                if (net_gain >= 2.2) {
                    steiner_cands.push_back({va, net_gain, reach, std::move(hits)});
                }
            }
        }
    }

    // 0a-4) Existing GCD / shift-factor common divisor hubs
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
    std::vector<u64> gc_vec(g_cand.begin(), g_cand.end());
    if (gc_vec.size() <= 400) {
        for (size_t i = 0; i < gc_vec.size(); i++) {
            for (size_t j = i + 1; j < gc_vec.size(); j++) {
                u64 g = std::gcd(gc_vec[i], gc_vec[j]);
                if (g > 16) g_cand.insert(g);
            }
        }
    }

    // Merge Steiner super-hubs + GCD/shift hubs and select top MAX_HUBS = 14
    std::sort(steiner_cands.begin(), steiner_cands.end(), [](const SteinerHubCand &a, const SteinerHubCand &b) {
        if (a.net_gain != b.net_gain) return a.net_gain > b.net_gain;
        return a.reach > b.reach;
    });

    std::unordered_map<u64, int> hub_map;
    std::vector<uint64_t> steiner_masks;
    // Promote up to 10 best distinct Steiner super-hubs first
    for (const auto &sc : steiner_cands) {
        if ((int)D.G_hubs.size() >= 10) break;
        uint64_t mask = 0;
        for (const auto &h : sc.hits) mask |= (1ULL << h.tgt);
        bool redundant = false;
        for (size_t k = 0; k < D.G_hubs.size(); k++) {
            if ((mask & steiner_masks[k]) == mask) {
                redundant = true;
                break;
            }
        }
        if (redundant) continue;
        int hidx = (int)D.G_hubs.size();
        hub_map[sc.val] = hidx;
        D.G_hubs.push_back(sc.val);
        D.G_hits.push_back(sc.reach);
        D.G_is_steiner.push_back(1);
        steiner_masks.push_back(mask);
        double amort_h = 0.65 * D.convexBitCost(sc.val) / (double)sc.reach;
        for (const auto &hit : sc.hits) {
            TargetEdge te = hit.edge;
            te.hub_idx = hidx;
            te.base_cost = amort_h + hit.edge.base_cost + 0.15;
            D.cand_edges[hit.tgt].push_back(te);
        }
    }

    // Fill remaining slots up to MAX_HUBS = 14 with strongest GCD / shift-gcd hubs
    struct GcdHubCand {
        double score;
        u64 g;
        int th;
        int eh;
    };
    std::vector<GcdHubCand> gcands;
    for (u64 g : g_cand) {
        if (g > LIMIT / 2 || hub_map.count(g)) continue;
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
            if (sc > 1.0) gcands.push_back({sc, g, th, eh});
        }
    }
    std::sort(gcands.begin(), gcands.end(), [](const GcdHubCand &a, const GcdHubCand &b) {
        if (a.score != b.score) return a.score > b.score;
        return a.g > b.g;
    });
    std::vector<int> hub_th(D.G_hubs.size(), 0);
    for (const auto &hc : gcands) {
        if ((int)D.G_hubs.size() >= MAX_HUBS) break;
        bool redundant = false;
        if (hc.eh == 0) {
            for (size_t k = 0; k < D.G_hubs.size(); k++) {
                if (D.G_hubs[k] % hc.g == 0 && hub_th[k] == hc.th && hc.th > 0) {
                    redundant = true;
                    break;
                }
            }
        }
        if (redundant) continue;
        hub_map[hc.g] = (int)D.G_hubs.size();
        D.G_hubs.push_back(hc.g);
        D.G_hits.push_back(std::max(2, hc.th + hc.eh));
        D.G_is_steiner.push_back(0);
        hub_th.push_back(hc.th);
    }

    // 0a-5) Add standard ROOT, ROOT_DIV, 1-stage approx ratio (EDGE_SINGLE), and 2-parent linear (EDGE_PAIR, [-8..8])
    for (int pj = 0; pj < NT; pj++) {
        int j = D.topo_order[pj];
        u64 tj = TARGETS[j];
        double rc = D.root_cost[j];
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
        // (ii) Single-parent edges: T_i -> T_j (T_i < T_j)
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

                {
                    double cq = (q <= 1) ? 0.0 : ((q <= S2_MAX_VAL ? D.amortConstCost(q) : D.convexBitCost(q)) + 1.0);
                    double cr = (r == 0) ? 0.0 : ((r <= S2_MAX_VAL ? D.amortConstCost(r) : D.convexBitCost(r)) + 1.0);
                    double cost = cq + cr + 0.30;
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
                u64 d = std::gcd(q, r);
                if (d > 16) {
                    u64 qp = q / d;
                    u64 rp = r / d;
                    auto it = hub_map.find(d);
                    int hidx = (it != hub_map.end()) ? it->second : -1;
                    double cq = (qp <= 1) ? 0.0 : ((qp <= S2_MAX_VAL ? D.amortConstCost(qp) : D.convexBitCost(qp)) + 1.0);
                    double cr = 0.0;
                    if (rp > 0) {
                        u64 diff_rd = (rp >= d) ? (rp - d) : (d - rp);
                        if (diff_rd <= 64) cr = 1.2 + D.amortConstCost(diff_rd);
                        else cr = (rp <= S2_MAX_VAL ? D.amortConstCost(rp) : D.convexBitCost(rp)) + 1.0;
                    }
                    double cd = (hidx >= 0) ? (D.convexBitCost(d) / (double)D.G_hits[hidx] + 1.0)
                                            : ((d <= S2_MAX_VAL ? D.amortConstCost(d) : D.convexBitCost(d)) + 1.0);
                    double cost = cq + cr + cd + 0.30;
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
        // (iii) Two-parent linear edges: (T_i, T_k) -> T_j, a,b in [-8..8] \ {0}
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
                    for (int a = -8; a <= 8; a++) {
                        if (a == 0) continue;
                        u64 abs_a = (u64)std::abs(a);
                        if ((u128)abs_a * ti > LIMIT) continue;
                        i128 rem = (i128)tj - (i128)a * (i128)ti;
                        i64 b0 = (i64)std::llround((double)rem / (double)tk);
                        for (int b = (int)b0 - 1; b <= (int)b0 + 1; b++) {
                            if (b == 0 || std::abs(b) > 8) continue;
                            u64 abs_b = (u64)std::abs(b);
                            if ((u128)abs_b * tk > LIMIT) continue;
                            i128 val = (i128)a * (i128)ti + (i128)b * (i128)tk;
                            if (val <= 0 || val > (i128)LIMIT) continue;
                            u64 uval = (u64)val;
                            u64 r = (uval >= tj) ? (uval - tj) : (tj - uval);
                            if (log2Fast(r + 1) < log_tj - 13.0) {
                                char sgn = (uval >= tj) ? '-' : '+';
                                double cost = DiscoveryData::smallMulOps((int)abs_a) +
                                              DiscoveryData::smallMulOps((int)abs_b) + 1.0 +
                                              (r > 0 ? ((r <= S2_MAX_VAL ? D.amortConstCost(r) : D.convexBitCost(r)) + 1.0) : 0.0) + 0.45;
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
        if (elist.size() > 36) elist.resize(36);
    }
    return D;
}

// =====================================================================
// Phase 0b: Interval Max-Clique Dynamic Pin Forest Selection
//           (max_t concurrent_pins[t] <= 24, zero static MAX_PAR_PINS cap!)
// =====================================================================
static SelectedForest selectForestIntervalPins(const DiscoveryData &D, u64 seed, double jitter,
                                               int mode = 0, double min_savings = 0.75) {
    // mode: 0 = full interval-pin arborescence (Horner + Steiner + Single + Pair)
    //       1 = hubs + root_div only (pure_hcub with Steiner/GCD hubs)
    //       2 = pure Hcub (zero forced forest edges/pins, relies on Phase-2 Super-Hub + Bilinear closer)
    bool pure_hcub_mode = (mode >= 1);
    SelectedForest F;
    F.disc = &D;
    F.topo_order = D.topo_order;
    F.topo_pos = D.topo_pos;
    F.is_pure_hcub = pure_hcub_mode;
    F.edge.resize(NT);
    F.init_child_cnt.assign(NT, 0);
    F.children.resize(NT);

    if (mode == 2) {
        for (int ti = 0; ti < NT; ti++) {
            F.edge[ti].kind = EDGE_ROOT;
            F.edge[ti].base_cost = D.root_cost[ti];
        }
        for (int ti : F.topo_order) {
            if (F.M_vals.size() < 64) F.M_vals.push_back({TARGETS[ti], 1.0, -1, (int8_t)ti});
        }
        return F;
    }

    std::mt19937_64 rng(seed == 0 ? 1ULL : splitmix64(seed ^ 0x9e3779b9ULL));
    std::uniform_real_distribution<double> jdist(-jitter * 0.45, jitter * 0.45);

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
            if (pure_hcub_mode && e.kind != EDGE_ROOT && e.kind != EDGE_ROOT_DIV && e.kind != EDGE_STEINER_HUB) {
                continue;
            }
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

    // Sort descending by savings
    std::sort(choices.begin(), choices.end(),
              [](const TChoice &a, const TChoice &b) { return a.savings > b.savings; });

    // Interval tracking on topo_order indices [0 .. NT-1]:
    // Parent target u spans [topo_pos[u], par_last[u]] (half-open [p_u, p_last), or inclusive [p_u, p_last] for safety)
    // Hub h spans [hub_first[h], hub_last[h]] (we conservatively use [0, hub_last[h]] so Phase-1 early hub pinning fits!)
    int par_last[64];
    int hub_last[MAX_HUBS];
    int concurrent_pins[64];
    for (int i = 0; i < 64; i++) { par_last[i] = -1; concurrent_pins[i] = 0; }
    for (int h = 0; h < MAX_HUBS; h++) hub_last[h] = -1;

    auto computeDelta = [&](int ti, const TargetEdge &e, int delta[64]) {
        memset(delta, 0, sizeof(int) * NT);
        int pj = D.topo_pos[ti];
        auto addPar = [&](int p) {
            if (p < 0) return;
            int pu = D.topo_pos[p];
            if (par_last[p] < 0) {
                for (int t = pu; t <= pj; t++) delta[t]++;
            } else if (pj > par_last[p]) {
                for (int t = par_last[p] + 1; t <= pj; t++) delta[t]++;
            }
        };
        auto addHub = [&](int h) {
            if (h < 0 || h >= MAX_HUBS) return;
            if (hub_last[h] < 0) {
                for (int t = 0; t <= pj; t++) delta[t]++;
            } else if (pj > hub_last[h]) {
                for (int t = hub_last[h] + 1; t <= pj; t++) delta[t]++;
            }
        };
        if (e.kind == EDGE_ROOT_DIV || e.kind == EDGE_STEINER_HUB) {
            addHub(e.hub_idx);
        } else if (e.kind == EDGE_SINGLE) {
            addPar(e.par1);
            addHub(e.hub_idx);
        } else if (e.kind == EDGE_HORNER2 || e.kind == EDGE_RATIONAL_DIV) {
            addPar(e.par1);
        } else if (e.kind == EDGE_PAIR) {
            addPar(e.par1);
            if (e.par2 != e.par1) addPar(e.par2);
        }
    };

    auto canFitInterval = [&](int ti, const TargetEdge &e) -> bool {
        int delta[64];
        computeDelta(ti, e, delta);
        for (int t = 0; t < NT; t++) {
            if (concurrent_pins[t] + delta[t] > MAX_CONCURRENT_PINS) return false;
        }
        return true;
    };

    auto commitIntervalEdge = [&](int ti, const TargetEdge &e) {
        F.edge[ti] = e;
        int delta[64];
        computeDelta(ti, e, delta);
        for (int t = 0; t < NT; t++) concurrent_pins[t] += delta[t];
        int pj = D.topo_pos[ti];
        auto updPar = [&](int p) {
            if (p >= 0 && pj > par_last[p]) par_last[p] = pj;
        };
        auto updHub = [&](int h) {
            if (h >= 0 && h < MAX_HUBS && pj > hub_last[h]) hub_last[h] = pj;
        };
        if (e.kind == EDGE_ROOT_DIV || e.kind == EDGE_STEINER_HUB) {
            updHub(e.hub_idx);
        } else if (e.kind == EDGE_SINGLE) {
            updPar(e.par1);
            updHub(e.hub_idx);
        } else if (e.kind == EDGE_HORNER2 || e.kind == EDGE_RATIONAL_DIV) {
            updPar(e.par1);
        } else if (e.kind == EDGE_PAIR) {
            updPar(e.par1);
            updPar(e.par2);
        }
    };

    for (const auto &ch : choices) {
        bool reuses_par = (ch.best_e.par1 >= 0 && par_last[ch.best_e.par1] >= 0);
        bool reuses_hub = (ch.best_e.hub_idx >= 0 && hub_last[ch.best_e.hub_idx] >= 0);
        bool accept = (ch.best_e.kind == EDGE_ROOT || ch.savings >= min_savings ||
                       (ch.savings >= 0.45 && (reuses_par || reuses_hub)));
        if (accept && canFitInterval(ch.ti, ch.best_e)) {
            commitIntervalEdge(ch.ti, ch.best_e);
        } else {
            TargetEdge fallback;
            fallback.kind = EDGE_ROOT;
            fallback.base_cost = D.root_cost[ch.ti];
            for (const auto &e : D.cand_edges[ch.ti]) {
                if (pure_hcub_mode && e.kind != EDGE_ROOT && e.kind != EDGE_ROOT_DIV && e.kind != EDGE_STEINER_HUB) {
                    continue;
                }
                double sav = D.root_cost[ch.ti] - e.base_cost;
                bool ok_sav = (e.kind == EDGE_ROOT || sav >= min_savings ||
                               (sav >= 0.45 && ((e.par1 >= 0 && par_last[e.par1] >= 0) ||
                                                (e.hub_idx >= 0 && hub_last[e.hub_idx] >= 0))));
                if (ok_sav && canFitInterval(ch.ti, e) && e.base_cost < fallback.base_cost) {
                    fallback = e;
                }
            }
            commitIntervalEdge(ch.ti, fallback);
        }
    }

    // Prune 1-use Steiner hubs (if only 1 target selected a Steiner hub, check if a non-hub edge is cheaper)
    int raw_hub_cnt[MAX_HUBS];
    memset(raw_hub_cnt, 0, sizeof(raw_hub_cnt));
    for (int ti = 0; ti < NT; ti++) {
        if (F.edge[ti].hub_idx >= 0) raw_hub_cnt[F.edge[ti].hub_idx]++;
    }
    for (int ti = 0; ti < NT; ti++) {
        int h = F.edge[ti].hub_idx;
        if (h >= 0 && D.G_is_steiner[h] && raw_hub_cnt[h] == 1) {
            // Re-select best non-steiner-hub edge for ti
            TargetEdge alt;
            alt.kind = EDGE_ROOT;
            alt.base_cost = D.root_cost[ti];
            for (const auto &e : D.cand_edges[ti]) {
                if (e.hub_idx == h) continue;
                if (pure_hcub_mode && e.kind != EDGE_ROOT && e.kind != EDGE_ROOT_DIV) continue;
                if (e.base_cost < alt.base_cost && canFitInterval(ti, e)) alt = e;
            }
            F.edge[ti] = alt;
            raw_hub_cnt[h]--;
        }
    }

    F.max_concurrent_pins = 0;
    for (int t = 0; t < NT; t++) {
        if (concurrent_pins[t] > F.max_concurrent_pins) F.max_concurrent_pins = concurrent_pins[t];
    }

    // Compact active hubs and remap hub_idx
    int remap_hub[MAX_HUBS];
    for (int h = 0; h < MAX_HUBS; h++) remap_hub[h] = -1;
    for (int h = 0; h < (int)D.G_hubs.size(); h++) {
        if (raw_hub_cnt[h] > 0 || (pure_hcub_mode && (int)F.hubs.size() < 6)) {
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
        if ((e.kind == EDGE_SINGLE || e.kind == EDGE_HORNER2 || e.kind == EDGE_RATIONAL_DIV) && e.par1 >= 0) {
            F.init_child_cnt[e.par1]++;
            F.children[e.par1].push_back(ti);
        } else if (e.kind == EDGE_PAIR) {
            if (e.par1 >= 0) { F.init_child_cnt[e.par1]++; F.children[e.par1].push_back(ti); }
            if (e.par2 >= 0 && e.par2 != e.par1) { F.init_child_cnt[e.par2]++; F.children[e.par2].push_back(ti); }
        }
    }

    // Build essential synthesis goal set M_vals (<= 64)
    std::unordered_set<u64> seen_m;
    auto addM = [&](u64 v, double w, int8_t h_id = -1, int8_t t_id = -1) {
        if (v <= 1 || F.M_vals.size() >= 64) return;
        if (seen_m.insert(v).second) {
            F.M_vals.push_back({v, w, h_id, t_id});
        }
    };
    for (int h = 0; h < (int)F.hubs.size(); h++) {
        addM(F.hubs[h], 2.6, (int8_t)h, -1);
    }
    for (int ti : F.topo_order) {
        const auto &e = F.edge[ti];
        double w = (F.init_child_cnt[ti] > 0) ? 1.75 : 1.0;
        if (e.kind == EDGE_ROOT) {
            addM(TARGETS[ti], w, -1, (int8_t)ti);
        } else if (e.kind == EDGE_ROOT_DIV) {
            addM(e.qp, w, -1, -1);
        } else if (F.init_child_cnt[ti] > 0) {
            addM(TARGETS[ti], 1.25, -1, (int8_t)ti);
        }
    }
    // Shared/medium multipliers across all edge kinds
    std::unordered_map<u64, int> mult_cnt;
    for (int ti = 0; ti < NT; ti++) {
        const auto &e = F.edge[ti];
        if (e.kind == EDGE_SINGLE) {
            if (e.qp > 1) mult_cnt[e.qp]++;
            if (e.d > 1 && e.hub_idx < 0) addM(e.d, 1.8, -1, -1);
        } else if (e.kind == EDGE_HORNER2 || e.kind == EDGE_RATIONAL_DIV || e.kind == EDGE_STEINER_HUB) {
            if (e.m1 > 1) mult_cnt[e.m1]++;
            if (e.m2 > 1) mult_cnt[e.m2]++;
            if (e.d0 > 0) mult_cnt[e.d0]++;
        }
    }
    for (const auto &[q, cnt] : mult_cnt) {
        if (cnt >= 2 || q > (1ULL << 11)) {
            addM(q, (cnt >= 2) ? 1.5 : 1.15, -1, -1);
        }
    }
    return F;
}

// =====================================================================
// Phase 1: Parent/Hub-Pinned n_live <= 48 BeamState & Helpers
// =====================================================================
struct BeamState {
    u64 R[NR];
    uint8_t evict_prio[NR]; // 0 = immediate reuse candidate, 1 = normal
    uint8_t pin_refcnt[NR]; // > 0 => NEVER overwrite or place in scratch!
    uint16_t last_write[NR];
    uint8_t n_live;
    uint8_t n_pinned;
    uint64_t U_mask;
    uint64_t M_mask;
    int8_t target_reg[64];
    int8_t hub_reg[MAX_ACTIVE_HUBS];
    uint8_t child_rem[64];
    uint8_t hub_rem[MAX_ACTIVE_HUBS];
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
            if (S.n_live >= 42) S.evict_prio[reg] = 0;
        }
    }
}

static void markTargetDone(BeamState &S, const SelectedForest &F, int ti, int reg_written, bool allow_pin_self) {
    if (!(S.U_mask & (1ULL << ti))) return;
    S.U_mask &= ~(1ULL << ti);

    const auto &e = F.edge[ti];
    auto relPar = [&](int p) {
        if (p >= 0 && S.child_rem[p] > 0) {
            S.child_rem[p]--;
            if (S.target_reg[p] >= 0) {
                decrementPin(S, S.target_reg[p]);
                if (S.child_rem[p] == 0) S.target_reg[p] = -1;
            }
        }
    };
    auto relHub = [&](int h) {
        if (h >= 0 && h < MAX_ACTIVE_HUBS && S.hub_rem[h] > 0) {
            S.hub_rem[h]--;
            if (S.hub_reg[h] >= 0) {
                decrementPin(S, S.hub_reg[h]);
                if (S.hub_rem[h] == 0) S.hub_reg[h] = -1;
            }
        }
    };

    if (e.kind == EDGE_ROOT_DIV || e.kind == EDGE_STEINER_HUB) {
        relHub(e.hub_idx);
    } else if (e.kind == EDGE_SINGLE) {
        relPar(e.par1);
        relHub(e.hub_idx);
    } else if (e.kind == EDGE_HORNER2 || e.kind == EDGE_RATIONAL_DIV) {
        relPar(e.par1);
    } else if (e.kind == EDGE_PAIR) {
        relPar(e.par1);
        if (e.par2 != e.par1) relPar(e.par2);
    }

    if (allow_pin_self && reg_written >= 0 && S.child_rem[ti] > 0 && S.target_reg[ti] < 0) {
        if (S.pin_refcnt[reg_written] > 0 || S.n_pinned < MAX_CONCURRENT_PINS) {
            if (S.pin_refcnt[reg_written] == 0) S.n_pinned++;
            S.pin_refcnt[reg_written] = (uint8_t)std::min(255, (int)S.pin_refcnt[reg_written] + (int)S.child_rem[ti]);
            S.target_reg[ti] = (int8_t)reg_written;
            S.evict_prio[reg_written] = 1;
        }
    }
}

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

// Preserve completed target registers while n_live < 42; NEVER overwrite pin_refcnt[r] > 0!
static int chooseDestReg(const BeamState &S, bool &reused_evict0,
                         int avoid1 = -1, int avoid2 = -1, int avoid3 = -1) {
    reused_evict0 = false;
    auto forbidden = [&](int r) {
        return S.pin_refcnt[r] > 0 || r == avoid1 || r == avoid2 || r == avoid3;
    };
    if (S.n_live >= 42) {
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
        if (TARGET_SET.count(v)) u += 1.8; // Retain completed targets for bilinear hub-target closing!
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

    uint64_t mm = S.M_mask;
    while (mm) {
        int mi = __builtin_ctzll(mm);
        mm &= mm - 1;
        if (F.M_vals[mi].val == out) S.M_mask &= ~(1ULL << mi);
    }

    if (allow_auto_pin) {
        for (int h = 0; h < (int)F.hubs.size(); h++) {
            if (F.hubs[h] == out && S.hub_rem[h] > 0 && S.hub_reg[h] < 0) {
                if (S.pin_refcnt[d] > 0 || S.n_pinned < MAX_CONCURRENT_PINS) {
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
    } else if (hit_target && S.n_live >= 42 && !isUsefulForRemaining(out, S.U_mask)) {
        S.evict_prio[d] = 0;
    } else {
        S.evict_prio[d] = 1;
    }
}

// Helper: emit |coeff| * R[src] for |coeff| in [1..8] into dst (0..4 ops)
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
    if (abs_c == 6) {
        emitInstr(S, F, '+', src, src, dst, v * 2, allow_auto_pin);
        emitInstr(S, F, '+', dst, src, dst, v * 3, allow_auto_pin);
        emitInstr(S, F, '+', dst, dst, dst, v * 6, allow_auto_pin);
        return dst;
    }
    if (abs_c == 7) {
        emitInstr(S, F, '+', src, src, dst, v * 2, allow_auto_pin);
        emitInstr(S, F, '+', dst, src, dst, v * 3, allow_auto_pin);
        emitInstr(S, F, '+', dst, dst, dst, v * 6, allow_auto_pin);
        emitInstr(S, F, '+', dst, src, dst, v * 7, allow_auto_pin);
        return dst;
    }
    // abs_c == 8
    emitInstr(S, F, '+', src, src, dst, v * 2, allow_auto_pin);
    emitInstr(S, F, '+', dst, dst, dst, v * 4, allow_auto_pin);
    emitInstr(S, F, '+', dst, dst, dst, v * 8, allow_auto_pin);
    return dst;
}

// Transactionally emit Horner/Rational/Steiner chain in Phase 1 if all needed constants are in R U P1
static bool tryEmitHornerCascade(BeamState &S, const SelectedForest &F, int ti, int r_base, u64 base_val,
                                 const std::vector<P1Entry> &p1_list, u64 max_p1) {
    const auto &e = F.edge[ti];
    u64 tj = TARGETS[ti];
    // Collect active steps: (op, const_val)
    struct HStep { char op; u64 cval; };
    HStep steps[7];
    int nsteps = 0;
    if (e.c0 > 1) steps[nsteps++] = {'*', e.c0};
    if (e.d0 > 0) steps[nsteps++] = {(char)(e.s0 > 0 ? '+' : '-'), e.d0};
    if (e.m2 > 1) steps[nsteps++] = {'*', e.m2};
    if (e.d2 > 0) steps[nsteps++] = {(char)(e.s2 > 0 ? '+' : '-'), e.d2};
    if (e.m1 > 1) steps[nsteps++] = {'*', e.m1};
    if (e.d1 > 0) steps[nsteps++] = {(char)(e.s1 > 0 ? '+' : '-'), e.d1};
    if (e.c_div > 1) steps[nsteps++] = {'/', e.c_div};

    // Fast precheck: every constant must be in R_MAP or P1_MAP
    int n_p1_need = 0;
    for (int s = 0; s < nsteps; s++) {
        u64 cv = steps[s].cval;
        if (R_MAP.contains(cv)) continue;
        if (cv <= max_p1 && P1_MAP.contains(cv)) { n_p1_need++; continue; }
        return false;
    }
    if (n_p1_need > 3) return false;

    // Transactional execution on a copy so partial failures never corrupt S
    BeamState tmp = S;
    int cur_r = r_base;
    u64 cur_v = base_val;

    // Helper: materialize cv into a register in tmp without clobbering cur_r
    auto getConstReg = [&](u64 cv, int avoid_r) -> int {
        for (int r = 0; r < NR; r++) {
            if (tmp.R[r] == cv) return r;
        }
        // Check P1 of original state (verify sources in tmp still match!)
        int p1i = -1;
        if (cv <= max_p1 && P1_MAP.find(cv, p1i)) {
            const P1Entry &pe = p1_list[p1i];
            u64 ov = 0;
            if (tmp.R[pe.i] != 0 && tmp.R[pe.j] != 0 &&
                applyOp(pe.op, tmp.R[pe.i], tmp.R[pe.j], ov) && ov == cv) {
                bool reused = false;
                int d = chooseDestReg(tmp, reused, avoid_r);
                if (d == avoid_r) return -1;
                emitInstr(tmp, F, pe.op, pe.i, pe.j, (uint8_t)d, cv);
                return d;
            }
        }
        return -1;
    };

    for (int s = 0; s < nsteps; s++) {
        int rc = getConstReg(steps[s].cval, cur_r);
        if (rc < 0 || tmp.R[cur_r] != cur_v || tmp.R[rc] != steps[s].cval) return false;
        u64 nv = 0;
        if (!applyOp(steps[s].op, cur_v, steps[s].cval, nv)) return false;
        bool reused = false;
        int d = chooseDestReg(tmp, reused, (s + 1 < nsteps) ? r_base : -1);
        emitInstr(tmp, F, steps[s].op, (uint8_t)cur_r, (uint8_t)rc, (uint8_t)d, nv);
        cur_r = d;
        cur_v = nv;
    }
    if (cur_v != tj) return false;
    S = std::move(tmp);
    return true;
}

// Try immediate cascading emission of ready arborescence children (all edge kinds!)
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

        if (e.kind == EDGE_HORNER2 || e.kind == EDGE_RATIONAL_DIV) {
            if (e.par1 < 0) continue;
            int r_par = -1;
            if (!R_MAP.find(TARGETS[e.par1], r_par)) continue;
            if (tryEmitHornerCascade(S, F, ti, r_par, TARGETS[e.par1], p1_list, max_p1)) return true;
            continue;
        }

        if (e.kind == EDGE_STEINER_HUB) {
            if (e.hub_idx < 0 || e.hub_idx >= (int)F.hubs.size()) continue;
            int r_h = -1;
            if (!R_MAP.find(F.hubs[e.hub_idx], r_h)) continue;
            if (tryEmitHornerCascade(S, F, ti, r_h, F.hubs[e.hub_idx], p1_list, max_p1)) return true;
            continue;
        }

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
            if (e.d > 1 && !R_MAP.find(e.d, r_d)) continue;
            int r_q = -1, p1_q = -1;
            if (e.qp > 1 && !findInRorP1(e.qp, r_q, p1_q)) continue;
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

            BeamState tmp = S;
            bool reused = false;
            int cur_reg = r_par;
            u64 cur_val = TARGETS[e.par1];

            if (p1_q >= 0) {
                const P1Entry &pq = p1_list[p1_q];
                int av1 = r_par, av2 = r_d, av3 = -1;
                if (p1_r >= 0) { av2 = p1_list[p1_r].i; av3 = p1_list[p1_r].j; }
                else if (p1_delta >= 0) { av2 = p1_list[p1_delta].i; av3 = p1_list[p1_delta].j; }
                r_q = chooseDestReg(tmp, reused, av1, av2, av3);
                if (r_q == r_d || r_q == r_r || r_q == r_delta) continue;
                emitInstr(tmp, F, pq.op, pq.i, pq.j, (uint8_t)r_q, pq.val);
                if (tmp.R[r_par] != TARGETS[e.par1]) continue;
            }
            if (e.qp > 1) {
                u64 mul_val = e.qp * TARGETS[e.par1];
                int av1 = r_d;
                int av2 = (r_r >= 0) ? r_r : (p1_r >= 0 ? p1_list[p1_r].i : (p1_delta >= 0 ? p1_list[p1_delta].i : -1));
                int av3 = (r_delta >= 0) ? r_delta : (p1_r >= 0 ? p1_list[p1_r].j : (p1_delta >= 0 ? p1_list[p1_delta].j : -1));
                int r_m = chooseDestReg(tmp, reused, av1, av2, av3);
                if (r_m == r_d || r_m == av2 || r_m == av3) continue;
                emitInstr(tmp, F, '*', (uint8_t)r_q, (uint8_t)r_par, (uint8_t)r_m, mul_val);
                cur_reg = r_m;
                cur_val = mul_val;
            }
            bool ok = true;
            if (e.rp > 0) {
                if (rp_via_d) {
                    if (r_delta < 0) {
                        const P1Entry &pd = p1_list[p1_delta];
                        u64 dv = 0;
                        if (!applyOp(pd.op, tmp.R[pd.i], tmp.R[pd.j], dv) || dv != pd.val) ok = false;
                        else {
                            r_delta = chooseDestReg(tmp, reused, cur_reg, r_d);
                            emitInstr(tmp, F, pd.op, pd.i, pd.j, (uint8_t)r_delta, pd.val);
                        }
                    }
                    if (ok) {
                        r_r = chooseDestReg(tmp, reused, cur_reg, r_d);
                        u64 rv = 0;
                        if (!applyOp(rp_d_op, tmp.R[r_d], tmp.R[r_delta], rv) || rv != e.rp) ok = false;
                        else emitInstr(tmp, F, rp_d_op, (uint8_t)r_d, (uint8_t)r_delta, (uint8_t)r_r, e.rp);
                    }
                } else if (r_r < 0) {
                    const P1Entry &pr = p1_list[p1_r];
                    u64 rv = 0;
                    if (!applyOp(pr.op, tmp.R[pr.i], tmp.R[pr.j], rv) || rv != pr.val) ok = false;
                    else {
                        r_r = chooseDestReg(tmp, reused, cur_reg, r_d);
                        emitInstr(tmp, F, pr.op, pr.i, pr.j, (uint8_t)r_r, pr.val);
                    }
                }
                if (ok) {
                    u64 next_val = 0;
                    if (!applyOp(e.sign, cur_val, e.rp, next_val)) ok = false;
                    else {
                        int r_next = chooseDestReg(tmp, reused, r_d);
                        emitInstr(tmp, F, e.sign, (uint8_t)cur_reg, (uint8_t)r_r, (uint8_t)r_next, next_val);
                        cur_reg = r_next;
                        cur_val = next_val;
                    }
                }
            }
            if (ok && e.d > 1) {
                if (tmp.R[r_d] != e.d) ok = false;
                else {
                    u64 fin = 0;
                    if (!applyOp('*', e.d, cur_val, fin) || fin != tj) ok = false;
                    else {
                        int r_fin = chooseDestReg(tmp, reused, r_d);
                        emitInstr(tmp, F, '*', (uint8_t)r_d, (uint8_t)cur_reg, (uint8_t)r_fin, tj);
                        cur_val = tj;
                    }
                }
            }
            if (ok && cur_val == tj) {
                S = std::move(tmp);
                return true;
            }
        }

        if (e.kind == EDGE_PAIR && e.par1 >= 0 && e.par2 >= 0) {
            int r_p1 = -1, r_p2 = -1;
            if (!R_MAP.find(TARGETS[e.par1], r_p1)) continue;
            if (!R_MAP.find(TARGETS[e.par2], r_p2)) continue;
            int r_r = -1, p1_r = -1;
            if (e.rp > 0 && !findInRorP1(e.rp, r_r, p1_r)) continue;

            BeamState tmp = S;
            bool reused = false;
            if (e.rp > 0 && r_r < 0) {
                const P1Entry &pr = p1_list[p1_r];
                r_r = chooseDestReg(tmp, reused, r_p1, r_p2);
                emitInstr(tmp, F, pr.op, pr.i, pr.j, (uint8_t)r_r, pr.val);
                if (tmp.R[r_p1] != TARGETS[e.par1] || tmp.R[r_p2] != TARGETS[e.par2]) continue;
            }
            int ra = r_p1;
            if (std::abs(e.ca) > 1) {
                int dst = chooseDestReg(tmp, reused, r_p1, r_p2, r_r);
                ra = emitSmallMul(tmp, F, (uint8_t)r_p1, std::abs(e.ca), (uint8_t)dst, true);
            }
            int rb = r_p2;
            if (std::abs(e.cb) > 1) {
                int dst = chooseDestReg(tmp, reused, ra, r_p2, r_r);
                rb = emitSmallMul(tmp, F, (uint8_t)r_p2, std::abs(e.cb), (uint8_t)dst, true);
            }
            u64 comb = 0;
            char cop = '+';
            int lhs = ra, rhs = rb;
            if (e.ca > 0 && e.cb > 0) cop = '+';
            else if (e.ca > 0 && e.cb < 0) cop = '-';
            else { cop = '-'; lhs = rb; rhs = ra; }
            if (!applyOp(cop, tmp.R[lhs], tmp.R[rhs], comb)) continue;
            int rc = chooseDestReg(tmp, reused, r_r);
            emitInstr(tmp, F, cop, (uint8_t)lhs, (uint8_t)rhs, (uint8_t)rc, comb);
            u64 final_v = comb;
            if (e.rp > 0) {
                u64 fin = 0;
                if (!applyOp(e.sign, comb, tmp.R[r_r], fin) || fin != tj) continue;
                int rf = chooseDestReg(tmp, reused);
                emitInstr(tmp, F, e.sign, (uint8_t)rc, (uint8_t)r_r, (uint8_t)rf, tj);
                final_v = fin;
            }
            if (final_v == tj) {
                S = std::move(tmp);
                return true;
            }
        }
    }
    return false;
}

static void completeImmediate(BeamState &S, const SelectedForest &F) {
    for (int r = 0; r < NR; r++) {
        if (S.R[r] == 0) continue;
        for (int h = 0; h < (int)F.hubs.size(); h++) {
            if (F.hubs[h] == S.R[r] && S.hub_rem[h] > 0 && S.hub_reg[h] < 0) {
                if (S.pin_refcnt[r] > 0 || S.n_pinned < MAX_CONCURRENT_PINS) {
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
                if (S.pin_refcnt[r] == 0 && S.n_live >= 42 && !isUsefulForRemaining(S.R[r], S.U_mask)) {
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
        if (tryCascadeChildren(S, F, p1_list, max_p1)) continue;
        break;
    }
}

// =====================================================================
// Phase 2: Joint Quotient Super-Hub Promotion + Bilinear Hub-Target Closer
//          + Topological Arborescence Closer (Guaranteed n_live <= 48)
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
    std::vector<uint8_t> pin_slots;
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

    void init(const BeamState &S, int extra_pin_slots = 0) {
        R = S.R;
        scratch.clear();
        pin_slots.clear();
        base_regs.clear();
        bool reserved[NR];
        memset(reserved, 0, sizeof(reserved));

        constexpr int MIN_SCRATCH = 5;
        int need_total = MIN_SCRATCH + std::max(0, extra_pin_slots);
        int unpinned_cnt = 0;
        for (int r = 0; r < NR; r++) if (S.pin_refcnt[r] == 0) unpinned_cnt++;
        // Always retain >= 18 base_regs when possible
        int max_res = std::max(MIN_SCRATCH, unpinned_cnt - 4);
        need_total = std::min(need_total, max_res);

        std::vector<uint8_t> picked;
        picked.reserve(need_total);

        for (int r = 0; r < NR && (int)picked.size() < need_total; r++) {
            if (S.R[r] == 0 && S.pin_refcnt[r] == 0) {
                picked.push_back((uint8_t)r);
                reserved[r] = true;
            }
        }
        for (int r = 0; r < NR && (int)picked.size() < need_total; r++) {
            if (!reserved[r] && S.pin_refcnt[r] == 0 && S.evict_prio[r] == 0) {
                picked.push_back((uint8_t)r);
                reserved[r] = true;
            }
        }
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
                if (TARGET_SET.count(v)) u += 2.5; // Keep completed targets for bilinear hub-target closing!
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

        for (size_t k = 0; k < picked.size(); k++) {
            if ((int)k < MIN_SCRATCH) scratch.push_back(picked[k]);
            else pin_slots.push_back(picked[k]);
        }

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

    // Priority Bilinear Hub-Target Closer: t = m * |H +- B| +- delta
    // Catches patterns like scored_0451's T_21 = 690 * (2,652,360 - T_6) in < 0.05ms!
    int searchBilinearHubTarget(u64 t, int max_regs, int &best_ops) {
        int best_root = -1;
        if (max_regs < 2 || best_ops <= 3) return -1;

        auto testMult = [&](u64 m, int m_kind, uint32_t m_id, int m_ops) {
            if (m < 2 || m > (t >> 1) || m_ops + 2 >= best_ops) return;
            u64 q0 = t / m;
            u64 r0 = t - q0 * m;
            for (int step = 0; step < 2; step++) {
                u64 q = (step == 0) ? q0 : (q0 + 1);
                if (q < 2 || (u128)q * m > LIMIT) continue;
                u64 r = (step == 0) ? r0 : (q * m - t);
                char r_sgn = (step == 0) ? '+' : '-';
                int r_kind = -1; // -1=zero, 0=reg, 1=p1
                int r_id = -1;
                int r_ops = 0;
                if (r > 0) {
                    if (R_MAP.find(r, r_id)) { r_kind = 0; r_ops = 1; }
                    else if (r <= max_p1 && P1_MAP.find(r, r_id)) { r_kind = 1; r_ops = 2; }
                    else continue;
                }
                int base_ops = m_ops + 1 + r_ops;
                if (base_ops + 1 >= best_ops) continue;

                // Test q = |H +- B| for B in base_regs, H in R U P1 U P2
                for (int rb : base_regs) {
                    u64 vb = R[rb];
                    if (vb < 64) continue;
                    // 3 forms: (1) H = q + vb => q = H - vb, (2) H = q - vb => q = H + vb, (3) H = vb - q => q = vb - H
                    struct Form { u64 hv; char op; bool h_first; };
                    Form forms[3];
                    int nf = 0;
                    if ((u128)q + vb <= LIMIT) forms[nf++] = {q + vb, '-', true};
                    if (q > vb) forms[nf++] = {q - vb, '+', true};
                    if (vb > q) forms[nf++] = {vb - q, '-', false};

                    for (int fi = 0; fi < nf; fi++) {
                        u64 hv = forms[fi].hv;
                        int h_kind = -1;
                        uint32_t h_id = 0;
                        int h_ops = 100;
                        int hr = -1, hp1 = -1;
                        uint32_t hp2 = 0;
                        if (R_MAP.find(hv, hr)) { h_kind = 0; h_id = (uint32_t)hr; h_ops = 0; }
                        else if (hv <= max_p1 && P1_MAP.find(hv, hp1)) { h_kind = 1; h_id = (uint32_t)hp1; h_ops = 1; }
                        else if (hv <= max_p2 && P2_MAP.find(hv, hp2)) { h_kind = 2; h_id = hp2; h_ops = 2; }
                        else continue;

                        int tot_ops = base_ops + 1 + h_ops;
                        if (tot_ops >= best_ops) continue;

                        size_t snap = pool.size();
                        int nh = (h_kind == 0) ? mkLeaf((int)h_id) : (h_kind == 1 ? mkP1((int)h_id) : mkP2(h_id));
                        int nb = mkLeaf(rb);
                        int nq = forms[fi].h_first ? mkOp(forms[fi].op, nh, nb) : mkOp(forms[fi].op, nb, nh);
                        int nm = (m_kind == 0) ? mkLeaf((int)m_id) : (m_kind == 1 ? mkP1((int)m_id) : mkP2(m_id));
                        int nprod = mkOp('*', nm, nq);
                        int nfin = nprod;
                        if (r > 0) {
                            int nr = (r_kind == 0) ? mkLeaf(r_id) : mkP1(r_id);
                            nfin = mkOp(r_sgn, nprod, nr);
                        }
                        if (pool[nfin].regs_req <= max_regs && pool[nfin].ops < best_ops) {
                            best_ops = pool[nfin].ops;
                            best_root = nfin;
                        } else {
                            pool.resize(snap);
                        }
                    }
                }
            }
        };

        // 1. m in base_regs (2 <= m <= 65536)
        for (int ra : base_regs) {
            if (R[ra] >= 2 && R[ra] <= 65536) testMult(R[ra], 0, (uint32_t)ra, 0);
        }
        // 2. m in P1 (2 <= m <= 65536)
        for (const auto &[vm, p1i] : p1_sorted) {
            if (vm > 65536) break;
            if (vm >= 2) testMult(vm, 1, (uint32_t)p1i, 1);
        }
        // 3. m in P2 (2 <= m <= 4096, exact divisor t % m == 0 only, super fast!)
        for (u64 vm : p2_vals) {
            if (vm > 4096) break;
            if (vm >= 2 && t % vm == 0) {
                uint32_t p2m = 0;
                if (P2_MAP.find(vm, p2m)) testMult(vm, 2, p2m, 2);
            }
        }
        return best_root;
    }

    int searchStructuredFast(u64 t, int max_regs, int &best_ops) {
        int best_root = -1;
        if (max_regs < 2) return -1;

        // Top priority: bilinear hub-target difference/sum
        int bil_r = searchBilinearHubTarget(t, max_regs, best_ops);
        if (bil_r >= 0) best_root = bil_r;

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

    // Joint Quotient Super-Hub Promotion Pass (up to 6 rounds before final independent closing)
    // Discovers shared quotient hubs Q_{u,a} = round(G_u / a) and high-leverage P1/P2 super-hubs H*
    // that strictly save >= 2 ops across >= 2 unfinished targets, and materializes & pins them!
    void promoteSteinerSuperHubs(BeamState &S, const SelectedForest &F,
                                 std::vector<u64> &extra_hubs, std::vector<int> &extra_hub_regs) {
        for (int round = 0; round < 6; round++) {
            if (S.U_mask == 0 || S.n_pinned >= MAX_CONCURRENT_PINS) break;
            std::vector<int> u_rem;
            for (int ti : F.topo_order) {
                if ((S.U_mask & (1ULL << ti)) && TARGETS[ti] >= (1ULL << 18)) {
                    u_rem.push_back(ti);
                }
            }
            if (u_rem.size() < 2) break;

            init(S, 1);
            if (pin_slots.empty()) break;
            int max_regs = (int)scratch.size();
            if (max_regs < 3) break;

            // Collect divisors a in (R_live U P1) \cap [2^6, 2^28]
            struct DivA { u64 val; uint8_t ops; };
            std::vector<DivA> divs;
            divs.reserve(1024);
            for (int ra : base_regs) {
                u64 v = R[ra];
                if (v >= 64ULL && v <= (1ULL << 28)) divs.push_back({v, 0});
            }
            int p1_take = 0;
            for (const auto &[v, p1i] : p1_sorted) {
                if (v >= 64ULL && v <= (1ULL << 28)) {
                    divs.push_back({v, 1});
                    if (++p1_take >= 900) break;
                }
            }
            if (divs.empty()) break;

            // Baseline quick cost estimate per unfinished target in u_rem
            std::vector<double> base_cost(u_rem.size(), 12.0);
            for (size_t ui = 0; ui < u_rem.size(); ui++) {
                u64 gu = TARGETS[u_rem[ui]];
                double best_e = 1.5 + 0.25 * log2Fast(gu + 1);
                for (int ra : base_regs) {
                    u64 q = 0, r = 0;
                    double ev = evalDivisor(gu, R[ra], lad, q, r);
                    if (ev < best_e) best_e = ev;
                }
                base_cost[ui] = best_e;
            }

            // Extract rounded quotients Q_{u,a} = round(G_u / a) and remainders r_{u,a}
            struct QEntry {
                u64 Q;
                u64 r;
                uint16_t ui;
                uint8_t a_ops;
            };
            std::vector<QEntry> qlist;
            qlist.reserve(u_rem.size() * 600);

            // Track Mechanism ② hits directly when Q is in P1 or P2 (and 2^18 <= Q <= 2^38)
            std::unordered_map<u64, double> p12_gain;
            std::unordered_map<u64, uint64_t> p12_mask;
            p12_gain.reserve(4096);
            p12_mask.reserve(4096);

            for (size_t ui = 0; ui < u_rem.size(); ui++) {
                u64 gu = TARGETS[u_rem[ui]];
                double bc = base_cost[ui];
                for (const auto &da : divs) {
                    if (da.val >= gu) continue;
                    u64 q0 = gu / da.val;
                    u64 r0 = gu - q0 * da.val;
                    u64 q = q0, r = r0;
                    if (r0 > (da.val >> 1) && (u128)(q0 + 1) * da.val <= LIMIT) {
                        q = q0 + 1;
                        r = q * da.val - gu;
                    }
                    if (q < (1ULL << 10) || R_MAP.contains(q)) continue;
                    double r_est = (r == 0) ? 0.0 : (1.0 + quickEst(r));
                    double edge_with_q = (double)da.ops + 1.0 + r_est;
                    if (edge_with_q + 0.5 < bc) {
                        // Mechanism ②: Q in P1 U P2 \cap [2^18, 2^38]
                        if (q >= (1ULL << 18) && q <= (1ULL << 38) &&
                            (P1_MAP.contains(q) || P2_MAP.contains(q))) {
                            uint64_t bit = 1ULL << ui;
                            if (!(p12_mask[q] & bit)) {
                                p12_mask[q] |= bit;
                                p12_gain[q] += (bc - edge_with_q);
                            }
                        }
                        if (r == 0 || r <= (1ULL << 16) || R_MAP.contains(r) || P1_MAP.contains(r)) {
                            qlist.push_back({q, r, (uint16_t)ui, da.ops});
                        }
                    }
                }
            }

            // Collect top candidate super-hubs H* from both Mechanism ① (shared quotient diff) and Mechanism ②
            struct SuperCand {
                u64 H;
                double est_net;
                uint64_t u_mask;
            };
            std::vector<SuperCand> cands;
            cands.reserve(256);

            for (const auto &[q, gsum] : p12_gain) {
                uint64_t um = p12_mask[q];
                if (__builtin_popcountll(um) >= 2) {
                    double hcost = P1_MAP.contains(q) ? 1.0 : 2.0;
                    if (gsum - hcost >= 2.0) cands.push_back({q, gsum - hcost, um});
                }
            }

            // Mechanism ①: Sort qlist by Q and find shared quotient clusters (|Q_b - Q_a| in {0} U R U P1^{\le 16b})
            std::sort(qlist.begin(), qlist.end(), [](const QEntry &a, const QEntry &b) {
                if (a.Q != b.Q) return a.Q < b.Q;
                return a.r < b.r;
            });
            int nq = (int)qlist.size();
            std::unordered_set<u64> seen_q;
            for (int a = 0; a < nq; a++) {
                u64 qa = qlist[a].Q;
                if (!seen_q.insert(qa).second) continue;
                u64 win_d = std::min<u64>(65536ULL, qa >> 3);
                double best_sav[64];
                for (size_t i = 0; i < u_rem.size(); i++) best_sav[i] = 0.0;
                uint64_t um = 0;

                int lo = a;
                while (lo > 0 && a - lo < 24 && qa - qlist[lo - 1].Q <= win_d) lo--;
                int hi = a;
                while (hi + 1 < nq && hi - a < 24 && qlist[hi + 1].Q - qa <= win_d) hi++;

                for (int k = lo; k <= hi; k++) {
                    u64 dq = (qlist[k].Q >= qa) ? (qlist[k].Q - qa) : (qa - qlist[k].Q);
                    double dq_cost = 0.0;
                    if (dq > 0) {
                        if (R_MAP.contains(dq)) dq_cost = 1.0;
                        else if (dq <= 65536ULL && dq <= max_p1 && P1_MAP.contains(dq)) dq_cost = 2.0;
                        else if (dq <= 256ULL) dq_cost = 2.5;
                        else continue;
                    }
                    double r_est = (qlist[k].r == 0) ? 0.0 : (1.0 + quickEst(qlist[k].r));
                    double ec = dq_cost + (double)qlist[k].a_ops + 1.0 + r_est;
                    double sav = base_cost[qlist[k].ui] - ec;
                    if (sav > 0.8 && sav > best_sav[qlist[k].ui]) {
                        best_sav[qlist[k].ui] = sav;
                        um |= (1ULL << qlist[k].ui);
                    }
                }
                if (__builtin_popcountll(um) >= 2) {
                    double ssum = 0.0;
                    uint64_t m = um;
                    while (m) {
                        int ui = __builtin_ctzll(m);
                        m &= m - 1;
                        ssum += best_sav[ui];
                    }
                    double hc = quickEst(qa);
                    if (ssum - hc >= 1.8) {
                        cands.push_back({qa, ssum - hc, um});
                    }
                }
            }

            if (cands.empty()) break;
            std::sort(cands.begin(), cands.end(), [](const SuperCand &a, const SuperCand &b) {
                return a.est_net > b.est_net;
            });

            // Verify top 8 candidate super-hubs with exact buildPlan(H*) and pick highest true net gain >= 2.0
            u64 best_H = 0;
            double best_true_net = 1.99;
            std::vector<CNode> best_h_pool;
            int best_h_root = -1;
            int best_hit_cnt = 0;

            int check_lim = std::min((int)cands.size(), 8);
            for (int ci = 0; ci < check_lim; ci++) {
                u64 H = cands[ci].H;
                if (R_MAP.contains(H)) continue;
                pool.clear();
                int hroot = buildPlan(H, 0, max_regs, 8);
                if (hroot < 0) continue;
                int hops = pool[hroot].ops;
                if (hops <= 0 || hops > 7) continue;

                // Evaluate true net savings over u_rem using H as divisor
                double sum_sav = 0.0;
                int hits = 0;
                for (size_t ui = 0; ui < u_rem.size(); ui++) {
                    u64 gu = TARGETS[u_rem[ui]];
                    u64 q = 0, r = 0;
                    double ev_h = evalDivisor(gu, H, lad, q, r, H);
                    if (ev_h + 0.8 < base_cost[ui]) {
                        sum_sav += (base_cost[ui] - ev_h);
                        hits++;
                    }
                }
                double true_net = sum_sav - (double)hops;
                if (hits >= 2 && true_net > best_true_net) {
                    best_true_net = true_net;
                    best_H = H;
                    best_h_root = hroot;
                    best_h_pool = pool;
                    best_hit_cnt = hits;
                }
            }

            if (best_H == 0 || best_h_root < 0) break;

            // Materialize H* into pin_slots[0] and pin it!
            uint8_t dest = pin_slots[0];
            pool.swap(best_h_pool);
            uint8_t r_out = emitTree(best_h_root, 0, S, F, (int)dest, false);
            if (r_out == dest && S.R[dest] == best_H) {
                if (S.pin_refcnt[dest] == 0) S.n_pinned++;
                S.pin_refcnt[dest] = (uint8_t)std::min(255, (int)S.pin_refcnt[dest] + std::max(2, best_hit_cnt));
                S.evict_prio[dest] = 1;
                extra_hubs.push_back(best_H);
                extra_hub_regs.push_back((int)dest);
                // Immediately check if any remaining target became 1-op reachable!
                completeImmediate(S, F);
            } else {
                break;
            }
        }
    }

    // Close single cheapest remaining target (used on beam stall)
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
                if (S.pin_refcnt[d] == 0 && S.n_pinned < MAX_CONCURRENT_PINS) {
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

    // Topological-Order Arborescence Closer with Joint Quotient Super-Hub Promotion
    void closeAllArborescence(BeamState &S, const SelectedForest &F) {
        if (S.U_mask == 0) return;

        // Wave 1: Close unbuilt active Phase-0 hubs & high-value root/parent targets so they enter base_regs!
        {
            std::vector<int> need_hubs;
            for (int h = 0; h < (int)F.hubs.size(); h++) {
                if (S.hub_reg[h] >= 0 || S.hub_rem[h] == 0) continue;
                bool has_use = (S.hub_rem[h] >= 2);
                for (int ti = 0; ti < NT && !has_use; ti++) {
                    if ((S.U_mask & (1ULL << ti)) && F.edge[ti].hub_idx == h) {
                        if (F.edge[ti].kind == EDGE_SINGLE || F.edge[ti].kind == EDGE_STEINER_HUB) has_use = true;
                    }
                }
                if (has_use) need_hubs.push_back(h);
            }
            std::vector<int> need_parents;
            for (int ti : F.topo_order) {
                if (!(S.U_mask & (1ULL << ti))) continue;
                if (S.child_rem[ti] == 0 || S.target_reg[ti] >= 0) continue;
                // Only pre-build ROOT parents in Wave 1 (derived parents like T_12 wait for their own parent!)
                if (F.edge[ti].kind != EDGE_ROOT) continue;
                bool is_key_par = (S.child_rem[ti] >= 2);
                for (int ci : F.children[ti]) {
                    if (S.U_mask & (1ULL << ci)) {
                        auto ek = F.edge[ci].kind;
                        if (ek == EDGE_HORNER2 || ek == EDGE_RATIONAL_DIV || (ek == EDGE_SINGLE && F.edge[ci].d > 1)) {
                            is_key_par = true;
                            break;
                        }
                    }
                }
                if (is_key_par) {
                    need_parents.push_back(ti);
                    if ((int)need_parents.size() >= 6) break;
                }
            }

            int wave1_slots = (int)need_hubs.size() + (int)need_parents.size();
            if (wave1_slots > 0) {
                init(S, std::min(10, wave1_slots));
                int max_regs = (int)scratch.size();
                size_t p_idx = 0;
                for (int h : need_hubs) {
                    if (p_idx >= pin_slots.size() || S.n_pinned >= MAX_CONCURRENT_PINS) break;
                    int existing = -1;
                    if (R_MAP.find(F.hubs[h], existing)) {
                        if (S.pin_refcnt[existing] == 0) S.n_pinned++;
                        S.pin_refcnt[existing] = (uint8_t)std::min(255, (int)S.pin_refcnt[existing] + (int)S.hub_rem[h]);
                        S.hub_reg[h] = (int8_t)existing;
                        continue;
                    }
                    pool.clear();
                    int root = buildPlan(F.hubs[h], 0, max_regs);
                    if (root >= 0 && pool[root].ops <= 8) {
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
                    if (p_idx >= pin_slots.size() || S.n_pinned >= MAX_CONCURRENT_PINS) break;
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
                completeImmediate(S, F);
            }
        }
        if (S.U_mask == 0) return;

        // Wave 1.5: Joint Quotient Super-Hub Promotion Pass (up to 6 rounds) for remaining large roots!
        std::vector<u64> extra_hubs;
        std::vector<int> extra_hub_regs;
        promoteSteinerSuperHubs(S, F, extra_hubs, extra_hub_regs);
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
                auto simRel = [&](int p) {
                    if (p >= 0 && sim_rem[p] > 0) {
                        sim_rem[p]--;
                        if (sim_rem[p] == 0 && sim_pinned[p]) { sim_pinned[p] = false; cur_pins--; }
                    }
                };
                if (e.kind == EDGE_SINGLE || e.kind == EDGE_HORNER2 || e.kind == EDGE_RATIONAL_DIV) {
                    simRel(e.par1);
                } else if (e.kind == EDGE_PAIR) {
                    simRel(e.par1);
                    if (e.par2 != e.par1) simRel(e.par2);
                }
                if (sim_rem[ti] > 0 && S.target_reg[ti] < 0) {
                    sim_pinned[ti] = true;
                    cur_pins++;
                    if (cur_pins > max_future_pins) max_future_pins = cur_pins;
                }
            }
        }

        // Step 3: Build CloserCtx with dynamic pin_slots (respecting Interval Max-Clique <= 24, keeping >= 18 base_regs!)
        int avail_pin_budget = std::max(3, MAX_CONCURRENT_PINS - (int)S.n_pinned);
        init(S, std::min({max_future_pins, avail_pin_budget, 8}));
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

        // Helper structure for Horner/Rational/Steiner closing plan
        struct HPlanStep {
            char op;
            u64 cval;
            std::vector<CNode> cpool;
            int croot;
        };

        // Step 4: Sweep remaining targets in strict topological order (roots -> children)
        // Perform one mid-sweep refresh so newly completed lower targets enter base_regs/P1/P2 for big upper targets!
        int closed_in_sweep = 0;
        bool did_mid_refresh = false;
        auto findLiveReg = [&](u64 val) -> int {
            int r = -1;
            if (R_MAP.find(val, r) && S.R[r] == val) return r;
            for (int k = 0; k < NR; k++) {
                if (S.R[k] == val) return k;
            }
            return -1;
        };

        for (int ti : F.topo_order) {
            if (!(S.U_mask & (1ULL << ti))) continue;
            if (!did_mid_refresh && closed_in_sweep >= 6 && __builtin_popcountll(S.U_mask) >= 6) {
                did_mid_refresh = true;
                promoteSteinerSuperHubs(S, F, extra_hubs, extra_hub_regs);
                if (!(S.U_mask & (1ULL << ti))) continue;
                int avail_p = std::max(3, MAX_CONCURRENT_PINS - (int)S.n_pinned);
                init(S, std::min({max_future_pins, avail_p, 8}));
                prev_reg = -1;
                if (scratch.size() >= 5) {
                    prev_reg = scratch.back();
                    scratch.pop_back();
                }
                max_regs = (int)scratch.size();
                have_prev = false;
            }
            u64 t = TARGETS[ti];
            bool need_pin = (S.child_rem[ti] > 0 && S.target_reg[ti] < 0);
            int dest_pin = need_pin ? allocPinSlot() : -1;
            int final_dest = (dest_pin >= 0) ? dest_pin : prev_reg;

            enum PlanType { PT_NONE, PT_DIRECT, PT_DIFF, PT_HUBDIV, PT_SINGLE, PT_PAIR, PT_HORNER };
            PlanType best_pt = PT_NONE;
            int best_ops = 1 << 28;

            // (1) Direct synthesis plan (includes priority Bilinear Hub-Target closer!)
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

            // (3) Live hub exact division (Phase-0 hubs + Phase-2 promoted super-hubs)
            std::vector<CNode> hub_pool;
            int hub_root = -1;
            int hub_reg_use = -1;
            auto tryHubDiv = [&](u64 g, int rg) {
                if (rg < 0 || S.R[rg] != g || t <= g || t % g != 0) return;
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
            };
            for (int h = 0; h < (int)F.hubs.size(); h++) {
                int rg = S.hub_reg[h];
                if (rg < 0) R_MAP.find(F.hubs[h], rg);
                tryHubDiv(F.hubs[h], rg);
            }
            for (size_t eh = 0; eh < extra_hubs.size(); eh++) {
                tryHubDiv(extra_hubs[eh], extra_hub_regs[eh]);
            }

            // (4a) Fast cross-parent & cross-hub bilinear search across live pinned parents + hubs
            std::vector<CNode> pp_q_pool, pp_r_pool;
            int pp_q_root = -1, pp_r_root = -1;
            int pp_rpar = -1;
            char pp_sign = '+';
            u64 pp_qval = 1, pp_rval = 0;
            if (best_ops > 2) {
                std::vector<int> anchor_regs;
                anchor_regs.reserve(32);
                for (int pi = 0; pi < NT; pi++) {
                    if (S.target_reg[pi] >= 0) anchor_regs.push_back(S.target_reg[pi]);
                }
                for (int h = 0; h < (int)F.hubs.size(); h++) {
                    if (S.hub_reg[h] >= 0) anchor_regs.push_back(S.hub_reg[h]);
                }
                for (int rg : extra_hub_regs) {
                    if (rg >= 0) anchor_regs.push_back(rg);
                }
                std::sort(anchor_regs.begin(), anchor_regs.end());
                anchor_regs.erase(std::unique(anchor_regs.begin(), anchor_regs.end()), anchor_regs.end());

                int np1s = (int)p1_sorted.size();
                int np2s = (int)p2_vals.size();
                for (int rp : anchor_regs) {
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

                    for (int rb : base_regs) {
                        u64 vq = R[rb];
                        if (vq >= 2 && (u128)vq * vp <= LIMIT) tryParentQ(vq, 0, 0, (uint32_t)rb);
                    }
                    if (np1s > 0 && best_ops > 3) {
                        auto it = std::lower_bound(p1_sorted.begin(), p1_sorted.end(), std::make_pair(q_want, -1));
                        int pos = (int)(it - p1_sorted.begin());
                        int lo = std::max(0, pos - 24);
                        int hi = std::min(np1s - 1, pos + 24);
                        for (int j = lo; j <= hi; j++) {
                            if (p1_sorted[j].first >= 2) tryParentQ(p1_sorted[j].first, 1, 1, (uint32_t)p1_sorted[j].second);
                        }
                    }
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

            // (4b) Evaluate selected forest edge AND top live-ready candidate edges from D.cand_edges[ti]!
            std::vector<TargetEdge> eval_edges;
            eval_edges.reserve(10);
            eval_edges.push_back(F.edge[ti]);
            if (F.disc != nullptr) {
                const auto &ce = F.disc->cand_edges[ti];
                int lim = std::min((int)ce.size(), 8);
                for (int ci = 0; ci < lim; ci++) {
                    if (ce[ci].kind != EDGE_ROOT) eval_edges.push_back(ce[ci]);
                }
            }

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

            std::vector<CNode> pr_pool;
            int pr_root = -1;
            int p_rp1 = -1, p_rp2 = -1;
            TargetEdge win_pair_edge;

            int h_base_reg = -1;
            std::vector<HPlanStep> h_steps;

            for (size_t ei = 0; ei < eval_edges.size(); ei++) {
                const auto &e = eval_edges[ei];
                bool is_forest_edge = (ei == 0);

                if (e.kind == EDGE_SINGLE && e.par1 >= 0) {
                    int rpar = S.target_reg[e.par1];
                    if (rpar < 0 || S.R[rpar] != TARGETS[e.par1]) rpar = findLiveReg(TARGETS[e.par1]);
                    if (rpar >= 0 && S.R[rpar] == TARGETS[e.par1]) {
                        bool ok = true;
                        int ops = 0;
                        std::vector<CNode> lq_pool, lr_pool, ld_pool;
                        int lq_root = -1, lr_root = -1, ld_root = -1;

                        if (e.qp > 1) {
                            pool.clear();
                            lq_root = buildPlan(e.qp, 0, max_regs, best_ops - 1);
                            if (lq_root < 0) ok = false;
                            else { ops += pool[lq_root].ops + 1; lq_pool = pool; }
                        }
                        int rd = -1;
                        if (ok && e.d > 1) {
                            if (is_forest_edge && e.hub_idx >= 0 && S.hub_reg[e.hub_idx] >= 0 &&
                                S.R[S.hub_reg[e.hub_idx]] == e.d) {
                                rd = S.hub_reg[e.hub_idx];
                            } else {
                                rd = findLiveReg(e.d);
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
                } else if (e.kind == EDGE_PAIR && e.par1 >= 0 && e.par2 >= 0) {
                    int rp1 = S.target_reg[e.par1];
                    if (rp1 < 0 || S.R[rp1] != TARGETS[e.par1]) rp1 = findLiveReg(TARGETS[e.par1]);
                    int rp2 = S.target_reg[e.par2];
                    if (rp2 < 0 || S.R[rp2] != TARGETS[e.par2]) rp2 = findLiveReg(TARGETS[e.par2]);
                    if (rp1 >= 0 && rp2 >= 0 && S.R[rp1] == TARGETS[e.par1] && S.R[rp2] == TARGETS[e.par2]) {
                        int base_p_ops = DiscoveryData::smallMulOps(std::abs(e.ca)) +
                                         DiscoveryData::smallMulOps(std::abs(e.cb)) + 1;
                        if (e.rp == 0) {
                            if (base_p_ops < best_ops) {
                                best_pt = PT_PAIR;
                                best_ops = base_p_ops;
                                p_rp1 = rp1; p_rp2 = rp2;
                                pr_root = -1;
                                win_pair_edge = e;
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
                                win_pair_edge = e;
                            }
                        }
                    }
                } else if (e.kind == EDGE_HORNER2 || e.kind == EDGE_RATIONAL_DIV || e.kind == EDGE_STEINER_HUB) {
                    int rb = -1;
                    u64 bval = 0;
                    if (e.kind == EDGE_STEINER_HUB) {
                        if (is_forest_edge && e.hub_idx >= 0 && e.hub_idx < (int)F.hubs.size()) {
                            bval = F.hubs[e.hub_idx];
                            rb = S.hub_reg[e.hub_idx];
                            if (rb < 0 || S.R[rb] != bval) rb = findLiveReg(bval);
                        } else if (!is_forest_edge && F.disc != nullptr && e.hub_idx >= 0 &&
                                   e.hub_idx < (int)F.disc->G_hubs.size()) {
                            bval = F.disc->G_hubs[e.hub_idx];
                            rb = findLiveReg(bval);
                        }
                    } else if (e.par1 >= 0) {
                        bval = TARGETS[e.par1];
                        rb = S.target_reg[e.par1];
                        if (rb < 0 || S.R[rb] != bval) rb = findLiveReg(bval);
                    }
                    if (rb >= 0 && S.R[rb] == bval) {
                        std::vector<std::pair<char, u64>> raw_steps;
                        if (e.c0 > 1) raw_steps.push_back({'*', e.c0});
                        if (e.d0 > 0) raw_steps.push_back({(char)(e.s0 > 0 ? '+' : '-'), e.d0});
                        if (e.m2 > 1) raw_steps.push_back({'*', e.m2});
                        if (e.d2 > 0) raw_steps.push_back({(char)(e.s2 > 0 ? '+' : '-'), e.d2});
                        if (e.m1 > 1) raw_steps.push_back({'*', e.m1});
                        if (e.d1 > 0) raw_steps.push_back({(char)(e.s1 > 0 ? '+' : '-'), e.d1});
                        if (e.c_div > 1) raw_steps.push_back({'/', e.c_div});

                        std::vector<HPlanStep> loc_steps;
                        int tot_ops = 0;
                        bool ok = !raw_steps.empty();
                        for (size_t si = 0; si < raw_steps.size() && ok; si++) {
                            int rem_b = best_ops - tot_ops - (int)(raw_steps.size() - si);
                            if (rem_b < 0) { ok = false; break; }
                            int s_regs = (si == 0) ? max_regs : (max_regs - 1);
                            pool.clear();
                            int cr = buildPlan(raw_steps[si].second, 0, s_regs, rem_b + 1);
                            if (cr < 0) { ok = false; break; }
                            tot_ops += pool[cr].ops + 1;
                            loc_steps.push_back({raw_steps[si].first, raw_steps[si].second, pool, cr});
                        }
                        if (ok && tot_ops < best_ops) {
                            best_pt = PT_HORNER;
                            best_ops = tot_ops;
                            h_base_reg = rb;
                            h_steps.swap(loc_steps);
                        }
                    }
                }
            }

            // Emit the winning plan!
            uint8_t r_out = scratch[0];
            if (best_pt == PT_HORNER) {
                uint8_t cur_r = (uint8_t)h_base_reg;
                u64 cur_v = S.R[h_base_reg];
                for (size_t si = 0; si < h_steps.size(); si++) {
                    bool is_last = (si + 1 == h_steps.size());
                    int s_off = (si == 0) ? 0 : 1;
                    pool.swap(h_steps[si].cpool);
                    uint8_t rc = emitTree(h_steps[si].croot, s_off, S, F, -1, false);
                    u64 nv = 0;
                    applyOp(h_steps[si].op, cur_v, h_steps[si].cval, nv);
                    uint8_t dest = (is_last && final_dest >= 0) ? (uint8_t)final_dest : scratch[0];
                    emitInstr(S, F, h_steps[si].op, cur_r, rc, dest, nv, false);
                    cur_r = dest;
                    cur_v = nv;
                }
                r_out = cur_r;
            } else if (best_pt == PT_SINGLE) {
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
                uint8_t ra = emitSmallMul(S, F, (uint8_t)p_rp1, std::abs(win_pair_edge.ca), scratch[0], false);
                uint8_t rb = emitSmallMul(S, F, (uint8_t)p_rp2, std::abs(win_pair_edge.cb), scratch[1], false);
                char cop = (win_pair_edge.ca > 0 && win_pair_edge.cb > 0) ? '+' : '-';
                uint8_t lhs = (win_pair_edge.ca < 0 && win_pair_edge.cb > 0) ? rb : ra;
                uint8_t rhs = (win_pair_edge.ca < 0 && win_pair_edge.cb > 0) ? ra : rb;
                u64 comb = 0;
                applyOp(cop, S.R[lhs], S.R[rhs], comb);
                uint8_t cdest = (win_pair_edge.rp == 0 && final_dest >= 0) ? (uint8_t)final_dest : scratch[0];
                emitInstr(S, F, cop, lhs, rhs, cdest, comb, false);
                if (win_pair_edge.rp > 0) {
                    pool.swap(pr_pool);
                    uint8_t rr = emitTree(pr_root, 1, S, F, -1, false);
                    uint8_t fdest = (final_dest >= 0) ? (uint8_t)final_dest : scratch[0];
                    emitInstr(S, F, win_pair_edge.sign, cdest, rr, fdest, t, false);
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
            closed_in_sweep++;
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

    // 1. Unbuilt active G_hubs (weight 2.6)
    for (int h = 0; h < (int)F.hubs.size(); h++) {
        if (S.hub_rem[h] > 0 && S.hub_reg[h] < 0) {
            addGoal(F.hubs[h], 2.6, false);
        }
    }
    // 2. Unfinished root targets / ROOT_DIV quotients
    for (int ti : F.topo_order) {
        if (!(S.U_mask & (1ULL << ti))) continue;
        const auto &e = F.edge[ti];
        double w = (S.child_rem[ti] > 0) ? 1.75 : 1.0;
        if (e.kind == EDGE_ROOT) {
            addGoal(TARGETS[ti], w, true);
        } else if (e.kind == EDGE_ROOT_DIV) {
            addGoal(e.qp, w, false);
        }
    }
    // 3. Active child-edge subgoals whose parent(s) or hub are ALREADY live in R!
    for (int ti : F.topo_order) {
        if (!(S.U_mask & (1ULL << ti))) continue;
        const auto &e = F.edge[ti];
        if (e.kind == EDGE_SINGLE && e.par1 >= 0 && R_MAP.contains(TARGETS[e.par1])) {
            if (e.d > 1 && !R_MAP.contains(e.d)) addGoal(e.d, 2.0, false);
            if (e.qp > 1) addGoal(e.qp, 1.25, false);
            if (e.rp > 0) {
                if (e.d > 1 && R_MAP.contains(e.d)) {
                    u64 diff = (e.rp > e.d) ? (e.rp - e.d) : (e.d - e.rp);
                    if (diff <= 64) addGoal(diff, 1.4, false);
                    else addGoal(e.rp, 1.15, false);
                } else {
                    addGoal(e.rp, 1.15, false);
                }
            }
        } else if ((e.kind == EDGE_HORNER2 || e.kind == EDGE_RATIONAL_DIV) &&
                   e.par1 >= 0 && R_MAP.contains(TARGETS[e.par1])) {
            if (e.c0 > 1) addGoal(e.c0, 1.35, false);
            if (e.d0 > 0) addGoal(e.d0, 1.35, false);
            if (e.m2 > 1) addGoal(e.m2, 1.35, false);
            if (e.d2 > 0) addGoal(e.d2, 1.30, false);
            if (e.m1 > 1) addGoal(e.m1, 1.35, false);
            if (e.d1 > 0) addGoal(e.d1, 1.30, false);
            if (e.c_div > 1) addGoal(e.c_div, 1.35, false);
        } else if (e.kind == EDGE_STEINER_HUB && e.hub_idx >= 0 &&
                   e.hub_idx < (int)F.hubs.size() && R_MAP.contains(F.hubs[e.hub_idx])) {
            if (e.d0 > 0) addGoal(e.d0, 1.4, false);
            if (e.m2 > 1) addGoal(e.m2, 1.4, false);
            if (e.d2 > 0) addGoal(e.d2, 1.3, false);
            if (e.m1 > 1) addGoal(e.m1, 1.4, false);
            if (e.d1 > 0) addGoal(e.d1, 1.3, false);
            if (e.c_div > 1) addGoal(e.c_div, 1.4, false);
        } else if (e.kind == EDGE_PAIR && e.par1 >= 0 && e.par2 >= 0 &&
                   R_MAP.contains(TARGETS[e.par1]) && R_MAP.contains(TARGETS[e.par2])) {
            if (e.rp > 0) addGoal(e.rp, 1.25, false);
        }
    }
    // 4. Remaining essential M_vals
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

    uint64_t has_d1_mask = 0;
    for (int gi = 0; gi < n_goals; gi++) {
        int p1i = -1;
        if (goals[gi].val <= max_p1 && P1_MAP.find(goals[gi].val, p1i)) {
            out.scores[p1i] += 18.0 * goals[gi].w;
            has_d1_mask |= (1ULL << gi);
        }
    }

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
                if (ec < base_E[f]) gain += ag.w * (base_E[f] - ec);
                double nq = lad.psiWithOnly(best_q[f], c, base_q_psi[f]);
                double nr = lad.psiWithOnly(best_r[f], c, base_r_psi[f]);
                double diff_qr = (base_q_psi[f] + base_r_psi[f]) - (nq + nr);
                if (diff_qr > 0.0) gain += 0.6 * ag.w * diff_qr;
            }
            if (bit_cnt[cb] == 0 && cb >= 1 && cb <= 28 && S.n_live < 44) gain += 0.45 * n_far * 0.1;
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

    bool has_evict0 = false;
    if (S.n_live >= 42) {
        for (int r = 0; r < NR; r++) {
            if (S.R[r] != 0 && S.pin_refcnt[r] == 0 && S.evict_prio[r] == 0) {
                has_evict0 = true;
                break;
            }
        }
    }
    double reg_pen = (S.n_live >= 43 && !has_evict0) ? (-0.4 * (S.n_live - 42)) : 0.0;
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
        } else if (e.kind == EDGE_HORNER2 || e.kind == EDGE_RATIONAL_DIV || e.kind == EDGE_STEINER_HUB) {
            double c = 0.0;
            if (e.c0 > 1) c += 1.0 + lad.psi(e.c0);
            if (e.d0 > 0) c += 1.0 + lad.psi(e.d0);
            if (e.m2 > 1) c += 1.0 + lad.psi(e.m2);
            if (e.d2 > 0) c += 1.0 + lad.psi(e.d2);
            if (e.m1 > 1) c += 1.0 + lad.psi(e.m1);
            if (e.d1 > 0) c += 1.0 + lad.psi(e.d1);
            if (e.c_div > 1) c += 1.0 + lad.psi(e.c_div);
            sum += std::max(1.2, c);
        } else if (e.kind == EDGE_PAIR) {
            double c = DiscoveryData::smallMulOps(std::abs(e.ca)) +
                       DiscoveryData::smallMulOps(std::abs(e.cb)) + 1.0 +
                       (e.rp > 0 ? 1.0 + lad.psi(e.rp) : 0.0);
            sum += c;
        }
    }
    for (int h = 0; h < (int)F.hubs.size(); h++) {
        if (S.hub_rem[h] > 0 && S.hub_reg[h] < 0 && !R_MAP.contains(F.hubs[h])) {
            sum += 0.85 * lad.psi(F.hubs[h]);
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

    double secs_budget = 4.0;
    u64 base_seed = 0;
    int beam_width = 16;
    int branch_k = 7;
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
        TARGET_SET.clear();
        for (int i = 0; i < NT; i++) {
            ss >> TARGETS[i];
            TARGET_SET.insert(TARGETS[i]);
        }

        double t_start = nowSec();
        double t_end = t_start + secs_budget;

        // Phase 0a: Extended S_2 + 2-Stage Horner Reverse Peel & Steiner Super-Hub Discovery
        DiscoveryData disc = discoverHornerSuperHubForest();
        double t_disc = nowSec() - t_start;

        // Diagnostic count of discovered non-root edges on seed=0 forest
        SelectedForest f0_diag = selectForestIntervalPins(disc, 0, 0.0, 0, 0.75);
        int n_derived = 0, n_horner = 0, n_steiner = 0;
        for (int ti = 0; ti < NT; ti++) {
            auto ek = f0_diag.edge[ti].kind;
            if (ek != EDGE_ROOT) n_derived++;
            if (ek == EDGE_HORNER2 || ek == EDGE_RATIONAL_DIV) n_horner++;
            if (ek == EDGE_STEINER_HUB) n_steiner++;
        }

        struct Sol {
            std::vector<Instr> prog;
            std::vector<u64> vset;
        };
        std::vector<Sol> pool;

        int target_attempts = (multi_out > 0) ? std::max(multi_out + 2, 10) : 1000000;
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
                double slice = std::max(0.85, secs_budget / 4.0);
                attempt_deadline = std::min(t_end, now + slice);
            }

            u64 sd = base_seed + (u64)attempt;
            double cur_jitter = jitter;
            if (sd > 0) {
                static constexpr double JMULT[10] = {0.4, 0.85, 1.3, 1.9, 2.5, 0.6, 1.1, 1.6, 2.2, 1.0};
                cur_jitter = jitter * JMULT[attempt % 10];
            }
            // Orthogonal multi-regime portfolio across attempts:
            //   full Horner+Steiner (0.75, 1.25, 1.90), high-SNR hubs-only (mode=1), and pure Hcub+SuperHub (mode=2)
            int fmode = 0;
            double min_sav = 0.75;
            int slot = attempt % 10;
            if (slot == 0 || slot == 1) { fmode = 0; min_sav = 0.75; }
            else if (slot == 2 || slot == 3) { fmode = 0; min_sav = 1.35; }
            else if (slot == 4 || slot == 5) { fmode = 0; min_sav = 2.00; }
            else if (slot == 6 || slot == 7) { fmode = 1; min_sav = 1.20; }
            else { fmode = 2; min_sav = 0.75; }

            SelectedForest forest = selectForestIntervalPins(disc, (attempt == 0 && base_seed == 0) ? 0ULL : sd,
                                                             cur_jitter, fmode, min_sav);

            int cutoff = 4096;
            if (multi_out == 0 && !pool.empty()) {
                cutoff = (int)pool[0].prog.size() + 8;
            }
            // Adaptive beam width to guarantee full Phase-1 completion within per-attempt slice
            double slice_s = attempt_deadline - now;
            int eff_beam = beam_width;
            int eff_branch = branch_k;
            if (slice_s < 0.45) {
                eff_beam = std::min(beam_width, 6);
                eff_branch = std::min(branch_k, 4);
            } else if (slice_s < 0.90) {
                eff_beam = std::min(beam_width, 10);
                eff_branch = std::min(branch_k, 5);
            }
            auto prog = runBeamAttempt(forest, sd, eff_beam, eff_branch, cur_jitter, attempt_deadline, cutoff);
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

        if (pool.empty()) {
            SelectedForest forest = selectForestIntervalPins(disc, 0, 0.0, 2, 0.75);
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
            fprintf(stderr, "%s len %zu attempts %d hubs %zu derived %d/%d (horner=%d steiner=%d maxpin=%d) disc %.3fs time %.3fs\n",
                    pid.c_str(), best.size(), attempt, disc.G_hubs.size(), n_derived, NT,
                    n_horner, n_steiner, f0_diag.max_concurrent_pins, t_disc, elapsed);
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
                    if (jaccard(pool[i].vset, pool[c].vset) > 0.995) { dup = true; break; }
                }
                if (!dup) chosen.push_back((int)i);
            }
            for (size_t i = 0; i < pool.size() && (int)chosen.size() < multi_out; i++) {
                if (std::find(chosen.begin(), chosen.end(), (int)i) == chosen.end()) {
                    chosen.push_back((int)i);
                }
            }
            fprintf(stderr, "%s multi %zu/%zu best %zu worst %zu hubs %zu derived %d/%d (horner=%d steiner=%d maxpin=%d) disc %.3fs time %.3fs\n",
                    pid.c_str(), chosen.size(), pool.size(), pool[chosen.front()].prog.size(),
                    pool[chosen.back()].prog.size(), disc.G_hubs.size(), n_derived, NT,
                    n_horner, n_steiner, f0_diag.max_concurrent_pins, t_disc, elapsed);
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
