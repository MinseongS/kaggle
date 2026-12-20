// Santa 2026 — Constructible 2-Op Shared Composite Modulus Injection & Cluster-Consecutive LNS
// Binary: bin/shared_modulus_lns
//
// Compile:
//   g++ -O3 -std=c++20 -march=native cpp/shared_modulus_lns.cpp -o bin/shared_modulus_lns
//
// CLI:
//   bin/shared_modulus_lns <secs> <seed> [max_mod_cands=180000] [top_eval=64]
//   VW_CPU=1 uses clock_gettime(CLOCK_PROCESS_CPUTIME_ID).

#include "core.h"

#include <cmath>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <limits>
#include <numeric>

static const bool USECPU = (std::getenv("VW_CPU") && std::atoi(std::getenv("VW_CPU")) != 0);
static const bool SDEBUG = (std::getenv("SHMOD_DEBUG") && std::atoi(std::getenv("SHMOD_DEBUG")) != 0);

static inline double nowSec() {
    if (USECPU) {
        timespec ts;
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
        return ts.tv_sec + ts.tv_nsec * 1e-9;
    }
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static inline size_t hash64(u64 x) {
    x ^= x >> 31;
    x *= 0x9E3779B97F4A7C15ULL;
    x ^= x >> 29;
    return (size_t)x;
}

// ---------- 128-bit target bitmask (supports up to 128 targets) ----------
struct TMask {
    u64 lo = 0;
    u64 hi = 0;
    inline bool empty() const { return (lo | hi) == 0; }
    inline void set(int b) {
        if (b < 64) lo |= (1ULL << b);
        else if (b < 128) hi |= (1ULL << (b - 64));
    }
    inline void clear(int b) {
        if (b < 64) lo &= ~(1ULL << b);
        else if (b < 128) hi &= ~(1ULL << (b - 64));
    }
    inline bool test(int b) const {
        if (b < 64) return (lo >> b) & 1ULL;
        if (b < 128) return (hi >> (b - 64)) & 1ULL;
        return false;
    }
    inline int popcount() const {
        return __builtin_popcountll(lo) + __builtin_popcountll(hi);
    }
    inline bool isSubsetOf(const TMask &o) const {
        return ((lo & ~o.lo) | (hi & ~o.hi)) == 0;
    }
    inline bool operator==(const TMask &o) const { return lo == o.lo && hi == o.hi; }
    inline bool operator!=(const TMask &o) const { return lo != o.lo || hi != o.hi; }
    inline TMask &operator|=(const TMask &o) { lo |= o.lo; hi |= o.hi; return *this; }
    inline TMask operator|(const TMask &o) const { return {lo | o.lo, hi | o.hi}; }
    static inline TMask single(int b) { TMask m; m.set(b); return m; }
};

// ---------- Exact standalone 48-register program verifier ----------
struct ProgRec {
    std::vector<std::array<int, 4>> prog;
    std::vector<char> ops;
    size_t size() const { return prog.size(); }
};

static bool verifyProg(const ProgRec &P,
                       int *out_peak = nullptr,
                       int *out_tight46 = nullptr,
                       int *out_long120 = nullptr) {
    if (P.prog.size() != P.ops.size() || P.prog.size() > 4096) return false;
    u64 R[NR];
    bool valid[NR];
    std::memset(valid, 0, sizeof(valid));
    std::unordered_set<u64> need(TARGETS.begin(), TARGETS.end());
    for (int i = 0; i < (int)STARTS.size(); ++i) {
        if (i >= NR) return false;
        R[i] = STARTS[i];
        valid[i] = true;
        need.erase(STARTS[i]);
    }
    int L = (int)P.prog.size();
    std::vector<int> last_use;
    bool need_metrics = (out_peak || out_tight46 || out_long120);
    if (need_metrics) {
        last_use.assign(L, -1);
        int cur_def[NR];
        for (int r = 0; r < NR; ++r) cur_def[r] = -1;
        for (int k = 0; k < L; ++k) {
            int a = P.prog[k][1], b = P.prog[k][2], d = P.prog[k][3];
            if (a >= 0 && a < NR && cur_def[a] >= 0) last_use[cur_def[a]] = k;
            if (b >= 0 && b < NR && cur_def[b] >= 0) last_use[cur_def[b]] = k;
            if (d >= 0 && d < NR) cur_def[d] = k;
        }
    }
    for (int k = 0; k < L; ++k) {
        char op = P.ops[k];
        int a = P.prog[k][1], b = P.prog[k][2], d = P.prog[k][3];
        if (a < 0 || a >= NR || b < 0 || b >= NR || d < 0 || d >= NR) return false;
        if (!valid[a] || !valid[b]) return false;
        u64 out = 0;
        if (!apply(op, R[a], R[b], out)) return false;
        R[d] = out;
        valid[d] = true;
        need.erase(out);
    }
    if (!need.empty()) return false;

    if (need_metrics) {
        int cur_def[NR];
        int start_last[NR];
        for (int r = 0; r < NR; ++r) { cur_def[r] = -2; start_last[r] = -1; }
        for (int i = 0; i < (int)STARTS.size(); ++i) cur_def[i] = -1;
        for (int k = 0; k < L; ++k) {
            int a = P.prog[k][1], b = P.prog[k][2], d = P.prog[k][3];
            if (cur_def[a] == -1) start_last[a] = k;
            if (cur_def[b] == -1) start_last[b] = k;
            cur_def[d] = k;
        }
        bool live_reg[NR];
        std::memset(live_reg, 0, sizeof(live_reg));
        int live = 0;
        for (int i = 0; i < (int)STARTS.size(); ++i) {
            cur_def[i] = -1;
            if (start_last[i] >= 0) { live_reg[i] = true; live++; }
        }
        for (int r = (int)STARTS.size(); r < NR; ++r) cur_def[r] = -2;
        int peak = live;
        int tight46 = 0;
        int long120 = 0;
        for (int k = 0; k < L; ++k) {
            if (last_use[k] >= 0 && (last_use[k] - k) >= 120) long120++;
            int a = P.prog[k][1], b = P.prog[k][2], d = P.prog[k][3];
            if (live_reg[a]) {
                int da = cur_def[a];
                if ((da == -1 && start_last[a] == k) || (da >= 0 && last_use[da] == k)) {
                    live_reg[a] = false;
                    live--;
                }
            }
            if (b != a && live_reg[b]) {
                int db = cur_def[b];
                if ((db == -1 && start_last[b] == k) || (db >= 0 && last_use[db] == k)) {
                    live_reg[b] = false;
                    live--;
                }
            }
            if (!live_reg[d]) { live_reg[d] = true; live++; }
            if (live > peak) peak = live;
            if (live >= 46) tight46++;
            cur_def[d] = k;
            if (last_use[k] < 0) {
                live_reg[d] = false;
                live--;
            }
        }
        if (out_peak) *out_peak = peak;
        if (out_tight46) *out_tight46 = tight46;
        if (out_long120) *out_long120 = long120;
    }
    return true;
}

// ---------- Fast open-addressing map with 128KB L2 Bloom filter ----------
struct FastWMap {
    struct Slot {
        u64 k;
        int v;
        uint32_t g;
    };
    std::vector<Slot> tab;
    std::vector<u64> bloom;
    uint32_t gen = 1;
    size_t mask = 0;
    static constexpr size_t BLOOM_WORDS = 16384; // 1M bits = 128 KB
    static constexpr size_t BLOOM_MASK = BLOOM_WORDS - 1;

    FastWMap() : bloom(BLOOM_WORDS, 0) {}

    void reset(size_t cap) {
        size_t n = 16;
        while (n < cap * 2) n <<= 1;
        if (n > tab.size()) {
            tab.assign(n, {0, 0, 0});
            gen = 0;
        }
        mask = tab.size() - 1;
        ++gen;
        if (gen == 0) {
            for (auto &s : tab) s.g = 0;
            gen = 1;
        }
        std::fill(bloom.begin(), bloom.end(), 0ULL);
    }

    inline void put_or_overwrite(u64 key, int val) {
        size_t h1 = hash64(key);
        size_t h2 = hash64(key ^ 0xD6E8FEB86659FD93ULL);
        bloom[(h1 >> 6) & BLOOM_MASK] |= (1ULL << (h1 & 63));
        bloom[(h2 >> 6) & BLOOM_MASK] |= (1ULL << (h2 & 63));
        size_t i = h1 & mask;
        while (tab[i].g == gen) {
            if (tab[i].k == key) { tab[i].v = val; return; }
            i = (i + 1) & mask;
        }
        tab[i] = {key, val, gen};
    }

    inline bool put_if_absent(u64 key, int val) {
        size_t h1 = hash64(key);
        size_t i = h1 & mask;
        while (tab[i].g == gen) {
            if (tab[i].k == key) return false;
            i = (i + 1) & mask;
        }
        size_t h2 = hash64(key ^ 0xD6E8FEB86659FD93ULL);
        bloom[(h1 >> 6) & BLOOM_MASK] |= (1ULL << (h1 & 63));
        bloom[(h2 >> 6) & BLOOM_MASK] |= (1ULL << (h2 & 63));
        tab[i] = {key, val, gen};
        return true;
    }

    inline bool maybe_contains(u64 key) const {
        size_t h1 = hash64(key);
        if (!((bloom[(h1 >> 6) & BLOOM_MASK] >> (h1 & 63)) & 1ULL)) return false;
        size_t h2 = hash64(key ^ 0xD6E8FEB86659FD93ULL);
        return ((bloom[(h2 >> 6) & BLOOM_MASK] >> (h2 & 63)) & 1ULL) != 0;
    }

    inline int get(u64 key) const {
        size_t h1 = hash64(key);
        if (!((bloom[(h1 >> 6) & BLOOM_MASK] >> (h1 & 63)) & 1ULL)) return -1;
        size_t h2 = hash64(key ^ 0xD6E8FEB86659FD93ULL);
        if (!((bloom[(h2 >> 6) & BLOOM_MASK] >> (h2 & 63)) & 1ULL)) return -1;
        size_t i = h1 & mask;
        while (tab[i].g == gen) {
            if (tab[i].k == key) return tab[i].v;
            i = (i + 1) & mask;
        }
        return -1;
    }
};

// ---------- Fast open-addressing u64 set for CandD deduplication ----------
struct FastU64Set {
    std::vector<u64> keys;
    std::vector<uint32_t> gens;
    uint32_t gen = 1;
    size_t mask = 0;

    void reset(size_t cap) {
        size_t n = 16;
        while (n < cap * 2) n <<= 1;
        if (n > keys.size()) {
            keys.assign(n, 0);
            gens.assign(n, 0);
            gen = 0;
        }
        mask = keys.size() - 1;
        ++gen;
        if (gen == 0) {
            std::fill(gens.begin(), gens.end(), 0);
            gen = 1;
        }
    }

    inline bool insert(u64 key) {
        size_t i = hash64(key) & mask;
        while (gens[i] == gen) {
            if (keys[i] == key) return false;
            i = (i + 1) & mask;
        }
        keys[i] = key;
        gens[i] = gen;
        return true;
    }
};

// ---------- DAG Metadata ----------
struct DAGMeta {
    int n = 0;
    int nt = 0;
    std::vector<int> order;
    std::vector<std::vector<int>> usersOf;
    std::vector<TMask> reach;
    std::vector<int> th;
    std::vector<int> target_node;
    std::vector<int> priv;
    std::vector<int> bridge_nodes;
    std::vector<int> orig_step;
    std::vector<int> orig_span;
};

static void computeOrigSteps(const ProgRec &P,
                             std::unordered_map<u64, int> &val_step,
                             std::unordered_map<u64, int> *val_span = nullptr) {
    val_step.clear();
    if (val_span) val_span->clear();
    u64 R[NR];
    for (int r = 0; r < NR; ++r) R[r] = 0;
    for (int i = 0; i < (int)STARTS.size(); ++i) {
        R[i] = STARTS[i];
        val_step[STARTS[i]] = 0;
    }
    int L = (int)P.prog.size();
    std::vector<u64> step_val(L, 0);
    std::vector<int> last_use(L, -1);
    int cur_def_idx[NR];
    for (int r = 0; r < NR; ++r) cur_def_idx[r] = -1;
    for (int k = 0; k < L; ++k) {
        int a = P.prog[k][1], b = P.prog[k][2], d = P.prog[k][3];
        if (cur_def_idx[a] >= 0) last_use[cur_def_idx[a]] = k;
        if (cur_def_idx[b] >= 0) last_use[cur_def_idx[b]] = k;
        u64 out = 0;
        if (!apply(P.ops[k], R[a], R[b], out)) break;
        R[d] = out;
        step_val[k] = out;
        if (!val_step.count(out)) val_step[out] = k + 1;
        cur_def_idx[d] = k;
    }
    if (val_span) {
        for (int k = 0; k < L; ++k) {
            int sp = (last_use[k] >= 0) ? (last_use[k] - k) : 0;
            u64 v = step_val[k];
            auto it = val_span->find(v);
            if (it == val_span->end() || sp > it->second) (*val_span)[v] = sp;
        }
    }
}

static bool buildDAGMeta(const State &S, const ProgRec &guide, DAGMeta &M) {
    M.n = (int)S.V.size();
    M.nt = (int)TARGETS.size();
    if (!topo(S, M.order)) return false;
    M.usersOf.assign(M.n, {});
    for (int i = 0; i < M.n; ++i) {
        if (S.V[i].alive && !S.V[i].start) {
            M.usersOf[S.V[i].a].push_back(i);
            if (S.V[i].b != S.V[i].a) M.usersOf[S.V[i].b].push_back(i);
        }
    }
    std::unordered_map<u64, int> t_idx;
    t_idx.reserve(M.nt * 2 + 8);
    for (int ti = 0; ti < M.nt; ++ti) t_idx[TARGETS[ti]] = ti;

    M.target_node.assign(M.nt, -1);
    M.reach.assign(M.n, TMask{});
    for (int idx = (int)M.order.size() - 1; idx >= 0; --idx) {
        int u = M.order[idx];
        if (!S.V[u].alive) continue;
        auto it = t_idx.find(S.V[u].v);
        if (it != t_idx.end()) {
            M.target_node[it->second] = u;
            M.reach[u].set(it->second);
        }
        for (int v : M.usersOf[u]) M.reach[u] |= M.reach[v];
    }
    M.th.assign(M.n, 0);
    M.bridge_nodes.clear();
    for (int u = 0; u < M.n; ++u) {
        if (!S.V[u].alive) continue;
        M.th[u] = M.reach[u].popcount();
        if (!S.V[u].start && M.th[u] >= 2 && M.th[u] <= 4) {
            M.bridge_nodes.push_back(u);
        }
    }
    M.priv.assign(M.nt, 0);
    for (int u = 0; u < M.n; ++u) {
        if (!S.V[u].alive || S.V[u].start) continue;
        if (M.th[u] == 1) {
            for (int ti = 0; ti < M.nt; ++ti) {
                if (M.reach[u].test(ti)) { M.priv[ti]++; break; }
            }
        }
    }
    std::unordered_map<u64, int> vstep, vspan;
    computeOrigSteps(guide, vstep, &vspan);
    M.orig_step.assign(M.n, 0);
    M.orig_span.assign(M.n, 0);
    for (int u = 0; u < M.n; ++u) {
        if (!S.V[u].alive) continue;
        auto it = vstep.find(S.V[u].v);
        if (it != vstep.end()) M.orig_step[u] = it->second;
        auto is = vspan.find(S.V[u].v);
        if (is != vspan.end()) M.orig_span[u] = is->second;
    }
    return true;
}

// ---------- Weighted Dictionary W = U U P1(U) + L1 Bucket Index ----------
struct WEntry {
    u64 val;
    uint8_t cost;   // 0 for U, 1 for P1(U)
    char op;
    int16_t a;      // S.V index in U
    int16_t b;      // S.V index in U
    int16_t prio;   // parent reusability score
};

static inline int valBucket(u64 x) {
    if (x == 0) return 0;
    int b = 63 - __builtin_clzll(x);
    int top = (b >= 7) ? (int)((x >> (b - 7)) & 127ULL) : (int)(x & 127ULL);
    return (b << 7) | top;
}

struct WDict {
    std::vector<WEntry> entries;
    FastWMap map;
    std::vector<u64> sorted_vals;
    std::vector<int> sorted_widx;
    std::vector<uint8_t> sorted_cost;
    int buck_lo[8193];

    void build(const State &S, const DAGMeta &M, const std::vector<int> &U_nodes) {
        entries.clear();
        size_t nU = U_nodes.size();
        size_t est = nU + nU * nU * 2 + 1024;
        entries.reserve(std::min<size_t>(est, 120000));
        map.reset(std::min<size_t>(est, 131072));

        // Cost 0: U
        for (int u : U_nodes) {
            u64 v = S.V[u].v;
            int id = (int)entries.size();
            if (map.put_if_absent(v, id)) {
                entries.push_back({v, 0, 0, (int16_t)u, -1, (int16_t)std::min(1000, M.th[u] * 10)});
            }
        }

        auto addP1 = [&](u64 v, char op, int a, int b, int16_t prio) {
            int cur = map.get(v);
            if (cur >= 0) {
                if (entries[cur].cost == 1 && prio > entries[cur].prio) {
                    entries[cur].op = op;
                    entries[cur].a = (int16_t)a;
                    entries[cur].b = (int16_t)b;
                    entries[cur].prio = prio;
                }
                return;
            }
            int id = (int)entries.size();
            entries.push_back({v, 1, op, (int16_t)a, (int16_t)b, prio});
            map.put_or_overwrite(v, id);
        };

        // Cost 1: P1(U)
        for (size_t i = 0; i < nU; ++i) {
            int ui = U_nodes[i];
            u64 a = S.V[ui].v;
            int pa = M.th[ui];
            for (size_t j = i; j < nU; ++j) {
                int uj = U_nodes[j];
                u64 b = S.V[uj].v;
                int16_t prio = (int16_t)std::min(30000, (pa + M.th[uj]) * 4 + (S.V[ui].start + S.V[uj].start) * 20);
                u64 s = a + b;
                if (s >= a && s <= LIMIT) addP1(s, '+', ui, uj, prio);
                u128 p = (u128)a * (u128)b;
                if (p <= LIMIT) addP1((u64)p, '*', ui, uj, prio);
                if (a != b) {
                    if (a > b) {
                        addP1(a - b, '-', ui, uj, prio);
                        if (b > 1 && a % b == 0) addP1(a / b, '/', ui, uj, prio);
                    } else {
                        addP1(b - a, '-', uj, ui, prio);
                        if (a > 1 && b % a == 0) addP1(b / a, '/', uj, ui, prio);
                    }
                } else {
                    if (a > 1) addP1(1ULL, '/', ui, uj, prio);
                }
            }
        }

        int nw = (int)entries.size();
        std::vector<std::pair<u64, int>> tmp(nw);
        for (int i = 0; i < nw; ++i) tmp[i] = {entries[i].val, i};
        std::sort(tmp.begin(), tmp.end());

        sorted_vals.resize(nw);
        sorted_widx.resize(nw);
        sorted_cost.resize(nw);
        for (int i = 0; i < nw; ++i) {
            sorted_vals[i] = tmp[i].first;
            sorted_widx[i] = tmp[i].second;
            sorted_cost[i] = entries[tmp[i].second].cost;
        }

        int cur_idx = 0;
        for (int bk = 0; bk < 8192; ++bk) {
            buck_lo[bk] = cur_idx;
            while (cur_idx < nw && valBucket(sorted_vals[cur_idx]) == bk) cur_idx++;
        }
        buck_lo[8192] = nw;
    }

    inline int lowerBound(u64 x) const {
        int bk = valBucket(x);
        int lo = buck_lo[bk];
        int hi = buck_lo[bk + 1];
        if (hi - lo <= 8) {
            while (lo < hi && sorted_vals[lo] < x) ++lo;
            return lo;
        }
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (sorted_vals[mid] < x) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }
};

// ---------- Constructible Modulus Candidate ----------
struct ModCand {
    u64 D;
    uint8_t cost_D;   // 0 (in U), 1 (in P1(U)), 2 (2-op from U)
    char op2;         // for cost_D == 2: '*', '+', '-'
    bool mid_first;   // true: D = mid op2 u_c, false: D = u_c op2 mid
    int mid_widx;     // for cost_D <= 1: widx of D; for cost_D == 2: widx of mid in W
    int u_c_node;     // for cost_D == 2: S.V node index in U
};

static void buildCandD(const State &S,
                       const DAGMeta &M,
                       const std::vector<int> &H_list,
                       const WDict &W,
                       const std::vector<int> &U_nodes,
                       int max_mod_cands,
                       bool randomize,
                       FastU64Set &seenD,
                       std::vector<ModCand> &candD,
                       int &out_num_lowcost) {
    candD.clear();
    candD.reserve((size_t)max_mod_cands);
    seenD.reset((size_t)max_mod_cands + 4096);

    // Dynamically adapt modulus scale [d_min, d_hi] to the demolished target magnitudes!
    std::vector<u64> h_vals;
    h_vals.reserve(H_list.size());
    for (int ti : H_list) {
        int tn = M.target_node[ti];
        if (tn >= 0) h_vals.push_back(S.V[tn].v);
    }
    std::sort(h_vals.begin(), h_vals.end());
    u64 med_H = h_vals.empty() ? (1ULL << 45) : h_vals[h_vals.size() / 2];
    u64 max_H = h_vals.empty() ? LIMIT : h_vals.back();

    u64 d_min = (med_H >= (1ULL << 48)) ? (1ULL << 30) : std::max<u64>(4096ULL, med_H >> 18);
    u64 d_min_lc = (med_H >= (1ULL << 48)) ? (1ULL << 26) : std::max<u64>(1024ULL, med_H >> 22);
    u64 d_hi = std::min<u64>(LIMIT, std::max<u64>(d_min * 4, std::min<u64>(1ULL << 46, max_H)));
    u64 d_hi_lc = std::min<u64>(LIMIT, std::max<u64>(d_min_lc * 4, std::min<u64>(1ULL << 48, max_H)));
    u64 p1_mid_lo = std::max<u64>(64ULL, d_min >> 14);

    // -1) Multi-target correlation proposals: exact/constructible bases derived from {T_j - T_i} and gcd(T_i, T_j)
    auto tryInjectFromW = [&](u64 g) {
        if (g < d_min_lc || g > d_hi_lc || (int)candD.size() >= max_mod_cands) return;
        int wi = W.map.get(g);
        if (wi >= 0 && seenD.insert(g)) {
            candD.push_back({g, W.entries[wi].cost, 0, true, wi, -1});
        }
    };
    for (size_t i = 0; i < h_vals.size(); ++i) {
        for (size_t j = i + 1; j < h_vals.size(); ++j) {
            u64 diff = h_vals[j] - h_vals[i];
            if (diff >= d_min_lc) {
                for (u64 q = 1; q <= 24; ++q) {
                    if (diff % q == 0) tryInjectFromW(diff / q);
                }
            }
            u64 g0 = std::gcd(h_vals[i], h_vals[j]);
            if (g0 >= d_min_lc) tryInjectFromW(g0);
            if (j + 1 < h_vals.size()) {
                u64 gd = std::gcd(diff, h_vals[j + 1] - h_vals[i]);
                if (gd >= d_min_lc) {
                    tryInjectFromW(gd);
                    for (u64 q = 2; q <= 8; ++q) if (gd % q == 0) tryInjectFromW(gd / q);
                }
            }
        }
    }

    // 0) cost_D == 0 & cost_D == 1 entries in [d_min_lc, d_hi_lc]
    std::vector<int> p1_mid_idx;
    std::vector<int> p1_mul_big;
    std::vector<int> p1_other_big;
    p1_mid_idx.reserve(8192);
    p1_mul_big.reserve(4096);
    p1_other_big.reserve(4096);

    for (int i = 0; i < (int)W.entries.size(); ++i) {
        const WEntry &e = W.entries[i];
        u64 v = e.val;
        if (v >= d_min_lc && v <= d_hi_lc) {
            if ((int)candD.size() < max_mod_cands && seenD.insert(v)) {
                candD.push_back({v, e.cost, 0, true, i, -1});
            }
        }
        if (e.cost == 1) {
            if (v >= p1_mid_lo && v < d_min) {
                p1_mid_idx.push_back(i);
            } else if (v >= (d_min >> 1) && v <= std::min(LIMIT, d_hi + (1ULL << 30))) {
                if (e.op == '*') p1_mul_big.push_back(i);
                else p1_other_big.push_back(i);
            }
        }
    }
    out_num_lowcost = (int)candD.size();

    // Build U_tk_mul (2 <= u < 2^30) and U_tk_add (1 <= u < 2^30, includes 1!)
    std::vector<int> U_tk_mul, U_tk_add;
    U_tk_mul.reserve(U_nodes.size());
    U_tk_add.reserve(U_nodes.size());
    for (int u : U_nodes) {
        u64 v = S.V[u].v;
        if (v >= 1 && v < (1ULL << 30)) {
            U_tk_add.push_back(u);
            if (v >= 2) U_tk_mul.push_back(u);
        }
    }
    std::sort(U_tk_add.begin(), U_tk_add.end(), [&](int a, int b) { return S.V[a].v < S.V[b].v; });
    if (randomize) {
        std::shuffle(U_tk_mul.begin(), U_tk_mul.end(), rng);
        if (U_tk_add.size() > 24) {
            std::shuffle(U_tk_add.begin() + 24, U_tk_add.end(), rng);
        }
    }

    std::sort(p1_mid_idx.begin(), p1_mid_idx.end(), [&](int a, int b) {
        return W.entries[a].prio > W.entries[b].prio;
    });
    if (p1_mid_idx.size() > 1600) {
        if (randomize) std::shuffle(p1_mid_idx.begin() + 900, p1_mid_idx.end(), rng);
        p1_mid_idx.resize(1600);
    }
    if (randomize) {
        std::shuffle(p1_mid_idx.begin(), p1_mid_idx.end(), rng);
        std::shuffle(p1_mul_big.begin(), p1_mul_big.end(), rng);
        std::shuffle(p1_other_big.begin(), p1_other_big.end(), rng);
    }

    int rem_budget = max_mod_cands - (int)candD.size();
    if (rem_budget <= 0) return;

    int cap_B = (int)candD.size() + (int)(rem_budget * 0.52);
    int cap_A = (int)candD.size() + (int)(rem_budget * 0.94);

    auto tryAdd2 = [&](u64 D, char op2, bool mid_first, int mid_widx, int u_c_node) {
        if (D < d_min || D > d_hi) return;
        if (W.map.get(D) >= 0) return;
        if (seenD.insert(D)) {
            candD.push_back({D, 2, op2, mid_first, mid_widx, u_c_node});
        }
    };

    // Form B: D = (u_a * u_b) +- u_c
    for (int wi : p1_mul_big) {
        if ((int)candD.size() >= cap_B) break;
        u64 base = W.entries[wi].val;
        for (int uc : U_tk_add) {
            if ((int)candD.size() >= cap_B) break;
            u64 c = S.V[uc].v;
            if (base + c >= base && base + c <= d_hi) tryAdd2(base + c, '+', true, wi, uc);
            if (base > c && (base - c) >= d_min) tryAdd2(base - c, '-', true, wi, uc);
        }
    }

    // Form A: D = p_1 * u_c
    for (int wi : p1_mid_idx) {
        if ((int)candD.size() >= cap_A) break;
        u64 p1 = W.entries[wi].val;
        for (int uc : U_tk_mul) {
            if ((int)candD.size() >= cap_A) break;
            u64 c = S.V[uc].v;
            u128 prod = (u128)p1 * (u128)c;
            if (prod < d_min || prod > d_hi) continue;
            tryAdd2((u64)prod, '*', true, wi, uc);
        }
    }

    // Form C: p1_other_big +- small U_tk_add
    for (int wi : p1_other_big) {
        if ((int)candD.size() >= max_mod_cands) break;
        u64 base = W.entries[wi].val;
        size_t lim_c = std::min<size_t>(U_tk_add.size(), 40);
        for (size_t k = 0; k < lim_c; ++k) {
            if ((int)candD.size() >= max_mod_cands) break;
            int uc = U_tk_add[k];
            u64 c = S.V[uc].v;
            if (base + c >= base && base + c <= d_hi) tryAdd2(base + c, '+', true, wi, uc);
            if (base > c && (base - c) >= d_min) tryAdd2(base - c, '-', true, wi, uc);
        }
    }
}

// ---------- Target Hit Representation ----------
struct TargetVar {
    u64 X;
    int z_node;
    bool z_add;
    uint8_t z_cost;
};

struct TargetHit {
    int ti = -1;
    uint8_t kind = 0;   // 0=direct(W), 1=P2 remainder, 2=shifted modulus D+-delta (r in W), 3=shifted modulus (r in P2), 4=chained from another hit target
    uint8_t c_new = 99;
    int z_node = -1;    // for kind 4: target index ti_src in H (chained from)
    bool z_add = true;
    int d_widx = -1;
    bool d_add = true;
    int q_widx = -1;
    int r_widx = -1;
    bool r_add = true;
    int r_u_node = -1;
    char r_p2_op = 0;
    bool r_w_first = true;
};

struct ScoredMod {
    int cand_idx = -1;
    int est_gain = -1000;
    int hits_cnt = 0;
    std::vector<TargetHit> hits;
};

// ---------- Demolition Subset Selection ----------
struct DemoSetup {
    TMask H_mask;
    std::vector<int> H_list;
    std::vector<int> old_priv;
    std::vector<int> max_allowed;
    std::vector<char> in_excl;
    std::vector<int> U_nodes;
    int mode_used = 0;
};

static bool selectDemolition(const State &S,
                             const DAGMeta &M,
                             int round_idx,
                             DemoSetup &D) {
    D.H_mask = TMask{};
    D.H_list.clear();
    D.old_priv.clear();
    D.max_allowed.clear();
    D.in_excl.assign(S.V.size(), 0);
    D.U_nodes.clear();

    std::vector<int> iso4, iso3, iso_all;
    for (int ti = 0; ti < M.nt; ++ti) {
        int tn = M.target_node[ti];
        if (tn < 0 || S.V[tn].start) continue;
        if (M.reach[tn] == TMask::single(ti)) {
            iso_all.push_back(ti);
            if (M.priv[ti] >= 4) iso4.push_back(ti);
            if (M.priv[ti] >= 3) iso3.push_back(ti);
        }
    }

    int mode_pick = round_idx % 10;
    bool keep_bridges_in_U = false;

    if (mode_pick == 0 || mode_pick == 3 || mode_pick == 6 || mode_pick == 1 || mode_pick == 5 || mode_pick == 8) {
        D.mode_used = (mode_pick == 1 || mode_pick == 5) ? 11 : 10;
        keep_bridges_in_U = (mode_pick == 1 || mode_pick == 5);
        const auto &src = (mode_pick == 8 && iso3.size() >= 3) ? iso3 : (iso4.size() >= 3 ? iso4 : (iso3.size() >= 2 ? iso3 : iso_all));
        for (int ti : src) D.H_mask.set(ti);
    } else {
        D.mode_used = 20;
        std::vector<int> cands;
        int max_th = (round_idx % 3 == 0) ? 8 : ((round_idx % 2 == 0) ? 5 : 3);
        for (int b : M.bridge_nodes) {
            if (M.th[b] <= max_th) cands.push_back(b);
        }
        if (!cands.empty()) {
            int nb = 1 + (int)(rng() % 3);
            for (int k = 0; k < nb && !cands.empty(); ++k) {
                int pick = (int)(rng() % cands.size());
                if (rng() & 1) {
                    int p2 = (int)(rng() % cands.size());
                    if (M.orig_span[cands[p2]] > M.orig_span[cands[pick]]) pick = p2;
                }
                int b = cands[pick];
                cands[pick] = cands.back();
                cands.pop_back();
                TMask cand_m = D.H_mask | M.reach[b];
                if (cand_m.popcount() <= 20 || D.H_mask.empty()) D.H_mask = cand_m;
            }
            if ((rng() % 100) < 70 && !iso4.empty()) {
                std::vector<int> sh = iso4;
                std::shuffle(sh.begin(), sh.end(), rng);
                for (int ti : sh) {
                    if (D.H_mask.popcount() >= 18) break;
                    D.H_mask.set(ti);
                }
            }
        }
        if (D.H_mask.popcount() < 2) {
            for (int ti : (iso4.size() >= 2 ? iso4 : iso_all)) D.H_mask.set(ti);
        }
    }

    bool changed = true;
    while (changed) {
        changed = false;
        for (int ti = 0; ti < M.nt; ++ti) {
            if (!D.H_mask.test(ti)) continue;
            int tn = M.target_node[ti];
            if (tn < 0 || S.V[tn].start) {
                D.H_mask.clear(ti);
                changed = true;
                continue;
            }
            TMask m2 = D.H_mask | M.reach[tn];
            if (m2 != D.H_mask) {
                D.H_mask = m2;
                changed = true;
            }
        }
    }

    if (D.H_mask.popcount() < 2) return false;

    for (int ti = 0; ti < M.nt; ++ti) {
        if (D.H_mask.test(ti)) D.H_list.push_back(ti);
    }

    std::vector<int> bridge_bonus(M.nt, 0);
    for (int u = 0; u < M.n; ++u) {
        if (!S.V[u].alive || S.V[u].start) continue;
        if (M.reach[u].empty()) continue;
        bool excl = keep_bridges_in_U
                        ? (M.th[u] == 1 && M.reach[u].isSubsetOf(D.H_mask))
                        : M.reach[u].isSubsetOf(D.H_mask);
        if (excl) {
            D.in_excl[u] = 1;
            if (M.th[u] >= 2) {
                for (int ti : D.H_list) {
                    if (M.reach[u].test(ti)) bridge_bonus[ti]++;
                }
            }
        }
    }

    for (int ti : D.H_list) {
        int tn = M.target_node[ti];
        if (!D.in_excl[tn]) return false;
    }

    for (int u = 0; u < M.n; ++u) {
        if (S.V[u].alive && !D.in_excl[u]) D.U_nodes.push_back(u);
    }
    if (D.U_nodes.size() < 4) return false;

    D.old_priv.resize(D.H_list.size());
    D.max_allowed.resize(D.H_list.size());
    for (size_t k = 0; k < D.H_list.size(); ++k) {
        int ti = D.H_list[k];
        D.old_priv[k] = M.priv[ti];
        int bonus = (bridge_bonus[ti] > 0) ? std::min(3, 1 + (bridge_bonus[ti] + 1) / 2) : 1;
        int base = std::max(2, M.priv[ti]);
        D.max_allowed[k] = std::min(7, base + bonus);
    }
    return true;
}

// ---------- Materialize a Candidate DAG for (D*, subset of hits) ----------
static int ensureWEntry(State &S,
                        const WDict &W,
                        int widx,
                        std::unordered_map<u64, int> &val2node,
                        std::vector<int> *added_nodes = nullptr) {
    const WEntry &e = W.entries[widx];
    auto it = val2node.find(e.val);
    if (it != val2node.end()) return it->second;
    if (e.cost == 0) return -1;
    int ia = e.a, ib = e.b;
    if (ia < 0 || ib < 0 || !S.V[ia].alive || !S.V[ib].alive) return -1;
    u64 out = 0;
    if (!apply(e.op, S.V[ia].v, S.V[ib].v, out) || out != e.val) return -1;
    int nid = (int)S.V.size();
    S.V.push_back({out, e.op, ia, ib, false, (bool)TSET.count(out), true});
    val2node[out] = nid;
    if (added_nodes) added_nodes->push_back(nid);
    return nid;
}

static int ensureOpNode(State &S,
                        char op,
                        int ia,
                        int ib,
                        std::unordered_map<u64, int> &val2node,
                        std::vector<int> *cluster_nodes = nullptr) {
    if (ia < 0 || ib < 0) return -1;
    u64 out = 0;
    if (!apply(op, S.V[ia].v, S.V[ib].v, out)) return -1;
    auto it = val2node.find(out);
    if (it != val2node.end()) return it->second;
    int nid = (int)S.V.size();
    S.V.push_back({out, op, ia, ib, false, (bool)TSET.count(out), true});
    val2node[out] = nid;
    if (cluster_nodes) cluster_nodes->push_back(nid);
    return nid;
}

static bool buildCandidateDAG(const State &baseS,
                              const DAGMeta &M,
                              const DemoSetup &demo,
                              const WDict &W,
                              const ModCand &mc,
                              const std::vector<TargetHit> &hits,
                              State &outS,
                              u64 &out_D_val,
                              std::unordered_set<u64> &out_cluster_vals) {
    outS = baseS;
    out_D_val = mc.D;
    out_cluster_vals.clear();

    std::unordered_map<u64, int> val2node;
    val2node.reserve(demo.U_nodes.size() * 2 + 64);
    for (int u : demo.U_nodes) val2node[outS.V[u].v] = u;

    std::vector<int> cluster_ids;
    cluster_ids.reserve(32);

    int d_node = -1;
    if (mc.cost_D <= 1) {
        d_node = ensureWEntry(outS, W, mc.mid_widx, val2node, &cluster_ids);
    } else {
        int mid_node = ensureWEntry(outS, W, mc.mid_widx, val2node, &cluster_ids);
        if (mid_node < 0) return false;
        int ia = mc.mid_first ? mid_node : mc.u_c_node;
        int ib = mc.mid_first ? mc.u_c_node : mid_node;
        d_node = ensureOpNode(outS, mc.op2, ia, ib, val2node, &cluster_ids);
    }
    if (d_node < 0 || outS.V[d_node].v != mc.D) return false;
    out_cluster_vals.insert(mc.D);

    std::vector<std::pair<int, int>> target_redirects;
    target_redirects.reserve(hits.size());

    // Process direct/modulus hits (kind != 4) before target-chained hits (kind == 4)
    for (int pass = 0; pass < 2; ++pass) {
        for (const TargetHit &h : hits) {
            if ((pass == 0 && h.kind == 4) || (pass == 1 && h.kind != 4)) continue;
            u64 target_val = TARGETS[h.ti];
            int old_tn = M.target_node[h.ti];
            if (old_tn < 0) return false;

            int final_node = -1;
            if (h.kind == 4) {
                // Chained from another hit target: T_t = T_src +- r (r in W or P2(U))
                auto it_src = val2node.find(TARGETS[h.z_node]);
                if (it_src == val2node.end()) return false;
                int src_node = it_src->second;
                int r_node = -1;
                if (h.r_p2_op == 0) {
                    r_node = ensureWEntry(outS, W, h.r_widx, val2node, nullptr);
                } else {
                    int w_node = ensureWEntry(outS, W, h.r_widx, val2node, nullptr);
                    if (w_node < 0) return false;
                    int ia = h.r_w_first ? w_node : h.r_u_node;
                    int ib = h.r_w_first ? h.r_u_node : w_node;
                    r_node = ensureOpNode(outS, h.r_p2_op, ia, ib, val2node, nullptr);
                }
                if (r_node < 0) return false;
                final_node = ensureOpNode(outS, h.z_add ? '+' : '-', src_node, r_node, val2node, &cluster_ids);
                if (final_node < 0) return false;
            } else {
                int d_eff = d_node;
                if (h.kind == 2 || h.kind == 3) {
                    int delta_node = ensureWEntry(outS, W, h.d_widx, val2node, nullptr);
                    if (delta_node < 0) return false;
                    d_eff = ensureOpNode(outS, h.d_add ? '+' : '-', d_node, delta_node, val2node, &cluster_ids);
                    if (d_eff < 0) return false;
                }

                int q_node = ensureWEntry(outS, W, h.q_widx, val2node, nullptr);
                if (q_node < 0) return false;

                int prod_node = (outS.V[q_node].v == 1ULL)
                                    ? d_eff
                                    : ensureOpNode(outS, '*', d_eff, q_node, val2node, &cluster_ids);
                if (prod_node < 0) return false;

                int x_node = prod_node;
                if (h.kind == 1 || h.kind == 3) {
                    int w_node = ensureWEntry(outS, W, h.r_widx, val2node, nullptr);
                    if (w_node < 0) return false;
                    int ia = h.r_w_first ? w_node : h.r_u_node;
                    int ib = h.r_w_first ? h.r_u_node : w_node;
                    int r_node = ensureOpNode(outS, h.r_p2_op, ia, ib, val2node, nullptr);
                    if (r_node < 0) return false;
                    x_node = ensureOpNode(outS, h.r_add ? '+' : '-', prod_node, r_node, val2node, &cluster_ids);
                    if (x_node < 0) return false;
                } else if (h.r_widx >= 0) {
                    int r_node = ensureWEntry(outS, W, h.r_widx, val2node, nullptr);
                    if (r_node < 0) return false;
                    x_node = ensureOpNode(outS, h.r_add ? '+' : '-', prod_node, r_node, val2node, &cluster_ids);
                    if (x_node < 0) return false;
                }

                final_node = x_node;
                if (h.z_node >= 0) {
                    final_node = ensureOpNode(outS, h.z_add ? '+' : '-', h.z_node, x_node, val2node, &cluster_ids);
                    if (final_node < 0) return false;
                }
            }

            if (outS.V[final_node].v != target_val) return false;
            outS.V[final_node].target = true;
            target_redirects.push_back({old_tn, final_node});
        }
    }

    for (int cid : cluster_ids) {
        if (cid >= 0 && cid < (int)outS.V.size()) out_cluster_vals.insert(outS.V[cid].v);
    }

    int old_n = (int)baseS.V.size();
    std::vector<int> redirect(outS.V.size(), -1);
    for (auto &[old_tn, new_tn] : target_redirects) {
        if (old_tn != new_tn) {
            redirect[old_tn] = new_tn;
            outS.V[new_tn].target = outS.V[new_tn].target || outS.V[old_tn].target;
            outS.V[old_tn].alive = false;
        }
    }
    for (int u = 0; u < old_n; ++u) {
        if (!outS.V[u].alive || !demo.in_excl[u]) continue;
        auto it = val2node.find(outS.V[u].v);
        if (it != val2node.end() && it->second != u) {
            redirect[u] = it->second;
            outS.V[it->second].target = outS.V[it->second].target || outS.V[u].target;
            outS.V[u].alive = false;
        }
    }
    for (size_t i = 0; i < outS.V.size(); ++i) {
        if (!outS.V[i].alive || outS.V[i].start) continue;
        if (redirect[outS.V[i].a] >= 0) outS.V[i].a = redirect[outS.V[i].a];
        if (redirect[outS.V[i].b] >= 0) outS.V[i].b = redirect[outS.V[i].b];
    }

    dce(outS);
    compact(outS);

    std::vector<int> ord;
    if (!topo(outS, ord)) return false;

    std::unordered_set<u64> present;
    present.reserve(outS.V.size() * 2);
    for (const auto &v : outS.V) if (v.alive) present.insert(v.v);
    for (u64 t : TARGETS) if (!present.count(t)) return false;

    return true;
}

static bool buildOptimalCandidateDAG(const State &baseS,
                                     const DAGMeta &M,
                                     const DemoSetup &demo,
                                     const WDict &W,
                                     const ModCand &mc,
                                     std::vector<TargetHit> hits,
                                     State &bestS,
                                     int &best_gain,
                                     int &kept_hits,
                                     u64 &best_D_val,
                                     std::unordered_set<u64> &best_cluster_vals) {
    if (hits.empty()) return false;
    int base_cost = baseS.cost();

    State curS;
    u64 curD = 0;
    std::unordered_set<u64> curC;
    if (!buildCandidateDAG(baseS, M, demo, W, mc, hits, curS, curD, curC)) return false;
    int cur_cost = curS.cost();

    bool improved = true;
    while (improved && hits.size() > 1) {
        improved = false;
        int best_drop = -1;
        int best_drop_cost = cur_cost;
        State best_drop_S;
        std::unordered_set<u64> best_drop_C;

        for (size_t k = 0; k < hits.size(); ++k) {
            std::vector<TargetHit> sub;
            sub.reserve(hits.size() - 1);
            for (size_t j = 0; j < hits.size(); ++j) if (j != k) sub.push_back(hits[j]);
            State candS;
            u64 candD = 0;
            std::unordered_set<u64> candC;
            if (buildCandidateDAG(baseS, M, demo, W, mc, sub, candS, candD, candC)) {
                int cc = candS.cost();
                if (cc < best_drop_cost) {
                    best_drop_cost = cc;
                    best_drop = (int)k;
                    best_drop_S = std::move(candS);
                    best_drop_C = std::move(candC);
                }
            }
        }
        if (best_drop >= 0) {
            hits.erase(hits.begin() + best_drop);
            curS = std::move(best_drop_S);
            curC = std::move(best_drop_C);
            cur_cost = best_drop_cost;
            improved = true;
        }
    }

    bestS = std::move(curS);
    best_gain = base_cost - cur_cost;
    kept_hits = (int)hits.size();
    best_D_val = curD;
    best_cluster_vals = std::move(curC);
    return true;
}

// ---------- Cluster-Consecutive Live <= 48 Register Scheduler ----------
struct SchedResult {
    bool ok = false;
    int regpeak = 999;
    int tight_ge46 = 999999;
    int long_pins = 999999;
    int d_span = 999999;
    ProgRec prog;
};

static SchedResult scheduleClusterModulus(const State &S,
                                          const ProgRec &guide_prog,
                                          u64 D_val,
                                          const std::unordered_set<u64> &cluster_vals,
                                          int tries,
                                          int max_good_evals = 6) {
    SchedResult best_res;
    int n = (int)S.V.size();
    std::vector<int> order;
    if (!topo(S, order)) return best_res;

    std::vector<std::vector<int>> usersOf(n);
    for (int i = 0; i < n; ++i) {
        if (S.V[i].alive && !S.V[i].start) {
            usersOf[S.V[i].a].push_back(i);
            if (S.V[i].b != S.V[i].a) usersOf[S.V[i].b].push_back(i);
        }
    }

    int d_node = -1;
    std::vector<char> is_cluster(n, 0);
    std::vector<char> uses_d(n, 0);
    for (int i = 0; i < n; ++i) {
        if (!S.V[i].alive) continue;
        if (S.V[i].v == D_val) d_node = i;
        if (cluster_vals.count(S.V[i].v)) is_cluster[i] = 1;
    }
    if (d_node >= 0) {
        for (int u : usersOf[d_node]) {
            uses_d[u] = 1;
            is_cluster[u] = 1;
            for (int v : usersOf[u]) is_cluster[v] = 1;
        }
    }

    std::unordered_map<u64, int> orig_step;
    computeOrigSteps(guide_prog, orig_step, nullptr);
    int max_step = (int)guide_prog.size() + 2;

    std::vector<int> hint_orig(n, -1), hint_asap(n, 0), hint_alap(n, max_step);
    for (int i = 0; i < n; ++i) {
        if (!S.V[i].alive) continue;
        if (S.V[i].start) {
            hint_orig[i] = 0;
            hint_asap[i] = 0;
        } else {
            auto it = orig_step.find(S.V[i].v);
            if (it != orig_step.end()) hint_orig[i] = it->second;
        }
    }
    for (int u : order) {
        if (!S.V[u].alive || S.V[u].start) continue;
        if (hint_orig[u] >= 0) hint_asap[u] = hint_orig[u];
        else hint_asap[u] = std::max(hint_asap[S.V[u].a], hint_asap[S.V[u].b]);
    }
    for (int idx = (int)order.size() - 1; idx >= 0; --idx) {
        int u = order[idx];
        if (!S.V[u].alive || S.V[u].start) continue;
        if (hint_orig[u] >= 0) hint_alap[u] = hint_orig[u];
        else if (usersOf[u].empty()) hint_alap[u] = hint_asap[u];
        else {
            int mn = max_step;
            for (int v : usersOf[u]) mn = std::min(mn, hint_alap[v]);
            hint_alap[u] = std::max(hint_asap[u], mn);
        }
    }

    int d_fire_min = (d_node >= 0) ? hint_asap[d_node] : 0;
    int d_fire_med = d_fire_min;
    int d_fire_max = d_fire_min;
    if (d_node >= 0 && !usersOf[d_node].empty()) {
        std::vector<int> u_asaps;
        for (int u : usersOf[d_node]) {
            int other = (S.V[u].a == d_node) ? S.V[u].b : S.V[u].a;
            int astep = hint_asap[other];
            for (int v : usersOf[u]) astep = std::max(astep, hint_asap[v]);
            u_asaps.push_back(std::max(hint_asap[d_node], astep));
        }
        std::sort(u_asaps.begin(), u_asaps.end());
        d_fire_min = u_asaps.front();
        d_fire_med = u_asaps[u_asaps.size() / 2];
        d_fire_max = u_asaps.back();
    }

    int total = 0;
    for (int i = 0; i < n; ++i) if (S.V[i].alive && !S.V[i].start) total++;

    std::vector<int> remUses(n), pend(n), reg(n), born(n), ready;
    ready.reserve(n);
    ProgRec cur;
    cur.prog.reserve(total);
    cur.ops.reserve(total);

    int good_found = 0;
    for (int t = 0; t < std::max(1, tries); ++t) {
        for (int i = 0; i < n; ++i) {
            remUses[i] = S.V[i].alive ? (int)usersOf[i].size() : 0;
            pend[i] = 0;
            reg[i] = -1;
            born[i] = -1000;
        }
        int free_[NR];
        int nfree = 0;
        bool used[NR] = {false};
        int live = 0;
        for (int i = 0; i < S.ns; ++i) {
            reg[i] = i;
            used[i] = true;
            born[i] = -1;
            live++;
        }
        for (int r = NR - 1; r >= 0; --r) if (!used[r]) free_[nfree++] = r;
        for (int i = 0; i < S.ns; ++i) if (remUses[i] == 0) { free_[nfree++] = reg[i]; live--; }

        ready.clear();
        for (int i = 0; i < n; ++i) {
            if (S.V[i].alive && !S.V[i].start) {
                int a = S.V[i].a, b = S.V[i].b;
                pend[i] = (!S.V[a].start) + (b != a && !S.V[b].start);
                if (pend[i] == 0) ready.push_back(i);
            }
        }

        int d_target_step = d_fire_med;
        if (t == 0) d_target_step = d_fire_max;
        else if (t == 1) d_target_step = d_fire_med;
        else if (t == 2) d_target_step = d_fire_min;
        else if (t == 3) d_target_step = (d_node >= 0) ? hint_alap[d_node] : 0;
        else {
            int span_d = std::max(1, d_fire_max - d_fire_min + 1);
            d_target_step = d_fire_min + (int)(rng() % span_d);
        }

        cur.prog.clear();
        cur.ops.clear();
        int d_born_step = -1;
        int d_last_step = -1;
        bool ok = true;

        for (int step = 0; step < total; ++step) {
            if (ready.empty()) { ok = false; break; }
            bool d_is_live = (d_node >= 0 && born[d_node] >= 0 && remUses[d_node] > 0 && hint_orig[d_node] < 0);

            int bi = -1;
            int bs = std::numeric_limits<int>::max();
            for (size_t k = 0; k < ready.size(); ++k) {
                int i = ready[k];
                const Val &x = S.V[i];
                int a = x.a, b = x.b;
                int freed = (remUses[a] == 1) + (b != a && remUses[b] == 1);
                if (nfree + freed == 0) continue;  // skip guaranteed immediate OOR death
                int grow = (usersOf[i].empty() ? 0 : 1) - freed;
                bool is_new = (hint_orig[i] < 0);

                int sc = 0;
                if (t == 0) {
                    // Strict guide_prog order preservation (do NOT reorder old grow<0 nodes early)
                    if (live >= 46 && grow < 0) sc = -300000 + grow * 2000 + hint_alap[i];
                    else if (live >= 47 && grow == 0 && usersOf[i].empty()) sc = -150000 + hint_alap[i];
                    else if (is_new && usersOf[i].empty() && grow <= 0) sc = -50000 + hint_alap[i];
                    else {
                        sc = hint_alap[i] * 16 + (is_new ? (grow <= 0 ? -4 : 6) : 0);
                        if (d_is_live && live <= 44 && (uses_d[i] || (is_cluster[i] && is_new))) sc -= 2000;
                        if (live >= 45 && grow > 0) sc += 20000 * grow;
                    }
                } else if (t == 1) {
                    // Strict guide_prog ASAP preservation + release pressure safely
                    if (live >= 46 && grow < 0) sc = -300000 + grow * 2000 + hint_asap[i];
                    else if (is_new && usersOf[i].empty()) sc = -60000 + hint_asap[i];
                    else {
                        sc = hint_asap[i] * 16 + (is_new ? (grow <= 0 ? -4 : 4) : 0);
                        if (d_is_live && live <= 44 && (uses_d[i] || (is_cluster[i] && is_new))) sc -= 4000;
                        if (live >= 45 && grow > 0) sc += 20000 * grow;
                    }
                } else if (d_is_live && live <= 45 && (uses_d[i] || (is_cluster[i] && is_new))) {
                    if (grow < 0) sc = -250000 + grow * 2000;
                    else if (uses_d[i]) sc = -200000 + grow * 1000;
                    else sc = -160000 + grow * 1000;
                    if (t >= 4) sc += (int)(rng() % 16);
                } else if (live >= 46 && grow < 0) {
                    // Under hard register pressure, prioritize freeing a register over cluster forcing
                    sc = -280000 + grow * 2000 + hint_alap[i];
                } else if (i == d_node && is_new && step < d_target_step && t < 18) {
                    sc = d_target_step * 8 + 40;
                    if (live >= 44) sc += grow * 4000;
                } else if (t == 2) {
                    sc = hint_alap[i] * 8 + (is_new ? 1 : 0);
                    if (live >= 45) sc += grow * 6000;
                } else if (t == 3) {
                    bool open_new = (is_new && ((hint_orig[a] < 0) || (hint_orig[b] < 0)));
                    if (grow < 0) sc = -100000 + grow * 1000 + hint_asap[i];
                    else if (open_new && live <= 44) sc = -40000 + grow * 500 + hint_asap[i];
                    else sc = hint_asap[i] * 8 + (live >= 44 ? grow * 4000 : 0);
                } else if (t < 20) {
                    int base_h = (t % 2 == 0) ? hint_alap[i] : hint_asap[i];
                    int jit = (t < 12) ? 24 : 80;
                    if (grow < 0 && live >= 40) sc = -100000 + grow * 2000 + base_h;
                    else {
                        sc = base_h * 8 + (int)(rng() % jit);
                        if (is_new && live <= 43 && (hint_orig[a] < 0 || hint_orig[b] < 0)) sc -= 32;
                        if (usersOf[i].empty()) sc -= 16;
                        if (live >= 44) sc += grow * 4000;
                    }
                } else {
                    sc = grow * 64 + (live >= 44 ? grow * 4000 : 0);
                    if (is_new && live <= 43 && (hint_orig[a] < 0 || hint_orig[b] < 0)) sc -= 12;
                    if (usersOf[i].empty()) sc -= 8;
                    sc += (int)(rng() % 12);
                }
                if (sc < bs) { bs = sc; bi = (int)k; }
            }
            if (bi < 0) { ok = false; break; }

            int i = ready[bi];
            ready[bi] = ready.back();
            ready.pop_back();
            const Val &x = S.V[i];
            int ra = reg[x.a], rb = reg[x.b];
            if (x.a == d_node || x.b == d_node) d_last_step = step;
            if (--remUses[x.a] == 0) { free_[nfree++] = ra; live--; }
            if (x.b != x.a && --remUses[x.b] == 0) { free_[nfree++] = rb; live--; }
            if (nfree == 0) { ok = false; break; }
            int d = free_[--nfree];
            live++;
            reg[i] = d;
            born[i] = step;
            if (i == d_node) d_born_step = step;
            cur.prog.push_back({0, ra, rb, d});
            cur.ops.push_back(x.op);
            if (usersOf[i].empty()) { free_[nfree++] = d; live--; }
            for (int u : usersOf[i]) if (--pend[u] == 0) ready.push_back(u);
        }

        if (ok) {
            int pk = 999, t46 = 999999, l120 = 999999;
            if (!verifyProg(cur, &pk, &t46, &l120)) continue;
            int d_sp = (d_born_step >= 0 && d_last_step >= d_born_step) ? (d_last_step - d_born_step) : 0;
            good_found++;
            bool better = !best_res.ok ||
                          (pk < best_res.regpeak) ||
                          (pk == best_res.regpeak && t46 < best_res.tight_ge46) ||
                          (pk == best_res.regpeak && t46 == best_res.tight_ge46 && d_sp < best_res.d_span);
            if (better) {
                best_res.ok = true;
                best_res.regpeak = pk;
                best_res.tight_ge46 = t46;
                best_res.long_pins = l120;
                best_res.d_span = d_sp;
                best_res.prog = cur;
            }
            if (good_found >= max_good_evals) break;
        }
    }
    return best_res;
}

// ---------- Helper: Fast P2(U) check for remainder r ----------
struct URec { u64 v; int s_node; int w_idx; };

static inline bool findP2Remainder(u64 r,
                                   const WDict &W,
                                   const std::vector<URec> &U_sorted,
                                   int max_w_cost,
                                   int &out_widx,
                                   int &out_unode,
                                   char &out_op,
                                   bool &out_wfirst,
                                   int &out_wcost) {
    // Check r = w - u (w = r + u), r = w + u (w = r - u), r = u - w (w = u - r),
    // and for small u: r = w * u (w = r / u), r = w / u (w = r * u)
    for (const URec &ur : U_sorted) {
        u64 uv = ur.v;
        // r = w - uv => w = r + uv
        if (r + uv >= r && r + uv <= LIMIT && W.map.maybe_contains(r + uv)) {
            int ww = W.map.get(r + uv);
            if (ww >= 0 && (int)W.entries[ww].cost <= max_w_cost) {
                out_widx = ww; out_unode = ur.s_node; out_op = '-'; out_wfirst = true;
                out_wcost = W.entries[ww].cost;
                return true;
            }
        }
        // r = w + uv (r > uv) or r = uv - w (uv > r)
        if (r != uv) {
            u64 wv = (r > uv) ? (r - uv) : (uv - r);
            if (W.map.maybe_contains(wv)) {
                int ww = W.map.get(wv);
                if (ww >= 0 && (int)W.entries[ww].cost <= max_w_cost) {
                    out_widx = ww; out_unode = ur.s_node;
                    out_op = (r > uv) ? '+' : '-';
                    out_wfirst = (r > uv);
                    out_wcost = W.entries[ww].cost;
                    return true;
                }
            }
        }
        // Multiply / divide only for small u (r % uv == 0 has prob 1/uv, so uv >= 2^17 is negligible & avoids 64-bit div cost)
        if (uv > 1 && uv < (1ULL << 17)) {
            if (r % uv == 0) {
                u64 wv = r / uv;
                if (W.map.maybe_contains(wv)) {
                    int ww = W.map.get(wv);
                    if (ww >= 0 && (int)W.entries[ww].cost <= max_w_cost) {
                        out_widx = ww; out_unode = ur.s_node; out_op = '*'; out_wfirst = true;
                        out_wcost = W.entries[ww].cost;
                        return true;
                    }
                }
            }
            if ((u128)r * (u128)uv <= LIMIT) {
                u64 wv = r * uv;
                if (W.map.maybe_contains(wv)) {
                    int ww = W.map.get(wv);
                    if (ww >= 0 && (int)W.entries[ww].cost <= max_w_cost) {
                        out_widx = ww; out_unode = ur.s_node; out_op = '/'; out_wfirst = true;
                        out_wcost = W.entries[ww].cost;
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

// ---------- Multi-Target Modulus Scoring (Pass A + Integrated Exact-q0 P2 + Pass B Shifted/Deep) ----------
struct RoundStats {
    long rounds = 0;
    long candD_total = 0;
    long passA_hits = 0;
    long passA_multi = 0;
    long passB_upgraded = 0;
    long exact_evals = 0;
    long strict_acc = 0;
    long neutral_acc = 0;
    long escape_acc = 0;
    long sched_fail = 0;
    long strict_sched_fail = 0;
    long resets = 0;
};

static void scoreAndExpandModuli(const State &S,
                                 const DemoSetup &demo,
                                 const WDict &W,
                                 const std::vector<ModCand> &candD,
                                 int num_lowcost,
                                 int top_eval,
                                 const std::unordered_set<u64> &recent_D,
                                 std::vector<ScoredMod> &out_top,
                                 RoundStats &st) {
    out_top.clear();
    int nh = (int)demo.H_list.size();
    if (nh < 2 || candD.empty()) return;

    // Prepare U_sorted
    std::vector<URec> U_sorted;
    U_sorted.reserve(demo.U_nodes.size());
    std::vector<int> U_big;
    for (int u : demo.U_nodes) {
        u64 v = S.V[u].v;
        int wi = W.map.get(v);
        if (wi >= 0) U_sorted.push_back({v, u, wi});
        if (v >= (1ULL << 46)) U_big.push_back(u);
    }
    std::sort(U_sorted.begin(), U_sorted.end(), [](const URec &a, const URec &b) { return a.v < b.v; });

    // Prepare Targets_t: direct T_t + up to 3 genuinely close Z-diffs (|T_t - Z| < T_t / 3)
    std::vector<std::vector<TargetVar>> tvars(nh);
    for (int hi = 0; hi < nh; ++hi) {
        int ti = demo.H_list[hi];
        u64 Tt = TARGETS[ti];
        tvars[hi].push_back({Tt, -1, true, 0});

        std::vector<std::pair<u64, int>> zcands;
        zcands.reserve(U_big.size());
        u64 diff_cap = Tt / 3;
        for (int u : U_big) {
            u64 zv = S.V[u].v;
            if (zv == Tt) continue;
            u64 diff = (Tt > zv) ? (Tt - zv) : (zv - Tt);
            if (diff > 0 && diff < diff_cap) zcands.push_back({diff, u});
        }
        size_t take_z = std::min<size_t>(3, zcands.size());
        if (take_z > 0) {
            std::partial_sort(zcands.begin(), zcands.begin() + take_z, zcands.end());
            for (size_t k = 0; k < take_z; ++k) {
                u64 diff = zcands[k].first;
                int u = zcands[k].second;
                tvars[hi].push_back({diff, u, Tt > S.V[u].v, 1});
            }
        }
    }

    // Precompute pairwise target-to-target P1/P2 chain edges inside H (takes <0.3ms)
    struct ChainEdge {
        int hi_dst;
        uint8_t cost;
        bool z_add;
        int r_widx;
        int r_u_node;
        char r_p2_op;
        bool r_w_first;
    };
    std::vector<std::vector<ChainEdge>> chain_from(nh);
    for (int i = 0; i < nh; ++i) {
        u64 T1 = TARGETS[demo.H_list[i]];
        for (int j = 0; j < nh; ++j) {
            if (i == j) continue;
            u64 T2 = TARGETS[demo.H_list[j]];
            u64 diff = (T2 > T1) ? (T2 - T1) : (T1 - T2);
            bool add = (T2 > T1);
            int wr = W.map.get(diff);
            if (wr >= 0) {
                uint8_t cc = (uint8_t)(1 + W.entries[wr].cost);
                if (cc <= demo.max_allowed[j]) {
                    chain_from[i].push_back({j, cc, add, wr, -1, 0, true});
                }
            } else if (demo.max_allowed[j] >= 3) {
                int ww = -1, un = -1, wc = 1;
                char rop = 0;
                bool wf = true;
                if (findP2Remainder(diff, W, U_sorted, 1, ww, un, rop, wf, wc)) {
                    uint8_t cc = (uint8_t)(2 + wc);
                    if (cc <= demo.max_allowed[j]) {
                        chain_from[i].push_back({j, cc, add, ww, un, rop, wf});
                    }
                }
            }
        }
    }

    const int nw = (int)W.sorted_vals.size();
    const u64 *wvals = W.sorted_vals.data();
    const int *wwidx = W.sorted_widx.data();
    const uint8_t *wcost = W.sorted_cost.data();
    bool has_one = (nw > 0 && wvals[0] == 1ULL);

    const int nu = (int)U_sorted.size();
    std::vector<u64> uvals(nu);
    for (int i = 0; i < nu; ++i) uvals[i] = U_sorted[i].v;

    // Select a shuffled subset of cost_D <= 1 indices for fast U_sorted & high-priv W_sorted P2 checks in Pass A
    std::vector<char> lc_p2_flag(num_lowcost, 0);
    {
        std::vector<int> lc_ids(num_lowcost);
        std::iota(lc_ids.begin(), lc_ids.end(), 0);
        if (num_lowcost > 4500) {
            std::shuffle(lc_ids.begin(), lc_ids.end(), rng);
            lc_ids.resize(4500);
        }
        for (int id : lc_ids) lc_p2_flag[id] = 1;
    }

    static constexpr int K_REFINE = 512;
    std::vector<ScoredMod> refine_pool;
    refine_pool.reserve(K_REFINE + 64);
    int min_refine_score = -9999;

    std::vector<TargetHit> cur_hits;
    cur_hits.reserve(nh);

    st.candD_total += (long)candD.size();

    // Pass A: Full sweep of all CandD with:
    //  - 4 nearest q' in W_sorted -> r' == 0 or r' in W (+ tight_q P2 check, and full P2 on high-priv targets for cost_D <= 1!)
    //  - 2 nearest q' in U_sorted (cost 0!) -> r' == 0 or r' in W (+ P2 check on sampled low-cost D)
    for (int di = 0; di < (int)candD.size(); ++di) {
        const ModCand &mc = candD[di];
        u64 D = mc.D;
        int cost_D = mc.cost_D;
        bool do_u_p2 = (cost_D == 0) || (di < num_lowcost && lc_p2_flag[di]);
        cur_hits.clear();
        int est_gain = -cost_D;

        for (int hi = 0; hi < nh; ++hi) {
            int max_c = demo.max_allowed[hi];
            int old_p = demo.old_priv[hi];
            int best_c = max_c + 1;
            TargetHit best_h;
            const auto &vars = tvars[hi];

            for (size_t vi = 0; vi < vars.size(); ++vi) {
                const TargetVar &tv = vars[vi];
                int zc = tv.z_cost;
                if (zc + 1 >= best_c) continue;
                u64 X = tv.X;
                u64 q0 = X / D;

                if (q0 == 0) {
                    if (has_one) {
                        u64 r = D - X;
                        int wr = W.map.get(r);
                        if (wr >= 0) {
                            int cn = zc + 1 + W.entries[wr].cost;
                            if (cn < best_c) {
                                best_c = cn;
                                best_h = {demo.H_list[hi], 0, (uint8_t)cn, tv.z_node, tv.z_add,
                                          -1, true, wwidx[0], wr, false, -1, 0, true};
                            }
                        }
                    }
                    continue;
                }

                // (1) 4 nearest q' in W_sorted
                int pos = W.lowerBound(q0);
                int idx_lo = std::max(0, pos - 2);
                int idx_hi = std::min(nw - 1, pos + 1);

                for (int idx = idx_lo; idx <= idx_hi; ++idx) {
                    u64 q = wvals[idx];
                    u128 prod128 = (u128)q * (u128)D;
                    if (prod128 > LIMIT) break;
                    int cq = (q == 1ULL) ? 0 : (1 + (int)wcost[idx]);
                    if (zc + cq >= best_c) continue;
                    u64 prod = (u64)prod128;
                    if (prod == X) {
                        int cn = zc + cq;
                        best_c = cn;
                        best_h = {demo.H_list[hi], 0, (uint8_t)cn, tv.z_node, tv.z_add,
                                  -1, true, wwidx[idx], -1, true, -1, 0, true};
                    } else {
                        if (zc + cq + 1 >= best_c) continue;
                        u64 r = (X > prod) ? (X - prod) : (prod - X);
                        if (W.map.maybe_contains(r)) {
                            int wr = W.map.get(r);
                            if (wr >= 0) {
                                int cn = zc + cq + 1 + (int)W.entries[wr].cost;
                                if (cn < best_c) {
                                    best_c = cn;
                                    best_h = {demo.H_list[hi], 0, (uint8_t)cn, tv.z_node, tv.z_add,
                                              -1, true, wwidx[idx], wr, (X > prod), -1, 0, true};
                                }
                                continue;
                            }
                        }
                        bool tight_q = (q + 1 >= q0 && q <= q0 + 1);
                        bool free_q = (wcost[idx] == 0);
                        // For high-priv targets (priv>=6) on cost_D<=1, run P2 on the 2 closest W_sorted quotients!
                        bool high_priv_p2 = (do_u_p2 && old_p >= 6 && idx >= pos - 1 && idx <= pos &&
                                             (zc == 0 || X < (TARGETS[demo.H_list[hi]] >> 3)));
                        int p2_min_cost = zc + cq + 3;
                        if ((tight_q || free_q || high_priv_p2) && p2_min_cost < best_c && (cost_D <= 1 || zc == 0)) {
                            int ww = -1, un = -1, wc = 1;
                            char rop = 0;
                            bool wf = true;
                            if (findP2Remainder(r, W, U_sorted, 1, ww, un, rop, wf, wc)) {
                                int cn = zc + cq + 2 + wc;
                                if (cn < best_c) {
                                    best_c = cn;
                                    best_h = {demo.H_list[hi], 1, (uint8_t)cn, tv.z_node, tv.z_add,
                                              -1, true, wwidx[idx], ww, (X > prod), un, rop, wf};
                                }
                            }
                        }
                    }
                }

                // (2) 2 nearest q' in U_sorted (captures q in U even when surrounded by P1(U) entries, e.g. scored_0258 D_1!)
                if (vi == 0 && nu > 0) {
                    int upos = (int)(std::lower_bound(uvals.begin(), uvals.end(), q0) - uvals.begin());
                    int ulo = std::max(0, upos - 1);
                    int uhi = std::min(nu - 1, upos);
                    for (int ui = ulo; ui <= uhi; ++ui) {
                        u64 q = uvals[ui];
                        if (q == 0) continue;
                        u128 prod128 = (u128)q * (u128)D;
                        if (prod128 > LIMIT) break;
                        int cq = (q == 1ULL) ? 0 : 1;
                        if (cq >= best_c) continue;
                        u64 prod = (u64)prod128;
                        if (prod == X) {
                            best_c = cq;
                            best_h = {demo.H_list[hi], 0, (uint8_t)cq, -1, true,
                                      -1, true, U_sorted[ui].w_idx, -1, true, -1, 0, true};
                        } else {
                            u64 r = (X > prod) ? (X - prod) : (prod - X);
                            if (cq + 1 < best_c && W.map.maybe_contains(r)) {
                                int wr = W.map.get(r);
                                if (wr >= 0) {
                                    int cn = cq + 1 + (int)W.entries[wr].cost;
                                    if (cn < best_c) {
                                        best_c = cn;
                                        best_h = {demo.H_list[hi], 0, (uint8_t)cn, -1, true,
                                                  -1, true, U_sorted[ui].w_idx, wr, (X > prod), -1, 0, true};
                                    }
                                    continue;
                                }
                            }
                            if (do_u_p2 && cq + 3 < best_c) {
                                int ww = -1, un = -1, wc = 1;
                                char rop = 0;
                                bool wf = true;
                                if (findP2Remainder(r, W, U_sorted, 1, ww, un, rop, wf, wc)) {
                                    int cn = cq + 2 + wc;
                                    if (cn < best_c) {
                                        best_c = cn;
                                        best_h = {demo.H_list[hi], 1, (uint8_t)cn, -1, true,
                                                  -1, true, U_sorted[ui].w_idx, ww, (X > prod), un, rop, wf};
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (best_c <= max_c) {
                cur_hits.push_back(best_h);
                est_gain += (demo.old_priv[hi] - best_c);
            }
        }

        int hc = (int)cur_hits.size();
        if (hc >= 1) st.passA_hits++;
        if (hc >= 2) st.passA_multi++;

        if (hc >= 2 || (hc == 1 && (est_gain >= -1 || cost_D <= 1))) {
            int rank_score = est_gain * 16 + hc * 6 - cost_D * 2 - (recent_D.count(D) ? 24 : 0);
            if ((int)refine_pool.size() < K_REFINE || rank_score > min_refine_score) {
                ScoredMod sm;
                sm.cand_idx = di;
                sm.est_gain = est_gain;
                sm.hits_cnt = hc;
                sm.hits = cur_hits;
                refine_pool.push_back(std::move(sm));
                if ((int)refine_pool.size() >= K_REFINE + 64) {
                    std::nth_element(refine_pool.begin(), refine_pool.begin() + K_REFINE, refine_pool.end(),
                                     [&](const ScoredMod &a, const ScoredMod &b) {
                                         int sa = a.est_gain * 16 + a.hits_cnt * 6 - candD[a.cand_idx].cost_D * 2 - (recent_D.count(candD[a.cand_idx].D) ? 24 : 0);
                                         int sb = b.est_gain * 16 + b.hits_cnt * 6 - candD[b.cand_idx].cost_D * 2 - (recent_D.count(candD[b.cand_idx].D) ? 24 : 0);
                                         return sa > sb;
                                     });
                    refine_pool.resize(K_REFINE);
                    min_refine_score = 999999;
                    for (const auto &x : refine_pool) {
                        int sx = x.est_gain * 16 + x.hits_cnt * 6 - candD[x.cand_idx].cost_D * 2 - (recent_D.count(candD[x.cand_idx].D) ? 24 : 0);
                        if (sx < min_refine_score) min_refine_score = sx;
                    }
                }
            }
        }
    }

    // Also include ALL cost_D == 0 (existing U moduli) + shuffled cost_D == 1 and cost_D == 2 moduli for Pass B
    std::vector<char> in_pool(candD.size(), 0);
    for (const auto &sm : refine_pool) in_pool[sm.cand_idx] = 1;
    std::vector<int> low_cost_cands;
    for (int di = 0; di < num_lowcost; ++di) {
        if (in_pool[di]) continue;
        if (candD[di].cost_D == 0) {
            in_pool[di] = 1;
            refine_pool.push_back({di, 0, 0, {}});
        } else {
            low_cost_cands.push_back(di);
        }
    }
    if (!low_cost_cands.empty()) {
        std::shuffle(low_cost_cands.begin(), low_cost_cands.end(), rng);
        size_t take_lc = std::min<size_t>(450, low_cost_cands.size());
        for (size_t k = 0; k < take_lc; ++k) {
            int di = low_cost_cands[k];
            refine_pool.push_back({di, -(int)candD[di].cost_D, 0, {}});
        }
    }
    int n_c2 = (int)candD.size() - num_lowcost;
    if (n_c2 > 0) {
        for (int k = 0; k < 200; ++k) {
            int di = num_lowcost + (int)(rng() % n_c2);
            if (!in_pool[di]) {
                in_pool[di] = 1;
                refine_pool.push_back({di, -2, 0, {}});
            }
        }
    }

    // Pass B: Deep P2(U) + U-Shift (D +- u) * q' +- r' (q' in W = U U P1(U)!) + Target Chaining
    for (ScoredMod &sm : refine_pool) {
        const ModCand &mc = candD[sm.cand_idx];
        u64 D = mc.D;
        int before_hc = sm.hits_cnt;
        bool is_hot = (before_hc >= 1);

        std::vector<int> hit_idx_of_hi(nh, -1);
        for (int k = 0; k < (int)sm.hits.size(); ++k) {
            for (int hi = 0; hi < nh; ++hi) {
                if (demo.H_list[hi] == sm.hits[k].ti) { hit_idx_of_hi[hi] = k; break; }
            }
        }

        // Sub-pass B1: Full 4-neighbor W_sorted + 2-neighbor U_sorted P2(U) remainder across all variants
        for (int hi = 0; hi < nh; ++hi) {
            int max_c = demo.max_allowed[hi];
            int best_c = (hit_idx_of_hi[hi] >= 0) ? (int)sm.hits[hit_idx_of_hi[hi]].c_new : (max_c + 1);
            if (best_c <= 2) continue;
            TargetHit best_h;
            bool found_better = false;
            const auto &vars = tvars[hi];

            for (size_t vi = 0; vi < vars.size(); ++vi) {
                const TargetVar &tv = vars[vi];
                int zc = tv.z_cost;
                if (zc + 4 >= best_c) continue;
                u64 X = tv.X;
                u64 q0 = X / D;
                if (q0 == 0) continue;
                int pos = W.lowerBound(q0);
                int lo = std::max(0, pos - 2);
                int hi_i = std::min(nw - 1, pos + 1);
                for (int idx = lo; idx <= hi_i; ++idx) {
                    int cq = (wvals[idx] == 1ULL) ? 0 : (1 + (int)wcost[idx]);
                    if (zc + cq + 3 >= best_c) continue;
                    u128 prod128 = (u128)wvals[idx] * (u128)D;
                    if (prod128 > LIMIT) break;
                    u64 prod = (u64)prod128;
                    if (prod == X) continue;
                    u64 r = (X > prod) ? (X - prod) : (prod - X);
                    int ww = -1, un = -1, wc = 1;
                    char rop = 0;
                    bool wf = true;
                    if (findP2Remainder(r, W, U_sorted, 1, ww, un, rop, wf, wc)) {
                        int cn = zc + cq + 2 + wc;
                        if (cn < best_c) {
                            best_c = cn; found_better = true;
                            best_h = {demo.H_list[hi], 1, (uint8_t)cn, tv.z_node, tv.z_add,
                                      -1, true, wwidx[idx], ww, (X > prod), un, rop, wf};
                        }
                    }
                }
                // Also check 2 nearest U_sorted for Z-diffs or un-sampled D
                if (nu > 0 && zc + 4 < best_c) {
                    int upos = (int)(std::lower_bound(uvals.begin(), uvals.end(), q0) - uvals.begin());
                    for (int ui = std::max(0, upos - 1); ui <= std::min(nu - 1, upos); ++ui) {
                        u64 q = uvals[ui];
                        if (q <= 1) continue;
                        u128 prod128 = (u128)q * (u128)D;
                        if (prod128 > LIMIT) break;
                        u64 prod = (u64)prod128;
                        if (prod == X) continue;
                        u64 r = (X > prod) ? (X - prod) : (prod - X);
                        int ww = -1, un = -1, wc = 1;
                        char rop = 0;
                        bool wf = true;
                        if (findP2Remainder(r, W, U_sorted, 1, ww, un, rop, wf, wc)) {
                            int cn = zc + 1 + 2 + wc;
                            if (cn < best_c) {
                                best_c = cn; found_better = true;
                                best_h = {demo.H_list[hi], 1, (uint8_t)cn, tv.z_node, tv.z_add,
                                          -1, true, U_sorted[ui].w_idx, ww, (X > prod), un, rop, wf};
                            }
                        }
                    }
                }
            }

            if (found_better && best_c <= max_c) {
                if (hit_idx_of_hi[hi] >= 0) sm.hits[hit_idx_of_hi[hi]] = best_h;
                else { hit_idx_of_hi[hi] = (int)sm.hits.size(); sm.hits.push_back(best_h); }
            }
        }

        // Sub-pass B2: U-Shifted Modulus (D +- delta) * q' +- r' where delta in U and q' in W = U U P1(U)!
        // (Exact recovery of scored_0258 D_2=[162],[167],[215]!)
        {
            int max_u_shifts = is_hot ? nu : std::min(nu, 48);
            int q_win_lo = is_hot ? -2 : -1;
            int q_win_hi = is_hot ? 1 : 0;
            u64 d_cap = D >> 1;

            for (int ui = 0; ui < max_u_shifts; ++ui) {
                u64 delta = U_sorted[ui].v;
                if (delta == 0 || delta >= d_cap) break;
                int wd = U_sorted[ui].w_idx;

                for (int sgn = 0; sgn < 2; ++sgn) {
                    bool d_add = (sgn == 0);
                    u64 Ds = d_add ? (D + delta) : (D - delta);
                    if (d_add && (Ds < D || Ds > LIMIT)) continue;
                    if (!d_add && Ds == 0) continue;

                    for (int hi = 0; hi < nh; ++hi) {
                        int max_c = demo.max_allowed[hi];
                        int best_c = (hit_idx_of_hi[hi] >= 0) ? (int)sm.hits[hit_idx_of_hi[hi]].c_new : (max_c + 1);
                        if (best_c <= 3) continue;
                        u64 Tt = TARGETS[demo.H_list[hi]];
                        u64 q0 = Tt / Ds;
                        if (q0 == 0) continue;

                        int pos = W.lowerBound(q0);
                        int lo = std::max(0, pos + q_win_lo);
                        int hi_i = std::min(nw - 1, pos + q_win_hi);
                        bool improved_hi = false;
                        TargetHit best_h;

                        for (int idx = lo; idx <= hi_i; ++idx) {
                            u64 q = wvals[idx];
                            u128 prod128 = (u128)q * (u128)Ds;
                            if (prod128 > LIMIT) break;
                            int cq = (q == 1ULL) ? 0 : (1 + (int)wcost[idx]);
                            int base_c = 1 + cq; // (D +- delta) + (* q)
                            if (base_c >= best_c) continue;
                            u64 prod = (u64)prod128;
                            if (prod == Tt) {
                                best_c = base_c; improved_hi = true;
                                best_h = {demo.H_list[hi], 2, (uint8_t)base_c, -1, true,
                                          wd, d_add, wwidx[idx], -1, true, -1, 0, true};
                            } else {
                                if (base_c + 1 >= best_c) continue;
                                u64 r = (Tt > prod) ? (Tt - prod) : (prod - Tt);
                                if (W.map.maybe_contains(r)) {
                                    int wr = W.map.get(r);
                                    if (wr >= 0) {
                                        int cn = base_c + 1 + (int)W.entries[wr].cost;
                                        if (cn < best_c) {
                                            best_c = cn; improved_hi = true;
                                            best_h = {demo.H_list[hi], 2, (uint8_t)cn, -1, true,
                                                      wd, d_add, wwidx[idx], wr, (Tt > prod), -1, 0, true};
                                        }
                                        continue;
                                    }
                                }
                                // Allow P2(U) remainder when:
                                //  (a) hot D & q in U (5 lines total -> beats priv>=6!), OR
                                //  (b) cost_D == 0 & priv >= 7 & q in W (6 lines total -> strictly beats priv=7!)
                                bool allow_b2_p2 = (is_hot && wcost[idx] == 0 && base_c + 3 < best_c && r < (1ULL << 42)) ||
                                                   (mc.cost_D == 0 && demo.old_priv[hi] >= 7 && base_c + 3 < best_c && idx >= pos - 1 && idx <= pos);
                                if (allow_b2_p2) {
                                    int ww = -1, un = -1, wc = 1;
                                    char rop = 0;
                                    bool wf = true;
                                    if (findP2Remainder(r, W, U_sorted, 1, ww, un, rop, wf, wc)) {
                                        int cn = base_c + 2 + wc;
                                        if (cn < best_c) {
                                            best_c = cn; improved_hi = true;
                                            best_h = {demo.H_list[hi], 3, (uint8_t)cn, -1, true,
                                                      wd, d_add, wwidx[idx], ww, (Tt > prod), un, rop, wf};
                                        }
                                    }
                                }
                            }
                        }

                        if (improved_hi && best_c <= max_c) {
                            if (hit_idx_of_hi[hi] >= 0) sm.hits[hit_idx_of_hi[hi]] = best_h;
                            else { hit_idx_of_hi[hi] = (int)sm.hits.size(); sm.hits.push_back(best_h); }
                        }
                    }
                }
            }
        }

        // Sub-pass B3: Target-to-Target P1/P2 Chaining from any already-hit target in sm.hits
        if (!sm.hits.empty()) {
            size_t base_sz = sm.hits.size();
            for (size_t k = 0; k < base_sz; ++k) {
                if (sm.hits[k].kind == 4) continue;
                int src_ti = sm.hits[k].ti;
                int src_hi = -1;
                for (int hi = 0; hi < nh; ++hi) if (demo.H_list[hi] == src_ti) { src_hi = hi; break; }
                if (src_hi < 0) continue;
                for (const ChainEdge &ce : chain_from[src_hi]) {
                    int dst_hi = ce.hi_dst;
                    int cur_c = (hit_idx_of_hi[dst_hi] >= 0) ? (int)sm.hits[hit_idx_of_hi[dst_hi]].c_new : (demo.max_allowed[dst_hi] + 1);
                    if ((int)ce.cost < cur_c && (int)ce.cost <= demo.max_allowed[dst_hi]) {
                        TargetHit ch = {demo.H_list[dst_hi], 4, ce.cost, src_ti, ce.z_add,
                                        -1, true, -1, ce.r_widx, true, ce.r_u_node, ce.r_p2_op, ce.r_w_first};
                        if (hit_idx_of_hi[dst_hi] >= 0) sm.hits[hit_idx_of_hi[dst_hi]] = ch;
                        else { hit_idx_of_hi[dst_hi] = (int)sm.hits.size(); sm.hits.push_back(ch); }
                    }
                }
            }
        }

        sm.hits_cnt = (int)sm.hits.size();
        int eg = -(int)mc.cost_D;
        for (const auto &h : sm.hits) {
            for (int hi = 0; hi < nh; ++hi) {
                if (demo.H_list[hi] == h.ti) { eg += (demo.old_priv[hi] - (int)h.c_new); break; }
            }
        }
        sm.est_gain = eg;
        if (sm.hits_cnt > before_hc) st.passB_upgraded++;
    }

    // Keep all multi-target hits (hits_cnt >= 2) AND any 1-target hit with est_gain >= 0 (can still be strict +1 after exact DCE / P1 dedup!)
    for (auto &sm : refine_pool) {
        if (sm.hits_cnt >= 2 || (sm.hits_cnt == 1 && sm.est_gain >= 0)) {
            out_top.push_back(std::move(sm));
        }
    }

    std::sort(out_top.begin(), out_top.end(), [&](const ScoredMod &a, const ScoredMod &b) {
        bool ta = recent_D.count(candD[a.cand_idx].D) && a.est_gain <= 0;
        bool tb = recent_D.count(candD[b.cand_idx].D) && b.est_gain <= 0;
        if (ta != tb) return !ta;
        if (a.est_gain != b.est_gain) return a.est_gain > b.est_gain;
        return a.hits_cnt > b.hits_cnt;
    });

    if ((int)out_top.size() > top_eval) out_top.resize(top_eval);
}

// ---------- Single-Lineage Iterative Shared-Modulus LNS ----------
struct EvalCandidate {
    int exact_gain = -999;
    int kept_hits = 0;
    u64 D_val = 0;
    State candS;
    std::unordered_set<u64> cluster_vals;
};

struct InputLineage {
    std::string id;
    u64 limit = 0;
    std::vector<u64> starts;
    std::vector<u64> targets;
    ProgRec prog;
};

static void runLineageSearch(const ProgRec &init_prog,
                             const std::vector<ProgRec> &alt_progs,
                             ProgRec &global_best,
                             double secs,
                             int max_mod_cands,
                             int top_eval,
                             RoundStats &st) {
    double deadline = nowSec() + secs;
    State cur_S;
    if (!fromProgram(init_prog.prog, init_prog.ops, cur_S)) return;
    dce(cur_S);
    compact(cur_S);

    ProgRec cur_prog = init_prog;
    int cur_peak = 0, cur_tight46 = 0, cur_long120 = 0;
    verifyProg(cur_prog, &cur_peak, &cur_tight46, &cur_long120);

    State best_S = cur_S;
    ProgRec best_prog = cur_prog;

    WDict W;
    FastU64Set seenD;
    std::vector<ModCand> candD;
    std::vector<ScoredMod> top_mods;
    std::deque<u64> tabu_q;
    std::unordered_set<u64> recent_D;

    auto pushTabu = [&](u64 D) {
        if (recent_D.insert(D).second) {
            tabu_q.push_back(D);
            if (tabu_q.size() > 36) {
                recent_D.erase(tabu_q.front());
                tabu_q.pop_front();
            }
        }
    };

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    DAGMeta M;
    bool meta_dirty = true;
    int round_idx = 0;
    int stag = 0;

    while (nowSec() < deadline) {
        if (meta_dirty) {
            if (!buildDAGMeta(cur_S, cur_prog, M)) break;
            meta_dirty = false;
        }

        DemoSetup demo;
        if (!selectDemolition(cur_S, M, round_idx, demo)) {
            round_idx++;
            stag++;
            if (stag >= 15) break;
            continue;
        }

        st.rounds++;
        W.build(cur_S, M, demo.U_nodes);
        int num_lowcost = 0;
        buildCandD(cur_S, M, demo.H_list, W, demo.U_nodes, max_mod_cands, round_idx > 0, seenD, candD, num_lowcost);
        scoreAndExpandModuli(cur_S, demo, W, candD, num_lowcost, top_eval, recent_D, top_mods, st);

        std::vector<EvalCandidate> evals;
        evals.reserve(top_mods.size());
        for (const auto &sm : top_mods) {
            if (nowSec() >= deadline) break;
            State cS;
            int eg = -999, kh = 0;
            u64 dval = 0;
            std::unordered_set<u64> cvals;
            st.exact_evals++;
            if (buildOptimalCandidateDAG(cur_S, M, demo, W, candD[sm.cand_idx], sm.hits,
                                         cS, eg, kh, dval, cvals)) {
                if (eg > 0 || (eg == 0 && kh >= 1) || (eg == -1 && kh >= 2 && stag >= 6 && cur_S.cost() == best_S.cost())) {
                    evals.push_back({eg, kh, dval, std::move(cS), std::move(cvals)});
                }
            }
        }

        std::sort(evals.begin(), evals.end(), [&](const EvalCandidate &a, const EvalCandidate &b) {
            bool ta = recent_D.count(a.D_val) && a.exact_gain <= 0;
            bool tb = recent_D.count(b.D_val) && b.exact_gain <= 0;
            if (ta != tb) return !ta;
            if (a.exact_gain != b.exact_gain) return a.exact_gain > b.exact_gain;
            return a.kept_hits > b.kept_hits;
        });

        bool accepted = false;
        int tried_strict = 0;
        int tried_neutral = 0;

        for (auto &ec : evals) {
            if (nowSec() >= deadline) break;
            if (ec.exact_gain > 0) {
                if (tried_strict >= 16) continue;
                tried_strict++;
                SchedResult sr = scheduleClusterModulus(ec.candS, cur_prog, ec.D_val, ec.cluster_vals, 320, 8);
                if (!sr.ok) {
                    st.sched_fail++;
                    st.strict_sched_fail++;
                    continue;
                }
                cur_S = std::move(ec.candS);
                cur_prog = std::move(sr.prog);
                cur_peak = sr.regpeak;
                cur_tight46 = sr.tight_ge46;
                cur_long120 = sr.long_pins;
                st.strict_acc++;
                pushTabu(ec.D_val);
                if (cur_prog.size() < best_prog.size()) {
                    best_S = cur_S;
                    best_prog = cur_prog;
                    if (best_prog.size() < global_best.size()) global_best = best_prog;
                }
                if (SDEBUG) {
                    std::fprintf(stderr, "  [STRICT] r=%d gain=+%d L=%zu hits=%d D=%llu t46=%d l120=%d dspan=%d\n",
                                 round_idx, ec.exact_gain, cur_prog.size(), ec.kept_hits,
                                 ec.D_val, cur_tight46, cur_long120, sr.d_span);
                }
                stag = 0;
                meta_dirty = true;
                accepted = true;
                break;
            } else if (ec.exact_gain == 0 && ec.kept_hits >= 1) {
                if (recent_D.count(ec.D_val)) continue;
                if (tried_neutral >= 10) continue;
                tried_neutral++;
                SchedResult sr = scheduleClusterModulus(ec.candS, cur_prog, ec.D_val, ec.cluster_vals, 24, 4);
                if (!sr.ok) {
                    st.sched_fail++;
                    continue;
                }
                bool pressure_better = (sr.tight_ge46 < cur_tight46) ||
                                       (sr.tight_ge46 <= cur_tight46 && sr.long_pins < cur_long120);
                bool explore_ok = (ec.kept_hits >= 2 || stag >= 2) && (sr.tight_ge46 <= cur_tight46 + 3) && u01(rng) < 0.40;
                if (pressure_better || explore_ok) {
                    cur_S = std::move(ec.candS);
                    cur_prog = std::move(sr.prog);
                    cur_peak = sr.regpeak;
                    cur_tight46 = sr.tight_ge46;
                    cur_long120 = sr.long_pins;
                    st.neutral_acc++;
                    pushTabu(ec.D_val);
                    if (SDEBUG) {
                        std::fprintf(stderr, "  [NEUT] r=%d L=%zu hits=%d D=%llu t46=%d l120=%d dspan=%d\n",
                                     round_idx, cur_prog.size(), ec.kept_hits, ec.D_val,
                                     cur_tight46, cur_long120, sr.d_span);
                    }
                    meta_dirty = true;
                    accepted = true;
                    break;
                }
            } else if (ec.exact_gain == -1 && ec.kept_hits >= 2 && stag >= 6 && cur_S.cost() == best_S.cost()) {
                if (recent_D.count(ec.D_val)) continue;
                if (tried_neutral >= 12) continue;
                tried_neutral++;
                SchedResult sr = scheduleClusterModulus(ec.candS, cur_prog, ec.D_val, ec.cluster_vals, 24, 3);
                if (!sr.ok) { st.sched_fail++; continue; }
                if ((sr.tight_ge46 < cur_tight46 || ec.kept_hits >= 3) && u01(rng) < 0.35) {
                    cur_S = std::move(ec.candS);
                    cur_prog = std::move(sr.prog);
                    cur_peak = sr.regpeak;
                    cur_tight46 = sr.tight_ge46;
                    cur_long120 = sr.long_pins;
                    st.escape_acc++;
                    pushTabu(ec.D_val);
                    meta_dirty = true;
                    accepted = true;
                    break;
                }
            }
        }

        if (!accepted) stag++;
        else if (cur_S.cost() >= best_S.cost()) stag++;
        round_idx++;

        if (stag >= 18) {
            stag = 0;
            st.resets++;
            bool switched = false;
            if (!alt_progs.empty() && u01(rng) < 0.30) {
                const auto &ap = alt_progs[rng() % alt_progs.size()];
                if ((int)ap.size() <= (int)best_prog.size() + 14) {
                    State alt_S;
                    if (fromProgram(ap.prog, ap.ops, alt_S)) {
                        dce(alt_S);
                        compact(alt_S);
                        cur_S = std::move(alt_S);
                        cur_prog = ap;
                        verifyProg(cur_prog, &cur_peak, &cur_tight46, &cur_long120);
                        switched = true;
                    }
                }
            }
            if (!switched) {
                cur_S = best_S;
                cur_prog = best_prog;
                verifyProg(cur_prog, &cur_peak, &cur_tight46, &cur_long120);
            }
            size_t half = tabu_q.size() / 2;
            for (size_t k = 0; k < half; ++k) {
                recent_D.erase(tabu_q.front());
                tabu_q.pop_front();
            }
            meta_dirty = true;
        }
    }

    if (best_prog.size() < global_best.size() && verifyProg(best_prog)) {
        global_best = best_prog;
    }
}

int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    double secs = argc > 1 ? std::atof(argv[1]) : 10.0;
    u64 seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1ULL;
    int max_mod_cands = argc > 3 ? std::atoi(argv[3]) : 180000;
    int top_eval = argc > 4 ? std::atoi(argv[4]) : 64;

    if (max_mod_cands < 1000) max_mod_cands = 1000;
    if (max_mod_cands > 1000000) max_mod_cands = 1000000;
    if (top_eval < 4) top_eval = 4;
    if (top_eval > 512) top_eval = 512;

    rng.seed(seed * 0x9E3779B97F4A7C15ULL + 31ULL);

    std::vector<std::string> pid_order;
    std::unordered_map<std::string, std::vector<InputLineage>> groups;

    std::string pid;
    u64 lim = 0;
    int ns = 0;
    while (std::cin >> pid >> lim >> ns) {
        InputLineage rec;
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
        rec.prog.prog.resize(L);
        rec.prog.ops.resize(L);
        for (int i = 0; i < L; ++i) {
            std::string op_s;
            int a = 0, b = 0, d = 0;
            std::cin >> op_s >> a >> b >> d;
            rec.prog.ops[i] = op_s.empty() ? '+' : op_s[0];
            rec.prog.prog[i] = {0, a, b, d};
        }
        if (!groups.count(pid)) pid_order.push_back(pid);
        groups[pid].push_back(std::move(rec));
    }

    for (const auto &id : pid_order) {
        auto &recs = groups[id];
        if (recs.empty()) continue;

        LIMIT = recs[0].limit;
        STARTS = recs[0].starts;
        TARGETS = recs[0].targets;
        TSET.clear();
        for (u64 t : TARGETS) TSET.insert(t);

        std::vector<ProgRec> lineages;
        for (auto &r : recs) {
            if (verifyProg(r.prog)) lineages.push_back(std::move(r.prog));
        }
        if (lineages.empty()) {
            std::fprintf(stderr, "shmod %s ERROR: no valid input lineage\n", id.c_str());
            continue;
        }
        std::stable_sort(lineages.begin(), lineages.end(), [](const ProgRec &a, const ProgRec &b) {
            return a.size() < b.size();
        });

        ProgRec global_best = lineages[0];
        size_t init_best_len = global_best.size();
        RoundStats st;
        double t_start = nowSec();

        int K = (int)lineages.size();
        if (K == 1) {
            runLineageSearch(lineages[0], {}, global_best, secs, max_mod_cands, top_eval, st);
        } else {
            double primary_secs = secs * 0.60;
            double alt_secs = (secs * 0.40) / (double)(K - 1);
            std::vector<ProgRec> alts(lineages.begin() + 1, lineages.end());
            runLineageSearch(lineages[0], alts, global_best, primary_secs, max_mod_cands, top_eval, st);
            for (int k = 1; k < K; ++k) {
                runLineageSearch(lineages[k], {}, global_best, alt_secs, max_mod_cands, top_eval, st);
            }
        }

        double elapsed = nowSec() - t_start;
        if (!verifyProg(global_best)) global_best = lineages[0];

        std::fprintf(
            stderr,
            "shmod %s lineages=%d start=%zu best=%zu gain=%zd rounds=%ld candD=%ld "
            "pA_hit=%ld pA_multi=%ld pB_up=%ld evals=%ld strict=%ld neut=%ld esc=%ld "
            "sched_fail=%ld(strict=%ld) resets=%ld time=%.2fs\n",
            id.c_str(), K, init_best_len, global_best.size(),
            (ssize_t)init_best_len - (ssize_t)global_best.size(),
            st.rounds, st.candD_total, st.passA_hits, st.passA_multi, st.passB_upgraded,
            st.exact_evals, st.strict_acc, st.neutral_acc, st.escape_acc,
            st.sched_fail, st.strict_sched_fail, st.resets, elapsed
        );

        std::printf("%s %zu", id.c_str(), global_best.size());
        for (size_t k = 0; k < global_best.size(); ++k) {
            std::printf(" %c %d %d %d",
                        global_best.ops[k],
                        global_best.prog[k][1],
                        global_best.prog[k][2],
                        global_best.prog[k][3]);
        }
        std::printf("\n");
        std::fflush(stdout);
    }

    return 0;
}
