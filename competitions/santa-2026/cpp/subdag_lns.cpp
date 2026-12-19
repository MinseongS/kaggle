// Santa 2026 — Live<=48 Convex Sub-DAG Multi-Output Resynthesis LNS (bin/subdag_lns)
//
// Maintains a 100% verified 48-register straight-line program at every step.
// Alternates 50:50 between contiguous windows (Mode A) and non-contiguous convex
// Sub-DAG windows (Mode B) with exact O(L) linear register allocation across cuts,
// exact Live<=48 boundary extraction, duplicate exit-register merging, suffix
// register bijection (sigma), hierarchical multi-output resynthesis (1-op, 2-op,
// balanced (2+2) P1oP1 trees, depth-3 chains), shared Hitting-DAG branch-and-bound,
// in-window 48-register scheduling (greedy + exact subset-memoized backtracking),
// pin-eviction 1-op rematerialization under regwall pressure, and exact reverse
// register-liveness dead-code elimination.
//
// CLI (100% compatible with bin/walk & bin/vwalk):
//   bin/subdag_lns <secs> <seed> [max_k=9] [flat_prob=0.25] [stag_reset=400]
//   VW_CPU=1 uses clock_gettime(CLOCK_PROCESS_CPUTIME_ID).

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
static constexpr int MAX_INSTR = 4096;

static u64 LIMIT = 0;
static std::vector<u64> STARTS;
static std::vector<u64> TARGETS;
static std::vector<u64> NONSTART_TARGETS;
static std::unordered_map<u64, int> TARGET_ID;
static std::mt19937_64 rng(1);

static const bool USECPU = (std::getenv("VW_CPU") && std::atoi(std::getenv("VW_CPU")) != 0);

static inline double cpuNow() {
    timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline bool apply_op(char op, u64 a, u64 b, u64 &out) {
    switch (op) {
        case '+': {
            u64 s = a + b;
            if (s < a || s > LIMIT) return false;
            out = s;
            return true;
        }
        case '-': {
            if (a <= b) return false;
            out = a - b;
            return true;
        }
        case '*': {
            u128 p = (u128)a * (u128)b;
            if (p > (u128)LIMIT) return false;
            out = (u64)p;
            return true;
        }
        case '/': {
            if (b == 0 || a % b != 0) return false;
            out = a / b;
            return true;
        }
    }
    return false;
}

// All (y, op, xFirst) such that (xFirst ? x op y : y op x) == t with 1 <= y <= LIMIT.
struct Inv {
    u64 y;
    char op;
    bool xFirst;
};

static inline int invs(u64 t, u64 x, Inv *o) {
    int n = 0;
    if (t > x) o[n++] = {t - x, '+', true};
    if (x > t) o[n++] = {x - t, '-', true};
    if (t + x > t && t + x <= LIMIT) o[n++] = {t + x, '-', false};
    if (x > 1 && t % x == 0) o[n++] = {t / x, '*', true};
    if (x % t == 0 && x / t > 1) o[n++] = {x / t, '/', true};
    if (x > 1) {
        u128 p = (u128)t * (u128)x;
        if (p <= (u128)LIMIT) o[n++] = {(u64)p, '/', false};
    }
    return n;
}

static inline bool isqrt_exact(u64 x, u64 &root) {
    if (x == 0) return false;
    u64 r = (u64)std::sqrt((long double)x);
    while ((u128)(r + 1) * (u128)(r + 1) <= (u128)x) ++r;
    while ((u128)r * (u128)r > (u128)x) --r;
    if ((u128)r * (u128)r == (u128)x) {
        root = r;
        return true;
    }
    return false;
}

// Fast open-addressing u64 -> int hash map with O(1) generation reset.
struct HMap {
    std::vector<u64> k;
    std::vector<int> v;
    std::vector<uint32_t> g;
    uint32_t gen = 1;
    size_t mask = 0;

    void reset(size_t cap) {
        size_t n = 16;
        while (n < cap * 2) n <<= 1;
        if (n > k.size()) {
            k.assign(n, 0);
            v.assign(n, 0);
            g.assign(n, 0);
            gen = 1;
        } else {
            ++gen;
            if (gen == 0) {
                std::fill(g.begin(), g.end(), 0);
                gen = 1;
            }
        }
        mask = k.size() - 1;
    }

    static inline size_t hash_u64(u64 x) {
        x ^= x >> 31;
        x *= 0x9E3779B97F4A7C15ULL;
        x ^= x >> 29;
        return (size_t)x;
    }

    inline int get(u64 key) const {
        if (k.empty()) return -1;
        size_t i = hash_u64(key) & mask;
        while (g[i] == gen) {
            if (k[i] == key) return v[i];
            i = (i + 1) & mask;
        }
        return -1;
    }

    inline bool put(u64 key, int val) {
        size_t i = hash_u64(key) & mask;
        while (g[i] == gen) {
            if (k[i] == key) return false;
            i = (i + 1) & mask;
        }
        g[i] = gen;
        k[i] = key;
        v[i] = val;
        return true;
    }

    inline int &upsert(u64 key, int init_val) {
        size_t i = hash_u64(key) & mask;
        while (g[i] == gen) {
            if (k[i] == key) return v[i];
            i = (i + 1) & mask;
        }
        g[i] = gen;
        k[i] = key;
        v[i] = init_val;
        return v[i];
    }
};

struct Instr {
    char op;
    uint8_t a, b, d;
};
using Prog = std::vector<Instr>;

static inline int target_idx(u64 v) {
    auto it = TARGET_ID.find(v);
    return it == TARGET_ID.end() ? -1 : it->second;
}

// Strict replica of src/santa/verify.py check()
static bool verify_prog(const Prog &P) {
    if ((int)P.size() > MAX_INSTR) return false;
    u64 R[NR] = {0};
    bool valid[NR] = {false};
    int ns = (int)STARTS.size();
    for (int i = 0; i < ns; ++i) {
        R[i] = STARTS[i];
        valid[i] = true;
    }
    int nt = (int)NONSTART_TARGETS.size();
    std::vector<uint8_t> hit(nt, 0);
    int rem = nt;
    for (const auto &ins : P) {
        if (ins.a >= NR || ins.b >= NR || ins.d >= NR) return false;
        if (!valid[ins.a] || !valid[ins.b]) return false;
        u64 out = 0;
        if (!apply_op(ins.op, R[ins.a], R[ins.b], out)) return false;
        if (out == 0 || out > LIMIT) return false;
        R[ins.d] = out;
        valid[ins.d] = true;
        int tid = target_idx(out);
        if (tid >= 0 && !hit[tid]) {
            hit[tid] = 1;
            --rem;
        }
    }
    return rem == 0;
}

// Exact O(L) reverse register-liveness dead-code elimination without register reallocation.
static int prune_dead(Prog &P) {
    int L = (int)P.size();
    if (L == 0) return 0;
    u64 R[NR] = {0};
    int ns = (int)STARTS.size();
    for (int i = 0; i < ns; ++i) R[i] = STARTS[i];

    int nt = (int)NONSTART_TARGETS.size();
    std::vector<int> target_rem(nt, 0);
    std::vector<int> ins_tid(L, -1);

    for (int t = 0; t < L; ++t) {
        u64 out = 0;
        apply_op(P[t].op, R[P[t].a], R[P[t].b], out);
        R[P[t].d] = out;
        int tid = target_idx(out);
        ins_tid[t] = tid;
        if (tid >= 0) target_rem[tid]++;
    }

    bool reg_needed[NR] = {false};
    std::vector<uint8_t> target_cov(nt, 0);
    std::vector<uint8_t> keep(L, 0);
    int kept = 0;

    for (int t = L - 1; t >= 0; --t) {
        int tid = ins_tid[t];
        if (tid >= 0) target_rem[tid]--;
        bool need = reg_needed[P[t].d];
        if (!need && tid >= 0 && !target_cov[tid] && target_rem[tid] == 0) {
            need = true;
        }
        if (need) {
            keep[t] = 1;
            ++kept;
            if (tid >= 0) target_cov[tid] = 1;
            reg_needed[P[t].d] = false;
            reg_needed[P[t].a] = true;
            reg_needed[P[t].b] = true;
        }
    }

    if (kept == L) return 0;
    Prog Q;
    Q.reserve(kept);
    for (int t = 0; t < L; ++t) {
        if (keep[t]) Q.push_back(P[t]);
    }
    P.swap(Q);
    return L - kept;
}

// Per-program analysis for window selection and Mode B def-use DAG.
struct ProgInfo {
    int L = 0;
    int ns = 0;
    // Producer ID: 0..ns-1 for starts, ns+t for instruction t
    std::vector<int> src_a, src_b;
    std::vector<int> out_deg;      // def-use out-degree for instruction t
    std::vector<int> live_cnt;     // register pressure at step t
    std::vector<int> par0, par1;   // instruction parent indices (-1 if start)
    std::vector<std::vector<int>> children;
};

static void analyze_prog(const Prog &P, ProgInfo &I) {
    int L = (int)P.size();
    int ns = (int)STARTS.size();
    I.L = L;
    I.ns = ns;
    I.src_a.resize(L);
    I.src_b.resize(L);
    I.out_deg.assign(L, 0);
    I.live_cnt.assign(L, 0);
    I.par0.assign(L, -1);
    I.par1.assign(L, -1);
    I.children.assign(L, {});

    int last_def[NR];
    for (int r = 0; r < NR; ++r) last_def[r] = -1;
    for (int i = 0; i < ns; ++i) last_def[i] = i;

    for (int t = 0; t < L; ++t) {
        int pa = last_def[P[t].a];
        int pb = last_def[P[t].b];
        I.src_a[t] = pa;
        I.src_b[t] = pb;
        if (pa >= ns) {
            int u = pa - ns;
            I.par0[t] = u;
            I.children[u].push_back(t);
            I.out_deg[u]++;
        }
        if (pb >= ns && pb != pa) {
            int u = pb - ns;
            I.par1[t] = u;
            I.children[u].push_back(t);
            I.out_deg[u]++;
        }
        last_def[P[t].d] = ns + t;
    }

    uint64_t live_after = 0;
    for (int t = L - 1; t >= 0; --t) {
        uint64_t live_before = (live_after & ~(1ULL << P[t].d)) | (1ULL << P[t].a) | (1ULL << P[t].b);
        int ca = __builtin_popcountll(live_after | (1ULL << P[t].d));
        int cb = __builtin_popcountll(live_before);
        I.live_cnt[t] = std::max(ca, cb);
        live_after = live_before;
    }
}

// Exact O(L) linear register allocation for a fixed topological ordering of instructions.
// Returns true iff peak live registers <= NR, populating out_prog and reporting |P_pin| at W boundary.
static bool linear_alloc_order(
    const Prog &P,
    const ProgInfo &I,
    const std::vector<int> &P_idx,
    const std::vector<int> &W_idx,
    const std::vector<int> &S_idx,
    Prog &out_prefix,
    Prog &out_W,
    Prog &out_suffix,
    int &out_pin_cnt,
    int &out_W_peak) {
    int L = I.L;
    int ns = I.ns;
    int p_len = (int)P_idx.size();
    int w_len = (int)W_idx.size();
    int s_len = (int)S_idx.size();
    int n_prod = ns + L;

    std::vector<int> order;
    order.reserve(L);
    order.insert(order.end(), P_idx.begin(), P_idx.end());
    order.insert(order.end(), W_idx.begin(), W_idx.end());
    order.insert(order.end(), S_idx.begin(), S_idx.end());

    std::vector<int> last_use(n_prod, -1);
    std::vector<int> def_pos(n_prod, -1);
    for (int i = 0; i < ns; ++i) def_pos[i] = -1;
    for (int pos = 0; pos < L; ++pos) {
        int t = order[pos];
        def_pos[ns + t] = pos;
        int sa = I.src_a[t];
        int sb = I.src_b[t];
        if (sa >= 0) last_use[sa] = pos;
        if (sb >= 0) last_use[sb] = pos;
    }

    int pin_cnt = 0;
    for (int id = 0; id < n_prod; ++id) {
        if (def_pos[id] < p_len && last_use[id] >= p_len + w_len) {
            ++pin_cnt;
        }
    }

    std::vector<int> reg_of(n_prod, -1);
    uint64_t free_mask = (1ULL << NR) - 1ULL;
    for (int i = 0; i < ns; ++i) {
        reg_of[i] = i;
        if (last_use[i] >= 0) {
            free_mask &= ~(1ULL << i);
        }
    }

    out_prefix.clear();
    out_W.clear();
    out_suffix.clear();
    out_prefix.reserve(p_len);
    out_W.reserve(w_len);
    out_suffix.reserve(s_len);

    int w_peak = 0;
    for (int pos = 0; pos < L; ++pos) {
        int t = order[pos];
        int sa = I.src_a[t];
        int sb = I.src_b[t];
        int ra = reg_of[sa];
        int rb = reg_of[sb];
        if (ra < 0 || rb < 0) return false;
        if (last_use[sa] == pos) free_mask |= (1ULL << ra);
        if (sb != sa && last_use[sb] == pos) free_mask |= (1ULL << rb);
        if (free_mask == 0) return false;
        int d = __builtin_ctzll(free_mask);
        free_mask &= ~(1ULL << d);
        int live_now = NR - __builtin_popcountll(free_mask);
        if (pos >= p_len && pos < p_len + w_len) {
            if (live_now > w_peak) w_peak = live_now;
        }
        reg_of[ns + t] = d;
        Instr ins{P[t].op, (uint8_t)ra, (uint8_t)rb, (uint8_t)d};
        if (pos < p_len) out_prefix.push_back(ins);
        else if (pos < p_len + w_len) out_W.push_back(ins);
        else out_suffix.push_back(ins);

        if (last_use[ns + t] < 0) {
            free_mask |= (1ULL << d);
        }
    }

    out_pin_cnt = pin_cnt;
    out_W_peak = w_peak;
    return true;
}

static bool extract_mode_A(const Prog &P, const ProgInfo &I, int max_k,
                           Prog &Prefix, Prog &W, Prog &Suffix) {
    int L = (int)P.size();
    int hi_k = std::min(max_k, L);
    if (hi_k < 3) return false;
    int k = 3 + (int)(rng() % (hi_k - 2));
    int npos = L - k + 1;

    // Weight windows overlapping high-pressure or shared backbone nodes by 2x.
    std::vector<int> pref_hot(L + 1, 0);
    for (int t = 0; t < L; ++t) {
        int hot = (I.live_cnt[t] >= 45 || I.out_deg[t] >= 2) ? 1 : 0;
        pref_hot[t + 1] = pref_hot[t] + hot;
    }
    int tot_w = 0;
    std::vector<int> wt(npos);
    for (int a = 0; a < npos; ++a) {
        wt[a] = (pref_hot[a + k] - pref_hot[a] > 0) ? 2 : 1;
        tot_w += wt[a];
    }
    int r = (int)(rng() % tot_w);
    int a = 0;
    for (; a < npos; ++a) {
        r -= wt[a];
        if (r < 0) break;
    }
    if (a >= npos) a = npos - 1;

    Prefix.assign(P.begin(), P.begin() + a);
    W.assign(P.begin() + a, P.begin() + a + k);
    Suffix.assign(P.begin() + a + k, P.end());
    return true;
}

static bool extract_mode_B(const Prog &P, const ProgInfo &I, int max_k,
                           Prog &Prefix, Prog &W, Prog &Suffix) {
    int L = I.L;
    if (L < 4) return false;

    // Seed selection weighted 2x for shared backbone or high-pressure nodes.
    int tot_w = 0;
    std::vector<int> wt(L);
    for (int t = 0; t < L; ++t) {
        wt[t] = (I.out_deg[t] >= 2 || I.live_cnt[t] >= 45) ? 2 : 1;
        tot_w += wt[t];
    }
    int r = (int)(rng() % tot_w);
    int seed = 0;
    for (; seed < L; ++seed) {
        r -= wt[seed];
        if (r < 0) break;
    }
    if (seed >= L) seed = L - 1;

    int target_sz = 3 + (int)(rng() % std::max(1, std::min(7, std::min(max_k, L)) - 2));
    std::vector<uint8_t> in_S(L, 0);
    std::vector<int> S_nodes;
    S_nodes.reserve(target_sz);
    in_S[seed] = 1;
    S_nodes.push_back(seed);

    std::vector<int> cands;
    std::vector<uint8_t> seen(L, 0);
    for (int step = 1; step < target_sz; ++step) {
        cands.clear();
        for (int u : S_nodes) {
            auto try_add = [&](int x) {
                if (x >= 0 && !in_S[x] && !seen[x]) {
                    seen[x] = 1;
                    cands.push_back(x);
                }
            };
            // Parents
            int p0 = I.par0[u], p1 = I.par1[u];
            try_add(p0);
            try_add(p1);
            // Children
            for (int ch : I.children[u]) try_add(ch);
            // Siblings (other children of parents, other parents of children)
            if (p0 >= 0) {
                for (int sib : I.children[p0]) try_add(sib);
            }
            if (p1 >= 0) {
                for (int sib : I.children[p1]) try_add(sib);
            }
            for (int ch : I.children[u]) {
                try_add(I.par0[ch]);
                try_add(I.par1[ch]);
            }
        }
        for (int x : cands) seen[x] = 0;
        if (cands.empty()) break;
        int pick = cands[rng() % cands.size()];
        in_S[pick] = 1;
        S_nodes.push_back(pick);
    }

    // Exact convex closure W = Anc(S) ∩ Desc(S)
    std::vector<uint8_t> in_desc = in_S;
    for (int t = 0; t < L; ++t) {
        if (!in_desc[t]) {
            if ((I.par0[t] >= 0 && in_desc[I.par0[t]]) ||
                (I.par1[t] >= 0 && in_desc[I.par1[t]])) {
                in_desc[t] = 1;
            }
        }
    }
    std::vector<uint8_t> in_anc = in_S;
    for (int t = L - 1; t >= 0; --t) {
        if (in_anc[t]) {
            if (I.par0[t] >= 0) in_anc[I.par0[t]] = 1;
            if (I.par1[t] >= 0) in_anc[I.par1[t]] = 1;
        }
    }

    std::vector<int> W_idx, AncW, DescW, F;
    W_idx.reserve(max_k);
    AncW.reserve(L);
    DescW.reserve(L);
    F.reserve(L);
    for (int t = 0; t < L; ++t) {
        if (in_anc[t] && in_desc[t]) W_idx.push_back(t);
        else if (in_anc[t]) AncW.push_back(t);
        else if (in_desc[t]) DescW.push_back(t);
        else F.push_back(t);
    }

    int k = (int)W_idx.size();
    if (k < 3 || k > max_k) return false;

    int cuts[4] = {W_idx.front(), W_idx[k / 2], W_idx.back(), W_idx.back() + 1};
    int best_pin = 1 << 30;
    int best_peak = 1 << 30;
    Prog best_P, best_W, best_S;
    bool found = false;

    std::vector<int> P_idx, S_idx;
    P_idx.reserve(L);
    S_idx.reserve(L);

    for (int ci = 0; ci < 4; ++ci) {
        int c = cuts[ci];
        bool dup = false;
        for (int prev = 0; prev < ci; ++prev) {
            if (cuts[prev] == c) {
                dup = true;
                break;
            }
        }
        if (dup) continue;

        P_idx.clear();
        S_idx.clear();
        // Merge sorted AncW and {x in F : x < c}
        size_t ia = 0, if_ = 0;
        while (ia < AncW.size() && if_ < F.size() && F[if_] < c) {
            if (AncW[ia] < F[if_]) P_idx.push_back(AncW[ia++]);
            else P_idx.push_back(F[if_++]);
        }
        while (ia < AncW.size()) P_idx.push_back(AncW[ia++]);
        while (if_ < F.size() && F[if_] < c) P_idx.push_back(F[if_++]);

        // Merge sorted DescW and {x in F : x >= c}
        size_t id = 0;
        while (id < DescW.size() && if_ < F.size()) {
            if (DescW[id] < F[if_]) S_idx.push_back(DescW[id++]);
            else S_idx.push_back(F[if_++]);
        }
        while (id < DescW.size()) S_idx.push_back(DescW[id++]);
        while (if_ < F.size()) S_idx.push_back(F[if_++]);

        Prog cand_P, cand_W, cand_S;
        int pin_cnt = 0, w_peak = 0;
        if (linear_alloc_order(P, I, P_idx, W_idx, S_idx, cand_P, cand_W, cand_S, pin_cnt, w_peak)) {
            if (!found || pin_cnt < best_pin || (pin_cnt == best_pin && w_peak < best_peak)) {
                found = true;
                best_pin = pin_cnt;
                best_peak = w_peak;
                best_P.swap(cand_P);
                best_W.swap(cand_W);
                best_S.swap(cand_S);
            }
        }
    }

    if (!found) return false;
    Prefix.swap(best_P);
    W.swap(best_W);
    Suffix.swap(best_S);
    return true;
}

// Boundary representation for a window split (Prefix, W, Suffix)
struct Boundary {
    u64 R_in[NR] = {0};
    bool valid_in[NR] = {false};
    u64 R_after_W[NR] = {0};

    std::vector<u64> L_in;          // distinct values present in R_in
    std::vector<int> L_in_reg;      // canonical register in R_in for L_in[i]

    std::vector<int> U_exit;        // exit registers read before write in Suffix (all distinct values)
    std::vector<u64> V_out;         // R_after_W[U_exit[i]] (all distinct)

    std::vector<u64> T_win;         // transient targets not produced in starts/Prefix/Suffix
    std::vector<u64> P_pin;         // L_in ∩ V_out
    std::vector<u64> V_req;         // (V_out \ L_in) ∪ (T_win \ L_in), deduplicated
    std::vector<uint8_t> req_is_out; // true iff V_req[i] in V_out

    std::vector<u64> orig_W_vals;   // values computed by W
    int orig_peak_live = 0;
};

struct ScratchTables {
    HMap vals_prefix;
    HMap vals_suffix;
    HMap l_in_map;
    HMap v_out_map;
    HMap v_req_map;
    HMap p1_map;
    HMap w_seen;
    HMap h_freq;
    HMap orig_w_map;
};

static bool extract_boundary(const Prog &Prefix, const Prog &W, Prog &Suffix,
                             Boundary &B, ScratchTables &ST) {
    int ns = (int)STARTS.size();
    std::fill(B.R_in, B.R_in + NR, 0ULL);
    std::fill(B.valid_in, B.valid_in + NR, false);
    ST.vals_prefix.reset(Prefix.size() + ns + 16);

    for (int i = 0; i < ns; ++i) {
        B.R_in[i] = STARTS[i];
        B.valid_in[i] = true;
        ST.vals_prefix.put(STARTS[i], 1);
    }
    for (const auto &ins : Prefix) {
        u64 out = 0;
        if (!B.valid_in[ins.a] || !B.valid_in[ins.b] || !apply_op(ins.op, B.R_in[ins.a], B.R_in[ins.b], out)) {
            return false;
        }
        B.R_in[ins.d] = out;
        B.valid_in[ins.d] = true;
        ST.vals_prefix.put(out, 1);
    }

    // Simulate W
    u64 R[NR];
    bool valid[NR];
    std::memcpy(R, B.R_in, sizeof(R));
    std::memcpy(valid, B.valid_in, sizeof(valid));
    B.orig_W_vals.clear();
    B.orig_W_vals.reserve(W.size());
    ST.orig_w_map.reset(W.size() + 16);

    for (const auto &ins : W) {
        u64 out = 0;
        if (!valid[ins.a] || !valid[ins.b] || !apply_op(ins.op, R[ins.a], R[ins.b], out)) {
            return false;
        }
        R[ins.d] = out;
        valid[ins.d] = true;
        B.orig_W_vals.push_back(out);
        ST.orig_w_map.put(out, 1);
    }
    std::memcpy(B.R_after_W, R, sizeof(R));

    // Simulate Suffix, find U_exit and first-write indices fw[r]
    int slen = (int)Suffix.size();
    int fw[NR];
    bool read_bw[NR] = {false};
    for (int r = 0; r < NR; ++r) fw[r] = slen;

    ST.vals_suffix.reset(Suffix.size() + 16);
    for (int idx = 0; idx < slen; ++idx) {
        const auto &ins = Suffix[idx];
        if (fw[ins.a] == slen) read_bw[ins.a] = true;
        if (fw[ins.b] == slen) read_bw[ins.b] = true;
        if (fw[ins.d] == slen) fw[ins.d] = idx;
        u64 out = 0;
        if (!valid[ins.a] || !valid[ins.b] || !apply_op(ins.op, R[ins.a], R[ins.b], out)) {
            return false;
        }
        R[ins.d] = out;
        valid[ins.d] = true;
        ST.vals_suffix.put(out, 1);
    }

    // Deduplicate exit registers with identical values using argmax fw[r].
    // For any r2 != r_keep with the same value, fw[r2] < fw[r_keep] (or both == slen),
    // so replacing pre-write reads of r2 with r_keep in Suffix[0..min(fw[r2], slen-1)] is always exact.
    int keep_reg_for[NR];
    for (int r = 0; r < NR; ++r) keep_reg_for[r] = r;
    bool active_exit[NR] = {false};
    for (int r = 0; r < NR; ++r) active_exit[r] = read_bw[r];

    for (int r = 0; r < NR; ++r) {
        if (!active_exit[r]) continue;
        u64 v = B.R_after_W[r];
        int best_r = r;
        for (int r2 = r + 1; r2 < NR; ++r2) {
            if (active_exit[r2] && B.R_after_W[r2] == v) {
                if (fw[r2] > fw[best_r]) best_r = r2;
            }
        }
        for (int r2 = r; r2 < NR; ++r2) {
            if (active_exit[r2] && B.R_after_W[r2] == v && r2 != best_r) {
                int stop = std::min(fw[r2], slen - 1);
                for (int idx = 0; idx <= stop; ++idx) {
                    if (Suffix[idx].a == r2) Suffix[idx].a = (uint8_t)best_r;
                    if (Suffix[idx].b == r2) Suffix[idx].b = (uint8_t)best_r;
                }
                active_exit[r2] = false;
            }
        }
    }

    B.U_exit.clear();
    B.V_out.clear();
    ST.v_out_map.reset(64);
    uint64_t exit_mask = 0;
    for (int r = 0; r < NR; ++r) {
        if (active_exit[r]) {
            B.U_exit.push_back(r);
            B.V_out.push_back(B.R_after_W[r]);
            ST.v_out_map.put(B.R_after_W[r], (int)B.V_out.size() - 1);
            exit_mask |= (1ULL << r);
        }
    }

    // Compute exact orig_peak_live inside W matching scheduler definition
    uint64_t live = exit_mask;
    int peak = __builtin_popcountll(live);
    for (int t = (int)W.size() - 1; t >= 0; --t) {
        const auto &ins = W[t];
        int after_with_d = __builtin_popcountll(live | (1ULL << ins.d));
        if (after_with_d > peak) peak = after_with_d;
        live = (live & ~(1ULL << ins.d)) | (1ULL << ins.a) | (1ULL << ins.b);
        int before_cnt = __builtin_popcountll(live);
        if (before_cnt > peak) peak = before_cnt;
    }
    B.orig_peak_live = peak;

    // L_in: distinct values in R_in
    B.L_in.clear();
    B.L_in_reg.clear();
    ST.l_in_map.reset(64);
    for (int r = 0; r < NR; ++r) {
        if (B.valid_in[r]) {
            if (ST.l_in_map.get(B.R_in[r]) < 0) {
                int idx = (int)B.L_in.size();
                ST.l_in_map.put(B.R_in[r], idx);
                B.L_in.push_back(B.R_in[r]);
                B.L_in_reg.push_back(r);
            }
        }
    }

    // T_win: non-start targets not in starts/Prefix and not in Suffix
    B.T_win.clear();
    for (u64 t : NONSTART_TARGETS) {
        if (ST.vals_prefix.get(t) < 0 && ST.vals_suffix.get(t) < 0) {
            B.T_win.push_back(t);
        }
    }

    // P_pin = L_in ∩ V_out; V_req = (V_out \ L_in) ∪ (T_win \ L_in)
    B.P_pin.clear();
    B.V_req.clear();
    B.req_is_out.clear();
    ST.v_req_map.reset(32);

    for (u64 v : B.V_out) {
        if (ST.l_in_map.get(v) >= 0) {
            B.P_pin.push_back(v);
        } else {
            if (ST.v_req_map.put(v, (int)B.V_req.size())) {
                B.V_req.push_back(v);
                B.req_is_out.push_back(1);
            }
        }
    }
    for (u64 t : B.T_win) {
        if (ST.l_in_map.get(t) < 0) {
            if (ST.v_req_map.put(t, (int)B.V_req.size())) {
                B.V_req.push_back(t);
                B.req_is_out.push_back(0);
            }
        }
    }

    return true;
}

// ---------- Window DAG & 48-register Scheduler ----------
struct WinOp {
    u64 val;
    char op;
    int src_a;    // 0..NR-1 => input register; NR+u => internal op node u
    int src_b;
    bool is_out;  // must remain live until end of window
};

struct SchedResult {
    bool ok = false;
    int peak_live = 100;
    Prog prog;
    u64 R_end[NR] = {0};
    bool valid_end[NR] = {false};
};

static bool schedule_window(
    const std::vector<WinOp> &ops,
    const u64 R_in[NR],
    const bool valid_in[NR],
    uint64_t pin_reg_mask,
    SchedResult &res) {
    int m = (int)ops.size();
    res.ok = false;
    res.prog.clear();
    if (m == 0) {
        res.ok = true;
        res.peak_live = __builtin_popcountll(pin_reg_mask);
        std::memcpy(res.R_end, R_in, sizeof(res.R_end));
        std::memcpy(res.valid_end, valid_in, sizeof(res.valid_end));
        return true;
    }

    // Build dependency lists and initial operand use counts
    int total_nodes = NR + m;
    int init_uses[NR + 16];
    int init_pend[16];
    uint16_t dep_mask[16];
    std::vector<int> users[NR + 16];
    std::fill(init_uses, init_uses + total_nodes, 0);
    std::fill(init_pend, init_pend + m, 0);
    std::fill(dep_mask, dep_mask + m, 0);

    for (int u = 0; u < m; ++u) {
        int sa = ops[u].src_a;
        int sb = ops[u].src_b;
        init_uses[sa]++;
        users[sa].push_back(u);
        if (sa >= NR) {
            init_pend[u]++;
            dep_mask[u] |= (uint16_t)(1u << (sa - NR));
        }
        if (sb != sa) {
            init_uses[sb]++;
            users[sb].push_back(u);
            if (sb >= NR) {
                init_pend[u]++;
                dep_mask[u] |= (uint16_t)(1u << (sb - NR));
            }
        }
    }

    // Initial occupied input registers = pinned regs OR input regs read by >=1 op
    uint64_t init_occ = pin_reg_mask;
    for (int r = 0; r < NR; ++r) {
        if (init_uses[r] > 0) init_occ |= (1ULL << r);
    }
    uint64_t init_free = ((1ULL << NR) - 1ULL) & ~init_occ;

    int best_peak = 100;
    std::vector<int> best_order;

    // 1) 3 greedy min-live-growth passes (try 0 deterministic, tries 1-2 randomized tie-break)
    for (int tr = 0; tr < 3; ++tr) {
        int rem_uses[NR + 16];
        int pend[16];
        int reg_of[NR + 16];
        std::memcpy(rem_uses, init_uses, sizeof(int) * total_nodes);
        std::memcpy(pend, init_pend, sizeof(int) * m);
        for (int r = 0; r < NR; ++r) reg_of[r] = r;
        for (int u = 0; u < m; ++u) reg_of[NR + u] = -1;

        uint64_t free_mask = init_free;
        int peak = NR - __builtin_popcountll(free_mask);

        int ready[16];
        int nready = 0;
        for (int u = 0; u < m; ++u) {
            if (pend[u] == 0) ready[nready++] = u;
        }

        std::vector<int> order;
        order.reserve(m);
        bool ok = true;

        for (int step = 0; step < m; ++step) {
            if (nready == 0) {
                ok = false;
                break;
            }
            int best_idx = -1;
            int best_sc = 1 << 30;
            for (int k = 0; k < nready; ++k) {
                int u = ready[k];
                int sa = ops[u].src_a;
                int sb = ops[u].src_b;
                bool fa = (rem_uses[sa] == 1) && ((sa < NR) ? (((pin_reg_mask >> sa) & 1ULL) == 0) : !ops[sa - NR].is_out);
                bool fb = (sb != sa) && (rem_uses[sb] == 1) && ((sb < NR) ? (((pin_reg_mask >> sb) & 1ULL) == 0) : !ops[sb - NR].is_out);
                int freed = (int)fa + (int)fb;
                int alloc = (ops[u].is_out || rem_uses[NR + u] > 0) ? 1 : 0;
                int grow = alloc - freed;
                int sc = grow * 8 + (ops[u].is_out ? 2 : 0) + (tr ? (int)(rng() % 5) : 0);
                if (sc < best_sc) {
                    best_sc = sc;
                    best_idx = k;
                }
            }

            int u = ready[best_idx];
            ready[best_idx] = ready[--nready];
            int sa = ops[u].src_a;
            int sb = ops[u].src_b;
            int ra = reg_of[sa];
            int rb = reg_of[sb];

            if (--rem_uses[sa] == 0) {
                bool keep = (sa < NR) ? (((pin_reg_mask >> sa) & 1ULL) != 0) : ops[sa - NR].is_out;
                if (!keep) free_mask |= (1ULL << ra);
            }
            if (sb != sa && --rem_uses[sb] == 0) {
                bool keep = (sb < NR) ? (((pin_reg_mask >> sb) & 1ULL) != 0) : ops[sb - NR].is_out;
                if (!keep) free_mask |= (1ULL << rb);
            }
            if (free_mask == 0) {
                ok = false;
                break;
            }
            int d = __builtin_ctzll(free_mask);
            free_mask &= ~(1ULL << d);
            int live_now = NR - __builtin_popcountll(free_mask);
            if (live_now > peak) peak = live_now;

            reg_of[NR + u] = d;
            order.push_back(u);
            if (!ops[u].is_out && rem_uses[NR + u] == 0) {
                free_mask |= (1ULL << d);
            }
            for (int ch : users[NR + u]) {
                if (--pend[ch] == 0) ready[nready++] = ch;
            }
        }

        if (ok && peak < best_peak) {
            best_peak = peak;
            best_order = std::move(order);
        }
    }

    // 2) If greedy failed and m <= 10: exact subset-memoized DFS backtracking (budget 256 nodes)
    if (best_order.empty() && m <= 10) {
        // Precompute live count for each subset mask is only needed on demand.
        uint64_t user_mask[NR + 16];
        std::fill(user_mask, user_mask + total_nodes, 0ULL);
        for (int u = 0; u < m; ++u) {
            user_mask[ops[u].src_a] |= (1ULL << u);
            user_mask[ops[u].src_b] |= (1ULL << u);
        }
        uint16_t all_mask = (uint16_t)((1u << m) - 1u);
        std::vector<uint8_t> visited(1u << m, 0);
        int bt_nodes = 0;
        std::vector<int> cur_order;
        cur_order.reserve(m);
        int found_peak = 100;

        auto live_after_subset = [&](uint16_t S) -> int {
            uint16_t rem = (uint16_t)(all_mask ^ S);
            int cnt = __builtin_popcountll(pin_reg_mask);
            for (int r = 0; r < NR; ++r) {
                if (((pin_reg_mask >> r) & 1ULL) == 0 && (user_mask[r] & rem)) ++cnt;
            }
            for (int u = 0; u < m; ++u) {
                if ((S >> u) & 1u) {
                    if (ops[u].is_out || (user_mask[NR + u] & rem)) ++cnt;
                }
            }
            return cnt;
        };

        auto dfs = [&](auto &&self, uint16_t S, int cur_peak) -> bool {
            if (S == all_mask) {
                found_peak = cur_peak;
                best_order = cur_order;
                return true;
            }
            if (visited[S] || bt_nodes >= 256) return false;
            visited[S] = 1;
            ++bt_nodes;

            int live_before = live_after_subset(S);
            uint16_t rem = (uint16_t)(all_mask ^ S);

            // Collect ready ops sorted by live_mid ascending
            struct CandU {
                int u;
                int live_mid;
                int grow;
            };
            CandU ready[12];
            int nr = 0;
            for (int u = 0; u < m; ++u) {
                if (((S >> u) & 1u) == 0 && (dep_mask[u] & S) == dep_mask[u]) {
                    uint16_t rem_after = (uint16_t)(rem & ~(1u << u));
                    int sa = ops[u].src_a;
                    int sb = ops[u].src_b;
                    bool fa = ((sa < NR) ? (((pin_reg_mask >> sa) & 1ULL) == 0) : !ops[sa - NR].is_out) &&
                              ((user_mask[sa] & rem_after) == 0);
                    bool fb = (sb != sa) &&
                              ((sb < NR) ? (((pin_reg_mask >> sb) & 1ULL) == 0) : !ops[sb - NR].is_out) &&
                              ((user_mask[sb] & rem_after) == 0);
                    int live_mid = live_before - (int)fa - (int)fb;
                    if (live_mid + 1 <= NR) {
                        int alloc = (ops[u].is_out || (user_mask[NR + u] & rem_after)) ? 1 : 0;
                        ready[nr++] = {u, live_mid, alloc - (int)fa - (int)fb};
                    }
                }
            }
            std::sort(ready, ready + nr, [](const CandU &x, const CandU &y) {
                return x.grow < y.grow;
            });

            for (int k = 0; k < nr; ++k) {
                int u = ready[k].u;
                int step_peak = std::max(cur_peak, std::max(live_before, ready[k].live_mid + 1));
                cur_order.push_back(u);
                if (self(self, (uint16_t)(S | (1u << u)), step_peak)) return true;
                cur_order.pop_back();
            }
            return false;
        };

        int init_live = live_after_subset(0);
        if (init_live <= NR && dfs(dfs, 0, init_live)) {
            best_peak = found_peak;
        }
    }

    if (best_order.empty()) return false;

    // Emit concrete 48-register instructions for best_order and simulate R_end
    int rem_uses[NR + 16];
    int reg_of[NR + 16];
    std::memcpy(rem_uses, init_uses, sizeof(int) * total_nodes);
    for (int r = 0; r < NR; ++r) reg_of[r] = r;
    for (int u = 0; u < m; ++u) reg_of[NR + u] = -1;

    uint64_t free_mask = init_free;
    int peak = NR - __builtin_popcountll(free_mask);

    std::memcpy(res.R_end, R_in, sizeof(res.R_end));
    std::memcpy(res.valid_end, valid_in, sizeof(res.valid_end));
    res.prog.reserve(m);

    for (int u : best_order) {
        int sa = ops[u].src_a;
        int sb = ops[u].src_b;
        int ra = reg_of[sa];
        int rb = reg_of[sb];
        if (ra < 0 || rb < 0 || !res.valid_end[ra] || !res.valid_end[rb]) return false;

        if (--rem_uses[sa] == 0) {
            bool keep = (sa < NR) ? (((pin_reg_mask >> sa) & 1ULL) != 0) : ops[sa - NR].is_out;
            if (!keep) free_mask |= (1ULL << ra);
        }
        if (sb != sa && --rem_uses[sb] == 0) {
            bool keep = (sb < NR) ? (((pin_reg_mask >> sb) & 1ULL) != 0) : ops[sb - NR].is_out;
            if (!keep) free_mask |= (1ULL << rb);
        }
        if (free_mask == 0) return false;
        int d = __builtin_ctzll(free_mask);
        free_mask &= ~(1ULL << d);
        int live_now = NR - __builtin_popcountll(free_mask);
        if (live_now > peak) peak = live_now;

        u64 out = 0;
        if (!apply_op(ops[u].op, res.R_end[ra], res.R_end[rb], out) || out != ops[u].val) {
            return false;
        }
        res.R_end[d] = out;
        res.valid_end[d] = true;
        reg_of[NR + u] = d;
        res.prog.push_back({ops[u].op, (uint8_t)ra, (uint8_t)rb, (uint8_t)d});

        if (!ops[u].is_out && rem_uses[NR + u] == 0) {
            free_mask |= (1ULL << d);
        }
    }

    res.ok = true;
    res.peak_live = peak;
    return true;
}

// ---------- Hierarchical Multi-Output Window Synthesis ----------
struct P1Entry {
    u64 val;
    char op;
    uint8_t i, j;  // indices into L_in
};

struct OpStep {
    u64 val;
    char op;
    u64 lhs, rhs;
};

struct Cand {
    uint8_t n_help;         // 0, 1, or 2
    bool is_chain;          // true if n_help==2 and h[1] uses h[0]
    uint16_t req_mask;      // bitmask of V_req dependencies (excluding self)
    u64 h[2];               // helper values (h[0], h[1])
    uint16_t h_req_mask[2]; // V_req dependencies of each helper
    OpStep steps[3];        // steps[0..n_help-1] compute h[0..n_help-1]; steps[n_help] computes y
    int score;
};

struct SynthOutcome {
    bool has_strict = false;
    int strict_m = 1 << 30;
    int strict_peak = 100;
    Prog strict_W;
    u64 strict_R_end[NR] = {0};
    bool strict_valid_end[NR] = {false};

    bool has_flat = false;
    int flat_peak = 100;
    Prog flat_W;
    u64 flat_R_end[NR] = {0};
    bool flat_valid_end[NR] = {false};

    int sched_fails = 0;
};

static void synthesize_window(
    const u64 R_in[NR],
    const bool valid_in[NR],
    const std::vector<u64> &L_in,
    const std::vector<int> &L_in_reg,
    const std::vector<u64> &P_pin,
    const std::vector<u64> &V_req,
    const std::vector<uint8_t> &req_is_out,
    const std::vector<u64> &V_out,
    const HMap &orig_w_map,
    int orig_k,
    ScratchTables &ST,
    SynthOutcome &out) {
    out = SynthOutcome{};
    int n_req = (int)V_req.size();
    int n_in = (int)L_in.size();

    // Fast path: V_req is empty => delete entire window!
    if (n_req == 0) {
        out.has_strict = true;
        out.strict_m = 0;
        out.strict_peak = (int)P_pin.size();
        out.strict_W.clear();
        std::memcpy(out.strict_R_end, R_in, sizeof(out.strict_R_end));
        std::memcpy(out.strict_valid_end, valid_in, sizeof(out.strict_valid_end));
        return;
    }

    if (n_req > orig_k || n_req > 8) return;

    int max_helpers = orig_k - n_req;

    // Build L_in_map and V_req_map and pin_reg_mask
    ST.l_in_map.reset(n_in + 16);
    for (int i = 0; i < n_in; ++i) ST.l_in_map.put(L_in[i], i);

    ST.v_req_map.reset(n_req + 16);
    for (int i = 0; i < n_req; ++i) ST.v_req_map.put(V_req[i], i);

    uint64_t pin_reg_mask = 0;
    for (u64 v : P_pin) {
        int idx = ST.l_in_map.get(v);
        if (idx >= 0) pin_reg_mask |= (1ULL << L_in_reg[idx]);
    }

    // Build 1-step table P1(L_in)
    std::vector<P1Entry> p1_list;
    p1_list.reserve(4096);
    ST.p1_map.reset(4096);

    auto add_p1 = [&](u64 val, char op, int i, int j) {
        if (ST.l_in_map.get(val) >= 0) return;
        if (ST.p1_map.put(val, (int)p1_list.size())) {
            p1_list.push_back({val, op, (uint8_t)i, (uint8_t)j});
        }
    };

    for (int i = 0; i < n_in; ++i) {
        u64 a = L_in[i];
        u64 o = 0;
        if (apply_op('+', a, a, o)) add_p1(o, '+', i, i);
        if (apply_op('*', a, a, o)) add_p1(o, '*', i, i);
        if (a > 0) add_p1(1ULL, '/', i, i);
        for (int j = i + 1; j < n_in; ++j) {
            u64 b = L_in[j];
            if (apply_op('+', a, b, o)) add_p1(o, '+', i, j);
            if (apply_op('*', a, b, o)) add_p1(o, '*', i, j);
            if (a > b) add_p1(a - b, '-', i, j);
            else if (b > a) add_p1(b - a, '-', j, i);
            if (b > 0 && a % b == 0) add_p1(a / b, '/', i, j);
            if (a > 0 && b % a == 0) add_p1(b / a, '/', j, i);
        }
    }

    // Build combined pool L_in U V_req for operand iteration
    struct PoolVal {
        u64 v;
        int req_idx;  // -1 if L_in, else 0..n_req-1
    };
    std::vector<PoolVal> pool;
    pool.reserve(n_in + n_req);
    for (int i = 0; i < n_in; ++i) pool.push_back({L_in[i], -1});
    for (int i = 0; i < n_req; ++i) pool.push_back({V_req[i], i});

    auto lookup_pool = [&](u64 v, int &req_idx) -> bool {
        if (ST.l_in_map.get(v) >= 0) {
            req_idx = -1;
            return true;
        }
        int r = ST.v_req_map.get(v);
        if (r >= 0) {
            req_idx = r;
            return true;
        }
        return false;
    };

    // Enumerate raw hierarchical candidates D(y) for each y in V_req
    std::vector<std::vector<Cand>> D(n_req);
    Inv iv1[6], iv2[6];

    for (int yi = 0; yi < n_req; ++yi) {
        u64 y = V_req[yi];
        auto &cands = D[yi];
        cands.reserve(256);
        bool has_direct_0 = false;

        // 1) 1-op (0 helpers): from L_in U (V_req \ {y})
        for (const auto &pa : pool) {
            if (pa.req_idx == yi) continue;
            u64 a = pa.v;
            uint16_t ma = (pa.req_idx >= 0) ? (uint16_t)(1u << pa.req_idx) : 0;

            // a op a == y
            u64 o = 0;
            if (apply_op('+', a, a, o) && o == y) {
                Cand c{};
                c.n_help = 0;
                c.req_mask = ma;
                c.steps[0] = {y, '+', a, a};
                cands.push_back(c);
                if (ma == 0) has_direct_0 = true;
            }
            if (apply_op('*', a, a, o) && o == y) {
                Cand c{};
                c.n_help = 0;
                c.req_mask = ma;
                c.steps[0] = {y, '*', a, a};
                cands.push_back(c);
                if (ma == 0) has_direct_0 = true;
            }
            if (y == 1ULL && a > 0) {
                Cand c{};
                c.n_help = 0;
                c.req_mask = ma;
                c.steps[0] = {y, '/', a, a};
                cands.push_back(c);
                if (ma == 0) has_direct_0 = true;
            }

            int n1 = invs(y, a, iv1);
            for (int q = 0; q < n1; ++q) {
                u64 b = iv1[q].y;
                if (b == y) continue;
                int rb = -1;
                if (!lookup_pool(b, rb) || rb == yi) continue;
                u64 lhs = iv1[q].xFirst ? a : b;
                u64 rhs = iv1[q].xFirst ? b : a;
                if ((iv1[q].op == '+' || iv1[q].op == '*') && lhs > rhs) continue;
                uint16_t mb = (rb >= 0) ? (uint16_t)(1u << rb) : 0;
                Cand c{};
                c.n_help = 0;
                c.req_mask = (uint16_t)(ma | mb);
                c.steps[0] = {y, iv1[q].op, lhs, rhs};
                cands.push_back(c);
                if (c.req_mask == 0) has_direct_0 = true;
            }
        }

        // 2) 2-op (1 helper h0)
        if (max_helpers >= 1) {
            // 2a: h0 in P1(L_in), y = h0 op a (a in L_in U (V_req \ {y}))
            for (const auto &pa : pool) {
                if (pa.req_idx == yi) continue;
                u64 a = pa.v;
                uint16_t ma = (pa.req_idx >= 0) ? (uint16_t)(1u << pa.req_idx) : 0;
                int n1 = invs(y, a, iv1);
                for (int q = 0; q < n1; ++q) {
                    u64 z1 = iv1[q].y;
                    if (z1 == y || ST.v_req_map.get(z1) >= 0) continue;
                    int p1i = ST.p1_map.get(z1);
                    if (p1i < 0) continue;
                    const P1Entry &e = p1_list[p1i];
                    u64 lhs = iv1[q].xFirst ? a : z1;
                    u64 rhs = iv1[q].xFirst ? z1 : a;
                    Cand c{};
                    c.n_help = 1;
                    c.req_mask = ma;
                    c.h[0] = z1;
                    c.h_req_mask[0] = 0;
                    c.steps[0] = {z1, e.op, L_in[e.i], L_in[e.j]};
                    c.steps[1] = {y, iv1[q].op, lhs, rhs};
                    cands.push_back(c);
                }
            }
            // 2a-self: h0 + h0 == y or h0 * h0 == y with h0 in P1(L_in)
            if ((y & 1ULL) == 0) {
                u64 half = y >> 1;
                if (ST.v_req_map.get(half) < 0) {
                    int p1i = ST.p1_map.get(half);
                    if (p1i >= 0) {
                        const P1Entry &e = p1_list[p1i];
                        Cand c{};
                        c.n_help = 1;
                        c.h[0] = half;
                        c.steps[0] = {half, e.op, L_in[e.i], L_in[e.j]};
                        c.steps[1] = {y, '+', half, half};
                        cands.push_back(c);
                    }
                }
            }
            u64 rt = 0;
            if (isqrt_exact(y, rt) && ST.v_req_map.get(rt) < 0) {
                int p1i = ST.p1_map.get(rt);
                if (p1i >= 0) {
                    const P1Entry &e = p1_list[p1i];
                    Cand c{};
                    c.n_help = 1;
                    c.h[0] = rt;
                    c.steps[0] = {rt, e.op, L_in[e.i], L_in[e.j]};
                    c.steps[1] = {y, '*', rt, rt};
                    cands.push_back(c);
                }
            }
            // 2b: h0 = y_p op b (y_p in V_req \ {y}, b in pool), y = h0 op a
            if (n_req >= 2 && !has_direct_0) {
                int added_2b = 0;
                for (const auto &pa : pool) {
                    if (pa.req_idx == yi || added_2b >= 64) break;
                    u64 a = pa.v;
                    uint16_t ma = (pa.req_idx >= 0) ? (uint16_t)(1u << pa.req_idx) : 0;
                    int n1 = invs(y, a, iv1);
                    for (int q = 0; q < n1 && added_2b < 64; ++q) {
                        u64 h0 = iv1[q].y;
                        if (h0 == y || ST.l_in_map.get(h0) >= 0 || ST.v_req_map.get(h0) >= 0 || ST.p1_map.get(h0) >= 0) {
                            continue;
                        }
                        for (int yp = 0; yp < n_req && added_2b < 64; ++yp) {
                            if (yp == yi) continue;
                            int n2 = invs(h0, V_req[yp], iv2);
                            for (int q2 = 0; q2 < n2 && added_2b < 64; ++q2) {
                                u64 b = iv2[q2].y;
                                int rb = -1;
                                if (!lookup_pool(b, rb) || rb == yi) continue;
                                uint16_t hm = (uint16_t)((1u << yp) | (rb >= 0 ? (1u << rb) : 0));
                                Cand c{};
                                c.n_help = 1;
                                c.req_mask = (uint16_t)(ma | hm);
                                c.h[0] = h0;
                                c.h_req_mask[0] = hm;
                                c.steps[0] = {h0, iv2[q2].op,
                                              iv2[q2].xFirst ? V_req[yp] : b,
                                              iv2[q2].xFirst ? b : V_req[yp]};
                                c.steps[1] = {y, iv1[q].op,
                                              iv1[q].xFirst ? a : h0,
                                              iv1[q].xFirst ? h0 : a};
                                cands.push_back(c);
                                ++added_2b;
                            }
                        }
                    }
                }
            }
        }

        // 3) 3-op (2 helpers): only when max_helpers >= 2 and y is not directly in P1(L_in)
        if (max_helpers >= 2 && !has_direct_0) {
            // 3a: Balanced (2+2) tree: P1(L_in) op P1(L_in) == y
            int added_3a = 0;
            for (size_t idx1 = 0; idx1 < p1_list.size() && added_3a < 192; ++idx1) {
                u64 z1 = p1_list[idx1].val;
                if (z1 == y || ST.v_req_map.get(z1) >= 0) continue;
                int n1 = invs(y, z1, iv1);
                for (int q = 0; q < n1 && added_3a < 192; ++q) {
                    u64 z2 = iv1[q].y;
                    if (z2 == z1 || z2 == y || ST.v_req_map.get(z2) >= 0) continue;
                    int idx2 = ST.p1_map.get(z2);
                    if (idx2 < 0) continue;
                    if ((iv1[q].op == '+' || iv1[q].op == '*') && (size_t)idx2 < idx1) continue;
                    const P1Entry &e1 = p1_list[idx1];
                    const P1Entry &e2 = p1_list[idx2];
                    Cand c{};
                    c.n_help = 2;
                    c.is_chain = false;
                    c.req_mask = 0;
                    c.h[0] = z1;
                    c.h[1] = z2;
                    c.h_req_mask[0] = 0;
                    c.h_req_mask[1] = 0;
                    c.steps[0] = {z1, e1.op, L_in[e1.i], L_in[e1.j]};
                    c.steps[1] = {z2, e2.op, L_in[e2.i], L_in[e2.j]};
                    c.steps[2] = {y, iv1[q].op,
                                  iv1[q].xFirst ? z1 : z2,
                                  iv1[q].xFirst ? z2 : z1};
                    cands.push_back(c);
                    ++added_3a;
                }
            }

            // 3b: Depth-3 chain: ((P1(L_in) op L_in) op (L_in U V_req)) == y
            int added_3b = 0;
            int lookups_3b = 0;
            ST.w_seen.reset(512);
            for (const auto &pa : pool) {
                if (pa.req_idx == yi || added_3b >= 192 || lookups_3b >= 24000) break;
                u64 a = pa.v;
                uint16_t ma = (pa.req_idx >= 0) ? (uint16_t)(1u << pa.req_idx) : 0;
                int n1 = invs(y, a, iv1);
                for (int q = 0; q < n1 && added_3b < 192 && lookups_3b < 24000; ++q) {
                    u64 w = iv1[q].y;
                    if (w == y || ST.l_in_map.get(w) >= 0 || ST.v_req_map.get(w) >= 0 || ST.p1_map.get(w) >= 0) {
                        continue;
                    }
                    if (!ST.w_seen.put(w, 1)) continue;
                    for (int bi = 0; bi < n_in && added_3b < 192 && lookups_3b < 24000; ++bi) {
                        u64 b = L_in[bi];
                        int n2 = invs(w, b, iv2);
                        lookups_3b += n2;
                        for (int q2 = 0; q2 < n2 && added_3b < 192; ++q2) {
                            u64 z1 = iv2[q2].y;
                            if (z1 == w || z1 == y || ST.v_req_map.get(z1) >= 0) continue;
                            int p1i = ST.p1_map.get(z1);
                            if (p1i < 0) continue;
                            const P1Entry &e1 = p1_list[p1i];
                            Cand c{};
                            c.n_help = 2;
                            c.is_chain = true;
                            c.req_mask = ma;
                            c.h[0] = z1;
                            c.h[1] = w;
                            c.h_req_mask[0] = 0;
                            c.h_req_mask[1] = 0;
                            c.steps[0] = {z1, e1.op, L_in[e1.i], L_in[e1.j]};
                            c.steps[1] = {w, iv2[q2].op,
                                          iv2[q2].xFirst ? b : z1,
                                          iv2[q2].xFirst ? z1 : b};
                            c.steps[2] = {y, iv1[q].op,
                                          iv1[q].xFirst ? a : w,
                                          iv1[q].xFirst ? w : a};
                            cands.push_back(c);
                            ++added_3b;
                        }
                    }
                }
            }
        }
    }

    // Check if any output has 0 candidates -> impossible to synthesize
    for (int yi = 0; yi < n_req; ++yi) {
        if (D[yi].empty()) return;
    }

    // Count cross-output helper sharing frequency (bitmask of outputs using each helper)
    ST.h_freq.reset(2048);
    for (int yi = 0; yi < n_req; ++yi) {
        int bit = 1 << yi;
        for (const auto &c : D[yi]) {
            for (int hi = 0; hi < c.n_help; ++hi) {
                int &m = ST.h_freq.upsert(c.h[hi], 0);
                m |= bit;
            }
        }
    }

    // Score, deduplicate, and prune each D[yi] to top 64 candidates (shared-helper prioritized)
    for (int yi = 0; yi < n_req; ++yi) {
        auto &cands = D[yi];
        for (auto &c : cands) {
            int shared_bonus = 0;
            for (int hi = 0; hi < c.n_help; ++hi) {
                int fm = ST.h_freq.get(c.h[hi]);
                int cnt = (fm > 0) ? __builtin_popcount((unsigned)fm) : 1;
                if (cnt >= 2) shared_bonus += (cnt - 1);
            }
            int dep_pen = __builtin_popcount((unsigned)c.req_mask);
            // Encourage shared helpers and lower helper counts; slight bonus for balanced (2+2) trees
            int bal_bonus = (c.n_help == 2 && !c.is_chain) ? 6 : 0;
            c.score = (int)c.n_help * 100 - shared_bonus * 65 + dep_pen * 8 - bal_bonus;
        }
        std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
            if (a.score != b.score) return a.score < b.score;
            return a.n_help < b.n_help;
        });

        // Deduplicate equivalent helper sets (keep up to 2 operand variants for 0-helper)
        std::vector<Cand> kept;
        kept.reserve(64);
        int zero_cnt = 0;
        for (const auto &c : cands) {
            if (kept.size() >= 64) break;
            if (c.n_help == 0) {
                bool dup = false;
                for (const auto &k : kept) {
                    if (k.n_help == 0 && k.req_mask == c.req_mask &&
                        k.steps[0].op == c.steps[0].op &&
                        k.steps[0].lhs == c.steps[0].lhs &&
                        k.steps[0].rhs == c.steps[0].rhs) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                if (zero_cnt >= 16) continue;
                ++zero_cnt;
                kept.push_back(c);
            } else {
                u64 k0 = c.h[0];
                u64 k1 = (c.n_help == 2) ? c.h[1] : 0ULL;
                if (c.n_help == 2 && !c.is_chain && k0 > k1) std::swap(k0, k1);
                bool dup = false;
                for (const auto &k : kept) {
                    if (k.n_help == c.n_help && k.req_mask == c.req_mask) {
                        u64 j0 = k.h[0];
                        u64 j1 = (k.n_help == 2) ? k.h[1] : 0ULL;
                        if (k.n_help == 2 && !k.is_chain && j0 > j1) std::swap(j0, j1);
                        if (k0 == j0 && k1 == j1) {
                            dup = true;
                            break;
                        }
                    }
                }
                if (!dup) kept.push_back(c);
            }
        }
        cands.swap(kept);
    }

    // MRV ordering of V_req: fewest candidates first (tie-break: higher min n_help first)
    int ord[8];
    for (int i = 0; i < n_req; ++i) ord[i] = i;
    std::sort(ord, ord + n_req, [&](int a, int b) {
        if (D[a].size() != D[b].size()) return D[a].size() < D[b].size();
        int ma = D[a].empty() ? 9 : D[a][0].n_help;
        int mb = D[b].empty() ? 9 : D[b][0].n_help;
        return ma > mb;
    });

    // Shared Hitting-DAG Branch-and-Bound (budget 2000 DFS nodes)
    struct UsedHelper {
        u64 val;
        OpStep step;
        uint16_t req_mask;
    };
    std::vector<UsedHelper> used_h;
    used_h.reserve(16);
    const Cand *chosen[8] = {nullptr};
    uint16_t dep_adj[8] = {0};

    int limit_m = orig_k;
    int dfs_nodes = 0;
    constexpr int DFS_BUDGET = 2000;

    auto find_used_h = [&](u64 val) -> int {
        for (int i = 0; i < (int)used_h.size(); ++i) {
            if (used_h[i].val == val) return i;
        }
        return -1;
    };

    auto is_acyclic_add = [&](int yi, uint16_t new_deps) -> bool {
        if (new_deps == 0) return true;
        if ((new_deps >> yi) & 1u) return false;
        // BFS/DFS in dep_adj from new_deps to see if yi is reachable
        uint16_t vis = new_deps;
        uint16_t q = new_deps;
        while (q) {
            int u = __builtin_ctz((unsigned)q);
            q &= (uint16_t)(q - 1u);
            uint16_t nxt = dep_adj[u] & ~vis;
            if ((nxt >> yi) & 1u) return false;
            vis |= nxt;
            q |= nxt;
        }
        return true;
    };

    auto eval_leaf = [&]() {
        int m = n_req + (int)used_h.size();
        if (m > limit_m) return;

        // Check if m == orig_k has at least 1 new intermediate value not in original W
        bool has_new_val = false;
        for (const auto &uh : used_h) {
            if (orig_w_map.get(uh.val) < 0) {
                has_new_val = true;
                break;
            }
        }
        if (!has_new_val) {
            for (int i = 0; i < n_req; ++i) {
                if (orig_w_map.get(V_req[i]) < 0) {
                    has_new_val = true;
                    break;
                }
            }
        }
        if (m == orig_k && !has_new_val) return;

        // Build Window DAG ops (helpers + V_req)
        std::vector<WinOp> wops;
        wops.reserve(m);
        // Map value -> source id (0..NR-1 for L_in, NR + idx for internal op)
        auto get_src = [&](u64 v) -> int {
            int li = ST.l_in_map.get(v);
            if (li >= 0) return L_in_reg[li];
            for (int i = 0; i < (int)used_h.size(); ++i) {
                if (used_h[i].val == v) return NR + i;
            }
            int ri = ST.v_req_map.get(v);
            if (ri >= 0) return NR + (int)used_h.size() + ri;
            return -1;
        };

        for (int i = 0; i < (int)used_h.size(); ++i) {
            int sa = get_src(used_h[i].step.lhs);
            int sb = get_src(used_h[i].step.rhs);
            if (sa < 0 || sb < 0) return;
            wops.push_back({used_h[i].val, used_h[i].step.op, sa, sb, false});
        }
        for (int yi = 0; yi < n_req; ++yi) {
            const Cand *c = chosen[yi];
            const OpStep &st = c->steps[c->n_help];
            int sa = get_src(st.lhs);
            int sb = get_src(st.rhs);
            if (sa < 0 || sb < 0) return;
            wops.push_back({V_req[yi], st.op, sa, sb, req_is_out[yi] != 0});
        }

        // Verify acyclicity of the concrete Window DAG (Kahn's check)
        int indeg[16] = {0};
        for (int u = 0; u < m; ++u) {
            if (wops[u].src_a >= NR) indeg[u]++;
            if (wops[u].src_b >= NR && wops[u].src_b != wops[u].src_a) indeg[u]++;
        }
        int q[16], qh = 0, qt = 0;
        for (int u = 0; u < m; ++u) if (indeg[u] == 0) q[qt++] = u;
        while (qh < qt) {
            int u = q[qh++];
            for (int v = 0; v < m; ++v) {
                bool dec = false;
                if (wops[v].src_a == NR + u) dec = true;
                if (wops[v].src_b == NR + u && wops[v].src_b != wops[v].src_a) dec = true;
                if (dec && --indeg[v] == 0) q[qt++] = v;
            }
        }
        if (qt != m) return;  // cycle detected

        SchedResult sr;
        if (!schedule_window(wops, R_in, valid_in, pin_reg_mask, sr)) {
            out.sched_fails++;
            return;
        }

        // Verify all V_out values are present in R_end
        for (u64 v : V_out) {
            bool present = false;
            for (int r = 0; r < NR; ++r) {
                if (sr.valid_end[r] && sr.R_end[r] == v) {
                    present = true;
                    break;
                }
            }
            if (!present) return;
        }

        if (m < orig_k) {
            if (!out.has_strict || m < out.strict_m || (m == out.strict_m && sr.peak_live < out.strict_peak)) {
                out.has_strict = true;
                out.strict_m = m;
                out.strict_peak = sr.peak_live;
                out.strict_W = std::move(sr.prog);
                std::memcpy(out.strict_R_end, sr.R_end, sizeof(sr.R_end));
                std::memcpy(out.strict_valid_end, sr.valid_end, sizeof(sr.valid_end));
                limit_m = m - 1;
            }
        } else if (m == orig_k && has_new_val) {
            if (!out.has_flat || sr.peak_live < out.flat_peak) {
                out.has_flat = true;
                out.flat_peak = sr.peak_live;
                out.flat_W = std::move(sr.prog);
                std::memcpy(out.flat_R_end, sr.R_end, sizeof(sr.R_end));
                std::memcpy(out.flat_valid_end, sr.valid_end, sizeof(sr.valid_end));
            }
        }
    };

    auto dfs = [&](auto &&self, int depth) -> void {
        if (dfs_nodes >= DFS_BUDGET) return;
        ++dfs_nodes;

        if (depth == n_req) {
            eval_leaf();
            return;
        }

        int cur_m = n_req + (int)used_h.size();
        if (cur_m > limit_m) return;

        // Admissible lower bound: max over remaining unassigned outputs of min marginal helpers
        int max_lb = 0;
        for (int d = depth; d < n_req; ++d) {
            int yj = ord[d];
            int best_add = 3;
            for (const auto &c : D[yj]) {
                int add = 0;
                if (c.n_help == 1) {
                    add = (find_used_h(c.h[0]) >= 0) ? 0 : 1;
                } else if (c.n_help == 2) {
                    if (c.is_chain) {
                        if (find_used_h(c.h[1]) >= 0) add = 0;
                        else add = ((find_used_h(c.h[0]) >= 0) ? 0 : 1) + 1;
                    } else {
                        add = ((find_used_h(c.h[0]) >= 0) ? 0 : 1) +
                              ((find_used_h(c.h[1]) >= 0) ? 0 : 1);
                    }
                }
                if (add < best_add) {
                    best_add = add;
                    if (best_add == 0) break;
                }
            }
            if (best_add > max_lb) max_lb = best_add;
            if (cur_m + max_lb > limit_m) return;
        }

        int yi = ord[depth];
        const auto &cands = D[yi];
        int nc = (int)cands.size();

        // Try candidates ordered by marginal helper cost (0, 1, 2)
        for (int target_add = 0; target_add <= 2; ++target_add) {
            if (cur_m + target_add > limit_m) break;
            for (int ci = 0; ci < nc; ++ci) {
                if (dfs_nodes >= DFS_BUDGET) return;
                const Cand &c = cands[ci];
                int add = 0;
                bool need0 = false, need1 = false;
                uint16_t extra_req = 0;

                if (c.n_help == 1) {
                    int f0 = find_used_h(c.h[0]);
                    if (f0 >= 0) {
                        extra_req |= used_h[f0].req_mask;
                    } else {
                        add = 1;
                        need0 = true;
                    }
                } else if (c.n_help == 2) {
                    if (c.is_chain) {
                        int f1 = find_used_h(c.h[1]);
                        if (f1 >= 0) {
                            extra_req |= used_h[f1].req_mask;
                        } else {
                            need1 = true;
                            add = 1;
                            int f0 = find_used_h(c.h[0]);
                            if (f0 >= 0) {
                                extra_req |= used_h[f0].req_mask;
                            } else {
                                need0 = true;
                                add = 2;
                            }
                        }
                    } else {
                        int f0 = find_used_h(c.h[0]);
                        int f1 = find_used_h(c.h[1]);
                        if (f0 >= 0) extra_req |= used_h[f0].req_mask;
                        else { need0 = true; add++; }
                        if (f1 >= 0) extra_req |= used_h[f1].req_mask;
                        else { need1 = true; add++; }
                    }
                }

                if (add != target_add) continue;
                uint16_t total_deps = (uint16_t)(c.req_mask | extra_req);
                if (!is_acyclic_add(yi, total_deps)) continue;

                size_t prev_h = used_h.size();
                if (need0) used_h.push_back({c.h[0], c.steps[0], c.h_req_mask[0]});
                if (need1) used_h.push_back({c.h[1], c.steps[1], c.h_req_mask[1]});

                chosen[yi] = &c;
                dep_adj[yi] = total_deps;

                self(self, depth + 1);

                dep_adj[yi] = 0;
                chosen[yi] = nullptr;
                used_h.resize(prev_h);

                if (cur_m + target_add > limit_m) break;
            }
        }
    };

    dfs(dfs, 0);
}

// Build suffix bijection sigma and assemble Prefix + W_new + sigma(Suffix).
static bool build_candidate_prog(
    const Prog &Prefix,
    const Prog &W_new,
    const Prog &Suffix,
    const Boundary &B,
    const u64 R_end[NR],
    const bool valid_end[NR],
    Prog &out_prog) {
    int sigma[NR];
    bool used_dst[NR] = {false};
    for (int r = 0; r < NR; ++r) sigma[r] = -1;

    for (size_t i = 0; i < B.U_exit.size(); ++i) {
        int r_exit = B.U_exit[i];
        u64 v = B.V_out[i];
        int tau = -1;
        for (int r = 0; r < NR; ++r) {
            if (valid_end[r] && R_end[r] == v) {
                tau = r;
                break;
            }
        }
        if (tau < 0 || used_dst[tau]) return false;
        sigma[r_exit] = tau;
        used_dst[tau] = true;
    }

    int nxt = 0;
    for (int r = 0; r < NR; ++r) {
        if (sigma[r] < 0) {
            while (nxt < NR && used_dst[nxt]) ++nxt;
            if (nxt >= NR) return false;
            sigma[r] = nxt;
            used_dst[nxt] = true;
        }
    }

    out_prog.clear();
    out_prog.reserve(Prefix.size() + W_new.size() + Suffix.size());
    out_prog.insert(out_prog.end(), Prefix.begin(), Prefix.end());
    out_prog.insert(out_prog.end(), W_new.begin(), W_new.end());
    for (const auto &ins : Suffix) {
        out_prog.push_back({ins.op, (uint8_t)sigma[ins.a], (uint8_t)sigma[ins.b], (uint8_t)sigma[ins.d]});
    }
    return true;
}

// Find pins in P_pin that can be reconstructed in 1-op from OTHER pins in P_pin.
static std::vector<u64> find_evictable_pins(const std::vector<u64> &P_pin) {
    std::vector<u64> res;
    int np = (int)P_pin.size();
    if (np < 2) return res;
    HMap pset;
    pset.reset(np + 16);
    for (int i = 0; i < np; ++i) pset.put(P_pin[i], i);

    Inv iv[6];
    for (int i = 0; i < np; ++i) {
        u64 v = P_pin[i];
        bool ok = false;
        for (int j = 0; j < np && !ok; ++j) {
            if (j == i) continue;
            u64 a = P_pin[j];
            u64 o = 0;
            if ((apply_op('+', a, a, o) && o == v) ||
                (apply_op('*', a, a, o) && o == v) ||
                (v == 1ULL && a > 0)) {
                ok = true;
                break;
            }
            int n = invs(v, a, iv);
            for (int q = 0; q < n; ++q) {
                int k = pset.get(iv[q].y);
                if (k >= 0 && k != i) {
                    ok = true;
                    break;
                }
            }
        }
        if (ok) res.push_back(v);
    }
    return res;
}

int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    double secs = argc > 1 ? std::atof(argv[1]) : 10.0;
    u64 seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1ULL;
    int max_k = argc > 3 ? std::atoi(argv[3]) : 9;
    double flat_prob = argc > 4 ? std::atof(argv[4]) : 0.25;
    int stag_reset = argc > 5 ? std::atoi(argv[5]) : 400;

    if (max_k < 3) max_k = 3;
    if (max_k > 10) max_k = 10;

    rng.seed(seed * 7919ULL + 17ULL);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    ScratchTables ST;
    std::string l1, l2;
    while (std::getline(std::cin, l1) && std::getline(std::cin, l2)) {
        if (l1.empty()) continue;
        std::istringstream s1(l1), s2(l2);
        std::string id;
        s1 >> id >> LIMIT;
        int ns = 0;
        s1 >> ns;
        STARTS.assign(ns, 0);
        for (int i = 0; i < ns; ++i) s1 >> STARTS[i];
        int nt = 0;
        s1 >> nt;
        TARGETS.assign(nt, 0);
        for (int i = 0; i < nt; ++i) s1 >> TARGETS[i];

        std::unordered_set<u64> start_set(STARTS.begin(), STARTS.end());
        NONSTART_TARGETS.clear();
        TARGET_ID.clear();
        for (u64 t : TARGETS) {
            if (!start_set.count(t) && !TARGET_ID.count(t)) {
                TARGET_ID[t] = (int)NONSTART_TARGETS.size();
                NONSTART_TARGETS.push_back(t);
            }
        }

        int n = 0;
        s2 >> n;
        Prog init_prog(n);
        for (int i = 0; i < n; ++i) {
            std::string op;
            int a, b, d;
            s2 >> op >> a >> b >> d;
            init_prog[i] = {op[0], (uint8_t)a, (uint8_t)b, (uint8_t)d};
        }

        Prog best_prog = init_prog;
        Prog cur_prog = init_prog;

        if (verify_prog(cur_prog)) {
            int init_pruned = prune_dead(cur_prog);
            if (init_pruned > 0 && verify_prog(cur_prog) && cur_prog.size() < best_prog.size()) {
                best_prog = cur_prog;
            }
        }

        auto t0 = std::chrono::steady_clock::now();
        double c0 = cpuNow();

        long iters = 0;
        long modeA_cnt = 0, modeB_cnt = 0;
        long strict_acc = 0, flat_acc = 0, peak_acc = 0;
        long evict_try = 0, evict_ok = 0;
        long resets = 0;
        int stag = 0;

        ProgInfo info;
        bool info_dirty = true;
        Prog Prefix, W, Suffix, cand_prog;
        Boundary B;

        while (true) {
            if ((iters & 31) == 0) {
                double el = USECPU
                                ? (cpuNow() - c0)
                                : std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (el >= secs) break;
            }
            ++iters;

            if ((int)cur_prog.size() < 3) break;
            if (info_dirty) {
                analyze_prog(cur_prog, info);
                info_dirty = false;
            }

            // 50:50 alternation between Mode A (contiguous) and Mode B (convex Sub-DAG)
            bool use_B = ((iters & 1) == 0);
            bool extracted = false;
            if (use_B) {
                extracted = extract_mode_B(cur_prog, info, max_k, Prefix, W, Suffix);
                if (extracted) ++modeB_cnt;
            }
            if (!extracted) {
                extracted = extract_mode_A(cur_prog, info, max_k, Prefix, W, Suffix);
                if (extracted) ++modeA_cnt;
            }
            if (!extracted) continue;

            int k = (int)W.size();
            if (!extract_boundary(Prefix, W, Suffix, B, ST)) continue;

            SynthOutcome so;
            synthesize_window(B.R_in, B.valid_in, B.L_in, B.L_in_reg, B.P_pin,
                              B.V_req, B.req_is_out, B.V_out, ST.orig_w_map, k, ST, so);

            // Pin-Eviction Rematerialization when 48 - |P_pin| <= 2 and normal synthesis lacked scratch regs
            if (!so.has_strict && (NR - (int)B.P_pin.size() <= 2) &&
                (so.sched_fails > 0 || !so.has_flat)) {
                auto evictable = find_evictable_pins(B.P_pin);
                if (!evictable.empty()) {
                    std::shuffle(evictable.begin(), evictable.end(), rng);
                    int tries1 = std::min((int)evictable.size(), 4);
                    for (int ei = 0; ei < tries1 && !so.has_strict; ++ei) {
                        u64 ve = evictable[ei];
                        if ((int)B.V_req.size() + 1 > k || (int)B.V_req.size() + 1 > 8) break;
                        ++evict_try;

                        std::vector<u64> L2;
                        std::vector<int> L2r;
                        for (size_t i = 0; i < B.L_in.size(); ++i) {
                            if (B.L_in[i] != ve) {
                                L2.push_back(B.L_in[i]);
                                L2r.push_back(B.L_in_reg[i]);
                            }
                        }
                        std::vector<u64> P2;
                        for (u64 v : B.P_pin) if (v != ve) P2.push_back(v);
                        std::vector<u64> V2 = B.V_req;
                        std::vector<uint8_t> R2 = B.req_is_out;
                        V2.push_back(ve);
                        R2.push_back(1);

                        SynthOutcome so2;
                        synthesize_window(B.R_in, B.valid_in, L2, L2r, P2, V2, R2, B.V_out,
                                          ST.orig_w_map, k, ST, so2);
                        if (so2.has_strict) {
                            ++evict_ok;
                            so = std::move(so2);
                            break;
                        }
                        if (so2.has_flat && (!so.has_flat || so2.flat_peak < so.flat_peak)) {
                            ++evict_ok;
                            so.has_flat = true;
                            so.flat_peak = so2.flat_peak;
                            so.flat_W = std::move(so2.flat_W);
                            std::memcpy(so.flat_R_end, so2.flat_R_end, sizeof(so.flat_R_end));
                            std::memcpy(so.flat_valid_end, so2.flat_valid_end, sizeof(so.flat_valid_end));
                        }
                    }

                    // Try evicting 2 pins if 48 - |P_pin| <= 1 and still no strict gain
                    if (!so.has_strict && (NR - (int)B.P_pin.size() <= 1) &&
                        evictable.size() >= 2 && (int)B.V_req.size() + 2 <= std::min(k, 8)) {
                        int tries2 = std::min((int)evictable.size() - 1, 2);
                        for (int ei = 0; ei < tries2 && !so.has_strict; ++ei) {
                            u64 v1 = evictable[ei];
                            u64 v2 = evictable[ei + 1];
                            ++evict_try;

                            std::vector<u64> L2;
                            std::vector<int> L2r;
                            for (size_t i = 0; i < B.L_in.size(); ++i) {
                                if (B.L_in[i] != v1 && B.L_in[i] != v2) {
                                    L2.push_back(B.L_in[i]);
                                    L2r.push_back(B.L_in_reg[i]);
                                }
                            }
                            std::vector<u64> P2;
                            for (u64 v : B.P_pin) if (v != v1 && v != v2) P2.push_back(v);
                            std::vector<u64> V2 = B.V_req;
                            std::vector<uint8_t> R2 = B.req_is_out;
                            V2.push_back(v1);
                            R2.push_back(1);
                            V2.push_back(v2);
                            R2.push_back(1);

                            SynthOutcome so2;
                            synthesize_window(B.R_in, B.valid_in, L2, L2r, P2, V2, R2, B.V_out,
                                              ST.orig_w_map, k, ST, so2);
                            if (so2.has_strict) {
                                ++evict_ok;
                                so = std::move(so2);
                                break;
                            }
                        }
                    }
                }
            }

            if (so.has_strict) {
                if (build_candidate_prog(Prefix, so.strict_W, Suffix, B,
                                         so.strict_R_end, so.strict_valid_end, cand_prog)) {
                    prune_dead(cand_prog);
                    if (cand_prog.size() < cur_prog.size() && verify_prog(cand_prog)) {
                        cur_prog.swap(cand_prog);
                        info_dirty = true;
                        ++strict_acc;
                        if (cur_prog.size() < best_prog.size()) {
                            best_prog = cur_prog;
                            stag = 0;
                        }
                    }
                }
            } else if (so.has_flat) {
                if (build_candidate_prog(Prefix, so.flat_W, Suffix, B,
                                         so.flat_R_end, so.flat_valid_end, cand_prog)) {
                    prune_dead(cand_prog);
                    if (cand_prog.size() < cur_prog.size() && verify_prog(cand_prog)) {
                        // Flat window enabled cascading dead-code elimination!
                        cur_prog.swap(cand_prog);
                        info_dirty = true;
                        ++strict_acc;
                        if (cur_prog.size() < best_prog.size()) {
                            best_prog = cur_prog;
                            stag = 0;
                        }
                    } else if (cand_prog.size() == cur_prog.size()) {
                        bool accept_flat = false;
                        bool peak_improved = (so.flat_peak < B.orig_peak_live);
                        if (peak_improved) {
                            accept_flat = true;
                        } else if (u01(rng) < flat_prob) {
                            accept_flat = true;
                        }
                        if (accept_flat && verify_prog(cand_prog)) {
                            cur_prog.swap(cand_prog);
                            info_dirty = true;
                            if (peak_improved) ++peak_acc;
                            else ++flat_acc;
                            ++stag;
                            if (stag >= stag_reset) {
                                cur_prog = best_prog;
                                info_dirty = true;
                                stag = 0;
                                ++resets;
                            }
                        }
                    }
                }
            }
        }

        // Final safety verification before output
        if (!verify_prog(best_prog)) {
            best_prog = init_prog;
        }

        std::fprintf(stderr,
                     "subdag_lns %s start %zu best %zu iters %ld modeA %ld modeB %ld "
                     "strict %ld peak %ld flat %ld evict %ld/%ld resets %ld\n",
                     id.c_str(), init_prog.size(), best_prog.size(), iters,
                     modeA_cnt, modeB_cnt, strict_acc, peak_acc, flat_acc,
                     evict_try, evict_ok, resets);

        std::printf("%s %zu", id.c_str(), best_prog.size());
        for (const auto &ins : best_prog) {
            std::printf(" %c %d %d %d", ins.op, (int)ins.a, (int)ins.b, (int)ins.d);
        }
        std::printf("\n");
        std::fflush(stdout);
    }

    return 0;
}
