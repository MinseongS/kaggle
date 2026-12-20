// Santa 2026 — H5-r2: Live<=48 Multi-Scale Hcub Cumulative-Gain Joint Constructor
// Builds independent-basin programs purely from (starts, targets, value_limit) — NEVER reads external solutions.
// Enforces n_live <= 48 invariant inside every beam state (zero post-hoc register scheduling, schedFail == 0).
//
// CLI: bin/hcub_construct <secs_budget> <seed> [beam_width=12] [branch_k=6] [jitter=0.35] [--multi-out K] [--resume-prefix cut_frac]
// Input (stdin):  pid limit ns s1..sns nt t1..tnt [plen op a b d ... when --resume-prefix is set]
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
#include <unordered_set>
#include <vector>

using u64 = unsigned long long;
using u128 = __uint128_t;

static constexpr int NR = 48;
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
static FlatMap<uint64_t, 32768> N1_MAP;      // value -> bitmask of targets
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

struct BeamState {
    u64 R[NR];
    uint8_t evict_prio[NR]; // 0 = immediate reuse candidate, 1 = normal
    uint16_t last_write[NR];
    uint8_t n_live;
    uint64_t U_mask;
    std::vector<Instr> prog;
    int stall;
    double best_rem_sum;
    double rank_score;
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
        std::vector<u64> vals(M, 0);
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
            vals[k] = v;
            for (int ti = 0; ti < NT; ti++) {
                if (!(start_hit & (1ULL << ti)) && TARGETS[ti] == v) {
                    hit_mask[k] |= (1ULL << ti);
                    t_count[ti]++;
                }
            }
        }
        // Backward pass: keep instruction if dest reg is live OR it is the earliest remaining producer of a still-needed target
        std::vector<uint8_t> keep(M, 0);
        bool live[NR];
        memset(live, 0, sizeof(live));
        uint64_t need = ((NT == 64) ? ~0ULL : ((1ULL << NT) - 1ULL)) & ~start_hit;
        // Track count of occurrences at indices <= k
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
        if (va > 1) tryAdd('/', ri, ri); // produces 1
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

// Build representative scale ladder R_top (up to 8 values > 1, evenly spaced in log scale)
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
        // Precompute up to 3 best scale indices per bit-length (closest to sqrt(z) and closest to z)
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
        // Piecewise convex bit-cost so balanced sqrt(t) splits beat tiny-divisor splits!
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

    // Fast O(1) check of how much extra_u alone improves psi(z) over base_psi (only 1 division!)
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
    // Additive proximity (q = 1): ONLY reward when x is genuinely close to t (|t - x| < t/2),
    // with proper bit-cost slope so 49-bit garbage never beats sqrt(t) multiplicative divisors!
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
    // Multiplicative division (1 < x <= t/2, so q >= 2)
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

// Check if value v is a useful divisor/near-base for any remaining target in U_mask
static bool isUsefulForRemaining(u64 v, uint64_t U_mask) {
    if (v <= 16) return true;
    uint64_t m = U_mask;
    while (m) {
        int ti = __builtin_ctzll(m);
        m &= m - 1;
        u64 t = TARGETS[ti];
        if (v < t && t % v == 0) return true;
        u64 diff = (t > v) ? (t - v) : (v - t);
        if (diff <= (t >> 10)) return true; // very close to another target
    }
    return false;
}

// Pick destination register for writing a new value into BeamState (strictly n_live <= 48)
static int chooseDestReg(const BeamState &S, bool &reused_evict0, int avoid1 = -1, int avoid2 = -1) {
    reused_evict0 = false;
    // If n_live >= 40 and there's an evict_prio==0 slot, reuse it immediately to prevent register bloat
    if (S.n_live >= 40) {
        for (int r = 0; r < NR; r++) {
            if (S.R[r] != 0 && S.evict_prio[r] == 0 && r != avoid1 && r != avoid2) {
                reused_evict0 = true;
                return r;
            }
        }
    }
    // Otherwise use an empty slot if available
    for (int r = 0; r < NR; r++) {
        if (S.R[r] == 0) return r;
    }
    // All 48 registers live: check evict_prio == 0 first (even if avoid1/2 — in-place overwrite is valid!)
    for (int r = 0; r < NR; r++) {
        if (S.evict_prio[r] == 0) {
            reused_evict0 = true;
            return r;
        }
    }
    // Compute utility for each register across remaining targets U_mask
    double util[NR];
    int bucket_cnt[16];
    memset(bucket_cnt, 0, sizeof(bucket_cnt));
    for (int r = 0; r < NR; r++) {
        int b = (S.R[r] <= 1) ? 0 : ((63 - __builtin_clzll(S.R[r])) >> 2);
        bucket_cnt[b]++;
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
    // Mark best divisor per remaining target (fast heuristic)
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
    int best_evict = 0;
    double lowest_u = 1e18;
    for (int r = 0; r < NR; r++) {
        u64 v = S.R[r];
        double u = 0.0;
        if (v == 1) u += 4.0;
        else if (v <= 16) u += 1.5;
        u += 5.0 * best_div_hits[r];
        int b = (v <= 1) ? 0 : ((63 - __builtin_clzll(v)) >> 2);
        if (bucket_cnt[b] == 1) u += 2.5; // preserve scale ladder coverage
        if (min_u != ~0ULL && v >= (min_u >> 1) && best_div_hits[r] == 0) {
            u -= 3.5; // large value not currently useful
        }
        u += 0.005 * S.last_write[r];
        util[r] = u;
        if (u < lowest_u) {
            lowest_u = u;
            best_evict = r;
        }
    }
    return best_evict;
}

static inline void emitInstr(BeamState &S, char op, uint8_t i, uint8_t j, uint8_t d, u64 out) {
    bool was_empty = (S.R[d] == 0);
    S.prog.push_back({op, i, j, d});
    S.R[d] = out;
    if (was_empty) S.n_live++;
    S.last_write[d] = (uint16_t)S.prog.size();
    bool hit_target = false;
    uint64_t m = S.U_mask;
    while (m) {
        int ti = __builtin_ctzll(m);
        m &= m - 1;
        if (TARGETS[ti] == out) {
            S.U_mask &= ~(1ULL << ti);
            hit_target = true;
        }
    }
    if (hit_target && S.n_live >= 40 && !isUsefulForRemaining(out, S.U_mask)) {
        S.evict_prio[d] = 0;
    } else {
        S.evict_prio[d] = 1;
    }
}

// Immediately complete any target in U that is already in R or 1-op reachable in P1(R)
static void completeImmediate(BeamState &S) {
    // First clear any target already present in R
    for (int r = 0; r < NR; r++) {
        if (S.R[r] == 0) continue;
        uint64_t m = S.U_mask;
        while (m) {
            int ti = __builtin_ctzll(m);
            m &= m - 1;
            if (TARGETS[ti] == S.R[r]) {
                S.U_mask &= ~(1ULL << ti);
                if (S.n_live >= 40 && !isUsefulForRemaining(S.R[r], S.U_mask)) {
                    S.evict_prio[r] = 0;
                }
            }
        }
    }
    if (S.U_mask == 0) return;

    std::vector<int> live_regs;
    std::vector<P1Entry> p1_list;
    u64 max_p1 = 0;
    while (S.U_mask != 0) {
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
        if (found_idx < 0) break;
        const P1Entry &e = p1_list[found_idx];
        bool reused = false;
        int d = chooseDestReg(S, reused);
        emitInstr(S, e.op, e.i, e.j, (uint8_t)d, e.val);
    }
}

// =====================================================================
// Guaranteed <=48-register Closer: P2 table + Depth<=4 MITM + Recursive q*x ± r + Binary fallback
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
    const u64 *R;
    std::vector<int> base_regs;
    std::vector<uint8_t> scratch;
    std::vector<P1Entry> p1_list;
    std::vector<std::pair<u64, int>> p1_sorted; // sorted (val, p1_idx) for fast P1*P1 search
    std::vector<u64> p2_vals;                   // sorted P2 values for fast B*P2±P2 and P1*P2±P1/P2 search
    u64 max_p1 = 0;
    u64 max_p2 = 0;
    std::vector<CNode> pool;
    ScaleLadder lad;

    static inline uint32_t packP2(int a_reg, int p1_idx, int op_code, int mode) {
        // mode: 0 = a op p1, 1 = p1 op a, 2 = p1 op p1
        return ((uint32_t)a_reg) | ((uint32_t)p1_idx << 6) | ((uint32_t)op_code << 19) | ((uint32_t)mode << 21);
    }
    static inline char opFromCode(int c) {
        static constexpr char OPS[4] = {'+', '-', '*', '/'};
        return OPS[c & 3];
    }

    void init(const BeamState &S) {
        R = S.R;
        scratch.clear();
        base_regs.clear();
        bool in_scratch[NR];
        memset(in_scratch, 0, sizeof(in_scratch));

        // 1. Empty slots first (keep >= 5 scratch/chain registers: 4 scratch + 1 prev_target reg -> up to 43 base regs!)
        constexpr size_t MIN_SCRATCH = 5;
        for (int r = 0; r < NR; r++) {
            if (S.R[r] == 0) {
                scratch.push_back((uint8_t)r);
                in_scratch[r] = true;
            }
        }
        // 2. evict_prio == 0 slots next
        for (int r = 0; r < NR && scratch.size() < MIN_SCRATCH; r++) {
            if (!in_scratch[r] && S.evict_prio[r] == 0) {
                scratch.push_back((uint8_t)r);
                in_scratch[r] = true;
            }
        }
        // 3. Lowest utility slots until we have >= MIN_SCRATCH scratch registers
        if (scratch.size() < MIN_SCRATCH) {
            std::vector<std::pair<double, int>> cand;
            int bucket_cnt[16];
            memset(bucket_cnt, 0, sizeof(bucket_cnt));
            for (int r = 0; r < NR; r++) {
                if (!in_scratch[r] && S.R[r] != 0) {
                    int b = (S.R[r] <= 1) ? 0 : ((63 - __builtin_clzll(S.R[r])) >> 2);
                    bucket_cnt[b]++;
                }
            }
            for (int r = 0; r < NR; r++) {
                if (in_scratch[r] || S.R[r] == 0) continue;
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
                if (scratch.size() >= MIN_SCRATCH) break;
                scratch.push_back((uint8_t)r);
                in_scratch[r] = true;
            }
        }

        // Build R_MAP and P1 over base_regs only (read-only during closer!)
        R_MAP.clear();
        P1_MAP.clear();
        p1_list.clear();
        max_p1 = 0;
        for (int r = 0; r < NR; r++) {
            if (!in_scratch[r] && S.R[r] != 0) {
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

        // Build sorted P1 index for fast P1*P1 ± R/P1/P2 search
        p1_sorted.resize(p1_list.size());
        for (size_t k = 0; k < p1_list.size(); k++) {
            p1_sorted[k] = {p1_list[k].val, (int)k};
        }
        std::sort(p1_sorted.begin(), p1_sorted.end());

        // Build P2_MAP over base_regs x p1_list (cap at 850,000 entries -> <= 40% load factor)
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
        int la = mkLeaf(e.i);
        int lb = mkLeaf(e.j);
        return mkOp(e.op, la, lb);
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

    // Fast exact MITM search up to max_d (<= 4), requiring regs_req <= max_regs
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
        // Depth 3a: a op p2 (regs_req = 1) — always super fast (<= 250 lookups)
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

        // Depth 3b: w1 op w2 (regs_req = 2)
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

        // Depth 4: w1 op p2 (regs_req = 2)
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

    // Fast exact 4..6 op structured search:
    //  (1) B * P2 ± R/P1 (4-5 ops via exact divisibility (t ± r) % x == 0)
    //  (2) P1 * P1 ± R/P1/P2 (4-6 ops via binary search on sorted p1_sorted)
    int searchStructuredFast(u64 t, int max_regs, int &best_ops) {
        int best_root = -1;
        if (max_regs < 2) return -1;
        int np1 = (int)p1_sorted.size();

        // (1) t = x * q ± r where x in B (0 ops), r in R (0 ops) or P1 (1 op), q in P1 (1 op) or P2 (2 ops)
        if (best_ops > 4) {
            for (int ra : base_regs) {
                u64 x = R[ra];
                if (x <= 1 || x > (t >> 1)) continue;
                // Check r in B (0 ops) -> total 3..4 ops!
                for (int rb : base_regs) {
                    u64 r = R[rb];
                    // t - r = x * q
                    if (t > r && (t - r) % x == 0) {
                        u64 q = (t - r) / x;
                        int p1i = -1;
                        uint32_t p2p = 0;
                        if (q <= max_p1 && P1_MAP.find(q, p1i) && 3 < best_ops) {
                            int nm = mkOp('*', mkP1(p1i), mkLeaf(ra));
                            int nr = mkOp('+', nm, mkLeaf(rb));
                            if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                        } else if (q <= max_p2 && P2_MAP.find(q, p2p) && 4 < best_ops) {
                            int nm = mkOp('*', mkP2(p2p), mkLeaf(ra));
                            int nr = mkOp('+', nm, mkLeaf(rb));
                            if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                        }
                    }
                    // t + r = x * q
                    if ((u128)t + r <= LIMIT && (t + r) % x == 0) {
                        u64 q = (t + r) / x;
                        int p1i = -1;
                        uint32_t p2p = 0;
                        if (q <= max_p1 && P1_MAP.find(q, p1i) && 3 < best_ops) {
                            int nm = mkOp('*', mkP1(p1i), mkLeaf(ra));
                            int nr = mkOp('-', nm, mkLeaf(rb));
                            if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                        } else if (q <= max_p2 && P2_MAP.find(q, p2p) && 4 < best_ops) {
                            int nm = mkOp('*', mkP2(p2p), mkLeaf(ra));
                            int nr = mkOp('-', nm, mkLeaf(rb));
                            if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                        }
                    }
                }
                // Check r in P1 (1 op) -> total 4..5 ops!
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
                                int nm = mkOp('*', mkP1(p1i), mkLeaf(ra));
                                int nr = mkOp('+', nm, mkP1(k));
                                if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                            } else if (q <= max_p2 && P2_MAP.find(q, p2p) && 5 < best_ops) {
                                int nm = mkOp('*', mkP2(p2p), mkLeaf(ra));
                                int nr = mkOp('+', nm, mkP1(k));
                                if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                            }
                        }
                        if ((rmod + rem == x || (rmod == 0 && rem == 0)) && (u128)t + r <= LIMIT) {
                            u64 q = (t + r) / x;
                            int p1i = -1;
                            uint32_t p2p = 0;
                            if (q <= max_p1 && P1_MAP.find(q, p1i) && 4 < best_ops) {
                                int nm = mkOp('*', mkP1(p1i), mkLeaf(ra));
                                int nr = mkOp('-', nm, mkP1(k));
                                if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                            } else if (q <= max_p2 && P2_MAP.find(q, p2p) && 5 < best_ops) {
                                int nm = mkOp('*', mkP2(p2p), mkLeaf(ra));
                                int nr = mkOp('-', nm, mkP1(k));
                                if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                            }
                        }
                    }
                }
            }
        }

        // (1b) t = x * q ± b where x in P1 (1 op), b in B (0 ops), q in P2 (2 ops) -> 5 ops total!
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
                            int nm = mkOp('*', mkP2(p2p), mkP1(k));
                            int nr = mkOp('+', nm, mkLeaf(rb));
                            if (pool[nr].regs_req <= max_regs && pool[nr].ops < best_ops) {
                                best_ops = pool[nr].ops;
                                best_root = nr;
                            }
                        }
                    }
                    if ((bmod + rem == x || (bmod == 0 && rem == 0)) && (u128)t + b <= LIMIT) {
                        u64 q = (t + b) / x;
                        uint32_t p2p = 0;
                        if (q <= max_p2 && P2_MAP.find(q, p2p)) {
                            int nm = mkOp('*', mkP2(p2p), mkP1(k));
                            int nr = mkOp('-', nm, mkLeaf(rb));
                            if (pool[nr].regs_req <= max_regs && pool[nr].ops < best_ops) {
                                best_ops = pool[nr].ops;
                                best_root = nr;
                            }
                        }
                    }
                }
                if (best_ops <= 5) break;
            }
        }

        // (2) t = p1_a * p1_b ± r where r in B (4 ops), P1 (5 ops), or P2 (6 ops)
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
                    int reg_r = -1;
                    int p1_r = -1;
                    uint32_t p2_r = 0;
                    if (R_MAP.find(r, reg_r) && 4 < best_ops) {
                        int nm = mkOp('*', mkP1(p1_sorted[i].second), mkP1(p1_sorted[j].second));
                        int nr = mkOp(sign, nm, mkLeaf(reg_r));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    } else if (best_ops > 5 && r <= max_p1 && P1_MAP.find(r, p1_r)) {
                        int nm = mkOp('*', mkP1(p1_sorted[i].second), mkP1(p1_sorted[j].second));
                        int nr = mkOp(sign, nm, mkP1(p1_r));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    } else if (best_ops > 6 && r <= max_p2 && P2_MAP.find(r, p2_r)) {
                        int nm = mkOp('*', mkP1(p1_sorted[i].second), mkP1(p1_sorted[j].second));
                        int nr = mkOp(sign, nm, mkP2(p2_r));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    }
                }
            }
        }

        // (3) t = b * p2 ± r where b in B, p2 in sorted p2_vals, r in B(4) / P1(5) / P2(6) / Depth3a(7)
        int np2 = (int)p2_vals.size();
        if (best_ops > 4 && np2 > 0) {
            Inv iv[6];
            for (int ra : base_regs) {
                u64 vx = R[ra];
                if (vx <= 1 || vx > t) continue;
                u64 q_want = t / vx;
                auto it = std::lower_bound(p2_vals.begin(), p2_vals.end(), q_want);
                int pos = (int)(it - p2_vals.begin());
                int lo = std::max(0, pos - 1600);
                int hi = std::min(np2 - 1, pos + 1600);
                for (int j = lo; j <= hi; j++) {
                    u64 vq = p2_vals[j];
                    u128 prod = (u128)vx * vq;
                    if (prod > LIMIT) break;
                    u64 p = (u64)prod;
                    if (p == t) {
                        if (3 < best_ops) {
                            uint32_t p2q = 0;
                            P2_MAP.find(vq, p2q);
                            int nr = mkOp('*', mkP2(p2q), mkLeaf(ra));
                            if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                        }
                        continue;
                    }
                    u64 r = (p > t) ? (p - t) : (t - p);
                    char sign = (p > t) ? '-' : '+';
                    int reg_r = -1;
                    int p1_r = -1;
                    uint32_t p2_r = 0;
                    if (R_MAP.find(r, reg_r) && 4 < best_ops) {
                        uint32_t p2q = 0;
                        P2_MAP.find(vq, p2q);
                        int nm = mkOp('*', mkP2(p2q), mkLeaf(ra));
                        int nr = mkOp(sign, nm, mkLeaf(reg_r));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    } else if (best_ops > 5 && r <= max_p1 && P1_MAP.find(r, p1_r)) {
                        uint32_t p2q = 0;
                        P2_MAP.find(vq, p2q);
                        int nm = mkOp('*', mkP2(p2q), mkLeaf(ra));
                        int nr = mkOp(sign, nm, mkP1(p1_r));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    } else if (best_ops > 6 && r <= max_p2 && P2_MAP.find(r, p2_r)) {
                        uint32_t p2q = 0;
                        P2_MAP.find(vq, p2q);
                        int nm = mkOp('*', mkP2(p2q), mkLeaf(ra));
                        int nr = mkOp(sign, nm, mkP2(p2_r));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    } else if (best_ops > 7 && std::abs(j - pos) <= 10) {
                        // Depth-3a remainder: r = rb op p2_r -> total 7 ops (regs_req = 2)!
                        bool found3 = false;
                        for (int rb : base_regs) {
                            int m = invs(r, R[rb], iv);
                            for (int q = 0; q < m; q++) {
                                if (iv[q].y > max_p2) continue;
                                if (P2_MAP.find(iv[q].y, p2_r)) {
                                    uint32_t p2q = 0;
                                    P2_MAP.find(vq, p2q);
                                    int nm = mkOp('*', mkP2(p2q), mkLeaf(ra));
                                    int na = mkLeaf(rb);
                                    int n2 = mkP2(p2_r);
                                    int nd3 = iv[q].xFirst ? mkOp(iv[q].op, na, n2) : mkOp(iv[q].op, n2, na);
                                    int nr = mkOp(sign, nm, nd3);
                                    if (pool[nr].regs_req <= max_regs && pool[nr].ops < best_ops) {
                                        best_ops = pool[nr].ops;
                                        best_root = nr;
                                    }
                                    found3 = true;
                                    break;
                                }
                            }
                            if (found3) break;
                        }
                    }
                }
            }
        }

        // (4) t = p1 * p2 ± r where p1 in P1, p2 in sorted p2_vals, r in B(5) / P1(6) / P2(7) / Depth3a(8)
        if (best_ops > 5 && np1 > 0 && np2 > 0) {
            Inv iv[6];
            for (int i = 0; i < np1; i++) {
                u64 vx = p1_sorted[i].first;
                if (vx <= 1 || vx > t) break;
                u64 q_want = t / vx;
                auto it = std::lower_bound(p2_vals.begin(), p2_vals.end(), q_want);
                int pos = (int)(it - p2_vals.begin());
                int win = (best_ops <= 6) ? 16 : 64;
                int lo = std::max(0, pos - win);
                int hi = std::min(np2 - 1, pos + win);
                for (int j = lo; j <= hi; j++) {
                    u64 vq = p2_vals[j];
                    u128 prod = (u128)vx * vq;
                    if (prod > LIMIT) break;
                    u64 p = (u64)prod;
                    if (p == t) {
                        if (4 < best_ops) {
                            uint32_t p2q = 0;
                            P2_MAP.find(vq, p2q);
                            int nr = mkOp('*', mkP2(p2q), mkP1(p1_sorted[i].second));
                            if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                        }
                        continue;
                    }
                    u64 r = (p > t) ? (p - t) : (t - p);
                    char sign = (p > t) ? '-' : '+';
                    int reg_r = -1;
                    int p1_r = -1;
                    uint32_t p2_r = 0;
                    if (R_MAP.find(r, reg_r) && 5 < best_ops) {
                        uint32_t p2q = 0;
                        P2_MAP.find(vq, p2q);
                        int nm = mkOp('*', mkP2(p2q), mkP1(p1_sorted[i].second));
                        int nr = mkOp(sign, nm, mkLeaf(reg_r));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    } else if (best_ops > 6 && r <= max_p1 && P1_MAP.find(r, p1_r)) {
                        uint32_t p2q = 0;
                        P2_MAP.find(vq, p2q);
                        int nm = mkOp('*', mkP2(p2q), mkP1(p1_sorted[i].second));
                        int nr = mkOp(sign, nm, mkP1(p1_r));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    } else if (best_ops > 7 && r <= max_p2 && P2_MAP.find(r, p2_r)) {
                        uint32_t p2q = 0;
                        P2_MAP.find(vq, p2q);
                        int nm = mkOp('*', mkP2(p2q), mkP1(p1_sorted[i].second));
                        int nr = mkOp(sign, nm, mkP2(p2_r));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    } else if (best_ops > 8 && j == pos && (i & 3) == 0) {
                        // Depth-3a remainder: r = rb op p2_r -> total 8 ops (regs_req = 2)
                        bool found3 = false;
                        for (int rb : base_regs) {
                            int m = invs(r, R[rb], iv);
                            for (int q = 0; q < m; q++) {
                                if (iv[q].y > max_p2) continue;
                                if (P2_MAP.find(iv[q].y, p2_r)) {
                                    uint32_t p2q = 0;
                                    P2_MAP.find(vq, p2q);
                                    int nm = mkOp('*', mkP2(p2q), mkP1(p1_sorted[i].second));
                                    int na = mkLeaf(rb);
                                    int n2 = mkP2(p2_r);
                                    int nd3 = iv[q].xFirst ? mkOp(iv[q].op, na, n2) : mkOp(iv[q].op, n2, na);
                                    int nr = mkOp(sign, nm, nd3);
                                    if (pool[nr].regs_req <= max_regs && pool[nr].ops < best_ops) {
                                        best_ops = pool[nr].ops;
                                        best_root = nr;
                                    }
                                    found3 = true;
                                    break;
                                }
                            }
                            if (found3) break;
                        }
                    }
                }
                if (best_ops <= 5) break;
            }
        }
        // (5) Two-pointer hyperbola scan on sorted p2_vals: t = p2[i] * p2[j] ± r
        //     r == 0 -> 5 ops, r in B -> 6 ops, r in P1 -> 7 ops, r in P2 -> 8 ops (ALL regs_req <= 2!)
        if (best_ops > 5 && np2 > 0) {
            int i = 0, j = np2 - 1;
            while (i <= j) {
                u64 vi = p2_vals[i];
                u64 vj = p2_vals[j];
                u128 prod = (u128)vi * vj;
                if (prod > LIMIT) {
                    j--;
                    continue;
                }
                u64 p = (u64)prod;
                if (p == t) {
                    if (5 < best_ops) {
                        uint32_t p2i = 0, p2j = 0;
                        P2_MAP.find(vi, p2i);
                        P2_MAP.find(vj, p2j);
                        int nr = mkOp('*', mkP2(p2i), mkP2(p2j));
                        if (pool[nr].regs_req <= max_regs) {
                            best_ops = pool[nr].ops;
                            best_root = nr;
                        }
                    }
                    break;
                }
                u64 r = (p > t) ? (p - t) : (t - p);
                char sign = (p > t) ? '-' : '+';
                int reg_r = -1;
                int p1_r = -1;
                uint32_t p2_r = 0;
                if (best_ops > 6 && R_MAP.find(r, reg_r)) {
                    uint32_t p2i = 0, p2j = 0;
                    P2_MAP.find(vi, p2i);
                    P2_MAP.find(vj, p2j);
                    int nm = mkOp('*', mkP2(p2i), mkP2(p2j));
                    int nr = mkOp(sign, nm, mkLeaf(reg_r));
                    if (pool[nr].regs_req <= max_regs && pool[nr].ops < best_ops) {
                        best_ops = pool[nr].ops;
                        best_root = nr;
                    }
                } else if (best_ops > 7 && r <= max_p1 && P1_MAP.find(r, p1_r)) {
                    uint32_t p2i = 0, p2j = 0;
                    P2_MAP.find(vi, p2i);
                    P2_MAP.find(vj, p2j);
                    int nm = mkOp('*', mkP2(p2i), mkP2(p2j));
                    int nr = mkOp(sign, nm, mkP1(p1_r));
                    if (pool[nr].regs_req <= max_regs && pool[nr].ops < best_ops) {
                        best_ops = pool[nr].ops;
                        best_root = nr;
                    }
                } else if (best_ops > 8 && r <= max_p2 && P2_MAP.find(r, p2_r)) {
                    uint32_t p2i = 0, p2j = 0;
                    P2_MAP.find(vi, p2i);
                    P2_MAP.find(vj, p2j);
                    int nm = mkOp('*', mkP2(p2i), mkP2(p2j));
                    int nr = mkOp(sign, nm, mkP2(p2_r));
                    if (pool[nr].regs_req <= max_regs && pool[nr].ops < best_ops) {
                        best_ops = pool[nr].ops;
                        best_root = nr;
                    }
                }
                if (p < t) i++;
                else j--;
            }
        }

        // (6) Two-pointer sum/diff scan on sorted p2_vals: t = p2[i] ± p2[j] ± r (5..7 ops, regs_req <= 2!)
        if (best_ops > 5 && np2 > 0) {
            // (6a) p2[i] + p2[j] ≈ t
            auto it_hi = std::lower_bound(p2_vals.begin(), p2_vals.end(), t);
            int j = (int)(it_hi - p2_vals.begin());
            if (j >= np2) j = np2 - 1;
            int i = 0;
            while (i <= j) {
                u128 s128 = (u128)p2_vals[i] + p2_vals[j];
                if (s128 > LIMIT) { j--; continue; }
                u64 s = (u64)s128;
                if (s == t) {
                    if (5 < best_ops) {
                        uint32_t p2i = 0, p2j = 0;
                        P2_MAP.find(p2_vals[i], p2i);
                        P2_MAP.find(p2_vals[j], p2j);
                        int nr = mkOp('+', mkP2(p2i), mkP2(p2j));
                        if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                    }
                    break;
                }
                u64 r = (s > t) ? (s - t) : (t - s);
                char sign = (s > t) ? '-' : '+';
                int reg_r = -1;
                int p1_r = -1;
                if (best_ops > 6 && R_MAP.find(r, reg_r)) {
                    uint32_t p2i = 0, p2j = 0;
                    P2_MAP.find(p2_vals[i], p2i);
                    P2_MAP.find(p2_vals[j], p2j);
                    int nm = mkOp('+', mkP2(p2i), mkP2(p2j));
                    int nr = mkOp(sign, nm, mkLeaf(reg_r));
                    if (pool[nr].regs_req <= max_regs && pool[nr].ops < best_ops) {
                        best_ops = pool[nr].ops;
                        best_root = nr;
                    }
                } else if (best_ops > 7 && r <= max_p1 && P1_MAP.find(r, p1_r)) {
                    uint32_t p2i = 0, p2j = 0;
                    P2_MAP.find(p2_vals[i], p2i);
                    P2_MAP.find(p2_vals[j], p2j);
                    int nm = mkOp('+', mkP2(p2i), mkP2(p2j));
                    int nr = mkOp(sign, nm, mkP1(p1_r));
                    if (pool[nr].regs_req <= max_regs && pool[nr].ops < best_ops) {
                        best_ops = pool[nr].ops;
                        best_root = nr;
                    }
                }
                if (s < t) i++;
                else j--;
            }

            // (6b) p2[j] - p2[i] ≈ t
            if (best_ops > 5) {
                int a = 0;
                int b = (int)(std::lower_bound(p2_vals.begin(), p2_vals.end(), t) - p2_vals.begin());
                while (b < np2 && a < b) {
                    u64 d = p2_vals[b] - p2_vals[a];
                    if (d == t) {
                        if (5 < best_ops) {
                            uint32_t p2a = 0, p2b = 0;
                            P2_MAP.find(p2_vals[a], p2a);
                            P2_MAP.find(p2_vals[b], p2b);
                            int nr = mkOp('-', mkP2(p2b), mkP2(p2a));
                            if (pool[nr].regs_req <= max_regs) { best_ops = pool[nr].ops; best_root = nr; }
                        }
                        break;
                    }
                    u64 r = (d > t) ? (d - t) : (t - d);
                    char sign = (d > t) ? '-' : '+';
                    int reg_r = -1;
                    int p1_r = -1;
                    if (best_ops > 6 && R_MAP.find(r, reg_r)) {
                        uint32_t p2a = 0, p2b = 0;
                        P2_MAP.find(p2_vals[a], p2a);
                        P2_MAP.find(p2_vals[b], p2b);
                        int nm = mkOp('-', mkP2(p2b), mkP2(p2a));
                        int nr = mkOp(sign, nm, mkLeaf(reg_r));
                        if (pool[nr].regs_req <= max_regs && pool[nr].ops < best_ops) {
                            best_ops = pool[nr].ops;
                            best_root = nr;
                        }
                    } else if (best_ops > 7 && r <= max_p1 && P1_MAP.find(r, p1_r)) {
                        uint32_t p2a = 0, p2b = 0;
                        P2_MAP.find(p2_vals[a], p2a);
                        P2_MAP.find(p2_vals[b], p2b);
                        int nm = mkOp('-', mkP2(p2b), mkP2(p2a));
                        int nr = mkOp(sign, nm, mkP1(p1_r));
                        if (pool[nr].regs_req <= max_regs && pool[nr].ops < best_ops) {
                            best_ops = pool[nr].ops;
                            best_root = nr;
                        }
                    }
                    if (d < t) b++;
                    else a++;
                }
            }
        }
        return best_root;
    }

    // Recursive q*x ± r plan builder with exact MITM leaves (strictly <= max_regs scratch)
    int buildPlan(u64 t, int depth, int max_regs, int op_bound = 1 << 28) {
        int mitm_d = (depth == 0) ? 4 : 3;
        bool scan_p1 = (depth == 0) || (depth == 1 && t <= (max_p1 << 1));
        int direct = searchMITM(t, mitm_d, max_regs, scan_p1);
        if (direct >= 0) return (pool[direct].ops < op_bound) ? direct : -1;
        if (depth >= 4 || max_regs < 2 || op_bound <= 4) return -1;

        int best_root = -1;
        int best_ops = op_bound;

        // At top level, run fast exact 4..8 op structured search first!
        if (depth == 0) {
            int fast_r = searchStructuredFast(t, max_regs, best_ops);
            if (fast_r >= 0) best_root = fast_r;
            if (best_ops <= 7) return best_root;
        }

        struct Split {
            double est;
            int x_kind; // 0 = base_reg, 1 = p1_idx
            int x_id;
            u64 q, r;
            char sign; // '+' for q*x + r, '-' for q*x - r
        };
        std::vector<Split> mul_splits;
        std::vector<Split> add_splits;
        mul_splits.reserve(256);
        add_splits.reserve(64);

        auto considerX = [&](u64 x, int x_kind, int x_id, double x_cost) {
            if (x <= 1) return;
            if (x > t) {
                u64 r = x - t;
                // Only keep q=1 splits that strictly shrink bits meaningfully (r < t/2)
                if (r < (t >> 1)) {
                    double est = x_cost + 1.0 + quickEst(r);
                    add_splits.push_back({est, x_kind, x_id, 1, r, '-'});
                }
                return;
            }
            u64 q0 = t / x;
            u64 r0 = t - q0 * x;
            if (q0 == 1) {
                if (r0 < (t >> 1)) {
                    double est0 = x_cost + (r0 > 0 ? 1.0 + quickEst(r0) : 0.0);
                    add_splits.push_back({est0, x_kind, x_id, 1, r0, '+'});
                }
            } else if (q0 >= 2) {
                double est0 = x_cost + 1.0 + quickEst(q0) + (r0 > 0 ? 1.0 + quickEst(r0) : 0.0);
                mul_splits.push_back({est0, x_kind, x_id, q0, r0, '+'});
                // Also test q0-1 when q0-1 is already cheap (in R, P1, or P2)
                if (q0 >= 3 && (R_MAP.contains(q0 - 1) || P1_MAP.contains(q0 - 1) || P2_MAP.contains(q0 - 1))) {
                    u64 r_m1 = r0 + x;
                    double est_m1 = x_cost + 1.0 + quickEst(q0 - 1) + 1.0 + quickEst(r_m1);
                    mul_splits.push_back({est_m1, x_kind, x_id, q0 - 1, r_m1, '+'});
                }
            }
            if (r0 > 0) {
                u128 up = (u128)(q0 + 1) * x;
                if (up <= LIMIT) {
                    u64 q1 = q0 + 1;
                    u64 r1 = (u64)(up - t);
                    if (q1 == 1) {
                        if (r1 < (t >> 1)) {
                            double est1 = x_cost + 1.0 + quickEst(r1);
                            add_splits.push_back({est1, x_kind, x_id, 1, r1, '-'});
                        }
                    } else {
                        double est1 = x_cost + 1.0 + quickEst(q1) + 1.0 + quickEst(r1);
                        mul_splits.push_back({est1, x_kind, x_id, q1, r1, '-'});
                        // Also test q1+1 if already cheap
                        u128 up2 = (u128)(q1 + 1) * x;
                        if (up2 <= LIMIT && (R_MAP.contains(q1 + 1) || P1_MAP.contains(q1 + 1) || P2_MAP.contains(q1 + 1))) {
                            u64 r2 = (u64)(up2 - t);
                            double est2 = x_cost + 1.0 + quickEst(q1 + 1) + 1.0 + quickEst(r2);
                            mul_splits.push_back({est2, x_kind, x_id, q1 + 1, r2, '-'});
                        }
                    }
                }
            }
        };

        for (int ra : base_regs) considerX(R[ra], 0, ra, 0.0);
        int np1 = (int)p1_list.size();
        for (int k = 0; k < np1; k++) considerX(p1_list[k].val, 1, k, 1.0);

        // Merge top multiplicative splits and top additive splits so q=1 never crowds out q*x±r
        int km = (depth == 0) ? 16 : (depth == 1 ? 6 : (depth == 2 ? 2 : 1));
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
                if (nq < 0) {
                    pool.resize(snap);
                    continue;
                }
                nm = mkOp('*', nq, nx);
                if (pool[nm].regs_req > max_regs || pool[nm].ops >= best_ops) {
                    pool.resize(snap);
                    continue;
                }
            }
            int root = nm;
            if (sp.r > 0) {
                int r_bound = best_ops - pool[nm].ops - 1;
                if (r_bound <= 0) { pool.resize(snap); continue; }
                int nr = buildPlan(sp.r, depth + 1, max_regs - 1, r_bound);
                if (nr < 0) {
                    pool.resize(snap);
                    continue;
                }
                root = mkOp(sp.sign, nm, nr);
                if (pool[root].regs_req > max_regs) {
                    pool.resize(snap);
                    continue;
                }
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

    // Emit tree into BeamState using ONLY scratch[s_off ..] (provably safe, zero register clobbering!)
    // If root_dest >= 0, the root instruction writes directly into root_dest (0 extra ops!).
    uint8_t emitTree(int nid, int s_off, BeamState &S, int root_dest = -1) {
        const CNode &nd = pool[nid];
        if (nd.kind == 0) return (uint8_t)nd.a;
        const CNode &ca = pool[nd.a];
        const CNode &cb = pool[nd.b];
        uint8_t dest = (root_dest >= 0) ? (uint8_t)root_dest : scratch[s_off];
        if (nd.a == nd.b) {
            uint8_t ra = emitTree(nd.a, s_off, S);
            uint8_t d = (root_dest >= 0) ? (uint8_t)root_dest : ((ca.kind == 0) ? dest : ra);
            emitInstr(S, nd.op, ra, ra, d, nd.val);
            return d;
        }
        if (ca.kind == 0 && cb.kind == 0) {
            emitInstr(S, nd.op, (uint8_t)ca.a, (uint8_t)cb.a, dest, nd.val);
            return dest;
        }
        if (ca.kind == 0) {
            uint8_t rb = emitTree(nd.b, s_off, S);
            uint8_t d = (root_dest >= 0) ? (uint8_t)root_dest : rb;
            emitInstr(S, nd.op, (uint8_t)ca.a, rb, d, nd.val);
            return d;
        }
        if (cb.kind == 0) {
            uint8_t ra = emitTree(nd.a, s_off, S);
            uint8_t d = (root_dest >= 0) ? (uint8_t)root_dest : ra;
            emitInstr(S, nd.op, ra, (uint8_t)cb.a, d, nd.val);
            return d;
        }
        if (ca.regs_req >= cb.regs_req) {
            uint8_t ra = emitTree(nd.a, s_off, S);
            uint8_t rb = emitTree(nd.b, s_off + 1, S);
            uint8_t d = (root_dest >= 0) ? (uint8_t)root_dest : ra;
            emitInstr(S, nd.op, ra, rb, d, nd.val);
            return d;
        } else {
            uint8_t rb = emitTree(nd.b, s_off, S);
            uint8_t ra = emitTree(nd.a, s_off + 1, S);
            uint8_t d = (root_dest >= 0) ? (uint8_t)root_dest : rb;
            emitInstr(S, nd.op, ra, rb, d, nd.val);
            return d;
        }
    }

    // 100% guaranteed binary fallback from 1 using 2 scratch registers
    void emitBinaryFallback(u64 t, BeamState &S) {
        uint8_t s0 = scratch[0];
        uint8_t s1 = scratch[1];
        int src = base_regs.empty() ? 0 : base_regs[0];
        int one_reg = -1;
        for (int r : base_regs) {
            if (S.R[r] == 1) {
                one_reg = r;
                break;
            }
        }
        if (one_reg < 0) {
            emitInstr(S, '/', (uint8_t)src, (uint8_t)src, s1, 1);
            one_reg = s1;
        }
        if (t == 1) return;
        emitInstr(S, '/', (uint8_t)one_reg, (uint8_t)one_reg, s0, 1);
        int hb = 63 - __builtin_clzll(t);
        u64 acc = 1;
        for (int b = hb - 1; b >= 0; b--) {
            acc = acc + acc;
            emitInstr(S, '+', s0, s0, s0, acc);
            if ((t >> b) & 1ULL) {
                acc = acc + 1;
                emitInstr(S, '+', s0, (uint8_t)one_reg, s0, acc);
            }
        }
    }

    // Close the single cheapest remaining target into S (used on stall > 6 while |U| > 3)
    bool closeCheapestTarget(BeamState &S) {
        if (S.U_mask == 0) return false;
        init(S);
        int best_ti = -1;
        int best_ops = 1 << 29;
        std::vector<CNode> best_pool;
        int best_root = -1;
        int max_regs = (int)scratch.size();

        uint64_t m = S.U_mask;
        while (m) {
            int ti = __builtin_ctzll(m);
            m &= m - 1;
            pool.clear();
            int root = buildPlan(TARGETS[ti], 0, max_regs);
            if (root >= 0 && pool[root].ops < best_ops) {
                best_ops = pool[root].ops;
                best_ti = ti;
                best_root = root;
                best_pool = pool;
            }
        }
        if (best_ti >= 0) {
            pool.swap(best_pool);
            emitTree(best_root, 0, S);
            return true;
        }
        // Fallback for smallest remaining target
        u64 best_t = ~0ULL;
        m = S.U_mask;
        while (m) {
            int ti = __builtin_ctzll(m);
            m &= m - 1;
            if (TARGETS[ti] < best_t) best_t = TARGETS[ti];
        }
        emitBinaryFallback(best_t, S);
        return true;
    }

    // Close ALL remaining targets in S cleanly within <= 48 registers!
    // Uses target-to-target differential chaining (t_k = t_{k-1} + delta_k via dedicated prev_reg)
    // whenever shorter than direct synthesis (cuts 4-5 bits off every target!).
    void closeAllTargets(BeamState &S) {
        if (S.U_mask == 0) return;
        init(S);
        // Reserve last scratch slot as prev_reg for target-to-target chaining; keep >= 4 scratch slots for trees!
        int prev_reg = -1;
        if (scratch.size() >= 5) {
            prev_reg = scratch.back();
            scratch.pop_back();
        }
        int max_regs = (int)scratch.size();
        std::vector<int> rem;
        uint64_t m = S.U_mask;
        while (m) {
            int ti = __builtin_ctzll(m);
            m &= m - 1;
            rem.push_back(ti);
        }
        // Sort ascending by target value so adjacent differences t_k - t_{k-1} are minimized
        std::sort(rem.begin(), rem.end(), [](int a, int b) { return TARGETS[a] < TARGETS[b]; });
        bool have_prev = false;
        u64 prev_val = 0;

        for (int ti : rem) {
            if (!(S.U_mask & (1ULL << ti))) continue;
            u64 t = TARGETS[ti];

            // 1. Direct synthesis plan for t
            pool.clear();
            int direct_root = buildPlan(t, 0, max_regs);
            int direct_ops = (direct_root >= 0) ? pool[direct_root].ops : (1 << 28);
            std::vector<CNode> direct_pool;
            if (direct_root >= 0) direct_pool = pool;

            // 2. Differential chaining plan: t = prev_val + delta (saves 4-5 bits per target!)
            int diff_root = -1;
            int diff_ops = 1 << 28;
            std::vector<CNode> diff_pool;
            if (prev_reg >= 0 && have_prev && t > prev_val) {
                u64 delta = t - prev_val;
                pool.clear();
                int dr = buildPlan(delta, 0, max_regs, direct_ops - 1);
                if (dr >= 0 && pool[dr].ops + 1 < direct_ops) {
                    diff_root = dr;
                    diff_ops = pool[dr].ops + 1;
                    diff_pool = pool;
                }
            }

            if (diff_root >= 0 && diff_ops < direct_ops) {
                pool.swap(diff_pool);
                uint8_t rd = emitTree(diff_root, 0, S);
                emitInstr(S, '+', (uint8_t)prev_reg, rd, (uint8_t)prev_reg, t);
                have_prev = true;
                prev_val = t;
            } else if (direct_root >= 0) {
                pool.swap(direct_pool);
                if (prev_reg >= 0) {
                    uint8_t r_out = emitTree(direct_root, 0, S, prev_reg);
                    if (r_out == (uint8_t)prev_reg) {
                        have_prev = true;
                        prev_val = t;
                    }
                } else {
                    emitTree(direct_root, 0, S);
                }
            } else {
                emitBinaryFallback(t, S);
                have_prev = false;
            }
        }
    }
};

// =====================================================================
// Hcub Multi-Scale Scoring + Beam Search
// =====================================================================
struct EvalResult {
    std::vector<P1Entry> p1_list;
    std::vector<double> scores;
    double rem_sum = 0.0;
};

static void evaluateState(const BeamState &S, EvalResult &out, std::mt19937_64 &rng, double jitter) {
    std::vector<int> live_regs;
    u64 max_p1 = 0;
    buildP1(S.R, live_regs, out.p1_list, max_p1);
    int np1 = (int)out.p1_list.size();
    out.scores.assign(np1, 0.0);
    out.rem_sum = 0.0;
    if (np1 == 0 || S.U_mask == 0) return;

    // Collect remaining target indices
    int rem_t[64];
    int n_rem = 0;
    {
        uint64_t m = S.U_mask;
        while (m) {
            int ti = __builtin_ctzll(m);
            m &= m - 1;
            rem_t[n_rem++] = ti;
        }
    }

    // ---------- Component 1: ExactHcub (Depth 2-3 reverse search) ----------
    uint64_t has_d2_mask = 0;
    uint64_t has_d3_mask = 0;
    std::vector<uint8_t> d2_hits(np1, 0);
    std::vector<uint64_t> d3_chain_mask(np1, 0);
    std::vector<uint64_t> d3_bal_mask(np1, 0);

    N1_MAP.clear();
    std::vector<u64> n1_vals;
    n1_vals.reserve(n_rem * 128);

    Inv iv[6];
    for (int idx = 0; idx < n_rem; idx++) {
        int ti = rem_t[idx];
        u64 t = TARGETS[ti];
        uint64_t tbit = 1ULL << ti;
        bool d2 = false;
        // Deduplicate per target for depth-2 hits
        for (int ra : live_regs) {
            int m = invs(t, S.R[ra], iv);
            for (int q = 0; q < m; q++) {
                u64 w = iv[q].y;
                int p1i = -1;
                if (w <= max_p1 && P1_MAP.find(w, p1i)) {
                    d2 = true;
                    // Mark candidate p1i as depth-2 hit for target ti
                    if (d2_hits[p1i] < 255) {
                        // avoid double counting same (t, p1i) via checking bit in d3_bal_mask? Use small check
                        d2_hits[p1i]++;
                    }
                }
                if (!N1_MAP.contains(w)) n1_vals.push_back(w);
                N1_MAP.orAssign(w, tbit);
            }
        }
        if (d2) has_d2_mask |= tbit;
    }

    // Score Depth-2 hits: +12.0 per target (plus +1.5 multi-target sharing bonus)
    // Wait: we want exact distinct target count per p1i for depth-2!
    // Re-score cleanly per target for depth-2 so a single target with 2 derivations doesn't double-count:
    std::fill(d2_hits.begin(), d2_hits.end(), 0);
    std::vector<uint64_t> d2_tmask(np1, 0);
    for (int idx = 0; idx < n_rem; idx++) {
        int ti = rem_t[idx];
        u64 t = TARGETS[ti];
        uint64_t tbit = 1ULL << ti;
        for (int ra : live_regs) {
            int m = invs(t, S.R[ra], iv);
            for (int q = 0; q < m; q++) {
                u64 w = iv[q].y;
                int p1i = -1;
                if (w <= max_p1 && P1_MAP.find(w, p1i)) {
                    if (!(d2_tmask[p1i] & tbit)) {
                        d2_tmask[p1i] |= tbit;
                        d2_hits[p1i]++;
                    }
                }
            }
        }
    }
    for (int k = 0; k < np1; k++) {
        if (d2_hits[k] > 0) {
            out.scores[k] += 12.0 * d2_hits[k];
            if (d2_hits[k] >= 2) out.scores[k] += 1.5 * (d2_hits[k] - 1);
        }
    }

    // Depth-3 Chain hits for targets NOT already at depth-2:
    // c in invs(w, b) ∩ P1(R) where w in N1(t)
    uint64_t not_d2 = S.U_mask & ~has_d2_mask;
    if (not_d2 != 0) {
        for (u64 w : n1_vals) {
            uint64_t wm = 0;
            N1_MAP.find(w, wm);
            uint64_t active_m = wm & not_d2;
            if (active_m == 0) continue;
            for (int rb : live_regs) {
                u64 b = S.R[rb];
                // Fast <= max_p1 pre-filtered inverse checks
                if (w > b) {
                    u64 y = w - b;
                    int p1i = -1;
                    if (y <= max_p1 && P1_MAP.find(y, p1i)) {
                        d3_chain_mask[p1i] |= active_m;
                        has_d3_mask |= active_m;
                    }
                } else if (b > w) {
                    u64 y = b - w;
                    int p1i = -1;
                    if (y <= max_p1 && P1_MAP.find(y, p1i)) {
                        d3_chain_mask[p1i] |= active_m;
                        has_d3_mask |= active_m;
                    }
                }
                if (w < max_p1 && b < max_p1) {
                    u128 s = (u128)w + b;
                    if (s <= max_p1) {
                        int p1i = -1;
                        if (P1_MAP.find((u64)s, p1i)) {
                            d3_chain_mask[p1i] |= active_m;
                            has_d3_mask |= active_m;
                        }
                    }
                }
                if (b > 1 && w % b == 0) {
                    u64 y = w / b;
                    int p1i = -1;
                    if (y <= max_p1 && P1_MAP.find(y, p1i)) {
                        d3_chain_mask[p1i] |= active_m;
                        has_d3_mask |= active_m;
                    }
                }
                if (w > 0 && b >= w && b % w == 0) {
                    u64 y = b / w;
                    int p1i = -1;
                    if (y <= max_p1 && P1_MAP.find(y, p1i)) {
                        d3_chain_mask[p1i] |= active_m;
                        has_d3_mask |= active_m;
                    }
                }
                if (b > 1 && w <= max_p1 / b) {
                    u64 y = w * b;
                    int p1i = -1;
                    if (P1_MAP.find(y, p1i)) {
                        d3_chain_mask[p1i] |= active_m;
                        has_d3_mask |= active_m;
                    }
                }
            }
        }

        // Depth-3 Balanced (2+2) hits: invs(t, c) ∩ P1(R) != empty
        for (int idx = 0; idx < n_rem; idx++) {
            int ti = rem_t[idx];
            uint64_t tbit = 1ULL << ti;
            if (has_d2_mask & tbit) continue;
            u64 t = TARGETS[ti];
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
                    d3_bal_mask[k] |= tbit;
                    has_d3_mask |= tbit;
                }
            }
        }

        for (int k = 0; k < np1; k++) {
            int nc = __builtin_popcountll(d3_chain_mask[k]);
            int nb = __builtin_popcountll(d3_bal_mask[k] & ~d3_chain_mask[k]);
            if (nc > 0) out.scores[k] += 4.5 * nc;
            if (nb > 0) out.scores[k] += 3.5 * nb;
        }
    }

    // ---------- Component 2: ScaleHcub (Multi-target Euclidean q*x ± r distance reduction) ----------
    ScaleLadder lad;
    lad.build(S.R, live_regs);

    int far_t[64];
    double base_E[64];
    u64 subgoals[256];
    int n_sub = 0;
    int n_far = 0;

    for (int idx = 0; idx < n_rem; idx++) {
        int ti = rem_t[idx];
        uint64_t tbit = 1ULL << ti;
        if (has_d2_mask & tbit) {
            out.rem_sum += 2.0;
            continue;
        }
        if (has_d3_mask & tbit) {
            out.rem_sum += 3.0;
            continue;
        }
        u64 t = TARGETS[ti];
        double e1 = 1e9, e2 = 1e9;
        u64 q1 = 0, r1 = 0, q2 = 0, r2 = 0;
        for (int ra : live_regs) {
            u64 q = 0, r = 0;
            double e = evalDivisor(t, S.R[ra], lad, q, r);
            if (e < e1) {
                e2 = e1; q2 = q1; r2 = r1;
                e1 = e; q1 = q; r1 = r;
            } else if (e < e2) {
                e2 = e; q2 = q; r2 = r;
            }
        }
        if (e1 > 1e8) {
            // Only 1 in R so far
            e1 = 1.5 + 0.15 * log2Fast(t + 1);
        }
        far_t[n_far] = ti;
        base_E[n_far] = e1;
        n_far++;
        out.rem_sum += std::max(3.5, e1);

        if (q1 > 1 && n_sub < 256) subgoals[n_sub++] = q1;
        if (r1 > 0 && n_sub < 256) subgoals[n_sub++] = r1;
        if (e2 < 1e8) {
            if (q2 > 1 && n_sub < 256) subgoals[n_sub++] = q2;
            if (r2 > 0 && n_sub < 256) subgoals[n_sub++] = r2;
        }
    }

    // (2a) Divisor distance reduction + scale-ladder subgoal reduction (with redundancy guard)
    if (n_far > 0) {
        // Precompute sorted live values for fast near-duplicate check (prevents 1361..1371 clutter!)
        u64 sorted_R[NR];
        int n_sr = 0;
        for (int ra : live_regs) sorted_R[n_sr++] = S.R[ra];
        std::sort(sorted_R, sorted_R + n_sr);

        // Precompute baseline psi(q1) and psi(r1) per far target for fast O(1) scale-ladder contribution
        u64 best_q[64], best_r[64];
        double base_q_psi[64], base_r_psi[64];
        for (int f = 0; f < n_far; f++) {
            u64 t = TARGETS[far_t[f]];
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

        // Precompute bit-bucket counts of live registers to encourage multi-scale coverage & prevent clutter
        int bit_cnt[64];
        memset(bit_cnt, 0, sizeof(bit_cnt));
        for (int ra : live_regs) {
            int b = (S.R[ra] <= 1) ? 0 : (63 - __builtin_clzll(S.R[ra]));
            bit_cnt[b]++;
        }

        // Detect common-factor lock-in (e.g. ns=1 start=[1800] where all products stay 0 mod 1800!)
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
            // Reward populating missing small scale buckets (1, 2, 3..7) cleanly!
            if (c == 1) {
                if (bit_cnt[0] == 0 && S.n_live < 36) out.scores[k] += 2.5 * n_far * 0.1;
                continue;
            }
            // Near-duplicate check: allow ±1 perturbation when breaking gcd lock-in!
            bool breaks_gcd = (need_break_sg && std::gcd(c, start_gcd) == 1) ||
                              (need_odd && (c & 1));
            int near_cnt = 0;
            u64 tol = std::max<u64>(2ULL, c >> 5);
            for (int j = 0; j < n_sr; j++) {
                u64 rv = sorted_R[j];
                u64 diff = (rv > c) ? (rv - c) : (c - rv);
                if (diff <= tol) near_cnt++;
            }
            if (near_cnt >= 2 && !breaks_gcd) continue;

            // Skip saturating any single bit-length bucket beyond 3 registers during backbone growth
            if (bit_cnt[cb] >= 3 && S.n_live < 44 && !breaks_gcd) continue;

            double gain = 0.0;
            for (int f = 0; f < n_far; f++) {
                u64 t = TARGETS[far_t[f]];
                u64 q = 0, r = 0;
                double ec = evalDivisor(t, c, lad, q, r, c);
                if (ec < base_E[f]) {
                    gain += (base_E[f] - ec);
                }
                // Fast O(1) check if c improves psi(q*) + psi(r*) as a new scale in R_top
                double nq = lad.psiWithOnly(best_q[f], c, base_q_psi[f]);
                double nr = lad.psiWithOnly(best_r[f], c, base_r_psi[f]);
                double diff_qr = (base_q_psi[f] + base_r_psi[f]) - (nq + nr);
                if (diff_qr > 0.0) {
                    gain += 0.6 * diff_qr;
                }
            }
            // Small scale-diversity bonus for populating an empty bit-length bucket in [1..28]
            if (bit_cnt[cb] == 0 && cb >= 1 && cb <= 28 && S.n_live < 44) {
                gain += 0.45 * n_far * 0.1;
            }
            // Residue-class / coprime diversity bonus so P1/P2 cover all residues (prevents 0 mod 1800 trap!)
            if (need_break_sg) {
                if (std::gcd(c, start_gcd) == 1) gain += 1.6 * n_far * 0.1;
                else if (c % start_gcd == 0) gain *= 0.25;
            }
            if (need_odd && (c & 1)) gain += 0.8 * n_far * 0.1;
            if (need_non3 && (c % 3 != 0)) gain += 0.4 * n_far * 0.1;
            if (need_non5 && (c % 5 != 0)) gain += 0.3 * n_far * 0.1;
            out.scores[k] += gain;
        }

        // (2b) Top-2 subgoal hits: +2.5 for c == g, +1.2 for c in invs(g, a)
        for (int s = 0; s < n_sub; s++) {
            u64 g = subgoals[s];
            int p1i = -1;
            if (g <= max_p1 && P1_MAP.find(g, p1i)) {
                out.scores[p1i] += 2.5;
            }
            for (int ra : live_regs) {
                int m = invs(g, S.R[ra], iv);
                for (int q = 0; q < m; q++) {
                    if (iv[q].y <= max_p1 && P1_MAP.find(iv[q].y, p1i)) {
                        out.scores[p1i] += 1.2;
                    }
                }
            }
        }
    }

    // ---------- Component 3: Register pressure penalty + jitter ----------
    bool has_evict0 = false;
    if (S.n_live >= 40) {
        for (int r = 0; r < NR; r++) {
            if (S.R[r] != 0 && S.evict_prio[r] == 0) {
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

static double quickRemEst(const BeamState &S) {
    if (S.U_mask == 0) return 0.0;
    R_MAP.clear();
    P1_MAP.clear();
    std::vector<int> live_regs;
    live_regs.reserve(NR);
    u64 max_r = 0;
    for (int r = 0; r < NR; r++) {
        if (S.R[r] != 0) {
            if (R_MAP.insert(S.R[r], r)) {
                live_regs.push_back(r);
                if (S.R[r] > max_r) max_r = S.R[r];
            }
        }
    }
    ScaleLadder lad;
    lad.build(S.R, live_regs);
    double sum = 0.0;
    uint64_t m = S.U_mask;
    while (m) {
        int ti = __builtin_ctzll(m);
        m &= m - 1;
        u64 t = TARGETS[ti];
        double e1 = 1e9;
        for (int ra : live_regs) {
            u64 q = 0, r = 0;
            double e = evalDivisor(t, S.R[ra], lad, q, r);
            if (e < e1) e1 = e;
        }
        if (e1 > 1e8) e1 = 1.5 + 0.20 * log2Fast(t + 1);
        sum += std::max(2.5, e1);
    }
    return sum;
}

// Run one full Hcub beam construction attempt (optionally resuming from a verified prefix program)
static std::vector<Instr> runBeamAttempt(u64 seed, int beam_width, int branch_k, double jitter, double deadline, int len_cutoff, const std::vector<Instr> *prefix_prog = nullptr) {
    std::mt19937_64 rng(seed == 0 ? 1ULL : splitmix64(seed));
    double eff_jitter = (seed == 0) ? 0.0 : jitter;

    BeamState init;
    memset(init.R, 0, sizeof(init.R));
    memset(init.evict_prio, 1, sizeof(init.evict_prio));
    memset(init.last_write, 0, sizeof(init.last_write));
    init.n_live = 0;
    for (size_t i = 0; i < STARTS.size(); i++) {
        init.R[i] = STARTS[i];
        init.n_live++;
    }
    init.U_mask = (NT == 64) ? ~0ULL : ((1ULL << NT) - 1ULL);
    for (size_t i = 0; i < STARTS.size(); i++) {
        for (int ti = 0; ti < NT; ti++) {
            if (TARGETS[ti] == STARTS[i]) init.U_mask &= ~(1ULL << ti);
        }
    }
    init.stall = 0;
    init.best_rem_sum = 1e18;
    init.rank_score = 0.0;
    if (prefix_prog && !prefix_prog->empty()) {
        for (const auto &ins : *prefix_prog) {
            if (ins.i >= NR || ins.j >= NR || ins.d >= NR) break;
            if (init.R[ins.i] == 0 || init.R[ins.j] == 0) break;
            u64 out = 0;
            if (!applyOp(ins.op, init.R[ins.i], init.R[ins.j], out) || out == 0 || out > LIMIT) break;
            emitInstr(init, ins.op, ins.i, ins.j, ins.d, out);
        }
    }
    completeImmediate(init);

    std::vector<Instr> best_prog;
    if (init.U_mask == 0) {
        best_prog = init.prog;
        pruneDead(best_prog);
        return best_prog;
    }

    init.best_rem_sum = quickRemEst(init);
    init.rank_score = (double)init.prog.size() + 0.9 * init.best_rem_sum;

    std::vector<BeamState> beam;
    beam.push_back(std::move(init));
    CloserCtx closer;
    EvalResult ev;

    // Max beam steps bounded reasonably so we always finish cleanly
    double beam_deadline = deadline - 0.05; // reserve 50ms for guaranteed closer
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
                if (best_prog.empty() || cand.size() < best_prog.size()) {
                    best_prog.swap(cand);
                }
                continue;
            }
            if ((int)st.prog.size() >= len_cutoff) continue;

            // Close when |U| <= 3
            if (rem_cnt <= 3) {
                BeamState closed = st;
                closer.closeAllTargets(closed);
                pruneDead(closed.prog);
                if (best_prog.empty() || closed.prog.size() < best_prog.size()) {
                    best_prog.swap(closed.prog);
                }
                continue;
            }

            // Snapshot a close-all candidate once backbone is rich (36, 42, 44) — avoid wasting time earlier
            if (bi == 0 && (st.n_live == 36 || st.n_live == 42 || st.n_live == 44)) {
                if (st.n_live != last_snap_nlive) {
                    last_snap_nlive = st.n_live;
                    BeamState snap = st;
                    closer.closeAllTargets(snap);
                    pruneDead(snap.prog);
                    if (best_prog.empty() || snap.prog.size() < best_prog.size()) {
                        best_prog.swap(snap.prog);
                    }
                }
            }

            // On stall > 6 steps (only after shared backbone has at least 26 registers):
            // close the single cheapest target to break plateau and inject its intermediates into R
            if (st.stall > 6 && st.n_live >= 26) {
                if (bi == 0) {
                    BeamState snap = st;
                    closer.closeAllTargets(snap);
                    pruneDead(snap.prog);
                    if (best_prog.empty() || snap.prog.size() < best_prog.size()) {
                        best_prog.swap(snap.prog);
                    }
                }
                BeamState bridged = st;
                closer.closeCheapestTarget(bridged);
                completeImmediate(bridged);
                bridged.stall = 0;
                double rsum = quickRemEst(bridged);
                bridged.best_rem_sum = rsum;
                bridged.rank_score = (double)bridged.prog.size() + 0.9 * rsum;
                if (bridged.U_mask == 0) {
                    pruneDead(bridged.prog);
                    if (best_prog.empty() || bridged.prog.size() < best_prog.size()) {
                        best_prog.swap(bridged.prog);
                    }
                } else {
                    next_beam.push_back(std::move(bridged));
                }
                continue;
            }

            // Evaluate P1(R) candidates with Hcub multi-scale scoring
            evaluateState(st, ev, rng, eff_jitter);
            int np1 = (int)ev.p1_list.size();
            if (np1 == 0) {
                BeamState closed = st;
                closer.closeAllTargets(closed);
                pruneDead(closed.prog);
                if (best_prog.empty() || closed.prog.size() < best_prog.size()) {
                    best_prog.swap(closed.prog);
                }
                continue;
            }

            // Select top branch_k candidates
            std::vector<int> order(np1);
            for (int k = 0; k < np1; k++) order[k] = k;
            int K = std::min(np1, branch_k);
            std::partial_sort(order.begin(), order.begin() + K, order.end(),
                              [&](int a, int b) { return ev.scores[a] > ev.scores[b]; });

            uint64_t prev_U = st.U_mask;
            for (int c_idx = 0; c_idx < K; c_idx++) {
                const P1Entry &e = ev.p1_list[order[c_idx]];
                BeamState child = st;
                bool reused = false;
                int d = chooseDestReg(child, reused);
                emitInstr(child, e.op, e.i, e.j, (uint8_t)d, e.val);
                completeImmediate(child);

                if (child.U_mask == 0) {
                    pruneDead(child.prog);
                    if (best_prog.empty() || child.prog.size() < best_prog.size()) {
                        best_prog.swap(child.prog);
                    }
                    continue;
                }

                double rsum = quickRemEst(child);
                if (child.U_mask != prev_U || rsum + 0.05 < child.best_rem_sum || child.n_live < 26) {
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

        // Sort by rank_score ascending and deduplicate by (U_mask, live_set_hash)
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

    // Close the top beam state cleanly
    if (!beam.empty()) {
        BeamState closed = beam[0];
        closer.closeAllTargets(closed);
        pruneDead(closed.prog);
        if (best_prog.empty() || closed.prog.size() < best_prog.size()) {
            best_prog.swap(closed.prog);
        }
    }
    return best_prog;
}

// Compute non-start value set of a program for Jaccard diversity check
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
    int beam_width = 12;
    int branch_k = 6;
    double jitter = 0.35;
    int multi_out = 0;
    double resume_prefix = 0.0;

    std::vector<std::string> pos;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--multi-out" && i + 1 < argc) {
            multi_out = std::atoi(argv[++i]);
        } else if (arg == "--resume-prefix" && i + 1 < argc) {
            resume_prefix = std::atof(argv[++i]);
        } else {
            pos.push_back(arg);
        }
    }
    if (pos.size() >= 1) secs_budget = std::atof(pos[0].c_str());
    if (pos.size() >= 2) base_seed = std::strtoull(pos[1].c_str(), nullptr, 10);
    if (pos.size() >= 3) beam_width = std::max(1, std::atoi(pos[2].c_str()));
    if (pos.size() >= 4) branch_k = std::max(1, std::atoi(pos[3].c_str()));
    if (pos.size() >= 5) jitter = std::atof(pos[4].c_str());

    auto readNextPuzzle = [&](std::string &pid, std::vector<Instr> &prefix_prog) -> bool {
        prefix_prog.clear();
        if (resume_prefix > 0.0) {
            int ns = 0;
            if (!(std::cin >> pid >> LIMIT >> ns)) return false;
            STARTS.resize(ns);
            for (int i = 0; i < ns; i++) std::cin >> STARTS[i];
            std::cin >> NT;
            TARGETS.resize(NT);
            for (int i = 0; i < NT; i++) std::cin >> TARGETS[i];
            int plen = 0;
            if (!(std::cin >> plen)) return false;
            std::vector<Instr> full_prog;
            full_prog.reserve(plen);
            for (int i = 0; i < plen; i++) {
                std::string op_s;
                int a = 0, b = 0, d = 0;
                std::cin >> op_s >> a >> b >> d;
                char op = op_s.empty() ? '+' : op_s[0];
                full_prog.push_back({op, (uint8_t)a, (uint8_t)b, (uint8_t)d});
            }
            if (plen > 0) {
                double frac = std::max(0.05, std::min(0.95, resume_prefix));
                int K = std::max(1, std::min(plen, (int)(plen * frac)));
                prefix_prog.assign(full_prog.begin(), full_prog.begin() + K);
            }
            return true;
        }
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            std::istringstream ss(line);
            int ns = 0;
            if (!(ss >> pid >> LIMIT >> ns)) continue;
            STARTS.resize(ns);
            for (int i = 0; i < ns; i++) ss >> STARTS[i];
            ss >> NT;
            TARGETS.resize(NT);
            for (int i = 0; i < NT; i++) ss >> TARGETS[i];
            return true;
        }
        return false;
    };

    std::string pid;
    std::vector<Instr> prefix_prog;
    while (readNextPuzzle(pid, prefix_prog)) {

        double t_start = nowSec();
        double t_end = t_start + secs_budget;

        struct Sol {
            std::vector<Instr> prog;
            std::vector<u64> vset;
        };
        std::vector<Sol> pool;

        int target_attempts = (multi_out > 0) ? std::max(multi_out, 8) : 1000000;
        int attempt = 0;
        while (attempt < target_attempts) {
            double now = nowSec();
            if (attempt > 0 && now + 0.06 >= t_end) break;
            double attempt_deadline = t_end;
            if (multi_out > 0) {
                double rem_t = std::max(0.08, t_end - now);
                int rem_a = std::max(1, target_attempts - attempt);
                attempt_deadline = std::min(t_end, now + rem_t / rem_a);
            } else {
                // Slice budget across 3-4 full jittered beam attempts so each reaches n_live=44!
                double slice = std::max(0.75, secs_budget / 3.5);
                attempt_deadline = std::min(t_end, now + slice);
            }
            u64 sd = base_seed + (u64)attempt;
            // Vary jitter across attempts for strong basin diversity (seed 0 stays deterministic)
            double cur_jitter = jitter;
            if (sd > 0) {
                static constexpr double JMULT[8] = {0.6, 1.0, 1.5, 2.2, 0.8, 1.8, 2.8, 1.2};
                cur_jitter = jitter * JMULT[attempt % 8];
            }
            int cutoff = 4096;
            if (multi_out == 0 && !pool.empty()) {
                cutoff = (int)pool[0].prog.size() + 8;
            }
            const std::vector<Instr> *pref_ptr = prefix_prog.empty() ? nullptr : &prefix_prog;
            auto prog = runBeamAttempt(sd, beam_width, branch_k, cur_jitter, attempt_deadline, cutoff, pref_ptr);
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
            BeamState st;
            memset(st.R, 0, sizeof(st.R));
            memset(st.evict_prio, 1, sizeof(st.evict_prio));
            memset(st.last_write, 0, sizeof(st.last_write));
            st.n_live = 0;
            for (size_t i = 0; i < STARTS.size(); i++) {
                st.R[i] = STARTS[i];
                st.n_live++;
            }
            st.U_mask = (NT == 64) ? ~0ULL : ((1ULL << NT) - 1ULL);
            for (size_t i = 0; i < STARTS.size(); i++) {
                for (int ti = 0; ti < NT; ti++) {
                    if (TARGETS[ti] == STARTS[i]) st.U_mask &= ~(1ULL << ti);
                }
            }
            for (const auto &ins : prefix_prog) {
                if (ins.i >= NR || ins.j >= NR || ins.d >= NR) break;
                if (st.R[ins.i] == 0 || st.R[ins.j] == 0) break;
                u64 out = 0;
                if (!applyOp(ins.op, st.R[ins.i], st.R[ins.j], out) || out == 0 || out > LIMIT) break;
                emitInstr(st, ins.op, ins.i, ins.j, ins.d, out);
            }
            completeImmediate(st);
            CloserCtx closer;
            closer.closeAllTargets(st);
            pruneDead(st.prog);
            auto vs = valueSet(st.prog);
            pool.push_back({std::move(st.prog), std::move(vs)});
        }

        double elapsed = nowSec() - t_start;
        if (multi_out <= 0) {
            const auto &best = pool[0].prog;
            fprintf(stderr, "%s len %zu attempts %d time %.3fs\n", pid.c_str(), best.size(), attempt, elapsed);
            printf("%s %zu", pid.c_str(), best.size());
            for (const auto &ins : best) {
                printf(" %c %d %d %d", ins.op, (int)ins.i, (int)ins.j, (int)ins.d);
            }
            printf("\n");
            fflush(stdout);
        } else {
            std::sort(pool.begin(), pool.end(),
                      [](const Sol &a, const Sol &b) { return a.prog.size() < b.prog.size(); });
            // Output up to multi_out solutions (preferring distinct value sets first)
            std::vector<int> chosen;
            for (size_t i = 0; i < pool.size() && (int)chosen.size() < multi_out; i++) {
                bool dup = false;
                for (int c : chosen) {
                    if (jaccard(pool[i].vset, pool[c].vset) > 0.999) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) chosen.push_back((int)i);
            }
            for (size_t i = 0; i < pool.size() && (int)chosen.size() < multi_out; i++) {
                if (std::find(chosen.begin(), chosen.end(), (int)i) == chosen.end()) {
                    chosen.push_back((int)i);
                }
            }
            fprintf(stderr, "%s multi %zu/%zu best %zu worst %zu attempts %d time %.3fs\n",
                    pid.c_str(), chosen.size(), pool.size(), pool[chosen.front()].prog.size(),
                    pool[chosen.back()].prog.size(), attempt, elapsed);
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
