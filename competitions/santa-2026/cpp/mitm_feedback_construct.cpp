// Pure Blank-Slate Multi-Scale Super-Hub + Sorted-M2 Additive & Multiplicative-Hyperbola Target-Feedback Constructor
// Reads ONLY (id, limit, starts, targets) from stdin (ignores any trailing program tokens).
// Guarantees live <= 48 inside LiveState (MAX_POOL <= 44 + >= 4 scratch registers => sched_fail == 0).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using i64 = int64_t;
using u64 = uint64_t;
using u32 = uint32_t;
using u16 = uint16_t;
using u8 = uint8_t;
using i128 = __int128_t;

static constexpr int NREG = 48;
static constexpr char OP_CH[4] = {'+', '-', '*', '/'};
static constexpr u32 BLOOM_SIZE = 1u << 23;
static constexpr u32 BLOOM_MASK = BLOOM_SIZE - 1;
static constexpr u32 SMALL_BLOOM = 1u << 16;
static constexpr u32 SMALL_MASK = SMALL_BLOOM - 1;

static inline double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static inline int bit_len(i64 x) { return x <= 0 ? 0 : (64 - __builtin_clzll((u64)x)); }
static inline u64 mix64(i64 v) {
    u64 x = (u64)v;
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Inst { u8 op, a, b, d; };
struct Puzzle { std::string id; i64 limit = 0; std::vector<i64> starts, targets; };
struct M1Entry { i64 val; u8 op, ra, rb, pad; };
struct M2Entry { i64 val; u32 m1_idx; u8 rc, op2; u16 pad; };
struct RStep { u8 op, a, b; i64 val; };  // a,b < 48: hw reg, >= 48: recipe step (x - 48)
struct Recipe { int target_idx = -1; u8 n_steps = 0, cost = 0; RStep steps[10]; };
struct Solution { std::vector<Inst> prog; std::vector<i64> internal_vals; int t_reused = 0, regpeak = 0; };

struct SolverConfig {
    int max_pool = 43;
    int spine_mode = 0;
    int n_tier1 = 24;
    int n_tier2 = 4;
    double w_shared = 0.55;
    double w_high = 0.10;
    double jitter = 0.12;
    int m2_cap = 380000;
};

static bool verify_prog(const Puzzle& pz, const std::vector<Inst>& prog, int* out_tr = nullptr, int* out_rp = nullptr) {
    if (prog.size() > 4096) return false;
    std::array<i64, NREG> R{};
    std::array<bool, NREG> valid{};
    std::array<int, NREG> ssa_of_reg{};
    ssa_of_reg.fill(-1);
    std::unordered_set<i64> need(pz.targets.begin(), pz.targets.end());
    std::unordered_set<i64> tset(pz.targets.begin(), pz.targets.end());
    int ns = (int)pz.starts.size();
    if (ns > NREG) return false;
    int n_ssa = ns + (int)prog.size();
    std::vector<int> ssa_uses(n_ssa, 0);
    std::vector<i64> ssa_val(n_ssa, 0);
    for (int k = 0; k < ns; ++k) {
        R[k] = pz.starts[k]; valid[k] = true; ssa_of_reg[k] = k; ssa_val[k] = R[k];
        need.erase(R[k]);
    }
    for (size_t s = 0; s < prog.size(); ++s) {
        const auto& ins = prog[s];
        if (ins.op > 3 || ins.a >= NREG || ins.b >= NREG || ins.d >= NREG) return false;
        if (!valid[ins.a] || !valid[ins.b]) return false;
        i64 a = R[ins.a], b = R[ins.b], v = 0;
        if (ins.op == 0) { if ((i128)a + b > pz.limit) return false; v = a + b; }
        else if (ins.op == 1) { if (a <= b) return false; v = a - b; }
        else if (ins.op == 2) { if ((i128)a * b > pz.limit) return false; v = a * b; }
        else { if (b <= 0 || a % b != 0) return false; v = a / b; }
        if (v <= 0 || v > pz.limit) return false;
        if (ssa_of_reg[ins.a] >= 0) ssa_uses[ssa_of_reg[ins.a]]++;
        if (ssa_of_reg[ins.b] >= 0) ssa_uses[ssa_of_reg[ins.b]]++;
        int id = ns + (int)s;
        ssa_val[id] = v; R[ins.d] = v; valid[ins.d] = true; ssa_of_reg[ins.d] = id;
        need.erase(v);
    }
    if (!need.empty()) return false;
    if (out_tr) {
        std::unordered_set<i64> reused;
        for (int id = 0; id < n_ssa; ++id)
            if (ssa_uses[id] > 0 && tset.count(ssa_val[id])) reused.insert(ssa_val[id]);
        *out_tr = (int)reused.size();
    }
    if (out_rp) {
        std::array<int, NREG> last_read{};
        last_read.fill(-1);
        for (int s = 0; s < (int)prog.size(); ++s) { last_read[prog[s].a] = s; last_read[prog[s].b] = s; }
        std::array<bool, NREG> live{};
        int cur = 0;
        for (int k = 0; k < ns; ++k) if (last_read[k] >= 0) { live[k] = true; cur++; }
        int peak = cur;
        for (int s = 0; s < (int)prog.size(); ++s) {
            int a = prog[s].a, b = prog[s].b, d = prog[s].d;
            if (last_read[a] == s && live[a]) { live[a] = false; cur--; }
            if (b != a && last_read[b] == s && live[b]) { live[b] = false; cur--; }
            if (last_read[d] > s) { if (!live[d]) { live[d] = true; cur++; } }
            else { if (live[d]) { live[d] = false; cur--; } }
            if (cur > peak) peak = cur;
        }
        *out_rp = peak;
    }
    return true;
}

static std::vector<Inst> prune_dead(const Puzzle& pz, const std::vector<Inst>& prog, std::vector<i64>& internal_vals) {
    int ns = (int)pz.starts.size(), np = (int)prog.size(), n_ssa = ns + np;
    std::array<i64, NREG> R{};
    std::array<int, NREG> ssa_of_reg{};
    ssa_of_reg.fill(-1);
    std::vector<int> pa(n_ssa, -1), pb(n_ssa, -1);
    std::vector<i64> val(n_ssa, 0);
    std::unordered_map<i64, int> t_index;
    for (int i = 0; i < (int)pz.targets.size(); ++i) t_index[pz.targets[i]] = i;
    std::vector<std::vector<int>> t_prod(pz.targets.size());
    for (int k = 0; k < ns; ++k) {
        R[k] = pz.starts[k]; ssa_of_reg[k] = k; val[k] = R[k];
        if (auto it = t_index.find(R[k]); it != t_index.end()) t_prod[it->second].push_back(k);
    }
    for (int s = 0; s < np; ++s) {
        const auto& ins = prog[s];
        i64 a = R[ins.a], b = R[ins.b];
        i64 v = (ins.op == 0) ? (a + b) : (ins.op == 1 ? (a - b) : (ins.op == 2 ? (a * b) : (a / b)));
        int id = ns + s;
        pa[id] = ssa_of_reg[ins.a]; pb[id] = ssa_of_reg[ins.b]; val[id] = v;
        R[ins.d] = v; ssa_of_reg[ins.d] = id;
        if (auto it = t_index.find(v); it != t_index.end()) t_prod[it->second].push_back(id);
    }
    std::vector<u8> alive(n_ssa, 0);
    std::vector<int> st;
    for (size_t ti = 0; ti < pz.targets.size(); ++ti) {
        if (t_prod[ti].empty()) continue;
        int pick = t_prod[ti][0];
        for (int id : t_prod[ti]) if (alive[id]) { pick = id; break; }
        if (!alive[pick]) { alive[pick] = 1; st.push_back(pick); }
        while (!st.empty()) {
            int u = st.back(); st.pop_back();
            if (pa[u] >= 0 && !alive[pa[u]]) { alive[pa[u]] = 1; st.push_back(pa[u]); }
            if (pb[u] >= 0 && !alive[pb[u]]) { alive[pb[u]] = 1; st.push_back(pb[u]); }
        }
    }
    std::vector<Inst> out;
    out.reserve(np);
    internal_vals.clear();
    std::unordered_set<i64> sset(pz.starts.begin(), pz.starts.end());
    for (int s = 0; s < np; ++s) {
        if (alive[ns + s]) {
            out.push_back(prog[s]);
            i64 v = val[ns + s];
            if (!sset.count(v) && !t_index.count(v)) internal_vals.push_back(v);
        }
    }
    std::sort(internal_vals.begin(), internal_vals.end());
    internal_vals.erase(std::unique(internal_vals.begin(), internal_vals.end()), internal_vals.end());
    return out;
}

static double jaccard_sorted(const std::vector<i64>& a, const std::vector<i64>& b) {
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

template <typename T>
static void radix_sort_val(std::vector<T>& vec, std::vector<T>& tmp, std::vector<u32>& cnt, i64 lim) {
    int lb = bit_len(lim);
    if (lb > 56 || vec.size() <= 2048) {
        std::sort(vec.begin(), vec.end(), [](const T& x, const T& y) { return x.val < y.val; });
        return;
    }
    int passes = (lb + 13) / 14;
    tmp.resize(vec.size());
    static constexpr u32 RAD = 1u << 14, RMASK = RAD - 1;
    for (int p = 0; p < passes; ++p) {
        int sh = p * 14;
        std::memset(cnt.data(), 0, RAD * sizeof(u32));
        for (const auto& e : vec) cnt[((u64)e.val >> sh) & RMASK]++;
        u32 sum = 0;
        for (u32 b = 0; b < RAD; ++b) { u32 c = cnt[b]; cnt[b] = sum; sum += c; }
        for (const auto& e : vec) tmp[cnt[((u64)e.val >> sh) & RMASK]++] = e;
        vec.swap(tmp);
    }
}

struct LiveState {
    const Puzzle* pz = nullptr;
    int max_pool = 43, max_bits = 40, mid_hi = 24;
    i64 max_t = 0;

    std::array<i64, NREG> val{};
    std::array<bool, NREG> valid{}, active{}, is_spine{}, is_target{};
    std::array<int, NREG> born{}, uses{};
    std::array<bool, 64> target_done{};
    int n_targets = 0, n_done = 0, active_cnt = 0;
    std::vector<Inst> prog;

    void init(const Puzzle& p, int mpool) {
        pz = &p;
        max_pool = std::min(44, std::max(30, mpool));
        val.fill(0); valid.fill(false); active.fill(false); is_spine.fill(false); is_target.fill(false);
        born.fill(0); uses.fill(0); target_done.fill(false);
        prog.clear(); prog.reserve(512);
        n_targets = (int)p.targets.size(); n_done = 0; active_cnt = 0;
        max_t = 0;
        for (i64 t : p.targets) max_t = std::max(max_t, t);
        max_bits = std::max(20, bit_len(max_t));
        // Small+Mid multiplier pool spans 1 .. (max_bits/2 + 4): 1..24b for 40b, 1..29b for 50b!
        mid_hi = std::min(max_bits - 10, max_bits / 2 + 4);

        std::unordered_set<i64> seen;
        for (int k = 0; k < (int)p.starts.size(); ++k) {
            val[k] = p.starts[k]; valid[k] = true; born[k] = 0;
            if (!seen.count(val[k])) {
                active[k] = true; active_cnt++; seen.insert(val[k]);
                if (k < 2) is_spine[k] = true;
            }
            check_target_hit(k);
        }
    }

    int tier_of(i64 v) const {
        int bl = bit_len(v);
        if (bl <= 12) return 0;        // small / spine / starts (enables huge M1*M2 and small remainders!)
        if (bl <= mid_hi) return 1;    // mid-scale multiplier atoms (enables dense M2*M2 hyperbola!)
        return 2;                      // high-scale hubs & completed targets (target-to-target feedback!)
    }

    int find_valid_reg(i64 v) const {
        for (int r = 0; r < NREG; ++r) if (valid[r] && val[r] == v) return r;
        return -1;
    }

    void check_target_hit(int r) {
        i64 v = val[r];
        for (int ti = 0; ti < n_targets; ++ti) {
            if (pz->targets[ti] == v) {
                is_target[r] = true;
                if (!target_done[ti]) { target_done[ti] = true; n_done++; }
            }
        }
    }

    int alloc_scratch(u64 pinned_mask) const {
        for (int r = 0; r < NREG; ++r)
            if (!active[r] && !valid[r] && !(pinned_mask & (1ULL << r))) return r;
        int best = -1, oldest = 1e9;
        for (int r = 0; r < NREG; ++r)
            if (!active[r] && !(pinned_mask & (1ULL << r)) && born[r] < oldest) { oldest = born[r]; best = r; }
        return best;
    }

    // HARD scale-quota eviction: protects ~10 small + ~18 mid multiplier atoms so |M2| stays 250k..380k!
    void enforce_pool(u64 protected_mask) {
        static constexpr int MIN_Q[3] = {10, 18, 8};
        while (active_cnt > max_pool) {
            int tcnt[3] = {0, 0, 0};
            std::array<int, 65> bcnt{};
            for (int r = 0; r < NREG; ++r) {
                if (active[r]) { tcnt[tier_of(val[r])]++; bcnt[bit_len(val[r])]++; }
            }
            int cur_step = (int)prog.size();
            i64 close_th = std::max<i64>(1LL << std::max(10, max_bits - 10), max_t / 24);
            int evict_r = -1;
            double worst_keep = 1e18;
            for (int pass = 0; pass < 2 && evict_r < 0; ++pass) {
                for (int r = 0; r < NREG; ++r) {
                    if (!active[r] || (protected_mask & (1ULL << r))) continue;
                    int t = tier_of(val[r]);
                    if (pass == 0 && tcnt[t] <= MIN_Q[t]) continue;
                    if (pass == 0 && (val[r] == 1 || val[r] == 2 || val[r] == 256 || val[r] == 65536)) continue;
                    int bl = bit_len(val[r]);
                    int age = std::min(cur_step - born[r], 80);
                    double keep = 0.0;
                    if (is_spine[r]) keep += 2.5;
                    keep += 0.50 * std::min(uses[r], 8);
                    keep -= 0.03 * age;
                    if (bcnt[bl] <= 1) keep += 1.5;
                    else if (bcnt[bl] >= 5) keep -= 0.7;

                    bool near_unsolved = false;
                    for (int ti = 0; ti < n_targets; ++ti) {
                        if (!target_done[ti] && std::llabs(pz->targets[ti] - val[r]) < close_th) {
                            near_unsolved = true; break;
                        }
                    }
                    if (is_target[r]) keep += (age <= 40) ? 2.8 : (near_unsolved ? 2.0 : 0.4);
                    else if (near_unsolved) keep += 1.4;
                    if (keep < worst_keep) { worst_keep = keep; evict_r = r; }
                }
            }
            if (evict_r < 0) break;
            active[evict_r] = false;
            active_cnt--;
        }
    }

    int emit(u8 op, int a, int b, int d, bool promote_active = true, u64 protected_mask = 0) {
        i64 va = val[a], vb = val[b];
        i64 v = (op == 0) ? (va + vb) : (op == 1 ? (va - vb) : (op == 2 ? (va * vb) : (va / vb)));
        prog.push_back({op, (u8)a, (u8)b, (u8)d});
        uses[a]++; uses[b]++;
        bool was_act = active[d];
        val[d] = v; valid[d] = true; born[d] = (int)prog.size(); uses[d] = 0;
        is_spine[d] = false; is_target[d] = false;
        check_target_hit(d);
        if (promote_active) {
            if (!was_act) { active[d] = true; active_cnt++; }
            enforce_pool(protected_mask | (1ULL << d));
        }
        return d;
    }

    int emit_new(u8 op, int a, int b, bool spine = false, bool promote_active = true) {
        i64 va = val[a], vb = val[b], v = 0;
        if (op == 0) { if ((i128)va + vb > pz->limit) return -1; v = va + vb; }
        else if (op == 1) { if (va <= vb) return -1; v = va - vb; }
        else if (op == 2) { if ((i128)va * vb > pz->limit) return -1; v = va * vb; }
        else { if (vb <= 0 || va % vb != 0) return -1; v = va / vb; }
        int ex = find_valid_reg(v);
        if (ex >= 0) {
            if (spine) is_spine[ex] = true;
            if (promote_active && !active[ex]) { active[ex] = true; active_cnt++; enforce_pool(1ULL << ex); }
            return ex;
        }
        u64 pinned = (1ULL << a) | (1ULL << b);
        int d = alloc_scratch(pinned);
        if (d < 0) return -1;
        emit(op, a, b, d, promote_active, pinned);
        if (spine) is_spine[d] = true;
        return d;
    }

    bool emit_recipe(const Recipe& rec, const std::unordered_set<i64>& shared_inter) {
        int step_reg[10];
        for (int i = 0; i < 10; ++i) step_reg[i] = -1;
        std::vector<int> created;
        for (int k = 0; k < (int)rec.n_steps; ++k) {
            const auto& st = rec.steps[k];
            int ex = find_valid_reg(st.val);
            if (ex >= 0) { step_reg[k] = ex; continue; }
            int ra = (st.a < NREG) ? st.a : step_reg[st.a - NREG];
            int rb = (st.b < NREG) ? st.b : step_reg[st.b - NREG];
            if (ra < 0 || rb < 0 || !valid[ra] || !valid[rb]) return false;

            u64 pinned = (1ULL << ra) | (1ULL << rb);
            for (int m = k + 1; m < (int)rec.n_steps; ++m) {
                u8 ma = rec.steps[m].a, mb = rec.steps[m].b;
                if (ma < NREG) pinned |= (1ULL << ma);
                else if (ma - NREG < k && step_reg[ma - NREG] >= 0) pinned |= (1ULL << step_reg[ma - NREG]);
                if (mb < NREG) pinned |= (1ULL << mb);
                else if (mb - NREG < k && step_reg[mb - NREG] >= 0) pinned |= (1ULL << step_reg[mb - NREG]);
            }
            u64 soft = pinned;
            for (int r : created) soft |= (1ULL << r);
            int d = alloc_scratch(soft);
            if (d < 0) d = alloc_scratch(pinned);
            if (d < 0) return false;
            emit(st.op, ra, rb, d, false, pinned);
            step_reg[k] = d;
            created.push_back(d);
        }
        u64 prot = 0;
        for (int k = (int)rec.n_steps - 1; k >= 0; --k) {
            int r = step_reg[k];
            if (r < 0 || active[r]) continue;
            bool is_final = (k == (int)rec.n_steps - 1);
            bool is_sh = shared_inter.count(val[r]) > 0;
            if (!is_final && !is_target[r] && !is_sh) continue;
            bool dup = false;
            for (int o = 0; o < NREG; ++o) if (active[o] && val[o] == val[r]) { dup = true; break; }
            if (!dup) { active[r] = true; active_cnt++; prot |= (1ULL << r); }
        }
        enforce_pool(prot);
        return true;
    }
};

struct Workspace {
    std::vector<std::pair<i64, u8>> act;
    std::vector<u8> bloom_r; u8 gen_r = 1;
    i64 max_r_val = 0;

    std::vector<M1Entry> m1;
    std::vector<u8> bloom_m1; u8 gen_m1 = 1;
    i64 max_m1_val = 0;

    std::vector<M2Entry> m2, m2_tmp;
    std::vector<i64> m2_vals;
    std::vector<u8> bloom_m2; u8 gen_m2 = 1;

    std::vector<u32> radix_cnt;

    Workspace() : bloom_r(SMALL_BLOOM, 0), bloom_m1(SMALL_BLOOM, 0), bloom_m2(BLOOM_SIZE, 0), radix_cnt(1 << 14, 0) {
        act.reserve(NREG); m1.reserve(4096);
        m2.reserve(460000); m2_tmp.reserve(460000); m2_vals.reserve(460000);
    }

    inline int find_r(i64 v) const {
        if (v > max_r_val || bloom_r[mix64(v) & SMALL_MASK] != gen_r) return -1;
        auto it = std::lower_bound(act.begin(), act.end(), std::make_pair(v, (u8)0));
        return (it != act.end() && it->first == v) ? (int)it->second : -1;
    }
    inline int find_m1(i64 v) const {
        if (v > max_m1_val || bloom_m1[mix64(v) & SMALL_MASK] != gen_m1) return -1;
        auto it = std::lower_bound(m1.begin(), m1.end(), v, [](const M1Entry& e, i64 x) { return e.val < x; });
        return (it != m1.end() && it->val == v) ? (int)(it - m1.begin()) : -1;
    }
    inline int find_m2(i64 v) const {
        if (bloom_m2[mix64(v) & BLOOM_MASK] != gen_m2) return -1;
        auto it = std::lower_bound(m2_vals.begin(), m2_vals.end(), v);
        return (it != m2_vals.end() && *it == v) ? (int)(it - m2_vals.begin()) : -1;
    }

    void build_m1_m2(const LiveState& st, int m2_cap) {
        i64 lim = st.pz->limit;
        act.clear();
        if (++gen_r == 0) { std::memset(bloom_r.data(), 0, bloom_r.size()); gen_r = 1; }
        for (int r = 0; r < NREG; ++r) {
            if (st.active[r]) {
                act.push_back({st.val[r], (u8)r});
                bloom_r[mix64(st.val[r]) & SMALL_MASK] = gen_r;
            }
        }
        std::sort(act.begin(), act.end());
        max_r_val = act.empty() ? 0 : act.back().first;
        int nr = (int)act.size();
        auto in_r = [&](i64 v) { return find_r(v) >= 0; };

        // 1) M_1(R)
        m1.clear();
        for (int i = 0; i < nr; ++i) {
            i64 a = act[i].first; u8 ra = act[i].second;
            for (int j = i; j < nr; ++j) {
                i64 b = act[j].first; u8 rb = act[j].second;
                if ((i128)a + b <= lim && !in_r(a + b)) m1.push_back({a + b, 0, ra, rb, 0});
                if (i != j && a != b) {
                    if (b > a) {
                        if (!in_r(b - a)) m1.push_back({b - a, 1, rb, ra, 0});
                        if (b % a == 0 && !in_r(b / a)) m1.push_back({b / a, 3, rb, ra, 0});
                    }
                }
                if ((i128)a * b <= lim && !in_r(a * b)) m1.push_back({a * b, 2, ra, rb, 0});
            }
        }
        std::sort(m1.begin(), m1.end(), [](const M1Entry& x, const M1Entry& y) {
            return x.val != y.val ? x.val < y.val : x.op < y.op;
        });
        if (++gen_m1 == 0) { std::memset(bloom_m1.data(), 0, bloom_m1.size()); gen_m1 = 1; }
        size_t w1 = 0;
        for (size_t i = 0; i < m1.size(); ++i) {
            if (w1 == 0 || m1[i].val != m1[w1 - 1].val) {
                m1[w1++] = m1[i];
                bloom_m1[mix64(m1[i].val) & SMALL_MASK] = gen_m1;
            }
        }
        m1.resize(w1);
        max_m1_val = m1.empty() ? 0 : m1.back().val;

        // 2) M_2(R) — full additive + multiplicative + exact division!
        m2.clear();
        u32 n1 = (u32)m1.size();
        for (u32 i = 0; i < n1; ++i) {
            i64 mv = m1[i].val;
            for (int j = 0; j < nr; ++j) {
                i64 cv = act[j].first; u8 rc = act[j].second;
                if ((i128)mv + cv <= lim) m2.push_back({mv + cv, i, rc, 0, 0});
                if (mv > cv) {
                    m2.push_back({mv - cv, i, rc, 1, 0});
                    if (cv >= 2 && mv % cv == 0) m2.push_back({mv / cv, i, rc, 4, 0});
                } else if (cv > mv) {
                    m2.push_back({cv - mv, i, rc, 2, 0});
                    if (mv >= 2 && cv % mv == 0) m2.push_back({cv / mv, i, rc, 5, 0});
                }
                if (cv >= 2 && mv >= 2 && (i128)mv * cv <= lim) m2.push_back({mv * cv, i, rc, 3, 0});
            }
        }
        radix_sort_val(m2, m2_tmp, radix_cnt, lim);

        if (++gen_m2 == 0) { std::memset(bloom_m2.data(), 0, bloom_m2.size()); gen_m2 = 1; }
        m2_vals.clear();
        size_t w2 = 0, p1 = 0, pr = 0;
        for (size_t i = 0; i < m2.size(); ++i) {
            i64 v = m2[i].val;
            if (w2 > 0 && v == m2[w2 - 1].val) continue;
            while (pr < (size_t)nr && act[pr].first < v) pr++;
            if (pr < (size_t)nr && act[pr].first == v) continue;
            while (p1 < m1.size() && m1[p1].val < v) p1++;
            if (p1 < m1.size() && m1[p1].val == v) continue;
            m2[w2++] = m2[i];
            m2_vals.push_back(v);
            bloom_m2[mix64(v) & BLOOM_MASK] = gen_m2;
        }
        m2.resize(w2);
        if ((int)m2.size() > m2_cap) {
            // Keep denser lower/mid range (needed for M2*M2 hyperbola) + uniform upper tail
            double step = (double)m2.size() / (double)m2_cap;
            size_t wk = 0;
            if (++gen_m2 == 0) { std::memset(bloom_m2.data(), 0, bloom_m2.size()); gen_m2 = 1; }
            m2_vals.clear();
            for (int k = 0; k < m2_cap; ++k) {
                size_t idx = std::min(m2.size() - 1, (size_t)(k * step));
                if (wk > 0 && m2[idx].val == m2[wk - 1].val) continue;
                m2[wk++] = m2[idx];
                m2_vals.push_back(m2[idx].val);
                bloom_m2[mix64(m2[idx].val) & BLOOM_MASK] = gen_m2;
            }
            m2.resize(wk);
        }
    }
};

static inline int add_step(Recipe& r, u8 op, u8 a, u8 b, i64 val) {
    for (int i = 0; i < (int)r.n_steps; ++i) if (r.steps[i].val == val) return NREG + i;
    int idx = r.n_steps++;
    r.steps[idx] = {op, a, b, val};
    return NREG + idx;
}
static inline int add_m1_steps(Recipe& r, const Workspace& ws, u32 idx) {
    const auto& e = ws.m1[idx];
    return add_step(r, e.op, e.ra, e.rb, e.val);
}
static inline int add_m2_steps(Recipe& r, const Workspace& ws, u32 idx) {
    const auto& e = ws.m2[idx];
    int s1 = add_m1_steps(r, ws, e.m1_idx);
    u8 op = 0, a = (u8)s1, b = e.rc;
    if (e.op2 == 0) op = 0;
    else if (e.op2 == 1) op = 1;
    else if (e.op2 == 2) { op = 1; a = e.rc; b = (u8)s1; }
    else if (e.op2 == 3) op = 2;
    else if (e.op2 == 4) op = 3;
    else { op = 3; a = e.rc; b = (u8)s1; }
    return add_step(r, op, a, b, e.val);
}
static inline void finalize_cost(Recipe& r, const LiveState& st) {
    u8 c = 0;
    for (int k = 0; k < (int)r.n_steps; ++k) if (st.find_valid_reg(r.steps[k].val) < 0) c++;
    r.cost = c;
}

// Phase 1: Binary squaring spine + Rich Multi-Scale Atom Basis (6..mid_hi bits) + optional Tier-2 hubs
static void build_phase1_basis(LiveState& st, const SolverConfig& cfg, std::mt19937_64& rng) {
    const Puzzle& pz = *st.pz;
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    // 1) Binary squaring spine (breaks 1-start multiple trap immediately!)
    int sp = (int)(rng() % pz.starts.size());
    int r1 = st.find_valid_reg(1);
    if (r1 < 0) r1 = st.emit_new(3, sp, sp, true);
    int r2 = st.find_valid_reg(2);
    if (r2 < 0 && r1 >= 0) r2 = st.emit_new(0, r1, r1, true);
    int r4 = (r2 >= 0) ? st.emit_new(2, r2, r2, true) : -1;
    int r16 = (r4 >= 0) ? st.emit_new(2, r4, r4, true) : -1;
    int r256 = (r16 >= 0) ? st.emit_new(2, r16, r16, true) : -1;
    int r65536 = (r256 >= 0) ? st.emit_new(2, r256, r256, true) : -1;
    if (cfg.spine_mode == 1 && r1 >= 0 && r2 >= 0) st.emit_new(0, r2, r1, true);  // 3
    else if (cfg.spine_mode == 2 && r16 >= 0 && r1 >= 0) st.emit_new(1, r16, r1, false);  // 15
    else if (cfg.spine_mode == 3 && r256 >= 0 && r1 >= 0) st.emit_new(1, r256, r1, false);  // 255
    if (st.max_bits >= 44 && r256 >= 0 && r65536 >= 0) st.emit_new(2, r256, r65536, true);

    // 2) Tier-1 Multi-Scale Atoms spanning [6 .. mid_hi] (maximizes M_1 & M_2 density across all bit widths!)
    struct Cand { i64 val; u8 op, a, b; };
    std::vector<Cand> cands;
    cands.reserve(2048);
    int t1_lo = 6, t1_hi = st.mid_hi;

    for (int step = 0; step < cfg.n_tier1 && st.n_done < st.n_targets; ++step) {
        if (st.active_cnt >= st.max_pool - 4) break;
        std::array<int, 65> bcnt{};
        int regs[NREG], nr = 0;
        for (int r = 0; r < NREG; ++r) if (st.active[r]) { regs[nr++] = r; bcnt[bit_len(st.val[r])]++; }
        cands.clear();
        for (int i = 0; i < nr; ++i) {
            int ra = regs[i]; i64 a = st.val[ra];
            for (int j = i; j < nr; ++j) {
                int rb = regs[j]; i64 b = st.val[rb];
                auto add_c = [&](u8 op, int x, int y, i64 v) {
                    int bl = bit_len(v);
                    if (bl < t1_lo || bl > t1_hi || st.find_valid_reg(v) >= 0) return;
                    cands.push_back({v, op, (u8)x, (u8)y});
                };
                if ((i128)a + b <= pz.limit) add_c(0, ra, rb, a + b);
                if (a > b) add_c(1, ra, rb, a - b); else if (b > a) add_c(1, rb, ra, b - a);
                if ((i128)a * b <= pz.limit) add_c(2, ra, rb, a * b);
            }
        }
        if (cands.empty()) break;
        std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.val < y.val; });
        cands.erase(std::unique(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.val == y.val; }), cands.end());

        int best_i = -1; double best_sc = -1e18;
        for (size_t i = 0; i < cands.size(); ++i) {
            i64 v = cands[i].val; int bl = bit_len(v);
            // Uniform log-scale coverage from 6b up to mid_hi!
            double sc = 4.0 / (1.0 + bcnt[bl]);
            // Odd / coprime-ish atoms generate fewer algebraic collisions in M2!
            if (v & 1) sc += 0.35;
            if (v % 3 != 0) sc += 0.15;
            int hits = 0;
            for (int ti = 0; ti < st.n_targets; ++ti) {
                if (st.target_done[ti]) continue;
                i64 T = pz.targets[ti];
                if (T == v) sc += 100.0;
                i64 rem = T % v; i64 dm = std::min(rem, v - rem);
                if (dm <= 512) hits++;
            }
            sc += 1.5 * hits + cfg.jitter * 3.0 * (u01(rng) - 0.5);
            if (sc > best_sc) { best_sc = sc; best_i = (int)i; }
        }
        if (best_i < 0) break;
        st.emit_new(cands[best_i].op, cands[best_i].a, cands[best_i].b, false);
    }

    // 3) Tier-2 Shared High-Scale Super-Hubs (small count 2..6 so multiplier pool stays huge!)
    int hub_lo = std::max(18, st.max_bits - 8);
    for (int step = 0; step < cfg.n_tier2 && st.n_done < st.n_targets; ++step) {
        if (st.active_cnt >= st.max_pool - 2) break;
        int regs[NREG], nr = 0;
        for (int r = 0; r < NREG; ++r) if (st.active[r]) regs[nr++] = r;
        cands.clear();
        for (int i = 0; i < nr; ++i) {
            int ra = regs[i]; i64 a = st.val[ra];
            if (a < 16) continue;
            for (int j = i; j < nr; ++j) {
                int rb = regs[j]; i64 b = st.val[rb];
                if (b < 16 || (i128)a * b > pz.limit) continue;
                i64 v = a * b;
                if (bit_len(v) < hub_lo || st.find_valid_reg(v) >= 0) continue;
                cands.push_back({v, 2, (u8)ra, (u8)rb});
            }
        }
        if (cands.empty()) break;
        std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.val < y.val; });
        cands.erase(std::unique(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.val == y.val; }), cands.end());

        int best_i = -1; double best_sc = -1e18;
        i64 near_th = (1LL << std::max(12, st.max_bits - 12));
        for (size_t i = 0; i < cands.size(); ++i) {
            i64 H = cands[i].val;
            double sc = 0.0;
            for (int ti = 0; ti < st.n_targets; ++ti) {
                if (st.target_done[ti]) continue;
                i64 d = std::llabs(pz.targets[ti] - H);
                if (d == 0) sc += 100.0;
                else if (d < near_th) sc += 5.0;
                else if (d < st.max_t / 16) sc += 1.8 / (1.0 + std::log2(1.0 + (double)d / (double)near_th));
            }
            sc += cfg.jitter * 2.5 * (u01(rng) - 0.5);
            if (sc > best_sc) { best_sc = sc; best_i = (int)i; }
        }
        if (best_i < 0) break;
        st.emit_new(cands[best_i].op, cands[best_i].a, cands[best_i].b, false);
    }
}

// Additive two-pointer M2 ± M2 == Q
static void scan_m2_add(const std::vector<i64>& M, i64 Q, int max_hits,
                        std::vector<std::pair<u32, u32>>& sum_h,
                        std::vector<std::pair<u32, u32>>& diff_h) {
    sum_h.clear(); diff_h.clear();
    size_t n = M.size();
    if (n < 2) return;
    if (Q >= M[0] * 2 && Q <= M[n - 1] * 2) {
        size_t lo = 0;
        auto it = std::lower_bound(M.begin(), M.end(), Q);
        size_t hi = (it == M.end()) ? (n - 1) : (size_t)(it - M.begin());
        while (lo <= hi && (int)sum_h.size() < max_hits) {
            i64 s = M[lo] + M[hi];
            if (s == Q) { sum_h.push_back({(u32)lo, (u32)hi}); lo++; if (!hi) break; hi--; }
            else if (s < Q) lo++;
            else { if (!hi) break; hi--; }
        }
    }
    if (Q > 0 && M[n - 1] > Q) {
        size_t hi = (size_t)(std::lower_bound(M.begin(), M.end(), M[0] + Q) - M.begin()), lo = 0;
        while (hi < n && (int)diff_h.size() < max_hits) {
            i64 d = M[hi] - M[lo];
            if (d == Q) { diff_h.push_back({(u32)hi, (u32)lo}); lo++; hi++; }
            else if (d < Q) hi++;
            else { lo++; if (lo == hi) hi++; }
        }
    }
}

static bool run_phase2_avalanche(LiveState& st, Workspace& ws, const SolverConfig& cfg, std::mt19937_64& rng) {
    static const bool DBG = (std::getenv("MITM_DBG") != nullptr);
    const Puzzle& pz = *st.pz;
    i64 lim = pz.limit;
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    std::vector<Recipe> all_cands;
    all_cands.reserve(2048);
    std::vector<std::pair<u32, u32>> h_sum, h_diff;
    std::vector<std::pair<i64, int>> shared_pairs;
    shared_pairs.reserve(8192);

    for (int wave = 0; wave < 120 && st.n_done < st.n_targets; ++wave) {
        if (st.prog.size() > 3800) return false;
        ws.build_m1_m2(st, cfg.m2_cap);

        std::vector<int> rem_t;
        for (int ti = 0; ti < st.n_targets; ++ti) if (!st.target_done[ti]) rem_t.push_back(ti);
        if (rem_t.empty()) break;

        all_cands.clear();
        int gmin = 99;
        std::array<int, 64> t_cnt{}, t_best{};
        t_best.fill(99);

        auto push_rec = [&](Recipe& rec) {
            finalize_cost(rec, st);
            if (rec.cost == 0 || rec.n_steps > 10) return;
            int ti = rec.target_idx;
            if (ti >= 0) {
                if (t_cnt[ti] >= 28 && rec.cost >= t_best[ti]) return;
                t_cnt[ti]++;
                if (rec.cost < t_best[ti]) t_best[ti] = rec.cost;
            }
            if (rec.cost < gmin) gmin = rec.cost;
            all_cands.push_back(rec);
        };

        // Helper: wrap a computed expression sx == Q into target T via anchor_reg (or direct if anchor_reg < 0)
        auto wrap_target = [&](Recipe& rec, int sx, int anchor_reg, u8 wrap_op, i64 T) {
            if (anchor_reg >= 0) {
                if (wrap_op == 0) add_step(rec, 0, (u8)anchor_reg, (u8)sx, T);      // anchor + Q = T
                else if (wrap_op == 1) add_step(rec, 1, (u8)anchor_reg, (u8)sx, T); // anchor - Q = T
                else add_step(rec, 1, (u8)sx, (u8)anchor_reg, T);                   // Q - anchor = T
            }
            push_rec(rec);
        };

        // --- Hyperbola Scanner 1: M1 * M1 ≈ Q (3..6 ops!) ---
        auto scan_m1m1_hyperbola = [&](int ti, i64 T, i64 Q, int anchor_reg, u8 wrap_op, int max_rem_tier, int max_hits) {
            size_t n1 = ws.m1.size();
            if (n1 < 2) return;
            size_t lo = 0, hi = n1 - 1;
            int hits = 0;
            while (lo <= hi && hits < max_hits) {
                i128 prod = (i128)ws.m1[lo].val * ws.m1[hi].val;
                if (prod <= lim) {
                    i64 p = (i64)prod;
                    i64 rem = (p >= Q) ? (p - Q) : (Q - p);
                    u8 fop = (p >= Q) ? 1 : 0;
                    if (rem == 0) {
                        Recipe rec; rec.target_idx = ti;
                        int sa = add_m1_steps(rec, ws, (u32)lo), sb = add_m1_steps(rec, ws, (u32)hi);
                        int sp = add_step(rec, 2, (u8)sa, (u8)sb, p);
                        wrap_target(rec, sp, anchor_reg, wrap_op, T); hits++;
                    } else {
                        int rr = ws.find_r(rem);
                        if (rr >= 0) {
                            Recipe rec; rec.target_idx = ti;
                            int sa = add_m1_steps(rec, ws, (u32)lo), sb = add_m1_steps(rec, ws, (u32)hi);
                            int sp = add_step(rec, 2, (u8)sa, (u8)sb, p);
                            int sx = add_step(rec, fop, (u8)sp, (u8)rr, Q);
                            wrap_target(rec, sx, anchor_reg, wrap_op, T); hits++;
                        } else if (max_rem_tier >= 1) {
                            int r1 = ws.find_m1(rem);
                            if (r1 >= 0) {
                                Recipe rec; rec.target_idx = ti;
                                int sa = add_m1_steps(rec, ws, (u32)lo), sb = add_m1_steps(rec, ws, (u32)hi);
                                int sp = add_step(rec, 2, (u8)sa, (u8)sb, p);
                                int sr = add_m1_steps(rec, ws, (u32)r1);
                                int sx = add_step(rec, fop, (u8)sp, (u8)sr, Q);
                                wrap_target(rec, sx, anchor_reg, wrap_op, T); hits++;
                            } else if (max_rem_tier >= 2) {
                                int r2 = ws.find_m2(rem);
                                if (r2 >= 0) {
                                    Recipe rec; rec.target_idx = ti;
                                    int sa = add_m1_steps(rec, ws, (u32)lo), sb = add_m1_steps(rec, ws, (u32)hi);
                                    int sp = add_step(rec, 2, (u8)sa, (u8)sb, p);
                                    int sr = add_m2_steps(rec, ws, (u32)r2);
                                    int sx = add_step(rec, fop, (u8)sp, (u8)sr, Q);
                                    wrap_target(rec, sx, anchor_reg, wrap_op, T); hits++;
                                }
                            }
                        }
                    }
                }
                if (prod < Q) lo++;
                else { if (!hi) break; hi--; }
            }
        };

        // --- Hyperbola Scanner 2: M1 * M2 ≈ Q (4..7 ops! Runs in 0.01ms/target!) ---
        auto scan_m1m2_hyperbola = [&](int ti, i64 T, i64 Q, int anchor_reg, u8 wrap_op, int max_rem_tier, int max_hits) {
            size_t n1 = ws.m1.size(), n2 = ws.m2_vals.size();
            if (!n1 || !n2) return;
            size_t lo = 0, hi = n2 - 1;
            int hits = 0;
            while (lo < n1 && hits < max_hits) {
                i64 a = ws.m1[lo].val;
                if (a < 2) { lo++; continue; }
                while (hi > 0 && (i128)a * ws.m2_vals[hi] > Q) hi--;
                // Check hi and hi+1 (the two closest M2 values to Q / a!)
                size_t k_end = std::min(n2 - 1, hi + 1);
                for (size_t k = hi; k <= k_end && hits < max_hits; ++k) {
                    i128 prod = (i128)a * ws.m2_vals[k];
                    if (prod > lim) continue;
                    i64 p = (i64)prod;
                    i64 rem = (p >= Q) ? (p - Q) : (Q - p);
                    u8 fop = (p >= Q) ? 1 : 0;
                    if (rem == 0) {
                        Recipe rec; rec.target_idx = ti;
                        int sa = add_m1_steps(rec, ws, (u32)lo), sb = add_m2_steps(rec, ws, (u32)k);
                        int sp = add_step(rec, 2, (u8)sa, (u8)sb, p);
                        wrap_target(rec, sp, anchor_reg, wrap_op, T); hits++;
                    } else {
                        int rr = ws.find_r(rem);
                        if (rr >= 0) {
                            Recipe rec; rec.target_idx = ti;
                            int sa = add_m1_steps(rec, ws, (u32)lo), sb = add_m2_steps(rec, ws, (u32)k);
                            int sp = add_step(rec, 2, (u8)sa, (u8)sb, p);
                            int sx = add_step(rec, fop, (u8)sp, (u8)rr, Q);
                            wrap_target(rec, sx, anchor_reg, wrap_op, T); hits++;
                        } else if (max_rem_tier >= 1) {
                            int r1 = ws.find_m1(rem);
                            if (r1 >= 0) {
                                Recipe rec; rec.target_idx = ti;
                                int sa = add_m1_steps(rec, ws, (u32)lo), sb = add_m2_steps(rec, ws, (u32)k);
                                int sp = add_step(rec, 2, (u8)sa, (u8)sb, p);
                                int sr = add_m1_steps(rec, ws, (u32)r1);
                                int sx = add_step(rec, fop, (u8)sp, (u8)sr, Q);
                                wrap_target(rec, sx, anchor_reg, wrap_op, T); hits++;
                            } else if (max_rem_tier >= 2) {
                                int r2 = ws.find_m2(rem);
                                if (r2 >= 0) {
                                    Recipe rec; rec.target_idx = ti;
                                    int sa = add_m1_steps(rec, ws, (u32)lo), sb = add_m2_steps(rec, ws, (u32)k);
                                    int sp = add_step(rec, 2, (u8)sa, (u8)sb, p);
                                    int sr = add_m2_steps(rec, ws, (u32)r2);
                                    int sx = add_step(rec, fop, (u8)sp, (u8)sr, Q);
                                    wrap_target(rec, sx, anchor_reg, wrap_op, T); hits++;
                                }
                            }
                        }
                    }
                }
                lo++;
            }
        };

        // --- Hyperbola Scanner 3: M2 * M2 ≈ Q (5..8 ops! Walks entire 250k hyperbola in 0.25ms/target!) ---
        auto scan_m2m2_hyperbola = [&](int ti, i64 T, i64 Q, int anchor_reg, u8 wrap_op, int max_rem_tier, int max_hits) {
            const auto& M = ws.m2_vals;
            size_t n = M.size();
            if (n < 2) return;
            size_t lo = 0;
            size_t hi = n - 1;
            // Start lo at lowest entry where M[lo] * M[hi] >= Q/2
            if ((i128)M[0] * M[hi] < Q) {
                i64 min_lo = Q / M[hi];
                lo = (size_t)(std::lower_bound(M.begin(), M.end(), min_lo) - M.begin());
                if (lo > 0) lo--;
            }
            int hits = 0;
            while (lo <= hi && hits < max_hits) {
                i128 prod = (i128)M[lo] * M[hi];
                if (prod <= lim) {
                    i64 p = (i64)prod;
                    i64 rem = (p >= Q) ? (p - Q) : (Q - p);
                    u8 fop = (p >= Q) ? 1 : 0;
                    if (rem == 0) {
                        Recipe rec; rec.target_idx = ti;
                        int sa = add_m2_steps(rec, ws, (u32)lo), sb = add_m2_steps(rec, ws, (u32)hi);
                        int sp = add_step(rec, 2, (u8)sa, (u8)sb, p);
                        wrap_target(rec, sp, anchor_reg, wrap_op, T); hits++;
                    } else {
                        int rr = ws.find_r(rem);
                        if (rr >= 0) {
                            Recipe rec; rec.target_idx = ti;
                            int sa = add_m2_steps(rec, ws, (u32)lo), sb = add_m2_steps(rec, ws, (u32)hi);
                            int sp = add_step(rec, 2, (u8)sa, (u8)sb, p);
                            int sx = add_step(rec, fop, (u8)sp, (u8)rr, Q);
                            wrap_target(rec, sx, anchor_reg, wrap_op, T); hits++;
                        } else if (max_rem_tier >= 1) {
                            int r1 = ws.find_m1(rem);
                            if (r1 >= 0) {
                                Recipe rec; rec.target_idx = ti;
                                int sa = add_m2_steps(rec, ws, (u32)lo), sb = add_m2_steps(rec, ws, (u32)hi);
                                int sp = add_step(rec, 2, (u8)sa, (u8)sb, p);
                                int sr = add_m1_steps(rec, ws, (u32)r1);
                                int sx = add_step(rec, fop, (u8)sp, (u8)sr, Q);
                                wrap_target(rec, sx, anchor_reg, wrap_op, T); hits++;
                            } else if (max_rem_tier >= 2) {
                                int r2 = ws.find_m2(rem);
                                if (r2 >= 0) {
                                    Recipe rec; rec.target_idx = ti;
                                    int sa = add_m2_steps(rec, ws, (u32)lo), sb = add_m2_steps(rec, ws, (u32)hi);
                                    int sp = add_step(rec, 2, (u8)sa, (u8)sb, p);
                                    int sr = add_m2_steps(rec, ws, (u32)r2);
                                    int sx = add_step(rec, fop, (u8)sp, (u8)sr, Q);
                                    wrap_target(rec, sx, anchor_reg, wrap_op, T); hits++;
                                }
                            }
                        }
                    }
                }
                if (prod < Q) lo++;
                else { if (!hi) break; hi--; }
            }
        };

        // --- Pass A: 1..6 op exact hits (M1, M2, R±M2, M1±M1, M1±M2, M1*M1±{0,R,M1,M2}, M1*M2±{0,R,M1}) ---
        for (int ti : rem_t) {
            i64 T = pz.targets[ti];
            if (int i1 = ws.find_m1(T); i1 >= 0) {
                Recipe rec; rec.target_idx = ti; add_m1_steps(rec, ws, (u32)i1); push_rec(rec);
            }
            if (int i2 = ws.find_m2(T); i2 >= 0) {
                Recipe rec; rec.target_idx = ti; add_m2_steps(rec, ws, (u32)i2); push_rec(rec);
            }
            // 3-op R ± M2
            for (const auto& [rv, rr] : ws.act) {
                if (T > rv) {
                    if (int j = ws.find_m2(T - rv); j >= 0) {
                        Recipe rec; rec.target_idx = ti; int s = add_m2_steps(rec, ws, (u32)j);
                        add_step(rec, 0, rr, (u8)s, T); push_rec(rec);
                    }
                } else if (rv > T) {
                    if (int j = ws.find_m2(rv - T); j >= 0) {
                        Recipe rec; rec.target_idx = ti; int s = add_m2_steps(rec, ws, (u32)j);
                        add_step(rec, 1, rr, (u8)s, T); push_rec(rec);
                    }
                }
                if ((i128)T + rv <= lim) {
                    if (int j = ws.find_m2(T + rv); j >= 0) {
                        Recipe rec; rec.target_idx = ti; int s = add_m2_steps(rec, ws, (u32)j);
                        add_step(rec, 1, (u8)s, rr, T); push_rec(rec);
                    }
                }
            }
            // 4-op M1 ± M2
            if (t_best[ti] >= 3) {
                int h2 = 0;
                for (u32 i = 0; i < (u32)ws.m1.size() && h2 < 8; ++i) {
                    i64 mv = ws.m1[i].val;
                    if (T > mv) {
                        if (int j = ws.find_m2(T - mv); j >= 0) {
                            Recipe rec; rec.target_idx = ti;
                            int sa = add_m1_steps(rec, ws, i), sb = add_m2_steps(rec, ws, (u32)j);
                            add_step(rec, 0, (u8)sa, (u8)sb, T); push_rec(rec); h2++;
                        }
                    } else if (mv > T) {
                        if (int j = ws.find_m2(mv - T); j >= 0) {
                            Recipe rec; rec.target_idx = ti;
                            int sa = add_m1_steps(rec, ws, i), sb = add_m2_steps(rec, ws, (u32)j);
                            add_step(rec, 1, (u8)sa, (u8)sb, T); push_rec(rec); h2++;
                        }
                    }
                    if ((i128)T + mv <= lim) {
                        if (int j = ws.find_m2(T + mv); j >= 0) {
                            Recipe rec; rec.target_idx = ti;
                            int sa = add_m1_steps(rec, ws, i), sb = add_m2_steps(rec, ws, (u32)j);
                            add_step(rec, 1, (u8)sb, (u8)sa, T); push_rec(rec); h2++;
                        }
                    }
                }
            }
            // 3..6 op M1 * M1 ± {0, R, M1, M2} hyperbola (0.005ms!)
            scan_m1m1_hyperbola(ti, T, T, -1, 0, 2, 8);
            // 4..6 op M1 * M2 ± {0, R, M1} hyperbola (0.01ms!)
            scan_m1m2_hyperbola(ti, T, T, -1, 0, 1, 8);

            // Target-Feedback Delta Hyperbola: T = r_near ± (M1 * M1 ± {0,R,M1}) and r_near ± (M1 * M2 ± {0,R}) (4..6 ops!)
            auto it = std::lower_bound(ws.act.begin(), ws.act.end(), std::make_pair(T, (u8)0));
            int pos = (int)(it - ws.act.begin());
            for (int k = std::max(0, pos - 2); k <= std::min((int)ws.act.size() - 1, pos + 1); ++k) {
                i64 rv = ws.act[k].first; u8 rr = ws.act[k].second;
                if (rv == T || bit_len(rv) < st.max_bits - 6) continue;
                i64 delta = (T > rv) ? (T - rv) : (rv - T);
                u8 wop = (T > rv) ? 0 : 1;
                scan_m1m1_hyperbola(ti, T, delta, rr, wop, 1, 6);
                scan_m1m2_hyperbola(ti, T, delta, rr, wop, 0, 6);
            }
        }

        // --- Pass B: 4..6 op Additive M2 ± M2 + Multiplicative M2 * M2 ± {0, R} (5..6 ops!) ---
        if (gmin >= 4 && ws.m2_vals.size() >= 2) {
            for (int ti : rem_t) {
                if (t_best[ti] <= 4 && t_cnt[ti] >= 4) continue;
                i64 T = pz.targets[ti];
                // 4..5 op additive M2 ± M2
                scan_m2_add(ws.m2_vals, T, 10, h_sum, h_diff);
                for (auto [ia, ib] : h_sum) {
                    Recipe rec; rec.target_idx = ti;
                    int sa = add_m2_steps(rec, ws, ia), sb = add_m2_steps(rec, ws, ib);
                    add_step(rec, 0, (u8)sa, (u8)sb, T); push_rec(rec);
                }
                for (auto [ih, il] : h_diff) {
                    Recipe rec; rec.target_idx = ti;
                    int sa = add_m2_steps(rec, ws, ih), sb = add_m2_steps(rec, ws, il);
                    add_step(rec, 1, (u8)sa, (u8)sb, T); push_rec(rec);
                }
                // 5..6 op multiplicative M2 * M2 ± {0, R} hyperbola (0.2ms!)
                if (gmin >= 5) scan_m2m2_hyperbola(ti, T, T, -1, 0, 0, 8);
            }
        }

        // --- Pass C: 6..7 op Deeper Hyperbolas (M1*M2±M2, M2*M2±M1, Delta M1*M2±M1, Delta M2±M2) ---
        if (gmin >= 6) {
            for (int ti : rem_t) {
                if (t_best[ti] <= 5) continue;
                i64 T = pz.targets[ti];
                scan_m1m2_hyperbola(ti, T, T, -1, 0, 2, 8);   // (m1 * m2) ± m2 (<= 7 ops)
                scan_m2m2_hyperbola(ti, T, T, -1, 0, 1, 8);   // (m2 * m2) ± m1 (<= 7 ops)
                // Delta feedback: T = r_near ± (m1 * m2 ± m1) or r_near ± (m2 * m2 ± {0,R})
                auto it = std::lower_bound(ws.act.begin(), ws.act.end(), std::make_pair(T, (u8)0));
                int pos = (int)(it - ws.act.begin());
                for (int k = std::max(0, pos - 2); k <= std::min((int)ws.act.size() - 1, pos + 1); ++k) {
                    i64 rv = ws.act[k].first; u8 rr = ws.act[k].second;
                    if (rv == T || bit_len(rv) < st.max_bits - 6) continue;
                    i64 delta = (T > rv) ? (T - rv) : (rv - T);
                    u8 wop = (T > rv) ? 0 : 1;
                    scan_m1m2_hyperbola(ti, T, delta, rr, wop, 1, 6);
                    scan_m2m2_hyperbola(ti, T, delta, rr, wop, 0, 6);
                }
            }
        }

        // --- Pass D: 7..8 op 50-bit Killer (M2*M2 ± M2 + Delta M2*M2 ± M1 + Delta M1*M2 ± M2) ---
        if (all_cands.empty()) {
            for (int ti : rem_t) {
                if (all_cands.size() >= 28) break;
                i64 T = pz.targets[ti];
                scan_m2m2_hyperbola(ti, T, T, -1, 0, 2, 6);  // (m2 * m2) ± m2 (<= 8 ops; hits 50-bit!)
                auto it = std::lower_bound(ws.act.begin(), ws.act.end(), std::make_pair(T, (u8)0));
                int pos = (int)(it - ws.act.begin());
                for (int k = std::max(0, pos - 1); k <= std::min((int)ws.act.size() - 1, pos); ++k) {
                    i64 rv = ws.act[k].first; u8 rr = ws.act[k].second;
                    if (rv == T || bit_len(rv) < st.max_bits - 6) continue;
                    i64 delta = (T > rv) ? (T - rv) : (rv - T);
                    u8 wop = (T > rv) ? 0 : 1;
                    scan_m1m2_hyperbola(ti, T, delta, rr, wop, 2, 4);
                    scan_m2m2_hyperbola(ti, T, delta, rr, wop, 1, 4);
                }
            }
        }

        // --- Pass E: Shared-Intermediate Steiner Selection & Target-Feedback Commit ---
        if (!all_cands.empty()) {
            shared_pairs.clear();
            for (const auto& rec : all_cands)
                for (int k = 0; k + 1 < (int)rec.n_steps; ++k) shared_pairs.push_back({rec.steps[k].val, rec.target_idx});
            std::sort(shared_pairs.begin(), shared_pairs.end());
            shared_pairs.erase(std::unique(shared_pairs.begin(), shared_pairs.end()), shared_pairs.end());

            std::vector<std::pair<i64, int>> val_cnt;
            std::unordered_set<i64> shared_inter;
            for (size_t i = 0; i < shared_pairs.size(); ) {
                size_t j = i + 1;
                while (j < shared_pairs.size() && shared_pairs[j].first == shared_pairs[i].first) j++;
                if (j - i >= 2) {
                    val_cnt.push_back({shared_pairs[i].first, (int)(j - i - 1)});
                    shared_inter.insert(shared_pairs[i].first);
                }
                i = j;
            }
            auto get_sh = [&](i64 v) {
                auto it = std::lower_bound(val_cnt.begin(), val_cnt.end(), std::make_pair(v, 0));
                return (it != val_cnt.end() && it->first == v) ? it->second : 0;
            };

            i64 pair_th = std::max<i64>(1LL << std::max(10, st.max_bits - 10), st.max_t / 48);
            int best_i = 0; double best_sc = 1e18;
            for (size_t i = 0; i < all_cands.size(); ++i) {
                const auto& rec = all_cands[i];
                int scnt = 0, bkills = 0;
                for (int k = 0; k + 1 < (int)rec.n_steps; ++k) {
                    i64 iv = rec.steps[k].val;
                    scnt += get_sh(iv);
                    for (int oti : rem_t) if (oti != rec.target_idx && pz.targets[oti] == iv) bkills++;
                }
                i64 T = pz.targets[rec.target_idx];
                int peers = 0;
                for (int oti : rem_t) if (oti != rec.target_idx && std::llabs(pz.targets[oti] - T) < pair_th) peers++;
                double hi_b = (bit_len(T) >= st.max_bits - 1) ? 1.0 : 0.0;
                double sc = (double)rec.cost - cfg.w_shared * std::min(scnt, 5) - 1.8 * bkills
                            - cfg.w_high * hi_b - 0.15 * std::min(peers, 4) + cfg.jitter * u01(rng);
                if (sc < best_sc) { best_sc = sc; best_i = (int)i; }
            }
            if (DBG) {
                std::cerr << "  w" << wave << " |R|=" << ws.act.size() << " |M1|=" << ws.m1.size()
                          << " |M2|=" << ws.m2.size() << " rem=" << rem_t.size()
                          << " minc=" << gmin << " pick=" << (int)all_cands[best_i].cost
                          << " nc=" << all_cands.size() << " prog=" << st.prog.size() << "\n";
            }
            if (!st.emit_recipe(all_cands[best_i], shared_inter)) return false;
            continue;
        }

        // --- Pass F: Guaranteed-Progress Tight M2*M2 Bridge Hub (only if <=8 op missed!) ---
        Recipe best_br; i64 best_rem = std::numeric_limits<i64>::max();
        int ti0 = rem_t[0]; i64 T0 = pz.targets[ti0];
        const auto& M = ws.m2_vals;
        if (M.size() >= 2) {
            size_t lo = 0, hi = M.size() - 1;
            if ((i128)M[0] * M[hi] < T0) {
                lo = (size_t)(std::lower_bound(M.begin(), M.end(), T0 / M[hi]) - M.begin());
                if (lo > 0) lo--;
            }
            while (lo <= hi) {
                i128 prod = (i128)M[lo] * M[hi];
                if (prod <= lim) {
                    i64 p = (i64)prod, rem = std::llabs(T0 - p);
                    if (rem < best_rem && st.find_valid_reg(p) < 0) {
                        best_rem = rem;
                        Recipe rec; rec.target_idx = -1;
                        int sa = add_m2_steps(rec, ws, (u32)lo), sb = add_m2_steps(rec, ws, (u32)hi);
                        add_step(rec, 2, (u8)sa, (u8)sb, p); finalize_cost(rec, st);
                        best_br = rec;
                    }
                }
                if (prod < T0) lo++; else { if (!hi) break; hi--; }
            }
        }
        if (best_br.n_steps == 0) {
            int br = ws.act[0].second; i64 bd = std::llabs(T0 - ws.act[0].first);
            for (const auto& [rv, rr] : ws.act) { i64 d = std::llabs(T0 - rv); if (d < bd) { bd = d; br = rr; } }
            int sr = ws.act[0].second;
            for (const auto& [rv, rr] : ws.act) if (rv <= bd) sr = rr;
            u8 op = (T0 > st.val[br]) ? 0 : 1;
            i64 nv = (op == 0) ? (st.val[br] + st.val[sr]) : (st.val[br] - st.val[sr]);
            if (nv > 0 && nv <= lim && st.find_valid_reg(nv) < 0) {
                Recipe rec; rec.target_idx = -1; add_step(rec, op, (u8)br, (u8)sr, nv); finalize_cost(rec, st);
                best_br = rec;
            }
        }
        if (DBG) {
            std::cerr << "  w" << wave << " BRIDGE |R|=" << ws.act.size() << " |M2|=" << ws.m2.size()
                      << " rem=" << rem_t.size() << " bcost=" << (int)best_br.cost
                      << " brem=" << bit_len(best_rem) << "b prog=" << st.prog.size() << "\n";
        }
        std::unordered_set<i64> empty_sh;
        if (best_br.n_steps == 0 || !st.emit_recipe(best_br, empty_sh)) return false;
    }
    return st.n_done == st.n_targets;
}

static std::vector<Puzzle> parse_stdin_puzzles() {
    std::vector<std::string> tok; std::string s;
    while (std::cin >> s) tok.push_back(s);
    std::vector<Puzzle> puzzles;
    std::unordered_set<std::string> seen;
    size_t idx = 0, n = tok.size();
    while (idx + 3 <= n) {
        Puzzle pz; pz.id = tok[idx];
        try {
            pz.limit = std::stoll(tok[idx + 1]);
            int ns = std::stoi(tok[idx + 2]); idx += 3;
            if (idx + (size_t)ns + 1 > n) break;
            pz.starts.resize(ns);
            for (int k = 0; k < ns; ++k) pz.starts[k] = std::stoll(tok[idx++]);
            int nt = std::stoi(tok[idx++]);
            if (idx + (size_t)nt > n) break;
            pz.targets.resize(nt);
            for (int k = 0; k < nt; ++k) pz.targets[k] = std::stoll(tok[idx++]);
        } catch (...) { break; }
        if (idx < n) {
            try {
                size_t pos = 0; int plen = std::stoi(tok[idx], &pos);
                if (pos == tok[idx].size() && plen >= 0 && idx + 1 + (size_t)plen * 4 <= n) {
                    bool is_prog = (plen == 0) || (tok[idx + 1] == "+" || tok[idx + 1] == "-" || tok[idx + 1] == "*" || tok[idx + 1] == "/");
                    if (is_prog) idx += 1 + (size_t)plen * 4;
                }
            } catch (...) {}
        }
        if (!seen.count(pz.id)) { seen.insert(pz.id); puzzles.push_back(std::move(pz)); }
    }
    return puzzles;
}

static void print_prog_line(const std::string& pid, const std::vector<Inst>& prog) {
    std::cout << pid << ' ' << prog.size();
    for (const auto& ins : prog)
        std::cout << ' ' << OP_CH[ins.op] << ' ' << (int)ins.a << ' ' << (int)ins.b << ' ' << (int)ins.d;
    std::cout << '\n';
}

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    double secs_budget = 10.0; u64 base_seed = 1; int m2_cap = 380000; int multi_out = 1;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--multi-out" && i + 1 < argc) multi_out = std::max(1, std::atoi(argv[++i]));
        else pos.push_back(arg);
    }
    if (pos.size() >= 1) secs_budget = std::max(0.5, std::atof(pos[0].c_str()));
    if (pos.size() >= 2) base_seed = std::strtoull(pos[1].c_str(), nullptr, 10);
    if (pos.size() >= 3) m2_cap = std::max(50000, std::atoi(pos[2].c_str()));

    auto puzzles = parse_stdin_puzzles();
    if (puzzles.empty()) return 0;

    Workspace ws; LiveState st;
    for (const auto& pz : puzzles) {
        double t0 = now_sec(), t_end = t0 + secs_budget;
        std::vector<Solution> pool;
        int restarts = 0, sched_fail = 0, cfail = 0;

        while (restarts == 0 || now_sec() < t_end) {
            std::mt19937_64 rng(base_seed * 0x9e3779b97f4a7c15ULL + (u64)restarts * 1000003ULL + 17ULL);
            SolverConfig cfg;
            cfg.m2_cap = m2_cap;
            cfg.spine_mode = restarts % 4;
            cfg.max_pool = 42 + (restarts % 3);  // 42..44 (always >= 4 scratch regs)
            cfg.n_tier1 = 20 + (int)(rng() % 9); // 20..28 rich multi-scale multiplier atoms
            cfg.n_tier2 = (int)(rng() % 5);      // 0..4 high-scale super-hubs
            cfg.w_shared = 0.40 + 0.12 * (restarts % 5);
            cfg.w_high = (restarts % 3 == 0) ? 0.10 : ((restarts % 3 == 1) ? 0.25 : -0.10);
            cfg.jitter = (restarts == 0) ? 0.06 : (0.08 + 0.07 * (restarts % 5));

            st.init(pz, cfg.max_pool);
            build_phase1_basis(st, cfg, rng);
            bool ok_run = run_phase2_avalanche(st, ws, cfg, rng);
            restarts++;
            if (!ok_run) { cfail++; continue; }
            std::vector<i64> ivals;
            auto pruned = prune_dead(pz, st.prog, ivals);
            int tr = 0, rp = 0;
            if (!verify_prog(pz, pruned, &tr, &rp)) { sched_fail++; continue; }
            pool.push_back({std::move(pruned), std::move(ivals), tr, rp});
        }

        std::sort(pool.begin(), pool.end(), [](const Solution& a, const Solution& b) {
            return a.prog.size() != b.prog.size() ? a.prog.size() < b.prog.size() : a.t_reused > b.t_reused;
        });

        std::vector<size_t> sel; int div65 = 0;
        for (size_t i = 0; i < pool.size() && (int)sel.size() < multi_out; ++i) {
            bool ok = true;
            for (size_t j : sel) if (jaccard_sorted(pool[i].internal_vals, pool[j].internal_vals) >= 0.65) { ok = false; break; }
            if (ok) { sel.push_back(i); div65++; }
        }
        if ((int)sel.size() < multi_out) {
            for (size_t i = 0; i < pool.size() && (int)sel.size() < multi_out; ++i) {
                if (std::find(sel.begin(), sel.end(), i) != sel.end()) continue;
                bool ok = true;
                for (size_t j : sel) if (jaccard_sorted(pool[i].internal_vals, pool[j].internal_vals) >= 0.88) { ok = false; break; }
                if (ok) sel.push_back(i);
            }
        }
        for (size_t idx : sel) print_prog_line(pz.id, pool[idx].prog);

        double el = now_sec() - t0;
        if (!sel.empty()) {
            const auto& b = pool[sel[0]];
            std::cerr << "[mitm_fb] " << pz.id << " best=" << b.prog.size()
                      << " t_reused=" << b.t_reused << "/" << pz.targets.size()
                      << " rp=" << b.regpeak << " restarts=" << restarts
                      << " valid=" << pool.size() << " out=" << sel.size()
                      << " div65=" << div65 << " sched_fail=" << sched_fail
                      << " cfail=" << cfail << " t=" << std::fixed << std::setprecision(2) << el << "s\n";
        } else {
            std::cerr << "[mitm_fb] " << pz.id << " NO_VALID_SOL restarts=" << restarts
                      << " sched_fail=" << sched_fail << " cfail=" << cfail << "\n";
        }
    }
    return 0;
}
