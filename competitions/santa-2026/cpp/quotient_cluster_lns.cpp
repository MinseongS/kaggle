// Santa 2026 — Affine-Quotient Preimage Reduction & Multi-Target Bilinear Cluster LNS
// Coupled with Live <= 48 Cluster-Friendly Register Scheduling (bin/quotient_cluster_lns)
//
// Compile:
//   g++ -O3 -std=c++20 -march=native cpp/quotient_cluster_lns.cpp -o bin/quotient_cluster_lns
//
// CLI:
//   bin/quotient_cluster_lns <secs> <seed> [max_cluster_sz=6] [knn_k=96] [neutral_prob=0.35]
//   VW_CPU=1 uses clock_gettime(CLOCK_PROCESS_CPUTIME_ID).

#include "core.h"

#include <cmath>
#include <cstdlib>
#include <ctime>
#include <limits>
#include <numeric>

static const bool USECPU = (std::getenv("VW_CPU") && std::atoi(std::getenv("VW_CPU")) != 0);
static const bool QDEBUG = (std::getenv("QCLNS_DEBUG") && std::atoi(std::getenv("QCLNS_DEBUG")) != 0);

static inline double nowSec() {
    if (USECPU) {
        timespec ts;
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
        return ts.tv_sec + ts.tv_nsec * 1e-9;
    }
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static inline u64 isqrt_u64(u64 x) {
    if (x == 0) return 0;
    u64 r = (u64)std::sqrt((long double)x);
    while ((u128)(r + 1) * (u128)(r + 1) <= (u128)x) ++r;
    while ((u128)r * (u128)r > (u128)x) --r;
    return r;
}

static inline size_t hash64(u64 x) {
    x ^= x >> 31;
    x *= 0x9E3779B97F4A7C15ULL;
    x ^= x >> 29;
    return (size_t)x;
}

// ---------- Exact standalone 48-register program verifier ----------
struct ProgRec {
    std::vector<std::array<int, 4>> prog;
    std::vector<char> ops;
    size_t size() const { return prog.size(); }
};

static bool verifyProg(const ProgRec &P, int *out_peak = nullptr, int *out_tight46 = nullptr) {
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
    if (out_peak || out_tight46) {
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
    if (out_peak || out_tight46) {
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
        for (int k = 0; k < L; ++k) {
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
    }
    return true;
}

// ---------- Fast cache-friendly hash map with 128KB L2 Bloom filter ----------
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
    static constexpr size_t BLOOM_WORDS = 16384; // 1M bits = 128 KB (L2 cache)
    static constexpr size_t BLOOM_MASK = BLOOM_WORDS - 1;

    FastWMap() : bloom(BLOOM_WORDS, 0) {}

    void reset(size_t cap) {
        size_t n = 16;
        while (n < cap * 2) n <<= 1;
        if (n > tab.size()) {
            tab.assign(n, {0, -1, 0});
            gen = 0;
        }
        mask = tab.size() - 1;
        if (++gen == 0) {
            for (auto &s : tab) s.g = 0;
            gen = 1;
        }
        std::memset(bloom.data(), 0, BLOOM_WORDS * sizeof(u64));
    }

    inline int get(u64 key) const {
        size_t h = hash64(key);
        if (!(bloom[(h >> 6) & BLOOM_MASK] & (1ULL << (h & 63)))) return -1;
        size_t i = h & mask;
        while (tab[i].g == gen) {
            if (tab[i].k == key) return tab[i].v;
            i = (i + 1) & mask;
        }
        return -1;
    }

    inline int putOrGet(u64 key, int val, bool &inserted) {
        size_t h = hash64(key);
        bloom[(h >> 6) & BLOOM_MASK] |= (1ULL << (h & 63));
        size_t i = h & mask;
        while (tab[i].g == gen) {
            if (tab[i].k == key) {
                inserted = false;
                return tab[i].v;
            }
            i = (i + 1) & mask;
        }
        tab[i] = {key, val, gen};
        inserted = true;
        return val;
    }
};

// Tiny L1-resident hash map for U (size <= 2048)
struct SmallUMap {
    struct Slot {
        u64 k;
        int v;
        uint32_t g;
    };
    std::vector<Slot> tab;
    uint32_t gen = 1;
    size_t mask = 0;

    void reset(size_t cap) {
        size_t n = 16;
        while (n < cap * 4) n <<= 1;
        if (n > tab.size()) {
            tab.assign(n, {0, -1, 0});
            gen = 0;
        }
        mask = tab.size() - 1;
        if (++gen == 0) {
            for (auto &s : tab) s.g = 0;
            gen = 1;
        }
    }

    inline int get(u64 key) const {
        size_t i = hash64(key) & mask;
        while (tab[i].g == gen) {
            if (tab[i].k == key) return tab[i].v;
            i = (i + 1) & mask;
        }
        return -1;
    }

    inline void put(u64 key, int val) {
        size_t i = hash64(key) & mask;
        while (tab[i].g == gen) {
            if (tab[i].k == key) { tab[i].v = val; return; }
            i = (i + 1) & mask;
        }
        tab[i] = {key, val, gen};
    }
};

// ---------- DAG Analysis (tmask, priv, lifetimes) ----------
struct DagMeta {
    std::vector<int> order;
    std::vector<uint64_t> tmask;
    std::vector<int> node_tid;    // -1 if not a non-start alive target
    std::vector<int> target_node; // tid -> node idx in S.V (up to 64)
    std::vector<int> priv;        // tid -> |Excl(1<<tid)|
    std::vector<int> users;       // node -> user count
    std::vector<int> life;        // node -> lifetime span in current schedule (or topo)
    int nt = 0;
};

static bool analyzeDag(const State &S, const ProgRec &cur_prog, DagMeta &M) {
    int n = (int)S.V.size();
    if (!topo(S, M.order)) return false;

    M.tmask.assign(n, 0ULL);
    M.node_tid.assign(n, -1);
    M.target_node.clear();
    M.users.assign(n, 0);

    for (int i = 0; i < n; ++i) {
        if (!S.V[i].alive) continue;
        if (!S.V[i].start) {
            M.users[S.V[i].a]++;
            M.users[S.V[i].b]++;
            if (S.V[i].target && (int)M.target_node.size() < 64) {
                int tid = (int)M.target_node.size();
                M.node_tid[i] = tid;
                M.target_node.push_back(i);
                M.tmask[i] = (1ULL << tid);
            }
        }
    }
    M.nt = (int)M.target_node.size();

    for (int idx = (int)M.order.size() - 1; idx >= 0; --idx) {
        int u = M.order[idx];
        if (!S.V[u].alive || S.V[u].start) continue;
        M.tmask[S.V[u].a] |= M.tmask[u];
        M.tmask[S.V[u].b] |= M.tmask[u];
    }

    M.priv.assign(M.nt, 0);
    for (int i = 0; i < n; ++i) {
        if (!S.V[i].alive || S.V[i].start) continue;
        uint64_t tm = M.tmask[i];
        if (tm != 0 && (tm & (tm - 1)) == 0) {
            int tid = __builtin_ctzll(tm);
            M.priv[tid]++;
        }
    }

    M.life.assign(n, 0);
    std::unordered_map<u64, int> val_to_node;
    val_to_node.reserve(n * 2);
    for (int i = 0; i < n; ++i) if (S.V[i].alive) val_to_node[S.V[i].v] = i;

    std::vector<int> def_step(n, -1), last_step(n, -1);
    u64 R[NR];
    bool valid[NR];
    std::memset(valid, 0, sizeof(valid));
    for (int i = 0; i < (int)STARTS.size(); ++i) {
        R[i] = STARTS[i];
        valid[i] = true;
        auto it = val_to_node.find(STARTS[i]);
        if (it != val_to_node.end()) def_step[it->second] = 0;
    }
    bool sim_ok = true;
    for (int k = 0; k < (int)cur_prog.prog.size(); ++k) {
        int a = cur_prog.prog[k][1], b = cur_prog.prog[k][2], d = cur_prog.prog[k][3];
        if (a < 0 || a >= NR || b < 0 || b >= NR || d < 0 || d >= NR || !valid[a] || !valid[b]) {
            sim_ok = false; break;
        }
        auto ita = val_to_node.find(R[a]);
        if (ita != val_to_node.end()) last_step[ita->second] = k + 1;
        auto itb = val_to_node.find(R[b]);
        if (itb != val_to_node.end()) last_step[itb->second] = k + 1;
        u64 out = 0;
        if (!apply(cur_prog.ops[k], R[a], R[b], out)) { sim_ok = false; break; }
        R[d] = out;
        valid[d] = true;
        auto itd = val_to_node.find(out);
        if (itd != val_to_node.end() && def_step[itd->second] < 0) def_step[itd->second] = k + 1;
    }
    if (sim_ok) {
        for (int i = 0; i < n; ++i) {
            if (def_step[i] >= 0 && last_step[i] >= def_step[i]) {
                M.life[i] = last_step[i] - def_step[i];
            }
        }
    } else {
        std::vector<int> pos(n, 0);
        for (int k = 0; k < (int)M.order.size(); ++k) pos[M.order[k]] = k;
        for (int i = 0; i < n; ++i) if (S.V[i].alive && !S.V[i].start) {
            last_step[S.V[i].a] = std::max(last_step[S.V[i].a], pos[i]);
            last_step[S.V[i].b] = std::max(last_step[S.V[i].b], pos[i]);
        }
        for (int i = 0; i < n; ++i) if (S.V[i].alive && last_step[i] > pos[i]) {
            M.life[i] = last_step[i] - pos[i];
        }
    }
    return true;
}

// ---------- Coupled Cluster-Friendly Live <= 48 Scheduler ----------
struct SchedResult {
    bool ok = false;
    int regpeak = NR + 1;
    int tight_ge46 = 1 << 20;
    ProgRec prog;
};

static SchedResult schedule_cluster_live48(const State &S, const ProgRec &guide_prog, int tries = 24, int max_good_evals = 4) {
    SchedResult best_res;
    int n = (int)S.V.size();
    std::vector<std::vector<int>> usersOf(n);
    for (int i = 0; i < n; ++i) {
        if (S.V[i].alive && !S.V[i].start) {
            usersOf[S.V[i].a].push_back(i);
            if (S.V[i].b != S.V[i].a) usersOf[S.V[i].b].push_back(i);
        }
    }

    std::vector<int> order;
    if (!topo(S, order)) return best_res;
    std::vector<uint64_t> tmask(n, 0ULL);
    int nt = 0;
    for (int i = 0; i < n; ++i) {
        if (S.V[i].alive && !S.V[i].start && S.V[i].target && nt < 64) {
            tmask[i] = (1ULL << nt);
            nt++;
        }
    }
    for (int idx = (int)order.size() - 1; idx >= 0; --idx) {
        int u = order[idx];
        if (!S.V[u].alive || S.V[u].start) continue;
        tmask[S.V[u].a] |= tmask[u];
        tmask[S.V[u].b] |= tmask[u];
    }
    std::vector<uint8_t> is_priv(n, 0);
    std::vector<uint8_t> is_hub(n, 0);
    for (int i = 0; i < n; ++i) {
        if (!S.V[i].alive || S.V[i].start) continue;
        uint64_t tm = tmask[i];
        if (tm != 0 && (tm & (tm - 1)) == 0) is_priv[i] = 1;
        if ((int)usersOf[i].size() >= 3) is_hub[i] = 1;
    }

    // Extract proven schedule order hints from guide_prog (critical for regwall mazes!)
    std::unordered_map<u64, int> orig_step;
    orig_step.reserve(guide_prog.size() * 2 + 64);
    {
        u64 R[NR];
        bool valid[NR];
        std::memset(valid, 0, sizeof(valid));
        for (int i = 0; i < (int)STARTS.size(); ++i) {
            R[i] = STARTS[i];
            valid[i] = true;
            orig_step[STARTS[i]] = 0;
        }
        for (int k = 0; k < (int)guide_prog.size(); ++k) {
            int a = guide_prog.prog[k][1], b = guide_prog.prog[k][2], d = guide_prog.prog[k][3];
            if (a < 0 || a >= NR || b < 0 || b >= NR || d < 0 || d >= NR || !valid[a] || !valid[b]) break;
            u64 out = 0;
            if (!apply(guide_prog.ops[k], R[a], R[b], out)) break;
            R[d] = out;
            valid[d] = true;
            if (!orig_step.count(out)) orig_step[out] = k + 1;
        }
    }

    // Compute hint_asap (earliest ready based on operands) and hint_alap (cluster completion step)
    int max_step = (int)guide_prog.size() + 1;
    std::vector<int> hint_orig(n, -1);
    std::vector<int> hint_asap(n, 0);
    std::vector<int> hint_alap(n, max_step);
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
    // Forward pass for asap of new nodes
    for (int u : order) {
        if (!S.V[u].alive || S.V[u].start) continue;
        if (hint_orig[u] >= 0) {
            hint_asap[u] = hint_orig[u];
        } else {
            hint_asap[u] = std::max(hint_asap[S.V[u].a], hint_asap[S.V[u].b]);
        }
    }
    // Backward pass: new nodes inherit max asap of their cone sinks so mini-cones fire back-to-back!
    for (int idx = (int)order.size() - 1; idx >= 0; --idx) {
        int u = order[idx];
        if (!S.V[u].alive || S.V[u].start) continue;
        if (hint_orig[u] >= 0) {
            hint_alap[u] = hint_orig[u];
        } else if (usersOf[u].empty()) {
            hint_alap[u] = hint_asap[u];
        } else {
            int mn = max_step;
            for (int v : usersOf[u]) mn = std::min(mn, hint_alap[v]);
            hint_alap[u] = std::max(hint_asap[u], mn);
        }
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

        cur.prog.clear();
        cur.ops.clear();
        int regpeak = live;
        int tight46 = 0;
        bool ok = true;

        for (int step = 0; step < total; ++step) {
            if (ready.empty()) { ok = false; break; }
            int bi = -1;
            int bs = std::numeric_limits<int>::max();
            for (size_t k = 0; k < ready.size(); ++k) {
                int i = ready[k];
                const Val &x = S.V[i];
                int a = x.a, b = x.b;
                int freed = (remUses[a] == 1) + (b != a && remUses[b] == 1);
                if (!usersOf[i].empty() && nfree + freed == 0) continue;
                int grow = (usersOf[i].empty() ? 0 : 1) - freed;
                bool is_new = (hint_orig[i] < 0);

                int sc = 0;
                if (t == 0) {
                    // Strict order-guided ALAP (only force grow<0 early when live>=45)
                    if (live >= 45 && grow < 0) sc = -100000 + grow * 1000 + hint_alap[i];
                    else if (is_new && usersOf[i].empty()) sc = -50000 + hint_alap[i];
                    else sc = hint_alap[i] * 8 + (is_new ? 2 : 0) + (live >= 45 ? grow * 4000 : 0);
                } else if (t == 1) {
                    // Exact order-guided pure hint_alap (100% faithful to guide_prog on U)
                    sc = hint_alap[i] * 8 + (is_new ? 1 : 0);
                    if (live >= 46) sc += grow * 5000;
                } else if (t == 2) {
                    // Order-guided ASAP for new nodes + finish open new mini-cones immediately!
                    bool open_new = (is_new && ((hint_orig[a] < 0) || (hint_orig[b] < 0)));
                    if (grow < 0) sc = -100000 + grow * 1000 + hint_asap[i];
                    else if (open_new) sc = -40000 + grow * 500 + hint_asap[i];
                    else sc = hint_asap[i] * 8 + (live >= 45 ? grow * 2000 : 0);
                } else if (t == 3) {
                    // Order-guided with aggressive grow<0 drain + open private cone completion
                    if (grow < 0) sc = -100000 + grow * 2000 + hint_alap[i];
                    else {
                        sc = hint_alap[i] * 8;
                        if (is_priv[i] && (is_priv[a] || is_priv[b])) sc -= 24;
                        if (remUses[a] == 2 && is_hub[a]) sc -= 12;
                        if (b != a && remUses[b] == 2 && is_hub[b]) sc -= 12;
                        if (live >= 44) sc += grow * 3000;
                    }
                } else if (t < 16) {
                    // Randomized order-guided schedules (local swaps around proven guide_prog!)
                    int base_h = (t % 2 == 0) ? hint_alap[i] : hint_asap[i];
                    int jit = (t < 10) ? 24 : 80;
                    if (grow < 0 && live >= 40) sc = -100000 + grow * 2000 + base_h;
                    else {
                        sc = base_h * 8 + (int)(rng() % jit);
                        if (is_new && (hint_orig[a] < 0 || hint_orig[b] < 0)) sc -= 32;
                        if (is_priv[i] || usersOf[i].empty()) {
                            bool open_a = (is_priv[a] || (born[a] >= 0 && step - born[a] <= 8));
                            bool open_b = (is_priv[b] || (born[b] >= 0 && step - born[b] <= 8));
                            if (open_a || open_b) sc -= 20;
                            if (usersOf[i].empty()) sc -= 16;
                        }
                        if (remUses[a] == 2 && is_hub[a]) sc -= 8;
                        if (b != a && remUses[b] == 2 && is_hub[b]) sc -= 8;
                        if (live >= 44) sc += grow * 3000;
                    }
                } else {
                    // From-scratch cluster-friendly heuristic (for fresh schedules on non-regwall puzzles)
                    sc = grow * 32;
                    if (is_priv[i] || usersOf[i].empty()) {
                        bool open_a = (is_priv[a] || (born[a] >= 0 && step - born[a] <= 8));
                        bool open_b = (is_priv[b] || (born[b] >= 0 && step - born[b] <= 8));
                        if (open_a || open_b) sc -= 10;
                        if (usersOf[i].empty()) sc -= 6;
                    }
                    if (remUses[a] == 2 && (is_hub[a] || (born[a] >= 0 && step - born[a] >= 25))) sc -= 4;
                    if (b != a && remUses[b] == 2 && (is_hub[b] || (born[b] >= 0 && step - born[b] >= 25))) sc -= 4;
                    sc += (int)(rng() % 10);
                }
                if (sc < bs) { bs = sc; bi = (int)k; }
            }

            int i = ready[bi];
            ready[bi] = ready.back();
            ready.pop_back();
            const Val &x = S.V[i];
            int ra = reg[x.a], rb = reg[x.b];
            if (--remUses[x.a] == 0) { free_[nfree++] = ra; live--; }
            if (x.b != x.a && --remUses[x.b] == 0) { free_[nfree++] = rb; live--; }
            if (nfree == 0) { ok = false; break; }
            int d = free_[--nfree];
            live++;
            if (live > regpeak) regpeak = live;
            if (live >= 46) tight46++;
            reg[i] = d;
            born[i] = step;
            cur.prog.push_back({0, ra, rb, d});
            cur.ops.push_back(x.op);
            if (usersOf[i].empty()) { free_[nfree++] = d; live--; }
            for (int u : usersOf[i]) if (--pend[u] == 0) ready.push_back(u);
        }

        if (ok) {
            good_found++;
            if (!best_res.ok || regpeak < best_res.regpeak ||
                (regpeak == best_res.regpeak && tight46 < best_res.tight_ge46)) {
                best_res.ok = true;
                best_res.regpeak = regpeak;
                best_res.tight_ge46 = tight46;
                best_res.prog = cur;
            }
            if (good_found >= max_good_evals) break;
        }
    }
    return best_res;
}

// ---------- Weighted Dictionary W = U U P1(U) ----------
struct Recipe {
    int16_t a; // State node index in U
    int16_t b; // State node index in U
    char op;
    int16_t score;
};

struct WEntry {
    u64 val;
    uint8_t cost;   // 0 for U, 1 for P1(U)
    uint8_t nrec;   // 0 for U, 1..3 for P1(U)
    int16_t u_node; // node index in State S.V if cost==0, else -1
    Recipe rec[3];
};

// Packed 16-byte sorted entry: wid_cost = (wid << 1) | cost (eliminates W[] load in hot loop!)
struct WVal {
    u64 val;
    uint32_t wid_cost;
    inline int wid() const { return (int)(wid_cost >> 1); }
    inline int cost() const { return (int)(wid_cost & 1U); }
};

struct ConeOp {
    u64 val;
    u64 va;
    u64 vb;
    char op;
};

struct MiniCone {
    int dep_tid;       // -1 or index in Req
    uint8_t np1;       // 0..4
    uint8_t nops;      // 0..4
    uint8_t own_cost;  // np1 + nops
    uint8_t is_novel;  // 1 if introduces a value not in orig_excl_vals
    int p1_wids[4];    // sorted distinct P1(U) wids
    ConeOp ops[4];     // bottom-up internal ops above W and dep_tid
};

struct PreGoal {
    u64 y;
    int dep_tid;       // -1 or index in Req
    int pre_p1_wid;    // -1 or wid of P1(U) value used in outer ops
    uint8_t base_cost; // 0, 1, 2, or 3
    uint8_t nouter;    // 0, 1, or 2
    ConeOp outer[2];   // bottom-up ops converting y -> T
};

struct Workspace {
    FastWMap W_map;
    SmallUMap U_map;
    std::vector<WEntry> W;
    std::vector<WVal> W_sorted;
    std::vector<WVal> W_tmp;
    std::vector<u64> U_vals;
    std::vector<int> U_nodes;
    std::vector<int> U_rank;
    std::vector<u64> rem_table;
    std::vector<int> p1_refcnt;
    std::vector<int> p1_freq;
    std::vector<int> p1_mark;
    int mark_gen = 1;
    uint32_t radix_cnt[65536];

    Workspace() {
        W.reserve(131072);
        W_sorted.reserve(131072);
        W_tmp.reserve(131072);
        p1_refcnt.reserve(131072);
        p1_freq.reserve(131072);
        p1_mark.reserve(131072);
    }

    void radixSortW() {
        size_t n = W_sorted.size();
        if (n <= 1) return;
        W_tmp.resize(n);
        WVal *src = W_sorted.data();
        WVal *dst = W_tmp.data();
        for (int pass = 0; pass < 4; ++pass) {
            int shift = pass * 16;
            std::memset(radix_cnt, 0, sizeof(radix_cnt));
            for (size_t i = 0; i < n; ++i) {
                radix_cnt[(src[i].val >> shift) & 0xFFFFU]++;
            }
            uint32_t sum = 0;
            for (int b = 0; b < 65536; ++b) {
                uint32_t c = radix_cnt[b];
                radix_cnt[b] = sum;
                sum += c;
            }
            for (size_t i = 0; i < n; ++i) {
                uint32_t bucket = (src[i].val >> shift) & 0xFFFFU;
                dst[radix_cnt[bucket]++] = src[i];
            }
            std::swap(src, dst);
        }
    }

    void buildDictionary(const State &S, const DagMeta &M, const std::vector<uint8_t> &in_excl) {
        int n = (int)S.V.size();
        U_vals.clear();
        U_nodes.clear();
        U_rank.clear();

        struct UItem { u64 val; int node; int rank; };
        std::vector<UItem> uitems;
        uitems.reserve(n);
        std::vector<int> topo_pos(n, 0);
        for (int k = 0; k < (int)M.order.size(); ++k) topo_pos[M.order[k]] = k;

        for (int i = 0; i < n; ++i) {
            if (!S.V[i].alive || in_excl[i]) continue;
            int rk = S.V[i].start ? 0 : std::max(1, 20 - M.users[i] * 2);
            uitems.push_back({S.V[i].v, i, rk});
        }
        std::sort(uitems.begin(), uitems.end(), [](const UItem &a, const UItem &b) {
            return a.val < b.val;
        });

        int m = (int)uitems.size();
        U_vals.resize(m);
        U_nodes.resize(m);
        U_rank.resize(m);

        W.clear();
        W.reserve(std::max<size_t>(100000, (size_t)m * m * 2));
        W_map.reset(std::max<size_t>(131072, (size_t)m * m * 2));
        U_map.reset(std::max<size_t>(256, (size_t)m));

        for (int i = 0; i < m; ++i) {
            U_vals[i] = uitems[i].val;
            U_nodes[i] = uitems[i].node;
            U_rank[i] = uitems[i].rank;
            int wid = (int)W.size();
            WEntry e{};
            e.val = U_vals[i];
            e.cost = 0;
            e.nrec = 0;
            e.u_node = (int16_t)U_nodes[i];
            W.push_back(e);
            bool ins = false;
            W_map.putOrGet(U_vals[i], wid, ins);
            U_map.put(U_vals[i], wid);
        }

        auto addP1 = [&](u64 val, char op, int16_t na, int16_t nb, int16_t sc) {
            int next_wid = (int)W.size();
            bool ins = false;
            int wid = W_map.putOrGet(val, next_wid, ins);
            if (ins) {
                WEntry e{};
                e.val = val;
                e.cost = 1;
                e.nrec = 1;
                e.u_node = -1;
                e.rec[0] = {na, nb, op, sc};
                W.push_back(e);
            } else if (W[wid].cost == 1) {
                WEntry &e = W[wid];
                for (int r = 0; r < e.nrec; ++r) {
                    if (e.rec[r].op == op && e.rec[r].a == na && e.rec[r].b == nb) return;
                }
                if (e.nrec < 3) {
                    e.rec[e.nrec++] = {na, nb, op, sc};
                } else {
                    int wi = 0;
                    if (e.rec[1].score > e.rec[wi].score) wi = 1;
                    if (e.rec[2].score > e.rec[wi].score) wi = 2;
                    if (sc < e.rec[wi].score) e.rec[wi] = {na, nb, op, sc};
                }
            }
        };

        for (int i = 0; i < m; ++i) {
            u64 a = U_vals[i];
            int16_t na = (int16_t)U_nodes[i];
            int rka = U_rank[i];
            int pa = topo_pos[na];
            if (a <= LIMIT - a) addP1(a + a, '+', na, na, (int16_t)(rka * 2));
            if ((u128)a * (u128)a <= (u128)LIMIT) addP1(a * a, '*', na, na, (int16_t)(rka * 2));
            if (a > 0) addP1(1ULL, '/', na, na, (int16_t)(rka * 2));

            bool mul_ok = true;
            for (int j = i + 1; j < m; ++j) {
                u64 b = U_vals[j];
                int16_t nb = (int16_t)U_nodes[j];
                int16_t sc = (int16_t)(rka + U_rank[j] + std::abs(topo_pos[nb] - pa) / 16);

                addP1(b - a, '-', nb, na, sc);
                if (b <= LIMIT - a) addP1(a + b, '+', na, nb, sc);
                if (mul_ok) {
                    u128 p = (u128)a * (u128)b;
                    if (p <= (u128)LIMIT) addP1((u64)p, '*', na, nb, sc);
                    else mul_ok = false;
                }
                if (a >= 2 && b % a == 0) addP1(b / a, '/', nb, na, sc);
            }
        }

        W_sorted.resize(W.size());
        for (size_t i = 0; i < W.size(); ++i) {
            W_sorted[i] = {W[i].val, ((uint32_t)i << 1) | (uint32_t)W[i].cost};
        }
        radixSortW();

        rem_table.resize((size_t)m * (size_t)m);
        for (int i = 0; i < m; ++i) {
            u64 u4 = U_vals[i];
            if (u4 < 2) continue;
            u64 *row = rem_table.data() + (size_t)i * (size_t)m;
            for (int j = i + 1; j < m; ++j) {
                row[j] = U_vals[j] % u4;
            }
        }

        if (p1_refcnt.size() < W.size()) {
            p1_refcnt.assign(W.size(), 0);
            p1_freq.assign(W.size(), 0);
            p1_mark.assign(W.size(), 0);
        }
    }
};

static inline int addUniqueP1(const Workspace &WS, int wid, int *arr, int np1) {
    if (wid < 0 || WS.W[wid].cost == 0) return np1;
    for (int i = 0; i < np1; ++i) if (arr[i] == wid) return np1;
    if (np1 < 4) arr[np1++] = wid;
    return np1;
}

static inline void sortSmall4(int *a, int n) {
    for (int i = 1; i < n; ++i) {
        int key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) { a[j + 1] = a[j]; j--; }
        a[j + 1] = key;
    }
}

// ---------- Step 4: Pre(T) + Fast Adaptive Bilinear Quotient MITM Synthesizer ----------
static void synthesizeTargetCones(
    const Workspace &WS,
    u64 T,
    int my_req_idx,
    const std::vector<u64> &req_vals,
    const std::unordered_set<u64> &orig_excl_vals,
    int target_cap,
    int knn_k,
    int max_cands,
    std::vector<MiniCone> &out_cands
) {
    out_cands.clear();
    int m = (int)WS.U_vals.size();
    const int Wsz = (int)WS.W_sorted.size();
    if (Wsz == 0) return;

    // 4.1 Build Pre(T)
    std::vector<PreGoal> pre_all;
    pre_all.reserve(220);

    // (a) Direct goal (base_cost = 0)
    {
        PreGoal g{};
        g.y = T; g.dep_tid = -1; g.pre_p1_wid = -1; g.base_cost = 0; g.nouter = 0;
        pre_all.push_back(g);
    }

    // (b) Difference preimages from U (top 48 closest Z in U with 0 < |T - Z| < T) + exact T / u4
    {
        struct DiffCand { u64 y; char op; u64 va; u64 vb; };
        std::vector<DiffCand> diffs;
        diffs.reserve(m + 16);
        for (int i = 0; i < m; ++i) {
            u64 z = WS.U_vals[i];
            if (z == T) continue;
            if (z < T) {
                u64 y = T - z;
                if (y < T) diffs.push_back({y, '+', z, y});
            } else {
                u64 y = z - T;
                if (y < T) diffs.push_back({y, '-', z, y});
            }
            if (z >= 2 && T % z == 0) {
                u64 y = T / z;
                if (y >= 1 && y < T) diffs.push_back({y, '*', y, z});
            }
        }
        int keep = std::min<int>((int)diffs.size(), 48);
        if ((int)diffs.size() > keep) {
            std::nth_element(diffs.begin(), diffs.begin() + keep, diffs.end(),
                             [](const DiffCand &a, const DiffCand &b) { return a.y < b.y; });
            diffs.resize(keep);
        }
        for (const auto &d : diffs) {
            PreGoal g{};
            g.y = d.y; g.dep_tid = -1; g.pre_p1_wid = -1; g.base_cost = 1; g.nouter = 1;
            g.outer[0] = {T, d.va, d.vb, d.op};
            pre_all.push_back(g);
        }
    }

    // (c) Difference & Ratio/Multiple preimages from other targets T' in Req(M_S)
    for (int j = 0; j < (int)req_vals.size(); ++j) {
        if (j == my_req_idx) continue;
        u64 tp = req_vals[j];
        if (tp == T || tp == 0) continue;
        if (tp < T) {
            u64 y = T - tp;
            if (y < T) {
                PreGoal g{};
                g.y = y; g.dep_tid = j; g.pre_p1_wid = -1; g.base_cost = 1; g.nouter = 1;
                g.outer[0] = {T, tp, y, '+'};
                pre_all.push_back(g);
            }
            // T = q * tp +- y  (multi-target ratio chaining)
            u64 q0 = T / tp;
            for (u64 qq = std::max<u64>(2ULL, q0); qq <= q0 + 1; ++qq) {
                u128 prod128 = (u128)qq * (u128)tp;
                if (prod128 > (u128)LIMIT) continue;
                int wid_q = WS.W_map.get(qq);
                if (wid_q < 0) continue;
                int cq = WS.W[wid_q].cost;
                int pre_wid = (cq == 1) ? wid_q : -1;
                u64 prod = (u64)prod128;
                if (prod == T) {
                    if (1 + cq <= target_cap) {
                        PreGoal g{};
                        g.y = qq; g.dep_tid = j; g.pre_p1_wid = -1; g.base_cost = 1; g.nouter = 1;
                        g.outer[0] = {T, tp, qq, '*'};
                        pre_all.push_back(g);
                    }
                } else if (2 + cq <= target_cap) {
                    bool plt = (prod < T);
                    u64 rem = plt ? (T - prod) : (prod - T);
                    if (rem > 0 && rem < T) {
                        PreGoal g{};
                        g.y = rem; g.dep_tid = j; g.pre_p1_wid = pre_wid; g.base_cost = 2 + cq; g.nouter = 2;
                        g.outer[0] = {prod, tp, qq, '*'};
                        g.outer[1] = plt ? ConeOp{T, prod, rem, '+'} : ConeOp{T, prod, rem, '-'};
                        pre_all.push_back(g);
                    }
                }
            }
        } else {
            u64 y = tp - T;
            if (y < T) {
                PreGoal g{};
                g.y = y; g.dep_tid = j; g.pre_p1_wid = -1; g.base_cost = 1; g.nouter = 1;
                g.outer[0] = {T, tp, y, '-'};
                pre_all.push_back(g);
            }
            // T = (tp +- y) / q  (reverse division from larger target tp)
            u64 q0 = tp / T;
            for (u64 qq = std::max<u64>(2ULL, q0); qq <= q0 + 1; ++qq) {
                u128 prod128 = (u128)qq * (u128)T;
                if (prod128 > (u128)LIMIT) continue;
                int wid_q = WS.W_map.get(qq);
                if (wid_q < 0) continue;
                int cq = WS.W[wid_q].cost;
                int pre_wid = (cq == 1) ? wid_q : -1;
                u64 mid = (u64)prod128;
                if (mid == tp) {
                    if (1 + cq <= target_cap) {
                        PreGoal g{};
                        g.y = qq; g.dep_tid = j; g.pre_p1_wid = -1; g.base_cost = 1; g.nouter = 1;
                        g.outer[0] = {T, tp, qq, '/'};
                        pre_all.push_back(g);
                    }
                } else if (2 + cq <= target_cap) {
                    bool mlt = (mid < tp);
                    u64 rem = mlt ? (tp - mid) : (mid - tp);
                    if (rem > 0 && rem < T) {
                        PreGoal g{};
                        g.y = rem; g.dep_tid = j; g.pre_p1_wid = pre_wid; g.base_cost = 2 + cq; g.nouter = 2;
                        g.outer[0] = mlt ? ConeOp{mid, tp, rem, '-'} : ConeOp{mid, tp, rem, '+'};
                        g.outer[1] = {T, mid, qq, '/'};
                        pre_all.push_back(g);
                    }
                }
            }
        }
    }

    // (d) Closest Z in P1(U) difference preimages (base_cost = 2, single lower_bound!)
    if (target_cap >= 3) {
        auto itT = std::lower_bound(WS.W_sorted.begin(), WS.W_sorted.end(), T,
                                    [](const WVal &a, u64 v) { return a.val < v; });
        int pos = (int)(itT - WS.W_sorted.begin());
        int lo = std::max(0, pos - 12);
        int hi = std::min(Wsz - 1, pos + 12);
        for (int k = lo; k <= hi; ++k) {
            if (WS.W_sorted[k].cost() != 1) continue;
            u64 z = WS.W_sorted[k].val;
            if (z == T) continue;
            u64 y = (z < T) ? (T - z) : (z - T);
            if (y > 0 && y < T) {
                PreGoal g{};
                g.y = y;
                g.dep_tid = -1;
                g.pre_p1_wid = WS.W_sorted[k].wid();
                g.base_cost = 2;
                g.nouter = 1;
                g.outer[0] = {T, z, y, (z < T) ? '+' : '-'};
                pre_all.push_back(g);
            }
        }
    }

    // (e) Exact-division affine preimages:
    //     (e1) (u4, u5) in U x U, u4 >= 2 (base_cost = 2)
    //     (e2) (u4 in U, w5 in P1(U)) via r0+k*u4, r1+k*u4 in W_map (base_cost = 3, 38-43b y!)
    if (target_cap >= 2) {
        std::vector<PreGoal> affine;
        affine.reserve(300);
        for (int i = 0; i < m; ++i) {
            u64 u4 = WS.U_vals[i];
            if (u4 < 2) continue;
            u64 rT = T % u4;
            u64 neg_rT = (rT == 0) ? 0 : (u4 - rT);

            // (e1-1) u5 < u4 in U (O(1) U_map lookup)
            if (rT > 0 && rT < u4 && rT < T && WS.U_map.get(rT) >= 0) {
                u64 u5 = rT, mid = T - u5, y = mid / u4;
                if (y > 0 && y < T) {
                    PreGoal g{};
                    g.y = y; g.dep_tid = -1; g.pre_p1_wid = -1; g.base_cost = 2; g.nouter = 2;
                    g.outer[0] = {mid, y, u4, '*'}; g.outer[1] = {T, mid, u5, '+'};
                    affine.push_back(g);
                }
            }
            if (neg_rT > 0 && neg_rT < u4 && neg_rT <= LIMIT - T && WS.U_map.get(neg_rT) >= 0) {
                u64 u5 = neg_rT, mid = T + u5, y = mid / u4;
                if (y > 0 && y < T) {
                    PreGoal g{};
                    g.y = y; g.dep_tid = -1; g.pre_p1_wid = -1; g.base_cost = 2; g.nouter = 2;
                    g.outer[0] = {mid, y, u4, '*'}; g.outer[1] = {T, mid, u5, '-'};
                    affine.push_back(g);
                }
            }

            // (e1-2) j > i (u5 > u4) in U via precomputed rem_table
            const u64 *row = WS.rem_table.data() + (size_t)i * (size_t)m;
            for (int j = i + 1; j < m; ++j) {
                u64 r5 = row[j];
                u64 u5 = WS.U_vals[j];
                if (r5 == rT && u5 != T) {
                    if (T > u5) {
                        u64 mid = T - u5, y = mid / u4;
                        if (y > 0 && y < T) {
                            PreGoal g{};
                            g.y = y; g.dep_tid = -1; g.pre_p1_wid = -1; g.base_cost = 2; g.nouter = 2;
                            g.outer[0] = {mid, y, u4, '*'}; g.outer[1] = {T, mid, u5, '+'};
                            affine.push_back(g);
                        }
                    } else {
                        u64 mid = u5 - T, y = mid / u4;
                        if (y > 0 && y < T) {
                            PreGoal g{};
                            g.y = y; g.dep_tid = -1; g.pre_p1_wid = -1; g.base_cost = 2; g.nouter = 2;
                            g.outer[0] = {mid, y, u4, '*'}; g.outer[1] = {T, u5, mid, '-'};
                            affine.push_back(g);
                        }
                    }
                }
                if (r5 == neg_rT && u5 <= LIMIT - T) {
                    u64 mid = T + u5, y = mid / u4;
                    if (y > 0 && y < T) {
                        PreGoal g{};
                        g.y = y; g.dep_tid = -1; g.pre_p1_wid = -1; g.base_cost = 2; g.nouter = 2;
                        g.outer[0] = {mid, y, u4, '*'}; g.outer[1] = {T, mid, u5, '-'};
                        affine.push_back(g);
                    }
                }
            }

            // (e1-3) u5 = another target T' in Req(M_S)
            for (int j = 0; j < (int)req_vals.size(); ++j) {
                if (j == my_req_idx) continue;
                u64 tp = req_vals[j];
                if (tp == T) continue;
                u64 r5 = tp % u4;
                if (r5 == rT) {
                    if (T > tp) {
                        u64 mid = T - tp, y = mid / u4;
                        if (y > 0 && y < T) {
                            PreGoal g{};
                            g.y = y; g.dep_tid = j; g.pre_p1_wid = -1; g.base_cost = 2; g.nouter = 2;
                            g.outer[0] = {mid, y, u4, '*'}; g.outer[1] = {T, mid, tp, '+'};
                            affine.push_back(g);
                        }
                    } else {
                        u64 mid = tp - T, y = mid / u4;
                        if (y > 0 && y < T) {
                            PreGoal g{};
                            g.y = y; g.dep_tid = j; g.pre_p1_wid = -1; g.base_cost = 2; g.nouter = 2;
                            g.outer[0] = {mid, y, u4, '*'}; g.outer[1] = {T, tp, mid, '-'};
                            affine.push_back(g);
                        }
                    }
                }
                if (r5 == neg_rT && tp <= LIMIT - T) {
                    u64 mid = T + tp, y = mid / u4;
                    if (y > 0 && y < T) {
                        PreGoal g{};
                        g.y = y; g.dep_tid = j; g.pre_p1_wid = -1; g.base_cost = 2; g.nouter = 2;
                        g.outer[0] = {mid, y, u4, '*'}; g.outer[1] = {T, mid, tp, '-'};
                        affine.push_back(g);
                    }
                }
            }

            // (e2) w5 in P1(U): check rT + km*u4 and neg_rT + km*u4 for km = 0..3 (O(1) W_map lookups!)
            if (target_cap >= 4) {
                for (int km = 0; km < 4; ++km) {
                    u128 wsub = (u128)rT + (u128)km * (u128)u4;
                    if (wsub > 0 && wsub < (u128)T) {
                        int wid = WS.W_map.get((u64)wsub);
                        if (wid >= 0 && WS.W[wid].cost == 1) {
                            u64 w5 = (u64)wsub, mid = T - w5, y = mid / u4;
                            if (y > 0 && y < T) {
                                PreGoal g{};
                                g.y = y; g.dep_tid = -1; g.pre_p1_wid = wid; g.base_cost = 3; g.nouter = 2;
                                g.outer[0] = {mid, y, u4, '*'}; g.outer[1] = {T, mid, w5, '+'};
                                affine.push_back(g);
                            }
                        }
                    }
                    u128 wadd = (u128)neg_rT + (u128)km * (u128)u4;
                    if (wadd > 0 && wadd <= (u128)(LIMIT - T)) {
                        int wid = WS.W_map.get((u64)wadd);
                        if (wid >= 0 && WS.W[wid].cost == 1) {
                            u64 w5 = (u64)wadd, mid = T + w5, y = mid / u4;
                            if (y > 0 && y < T) {
                                PreGoal g{};
                                g.y = y; g.dep_tid = -1; g.pre_p1_wid = wid; g.base_cost = 3; g.nouter = 2;
                                g.outer[0] = {mid, y, u4, '*'}; g.outer[1] = {T, mid, w5, '-'};
                                affine.push_back(g);
                            }
                        }
                    }
                }
            }
        }

        // Keep top 64 smallest y (prefer lower base_cost on ties)
        std::sort(affine.begin(), affine.end(), [](const PreGoal &a, const PreGoal &b) {
            if (a.y != b.y) return a.y < b.y;
            return a.base_cost < b.base_cost;
        });
        int kept = 0;
        u64 prev_y = 0;
        for (const auto &g : affine) {
            if (g.y == prev_y && g.dep_tid == -1) continue;
            prev_y = g.y;
            pre_all.push_back(g);
            if (++kept >= 64) break;
        }
    }

    // Candidate storage with dedup
    std::vector<MiniCone> pool;
    pool.reserve(max_cands * 4);
    std::unordered_set<u64> seen_sig;
    seen_sig.reserve(max_cands * 8);

    int min_cost_seen = target_cap + 1;
    int cap_pool = max_cands * 3;

    auto registerCone = [&](const PreGoal &pg, const int *in_p1s, int in_np1, const ConeOp *in_ops, int nin) {
        int tot_ops = nin + pg.nouter;
        if (tot_ops > 4) return;
        int sp1[4];
        int np1 = 0;
        if (pg.pre_p1_wid >= 0) np1 = addUniqueP1(WS, pg.pre_p1_wid, sp1, np1);
        for (int i = 0; i < in_np1; ++i) np1 = addUniqueP1(WS, in_p1s[i], sp1, np1);
        int own_cost = np1 + tot_ops;
        if (own_cost > target_cap || np1 > 4) return;
        if ((int)pool.size() >= cap_pool && own_cost > min_cost_seen) return;

        sortSmall4(sp1, np1);

        u64 sig = (u64)(pg.dep_tid + 2) * 1000003ULL;
        sig ^= (u64)own_cost * 0x9E3779B97F4A7C15ULL;
        for (int i = 0; i < np1; ++i) sig ^= hash64((u64)sp1[i] + 17ULL * (i + 1));
        if (np1 == 0) {
            if (nin > 0) sig ^= hash64(in_ops[0].val);
            else if (pg.nouter > 0) sig ^= hash64(pg.outer[0].val);
        }
        if (!seen_sig.insert(sig).second) return;

        bool novel = false;
        for (int i = 0; i < np1; ++i) {
            if (!orig_excl_vals.count(WS.W[sp1[i]].val)) { novel = true; break; }
        }
        if (!novel) {
            for (int i = 0; i < nin; ++i) {
                if (in_ops[i].val != T && !orig_excl_vals.count(in_ops[i].val)) { novel = true; break; }
            }
            for (int i = 0; i < pg.nouter; ++i) {
                if (pg.outer[i].val != T && !orig_excl_vals.count(pg.outer[i].val)) { novel = true; break; }
            }
        }

        MiniCone mc{};
        mc.dep_tid = pg.dep_tid;
        mc.np1 = (uint8_t)np1;
        mc.nops = (uint8_t)tot_ops;
        mc.own_cost = (uint8_t)own_cost;
        mc.is_novel = novel ? 1 : 0;
        for (int i = 0; i < np1; ++i) mc.p1_wids[i] = sp1[i];
        int k = 0;
        for (int i = 0; i < nin; ++i) mc.ops[k++] = in_ops[i];
        for (int i = 0; i < pg.nouter; ++i) mc.ops[k++] = pg.outer[i];
        pool.push_back(mc);
        if (own_cost < min_cost_seen) min_cost_seen = own_cost;
    };

    // 4.2 Fast 0-op and 1-op (U op W) check for ALL preimages in pre_all
    for (const auto &pg : pre_all) {
        if (pg.base_cost > target_cap) continue;
        u64 y = pg.y;

        // (a) 0 extra ops: y in W_map
        int wid_y = WS.W_map.get(y);
        if (wid_y >= 0) {
            int p1s[4];
            int np1 = addUniqueP1(WS, wid_y, p1s, 0);
            if (pg.base_cost + np1 <= target_cap) {
                registerCone(pg, p1s, np1, nullptr, 0);
            }
        }

        // (b) 1 extra op: y = u op w (u in U, w in W)
        if (pg.base_cost + 1 <= target_cap) {
            bool allow_p1 = (pg.base_cost + 2 <= target_cap);
            Inv inv_arr[6];
            for (int i = 0; i < m; ++i) {
                u64 u = WS.U_vals[i];
                int ninv = invs(y, u, inv_arr);
                for (int k = 0; k < ninv; ++k) {
                    int wid_w = allow_p1 ? WS.W_map.get(inv_arr[k].y) : WS.U_map.get(inv_arr[k].y);
                    if (wid_w >= 0) {
                        int p1s[4];
                        int np1 = addUniqueP1(WS, wid_w, p1s, 0);
                        u64 va = inv_arr[k].xFirst ? u : inv_arr[k].y;
                        u64 vb = inv_arr[k].xFirst ? inv_arr[k].y : u;
                        ConeOp op1{y, va, vb, inv_arr[k].op};
                        registerCone(pg, p1s, np1, &op1, 1);
                    }
                }
            }
        }
    }

    // (c) 1 extra op: y = w1 +- w2 (two-pointer on W_sorted)
    auto scanTwoPointerAddSub = [&](const PreGoal &pg, int max_hits) {
        if (pg.base_cost + 3 > target_cap) return;
        u64 y = pg.y;
        int hits = 0;
        auto it_hi = std::lower_bound(WS.W_sorted.begin(), WS.W_sorted.end(), y,
                                      [](const WVal &a, u64 v) { return a.val < v; });
        int l = 0, r = (int)(it_hi - WS.W_sorted.begin()) - 1;
        while (l <= r && hits < max_hits) {
            u64 s = WS.W_sorted[l].val + WS.W_sorted[r].val;
            if (s == y) {
                int w1 = WS.W_sorted[l].wid(), w2 = WS.W_sorted[r].wid();
                int p1s[4];
                int np1 = addUniqueP1(WS, w1, p1s, 0);
                np1 = addUniqueP1(WS, w2, p1s, np1);
                ConeOp op1{y, WS.W_sorted[l].val, WS.W_sorted[r].val, '+'};
                registerCone(pg, p1s, np1, &op1, 1);
                hits++;
                l++; r--;
            } else if (s < y) {
                l++;
            } else {
                r--;
            }
        }
        l = 0;
        int r2 = (int)(it_hi - WS.W_sorted.begin());
        while (r2 < Wsz && hits < max_hits * 2) {
            u64 vr = WS.W_sorted[r2].val;
            if (vr <= y) { r2++; continue; }
            u64 need = vr - y;
            while (l < r2 && WS.W_sorted[l].val < need) l++;
            if (l < r2 && WS.W_sorted[l].val == need) {
                int w1 = WS.W_sorted[l].wid(), w2 = WS.W_sorted[r2].wid();
                int p1s[4];
                int np1 = addUniqueP1(WS, w1, p1s, 0);
                np1 = addUniqueP1(WS, w2, p1s, np1);
                ConeOp op1{y, vr, WS.W_sorted[l].val, '-'};
                registerCone(pg, p1s, np1, &op1, 1);
                hits++;
            }
            r2++;
        }
    };

    // Select top 24 smallest-y preimages with base_cost >= 1 for bilinear search
    std::vector<int> red_idxs;
    red_idxs.reserve(pre_all.size());
    for (int i = 1; i < (int)pre_all.size(); ++i) {
        if (pre_all[i].base_cost + 1 <= target_cap) red_idxs.push_back(i);
    }
    std::sort(red_idxs.begin(), red_idxs.end(), [&](int a, int b) {
        if (pre_all[a].y != pre_all[b].y) return pre_all[a].y < pre_all[b].y;
        return pre_all[a].base_cost < pre_all[b].base_cost;
    });
    if ((int)red_idxs.size() > 24) red_idxs.resize(24);

    scanTwoPointerAddSub(pre_all[0], 24);
    for (int i = 0; i < std::min<int>((int)red_idxs.size(), 16); ++i) {
        scanTwoPointerAddSub(pre_all[red_idxs[i]], 10);
    }

    // (d) Core Fast Bilinear Quotient Nearest-Neighbor Search: y = w1 * w2 +- w3
    auto scanBilinear = [&](const PreGoal &pg, int k_win) {
        if (pg.base_cost + 1 > target_cap) return;
        u64 y = pg.y;
        if (y < 4) return;

        int rem_for_prod = target_cap - pg.base_cost - 1; // max new P1s for r == 0
        int rem_for_res = target_cap - pg.base_cost - 2;  // max new P1s for r > 0

        // Fast path A: rem_for_res <= 1 (at most 1 P1 among {w1, w2, w3} for r > 0!)
        //   => At least one of (w1, w2) MUST be in U (only ~240 values!) unless r == 0 or w1 == w2.
        if (rem_for_res <= 1) {
            // Check U x W for r >= 0 (240 outer iterations -> ~0.05ms!)
            for (int iu = 0; iu < m; ++iu) {
                u64 u1 = WS.U_vals[iu];
                if (u1 < 2 || u1 > y) continue;
                int wid1 = iu; // in buildDictionary, U entries have wid 0..m-1!
                u64 q = y / u1;
                auto itq = std::lower_bound(WS.W_sorted.begin(), WS.W_sorted.end(), q,
                                            [](const WVal &a, u64 v) { return a.val < v; });
                int q_pos = (int)(itq - WS.W_sorted.begin());
                int win = (rem_for_res < 0) ? 2 : std::max(k_win, 32);
                int j_lo = std::max(0, q_pos - win);
                int j_hi = std::min(Wsz - 1, q_pos + win);
                for (int j = j_lo; j <= j_hi; ++j) {
                    u64 w2 = WS.W_sorted[j].val;
                    if (w2 < 2) continue;
                    u128 prod = (u128)u1 * (u128)w2;
                    if (prod > (u128)LIMIT) break;
                    int wid2 = WS.W_sorted[j].wid();
                    int c2 = WS.W_sorted[j].cost();
                    if ((u64)prod == y) {
                        if (c2 <= rem_for_prod) {
                            int p1s[4];
                            int np1 = addUniqueP1(WS, wid2, p1s, 0);
                            ConeOp op1{y, u1, w2, '*'};
                            registerCone(pg, p1s, np1, &op1, 1);
                        }
                        continue;
                    }
                    if (c2 > rem_for_res) continue;
                    bool prod_lt = ((u64)prod < y);
                    u64 r = prod_lt ? (y - (u64)prod) : ((u64)prod - y);
                    int wid3 = (c2 == rem_for_res) ? WS.U_map.get(r) : WS.W_map.get(r);
                    if (wid3 < 0 && r == w2) wid3 = wid2;
                    if (wid3 >= 0) {
                        int p1s[4];
                        int np1 = addUniqueP1(WS, wid1, p1s, 0);
                        np1 = addUniqueP1(WS, wid2, p1s, np1);
                        np1 = addUniqueP1(WS, wid3, p1s, np1);
                        if (np1 <= rem_for_res) {
                            ConeOp ops2[2];
                            ops2[0] = {(u64)prod, u1, w2, '*'};
                            ops2[1] = prod_lt ? ConeOp{y, (u64)prod, r, '+'} : ConeOp{y, (u64)prod, r, '-'};
                            registerCone(pg, p1s, np1, ops2, 2);
                        }
                    }
                }
            }
            // Also check exact product y = w1 * w2 (r == 0) with w1, w2 in P1(U) if rem_for_prod >= 2
            if (rem_for_prod >= 2) {
                u64 w1_lo = std::max<u64>(2ULL, isqrt_u64(y));
                auto it_s = std::lower_bound(WS.W_sorted.begin(), WS.W_sorted.end(), w1_lo,
                                             [](const WVal &a, u64 v) { return a.val < v; });
                auto it_e = std::upper_bound(it_s, WS.W_sorted.end(), y / 2,
                                             [](u64 v, const WVal &a) { return v < a.val; });
                for (auto it = it_s; it != it_e; ++it) {
                    u64 w1 = it->val;
                    if (y % w1 == 0) {
                        u64 w2 = y / w1;
                        int wid2 = WS.W_map.get(w2);
                        if (wid2 >= 0) {
                            int p1s[4];
                            int np1 = addUniqueP1(WS, it->wid(), p1s, 0);
                            np1 = addUniqueP1(WS, wid2, p1s, np1);
                            if (np1 <= rem_for_prod) {
                                ConeOp op1{y, w1, w2, '*'};
                                registerCone(pg, p1s, np1, &op1, 1);
                            }
                        }
                    }
                }
            }
            return;
        }

        // General path: rem_for_res >= 2
        u64 w1_lo = std::max<u64>(2ULL, isqrt_u64(y / 2));
        u64 w1_hi = y;

        auto it_start = std::lower_bound(WS.W_sorted.begin(), WS.W_sorted.end(), w1_lo,
                                         [](const WVal &a, u64 v) { return a.val < v; });
        auto it_end = std::upper_bound(it_start, WS.W_sorted.end(), w1_hi,
                                       [](u64 v, const WVal &a) { return v < a.val; });
        int idx_start = (int)(it_start - WS.W_sorted.begin());
        int idx_end = (int)(it_end - WS.W_sorted.begin());
        if (idx_start >= idx_end) return;

        // Exact monotonic cursor initialized at lower_bound(y / W_sorted[idx_start].val)
        u64 q_init = y / WS.W_sorted[idx_start].val;
        auto it_q0 = std::lower_bound(WS.W_sorted.begin(), WS.W_sorted.end(), q_init,
                                      [](const WVal &a, u64 v) { return a.val < v; });
        int q_pos = (int)(it_q0 - WS.W_sorted.begin());
        if (q_pos >= Wsz) q_pos = Wsz - 1;

        for (int i1 = idx_start; i1 < idx_end; ++i1) {
            u64 w1 = WS.W_sorted[i1].val;
            int wid1 = WS.W_sorted[i1].wid();
            int c1 = WS.W_sorted[i1].cost();

            u64 q = y / w1;
            while (q_pos > 0 && WS.W_sorted[q_pos - 1].val >= q) {
                if (q_pos >= 16 && WS.W_sorted[q_pos - 16].val >= q) {
                    auto itq = std::lower_bound(WS.W_sorted.begin(), WS.W_sorted.begin() + q_pos, q,
                                                [](const WVal &a, u64 v) { return a.val < v; });
                    q_pos = (int)(itq - WS.W_sorted.begin());
                    break;
                }
                q_pos--;
            }

            int center = std::min(i1, q_pos);
            int win = (c1 == 0) ? std::max(k_win, 48) : k_win;
            int j_lo = std::max(0, center - win);
            int j_hi = std::min(i1, center + win);

            for (int j = j_lo; j <= j_hi; ++j) {
                u64 w2 = WS.W_sorted[j].val;
                if (w2 < 2) continue;
                u128 prod = (u128)w1 * (u128)w2;
                if (prod > (u128)LIMIT) break;

                int wid2 = WS.W_sorted[j].wid();
                int c12 = c1 + ((wid2 == wid1) ? 0 : WS.W_sorted[j].cost());

                if ((u64)prod == y) {
                    if (c12 <= rem_for_prod) {
                        int p1s[4];
                        int np1 = addUniqueP1(WS, wid1, p1s, 0);
                        np1 = addUniqueP1(WS, wid2, p1s, np1);
                        ConeOp op1{y, w1, w2, '*'};
                        registerCone(pg, p1s, np1, &op1, 1);
                    }
                    continue;
                }

                if (c12 > rem_for_res) continue;
                bool prod_lt = ((u64)prod < y);
                u64 r = prod_lt ? (y - (u64)prod) : ((u64)prod - y);

                int wid3;
                if (c12 == rem_for_res) {
                    wid3 = WS.U_map.get(r);
                    if (wid3 < 0) {
                        if (r == w1) wid3 = wid1;
                        else if (r == w2) wid3 = wid2;
                    }
                } else {
                    wid3 = WS.W_map.get(r);
                }

                if (wid3 >= 0) {
                    int p1s[4];
                    int np1 = addUniqueP1(WS, wid1, p1s, 0);
                    np1 = addUniqueP1(WS, wid2, p1s, np1);
                    np1 = addUniqueP1(WS, wid3, p1s, np1);
                    if (np1 <= rem_for_res) {
                        ConeOp ops2[2];
                        ops2[0] = {(u64)prod, w1, w2, '*'};
                        ops2[1] = prod_lt ? ConeOp{y, (u64)prod, r, '+'} : ConeOp{y, (u64)prod, r, '-'};
                        registerCone(pg, p1s, np1, ops2, 2);
                    }
                }
            }
        }
    };

    // Base goal with full knn_k
    scanBilinear(pre_all[0], knn_k);
    // Adaptive knn_k for top 24 smallest-y preimages: deeper on smallest-bit y (< 2^46)!
    int k_red_hi = std::max(8, knn_k / 4);
    int k_red_lo = std::max(4, knn_k / 12);
    for (int ri = 0; ri < (int)red_idxs.size(); ++ri) {
        const auto &pg = pre_all[red_idxs[ri]];
        int kw = (ri < 8 || pg.y < (1ULL << 46)) ? k_red_hi : k_red_lo;
        scanBilinear(pg, kw);
    }

    // Sort candidate pool by own_cost ascending, novel first on ties, more P1 sharing potential
    std::stable_sort(pool.begin(), pool.end(), [](const MiniCone &a, const MiniCone &b) {
        if (a.own_cost != b.own_cost) return a.own_cost < b.own_cost;
        if (a.is_novel != b.is_novel) return a.is_novel > b.is_novel;
        if (a.np1 != b.np1) return a.np1 > b.np1;
        return a.dep_tid < b.dep_tid;
    });
    if ((int)pool.size() > max_cands) pool.resize(max_cands);
    out_cands.swap(pool);
}

// ---------- Step 5.1: Multi-Target Birthday-Paradox Hitting-Set Selection ----------
static bool createsDepCycle(const std::vector<int> &choice, const std::vector<std::vector<MiniCone>> &Cands,
                            int i, int cand_dep) {
    int cur = cand_dep;
    int steps = 0;
    int k = (int)choice.size();
    while (cur >= 0 && steps <= k) {
        if (cur == i) return true;
        int ci = choice[cur];
        if (ci < 0) return false;
        cur = Cands[cur][ci].dep_tid;
        steps++;
    }
    return steps > k;
}

struct HitSolution {
    bool valid = false;
    int total_cost = 1 << 20;
    int novel_cnt = 0;
    std::vector<int> choice;
};

static HitSolution solveHittingSet(
    Workspace &WS,
    const std::vector<std::vector<MiniCone>> &Cands,
    bool want_neutral_diversity
) {
    HitSolution best;
    int k = (int)Cands.size();
    if (k == 0) return best;
    for (int i = 0; i < k; ++i) {
        if (Cands[i].empty()) return best;
    }

    std::vector<int> touched_wids;
    touched_wids.reserve(4096);
    for (int i = 0; i < k; ++i) {
        WS.mark_gen++;
        for (const auto &c : Cands[i]) {
            for (int r = 0; r < c.np1; ++r) {
                int w = c.p1_wids[r];
                if (WS.p1_mark[w] != WS.mark_gen) {
                    WS.p1_mark[w] = WS.mark_gen;
                    if (WS.p1_freq[w] == 0) touched_wids.push_back(w);
                    WS.p1_freq[w]++;
                }
            }
        }
    }

    auto countNovel = [&](const std::vector<int> &ch) -> int {
        int nov = 0;
        for (int i = 0; i < k; ++i) nov += Cands[i][ch[i]].is_novel;
        return nov;
    };

    auto evalAndLocalSwap = [&](std::vector<int> &ch, int pinned_wid) -> int {
        int internal_ops = 0;
        int p1_union = 0;
        for (int i = 0; i < k; ++i) {
            const auto &c = Cands[i][ch[i]];
            internal_ops += c.nops;
            for (int r = 0; r < c.np1; ++r) {
                int w = c.p1_wids[r];
                if (WS.p1_refcnt[w]++ == 0) p1_union++;
            }
        }
        int cur_total = internal_ops + p1_union;

        for (int pass = 0; pass < 32; ++pass) {
            bool improved = false;
            for (int i = 0; i < k; ++i) {
                const auto &oldc = Cands[i][ch[i]];
                int old_marginal = oldc.nops;
                for (int r = 0; r < oldc.np1; ++r) {
                    int w = oldc.p1_wids[r];
                    if (--WS.p1_refcnt[w] == 0) old_marginal++;
                }
                int best_j = ch[i];
                int best_marg = old_marginal;
                int best_tie = (want_neutral_diversity ? (int)oldc.is_novel * 20 : 0);
                for (int r = 0; r < oldc.np1; ++r) {
                    if (WS.p1_freq[oldc.p1_wids[r]] >= 2) best_tie += WS.p1_freq[oldc.p1_wids[r]];
                }

                for (int j = 0; j < (int)Cands[i].size(); ++j) {
                    const auto &nc = Cands[i][j];
                    if (nc.nops > best_marg) continue;
                    if (nc.dep_tid >= 0 && createsDepCycle(ch, Cands, i, nc.dep_tid)) continue;
                    int marg = nc.nops;
                    int tie = (want_neutral_diversity ? (int)nc.is_novel * 20 : 0);
                    for (int r = 0; r < nc.np1; ++r) {
                        int w = nc.p1_wids[r];
                        if (WS.p1_refcnt[w] == 0) marg++;
                        if (WS.p1_freq[w] >= 2) tie += WS.p1_freq[w];
                        if (w == pinned_wid) tie += 100;
                    }
                    if (marg < best_marg || (marg == best_marg && tie > best_tie)) {
                        best_marg = marg;
                        best_tie = tie;
                        best_j = j;
                    }
                }

                ch[i] = best_j;
                const auto &newc = Cands[i][best_j];
                for (int r = 0; r < newc.np1; ++r) WS.p1_refcnt[newc.p1_wids[r]]++;
                if (best_marg < old_marginal) {
                    cur_total -= (old_marginal - best_marg);
                    improved = true;
                }
            }
            if (!improved) break;
        }

        for (int i = 0; i < k; ++i) {
            const auto &c = Cands[i][ch[i]];
            for (int r = 0; r < c.np1; ++r) WS.p1_refcnt[c.p1_wids[r]] = 0;
        }
        return cur_total;
    };

    auto considerSol = [&](const std::vector<int> &ch, int tot) {
        int nov = countNovel(ch);
        if (!best.valid || tot < best.total_cost ||
            (tot == best.total_cost && want_neutral_diversity && nov > best.novel_cnt)) {
            best.valid = true;
            best.total_cost = tot;
            best.novel_cnt = nov;
            best.choice = ch;
        }
    };

    std::vector<int> perm(k);
    std::iota(perm.begin(), perm.end(), 0);
    std::vector<int> ch(k, -1);

    int restarts = (k == 1) ? 1 : 8;
    for (int r = 0; r < restarts; ++r) {
        if (r > 0) std::shuffle(perm.begin(), perm.end(), rng);
        ch.assign(k, -1);
        for (int idx = 0; idx < k; ++idx) {
            int i = perm[idx];
            int best_j = -1;
            double best_sc = 1e18;
            for (int j = 0; j < (int)Cands[i].size(); ++j) {
                const auto &c = Cands[i][j];
                if (c.dep_tid >= 0 && createsDepCycle(ch, Cands, i, c.dep_tid)) continue;
                double sc = (double)c.nops;
                for (int p = 0; p < c.np1; ++p) {
                    int w = c.p1_wids[p];
                    if (WS.p1_refcnt[w] == 0) {
                        if (r == 0) sc += 1.0 / (1.0 + 0.45 * (double)(WS.p1_freq[w] - 1));
                        else sc += 1.0 - 0.05 * std::min(5, WS.p1_freq[w] - 1);
                    }
                }
                if (want_neutral_diversity && c.is_novel) sc -= 0.02;
                if (r > 0 && want_neutral_diversity) sc += (double)(rng() % 100) * 1e-4;
                if (sc < best_sc) { best_sc = sc; best_j = j; }
            }
            if (best_j < 0) {
                for (int j = 0; j < (int)Cands[i].size(); ++j) {
                    if (Cands[i][j].dep_tid < 0) { best_j = j; break; }
                }
                if (best_j < 0) best_j = 0;
            }
            ch[i] = best_j;
            for (int p = 0; p < Cands[i][best_j].np1; ++p) WS.p1_refcnt[Cands[i][best_j].p1_wids[p]]++;
        }
        for (int i = 0; i < k; ++i) {
            for (int p = 0; p < Cands[i][ch[i]].np1; ++p) WS.p1_refcnt[Cands[i][ch[i]].p1_wids[p]] = 0;
        }
        int tot = evalAndLocalSwap(ch, -1);
        considerSol(ch, tot);
    }

    // Shared-Pivot Hitting-Set Pass (Birthday-Paradox collisions)
    if (k >= 2) {
        std::vector<int> shared_wids;
        for (int w : touched_wids) {
            if (WS.p1_freq[w] >= 2) shared_wids.push_back(w);
        }
        if (!shared_wids.empty()) {
            std::sort(shared_wids.begin(), shared_wids.end(), [&](int a, int b) {
                return WS.p1_freq[a] > WS.p1_freq[b];
            });
            int npiv = std::min<int>((int)shared_wids.size(), 48);
            for (int pi = 0; pi < npiv; ++pi) {
                int piv = shared_wids[pi];
                ch.assign(k, -1);
                for (int i = 0; i < k; ++i) {
                    int best_j = -1;
                    int best_sc = 1 << 20;
                    for (int j = 0; j < (int)Cands[i].size(); ++j) {
                        const auto &c = Cands[i][j];
                        if (c.dep_tid >= 0 && createsDepCycle(ch, Cands, i, c.dep_tid)) continue;
                        bool has_piv = false;
                        for (int p = 0; p < c.np1; ++p) if (c.p1_wids[p] == piv) has_piv = true;
                        int sc = (int)c.own_cost * 4 - (has_piv ? 4 : 0) - (want_neutral_diversity ? (int)c.is_novel : 0);
                        if (sc < best_sc) { best_sc = sc; best_j = j; }
                    }
                    if (best_j < 0) best_j = 0;
                    ch[i] = best_j;
                }
                int tot = evalAndLocalSwap(ch, piv);
                considerSol(ch, tot);
            }
        }
    }

    for (int w : touched_wids) WS.p1_freq[w] = 0;
    return best;
}

// ---------- Materialize selected MiniCones into a candidate State ----------
static bool materializeCluster(
    const State &base_S,
    const std::vector<uint8_t> &in_excl,
    const Workspace &WS,
    const std::vector<std::vector<MiniCone>> &Cands,
    const std::vector<int> &choice,
    int recipe_variant,
    State &out_S
) {
    out_S = base_S;
    int n = (int)out_S.V.size();
    std::unordered_map<u64, int> val_to_node;
    val_to_node.reserve(n * 2 + 64);

    for (int i = 0; i < n; ++i) {
        if (!out_S.V[i].alive) continue;
        if (in_excl[i]) {
            out_S.V[i].alive = false;
        } else {
            val_to_node[out_S.V[i].v] = i;
        }
    }

    int k = (int)choice.size();
    for (int i = 0; i < k; ++i) {
        const auto &c = Cands[i][choice[i]];
        for (int r = 0; r < c.np1; ++r) {
            int wid = c.p1_wids[r];
            const WEntry &we = WS.W[wid];
            if (val_to_node.count(we.val)) continue;
            if (we.nrec == 0) return false;
            int ridx = (recipe_variant == 0) ? 0 : (recipe_variant % we.nrec);
            const Recipe &rec = we.rec[ridx];
            if (rec.a < 0 || rec.b < 0 || !out_S.V[rec.a].alive || !out_S.V[rec.b].alive) return false;
            u64 chk = 0;
            if (!apply(rec.op, out_S.V[rec.a].v, out_S.V[rec.b].v, chk) || chk != we.val) return false;
            int nid = (int)out_S.V.size();
            out_S.V.push_back({we.val, rec.op, rec.a, rec.b, false, (bool)TSET.count(we.val), true});
            val_to_node[we.val] = nid;
        }
    }

    std::vector<int> mat_order;
    mat_order.reserve(k);
    std::vector<uint8_t> done(k, 0);
    for (int pass = 0; pass < k && (int)mat_order.size() < k; ++pass) {
        for (int i = 0; i < k; ++i) {
            if (done[i]) continue;
            int dep = Cands[i][choice[i]].dep_tid;
            if (dep < 0 || done[dep]) {
                done[i] = 1;
                mat_order.push_back(i);
            }
        }
    }
    if ((int)mat_order.size() != k) return false;

    for (int i : mat_order) {
        const auto &c = Cands[i][choice[i]];
        for (int s = 0; s < c.nops; ++s) {
            const ConeOp &op = c.ops[s];
            if (val_to_node.count(op.val)) continue;
            auto ita = val_to_node.find(op.va);
            auto itb = val_to_node.find(op.vb);
            if (ita == val_to_node.end() || itb == val_to_node.end()) return false;
            u64 chk = 0;
            if (!apply(op.op, out_S.V[ita->second].v, out_S.V[itb->second].v, chk) || chk != op.val) return false;
            int nid = (int)out_S.V.size();
            out_S.V.push_back({op.val, op.op, ita->second, itb->second, false, (bool)TSET.count(op.val), true});
            val_to_node[op.val] = nid;
        }
    }

    dce(out_S);
    std::unordered_set<u64> alive_vals;
    alive_vals.reserve(out_S.V.size() * 2);
    for (const auto &v : out_S.V) if (v.alive) alive_vals.insert(v.v);
    for (u64 t : TARGETS) if (!alive_vals.count(t)) return false;

    std::vector<int> ord;
    if (!topo(out_S, ord)) return false;
    compact(out_S);
    return true;
}

static bool dagChanged(const State &A, const State &B) {
    if (A.V.size() != B.V.size()) return true;
    std::unordered_set<u64> vals;
    vals.reserve(A.V.size() * 2);
    for (const auto &v : A.V) if (v.alive) vals.insert(v.v);
    for (const auto &v : B.V) if (v.alive && !vals.count(v.v)) return true;
    return false;
}

// ---------- Try applying a cluster move for mask M_S ----------
struct ClusterStats {
    long iters = 0;
    long strict_acc = 0;
    long neutral_acc = 0;
    long tight_acc = 0;
    long sched_fail = 0;
    long strict_sched_fail = 0;
    long heavy_gains = 0;
    long resets = 0;
};

static bool tryApplyCluster(
    State &cur_S,
    ProgRec &cur_prog,
    int &cur_tight46,
    State &best_S,
    ProgRec &best_prog,
    const DagMeta &M,
    Workspace &WS,
    uint64_t M_S,
    int knn_k,
    int max_cands,
    double neutral_prob,
    bool allow_neutral,
    double deadline,
    ClusterStats &st,
    bool is_heavy_pass = false
) {
    int n = (int)cur_S.V.size();
    std::vector<uint8_t> in_excl(n, 0);
    std::unordered_set<u64> orig_excl_vals;
    int excl_sz = 0;
    for (int i = 0; i < n; ++i) {
        if (!cur_S.V[i].alive || cur_S.V[i].start) continue;
        uint64_t tm = M.tmask[i];
        if (tm != 0 && (tm & ~M_S) == 0) {
            in_excl[i] = 1;
            orig_excl_vals.insert(cur_S.V[i].v);
            excl_sz++;
        }
    }
    if (excl_sz == 0) return false;

    std::vector<int> req_tids;
    std::vector<u64> req_vals;
    for (int tid = 0; tid < M.nt; ++tid) {
        if ((M_S & (1ULL << tid)) && in_excl[M.target_node[tid]]) {
            req_tids.push_back(tid);
            req_vals.push_back(cur_S.V[M.target_node[tid]].v);
        }
    }
    int k = (int)req_tids.size();
    if (k == 0) return false;

    double td0 = nowSec();
    WS.buildDictionary(cur_S, M, in_excl);
    double td1 = nowSec();
    if (QDEBUG) {
        std::fprintf(stderr, "  [DBG] heavy=%d k=%d excl=%d |U|=%zu |W|=%zu dict=%.1fms\n",
                     (int)is_heavy_pass, k, excl_sz, WS.U_vals.size(), WS.W.size(), (td1 - td0) * 1000.0);
    }
    if (nowSec() >= deadline) return false;

    std::vector<std::vector<MiniCone>> Cands(k);
    bool all_have = true;
    int avg_share = (excl_sz + k - 1) / k;
    for (int i = 0; i < k; ++i) {
        if (nowSec() >= deadline) return false;
        int tid = req_tids[i];
        int cap;
        if (k == 1) {
            cap = std::min(7, allow_neutral ? M.priv[tid] : (M.priv[tid] - 1));
        } else {
            cap = std::min(7, std::max(M.priv[tid] + 1, avg_share + 2));
        }
        if (cap < 1) { all_have = false; continue; }
        double ts0 = nowSec();
        synthesizeTargetCones(WS, req_vals[i], i, req_vals, orig_excl_vals, cap, knn_k, max_cands, Cands[i]);
        double ts1 = nowSec();
        if (QDEBUG) {
            int mc = Cands[i].empty() ? 99 : (int)Cands[i][0].own_cost;
            std::fprintf(stderr, "    [DBG] tid=%d priv=%d cap=%d cands=%zu min_cost=%d t=%.1fms\n",
                         tid, M.priv[tid], cap, Cands[i].size(), mc, (ts1 - ts0) * 1000.0);
        }
        if (Cands[i].empty()) all_have = false;
    }

    int cur_cost = cur_S.cost();
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    auto testAndAccept = [&](const std::vector<int> &choice,
                             const std::vector<uint8_t> &excl_mask,
                             const std::vector<std::vector<MiniCone>> &cand_lists,
                             bool try_alt_recipes) -> bool {
        int max_rv = try_alt_recipes ? 3 : 1;
        for (int rv = 0; rv < max_rv; ++rv) {
            State S_cand;
            if (!materializeCluster(cur_S, excl_mask, WS, cand_lists, choice, rv, S_cand)) continue;
            int new_cost = S_cand.cost();
            if (new_cost > cur_cost) return false;
            if (new_cost == cur_cost) {
                if (!allow_neutral) return false;
                if (!dagChanged(cur_S, S_cand)) return false;
            }
            int sched_tries = (new_cost < cur_cost) ? 192 : 16;
            int good_evals = (new_cost < cur_cost) ? 8 : 3;
            SchedResult sr = schedule_cluster_live48(S_cand, cur_prog, sched_tries, good_evals);
            if (!sr.ok) {
                st.sched_fail++;
                if (new_cost < cur_cost) st.strict_sched_fail++;
                continue;
            }
            if (!verifyProg(sr.prog)) continue;

            if (new_cost < cur_cost) {
                int gain = cur_cost - new_cost;
                cur_S = std::move(S_cand);
                cur_prog = std::move(sr.prog);
                cur_tight46 = sr.tight_ge46;
                st.strict_acc++;
                if (is_heavy_pass) st.heavy_gains += gain;
                if (cur_prog.size() < best_prog.size()) {
                    best_prog = cur_prog;
                    best_S = cur_S;
                }
                return true;
            } else {
                bool tight_better = (sr.tight_ge46 < cur_tight46);
                if (tight_better || u01(rng) < neutral_prob) {
                    cur_S = std::move(S_cand);
                    cur_prog = std::move(sr.prog);
                    cur_tight46 = sr.tight_ge46;
                    if (tight_better) st.tight_acc++;
                    else st.neutral_acc++;
                    return true;
                }
                return false;
            }
        }
        return false;
    };

    if (all_have) {
        if (k == 1) {
            int ntry = std::min<int>((int)Cands[0].size(), 16);
            for (int j = 0; j < ntry; ++j) {
                if (Cands[0][j].own_cost >= excl_sz) break;
                if (testAndAccept({j}, in_excl, Cands, true)) return true;
            }
            if (allow_neutral) {
                std::vector<int> neu;
                for (int j = 0; j < (int)Cands[0].size(); ++j) {
                    if (Cands[0][j].own_cost == excl_sz && Cands[0][j].is_novel) neu.push_back(j);
                }
                if (!neu.empty()) {
                    std::shuffle(neu.begin(), neu.end(), rng);
                    int lim = std::min<int>((int)neu.size(), 6);
                    for (int t = 0; t < lim; ++t) {
                        if (testAndAccept({neu[t]}, in_excl, Cands, false)) return true;
                    }
                }
            }
        } else {
            HitSolution hs = solveHittingSet(WS, Cands, allow_neutral);
            if (hs.valid && hs.total_cost <= excl_sz) {
                if (testAndAccept(hs.choice, in_excl, Cands, hs.total_cost < excl_sz)) return true;
            }
        }
    }

    // Zero-Waste Subset Recovery: even when some targets in M_S had 0 candidates or whole cluster didn't beat excl_sz,
    // any sub_mask subset of M_S has Excl(sub_mask) <= Excl(M_S) => U_sub >= U, so all non-dep (or internal-dep) cones stay 100% VALID!
    if (k >= 2) {
        // 1. Check strict individual target improvements (and neutral if !is_heavy_pass and whole failed)
        std::vector<int> sub_idxs;
        std::vector<int> old_to_new(k, -1);
        for (int i = 0; i < k; ++i) {
            if (!Cands[i].empty()) {
                old_to_new[i] = (int)sub_idxs.size();
                sub_idxs.push_back(i);
            }
        }

        // First: try any strict individual win among targets with candidates
        for (int i : sub_idxs) {
            int tid = req_tids[i];
            for (const auto &c : Cands[i]) {
                if (c.dep_tid >= 0) continue;
                if (c.own_cost < M.priv[tid]) {
                    uint64_t sub_mask = (1ULL << tid);
                    std::vector<uint8_t> sub_excl(n, 0);
                    for (int v = 0; v < n; ++v) {
                        if (cur_S.V[v].alive && !cur_S.V[v].start && M.tmask[v] != 0 && (M.tmask[v] & ~sub_mask) == 0)
                            sub_excl[v] = 1;
                    }
                    std::vector<std::vector<MiniCone>> sc(1);
                    sc[0].push_back(c);
                    if (testAndAccept({0}, sub_excl, sc, true)) return true;
                }
                break;
            }
        }

        // Second: Birthday-Paradox shared-P1 sub-cluster extraction!
        std::unordered_map<int, std::vector<std::pair<int, int>>> piv_hits;
        for (int i : sub_idxs) {
            std::unordered_map<int, int> best_for_w;
            for (int j = 0; j < (int)Cands[i].size(); ++j) {
                const auto &c = Cands[i][j];
                if (c.dep_tid >= 0) continue;
                if (c.own_cost > M.priv[req_tids[i]] + 1) continue;
                for (int r = 0; r < c.np1; ++r) {
                    int w = c.p1_wids[r];
                    auto it = best_for_w.find(w);
                    if (it == best_for_w.end() || c.own_cost < Cands[i][it->second].own_cost) best_for_w[w] = j;
                }
            }
            for (auto &[w, j] : best_for_w) piv_hits[w].push_back({i, j});
        }
        struct PivGain { int wid; int est_gain; std::vector<std::pair<int, int>> members; };
        std::vector<PivGain> pgains;
        for (auto &[w, vec] : piv_hits) {
            if (vec.size() < 2) continue;
            std::vector<std::pair<int, int>> good;
            int sum_priv = 0, sum_marg = 0;
            for (auto &[i, j] : vec) {
                int tid = req_tids[i];
                int marg = (int)Cands[i][j].own_cost - 1;
                if (marg <= M.priv[tid]) {
                    good.push_back({i, j});
                    sum_priv += M.priv[tid];
                    sum_marg += marg;
                }
            }
            if (good.size() >= 2 && (1 + sum_marg) < sum_priv) {
                pgains.push_back({w, sum_priv - (1 + sum_marg), std::move(good)});
            }
        }
        std::sort(pgains.begin(), pgains.end(), [](const PivGain &a, const PivGain &b) {
            return a.est_gain > b.est_gain;
        });
        for (int pi = 0; pi < std::min<int>((int)pgains.size(), 16); ++pi) {
            const auto &pg = pgains[pi];
            uint64_t sub_mask = 0;
            for (auto &[i, j] : pg.members) sub_mask |= (1ULL << req_tids[i]);
            std::vector<uint8_t> sub_excl(n, 0);
            for (int v = 0; v < n; ++v) {
                if (cur_S.V[v].alive && !cur_S.V[v].start && M.tmask[v] != 0 && (M.tmask[v] & ~sub_mask) == 0)
                    sub_excl[v] = 1;
            }
            std::vector<std::vector<MiniCone>> sub_cands;
            std::vector<int> sub_choice;
            for (auto &[i, j] : pg.members) {
                sub_cands.push_back({Cands[i][j]});
                sub_choice.push_back(0);
            }
            if (testAndAccept(sub_choice, sub_excl, sub_cands, true)) return true;
        }

        // Third: salvage a valid sub-cluster (if !all_have, or if whole cluster couldn't improve/move)
        if (!sub_idxs.empty() && !is_heavy_pass && allow_neutral) {
            if (!all_have) {
                uint64_t sub_mask = 0;
                for (int i : sub_idxs) sub_mask |= (1ULL << req_tids[i]);
                std::vector<uint8_t> sub_excl(n, 0);
                int sub_excl_sz = 0;
                for (int v = 0; v < n; ++v) {
                    if (cur_S.V[v].alive && !cur_S.V[v].start && M.tmask[v] != 0 && (M.tmask[v] & ~sub_mask) == 0) {
                        sub_excl[v] = 1;
                        sub_excl_sz++;
                    }
                }
                if (sub_excl_sz > 0) {
                    std::vector<std::vector<MiniCone>> sub_cands(sub_idxs.size());
                    bool ok_sub = true;
                    for (size_t si = 0; si < sub_idxs.size(); ++si) {
                        int oi = sub_idxs[si];
                        for (auto c : Cands[oi]) {
                            if (c.dep_tid >= 0) {
                                if (old_to_new[c.dep_tid] < 0) continue;
                                c.dep_tid = old_to_new[c.dep_tid];
                            }
                            sub_cands[si].push_back(c);
                        }
                        if (sub_cands[si].empty()) { ok_sub = false; break; }
                    }
                    if (ok_sub) {
                        HitSolution hs = solveHittingSet(WS, sub_cands, allow_neutral);
                        if (hs.valid && hs.total_cost <= sub_excl_sz) {
                            if (testAndAccept(hs.choice, sub_excl, sub_cands, hs.total_cost < sub_excl_sz)) return true;
                        }
                    }
                }
            }
            // Fallback: try a single-target novel neutral move on any target in sub_idxs that has one
            std::shuffle(sub_idxs.begin(), sub_idxs.end(), rng);
            for (int i : sub_idxs) {
                int tid = req_tids[i];
                if (M.priv[tid] <= 0) continue;
                std::vector<int> neu;
                for (int j = 0; j < (int)Cands[i].size(); ++j) {
                    const auto &c = Cands[i][j];
                    if (c.dep_tid < 0 && c.own_cost == M.priv[tid] && c.is_novel) neu.push_back(j);
                }
                if (!neu.empty()) {
                    int pick = neu[rng() % neu.size()];
                    uint64_t sub_mask = (1ULL << tid);
                    std::vector<uint8_t> sub_excl(n, 0);
                    for (int v = 0; v < n; ++v) {
                        if (cur_S.V[v].alive && !cur_S.V[v].start && M.tmask[v] != 0 && (M.tmask[v] & ~sub_mask) == 0)
                            sub_excl[v] = 1;
                    }
                    std::vector<std::vector<MiniCone>> sc(1);
                    sc[0].push_back(Cands[i][pick]);
                    if (testAndAccept({0}, sub_excl, sc, false)) return true;
                }
            }
        }
    }

    return false;
}

// ---------- Cluster Seed Sampler (Section 5.3) ----------
static uint64_t sampleClusterMask(const State &S, const DagMeta &M, int max_cluster_sz) {
    if (M.nt == 0) return 0ULL;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double r = u01(rng);
    int n = (int)S.V.size();

    // (0) Target-to-Target Mathematical Correlation Clusters (diff, ratio q*T_a +- r, shared GCD)
    if (max_cluster_sz >= 2 && M.nt >= 2 && r < 0.32) {
        std::vector<std::vector<int>> cadj(M.nt);
        std::vector<int> corr_seeds;
        for (int a = 0; a < M.nt; ++a) {
            u64 va = S.V[M.target_node[a]].v;
            if (va < 2) continue;
            for (int b = a + 1; b < M.nt; ++b) {
                u64 vb = S.V[M.target_node[b]].v;
                if (vb < 2) continue;
                u64 lo = std::min(va, vb), hi = std::max(va, vb);
                bool linked = false;
                u64 diff = hi - lo;
                if (diff <= std::max<u64>(65536ULL, hi >> 14)) linked = true;
                if (!linked) {
                    u64 q = (hi + lo / 2) / lo;
                    if (q >= 2 && q <= 4096) {
                        u128 qp = (u128)q * (u128)lo;
                        u64 rem = (qp >= hi) ? (u64)(qp - hi) : (u64)(hi - qp);
                        if (rem <= std::max<u64>(65536ULL, hi >> 15)) linked = true;
                    }
                }
                if (!linked && std::gcd(lo, hi) > 4096) linked = true;
                if (linked) {
                    cadj[a].push_back(b);
                    cadj[b].push_back(a);
                }
            }
            if (!cadj[a].empty()) corr_seeds.push_back(a);
        }
        if (!corr_seeds.empty()) {
            int root = corr_seeds[rng() % corr_seeds.size()];
            uint64_t mask = (1ULL << root);
            std::vector<int> frontier = cadj[root];
            std::shuffle(frontier.begin(), frontier.end(), rng);
            int cap_sz = 2 + (int)(rng() % std::max(1, max_cluster_sz - 1));
            for (size_t fi = 0; fi < frontier.size() && __builtin_popcountll(mask) < cap_sz; ++fi) {
                int nxt = frontier[fi];
                if (!(mask & (1ULL << nxt))) {
                    mask |= (1ULL << nxt);
                    for (int nb : cadj[nxt]) {
                        if (!(mask & (1ULL << nb)) && frontier.size() < 64) frontier.push_back(nb);
                    }
                }
            }
            if (__builtin_popcountll(mask) >= 2) return mask;
        }
    }

    // (a) 35%: th in [2..5] bridge node's tmask[v]
    if (r < 0.62 && max_cluster_sz >= 2) {
        std::vector<uint64_t> bridges;
        std::vector<double> weights;
        std::unordered_set<uint64_t> seen;
        for (int i = 0; i < n; ++i) {
            if (!S.V[i].alive || S.V[i].start) continue;
            uint64_t tm = M.tmask[i];
            int pc = __builtin_popcountll(tm);
            if (pc >= 2 && pc <= std::min(5, max_cluster_sz)) {
                if (seen.insert(tm).second) {
                    int ex = 0;
                    for (int j = 0; j < n; ++j) {
                        if (S.V[j].alive && !S.V[j].start && M.tmask[j] != 0 && (M.tmask[j] & ~tm) == 0) ex++;
                    }
                    bridges.push_back(tm);
                    weights.push_back((double)ex + 2.0);
                }
            }
        }
        if (!bridges.empty()) {
            std::discrete_distribution<size_t> dist(weights.begin(), weights.end());
            uint64_t m1 = bridges[dist(rng)];
            if (bridges.size() >= 2 && u01(rng) < 0.20) {
                uint64_t m2 = bridges[dist(rng)];
                uint64_t u = m1 | m2;
                if (__builtin_popcountll(u) <= max_cluster_sz) return u;
            }
            return m1;
        }
    }

    // (b) 30%: Long-lived pin (life >= 100) associated high-cost target bundle
    if (r < 0.75) {
        std::vector<int> pins;
        for (int i = 0; i < n; ++i) {
            if (!S.V[i].alive || S.V[i].start) continue;
            if (M.life[i] >= 100 && M.tmask[i] != 0) pins.push_back(i);
        }
        if (pins.empty()) {
            for (int i = 0; i < n; ++i) {
                if (S.V[i].alive && !S.V[i].start && M.life[i] >= 30 && M.tmask[i] != 0) pins.push_back(i);
            }
        }
        if (!pins.empty()) {
            int v = pins[rng() % pins.size()];
            uint64_t tm = M.tmask[v];
            int pc = __builtin_popcountll(tm);
            if (pc >= 1 && pc <= max_cluster_sz) {
                return tm;
            } else if (pc > max_cluster_sz) {
                std::vector<int> cand_tids;
                for (int t = 0; t < M.nt; ++t) if (tm & (1ULL << t)) cand_tids.push_back(t);
                std::sort(cand_tids.begin(), cand_tids.end(), [&](int a, int b) {
                    return M.priv[a] > M.priv[b];
                });
                int lo_sz = std::min(max_cluster_sz, 2);
                int take = lo_sz + (int)(rng() % std::max(1, max_cluster_sz - lo_sz + 1));
                take = std::min<int>(take, (int)cand_tids.size());
                int pool_sz = std::min<int>((int)cand_tids.size(), take * 2 + 2);
                std::shuffle(cand_tids.begin(), cand_tids.begin() + pool_sz, rng);
                uint64_t mask = 0;
                for (int k = 0; k < take; ++k) mask |= (1ULL << cand_tids[k]);
                return mask;
            }
        }
    }

    // (c) 25% (and fallback): Random 1..4 targets among priv >= 3
    std::vector<int> heavy;
    std::vector<double> w;
    for (int t = 0; t < M.nt; ++t) {
        if (M.priv[t] >= 3) {
            heavy.push_back(t);
            w.push_back((double)(M.priv[t] * M.priv[t]));
        }
    }
    if (heavy.empty()) {
        for (int t = 0; t < M.nt; ++t) {
            if (M.priv[t] >= 1) {
                heavy.push_back(t);
                w.push_back((double)(M.priv[t] + 1));
            }
        }
    }
    if (heavy.empty()) return (1ULL << (rng() % M.nt));

    int sz = 1 + (int)(rng() % std::min<int>(4, std::min<int>(max_cluster_sz, (int)heavy.size())));
    std::discrete_distribution<size_t> dist(w.begin(), w.end());
    uint64_t mask = 0;
    for (int tries = 0; tries < sz * 6 && __builtin_popcountll(mask) < sz; ++tries) {
        mask |= (1ULL << heavy[dist(rng)]);
    }
    return mask;
}

// ---------- Puzzle Input Record ----------
struct InputLineage {
    std::string id;
    u64 limit;
    std::vector<u64> starts;
    std::vector<u64> targets;
    ProgRec prog;
};

static void runLineageSearch(
    const ProgRec &init_prog,
    const std::vector<ProgRec> &alt_progs,
    ProgRec &global_best_prog,
    double secs,
    int max_cluster_sz,
    int knn_k,
    double neutral_prob,
    Workspace &WS,
    ClusterStats &st
) {
    double t0 = nowSec();
    double deadline = t0 + secs;

    State cur_S;
    if (!fromProgram(init_prog.prog, init_prog.ops, cur_S)) return;
    dce(cur_S);
    compact(cur_S);

    ProgRec cur_prog = init_prog;
    int cur_peak = NR, cur_tight46 = 0;
    verifyProg(cur_prog, &cur_peak, &cur_tight46);

    if (cur_S.cost() < (int)cur_prog.size()) {
        SchedResult sr = schedule_cluster_live48(cur_S, cur_prog, 24, 4);
        if (sr.ok && verifyProg(sr.prog)) {
            cur_prog = std::move(sr.prog);
            cur_tight46 = sr.tight_ge46;
            st.strict_acc++;
            if (cur_prog.size() < global_best_prog.size()) global_best_prog = cur_prog;
        }
    }

    State best_S = cur_S;
    ProgRec best_prog = cur_prog;
    DagMeta M;

    // Step 1: Initial heavy-cone Hitting-Set sweep in balanced batches (max 8 targets per batch
    // so |U| stays rich ~220+ and W stays dense ~65k+!)
    for (int hpass = 0; hpass < 2 && nowSec() < deadline; ++hpass) {
        if (!analyzeDag(cur_S, cur_prog, M)) break;
        std::vector<int> heavy_tids;
        for (int t = 0; t < M.nt; ++t) {
            if (M.priv[t] >= 4) heavy_tids.push_back(t);
        }
        if (heavy_tids.empty()) break;
        std::sort(heavy_tids.begin(), heavy_tids.end(), [&](int a, int b) {
            return M.priv[a] > M.priv[b];
        });
        bool any_improved = false;
        const int batch_sz = 8;
        for (size_t off = 0; off < heavy_tids.size() && nowSec() < deadline; off += batch_sz) {
            if (off > 0 && !analyzeDag(cur_S, cur_prog, M)) break;
            uint64_t bmask = 0;
            for (size_t j = off; j < std::min(heavy_tids.size(), off + batch_sz); ++j) {
                if (heavy_tids[j] < M.nt) bmask |= (1ULL << heavy_tids[j]);
            }
            if (bmask == 0) continue;
            bool imp = tryApplyCluster(
                cur_S, cur_prog, cur_tight46, best_S, best_prog, M, WS,
                bmask, knn_k, 256, neutral_prob, false, deadline, st, true
            );
            if (imp) {
                any_improved = true;
                if (best_prog.size() < global_best_prog.size()) global_best_prog = best_prog;
                break; // re-analyze fresh heavy targets
            }
        }
        if (!any_improved) break;
    }

    // Step 2: Main Cluster LNS loop
    int stag = 0;
    bool meta_dirty = true;
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    while (nowSec() < deadline) {
        if (meta_dirty) {
            if (!analyzeDag(cur_S, cur_prog, M)) break;
            meta_dirty = false;
        }
        uint64_t mask = sampleClusterMask(cur_S, M, max_cluster_sz);
        if (mask == 0) continue;

        st.iters++;
        int old_cost = cur_S.cost();
        bool accepted = tryApplyCluster(
            cur_S, cur_prog, cur_tight46, best_S, best_prog, M, WS,
            mask, knn_k, 128, neutral_prob, true, deadline, st, false
        );

        if (accepted) {
            meta_dirty = true;
            if (cur_S.cost() < old_cost) {
                stag = 0;
                if (best_prog.size() < global_best_prog.size()) global_best_prog = best_prog;
            } else {
                stag++;
            }
        } else {
            stag++;
        }

        if (stag >= 400) {
            stag = 0;
            st.resets++;
            bool did_alt = false;
            if (!alt_progs.empty() && u01(rng) < 0.25) {
                const auto &ap = alt_progs[rng() % alt_progs.size()];
                if ((int)ap.size() <= (int)best_prog.size() + 12) {
                    State alt_S;
                    if (fromProgram(ap.prog, ap.ops, alt_S)) {
                        dce(alt_S);
                        compact(alt_S);
                        cur_S = std::move(alt_S);
                        cur_prog = ap;
                        verifyProg(cur_prog, &cur_peak, &cur_tight46);
                        did_alt = true;
                    }
                }
            }
            if (!did_alt) {
                cur_S = best_S;
                cur_prog = best_prog;
                verifyProg(cur_prog, &cur_peak, &cur_tight46);
            }
            meta_dirty = true;
        }
    }

    if (best_prog.size() < global_best_prog.size() && verifyProg(best_prog)) {
        global_best_prog = best_prog;
    }
}

int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    double secs = argc > 1 ? std::atof(argv[1]) : 10.0;
    u64 seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1ULL;
    int max_cluster_sz = argc > 3 ? std::atoi(argv[3]) : 6;
    int knn_k = argc > 4 ? std::atoi(argv[4]) : 96;
    double neutral_prob = argc > 5 ? std::atof(argv[5]) : 0.35;

    if (max_cluster_sz < 1) max_cluster_sz = 1;
    if (max_cluster_sz > 12) max_cluster_sz = 12;
    if (knn_k < 8) knn_k = 8;
    if (knn_k > 512) knn_k = 512;

    rng.seed(seed * 0x9E3779B97F4A7C15ULL + 17ULL);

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

    Workspace WS;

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
            std::fprintf(stderr, "quotient_cluster_lns %s ERROR: no valid input lineage\n", id.c_str());
            continue;
        }
        std::stable_sort(lineages.begin(), lineages.end(), [](const ProgRec &a, const ProgRec &b) {
            return a.size() < b.size();
        });

        ProgRec global_best = lineages[0];
        size_t init_best_len = global_best.size();
        ClusterStats st;
        double t_start = nowSec();

        int K = (int)lineages.size();
        if (K == 1) {
            runLineageSearch(lineages[0], {}, global_best, secs, max_cluster_sz, knn_k, neutral_prob, WS, st);
        } else {
            double primary_secs = secs * 0.55;
            double alt_secs = (secs * 0.45) / (double)(K - 1);
            std::vector<ProgRec> alts(lineages.begin() + 1, lineages.end());
            runLineageSearch(lineages[0], alts, global_best, primary_secs, max_cluster_sz, knn_k, neutral_prob, WS, st);
            for (int k = 1; k < K; ++k) {
                runLineageSearch(lineages[k], {}, global_best, alt_secs, max_cluster_sz, knn_k, neutral_prob, WS, st);
            }
        }

        double elapsed = nowSec() - t_start;
        if (!verifyProg(global_best)) {
            global_best = lineages[0];
        }

        std::fprintf(
            stderr,
            "qclns %s lineages=%d start=%zu best=%zu gain=%zd iters=%ld strict=%ld "
            "heavy_gain=%ld tight=%ld neutral=%ld sched_fail=%ld(strict=%ld) resets=%ld time=%.2fs\n",
            id.c_str(), K, init_best_len, global_best.size(),
            (ssize_t)init_best_len - (ssize_t)global_best.size(),
            st.iters, st.strict_acc, st.heavy_gains, st.tight_acc,
            st.neutral_acc, st.sched_fail, st.strict_sched_fail, st.resets, elapsed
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
