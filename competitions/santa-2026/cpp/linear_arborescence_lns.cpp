// Santa 2026 — Convex Multi-Output Linear Forest Symbolic Unfolding,
// Multi-Target Linear Arborescence (RelationBank), Hcub Signed-Pair CSE,
// and Live <= 48 Rescue Scheduler (bin/linear_arborescence_lns)
//
// Compile:
//   g++ -O3 -std=c++20 -march=native cpp/linear_arborescence_lns.cpp -o bin/linear_arborescence_lns
//
// CLI:
//   bin/linear_arborescence_lns <secs> <seed> [max_lin_nodes=44] [arb_tries=24] [neutral_prob=0.30]
//   VW_CPU=1 uses clock_gettime(CLOCK_PROCESS_CPUTIME_ID).

#include "core.h"

#include <cmath>
#include <cstdlib>
#include <ctime>
#include <limits>
#include <numeric>

static const bool USECPU = (std::getenv("VW_CPU") && std::atoi(std::getenv("VW_CPU")) != 0);
static const bool LDEBUG = (std::getenv("LALNS_DEBUG") && std::atoi(std::getenv("LALNS_DEBUG")) != 0);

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
    static constexpr size_t BLOOM_WORDS = 16384; // 1M bits = 128 KB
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

// ---------- DAG Metadata ----------
struct DagMeta {
    std::vector<int> order;
    std::vector<int> topo_pos;
    std::vector<uint64_t> tmask;
    std::vector<int> node_tid;    // -1 if not a non-start alive target (indexed by sorted_T)
    std::vector<int> target_node; // sorted_tid -> node idx in S.V (-1 if start)
    std::vector<int> users;       // node -> user count
    std::vector<int> life;        // node -> lifetime span
    std::vector<int> def_step;    // node -> step index in cur_prog (0 for starts)
    std::vector<uint8_t> has_cancel_hint; // 1 if +/- cone has potential cancellation
    std::vector<int> pm_chain_len; // length of +/- chain ending at node
    int nt = 0;
};

// ---------- Module A: Per-Puzzle Multi-Target Linear Relation Bank ----------
struct RelTerm {
    int tid;   // index into RelationBank::sorted_T
    int64_t c; // non-zero coefficient (can be > 4 for 2-target quotient)
};

enum QTag : uint8_t {
    QTAG_LINEAR = 0, // |c| <= 4 or small linear
    QTAG_START = 1,  // q in STARTS
    QTAG_START_PM1 = 2, // q == s +- 1 for s in STARTS
    QTAG_GENERAL = 3 // general q >= 3
};

struct TargetRel {
    int lhs_tid = -1;
    std::vector<RelTerm> terms; // T[lhs_tid] = sum(c * T[tid]) + rem_sgn * rem
    u64 rem = 0;
    int8_t rem_sgn = 0; // -1, 0, +1
    uint8_t kind = 0;   // 1 = 2-target, 2 = 3-target, 3 = 4+4 MITM LLL
    QTag qtag = QTAG_LINEAR;
    int start_idx = -1; // for QTAG_START / QTAG_START_PM1
    int8_t start_delta = 0; // -1 or +1 for QTAG_START_PM1
    double score = 0.0;
};

struct RelationBank {
    std::vector<u64> sorted_T;
    std::unordered_map<u64, int> val_to_tid;
    std::vector<std::vector<TargetRel>> rels; // per tid
    std::vector<std::vector<int>> adj;        // undirected relation graph on tids
    int nt = 0;
    int total_rels = 0;
    double build_ms = 0.0;

    static bool verifyRel(const std::vector<u64> &T, const TargetRel &R) {
        __int128 acc = (__int128)R.rem_sgn * (__int128)R.rem;
        for (const auto &tm : R.terms) {
            acc += (__int128)tm.c * (__int128)T[tm.tid];
        }
        return acc == (__int128)T[R.lhs_tid];
    }

    static std::string relKey(const TargetRel &R) {
        std::string s;
        s.reserve(64);
        for (const auto &tm : R.terms) {
            s += std::to_string(tm.tid);
            s += ':';
            s += std::to_string(tm.c);
            s += ',';
        }
        s += (R.rem_sgn > 0 ? '+' : (R.rem_sgn < 0 ? '-' : '0'));
        s += std::to_string(R.rem);
        return s;
    }

    void build() {
        double t0 = nowSec();
        sorted_T = TARGETS;
        std::sort(sorted_T.begin(), sorted_T.end());
        sorted_T.erase(std::unique(sorted_T.begin(), sorted_T.end()), sorted_T.end());
        nt = (int)sorted_T.size();
        val_to_tid.clear();
        for (int i = 0; i < nt; ++i) val_to_tid[sorted_T[i]] = i;

        rels.assign(nt, {});
        adj.assign(nt, {});
        total_rels = 0;
        if (nt <= 1) { build_ms = (nowSec() - t0) * 1000.0; return; }

        // Helper: tag quotient q against STARTS
        auto tagQ = [&](u64 q, QTag &qt, int &sidx, int8_t &sdel) {
            qt = QTAG_GENERAL;
            sidx = -1;
            sdel = 0;
            if (q <= 2) { qt = QTAG_LINEAR; return; }
            for (int i = 0; i < (int)STARTS.size(); ++i) {
                if (STARTS[i] == q) { qt = QTAG_START; sidx = i; return; }
            }
            for (int i = 0; i < (int)STARTS.size(); ++i) {
                if (STARTS[i] + 1 == q) { qt = QTAG_START_PM1; sidx = i; sdel = +1; return; }
                if (STARTS[i] > 1 && STARTS[i] - 1 == q) { qt = QTAG_START_PM1; sidx = i; sdel = -1; return; }
            }
            if (q <= 4) { qt = QTAG_LINEAR; return; }
        };

        // 1. 2-target quotient-diff: T_j = q * T_i +- r
        std::vector<std::vector<TargetRel>> bank2(nt);
        const u64 LIM2 = (1ULL << 26);
        for (int i = 0; i < nt; ++i) {
            u64 ti = sorted_T[i];
            if (ti == 0) continue;
            for (int j = i + 1; j < nt; ++j) {
                u64 tj = sorted_T[j];
                u64 q0 = tj / ti;
                u64 qlo = (q0 > 1) ? (q0 - 1) : 1ULL;
                u64 qhi = q0 + 2;
                for (u64 q = qlo; q <= qhi; ++q) {
                    u128 prod128 = (u128)q * (u128)ti;
                    if (prod128 > (u128)LIMIT) break;
                    u64 prod = (u64)prod128;
                    u64 r = (tj >= prod) ? (tj - prod) : (prod - tj);
                    if (r > LIM2 || r >= tj / 4) continue;
                    int8_t sgn = (r == 0) ? 0 : (tj >= prod ? +1 : -1);
                    QTag qt; int sidx; int8_t sdel;
                    tagQ(q, qt, sidx, sdel);
                    double qpen = (q == 1) ? 0.5 : (q == 2 || qt == QTAG_START ? 1.0 : (qt == QTAG_START_PM1 ? 1.5 : 2.5));
                    TargetRel rel;
                    rel.lhs_tid = j;
                    rel.terms.push_back({i, (int64_t)q});
                    rel.rem = r;
                    rel.rem_sgn = sgn;
                    rel.kind = 1;
                    rel.qtag = qt;
                    rel.start_idx = sidx;
                    rel.start_delta = sdel;
                    rel.score = (double)(r + 1) * qpen;
                    bank2[j].push_back(std::move(rel));

                    // Reverse direction when q == 1: T_i = T_j -+ r
                    if (q == 1 && r < ti / 4) {
                        TargetRel rev;
                        rev.lhs_tid = i;
                        rev.terms.push_back({j, 1});
                        rev.rem = r;
                        rev.rem_sgn = (int8_t)(-sgn);
                        rev.kind = 1;
                        rev.qtag = QTAG_LINEAR;
                        rev.score = (double)(r + 1) * 0.5;
                        bank2[i].push_back(std::move(rev));
                    }
                }
            }
        }
        for (int t = 0; t < nt; ++t) {
            auto &v = bank2[t];
            std::sort(v.begin(), v.end(), [](const TargetRel &a, const TargetRel &b) {
                return a.score < b.score;
            });
            if (v.size() > 8) v.resize(8);
        }

        // 2. 3-target small-coef linear: T_k = a * T_j + b * T_i +- r, (a,b) in [-6,6]^2 \ {0}
        std::vector<std::vector<TargetRel>> bank3(nt);
        const u64 LIM3 = (1ULL << 23);
        for (int i = 0; i < nt; ++i) {
            __int128 ti = (__int128)sorted_T[i];
            for (int j = i + 1; j < nt; ++j) {
                __int128 tj = (__int128)sorted_T[j];
                for (int a = -6; a <= 6; ++a) {
                    __int128 atj = (__int128)a * tj;
                    for (int b = -6; b <= 6; ++b) {
                        if (a == 0 || b == 0) continue; // 2-target already covers single-term
                        __int128 v128 = atj + (__int128)b * ti;
                        if (v128 < 1 || v128 > (__int128)LIMIT) continue;
                        u64 v = (u64)v128;
                        u64 lo_v = (v > LIM3) ? (v - LIM3) : 0ULL;
                        u64 hi_v = (v <= LIMIT - LIM3) ? (v + LIM3) : LIMIT;
                        auto it = std::lower_bound(sorted_T.begin(), sorted_T.end(), lo_v);
                        for (; it != sorted_T.end() && *it <= hi_v; ++it) {
                            int k = (int)(it - sorted_T.begin());
                            if (k == i || k == j) continue;
                            u64 tk = *it;
                            u64 r = (tk >= v) ? (tk - v) : (v - tk);
                            if (r > LIM3) continue;
                            int8_t sgn = (r == 0) ? 0 : (tk >= v ? +1 : -1);
                            int l1 = std::abs(a) + std::abs(b);
                            TargetRel rel;
                            rel.lhs_tid = k;
                            rel.terms.push_back({i, b});
                            rel.terms.push_back({j, a});
                            rel.rem = r;
                            rel.rem_sgn = sgn;
                            rel.kind = 2;
                            rel.qtag = QTAG_LINEAR;
                            rel.score = (double)(r + 1) * (double)(1 + l1);
                            bank3[k].push_back(std::move(rel));
                        }
                    }
                }
            }
        }
        for (int t = 0; t < nt; ++t) {
            auto &v = bank3[t];
            std::sort(v.begin(), v.end(), [](const TargetRel &a, const TargetRel &b) {
                return a.score < b.score;
            });
            if (v.size() > 8) v.resize(8);
        }

        // 3. Sliding-window 4+4 MITM multi-target LLL cancellations
        std::vector<std::vector<TargetRel>> bankM(nt);
        const __int128 LIMM = (__int128)(1ULL << 22);
        struct HalfEntry {
            __int128 val;
            int8_t c[4];
            uint8_t nnz;
            uint8_t l1;
        };
        std::vector<HalfEntry> left_arr;
        left_arr.reserve(6561);

        int win = std::min(8, nt);
        int max_s = std::max(0, nt - win);
        if (win >= 3) {
            int nl = win / 2;
            int nr = win - nl;
            for (int s = 0; s <= max_s; ++s) {
                left_arr.clear();
                // Generate all c[0..nl-1] in [-4, 4] with l1 <= 9
                int8_t c[4] = {0, 0, 0, 0};
                auto genLeft = [&](auto &&self, int idx, __int128 acc, uint8_t nnz, uint8_t l1) -> void {
                    if (idx == nl) {
                        left_arr.push_back({acc, {c[0], c[1], c[2], c[3]}, nnz, l1});
                        return;
                    }
                    __int128 tv = (__int128)sorted_T[s + idx];
                    for (int v = -4; v <= 4; ++v) {
                        uint8_t nl1 = l1 + (uint8_t)std::abs(v);
                        if (nl1 > 10) continue;
                        uint8_t nnnz = nnz + (v != 0 ? 1 : 0);
                        if (nnnz > 6) continue;
                        c[idx] = (int8_t)v;
                        self(self, idx + 1, acc + (__int128)v * tv, nnnz, nl1);
                    }
                };
                genLeft(genLeft, 0, 0, 0, 0);

                std::sort(left_arr.begin(), left_arr.end(), [](const HalfEntry &a, const HalfEntry &b) {
                    return a.val < b.val;
                });

                int8_t d[4] = {0, 0, 0, 0};
                auto genRight = [&](auto &&self, int idx, __int128 acc, uint8_t nnz, uint8_t l1) -> void {
                    if (idx == nr) {
                        if (nnz == 0) return; // require at least one non-zero in right half
                        __int128 lo = -acc - LIMM;
                        __int128 hi = -acc + LIMM;
                        auto it_mid = std::lower_bound(left_arr.begin(), left_arr.end(), -acc,
                                                       [](const HalfEntry &e, __int128 key) { return e.val < key; });
                        auto it_lo = std::lower_bound(left_arr.begin(), it_mid, lo,
                                                      [](const HalfEntry &e, __int128 key) { return e.val < key; });
                        auto it_hi = std::upper_bound(it_mid, left_arr.end(), hi,
                                                      [](__int128 key, const HalfEntry &e) { return key < e.val; });
                        // Cap inner scan to at most 64 closest entries around -acc (keeps dense puzzles < 10ms!)
                        if (it_hi - it_lo > 64) {
                            auto c_lo = (it_mid - left_arr.begin() >= 32) ? (it_mid - 32) : left_arr.begin();
                            auto c_hi = (left_arr.end() - it_mid >= 32) ? (it_mid + 32) : left_arr.end();
                            if (c_lo > it_lo) it_lo = c_lo;
                            if (c_hi < it_hi) it_hi = c_hi;
                        }
                        for (auto it = it_lo; it != it_hi; ++it) {
                            uint8_t tot_nnz = it->nnz + nnz;
                            if (tot_nnz < 3 || tot_nnz > 6) continue;
                            uint8_t tot_l1 = it->l1 + l1;
                            if (tot_l1 > 12) continue;
                            __int128 rem128 = it->val + acc; // sum coef * T = rem
                            u64 abs_rem = (rem128 >= 0) ? (u64)rem128 : (u64)(-rem128);
                            if (abs_rem > (u64)LIMM) continue;

                            // Gather full coefs
                            int8_t full[8];
                            for (int u = 0; u < nl; ++u) full[u] = it->c[u];
                            for (int u = 0; u < nr; ++u) full[nl + u] = d[u];

                            // Register for every m with |full[m]| == 1
                            for (int m = 0; m < win; ++m) {
                                if (full[m] != 1 && full[m] != -1) continue;
                                int8_t cm = full[m];
                                // cm * T[s+m] + sum_{p!=m} full[p]*T[s+p] = rem128
                                // => T[s+m] = sum_{p!=m} (-cm*full[p])*T[s+p] + cm * rem128
                                TargetRel rel;
                                rel.lhs_tid = s + m;
                                rel.terms.reserve(tot_nnz - 1);
                                for (int p = 0; p < win; ++p) {
                                    if (p == m || full[p] == 0) continue;
                                    rel.terms.push_back({s + p, (int64_t)(-cm * full[p])});
                                }
                                __int128 rhs_rem = (__int128)cm * rem128;
                                if (rhs_rem == 0) {
                                    rel.rem = 0;
                                    rel.rem_sgn = 0;
                                } else if (rhs_rem > 0) {
                                    rel.rem = (u64)rhs_rem;
                                    rel.rem_sgn = +1;
                                } else {
                                    rel.rem = (u64)(-rhs_rem);
                                    rel.rem_sgn = -1;
                                }
                                rel.kind = 3;
                                rel.qtag = QTAG_LINEAR;
                                rel.score = (double)(rel.rem + 1) * (double)(tot_l1 * tot_l1);
                                bankM[s + m].push_back(std::move(rel));
                            }
                        }
                        return;
                    }
                    __int128 tv = (__int128)sorted_T[s + nl + idx];
                    for (int v = -4; v <= 4; ++v) {
                        uint8_t nl1 = l1 + (uint8_t)std::abs(v);
                        if (nl1 > 10) continue;
                        uint8_t nnnz = nnz + (v != 0 ? 1 : 0);
                        if (nnnz > 6) continue;
                        d[idx] = (int8_t)v;
                        self(self, idx + 1, acc + (__int128)v * tv, nnnz, nl1);
                    }
                };
                genRight(genRight, 0, 0, 0, 0);
            }
        }
        for (int t = 0; t < nt; ++t) {
            auto &v = bankM[t];
            std::sort(v.begin(), v.end(), [](const TargetRel &a, const TargetRel &b) {
                return a.score < b.score;
            });
            // Dedup and keep top 12
            std::unordered_set<std::string> seen;
            std::vector<TargetRel> kept;
            kept.reserve(12);
            for (auto &r : v) {
                std::string key = relKey(r);
                if (seen.insert(key).second) {
                    kept.push_back(std::move(r));
                    if (kept.size() >= 12) break;
                }
            }
            v.swap(kept);
        }

        // Merge bank2, bank3, bankM into rels[t] with dedup + exactness check
        for (int t = 0; t < nt; ++t) {
            std::unordered_set<std::string> seen;
            auto addList = [&](std::vector<TargetRel> &src) {
                for (auto &r : src) {
                    if (!verifyRel(sorted_T, r)) continue;
                    std::string key = relKey(r);
                    if (seen.insert(key).second) {
                        rels[t].push_back(std::move(r));
                    }
                }
            };
            addList(bank2[t]);
            addList(bank3[t]);
            addList(bankM[t]);
            total_rels += (int)rels[t].size();
            for (const auto &r : rels[t]) {
                for (const auto &tm : r.terms) {
                    adj[t].push_back(tm.tid);
                    adj[tm.tid].push_back(t);
                }
            }
        }
        for (int t = 0; t < nt; ++t) {
            auto &a = adj[t];
            std::sort(a.begin(), a.end());
            a.erase(std::unique(a.begin(), a.end()), a.end());
        }
        build_ms = (nowSec() - t0) * 1000.0;
    }
};

static bool analyzeDag(const State &S, const ProgRec &cur_prog, const RelationBank &RB, DagMeta &M) {
    int n = (int)S.V.size();
    if (!topo(S, M.order)) return false;

    M.topo_pos.assign(n, 0);
    for (int k = 0; k < (int)M.order.size(); ++k) M.topo_pos[M.order[k]] = k;

    M.nt = RB.nt;
    M.tmask.assign(n, 0ULL);
    M.node_tid.assign(n, -1);
    M.target_node.assign(RB.nt, -1);
    M.users.assign(n, 0);

    for (int i = 0; i < n; ++i) {
        if (!S.V[i].alive) continue;
        if (S.V[i].target) {
            auto it = RB.val_to_tid.find(S.V[i].v);
            if (it != RB.val_to_tid.end() && it->second < 64) {
                int tid = it->second;
                M.target_node[tid] = i;
                if (!S.V[i].start) {
                    M.node_tid[i] = tid;
                    M.tmask[i] = (1ULL << tid);
                }
            }
        }
        if (!S.V[i].start) {
            M.users[S.V[i].a]++;
            M.users[S.V[i].b]++;
        }
    }

    for (int idx = (int)M.order.size() - 1; idx >= 0; --idx) {
        int u = M.order[idx];
        if (!S.V[u].alive || S.V[u].start) continue;
        M.tmask[S.V[u].a] |= M.tmask[u];
        M.tmask[S.V[u].b] |= M.tmask[u];
    }

    // +/- chain length and quick cancellation hint (depth-6 symbolic unfold)
    M.pm_chain_len.assign(n, 0);
    M.has_cancel_hint.assign(n, 0);
    for (int u : M.order) {
        if (!S.V[u].alive || S.V[u].start) continue;
        char op = S.V[u].op;
        if (op == '+' || op == '-') {
            M.pm_chain_len[u] = 1 + std::max(M.pm_chain_len[S.V[u].a], M.pm_chain_len[S.V[u].b]);
        }
    }
    // Check shallow cancellation hints for +/- nodes
    std::vector<std::pair<int, int>> vec_tmp;
    for (int u : M.order) {
        if (!S.V[u].alive || S.V[u].start) continue;
        if (S.V[u].op != '+' && S.V[u].op != '-') continue;
        if (M.pm_chain_len[u] < 2) continue;
        // Expand up to 24 +/- steps into (node, sign) pairs; if any node cancels, mark!
        vec_tmp.clear();
        vec_tmp.push_back({u, +1});
        int expands = 0;
        bool cancel_found = false;
        while (expands < 24 && vec_tmp.size() <= 40) {
            // Find deepest +/- node in vec_tmp
            int best_k = -1, best_pos = -1;
            for (int k = 0; k < (int)vec_tmp.size(); ++k) {
                int nd = vec_tmp[k].first;
                if (!S.V[nd].start && (S.V[nd].op == '+' || S.V[nd].op == '-')) {
                    if (M.topo_pos[nd] > best_pos) { best_pos = M.topo_pos[nd]; best_k = k; }
                }
            }
            if (best_k < 0) break;
            int nd = vec_tmp[best_k].first;
            int sgn = vec_tmp[best_k].second;
            vec_tmp[best_k] = vec_tmp.back();
            vec_tmp.pop_back();
            int a = S.V[nd].a, b = S.V[nd].b;
            int sa = sgn;
            int sb = (S.V[nd].op == '+') ? sgn : -sgn;
            auto addTerm = [&](int x, int sx) {
                for (size_t k = 0; k < vec_tmp.size(); ++k) {
                    if (vec_tmp[k].first == x) {
                        if ((vec_tmp[k].second > 0 && sx < 0) || (vec_tmp[k].second < 0 && sx > 0)) {
                            cancel_found = true;
                        }
                        vec_tmp[k].second += sx;
                        if (vec_tmp[k].second == 0) {
                            vec_tmp[k] = vec_tmp.back();
                            vec_tmp.pop_back();
                        }
                        return;
                    }
                }
                vec_tmp.push_back({x, sx});
            };
            addTerm(a, sa);
            addTerm(b, sb);
            expands++;
            if (cancel_found) break;
        }
        if (cancel_found) M.has_cancel_hint[u] = 1;
    }

    // Lifetimes and def_step from cur_prog
    M.life.assign(n, 0);
    M.def_step.assign(n, 0);
    std::unordered_map<u64, int> val_to_node;
    val_to_node.reserve(n * 2);
    for (int i = 0; i < n; ++i) if (S.V[i].alive) val_to_node[S.V[i].v] = i;

    std::vector<int> def_st(n, -1), last_st(n, -1);
    u64 R[NR];
    bool valid[NR];
    std::memset(valid, 0, sizeof(valid));
    for (int i = 0; i < (int)STARTS.size(); ++i) {
        R[i] = STARTS[i];
        valid[i] = true;
        auto it = val_to_node.find(STARTS[i]);
        if (it != val_to_node.end()) def_st[it->second] = 0;
    }
    bool sim_ok = true;
    for (int k = 0; k < (int)cur_prog.prog.size(); ++k) {
        int a = cur_prog.prog[k][1], b = cur_prog.prog[k][2], d = cur_prog.prog[k][3];
        if (a < 0 || a >= NR || b < 0 || b >= NR || d < 0 || d >= NR || !valid[a] || !valid[b]) {
            sim_ok = false; break;
        }
        auto ita = val_to_node.find(R[a]);
        if (ita != val_to_node.end()) last_st[ita->second] = k + 1;
        auto itb = val_to_node.find(R[b]);
        if (itb != val_to_node.end()) last_st[itb->second] = k + 1;
        u64 out = 0;
        if (!apply(cur_prog.ops[k], R[a], R[b], out)) { sim_ok = false; break; }
        R[d] = out;
        valid[d] = true;
        auto itd = val_to_node.find(out);
        if (itd != val_to_node.end() && def_st[itd->second] < 0) def_st[itd->second] = k + 1;
    }
    if (sim_ok) {
        for (int i = 0; i < n; ++i) {
            M.def_step[i] = (def_st[i] >= 0) ? def_st[i] : M.topo_pos[i];
            if (def_st[i] >= 0 && last_st[i] >= def_st[i]) {
                M.life[i] = last_st[i] - def_st[i];
            }
        }
    } else {
        for (int i = 0; i < n; ++i) M.def_step[i] = M.topo_pos[i];
        for (int i = 0; i < n; ++i) if (S.V[i].alive && !S.V[i].start) {
            last_st[S.V[i].a] = std::max(last_st[S.V[i].a], M.topo_pos[i]);
            last_st[S.V[i].b] = std::max(last_st[S.V[i].b], M.topo_pos[i]);
        }
        for (int i = 0; i < n; ++i) if (S.V[i].alive && last_st[i] > M.topo_pos[i]) {
            M.life[i] = last_st[i] - M.topo_pos[i];
        }
    }
    return true;
}

// ---------- Module D: nfree+freed==0 Guarded 320-Try + Local Backtracking Rescue Scheduler ----------
struct SchedResult {
    bool ok = false;
    bool rescued_by_dfs = false;
    int regpeak = NR + 1;
    int tight_ge46 = 1 << 20;
    ProgRec prog;
};

static SchedResult schedule_live48_rescue(
    const State &S,
    const ProgRec &guide_prog,
    bool is_strict,
    int tries = 24,
    int max_good_evals = 4
) {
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

    // Extract proven schedule order hints from guide_prog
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
    for (int u : order) {
        if (!S.V[u].alive || S.V[u].start) continue;
        if (hint_orig[u] >= 0) {
            hint_asap[u] = hint_orig[u];
        } else {
            hint_asap[u] = std::max(hint_asap[S.V[u].a], hint_asap[S.V[u].b]);
        }
    }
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
    if (total == 0) {
        best_res.ok = true;
        best_res.regpeak = S.ns;
        best_res.tight_ge46 = 0;
        return best_res;
    }

    int eff_tries = is_strict ? std::max(tries, 320) : std::max(1, tries);
    static const double ALPHAS[5] = {0.0, 0.25, 0.50, 0.75, 1.0};

    std::vector<int> remUses(n), pend(n), reg(n), born(n), ready;
    ready.reserve(n);
    ProgRec cur;
    cur.prog.reserve(total);
    cur.ops.reserve(total);

    std::vector<int> cur_seq;
    cur_seq.reserve(total);
    std::vector<int> best_fail_seq;
    int best_fail_step = -1;

    int good_found = 0;
    for (int t = 0; t < eff_tries; ++t) {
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
        if (is_strict) cur_seq.clear();
        int regpeak = live;
        int tight46 = 0;
        bool ok = true;
        int fail_step = total;

        double alpha = ALPHAS[t % 5];
        int live_thr = (t % 3 == 0) ? 45 : ((t % 3 == 1) ? 44 : 46);
        bool from_scratch = (t >= eff_tries - std::max(4, eff_tries / 8));
        int jit_span = (t < 10) ? 1 : ((t < 40) ? 16 : ((t < 120) ? 48 : 120));

        for (int step = 0; step < total; ++step) {
            if (ready.empty()) { ok = false; fail_step = step; break; }
            int bi = -1;
            int bs = std::numeric_limits<int>::max();

            for (size_t k = 0; k < ready.size(); ++k) {
                int i = ready[k];
                const Val &x = S.V[i];
                int a = x.a, b = x.b;
                int freed = (remUses[a] == 1) + (b != a && remUses[b] == 1);
                // MANDATORY GUARD: skip candidates that cannot allocate a destination register!
                if (nfree + freed == 0) continue;

                int grow = (usersOf[i].empty() ? 0 : 1) - freed;
                bool is_new = (hint_orig[i] < 0);
                bool open_new = is_new && ((hint_orig[a] < 0) || (hint_orig[b] < 0));

                int sc = 0;
                if (t == 0) {
                    // Pure guide_prog order-preserving ALAP (NO forced early grow<0 reorder of old nodes when live < 45!)
                    if (!is_new) {
                        sc = hint_orig[i] * 16;
                        if (live >= 45) sc += grow * 4000;
                    } else {
                        sc = hint_alap[i] * 16 + 4;
                        if (open_new) sc -= 64;
                        if (usersOf[i].empty()) sc -= 32;
                        if (grow < 0) sc -= 48;
                        if (live >= 45) sc += grow * 4000;
                    }
                } else if (t == 1) {
                    // Pure guide_prog order-preserving ASAP for new nodes
                    if (!is_new) {
                        sc = hint_orig[i] * 16;
                        if (live >= 45) sc += grow * 4000;
                    } else {
                        sc = hint_asap[i] * 16 + 2;
                        if (open_new) sc -= 80;
                        if (usersOf[i].empty()) sc -= 40;
                        if (grow < 0) sc -= 48;
                        if (live >= 45) sc += grow * 4000;
                    }
                } else if (t < 10) {
                    // Exact alpha-interpolated order-preserving passes without jitter
                    int bh = is_new ? (int)std::lround((1.0 - alpha) * hint_asap[i] + alpha * hint_alap[i]) : hint_orig[i];
                    sc = bh * 16 + (is_new ? 3 : 0);
                    if (is_new) {
                        if (open_new) sc -= 96;
                        if (usersOf[i].empty()) sc -= 48;
                        if (grow < 0) sc -= 64;
                    }
                    if (live >= live_thr) sc += grow * 5000 - freed * 400;
                } else if (!from_scratch) {
                    // Order-preserving alpha-blend + local jitter
                    int bh = is_new ? (int)std::lround((1.0 - alpha) * hint_asap[i] + alpha * hint_alap[i]) : hint_orig[i];
                    sc = bh * 16 + (int)(rng() % jit_span);
                    if (is_new) {
                        if (open_new) sc -= 112;
                        if (usersOf[i].empty()) sc -= 48;
                        if (grow < 0) sc -= 64;
                    } else {
                        // Only apply grow<0 pressure relief to old nodes once live >= live_thr
                        if (live >= live_thr && grow < 0) sc -= 6000;
                    }
                    if (live >= live_thr) sc += grow * 5000 - freed * 500;
                    if (live >= 46 && (remUses[a] == 2 || (b != a && remUses[b] == 2))) sc -= 200;
                } else {
                    // From-scratch min-grow fallback
                    sc = grow * 64 - freed * 16;
                    if (open_new) sc -= 24;
                    if (usersOf[i].empty()) sc -= 12;
                    if (born[a] >= 0 && step - born[a] >= 25 && remUses[a] == 2) sc -= 10;
                    if (b != a && born[b] >= 0 && step - born[b] >= 25 && remUses[b] == 2) sc -= 10;
                    sc += (int)(rng() % 20);
                }
                if (sc < bs) { bs = sc; bi = (int)k; }
            }

            if (bi < 0) { ok = false; fail_step = step; break; }

            int i = ready[bi];
            ready[bi] = ready.back();
            ready.pop_back();
            const Val &x = S.V[i];
            int ra = reg[x.a], rb = reg[x.b];
            if (--remUses[x.a] == 0) { free_[nfree++] = ra; live--; }
            if (x.b != x.a && --remUses[x.b] == 0) { free_[nfree++] = rb; live--; }
            if (nfree == 0) { ok = false; fail_step = step; break; }
            int d = free_[--nfree];
            live++;
            if (live > regpeak) regpeak = live;
            if (live >= 46) tight46++;
            reg[i] = d;
            born[i] = step;
            cur.prog.push_back({0, ra, rb, d});
            cur.ops.push_back(x.op);
            if (is_strict) cur_seq.push_back(i);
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
        } else if (is_strict && fail_step > best_fail_step) {
            best_fail_step = fail_step;
            best_fail_seq = cur_seq;
        }
    }

    // Stage 2: Local Backtracking DFS Rescue from s_fail - 12 (strict reductions only!)
    if (!best_res.ok && is_strict && best_fail_step >= 0) {
        int s_start = std::max(0, best_fail_step - 12);
        // Replay best_fail_seq[0 .. s_start - 1] to build exact snapshot
        std::vector<int> r_remUses(n, 0), r_pend(n, 0), r_reg(n, -1);
        int r_free[NR];
        int r_nfree = 0;
        bool r_used[NR] = {false};
        int r_live = 0;
        for (int i = 0; i < n; ++i) if (S.V[i].alive) r_remUses[i] = (int)usersOf[i].size();
        for (int i = 0; i < S.ns; ++i) { r_reg[i] = i; r_used[i] = true; r_live++; }
        for (int r = NR - 1; r >= 0; --r) if (!r_used[r]) r_free[r_nfree++] = r;
        for (int i = 0; i < S.ns; ++i) if (r_remUses[i] == 0) { r_free[r_nfree++] = r_reg[i]; r_live--; }

        std::vector<int> r_ready;
        for (int i = 0; i < n; ++i) {
            if (S.V[i].alive && !S.V[i].start) {
                int a = S.V[i].a, b = S.V[i].b;
                r_pend[i] = (!S.V[a].start) + (b != a && !S.V[b].start);
                if (r_pend[i] == 0) r_ready.push_back(i);
            }
        }
        ProgRec prefix;
        prefix.prog.reserve(total);
        prefix.ops.reserve(total);
        bool replay_ok = true;
        int init_peak = r_live, init_tight = 0;
        for (int step = 0; step < s_start && step < (int)best_fail_seq.size(); ++step) {
            int i = best_fail_seq[step];
            auto it = std::find(r_ready.begin(), r_ready.end(), i);
            if (it == r_ready.end()) { replay_ok = false; break; }
            *it = r_ready.back();
            r_ready.pop_back();
            const Val &x = S.V[i];
            int ra = r_reg[x.a], rb = r_reg[x.b];
            if (--r_remUses[x.a] == 0) { r_free[r_nfree++] = ra; r_live--; }
            if (x.b != x.a && --r_remUses[x.b] == 0) { r_free[r_nfree++] = rb; r_live--; }
            if (r_nfree == 0) { replay_ok = false; break; }
            int d = r_free[--r_nfree];
            r_live++;
            if (r_live > init_peak) init_peak = r_live;
            if (r_live >= 46) init_tight++;
            r_reg[i] = d;
            prefix.prog.push_back({0, ra, rb, d});
            prefix.ops.push_back(x.op);
            if (usersOf[i].empty()) { r_free[r_nfree++] = d; r_live--; }
            for (int u : usersOf[i]) if (--r_pend[u] == 0) r_ready.push_back(u);
        }

        if (replay_ok) {
            int states_visited = 0;
            const int MAX_STATES = 4000;
            bool found = false;

            auto dfs = [&](auto &&self, int step, int live, int peak, int tight,
                           int nfree, int *free_arr,
                           std::vector<int> &ready_vec) -> void {
                if (found || states_visited >= MAX_STATES) return;
                states_visited++;
                if (step == total) {
                    found = true;
                    best_res.ok = true;
                    best_res.rescued_by_dfs = true;
                    best_res.regpeak = peak;
                    best_res.tight_ge46 = tight;
                    best_res.prog = prefix;
                    return;
                }
                if (ready_vec.empty()) return;

                struct Cand { int idx_in_ready; int node; int grow; int key; };
                std::vector<Cand> cands;
                cands.reserve(ready_vec.size());
                for (int k = 0; k < (int)ready_vec.size(); ++k) {
                    int i = ready_vec[k];
                    const Val &x = S.V[i];
                    int freed = (r_remUses[x.a] == 1) + (x.b != x.a && r_remUses[x.b] == 1);
                    if (nfree + freed == 0) continue;
                    int grow = (usersOf[i].empty() ? 0 : 1) - freed;
                    bool is_new = (hint_orig[i] < 0);
                    int key = grow * 10000 - freed * 1000 + (is_new ? hint_alap[i] : hint_orig[i]);
                    cands.push_back({k, i, grow, key});
                }
                if (cands.empty()) return;
                std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
                    return a.key < b.key;
                });

                int branch_cap = (step <= best_fail_step + 4) ? std::min<int>((int)cands.size(), 3) : 1;
                // If top candidate strictly reduces live (grow < 0) and we are tight, try it first; still allow top 3
                for (int c = 0; c < branch_cap && !found && states_visited < MAX_STATES; ++c) {
                    int i = cands[c].node;
                    const Val &x = S.V[i];

                    // Save mutable state minimally
                    int next_free[NR];
                    std::memcpy(next_free, free_arr, nfree * sizeof(int));
                    int nf = nfree;
                    int lv = live;
                    int ra = r_reg[x.a], rb = r_reg[x.b];

                    bool dec_a = (--r_remUses[x.a] == 0);
                    if (dec_a) { next_free[nf++] = ra; lv--; }
                    bool dec_b = (x.b != x.a && --r_remUses[x.b] == 0);
                    if (dec_b) { next_free[nf++] = rb; lv--; }
                    int d = next_free[--nf];
                    lv++;
                    int npk = std::max(peak, lv);
                    int ntg = tight + (lv >= 46 ? 1 : 0);
                    r_reg[i] = d;
                    prefix.prog.push_back({0, ra, rb, d});
                    prefix.ops.push_back(x.op);
                    if (usersOf[i].empty()) { next_free[nf++] = d; lv--; }

                    std::vector<int> next_ready = ready_vec;
                    next_ready[cands[c].idx_in_ready] = next_ready.back();
                    next_ready.pop_back();
                    std::vector<int> unlocked;
                    for (int u : usersOf[i]) {
                        if (--r_pend[u] == 0) {
                            next_ready.push_back(u);
                            unlocked.push_back(u);
                        }
                    }

                    self(self, step + 1, lv, npk, ntg, nf, next_free, next_ready);

                    // Undo
                    for (int u : usersOf[i]) ++r_pend[u];
                    prefix.prog.pop_back();
                    prefix.ops.pop_back();
                    r_reg[i] = -1;
                    if (x.b != x.a) ++r_remUses[x.b];
                    ++r_remUses[x.a];
                }
            };
            dfs(dfs, s_start, r_live, init_peak, init_tight, r_nfree, r_free, r_ready);
        }
    }

    return best_res;
}

// ---------- Weighted Dictionary W = A U P1(A) ----------
struct WRecipe {
    int16_t a;
    int16_t b;
    char op;
    int16_t score;
};

struct WEntry {
    u64 val;
    uint8_t cost;   // 0 for A, 1 for P1(A)
    uint8_t nrec;   // 0 for A, 1..3 for P1(A)
    int16_t a_node; // node index in State S.V if cost==0, else -1
    WRecipe rec[3];
};

struct WVal {
    u64 val;
    uint32_t wid_cost;
    inline int wid() const { return (int)(wid_cost >> 1); }
    inline int cost() const { return (int)(wid_cost & 1U); }
};

struct Workspace {
    FastWMap W_map;
    SmallUMap A_map;
    std::vector<WEntry> W;
    std::vector<WVal> W_sorted;
    std::vector<WVal> W_tmp;
    std::vector<u64> A_vals;
    std::vector<int> A_nodes;
    std::vector<int> A_step;
    uint32_t radix_cnt[65536];

    Workspace() {
        W.reserve(131072);
        W_sorted.reserve(131072);
        W_tmp.reserve(131072);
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
            for (size_t i = 0; i < n; ++i) radix_cnt[(src[i].val >> shift) & 0xFFFFU]++;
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

    void buildDictionary(const State &S, const DagMeta &M, const std::vector<uint8_t> &in_A) {
        int n = (int)S.V.size();
        struct AItem { u64 val; int node; int step; };
        std::vector<AItem> aitems;
        aitems.reserve(n);
        for (int i = 0; i < n; ++i) {
            if (!S.V[i].alive || !in_A[i]) continue;
            aitems.push_back({S.V[i].v, i, M.def_step[i]});
        }
        std::sort(aitems.begin(), aitems.end(), [](const AItem &x, const AItem &y) {
            return x.val < y.val;
        });

        int m = (int)aitems.size();
        A_vals.resize(m);
        A_nodes.resize(m);
        A_step.resize(m);

        W.clear();
        W.reserve(std::max<size_t>(65536, (size_t)m * m * 2));
        W_map.reset(std::max<size_t>(131072, (size_t)m * m * 2));
        A_map.reset(std::max<size_t>(256, (size_t)m));

        for (int i = 0; i < m; ++i) {
            A_vals[i] = aitems[i].val;
            A_nodes[i] = aitems[i].node;
            A_step[i] = aitems[i].step;
            int wid = (int)W.size();
            WEntry e{};
            e.val = A_vals[i];
            e.cost = 0;
            e.nrec = 0;
            e.a_node = (int16_t)A_nodes[i];
            W.push_back(e);
            bool ins = false;
            W_map.putOrGet(A_vals[i], wid, ins);
            A_map.put(A_vals[i], wid);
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
                e.a_node = -1;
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
            u64 a = A_vals[i];
            int16_t na = (int16_t)A_nodes[i];
            int sa = A_step[i];
            if (a <= LIMIT - a) addP1(a + a, '+', na, na, 0);
            if ((u128)a * (u128)a <= (u128)LIMIT) addP1(a * a, '*', na, na, 0);
            if (a > 0) addP1(1ULL, '/', na, na, 0);

            bool mul_ok = true;
            for (int j = i + 1; j < m; ++j) {
                u64 b = A_vals[j];
                int16_t nb = (int16_t)A_nodes[j];
                int16_t sc = (int16_t)std::min(30000, std::abs(A_step[j] - sa));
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
    }
};

// ---------- Module B: 100% Acyclic Convex Region Extraction ----------
struct ConvexRegion {
    int mode = -1;
    std::vector<uint8_t> in_C;
    std::vector<uint8_t> in_D;
    std::vector<uint8_t> in_A;
    std::vector<int> C_nodes;  // in topological order
    std::vector<int> O_sinks;  // essential outputs of C (size <= 60)
    std::vector<int> node_to_sink; // -1 or index in O_sinks
    int C_size = 0;
};

static bool finalizeConvexRegion(
    const State &S,
    const DagMeta &M,
    std::vector<uint8_t> &in_C,
    bool pure_pm,
    int max_C_size,
    int mode,
    ConvexRegion &R
) {
    int n = (int)S.V.size();
    // Enforce convexity iteratively (always terminates!)
    std::vector<uint8_t> rfrom(n), rto(n);
    for (int iter = 0; iter < n + 4; ++iter) {
        std::fill(rfrom.begin(), rfrom.end(), 0);
        std::fill(rto.begin(), rto.end(), 0);
        for (int u : M.order) {
            if (!S.V[u].alive) continue;
            if (in_C[u]) {
                rfrom[u] = 1;
            } else if (!S.V[u].start) {
                if (rfrom[S.V[u].a] || rfrom[S.V[u].b]) rfrom[u] = 1;
            }
        }
        for (int idx = (int)M.order.size() - 1; idx >= 0; --idx) {
            int u = M.order[idx];
            if (!S.V[u].alive) continue;
            if (in_C[u]) rto[u] = 1;
            if (rto[u] && !S.V[u].start) {
                rto[S.V[u].a] = 1;
                rto[S.V[u].b] = 1;
            }
        }
        // Find any outside bridge node w not in C with rfrom[w] && rto[w]
        int bridge = -1;
        int c_cnt = 0;
        for (int i = 0; i < n; ++i) if (in_C[i]) c_cnt++;
        for (int u : M.order) {
            if (!S.V[u].alive || S.V[u].start || in_C[u]) continue;
            if (rfrom[u] && rto[u]) {
                bool is_pm = (S.V[u].op == '+' || S.V[u].op == '-');
                if ((!pure_pm || is_pm) && c_cnt < max_C_size) {
                    in_C[u] = 1;
                    c_cnt++;
                    bridge = -2; // added, re-check
                } else {
                    bridge = u;
                    break;
                }
            }
        }
        if (bridge == -1) break; // 100% convex!
        if (bridge == -2) continue;

        // Bridge cannot be added (non-+/- in pure_pm mode, or max_C_size reached):
        // Trim either C nodes reachable FROM bridge, or C nodes reaching bridge (whichever removes fewer)
        std::vector<uint8_t> down(n, 0), up(n, 0);
        down[bridge] = 1;
        for (int u : M.order) {
            if (!S.V[u].alive || S.V[u].start) continue;
            if (down[S.V[u].a] || down[S.V[u].b]) down[u] = 1;
        }
        up[bridge] = 1;
        for (int idx = (int)M.order.size() - 1; idx >= 0; --idx) {
            int u = M.order[idx];
            if (!S.V[u].alive || S.V[u].start) continue;
            if (up[u]) { up[S.V[u].a] = 1; up[S.V[u].b] = 1; }
        }
        int cnt_down = 0, cnt_up = 0;
        for (int i = 0; i < n; ++i) {
            if (in_C[i] && down[i]) cnt_down++;
            if (in_C[i] && up[i]) cnt_up++;
        }
        if (cnt_down <= cnt_up) {
            for (int i = 0; i < n; ++i) if (in_C[i] && down[i]) in_C[i] = 0;
        } else {
            for (int i = 0; i < n; ++i) if (in_C[i] && up[i]) in_C[i] = 0;
        }
    }

    // Build C_nodes, O_sinks, D(C), A(C)
    R.mode = mode;
    R.in_C = in_C;
    R.in_D.assign(n, 0);
    R.in_A.assign(n, 0);
    R.C_nodes.clear();
    R.O_sinks.clear();
    R.node_to_sink.assign(n, -1);

    for (int u : M.order) {
        if (S.V[u].alive && in_C[u]) R.C_nodes.push_back(u);
    }
    R.C_size = (int)R.C_nodes.size();
    if (R.C_size < 2) return false;

    // Identify O(C): nodes in C that are targets OR used by an alive node outside C
    std::vector<uint8_t> is_sink(n, 0);
    for (int u : R.C_nodes) if (S.V[u].target) is_sink[u] = 1;
    for (int i = 0; i < n; ++i) {
        if (!S.V[i].alive || S.V[i].start || in_C[i]) continue;
        if (in_C[S.V[i].a]) is_sink[S.V[i].a] = 1;
        if (in_C[S.V[i].b]) is_sink[S.V[i].b] = 1;
    }
    for (int u : R.C_nodes) {
        if (is_sink[u]) {
            R.node_to_sink[u] = (int)R.O_sinks.size();
            R.O_sinks.push_back(u);
        }
    }
    if (R.O_sinks.empty() || R.O_sinks.size() > 60) return false;

    // Compute strict outside descendants D(C) in 1 topo pass
    for (int u : M.order) {
        if (!S.V[u].alive || S.V[u].start) continue;
        int a = S.V[u].a, b = S.V[u].b;
        if (!in_C[u]) {
            if (in_C[a] || R.in_D[a] || in_C[b] || R.in_D[b]) {
                R.in_D[u] = 1;
            }
        } else {
            // Convexity invariant check: no node in C may depend on D(C)!
            if (R.in_D[a] || R.in_D[b]) return false;
        }
    }

    // Available basis A(C) = {v not in C : alive && not in D(C)}
    for (int i = 0; i < n; ++i) {
        if (S.V[i].alive && !in_C[i] && !R.in_D[i]) {
            R.in_A[i] = 1;
        }
    }
    return true;
}

static bool selectConvexRegion(
    const State &S,
    const DagMeta &M,
    const RelationBank &RB,
    int mode,
    int max_lin_nodes,
    ConvexRegion &R
) {
    int n = (int)S.V.size();
    std::vector<uint8_t> in_C(n, 0);

    if (mode == 0) {
        // Mode 0: Global tail {+, -} linear forest C_tail (no downstream * or /)
        std::vector<uint8_t> feeds_nl(n, 0);
        for (int idx = (int)M.order.size() - 1; idx >= 0; --idx) {
            int u = M.order[idx];
            if (!S.V[u].alive || S.V[u].start) continue;
            if (S.V[u].op == '*' || S.V[u].op == '/') feeds_nl[u] = 1;
            if (feeds_nl[u]) {
                feeds_nl[S.V[u].a] = 1;
                feeds_nl[S.V[u].b] = 1;
            }
        }
        int cnt = 0;
        for (int i = 0; i < n; ++i) {
            if (S.V[i].alive && !S.V[i].start && (S.V[i].op == '+' || S.V[i].op == '-') && !feeds_nl[i]) {
                in_C[i] = 1;
                cnt++;
            }
        }
        if (cnt < 2) return false;
        return finalizeConvexRegion(S, M, in_C, true, n, 0, R);
    }

    // Build undirected +/- adjacency list for Modes 1, 2, 3
    std::vector<std::vector<int>> pm_adj(n);
    std::vector<int> pm_nodes;
    pm_nodes.reserve(n);
    for (int i = 0; i < n; ++i) {
        if (!S.V[i].alive || S.V[i].start) continue;
        if (S.V[i].op == '+' || S.V[i].op == '-') {
            pm_nodes.push_back(i);
            int a = S.V[i].a, b = S.V[i].b;
            if (!S.V[a].start && (S.V[a].op == '+' || S.V[a].op == '-')) {
                pm_adj[i].push_back(a);
                pm_adj[a].push_back(i);
            }
            if (b != a && !S.V[b].start && (S.V[b].op == '+' || S.V[b].op == '-')) {
                pm_adj[i].push_back(b);
                pm_adj[b].push_back(i);
            }
        }
    }

    if (mode == 1) {
        // Mode 1: Convex {+, -} connected component between non-linear layers
        if (pm_nodes.empty()) return false;
        std::vector<double> w(pm_nodes.size(), 1.0);
        for (size_t k = 0; k < pm_nodes.size(); ++k) {
            int u = pm_nodes[k];
            double sc = 1.0 + (double)M.pm_chain_len[u] * 1.5 + (double)pm_adj[u].size() * 0.8;
            if (M.has_cancel_hint[u]) sc *= 4.0;
            if (S.V[u].target) sc *= 1.5;
            w[k] = sc;
        }
        std::discrete_distribution<size_t> dist(w.begin(), w.end());
        int seed = pm_nodes[dist(rng)];
        int target_sz = std::min<int>(max_lin_nodes, 8 + (int)(rng() % std::max(1, max_lin_nodes - 7)));

        std::vector<int> frontier = {seed};
        in_C[seed] = 1;
        int sz = 1;
        while (!frontier.empty() && sz < target_sz) {
            size_t fi = rng() % frontier.size();
            int u = frontier[fi];
            frontier[fi] = frontier.back();
            frontier.pop_back();
            for (int v : pm_adj[u]) {
                if (!in_C[v] && sz < target_sz) {
                    in_C[v] = 1;
                    sz++;
                    frontier.push_back(v);
                }
            }
        }
        return finalizeConvexRegion(S, M, in_C, true, max_lin_nodes + 12, 1, R);
    }

    if (mode == 2) {
        // Mode 2: Dominator Cone Dom(K) for target cluster K (1..6 targets, INCLUDING targets with downstream users!)
        // + optional attached {+, -} layer
        std::vector<int> rel_tids, all_tids;
        for (int t = 0; t < RB.nt; ++t) {
            if (M.target_node[t] >= 0 && !S.V[M.target_node[t]].start) {
                all_tids.push_back(t);
                if (!RB.rels[t].empty()) rel_tids.push_back(t);
            }
        }
        if (all_tids.empty()) return false;
        bool use_rel_seed = (!rel_tids.empty() && (rng() % 4 != 0));
        int seed_t = use_rel_seed ? rel_tids[rng() % rel_tids.size()] : all_tids[rng() % all_tids.size()];
        int k_sz = 1 + (int)(rng() % std::min<int>(6, (int)all_tids.size()));

        uint64_t K_mask = (1ULL << seed_t);
        std::vector<int> K_list = {seed_t};
        for (int step = 0; step < 12 && (int)K_list.size() < k_sz; ++step) {
            int u = K_list[rng() % K_list.size()];
            if (!RB.adj[u].empty() && (rng() % 5 != 0)) {
                int v = RB.adj[u][rng() % RB.adj[u].size()];
                if (v < 64 && M.target_node[v] >= 0 && !S.V[M.target_node[v]].start && !(K_mask & (1ULL << v))) {
                    K_mask |= (1ULL << v);
                    K_list.push_back(v);
                }
            } else {
                const auto &pool = use_rel_seed ? rel_tids : all_tids;
                int v = pool[rng() % pool.size()];
                if (v < 64 && !(K_mask & (1ULL << v))) {
                    K_mask |= (1ULL << v);
                    K_list.push_back(v);
                }
            }
        }

        // Build exact Dominator Cone Dom(K):
        // 1) Put all target nodes of K into C (even if they have downstream users!)
        // 2) Also include Excl(K)
        // 3) Iteratively pull in any non-start, non-target ancestor whose ALL users are in C!
        std::vector<std::vector<int>> usersOf(n);
        for (int i = 0; i < n; ++i) {
            if (S.V[i].alive && !S.V[i].start) {
                usersOf[S.V[i].a].push_back(i);
                if (S.V[i].b != S.V[i].a) usersOf[S.V[i].b].push_back(i);
            }
        }

        std::vector<int> frontier;
        int sz = 0;
        for (int t : K_list) {
            int nd = M.target_node[t];
            if (nd >= 0 && !S.V[nd].start && !in_C[nd]) {
                in_C[nd] = 1; sz++; frontier.push_back(nd);
            }
        }
        for (int i = 0; i < n; ++i) {
            if (!S.V[i].alive || S.V[i].start || in_C[i]) continue;
            uint64_t tm = M.tmask[i];
            if (tm != 0 && (tm & ~K_mask) == 0) {
                in_C[i] = 1; sz++; frontier.push_back(i);
            }
        }
        // Pull in dominated ancestors (all users inside C)
        bool dom_changed = true;
        while (dom_changed && sz < max_lin_nodes + 16) {
            dom_changed = false;
            for (int idx = (int)M.order.size() - 1; idx >= 0; --idx) {
                int u = M.order[idx];
                if (!in_C[u] || S.V[u].start) continue;
                int ps[2] = {S.V[u].a, S.V[u].b};
                for (int p : ps) {
                    if (in_C[p] || S.V[p].start || S.V[p].target || usersOf[p].empty()) continue;
                    bool all_in = true;
                    for (int usr : usersOf[p]) if (!in_C[usr]) { all_in = false; break; }
                    if (all_in) {
                        in_C[p] = 1; sz++; frontier.push_back(p);
                        dom_changed = true;
                    }
                }
            }
        }
        if (sz == 0) return false;

        // 50% of time also pull in attached {+, -} parent nodes flowing into C (up to max_lin_nodes/2 added);
        // 50% keep Dom(K) tight so A(C) stays maximally rich!
        int max_total = std::min(n - S.ns, sz + std::max(8, max_lin_nodes / 2));
        if (rng() % 2 == 0) {
            std::vector<int> q = frontier;
            while (!q.empty() && sz < max_total) {
                size_t qi = rng() % q.size();
                int u = q[qi];
                q[qi] = q.back();
                q.pop_back();
                int parents[2] = {S.V[u].a, S.V[u].b};
                for (int p : parents) {
                    if (!in_C[p] && !S.V[p].start && (S.V[p].op == '+' || S.V[p].op == '-') && sz < max_total) {
                        in_C[p] = 1;
                        sz++;
                        q.push_back(p);
                    }
                }
            }
        }
        return finalizeConvexRegion(S, M, in_C, false, max_total + 10, 2, R);
    }

    // Mode 3: High-lifetime register pressure {+, -} span compression (life[a] >= 25)
    std::vector<int> hot_seeds;
    std::vector<double> hw;
    for (int u : pm_nodes) {
        int ml = std::max(M.life[S.V[u].a], M.life[S.V[u].b]);
        if (ml >= 20) {
            hot_seeds.push_back(u);
            hw.push_back((double)(ml - 15) * (ml >= 25 ? 2.5 : 1.0));
        }
    }
    if (hot_seeds.empty()) return selectConvexRegion(S, M, RB, 1, max_lin_nodes, R);
    std::discrete_distribution<size_t> hdist(hw.begin(), hw.end());
    int seed = hot_seeds[hdist(rng)];
    int target_sz = std::min<int>(max_lin_nodes, 8 + (int)(rng() % std::max(1, max_lin_nodes - 7)));

    std::vector<int> frontier = {seed};
    in_C[seed] = 1;
    int sz = 1;
    while (!frontier.empty() && sz < target_sz) {
        size_t fi = rng() % frontier.size();
        int u = frontier[fi];
        frontier[fi] = frontier.back();
        frontier.pop_back();
        for (int v : pm_adj[u]) {
            if (!in_C[v] && sz < target_sz) {
                in_C[v] = 1;
                sz++;
                frontier.push_back(v);
            }
        }
    }
    return finalizeConvexRegion(S, M, in_C, true, max_lin_nodes + 12, 3, R);
}

// ---------- Module C: Symbolic Linear Unfolding + RelationBank Arborescence + Hcub CSE ----------

// Sparse linear vector over integer atom IDs
struct LinTerm {
    int atom;
    int64_t coef;
};

using LinVec = std::vector<LinTerm>;

static void normalizeVec(LinVec &v) {
    if (v.size() <= 1) {
        if (v.size() == 1 && v[0].coef == 0) v.clear();
        return;
    }
    std::sort(v.begin(), v.end(), [](const LinTerm &a, const LinTerm &b) { return a.atom < b.atom; });
    size_t w = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i].coef == 0) continue;
        if (w > 0 && v[w - 1].atom == v[i].atom) {
            v[w - 1].coef += v[i].coef;
            if (v[w - 1].coef == 0) w--;
        } else {
            v[w++] = v[i];
        }
    }
    v.resize(w);
}

static inline int64_t vecL1(const LinVec &v) {
    int64_t s = 0;
    for (const auto &t : v) s += std::abs(t.coef);
    return s;
}

static LinVec combineVec(const LinVec &a, const LinVec &b, int64_t scale_b) {
    LinVec out;
    out.reserve(a.size() + b.size());
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i].atom < b[j].atom) {
            out.push_back(a[i++]);
        } else if (b[j].atom < a[i].atom) {
            int64_t c = b[j++].coef * scale_b;
            if (c != 0) out.push_back({b[j - 1].atom, c});
        } else {
            int64_t c = a[i].coef + b[j].coef * scale_b;
            if (c != 0) out.push_back({a[i].atom, c});
            ++i; ++j;
        }
    }
    while (i < a.size()) out.push_back(a[i++]);
    while (j < b.size()) {
        int64_t c = b[j].coef * scale_b;
        if (c != 0) out.push_back({b[j].atom, c});
        ++j;
    }
    return out;
}

// Residual decomposition over A and P1(A)
struct ResDecomp {
    bool ok = false;
    int cost = 99;
    // Represented as linear terms: A nodes (state_node) and/or P1(A) wids
    struct Item {
        bool is_p1;
        int id; // state_node if !is_p1, wid in WS.W if is_p1
        int8_t sgn;
    };
    std::vector<Item> items;
    // Optional direct 1-op or 2-op mul/div from W (for exact r = w * a or w / a)
    bool is_extra_op = false;
    char extra_op = 0;
    bool extra_a_p1 = false;
    int extra_a_id = -1; // wid if p1, state_node if A
    int extra_b_node = -1; // state_node in A
};

static ResDecomp decomposeResidual(
    const Workspace &WS,
    u64 r,
    bool allow_ww_sub,
    int &ww_sub_budget
) {
    ResDecomp best;
    if (r == 0) {
        best.ok = true;
        best.cost = 0;
        return best;
    }

    // 0 ops: r in A
    int wid_a = WS.A_map.get(r);
    if (wid_a >= 0) {
        best.ok = true;
        best.cost = 0;
        best.items.push_back({false, (int)WS.W[wid_a].a_node, +1});
        return best;
    }

    // Helper: push a W entry into items, expanding +/- P1(A) into linear A terms!
    auto appendW = [&](std::vector<ResDecomp::Item> &items, int wid, int8_t sgn) {
        const WEntry &e = WS.W[wid];
        if (e.cost == 0) {
            items.push_back({false, (int)e.a_node, sgn});
            return;
        }
        // Check if P1 entry has a +/- recipe (prefer expanding so Hcub can share/cancel!)
        for (int k = 0; k < e.nrec; ++k) {
            if (e.rec[k].op == '+') {
                items.push_back({false, (int)e.rec[k].a, sgn});
                items.push_back({false, (int)e.rec[k].b, sgn});
                return;
            }
            if (e.rec[k].op == '-') {
                items.push_back({false, (int)e.rec[k].a, sgn});
                items.push_back({false, (int)e.rec[k].b, (int8_t)(-sgn)});
                return;
            }
        }
        items.push_back({true, wid, sgn});
    };

    // 1 op: r in P1(A)
    int wid_p1 = WS.W_map.get(r);
    if (wid_p1 >= 0 && WS.W[wid_p1].cost == 1) {
        best.ok = true;
        best.cost = 1;
        appendW(best.items, wid_p1, +1);
        return best;
    }

    // 2 ops: A +- P1(A), P1(A) - A, or P1(A) */ A
    int m = (int)WS.A_vals.size();
    for (int i = 0; i < m; ++i) {
        u64 a = WS.A_vals[i];
        int na = WS.A_nodes[i];
        if (a < r) {
            int w = WS.W_map.get(r - a);
            if (w >= 0) {
                best.ok = true; best.cost = 2; best.items.clear();
                best.items.push_back({false, na, +1});
                appendW(best.items, w, +1);
                return best;
            }
        } else if (a > r) {
            int w = WS.W_map.get(a - r);
            if (w >= 0) {
                best.ok = true; best.cost = 2; best.items.clear();
                best.items.push_back({false, na, +1});
                appendW(best.items, w, -1);
                return best;
            }
        }
        if (r <= LIMIT - a) {
            int w = WS.W_map.get(r + a);
            if (w >= 0) {
                best.ok = true; best.cost = 2; best.items.clear();
                appendW(best.items, w, +1);
                best.items.push_back({false, na, -1});
                return best;
            }
        }
        if (a >= 2 && r % a == 0) {
            int w = WS.W_map.get(r / a);
            if (w >= 0) {
                best.ok = true; best.cost = 2; best.is_extra_op = true;
                best.extra_op = '*';
                best.extra_a_p1 = (WS.W[w].cost == 1);
                best.extra_a_id = best.extra_a_p1 ? w : (int)WS.W[w].a_node;
                best.extra_b_node = na;
                return best;
            }
        }
        if (a >= 2 && (u128)r * (u128)a <= (u128)LIMIT) {
            int w = WS.W_map.get(r * a);
            if (w >= 0) {
                best.ok = true; best.cost = 2; best.is_extra_op = true;
                best.extra_op = '/';
                best.extra_a_p1 = (WS.W[w].cost == 1);
                best.extra_a_id = best.extra_a_p1 ? w : (int)WS.W[w].a_node;
                best.extra_b_node = na;
                return best;
            }
        }
    }

    // 3 ops: W + W = r (2-pointer on prefix val <= r — very fast!)
    {
        auto it_hi = std::upper_bound(WS.W_sorted.begin(), WS.W_sorted.end(), r,
                                      [](u64 v, const WVal &w) { return v < w.val; });
        int hi = (int)(it_hi - WS.W_sorted.begin()) - 1;
        int lo = 0;
        while (lo <= hi) {
            u64 s = WS.W_sorted[lo].val + WS.W_sorted[hi].val;
            if (s == r) {
                int w1 = WS.W_sorted[lo].wid(), w2 = WS.W_sorted[hi].wid();
                best.ok = true; best.cost = 1 + WS.W[w1].cost + WS.W[w2].cost;
                best.items.clear();
                appendW(best.items, w1, +1);
                appendW(best.items, w2, +1);
                return best;
            }
            if (s < r) ++lo;
            else --hi;
        }
    }

    // 3 ops: W - W = r (2-pointer on W_sorted, budgeted)
    if (allow_ww_sub && ww_sub_budget > 0) {
        ww_sub_budget--;
        int Wsz = (int)WS.W_sorted.size();
        int i = 0, j = 1;
        while (j < Wsz) {
            if (i == j) { ++j; continue; }
            u64 diff = WS.W_sorted[j].val - WS.W_sorted[i].val;
            if (diff == r) {
                int w1 = WS.W_sorted[j].wid(), w2 = WS.W_sorted[i].wid();
                int c = 1 + WS.W[w1].cost + WS.W[w2].cost;
                if (!best.ok || c < best.cost) {
                    best.ok = true; best.cost = c;
                    best.items.clear();
                    appendW(best.items, w1, +1);
                    appendW(best.items, w2, -1);
                    if (c <= 2) return best;
                }
                ++i; ++j;
                continue;
            }
            if (diff < r) ++j;
            else ++i;
        }
    }

    return best;
}

// Atom table for a single multi-output synthesis problem
enum AtomKind : uint8_t {
    AK_BASE = 0,     // state_node in A(C)
    AK_P1 = 1,       // wid in WS.W (cost 1)
    AK_EXTRA = 2,    // 1-op mul/div from W_node and A_node (for residual r = w*a or w/a)
    AK_SINK = 3,     // sink index in O(C)
    AK_MUL_BASE = 4, // q_wid (in W) * base_node (in A) -> 1 mult op
    AK_MUL_SINK = 5  // q_wid (in W) * sink_idx (in O) -> 1 mult op after sink_idx finishes
};

struct AtomDesc {
    AtomKind kind;
    int id1; // state_node (BASE) / wid (P1, MUL_*) / sink_idx (SINK) / extra_a_id (EXTRA)
    int id2; // base_node or sink_idx (MUL_*) / extra_b_node (EXTRA)
    char op; // for EXTRA
    bool flag; // extra_a_p1 for EXTRA
    u64 val;
    int step_hint;
};

struct SinkRecipe {
    bool is_orig_cone = false; // fallback for Mode 2 non-linear sink
    uint64_t dep_mask = 0;     // bitmask of sink indices in O(C) this recipe depends on
    LinVec vec;                // sparse linear vector over AtomDesc indices
    std::vector<int> aux_atoms; // P1 / EXTRA / MUL_* atoms referenced (for shared-cost estimation)
    int est_cost = 0;
    bool is_rel = false;
};

struct SynthOp {
    char op;
    int a; // index in local pool (0..base_cnt-1 are A(C) nodes; >= base_cnt are newly synthesized ops)
    int b;
    u64 val;
    int step_hint;
};

struct SynthOutput {
    bool ok = false;
    int new_ops_cnt = 0;
    std::vector<int> base_state_nodes; // pool_idx -> state_node in S.V (for 0..base_cnt-1)
    std::vector<SynthOp> ops;          // pool_idx = base_cnt + k
    std::vector<int> sink_pool_idx;    // sink_idx -> pool_idx
};

struct SynthStats {
    long total_calls = 0;
    long cancel_hits = 0;
    long rel_used = 0;
    long hcub_cse_ops = 0;
};

// Build and execute Hcub multi-output signed-pair CSE for one chosen recipe assignment
// hcub_mode: 0 = prefer orig_C_vals on tie, 1 = pure Hcub lookahead, 2 = randomized tie-break
static bool compressLinearSystem(
    const State &S,
    const DagMeta &M,
    const ConvexRegion &R,
    const Workspace &WS,
    const std::unordered_set<u64> &orig_C_vals,
    const std::vector<AtomDesc> &atoms,
    const std::vector<int> &chosen_rec_idx,
    const std::vector<std::vector<SinkRecipe>> &all_recipes,
    const std::vector<int> &sink_order,
    int op_limit,
    int hcub_mode,
    SynthOutput &out,
    SynthStats &sstat
) {
    int n = (int)S.V.size();
    int nsinks = (int)R.O_sinks.size();
    int natoms = (int)atoms.size();

    out.ok = false;
    out.base_state_nodes.clear();
    out.ops.clear();
    out.sink_pool_idx.assign(nsinks, -1);

    // Map state_node in A(C) -> pool_idx
    std::vector<int> state_to_pool(n, -1);
    std::vector<u64> pool_val;
    std::vector<int> pool_step;
    std::unordered_map<u64, int> val_to_pool;
    val_to_pool.reserve(512);

    for (int i = 0; i < n; ++i) {
        if (R.in_A[i]) {
            int pid = (int)out.base_state_nodes.size();
            out.base_state_nodes.push_back(i);
            state_to_pool[i] = pid;
            pool_val.push_back(S.V[i].v);
            pool_step.push_back(M.def_step[i]);
            val_to_pool[S.V[i].v] = pid;
        }
    }
    int base_cnt = (int)out.base_state_nodes.size();

    auto emitOp = [&](char op, int pa, int pb, u64 expected_val) -> int {
        u64 v = 0;
        if (!apply(op, pool_val[pa], pool_val[pb], v)) return -1;
        if (expected_val != 0 && v != expected_val) return -1;
        auto it = val_to_pool.find(v);
        if (it != val_to_pool.end()) return it->second;
        int pid = base_cnt + (int)out.ops.size();
        int sh = std::max(pool_step[pa], pool_step[pb]);
        out.ops.push_back({op, pa, pb, v, sh});
        pool_val.push_back(v);
        pool_step.push_back(sh);
        val_to_pool[v] = pid;
        return pid;
    };

    auto materializeP1 = [&](int wid) -> int {
        const WEntry &e = WS.W[wid];
        auto it = val_to_pool.find(e.val);
        if (it != val_to_pool.end()) return it->second;
        if (e.cost == 0) return state_to_pool[e.a_node];
        // Pick recipe with smallest score (closest orig_step!)
        int best_r = 0;
        for (int k = 1; k < e.nrec; ++k) {
            if (e.rec[k].score < e.rec[best_r].score) best_r = k;
        }
        int pa = state_to_pool[e.rec[best_r].a];
        int pb = state_to_pool[e.rec[best_r].b];
        if (pa < 0 || pb < 0) return -1;
        return emitOp(e.rec[best_r].op, pa, pb, e.val);
    };

    // 1. Emit ORIG_CONE recipes first (only occurs in Mode 2 for non-linear sinks)
    std::vector<uint8_t> sink_done(nsinks, 0);
    std::vector<int> c_node_to_pool(n, -1);
    for (int s : sink_order) {
        const SinkRecipe &rec = all_recipes[s][chosen_rec_idx[s]];
        if (!rec.is_orig_cone) continue;
        // Collect minimal cone inside C for O_sinks[s]
        std::vector<uint8_t> need(n, 0);
        std::vector<int> stk = {R.O_sinks[s]};
        need[R.O_sinks[s]] = 1;
        while (!stk.empty()) {
            int u = stk.back(); stk.pop_back();
            int a = S.V[u].a, b = S.V[u].b;
            if (R.in_C[a] && !need[a]) { need[a] = 1; stk.push_back(a); }
            if (R.in_C[b] && !need[b]) { need[b] = 1; stk.push_back(b); }
        }
        for (int u : R.C_nodes) {
            if (!need[u]) continue;
            if (c_node_to_pool[u] >= 0) continue;
            auto it = val_to_pool.find(S.V[u].v);
            if (it != val_to_pool.end()) { c_node_to_pool[u] = it->second; continue; }
            int pa = R.in_A[S.V[u].a] ? state_to_pool[S.V[u].a] : c_node_to_pool[S.V[u].a];
            int pb = R.in_A[S.V[u].b] ? state_to_pool[S.V[u].b] : c_node_to_pool[S.V[u].b];
            if (pa < 0 || pb < 0) return false;
            int pid = emitOp(S.V[u].op, pa, pb, S.V[u].v);
            if (pid < 0) return false;
            c_node_to_pool[u] = pid;
        }
        out.sink_pool_idx[s] = c_node_to_pool[R.O_sinks[s]];
        sink_done[s] = 1;
        if ((int)out.ops.size() > op_limit) return false;
    }

    // 2. Bind atom -> pool_idx for all BASE, used P1, used EXTRA, used MUL_BASE, and already-done SINK/MUL_SINK
    std::vector<int> atom_to_pool(natoms, -1);
    std::vector<uint8_t> atom_used(natoms, 0);
    for (int s = 0; s < nsinks; ++s) {
        if (sink_done[s]) continue;
        const SinkRecipe &rec = all_recipes[s][chosen_rec_idx[s]];
        for (const auto &tm : rec.vec) atom_used[tm.atom] = 1;
    }

    for (int a = 0; a < natoms; ++a) {
        const AtomDesc &ad = atoms[a];
        if (ad.kind == AK_BASE) {
            atom_to_pool[a] = state_to_pool[ad.id1];
        } else if (ad.kind == AK_SINK) {
            if (sink_done[ad.id1]) atom_to_pool[a] = out.sink_pool_idx[ad.id1];
        } else if (atom_used[a]) {
            if (ad.kind == AK_P1) {
                int pid = materializeP1(ad.id1);
                if (pid < 0) return false;
                atom_to_pool[a] = pid;
            } else if (ad.kind == AK_EXTRA) {
                int pa = ad.flag ? materializeP1(ad.id1) : state_to_pool[ad.id1];
                int pb = state_to_pool[ad.id2];
                if (pa < 0 || pb < 0) return false;
                int pid = emitOp(ad.op, pa, pb, ad.val);
                if (pid < 0) return false;
                atom_to_pool[a] = pid;
            } else if (ad.kind == AK_MUL_BASE) {
                int pq = materializeP1(ad.id1);
                int pb = state_to_pool[ad.id2];
                if (pq < 0 || pb < 0) return false;
                int pid = emitOp('*', pq, pb, ad.val);
                if (pid < 0) return false;
                atom_to_pool[a] = pid;
            }
        }
    }
    if ((int)out.ops.size() > op_limit) return false;

    // Track deferred MUL_SINK atoms per sink
    std::vector<std::vector<int>> sink_mul_atoms(nsinks);
    std::vector<int> sink_atom_id(nsinks, -1);
    for (int a = 0; a < natoms; ++a) {
        if (atoms[a].kind == AK_SINK) sink_atom_id[atoms[a].id1] = a;
        else if (atoms[a].kind == AK_MUL_SINK && atom_used[a]) {
            sink_mul_atoms[atoms[a].id2].push_back(a);
        }
    }

    // Materialize MUL_SINK for already-done sinks
    auto onSinkFinished = [&](int s, int pid) -> bool {
        out.sink_pool_idx[s] = pid;
        sink_done[s] = 1;
        if (sink_atom_id[s] >= 0) atom_to_pool[sink_atom_id[s]] = pid;
        for (int ma : sink_mul_atoms[s]) {
            if (atom_to_pool[ma] >= 0) continue;
            int pq = materializeP1(atoms[ma].id1);
            if (pq < 0) return false;
            int mpid = emitOp('*', pq, pid, atoms[ma].val);
            if (mpid < 0) return false;
            atom_to_pool[ma] = mpid;
        }
        return true;
    };
    for (int s = 0; s < nsinks; ++s) {
        if (sink_done[s]) {
            if (!onSinkFinished(s, out.sink_pool_idx[s])) return false;
        }
    }

    // Build active linear vectors using unified IDs:
    //   id >= 0 : materialized pool_idx
    //   id < 0  : deferred atom_id encoded as -(atom_id + 1)
    std::vector<LinVec> vecs(nsinks);
    std::vector<uint64_t> dep(nsinks, 0ULL);
    for (int s = 0; s < nsinks; ++s) {
        if (sink_done[s]) continue;
        const SinkRecipe &rec = all_recipes[s][chosen_rec_idx[s]];
        dep[s] = rec.dep_mask;
        for (const auto &tm : rec.vec) {
            int p = atom_to_pool[tm.atom];
            int id = (p >= 0) ? p : -(tm.atom + 1);
            vecs[s].push_back({id, tm.coef});
        }
        normalizeVec(vecs[s]);
    }

    // Compute transitive dep closure for cycle-safe Sub-Sink Subsumption
    for (int k = 0; k < nsinks; ++k) {
        for (int i = 0; i < nsinks; ++i) {
            if (dep[i] & (1ULL << k)) dep[i] |= dep[k];
        }
    }

    // Pre-Hcub STRICT Subset Sub-Sink Subsumption:
    // Only subsume vec[s] into vec[j] when EVERY term of vec[s] is absorbed (zero paid-twice terms!),
    // i.e. ||vec[j] -+ vec[s]||_1 <= ||vec[j]||_1 - ||vec[s]||_1.
    for (int iter = 0; iter < 3; ++iter) {
        bool changed = false;
        for (int s : sink_order) {
            if (sink_done[s] || vecs[s].size() < 2) continue;
            int s_aid = sink_atom_id[s];
            if (s_aid < 0) continue;
            int s_ref = -(s_aid + 1);
            int64_t s_l1 = vecL1(vecs[s]);
            for (int j = 0; j < nsinks; ++j) {
                if (j == s || sink_done[j] || vecs[j].size() < 2) continue;
                if (dep[s] & (1ULL << j)) continue; // would create cycle!
                int64_t cur_l1 = vecL1(vecs[j]);
                if (cur_l1 < s_l1) continue;
                LinVec diff_m = combineVec(vecs[j], vecs[s], -1);
                int64_t rem_m = vecL1(diff_m);
                LinVec diff_p = combineVec(vecs[j], vecs[s], +1);
                int64_t rem_p = vecL1(diff_p);
                if (rem_m <= cur_l1 - s_l1 && rem_m <= rem_p) {
                    diff_m.push_back({s_ref, +1});
                    normalizeVec(diff_m);
                    vecs[j].swap(diff_m);
                    dep[j] |= (1ULL << s) | dep[s];
                    for (int u = 0; u < nsinks; ++u) if (dep[u] & (1ULL << j)) dep[u] |= dep[j];
                    changed = true;
                } else if (rem_p <= cur_l1 - s_l1) {
                    diff_p.push_back({s_ref, -1});
                    normalizeVec(diff_p);
                    vecs[j].swap(diff_p);
                    dep[j] |= (1ULL << s) | dep[s];
                    for (int u = 0; u < nsinks; ++u) if (dep[u] & (1ULL << j)) dep[u] |= dep[j];
                    changed = true;
                }
            }
        }
        if (!changed) break;
    }

    auto resolveDeferred = [&]() {
        for (int s = 0; s < nsinks; ++s) {
            if (sink_done[s]) continue;
            bool touched = false;
            for (auto &tm : vecs[s]) {
                if (tm.atom < 0) {
                    int aid = -(tm.atom + 1);
                    if (atom_to_pool[aid] >= 0) {
                        tm.atom = atom_to_pool[aid];
                        touched = true;
                    }
                }
            }
            if (touched) normalizeVec(vecs[s]);
        }
    };

    // Substitute ALL signed pairs in all active vectors whose value equals wval -> w_pool!
    auto substituteByValAll = [&](u64 wval, int w_pool) {
        for (int s = 0; s < nsinks; ++s) {
            if (sink_done[s]) continue;
            auto &vec = vecs[s];
            bool changed = true;
            while (changed) {
                changed = false;
                int ksz = (int)vec.size();
                for (int i = 0; i < ksz && !changed; ++i) {
                    int u = vec[i].atom;
                    if (u < 0) continue;
                    int64_t cu = vec[i].coef;
                    u64 vu = pool_val[u];
                    if (std::abs(cu) >= 2 && vu <= LIMIT - vu && vu + vu == wval) {
                        int64_t q = cu / 2;
                        vec[i].coef -= 2 * q;
                        vec.push_back({w_pool, q});
                        normalizeVec(vec);
                        changed = true;
                        break;
                    }
                    for (int j = i + 1; j < ksz; ++j) {
                        int v = vec[j].atom;
                        if (v < 0) continue;
                        int64_t cv = vec[j].coef;
                        u64 vv = pool_val[v];
                        if ((cu > 0 && cv > 0) || (cu < 0 && cv < 0)) {
                            if (vu <= LIMIT - vv && vu + vv == wval) {
                                int64_t k = (cu > 0) ? std::min(cu, cv) : -std::min(-cu, -cv);
                                vec[i].coef -= k;
                                vec[j].coef -= k;
                                vec.push_back({w_pool, k});
                                normalizeVec(vec);
                                changed = true;
                                break;
                            }
                        } else {
                            if (vu > vv && vu - vv == wval) {
                                int64_t k = (cu > 0) ? std::min(cu, -cv) : -std::min(-cu, cv);
                                vec[i].coef -= k;
                                vec[j].coef += k;
                                vec.push_back({w_pool, k});
                                normalizeVec(vec);
                                changed = true;
                                break;
                            } else if (vv > vu && vv - vu == wval) {
                                int64_t k = (cv > 0) ? std::min(cv, -cu) : -std::min(-cv, cu);
                                vec[j].coef -= k;
                                vec[i].coef += k;
                                vec.push_back({w_pool, k});
                                normalizeVec(vec);
                                changed = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
    };

    // Unfinished sink target values map for direct-hit scoring
    std::unordered_set<u64> pending_sink_vals;

    // 3. Main Hcub Multi-Output Signed-Pair CSE Loop
    while (true) {
        if ((int)out.ops.size() > op_limit) return false;
        resolveDeferred();

        // 3a. Complete any sink whose vector is single +1*p OR whose value already exists in val_to_pool
        bool any_finished = true;
        while (any_finished) {
            any_finished = false;
            for (int s = 0; s < nsinks; ++s) {
                if (sink_done[s]) continue;
                u64 target_v = S.V[R.O_sinks[s]].v;
                auto it = val_to_pool.find(target_v);
                if (it != val_to_pool.end()) {
                    if (!onSinkFinished(s, it->second)) return false;
                    any_finished = true;
                    continue;
                }
                if (vecs[s].size() == 1 && vecs[s][0].coef == 1 && vecs[s][0].atom >= 0) {
                    int pid = vecs[s][0].atom;
                    if (pool_val[pid] != target_v) return false;
                    if (!onSinkFinished(s, pid)) return false;
                    any_finished = true;
                }
            }
            if (any_finished) resolveDeferred();
        }

        // Check if all sinks finished
        int unfinished = 0;
        pending_sink_vals.clear();
        for (int s = 0; s < nsinks; ++s) {
            if (!sink_done[s]) {
                unfinished++;
                pending_sink_vals.insert(S.V[R.O_sinks[s]].v);
            }
        }
        if (unfinished == 0) break;

        // 3b. Free dictionary substitution (0 ops!) & best signed pair search
        struct PairStat {
            int u = -1, v = -1;
            char op = '+';
            int64_t freq = 0;
            int step_dist = 100000;
            bool is_free = false;
            int free_pool = -1;
        };
        std::unordered_map<u64, PairStat> cand_map;
        cand_map.reserve(256);

        auto recordPair = [&](int u, int v, char op, u64 wval, int64_t gain) {
            auto itf = val_to_pool.find(wval);
            int fpool = (itf != val_to_pool.end()) ? itf->second : -1;
            int sdist = std::abs(pool_step[u] - pool_step[v]);
            auto &ps = cand_map[wval];
            if (ps.u < 0 || sdist < ps.step_dist) {
                ps.u = u; ps.v = v; ps.op = op; ps.step_dist = sdist;
                ps.is_free = (fpool >= 0);
                ps.free_pool = fpool;
            }
            ps.freq += gain;
        };

        for (int s = 0; s < nsinks; ++s) {
            if (sink_done[s]) continue;
            const auto &vec = vecs[s];
            int ksz = (int)vec.size();
            for (int i = 0; i < ksz; ++i) {
                int u = vec[i].atom;
                if (u < 0) continue;
                int64_t cu = vec[i].coef;
                u64 vu = pool_val[u];
                // Doubling pair (u, u, '+')
                if (std::abs(cu) >= 2 && vu <= LIMIT - vu) {
                    recordPair(u, u, '+', vu + vu, std::abs(cu) / 2);
                }
                for (int j = i + 1; j < ksz; ++j) {
                    int v = vec[j].atom;
                    if (v < 0) continue;
                    int64_t cv = vec[j].coef;
                    u64 vv = pool_val[v];
                    int64_t g = std::min(std::abs(cu), std::abs(cv));
                    if ((cu > 0 && cv > 0) || (cu < 0 && cv < 0)) {
                        if (vu <= LIMIT - vv) {
                            recordPair(u, v, '+', vu + vv, g);
                        }
                    } else {
                        if (vu > vv) recordPair(u, v, '-', vu - vv, g);
                        else if (vv > vu) recordPair(v, u, '-', vv - vu, g);
                    }
                }
            }
        }

        // Apply best FREE substitution first (cost 0!)
        u64 best_free_w = 0;
        PairStat best_free;
        for (const auto &kv : cand_map) {
            if (kv.second.is_free && kv.second.freq > best_free.freq) {
                best_free = kv.second;
                best_free_w = kv.first;
            }
        }
        if (best_free.freq > 0) {
            substituteByValAll(best_free_w, best_free.free_pool);
            continue;
        }

        // Find best non-free pair (freq >= 2, or freq == 1 hitting a pending sink directly!)
        struct RankedPair {
            u64 wval;
            PairStat ps;
            bool hit_sink;
            bool in_orig_c;
            bool in_p1;
            int lookahead;
            int64_t eff_freq;
        };
        int64_t max_eff = 0;
        for (const auto &kv : cand_map) {
            if (kv.second.is_free) continue;
            int64_t ef = kv.second.freq;
            if (hcub_mode == 3 && ef >= 2 && orig_C_vals.count(kv.first)) ef += 2;
            if (ef > max_eff) max_eff = ef;
        }

        RankedPair chosen;
        bool has_chosen = false;
        if (max_eff >= 2) {
            std::vector<RankedPair> top;
            int64_t freq_floor = (hcub_mode == 2 && max_eff >= 3) ? (max_eff - 1) : max_eff;
            for (const auto &kv : cand_map) {
                if (kv.second.is_free || kv.second.freq < 2) continue;
                bool ioc = (orig_C_vals.count(kv.first) > 0);
                int64_t ef = kv.second.freq + ((hcub_mode == 3 && ioc) ? 2 : 0);
                if (ef < freq_floor) continue;
                bool hs = (pending_sink_vals.count(kv.first) > 0);
                int ww = WS.W_map.get(kv.first);
                bool ip1 = (ww >= 0);
                top.push_back({kv.first, kv.second, hs, ioc, ip1, 0, ef});
            }
            std::sort(top.begin(), top.end(), [&](const RankedPair &a, const RankedPair &b) {
                if (a.eff_freq != b.eff_freq) return a.eff_freq > b.eff_freq;
                if (a.hit_sink != b.hit_sink) return a.hit_sink > b.hit_sink;
                if ((hcub_mode == 0 || hcub_mode == 3) && a.in_orig_c != b.in_orig_c) return a.in_orig_c > b.in_orig_c;
                if (a.in_p1 != b.in_p1) return a.in_p1 > b.in_p1;
                return a.ps.step_dist < b.ps.step_dist;
            });
            if (top.size() > 10) top.resize(10);

            // Hcub 1-step lookahead for top tied candidates (if > 1)
            if (top.size() > 1) {
                for (auto &rp : top) {
                    int la = 0;
                    std::unordered_map<u64, int> la_cnt;
                    for (int s = 0; s < nsinks; ++s) {
                        if (sink_done[s]) continue;
                        const auto &vec = vecs[s];
                        bool has_u = false, has_v = false;
                        int su = 0, sv = 0;
                        for (const auto &tm : vec) {
                            if (tm.atom == rp.ps.u) { has_u = true; su = tm.coef > 0 ? 1 : -1; }
                            if (tm.atom == rp.ps.v) { has_v = true; sv = tm.coef > 0 ? 1 : -1; }
                        }
                        bool matches = (rp.ps.op == '+')
                            ? (rp.ps.u == rp.ps.v ? has_u : (has_u && has_v && su == sv))
                            : (has_u && has_v && su == -sv);
                        if (!matches) continue;
                        int sw = su;
                        for (const auto &tm : vec) {
                            if (tm.atom < 0 || tm.atom == rp.ps.u || tm.atom == rp.ps.v) continue;
                            u64 vt = pool_val[tm.atom];
                            int st = tm.coef > 0 ? 1 : -1;
                            if (st == sw) {
                                if (rp.wval <= LIMIT - vt) {
                                    if (++la_cnt[rp.wval + vt] == 2) la++;
                                }
                            } else {
                                u64 d = (rp.wval > vt) ? (rp.wval - vt) : (vt - rp.wval);
                                if (d > 0 && ++la_cnt[d] == 2) la++;
                            }
                        }
                    }
                    rp.lookahead = la;
                }
                std::sort(top.begin(), top.end(), [&](const RankedPair &a, const RankedPair &b) {
                    if (a.eff_freq != b.eff_freq) return a.eff_freq > b.eff_freq;
                    if (a.hit_sink != b.hit_sink) return a.hit_sink > b.hit_sink;
                    if ((hcub_mode == 0 || hcub_mode == 3) && a.in_orig_c != b.in_orig_c) return a.in_orig_c > b.in_orig_c;
                    if (a.lookahead != b.lookahead) return a.lookahead > b.lookahead;
                    if (a.in_p1 != b.in_p1) return a.in_p1 > b.in_p1;
                    return a.ps.step_dist < b.ps.step_dist;
                });
            }
            if (hcub_mode == 2 && top.size() > 1) {
                int pick = (int)(rng() % std::min<size_t>(top.size(), 4));
                chosen = top[pick];
            } else {
                chosen = top[0];
            }
            has_chosen = true;
        } else {
            // Check if any freq == 1 pair directly hits a pending sink
            for (const auto &kv : cand_map) {
                if (!kv.second.is_free && pending_sink_vals.count(kv.first)) {
                    if (!has_chosen || kv.second.step_dist < chosen.ps.step_dist) {
                        chosen = {kv.first, kv.second, true, false, false, 0, 1};
                        has_chosen = true;
                    }
                }
            }
        }

        if (has_chosen) {
            int w_pool = emitOp(chosen.ps.op, chosen.ps.u, chosen.ps.v, chosen.wval);
            if (w_pool < 0) return false;
            substituteByValAll(chosen.wval, w_pool);
            if (chosen.ps.freq >= 2) sstat.hcub_cse_ops++;
            continue;
        }

        // 3c. Safe Universal Residual Summation ([1, LIMIT] guaranteed!) for one ready unfinished sink
        int pick_s = -1;
        int64_t best_l1 = std::numeric_limits<int64_t>::max();
        for (int s : sink_order) {
            if (sink_done[s]) continue;
            bool all_ready = true;
            for (const auto &tm : vecs[s]) if (tm.atom < 0) { all_ready = false; break; }
            if (!all_ready) continue;
            int64_t l1 = vecL1(vecs[s]);
            if (l1 < best_l1) { best_l1 = l1; pick_s = s; }
        }
        if (pick_s < 0) return false; // should never happen since sink deps are acyclic

        // First double any |coef| >= 2 terms (handles powers of 2 in O(log c)!)
        bool did_double = false;
        for (const auto &tm : vecs[pick_s]) {
            if (std::abs(tm.coef) >= 2 && pool_val[tm.atom] <= LIMIT - pool_val[tm.atom]) {
                int u = tm.atom;
                int w_pool = emitOp('+', u, u, pool_val[u] + pool_val[u]);
                if (w_pool < 0) return false;
                substituteByValAll(pool_val[u] + pool_val[u], w_pool);
                did_double = true;
                break;
            }
        }
        if (did_double) continue;

        // Expand remaining terms of vecs[pick_s] into multisets U+ and V-
        std::vector<int> Uplus, Vminus;
        for (const auto &tm : vecs[pick_s]) {
            int64_t ac = std::abs(tm.coef);
            if (ac > 64) return false; // guard against huge un-doublable coef
            for (int64_t c = 0; c < ac; ++c) {
                if (tm.coef > 0) Uplus.push_back(tm.atom);
                else Vminus.push_back(tm.atom);
            }
        }
        if (Uplus.empty()) return false;

        // Reduce Uplus & Vminus using Universal Safe Theorem (zero overflow/underflow!)
        // Sort by step_hint so local pairs combine first (minimizing register span!)
        auto byStep = [&](int a, int b) { return pool_step[a] < pool_step[b]; };
        std::sort(Uplus.begin(), Uplus.end(), byStep);
        std::sort(Vminus.begin(), Vminus.end(), byStep);

        // Maintain accumulator chain when safe; fall back to |u - v| subtraction whenever needed
        while (Uplus.size() + Vminus.size() > 1) {
            if ((int)out.ops.size() > op_limit) return false;
            // Cancel any equal values in Uplus & Vminus (0 ops)
            bool cancelled = false;
            for (size_t i = 0; i < Uplus.size() && !cancelled; ++i) {
                for (size_t j = 0; j < Vminus.size(); ++j) {
                    if (pool_val[Uplus[i]] == pool_val[Vminus[j]]) {
                        Uplus.erase(Uplus.begin() + i);
                        Vminus.erase(Vminus.begin() + j);
                        cancelled = true;
                        break;
                    }
                }
            }
            if (cancelled) continue;

            if (Vminus.empty()) {
                // sum(Uplus) == V_s <= LIMIT, so ANY pair (u1, u2) has u1 + u2 <= LIMIT!
                // Combine the two earliest-step elements (or chain accumulator)
                int u1 = Uplus[0], u2 = Uplus[1];
                int w = emitOp('+', u1, u2, pool_val[u1] + pool_val[u2]);
                if (w < 0) return false;
                Uplus.erase(Uplus.begin());
                Uplus[0] = w;
                continue;
            }

            // Both Uplus and Vminus are non-empty!
            // Prefer chaining: if there is a pair (u in Uplus, v in Vminus) whose |u-v| is in val_to_pool -> free!
            int best_i = -1, best_j = -1, best_sc = std::numeric_limits<int>::max();
            bool do_add = false;
            // First check free u - v / v - u / u1 + u2 hits in val_to_pool
            for (int i = 0; i < (int)Uplus.size(); ++i) {
                for (int j = 0; j < (int)Vminus.size(); ++j) {
                    u64 vu = pool_val[Uplus[i]], vv = pool_val[Vminus[j]];
                    u64 d = (vu > vv) ? (vu - vv) : (vv - vu);
                    if (val_to_pool.count(d)) { best_i = i; best_j = j; best_sc = -100000; break; }
                }
                if (best_sc == -100000) break;
            }
            if (best_i < 0) {
                // Check valid safe addition u1 + u2 <= LIMIT (prefer earliest step proximity)
                for (int i = 0; i < (int)Uplus.size(); ++i) {
                    for (int j = i + 1; j < (int)Uplus.size(); ++j) {
                        u64 v1 = pool_val[Uplus[i]], v2 = pool_val[Uplus[j]];
                        if (v1 <= LIMIT - v2) {
                            int sc = std::abs(pool_step[Uplus[i]] - pool_step[Uplus[j]]);
                            if (val_to_pool.count(v1 + v2)) sc -= 50000;
                            if (sc < best_sc) { best_sc = sc; best_i = i; best_j = j; do_add = true; }
                        }
                    }
                }
                // Also evaluate (u in Uplus, v in Vminus) subtractions (ALWAYS valid!)
                for (int i = 0; i < (int)Uplus.size(); ++i) {
                    for (int j = 0; j < (int)Vminus.size(); ++j) {
                        int sc = std::abs(pool_step[Uplus[i]] - pool_step[Vminus[j]]);
                        // Slightly prefer u > v (keeps result in Uplus)
                        if (pool_val[Uplus[i]] < pool_val[Vminus[j]]) sc += 4;
                        if (sc < best_sc) { best_sc = sc; best_i = i; best_j = j; do_add = false; }
                    }
                }
            }

            if (do_add) {
                int u1 = Uplus[best_i], u2 = Uplus[best_j];
                int w = emitOp('+', u1, u2, pool_val[u1] + pool_val[u2]);
                if (w < 0) return false;
                Uplus.erase(Uplus.begin() + best_j);
                Uplus[best_i] = w;
            } else {
                int u = Uplus[best_i], v = Vminus[best_j];
                u64 vu = pool_val[u], vv = pool_val[v];
                if (vu > vv) {
                    int w = emitOp('-', u, v, vu - vv);
                    if (w < 0) return false;
                    Uplus[best_i] = w;
                    Vminus.erase(Vminus.begin() + best_j);
                } else {
                    int w = emitOp('-', v, u, vv - vu);
                    if (w < 0) return false;
                    Vminus[best_j] = w;
                    Uplus.erase(Uplus.begin() + best_i);
                }
            }
        }

        if (Uplus.size() != 1 || !Vminus.empty()) return false;
        int final_pid = Uplus[0];
        if (pool_val[final_pid] != S.V[R.O_sinks[pick_s]].v) return false;
        if (!onSinkFinished(pick_s, final_pid)) return false;
    }

    // Final verification of all sinks
    for (int s = 0; s < nsinks; ++s) {
        if (out.sink_pool_idx[s] < 0) return false;
        if (pool_val[out.sink_pool_idx[s]] != S.V[R.O_sinks[s]].v) return false;
    }
    out.new_ops_cnt = (int)out.ops.size();
    out.ok = true;
    return true;
}

// Splice SynthOutput into State S -> cand_S (guaranteed acyclic!)
static bool spliceRegionIntoState(
    const State &S,
    const DagMeta &M,
    const ConvexRegion &R,
    const SynthOutput &SO,
    State &cand_S
) {
    int n = (int)S.V.size();
    cand_S.V.clear();
    cand_S.ns = S.ns;

    std::vector<int> old_to_new(n, -1);
    std::unordered_map<u64, int> val_to_new;
    val_to_new.reserve(n * 2);

    // 1. Copy starts first (must stay at indices 0..S.ns-1!)
    for (int i = 0; i < S.ns; ++i) {
        cand_S.V.push_back(S.V[i]);
        old_to_new[i] = i;
        val_to_new[S.V[i].v] = i;
    }

    // 2. Copy rest of A(C) in topological order (upward-closed!)
    for (int u : M.order) {
        if (!S.V[u].alive || S.V[u].start || !R.in_A[u]) continue;
        int na = old_to_new[S.V[u].a];
        int nb = old_to_new[S.V[u].b];
        if (na < 0 || nb < 0) return false;
        auto it = val_to_new.find(S.V[u].v);
        if (it != val_to_new.end()) {
            old_to_new[u] = it->second;
            cand_S.V[it->second].target |= S.V[u].target;
        } else {
            int nid = (int)cand_S.V.size();
            Val nv = S.V[u];
            nv.a = na; nv.b = nb; nv.alive = true;
            cand_S.V.push_back(nv);
            old_to_new[u] = nid;
            val_to_new[nv.v] = nid;
        }
    }

    // 3. Emit synthesized ops
    int base_cnt = (int)SO.base_state_nodes.size();
    std::vector<int> pool_to_new(base_cnt + SO.ops.size(), -1);
    for (int i = 0; i < base_cnt; ++i) {
        pool_to_new[i] = old_to_new[SO.base_state_nodes[i]];
        if (pool_to_new[i] < 0) return false;
    }
    for (size_t k = 0; k < SO.ops.size(); ++k) {
        const SynthOp &op = SO.ops[k];
        int na = pool_to_new[op.a];
        int nb = pool_to_new[op.b];
        if (na < 0 || nb < 0) return false;
        u64 out_v = 0;
        if (!apply(op.op, cand_S.V[na].v, cand_S.V[nb].v, out_v)) return false;
        if (out_v != op.val) return false;
        auto it = val_to_new.find(out_v);
        if (it != val_to_new.end()) {
            pool_to_new[base_cnt + k] = it->second;
        } else {
            int nid = (int)cand_S.V.size();
            cand_S.V.push_back({out_v, op.op, na, nb, false, (bool)TSET.count(out_v), true});
            pool_to_new[base_cnt + k] = nid;
            val_to_new[out_v] = nid;
        }
    }

    // Map sinks O(C)
    for (size_t s = 0; s < R.O_sinks.size(); ++s) {
        int old_u = R.O_sinks[s];
        int nid = pool_to_new[SO.sink_pool_idx[s]];
        if (nid < 0 || cand_S.V[nid].v != S.V[old_u].v) return false;
        old_to_new[old_u] = nid;
        cand_S.V[nid].target |= S.V[old_u].target;
    }

    // 4. Copy D(C) in topological order
    for (int u : M.order) {
        if (!S.V[u].alive || S.V[u].start || !R.in_D[u]) continue;
        int na = old_to_new[S.V[u].a];
        int nb = old_to_new[S.V[u].b];
        if (na < 0 || nb < 0) return false;
        auto it = val_to_new.find(S.V[u].v);
        if (it != val_to_new.end()) {
            old_to_new[u] = it->second;
            cand_S.V[it->second].target |= S.V[u].target;
        } else {
            int nid = (int)cand_S.V.size();
            Val nv = S.V[u];
            nv.a = na; nv.b = nb; nv.alive = true;
            cand_S.V.push_back(nv);
            old_to_new[u] = nid;
            val_to_new[nv.v] = nid;
        }
    }

    dce(cand_S);
    compact(cand_S);

    // Sanity check: acyclic & all targets present
    std::vector<int> tmp_ord;
    if (!topo(cand_S, tmp_ord)) return false;
    std::unordered_set<u64> have;
    have.reserve(cand_S.V.size() * 2);
    for (const auto &v : cand_S.V) if (v.alive) have.insert(v.v);
    for (u64 t : TARGETS) if (!have.count(t)) return false;
    return true;
}

// Main Module C orchestrator: returns up to 3 best distinct candidate States
static void synthesizeMultiOutput(
    const State &S,
    const DagMeta &M,
    const RelationBank &RB,
    const ConvexRegion &R,
    Workspace &WS,
    int arb_tries,
    std::vector<State> &out_cands,
    SynthStats &sstat
) {
    out_cands.clear();
    sstat.total_calls++;
    int n = (int)S.V.size();
    int nsinks = (int)R.O_sinks.size();

    // 1. Build fast dictionary W = A U P1(A)
    WS.buildDictionary(S, M, R.in_A);

    // Build Atom pool & dedup maps
    std::vector<AtomDesc> atoms;
    atoms.reserve(n + 256);
    std::vector<int> base_atom_of(n, -1);
    for (int i = 0; i < n; ++i) {
        if (R.in_A[i]) {
            base_atom_of[i] = (int)atoms.size();
            atoms.push_back({AK_BASE, i, -1, 0, false, S.V[i].v, M.def_step[i]});
        }
    }
    std::vector<int> sink_atom_of(nsinks, -1);
    for (int s = 0; s < nsinks; ++s) {
        int u = R.O_sinks[s];
        sink_atom_of[s] = (int)atoms.size();
        atoms.push_back({AK_SINK, s, -1, 0, false, S.V[u].v, M.def_step[u]});
    }

    std::unordered_map<int, int> p1_atom_map;
    auto getP1Atom = [&](int wid) -> int {
        if (WS.W[wid].cost == 0) return base_atom_of[WS.W[wid].a_node];
        auto it = p1_atom_map.find(wid);
        if (it != p1_atom_map.end()) return it->second;
        int aid = (int)atoms.size();
        atoms.push_back({AK_P1, wid, -1, 0, false, WS.W[wid].val, 0});
        p1_atom_map[wid] = aid;
        return aid;
    };

    std::unordered_map<uint64_t, int> mul_atom_map;
    auto getMulBaseAtom = [&](int q_wid, int b_node) -> int {
        u128 p128 = (u128)WS.W[q_wid].val * (u128)S.V[b_node].v;
        if (p128 > (u128)LIMIT) return -1;
        u64 p = (u64)p128;
        // If p is already in A or P1(A), use it directly!
        int w_direct = WS.W_map.get(p);
        if (w_direct >= 0) return getP1Atom(w_direct);
        uint64_t key = ((uint64_t)q_wid << 20) | (uint64_t)b_node;
        auto it = mul_atom_map.find(key);
        if (it != mul_atom_map.end()) return it->second;
        int aid = (int)atoms.size();
        atoms.push_back({AK_MUL_BASE, q_wid, b_node, '*', false, p, M.def_step[b_node]});
        mul_atom_map[key] = aid;
        return aid;
    };

    std::unordered_map<uint64_t, int> mul_sink_map;
    auto getMulSinkAtom = [&](int q_wid, int s_idx) -> int {
        u64 sv = S.V[R.O_sinks[s_idx]].v;
        u128 p128 = (u128)WS.W[q_wid].val * (u128)sv;
        if (p128 > (u128)LIMIT) return -1;
        u64 p = (u64)p128;
        uint64_t key = ((uint64_t)q_wid << 10) | (uint64_t)s_idx;
        auto it = mul_sink_map.find(key);
        if (it != mul_sink_map.end()) return it->second;
        int aid = (int)atoms.size();
        atoms.push_back({AK_MUL_SINK, q_wid, s_idx, '*', false, p, M.def_step[R.O_sinks[s_idx]]});
        mul_sink_map[key] = aid;
        return aid;
    };

    auto getExtraAtom = [&](const ResDecomp &rd, u64 rval) -> int {
        int aid = (int)atoms.size();
        atoms.push_back({AK_EXTRA, rd.extra_a_id, rd.extra_b_node, rd.extra_op, rd.extra_a_p1, rval, 0});
        return aid;
    };

    // 2. Symbolic linear unfolding of C over A(C)
    std::vector<uint8_t> lin_ok(n, 0);
    std::vector<LinVec> lin_vec(n);
    std::vector<int> raw_terms(n, 0);
    for (int i = 0; i < n; ++i) {
        if (R.in_A[i]) {
            lin_ok[i] = 1;
            lin_vec[i].push_back({base_atom_of[i], 1});
            raw_terms[i] = 1;
        }
    }
    const int64_t COEF_CAP = (1LL << 36);
    for (int u : R.C_nodes) {
        char op = S.V[u].op;
        if (op != '+' && op != '-') continue;
        int a = S.V[u].a, b = S.V[u].b;
        if (!lin_ok[a] || !lin_ok[b]) continue;
        LinVec v = combineVec(lin_vec[a], lin_vec[b], (op == '+') ? +1 : -1);
        bool overflow = false;
        for (const auto &tm : v) {
            if (std::abs(tm.coef) > COEF_CAP) { overflow = true; break; }
        }
        if (overflow) continue;
        lin_ok[u] = 1;
        lin_vec[u].swap(v);
        raw_terms[u] = raw_terms[a] + raw_terms[b];
        if (vecL1(lin_vec[u]) < raw_terms[u]) sstat.cancel_hits++;
    }

    // Residual decomposition cache for this region
    std::unordered_map<u64, ResDecomp> res_cache;
    int ww_sub_budget = 14;
    auto getRes = [&](u64 r, bool allow_ww) -> const ResDecomp & {
        auto it = res_cache.find(r);
        if (it != res_cache.end()) return it->second;
        ResDecomp rd = decomposeResidual(WS, r, allow_ww, ww_sub_budget);
        return res_cache.emplace(r, std::move(rd)).first->second;
    };

    auto appendResToVec = [&](LinVec &vec, std::vector<int> &aux, const ResDecomp &rd, int8_t outer_sgn, u64 rval) -> bool {
        if (!rd.ok) return false;
        if (rval == 0) return true;
        if (rd.is_extra_op) {
            int aid = getExtraAtom(rd, rval);
            vec.push_back({aid, (int64_t)outer_sgn});
            aux.push_back(aid);
            return true;
        }
        for (const auto &it : rd.items) {
            int8_t sg = (int8_t)(outer_sgn * it.sgn);
            if (!it.is_p1) {
                vec.push_back({base_atom_of[it.id], (int64_t)sg});
            } else {
                int aid = getP1Atom(it.id);
                vec.push_back({aid, (int64_t)sg});
                aux.push_back(aid);
            }
        }
        return true;
    };

    auto verifyRecipeVal = [&](const SinkRecipe &rec, u64 expected) -> bool {
        if (rec.is_orig_cone) return true;
        __int128 acc = 0;
        for (const auto &tm : rec.vec) {
            acc += (__int128)tm.coef * (__int128)atoms[tm.atom].val;
        }
        return acc == (__int128)expected;
    };

    // Build orig_C_vals and per-sink private cone size inside C
    std::unordered_set<u64> orig_C_vals;
    orig_C_vals.reserve(R.C_size * 2 + 16);
    for (int u : R.C_nodes) orig_C_vals.insert(S.V[u].v);

    std::vector<uint64_t> c_smask(n, 0ULL);
    for (int s = 0; s < nsinks; ++s) c_smask[R.O_sinks[s]] = (1ULL << s);
    for (int idx = (int)R.C_nodes.size() - 1; idx >= 0; --idx) {
        int u = R.C_nodes[idx];
        int a = S.V[u].a, b = S.V[u].b;
        if (R.in_C[a]) c_smask[a] |= c_smask[u];
        if (R.in_C[b]) c_smask[b] |= c_smask[u];
    }
    std::vector<int> sink_priv_in_C(nsinks, 0);
    for (int u : R.C_nodes) {
        uint64_t sm = c_smask[u];
        if (sm != 0 && (sm & (sm - 1)) == 0) {
            sink_priv_in_C[__builtin_ctzll(sm)]++;
        }
    }

    // 3. Generate candidate recipes per sink s in O(C)
    std::vector<std::vector<SinkRecipe>> recipes(nsinks);
    std::vector<int> orig_cone_idx(nsinks, -1);

    // Map target tid -> (in_A node OR sink_idx)
    std::vector<int> tid_in_A(RB.nt, -1), tid_in_O(RB.nt, -1);
    for (int t = 0; t < RB.nt; ++t) {
        int nd = M.target_node[t];
        if (nd < 0) continue;
        if (R.in_A[nd]) tid_in_A[t] = nd;
        else if (R.node_to_sink[nd] >= 0) tid_in_O[t] = R.node_to_sink[nd];
    }

    for (int s = 0; s < nsinks; ++s) {
        int u = R.O_sinks[s];
        u64 Vs = S.V[u].v;
        auto &rlist = recipes[s];
        int priv_c = std::max(1, sink_priv_in_C[s]);

        // Recipe #0: Original unfolded linear vector OR ORIG_CONE
        if (lin_ok[u]) {
            SinkRecipe r0;
            r0.is_orig_cone = false;
            r0.vec = lin_vec[u];
            r0.est_cost = std::min(priv_c, std::max<int>(0, (int)vecL1(r0.vec) - 1));
            if (verifyRecipeVal(r0, Vs)) rlist.push_back(std::move(r0));
        } else {
            SinkRecipe r0;
            r0.is_orig_cone = true;
            r0.est_cost = priv_c;
            orig_cone_idx[s] = 0;
            rlist.push_back(std::move(r0));
        }

        // Direct A / P1(A) / A +- P1(A) / W +- W shortcut for Vs itself
        {
            bool allow_ww = (priv_c >= 3 || (lin_ok[u] && vecL1(lin_vec[u]) >= 4));
            const ResDecomp &rd = getRes(Vs, allow_ww);
            if (rd.ok && rd.cost <= 3) {
                SinkRecipe rc;
                if (appendResToVec(rc.vec, rc.aux_atoms, rd, +1, Vs)) {
                    normalizeVec(rc.vec);
                    rc.est_cost = rd.cost;
                    if (verifyRecipeVal(rc, Vs)) rlist.push_back(std::move(rc));
                }
            }
        }

        // 3-op Affine Quotient shortcut: Vs = w * a +- b (a, b in A, w in W) for heavy sinks (priv_c >= 3)
        if (priv_c >= 3 && WS.A_vals.size() <= 180) {
            int mA = (int)WS.A_vals.size();
            int aff_found = 0;
            for (int ia = 0; ia < mA && aff_found < 3; ++ia) {
                u64 a = WS.A_vals[ia];
                if (a < 2 || a > Vs) continue;
                int na = WS.A_nodes[ia];
                u64 rmod = Vs % a;
                u64 nmod = (rmod == 0) ? 0 : (a - rmod);
                for (int ib = 0; ib < mA && aff_found < 3; ++ib) {
                    u64 b = WS.A_vals[ib];
                    int nb = WS.A_nodes[ib];
                    if (b < Vs && (b % a == rmod)) {
                        u64 q = (Vs - b) / a;
                        int wq = WS.W_map.get(q);
                        if (wq >= 0) {
                            int maid = getMulBaseAtom(wq, na);
                            if (maid >= 0) {
                                SinkRecipe rc;
                                rc.vec.push_back({maid, +1});
                                rc.vec.push_back({base_atom_of[nb], +1});
                                if (atoms[maid].kind != AK_BASE) rc.aux_atoms.push_back(maid);
                                rc.est_cost = 1 + (atoms[maid].kind == AK_BASE ? 0 : (atoms[maid].kind == AK_P1 ? 1 : (1 + WS.W[wq].cost)));
                                normalizeVec(rc.vec);
                                if (verifyRecipeVal(rc, Vs)) { rlist.push_back(std::move(rc)); aff_found++; }
                            }
                        }
                    }
                    if (b <= LIMIT - Vs && (b % a == nmod)) {
                        u64 q = (Vs + b) / a;
                        int wq = WS.W_map.get(q);
                        if (wq >= 0) {
                            int maid = getMulBaseAtom(wq, na);
                            if (maid >= 0) {
                                SinkRecipe rc;
                                rc.vec.push_back({maid, +1});
                                rc.vec.push_back({base_atom_of[nb], -1});
                                if (atoms[maid].kind != AK_BASE) rc.aux_atoms.push_back(maid);
                                rc.est_cost = 1 + (atoms[maid].kind == AK_BASE ? 0 : (atoms[maid].kind == AK_P1 ? 1 : (1 + WS.W[wq].cost)));
                                normalizeVec(rc.vec);
                                if (verifyRecipeVal(rc, Vs)) { rlist.push_back(std::move(rc)); aff_found++; }
                            }
                        }
                    }
                }
            }
        }

        // Pairwise sink shortcuts: Vs = Vs' +- d, Vs = w - Vs', and Vs = q * Vs' +- d (q in {2, 3, 4})
        for (int s2 = 0; s2 < nsinks; ++s2) {
            if (s2 == s) continue;
            u64 V2 = S.V[R.O_sinks[s2]].v;
            if (V2 == Vs) continue;
            auto addPairW = [&](int w_id, int8_t sgn_w, int64_t c_s2) {
                SinkRecipe rc;
                rc.dep_mask = (1ULL << s2);
                rc.vec.push_back({sink_atom_of[s2], c_s2});
                const WEntry &e = WS.W[w_id];
                int base_c = (std::abs(c_s2) == 1) ? 1 : (std::abs(c_s2) == 2 ? 2 : 3);
                if (e.cost == 0) {
                    rc.vec.push_back({base_atom_of[e.a_node], sgn_w});
                    rc.est_cost = base_c;
                } else {
                    bool expanded = false;
                    for (int k = 0; k < e.nrec; ++k) {
                        if (e.rec[k].op == '+') {
                            rc.vec.push_back({base_atom_of[e.rec[k].a], sgn_w});
                            rc.vec.push_back({base_atom_of[e.rec[k].b], sgn_w});
                            expanded = true; break;
                        }
                        if (e.rec[k].op == '-') {
                            rc.vec.push_back({base_atom_of[e.rec[k].a], sgn_w});
                            rc.vec.push_back({base_atom_of[e.rec[k].b], (int8_t)(-sgn_w)});
                            expanded = true; break;
                        }
                    }
                    if (!expanded) {
                        int aid = getP1Atom(w_id);
                        rc.vec.push_back({aid, sgn_w});
                        rc.aux_atoms.push_back(aid);
                    }
                    rc.est_cost = base_c + 1;
                }
                normalizeVec(rc.vec);
                if (verifyRecipeVal(rc, Vs)) rlist.push_back(std::move(rc));
            };

            u64 d = (Vs > V2) ? (Vs - V2) : (V2 - Vs);
            int8_t sgn_d = (Vs > V2) ? +1 : -1;
            int w_d = WS.W_map.get(d);
            if (w_d >= 0) {
                addPairW(w_d, sgn_d, +1);
            } else if (priv_c >= 3 && d <= (1ULL << 32)) {
                const ResDecomp &rd = getRes(d, false);
                if (rd.ok && rd.cost <= 2) {
                    SinkRecipe rc;
                    rc.dep_mask = (1ULL << s2);
                    rc.vec.push_back({sink_atom_of[s2], +1});
                    if (appendResToVec(rc.vec, rc.aux_atoms, rd, sgn_d, d)) {
                        normalizeVec(rc.vec);
                        rc.est_cost = 1 + rd.cost;
                        if (verifyRecipeVal(rc, Vs)) rlist.push_back(std::move(rc));
                    }
                }
            }
            // Vs = w - Vs' (when Vs + V2 in W!)
            if (Vs <= LIMIT - V2) {
                int w_sum = WS.W_map.get(Vs + V2);
                if (w_sum >= 0) addPairW(w_sum, +1, -1);
            }
            // Vs = q * Vs' +- w (q in {2, 3, 4}, when q * V2 <= LIMIT)
            if (V2 < Vs) {
                for (int q = 2; q <= 4; ++q) {
                    u128 qv = (u128)q * (u128)V2;
                    if (qv > (u128)LIMIT) break;
                    u64 pv = (u64)qv;
                    if (pv == Vs) {
                        SinkRecipe rc;
                        rc.dep_mask = (1ULL << s2);
                        rc.vec.push_back({sink_atom_of[s2], q});
                        rc.est_cost = (q == 2) ? 1 : 2;
                        if (verifyRecipeVal(rc, Vs)) rlist.push_back(std::move(rc));
                    } else {
                        u64 dq = (Vs > pv) ? (Vs - pv) : (pv - Vs);
                        int w_dq = WS.W_map.get(dq);
                        if (w_dq >= 0) addPairW(w_dq, (Vs > pv) ? +1 : -1, q);
                    }
                }
            }
        }

        // RelationBank recipes (if u is a target)
        int tid = M.node_tid[u];
        if (tid >= 0 && tid < RB.nt) {
            for (const auto &rel : RB.rels[tid]) {
                // Check all RHS targets are in A(C) or O(C)
                bool all_avail = true;
                uint64_t dmask = 0;
                for (const auto &tm : rel.terms) {
                    if (tid_in_A[tm.tid] >= 0) continue;
                    if (tid_in_O[tm.tid] >= 0) { dmask |= (1ULL << tid_in_O[tm.tid]); continue; }
                    all_avail = false;
                    break;
                }
                if (!all_avail) continue;

                const ResDecomp &rd = getRes(rel.rem, true);
                if (!rd.ok || rd.cost > 3) continue;

                // Variant A: pure linear expansion for small |c| <= 4 (or q*T via W for |c| >= 3)
                auto buildVariant = [&](bool prefer_mul_for_ge3) {
                    SinkRecipe rc;
                    rc.dep_mask = dmask;
                    rc.is_rel = true;
                    int mul_cost = 0;
                    for (const auto &tm : rel.terms) {
                        int64_t c = tm.c;
                        int8_t csgn = (c >= 0) ? +1 : -1;
                        u64 ac = (u64)std::abs(c);
                        bool inA = (tid_in_A[tm.tid] >= 0);
                        int ref_id = inA ? tid_in_A[tm.tid] : tid_in_O[tm.tid];

                        bool did_mul = false;
                        if (ac >= 3 && (prefer_mul_for_ge3 || ac > 4)) {
                            int wq = WS.W_map.get(ac);
                            if (wq >= 0) {
                                int maid = inA ? getMulBaseAtom(wq, ref_id) : getMulSinkAtom(wq, ref_id);
                                if (maid >= 0) {
                                    rc.vec.push_back({maid, csgn});
                                    rc.aux_atoms.push_back(maid);
                                    mul_cost += (atoms[maid].kind == AK_BASE ? 0 : (atoms[maid].kind == AK_P1 ? 1 : (1 + WS.W[wq].cost)));
                                    did_mul = true;
                                }
                            } else if (rel.kind == 1 && rel.qtag == QTAG_START_PM1 && rel.start_idx >= 0) {
                                // q = s +- 1 -> s*T +- T
                                int ws = WS.A_map.get(STARTS[rel.start_idx]);
                                if (ws >= 0) {
                                    int maid = inA ? getMulBaseAtom(ws, ref_id) : getMulSinkAtom(ws, ref_id);
                                    if (maid >= 0) {
                                        rc.vec.push_back({maid, csgn});
                                        rc.aux_atoms.push_back(maid);
                                        int base_or_sink = inA ? base_atom_of[ref_id] : sink_atom_of[ref_id];
                                        rc.vec.push_back({base_or_sink, (int64_t)(csgn * rel.start_delta)});
                                        mul_cost += (atoms[maid].kind == AK_BASE ? 0 : 1);
                                        did_mul = true;
                                    }
                                }
                            }
                        }
                        if (!did_mul) {
                            if (ac > 6) return; // cannot expand large q without W hit
                            int aid = inA ? base_atom_of[ref_id] : sink_atom_of[ref_id];
                            rc.vec.push_back({aid, c});
                        }
                    }
                    int aux_before_res = (int)rc.aux_atoms.size();
                    if (!appendResToVec(rc.vec, rc.aux_atoms, rd, rel.rem_sgn, rel.rem)) return;
                    int res_p1_cost = (int)rc.aux_atoms.size() - aux_before_res;
                    if (rd.is_extra_op && rd.extra_a_p1) res_p1_cost++; // extra_op uses a P1
                    normalizeVec(rc.vec);
                    if (rc.vec.empty()) return;
                    // Accurate cost estimate: linear combination ops + mul_cost + res_p1_cost (no double-counting!)
                    int lin_est = 0;
                    for (const auto &tm : rc.vec) {
                        int64_t a = std::abs(tm.coef);
                        if (a <= 1) lin_est += 1;
                        else if (a == 2) lin_est += 2;
                        else if (a == 3) lin_est += 3;
                        else if (a == 4) lin_est += 3;
                        else lin_est += 4;
                    }
                    rc.est_cost = std::max(0, lin_est - 1) + mul_cost + res_p1_cost;
                    if (verifyRecipeVal(rc, Vs)) rlist.push_back(std::move(rc));
                };

                buildVariant(true);
                bool has_3_or_4 = false;
                for (const auto &tm : rel.terms) if (std::abs(tm.c) == 3 || std::abs(tm.c) == 4) has_3_or_4 = true;
                if (has_3_or_4) buildVariant(false);
            }
        }

        // Keep recipe #0 at index 0, sort rest by est_cost and keep top 12
        if (rlist.size() > 1) {
            std::sort(rlist.begin() + 1, rlist.end(), [](const SinkRecipe &a, const SinkRecipe &b) {
                return a.est_cost < b.est_cost;
            });
            if (rlist.size() > 12) rlist.resize(12);
        }
        // Append ORIG_CONE option at the end for hybrid surgical rewrites on large regions
        if (orig_cone_idx[s] < 0) {
            SinkRecipe oc;
            oc.is_orig_cone = true;
            oc.est_cost = priv_c;
            orig_cone_idx[s] = (int)rlist.size();
            rlist.push_back(std::move(oc));
        }
    }

    if (LDEBUG && R.mode == 0) {
        int tot_rec = 0, rel_rec = 0;
        for (int s = 0; s < nsinks; ++s) {
            tot_rec += (int)recipes[s].size();
            for (const auto &rc : recipes[s]) if (rc.is_rel) rel_rec++;
        }
        std::fprintf(stderr, "  [DBG m0] C=%d O=%d A=%zu W=%zu tot_rec=%d rel_rec=%d\n",
                     R.C_size, nsinks, WS.A_vals.size(), WS.W.size(), tot_rec, rel_rec);
    }

    // 4. Acyclic Recipe Arborescence Selection & Diversified Hcub Compression
    struct CandRec {
        int cost;
        uint64_t sig;
        State st;
    };
    std::vector<CandRec> best_cands;
    int orig_state_cost = S.cost();
    int op_limit = R.C_size + 4;

    // Precompute ascending V order and guide_prog step order of sinks
    std::vector<int> ord_val(nsinks), ord_step(nsinks);
    std::iota(ord_val.begin(), ord_val.end(), 0);
    std::iota(ord_step.begin(), ord_step.end(), 0);
    std::sort(ord_val.begin(), ord_val.end(), [&](int a, int b) {
        return S.V[R.O_sinks[a]].v < S.V[R.O_sinks[b]].v;
    });
    std::sort(ord_step.begin(), ord_step.end(), [&](int a, int b) {
        return M.def_step[R.O_sinks[a]] < M.def_step[R.O_sinks[b]];
    });

    // Identify sinks that have genuine non-ORIG_CONE alternative recipes
    std::vector<int> alt_sinks;
    for (int s = 0; s < nsinks; ++s) {
        int n_alt = 0;
        for (int r = 1; r < (int)recipes[s].size(); ++r) {
            if (r != orig_cone_idx[s]) n_alt++;
        }
        if (n_alt > 0) alt_sinks.push_back(s);
    }
    int total_trials = alt_sinks.empty() ? std::min(6, arb_tries) : (1 + arb_tries);

    std::vector<int> chosen(nsinks, 0);
    std::vector<int> sink_order;
    sink_order.reserve(nsinks);
    std::unordered_set<int> used_aux;
    SynthOutput so;

    for (int tr = 0; tr < total_trials; ++tr) {
        sink_order.clear();
        used_aux.clear();
        bool trial_used_rel = false;
        int hcub_mode = 0;

        if (tr == 0) {
            // Trial 0: original unfolded vectors with orig_C_vals +2 freq bonus (matches/beats C even on C=70!)
            sink_order = ord_step;
            for (int s = 0; s < nsinks; ++s) chosen[s] = 0;
            hcub_mode = 3;
        } else if (tr <= 4) {
            // Trials 1..4: original unfolded vectors with orig-C tie-break (tr=1), pure Hcub (tr=2), randomized Hcub (tr=3..4)
            sink_order = (tr % 2 == 1) ? ord_step : ord_val;
            for (int s = 0; s < nsinks; ++s) chosen[s] = 0;
            hcub_mode = (tr == 1) ? 0 : ((tr == 2) ? 1 : 2);
        } else if (!alt_sinks.empty() && tr <= 14) {
            // Trials 5..14: Surgical 1..4-sink local flips OR hybrid partial-unfold!
            bool use_oc_base = (R.C_size >= 14 && (tr % 2 == 1));
            for (int s = 0; s < nsinks; ++s) chosen[s] = use_oc_base ? orig_cone_idx[s] : 0;

            int nflips = 1 + (int)(rng() % std::min<int>(4, (int)alt_sinks.size()));
            uint64_t flipped_mask = 0;
            std::vector<int> flipped;
            for (int f = 0; f < nflips; ++f) {
                int s = alt_sinks[rng() % alt_sinks.size()];
                if (flipped_mask & (1ULL << s)) continue;
                flipped_mask |= (1ULL << s);
                flipped.push_back(s);
            }
            // In hybrid partial-unfold (when use_oc_base && tr >= 11), also unfold 2..5 extra sinks linearly!
            if (use_oc_base && tr >= 11 && nsinks >= 6) {
                int extra = 2 + (int)(rng() % std::min(5, nsinks / 2));
                for (int e = 0; e < extra; ++e) {
                    int s = (int)(rng() % nsinks);
                    if (!(flipped_mask & (1ULL << s))) {
                        chosen[s] = 0;
                        flipped_mask |= (1ULL << s);
                        flipped.push_back(s);
                    }
                }
            }
            // Untouched sinks finish first (available as deps!), then flipped sinks in acyclic order!
            uint64_t done_mask = 0;
            for (int s : ord_step) {
                if (!(flipped_mask & (1ULL << s))) {
                    done_mask |= (1ULL << s);
                    sink_order.push_back(s);
                }
            }
            std::shuffle(flipped.begin(), flipped.end(), rng);
            for (int s : flipped) {
                std::vector<int> valid_r;
                for (int r = 1; r < (int)recipes[s].size(); ++r) {
                    if (r == orig_cone_idx[s]) continue;
                    if ((recipes[s][r].dep_mask & ~done_mask) == 0) valid_r.push_back(r);
                }
                if (!valid_r.empty()) {
                    int pick = valid_r[rng() % std::min<size_t>(valid_r.size(), 4)];
                    chosen[s] = pick;
                    if (recipes[s][pick].is_rel) trial_used_rel = true;
                }
                done_mask |= (1ULL << s);
                sink_order.push_back(s);
            }
            hcub_mode = (tr % 3 == 0) ? 1 : 3;
        } else {
            // Trials 15..arb_tries: Full multi-target acyclic arborescence selection
            std::vector<int> perm;
            if (tr == 15) perm = ord_val;
            else if (tr == 16) perm = ord_step;
            else {
                perm = (tr % 2 == 0) ? ord_val : ord_step;
                if (tr >= 19) std::shuffle(perm.begin(), perm.end(), rng);
                else {
                    for (int k = 0; k < nsinks / 2; ++k) {
                        int a = (int)(rng() % nsinks), b = (int)(rng() % nsinks);
                        std::swap(perm[a], perm[b]);
                    }
                }
            }

            uint64_t done_mask = 0;
            bool force_rel = (tr % 3 == 1);
            for (int s : perm) {
                int best_r = 0;
                double best_sc = 1e18;
                for (int r = 0; r < (int)recipes[s].size(); ++r) {
                    if (r == orig_cone_idx[s] && r != 0) continue; // full arborescence uses linear/rel recipes
                    const auto &rec = recipes[s][r];
                    if ((rec.dep_mask & ~done_mask) != 0) continue; // acyclic!
                    double sc = (double)rec.est_cost;
                    for (int aid : rec.aux_atoms) {
                        if (used_aux.count(aid)) sc -= 1.0;
                    }
                    if (force_rel && rec.is_rel) sc -= 1.5;
                    if (tr >= 17) sc += (double)(rng() % 300) * 0.01;
                    if (sc < best_sc) { best_sc = sc; best_r = r; }
                }
                chosen[s] = best_r;
                if (recipes[s][best_r].is_rel) trial_used_rel = true;
                for (int aid : recipes[s][best_r].aux_atoms) used_aux.insert(aid);
                done_mask |= (1ULL << s);
                sink_order.push_back(s);
            }
            hcub_mode = tr % 3;
        }

        if (!compressLinearSystem(S, M, R, WS, orig_C_vals, atoms, chosen, recipes, sink_order, op_limit, hcub_mode, so, sstat)) {
            if (LDEBUG && R.mode == 0 && tr < 12) {
                std::fprintf(stderr, "    [DBG m0 tr=%d] FAIL (exceeded op_limit=%d)\n", tr, op_limit);
            }
            continue;
        }
        if (LDEBUG && R.mode == 0 && tr < 12) {
            std::fprintf(stderr, "    [DBG m0 tr=%d] ok new_ops=%d vs C=%d\n", tr, so.new_ops_cnt, R.C_size);
        }

        State cand_S;
        if (!spliceRegionIntoState(S, M, R, so, cand_S)) continue;
        int ccost = cand_S.cost();
        if (ccost > orig_state_cost) continue;
        if (trial_used_rel && ccost < orig_state_cost) sstat.rel_used++;

        // Compute structural signature of cand_S
        uint64_t sig = 0;
        for (const auto &v : cand_S.V) if (v.alive && !v.start) sig ^= hash64(v.v);

        bool dup = false;
        for (const auto &c : best_cands) if (c.sig == sig && c.cost == ccost) { dup = true; break; }
        if (!dup) {
            best_cands.push_back({ccost, sig, std::move(cand_S)});
            std::sort(best_cands.begin(), best_cands.end(), [](const CandRec &a, const CandRec &b) {
                return a.cost < b.cost;
            });
            if (best_cands.size() > 3) best_cands.resize(3);
            if (ccost < orig_state_cost) {
                op_limit = std::min(op_limit, so.new_ops_cnt + 1);
            }
        }
    }

    for (auto &c : best_cands) out_cands.push_back(std::move(c.st));
}

// ---------- LNS Search Driver & Stats ----------
struct SearchStats {
    long iters = 0;
    long strict_dag_wins = 0;
    long strict_acc = 0;
    long neutral_acc = 0;
    long tight_acc = 0;
    long sched_fail = 0;
    long strict_sched_fail = 0;
    long dfs_rescues = 0;
    long resets = 0;
    long mode_wins[4] = {0, 0, 0, 0};
    SynthStats synth;
};

struct InputLineage {
    std::string id;
    u64 limit;
    std::vector<u64> starts;
    std::vector<u64> targets;
    ProgRec prog;
};

static bool tryRegionMove(
    State &cur_S,
    ProgRec &cur_prog,
    int &cur_tight46,
    State &best_S,
    ProgRec &best_prog,
    const DagMeta &M,
    const RelationBank &RB,
    Workspace &WS,
    int mode,
    int max_lin_nodes,
    int arb_tries,
    double neutral_prob,
    SearchStats &st
) {
    ConvexRegion R;
    if (!selectConvexRegion(cur_S, M, RB, mode, max_lin_nodes, R)) return false;

    std::vector<State> cands;
    synthesizeMultiOutput(cur_S, M, RB, R, WS, arb_tries, cands, st.synth);
    if (cands.empty()) return false;

    int cur_cost = cur_S.cost();
    uint64_t cur_sig = 0;
    for (const auto &v : cur_S.V) if (v.alive && !v.start) cur_sig ^= hash64(v.v);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    for (auto &cand_S : cands) {
        int new_cost = cand_S.cost();
        bool is_strict = (new_cost < (int)cur_prog.size());
        if (is_strict) {
            st.strict_dag_wins++;
            SchedResult sr = schedule_live48_rescue(cand_S, cur_prog, true, 320, 4);
            if (!sr.ok || !verifyProg(sr.prog)) {
                st.sched_fail++;
                st.strict_sched_fail++;
                continue;
            }
            if (sr.rescued_by_dfs) st.dfs_rescues++;
            cur_S = std::move(cand_S);
            cur_prog = std::move(sr.prog);
            cur_tight46 = sr.tight_ge46;
            st.strict_acc++;
            if (mode >= 0 && mode < 4) st.mode_wins[mode]++;
            if (cur_prog.size() < best_prog.size()) {
                best_S = cur_S;
                best_prog = cur_prog;
            }
            return true;
        } else if (new_cost == cur_cost) {
            uint64_t sig = 0;
            for (const auto &v : cand_S.V) if (v.alive && !v.start) sig ^= hash64(v.v);
            if (sig == cur_sig) continue;
            if (u01(rng) >= neutral_prob) continue;

            SchedResult sr = schedule_live48_rescue(cand_S, cur_prog, false, 24, 2);
            if (!sr.ok || !verifyProg(sr.prog)) {
                st.sched_fail++;
                continue;
            }
            bool better_tight = (sr.tight_ge46 < cur_tight46);
            if (better_tight || sr.tight_ge46 <= cur_tight46 + 4) {
                cur_S = std::move(cand_S);
                cur_prog = std::move(sr.prog);
                cur_tight46 = sr.tight_ge46;
                if (better_tight) st.tight_acc++;
                else st.neutral_acc++;
                return true;
            }
        }
    }
    return false;
}

static bool runLineageSearch(
    const ProgRec &init_prog,
    const std::vector<ProgRec> &alt_progs,
    const RelationBank &RB,
    ProgRec &global_best_prog,
    double secs,
    int max_lin_nodes,
    int arb_tries,
    double neutral_prob,
    Workspace &WS,
    SearchStats &st,
    bool stop_on_beat_global
) {
    double t0 = nowSec();
    double deadline = t0 + secs;
    size_t start_global_sz = global_best_prog.size();

    State cur_S;
    if (!fromProgram(init_prog.prog, init_prog.ops, cur_S)) return false;
    dce(cur_S);
    compact(cur_S);

    ProgRec cur_prog = init_prog;
    int cur_peak = NR, cur_tight46 = 0;
    verifyProg(cur_prog, &cur_peak, &cur_tight46);

    if (cur_S.cost() < (int)cur_prog.size()) {
        st.strict_dag_wins++;
        SchedResult sr = schedule_live48_rescue(cur_S, cur_prog, true, 320, 4);
        if (sr.ok && verifyProg(sr.prog)) {
            if (sr.rescued_by_dfs) st.dfs_rescues++;
            cur_prog = std::move(sr.prog);
            cur_tight46 = sr.tight_ge46;
            st.strict_acc++;
            if (cur_prog.size() < global_best_prog.size()) global_best_prog = cur_prog;
        } else {
            st.sched_fail++;
            st.strict_sched_fail++;
        }
    }

    State best_S = cur_S;
    ProgRec best_prog = cur_prog;
    DagMeta M;

    // Round 0: Deterministic Mode 0 (Global tail {+, -} linear forest C_tail) sweep!
    for (int pass = 0; pass < 3 && nowSec() < deadline; ++pass) {
        if (!analyzeDag(cur_S, cur_prog, RB, M)) break;
        st.iters++;
        int old_c = cur_S.cost();
        bool acc = tryRegionMove(cur_S, cur_prog, cur_tight46, best_S, best_prog,
                                 M, RB, WS, 0, max_lin_nodes, std::max(arb_tries, 32), 0.0, st);
        if (acc && cur_S.cost() < old_c) {
            if (best_prog.size() < global_best_prog.size()) {
                global_best_prog = best_prog;
                if (stop_on_beat_global && global_best_prog.size() < start_global_sz) return true;
            }
        } else {
            break;
        }
    }

    // Main LNS loop across Modes 0, 1, 2, 3
    int stag = 0;
    bool meta_dirty = true;
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    while (nowSec() < deadline) {
        if (meta_dirty) {
            if (!analyzeDag(cur_S, cur_prog, RB, M)) break;
            meta_dirty = false;
        }

        // Mode schedule: 10% Mode 0 (tail), 38% Mode 1 (convex +/- layer), 38% Mode 2 (RelationBank cluster), 14% Mode 3 (high-life +/-)
        int r100 = (int)(rng() % 100);
        int mode = (r100 < 10) ? 0 : ((r100 < 48) ? 1 : ((r100 < 86) ? 2 : 3));

        st.iters++;
        int old_cost = cur_S.cost();
        bool acc = tryRegionMove(cur_S, cur_prog, cur_tight46, best_S, best_prog,
                                 M, RB, WS, mode, max_lin_nodes, arb_tries, neutral_prob, st);
        if (acc) {
            meta_dirty = true;
            if (cur_S.cost() < old_cost) {
                stag = 0;
                if (best_prog.size() < global_best_prog.size()) {
                    global_best_prog = best_prog;
                    if (stop_on_beat_global && global_best_prog.size() < start_global_sz) return true;
                }
            } else {
                stag++;
            }
        } else {
            stag++;
        }

        if (stag >= 350) {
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
    return global_best_prog.size() < start_global_sz;
}

int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    double secs = argc > 1 ? std::atof(argv[1]) : 10.0;
    u64 seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1ULL;
    int max_lin_nodes = argc > 3 ? std::atoi(argv[3]) : 44;
    int arb_tries = argc > 4 ? std::atoi(argv[4]) : 24;
    double neutral_prob = argc > 5 ? std::atof(argv[5]) : 0.30;

    if (max_lin_nodes < 8) max_lin_nodes = 8;
    if (max_lin_nodes > 128) max_lin_nodes = 128;
    if (arb_tries < 4) arb_tries = 4;
    if (arb_tries > 128) arb_tries = 128;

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
            std::fprintf(stderr, "linarb %s ERROR: no valid input lineage\n", id.c_str());
            continue;
        }
        std::stable_sort(lineages.begin(), lineages.end(), [](const ProgRec &a, const ProgRec &b) {
            return a.size() < b.size();
        });

        double t_start = nowSec();
        RelationBank RB;
        RB.build();

        ProgRec global_best = lineages[0];
        size_t init_best_len = global_best.size();
        SearchStats st;

        int K = (int)lineages.size();
        if (K == 1) {
            runLineageSearch(lineages[0], {}, RB, global_best, secs, max_lin_nodes, arb_tries, neutral_prob, WS, st, false);
        } else {
            double p_deadline = t_start + secs;
            double primary_secs = secs * 0.60;
            double alt_each = (secs * 0.40) / (double)(K - 1);
            std::vector<ProgRec> alts(lineages.begin() + 1, lineages.end());
            runLineageSearch(lineages[0], alts, RB, global_best, primary_secs, max_lin_nodes, arb_tries, neutral_prob, WS, st, false);

            bool alt_broke_best = false;
            for (int k = 1; k < K && nowSec() < p_deadline; ++k) {
                double rem = std::min(alt_each, p_deadline - nowSec());
                if (rem <= 0.05) break;
                if (runLineageSearch(lineages[k], {}, RB, global_best, rem, max_lin_nodes, arb_tries, neutral_prob, WS, st, true)) {
                    alt_broke_best = true;
                    break;
                }
            }
            // If an alt lineage beat global_best, spend all remaining time polishing global_best!
            if (alt_broke_best && nowSec() < p_deadline - 0.05) {
                runLineageSearch(global_best, alts, RB, global_best, p_deadline - nowSec(),
                                 max_lin_nodes, arb_tries, neutral_prob, WS, st, false);
            }
        }

        double elapsed = nowSec() - t_start;
        if (!verifyProg(global_best)) {
            global_best = lineages[0];
        }

        std::fprintf(
            stderr,
            "linarb %s lineages=%d rels=%d(%.1fms) start=%zu best=%zu gain=%zd "
            "iters=%ld strict_dag=%ld strict_acc=%ld m0=%ld m1=%ld m2=%ld m3=%ld "
            "tight=%ld neutral=%ld sched_fail=%ld strict_sched_fail=%ld dfs_rescue=%ld "
            "cancel=%ld rel_win=%ld hcub_cse=%ld resets=%ld time=%.2fs\n",
            id.c_str(), K, RB.total_rels, RB.build_ms, init_best_len, global_best.size(),
            (ssize_t)init_best_len - (ssize_t)global_best.size(),
            st.iters, st.strict_dag_wins, st.strict_acc,
            st.mode_wins[0], st.mode_wins[1], st.mode_wins[2], st.mode_wins[3],
            st.tight_acc, st.neutral_acc, st.sched_fail, st.strict_sched_fail, st.dfs_rescues,
            st.synth.cancel_hits, st.synth.rel_used, st.synth.hcub_cse_ops, st.resets, elapsed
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
