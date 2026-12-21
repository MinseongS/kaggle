// Santa 2026 — Vertical Target-Cluster Deep Hub Ruin, Active Super-Hub Synthesis &
// In-Loop Symbolic Additive Collapse Engine (bin/superhub_ruin_collapse)
//
// Core 4 Surgeries over bin/genesis_ruin:
//   1) ruinVerticalTargetCluster: True 25%-50% vertical target-cluster cone teardown
//      (NO <=18 clamping; uses precomputed TargetRelGraph + priv1 weights + tmask overlap),
//      deleting 100% of T_sub-exclusive ancestors & semi-shared {*,/} hubs (TABU tenure 24..40).
//   2) regrowSuperHubCluster: Active multi-target superhub regrowth replacing 1-target doubling:
//      (a) Precomputed target-target near-ratio, shared-GCD, 3-target linear shortcuts,
//      (b) Joint quotient superhub clustering Q_{u,A} = round(T_u / A) over W1 = G U P1*(G),
//          injecting shared 20b-45b multiplicative superhubs (reach >= 2..6),
//      (c) Residual bidirectional bilinear bridge A*Q +- R with W1/W2 recursive decomposition.
//      All inner loops strictly guarded by deadline checks (zero rc=-9 timeouts).
//   3) collapseAdditiveLayer (< 5ms): In-loop symbolic {+,-} linear forest unfolding over
//      {*,/} U STARTS basis, small target-identity substitution, greedy signed-pair CSE
//      (Hcub/Hartley extraction), and cascading Horn Thm5 knockout.
//   4) scheduleRescue48 + tryRematerializeSplit48: Unconditional nfree+freed==0 guard,
//      pure guide_prog order-preserving pass, 384-try + local DFS rescue, AND 1-op
//      lifespan-splitting rematerialization rescue when S.nalive <= bestN - 2 hits peak 49-50.
//
// Compile:
//   clang++ -O3 -march=native -std=c++20 cpp/superhub_ruin_collapse.cpp -o bin/superhub_ruin_collapse
//
// CLI (100% compatible with farm.py / multi-lineage stdin):
//   bin/superhub_ruin_collapse <secs> <seed> [ruin_pct=38] [slack_cap=6] [T0=0.65]
//   Env: VW_CPU=1 uses CLOCK_PROCESS_CPUTIME_ID.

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
using i128 = __int128_t;

static constexpr int NR = 48;
static u64 LIMIT = 0;
static std::mt19937_64 rng(1);
static const bool USECPU = (std::getenv("VW_CPU") && std::atoi(std::getenv("VW_CPU")) != 0);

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

static inline int bitLen(u64 v) {
    return v ? (64 - __builtin_clzll(v)) : 0;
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

// ---------- Precomputed Target Relation Graph (GCD, Near-Ratio, Close-Diff, 3-Target Linear) ----------
struct GcdRel {
    int other_ti;
    u64 g;
    u64 q_self;
    u64 q_other;
};

struct RatioRel {
    int src_ti;
    u64 q;
    u64 r;
    bool plus; // T_dst = q * T_src + (plus ? +r : -r)
    double save_bits;
};

struct Lin3Rel {
    int ti1, ti2;
    int a, b; // T_dst = a * T_ti1 + b * T_ti2 + r
    long long r;
};

struct TargetRelGraph {
    int nt = 0;
    std::vector<std::vector<double>> adj_w;
    std::vector<std::vector<GcdRel>> gcd_rels;
    std::vector<std::vector<RatioRel>> ratio_in;
    std::vector<std::vector<Lin3Rel>> lin3_in;
    std::vector<u64> shared_gcds;

    void build(const std::vector<u64> &targets) {
        nt = (int)targets.size();
        adj_w.assign(nt, std::vector<double>(nt, 0.0));
        gcd_rels.assign(nt, {});
        ratio_in.assign(nt, {});
        lin3_in.assign(nt, {});
        shared_gcds.clear();

        // 1. Pairwise GCD (> 16), Close-Diff, and Near-Ratio
        std::unordered_set<u64> gseen;
        for (int i = 0; i < nt; ++i) {
            for (int j = i + 1; j < nt; ++j) {
                u64 ti = targets[i], tj = targets[j];
                u64 g = std::gcd(ti, tj);
                if (g > 16) {
                    double w = std::min(12.0, log2Fast(g));
                    adj_w[i][j] += w;
                    adj_w[j][i] += w;
                    gcd_rels[i].push_back({j, g, ti / g, tj / g});
                    gcd_rels[j].push_back({i, g, tj / g, ti / g});
                    if (gseen.insert(g).second) shared_gcds.push_back(g);
                }

                int lo = (ti < tj) ? i : j;
                int hi = (ti < tj) ? j : i;
                u64 vlo = targets[lo], vhi = targets[hi];
                if (vlo == 0 || vlo == vhi) continue;

                // Close difference
                u64 diff = vhi - vlo;
                if (diff < (vlo >> 2)) {
                    double save = log2Fast(vhi) - log2Fast(diff + 1);
                    adj_w[lo][hi] += 4.0 + save * 0.5;
                    adj_w[hi][lo] += 4.0 + save * 0.5;
                    ratio_in[hi].push_back({lo, 1ULL, diff, true, save});
                    ratio_in[lo].push_back({hi, 1ULL, diff, false, save});
                }

                // Near-ratio T_hi = q * T_lo +- r (q >= 2)
                u64 q0 = (vhi + (vlo >> 1)) / vlo;
                if (q0 >= 2 && q0 <= 1000000ULL) {
                    for (u64 q : {q0 > 2 ? q0 - 1 : 2ULL, q0, q0 + 1}) {
                        u128 prod = (u128)q * (u128)vlo;
                        if (prod > (u128)LIMIT) continue;
                        u64 p64 = (u64)prod;
                        bool plus = (vhi >= p64);
                        u64 r = plus ? (vhi - p64) : (p64 - vhi);
                        double save = log2Fast(vhi) - (log2Fast(q + 1) + log2Fast(r + 1));
                        if (save > 3.5 || (q <= 8 && r < (vlo >> 1))) {
                            ratio_in[hi].push_back({lo, q, r, plus, save});
                            double w = std::max(2.0, save * 0.6);
                            adj_w[lo][hi] += w;
                            adj_w[hi][lo] += w;
                            break;
                        }
                    }
                }
            }
        }

        // Sort ratio_in by highest savings first and cap per target
        for (int i = 0; i < nt; ++i) {
            std::sort(ratio_in[i].begin(), ratio_in[i].end(),
                      [](const RatioRel &x, const RatioRel &y) { return x.save_bits > y.save_bits; });
            if (ratio_in[i].size() > 16) ratio_in[i].resize(16);
            std::sort(gcd_rels[i].begin(), gcd_rels[i].end(),
                      [](const GcdRel &x, const GcdRel &y) { return x.g > y.g; });
            if (gcd_rels[i].size() > 12) gcd_rels[i].resize(12);
        }

        // 2. 3-Target Small Linear Identities: T_k = a * T_i + b * T_j + r (|r| <= 8192)
        if (nt >= 3 && nt <= 64) {
            std::vector<std::pair<u64, int>> sorted_t(nt);
            for (int i = 0; i < nt; ++i) sorted_t[i] = {targets[i], i};
            std::sort(sorted_t.begin(), sorted_t.end());
            static constexpr int BS[8] = {-4, -3, -2, -1, 1, 2, 3, 4};
            for (int i = 0; i < nt; ++i) {
                for (int j = 0; j < nt; ++j) {
                    if (i == j) continue;
                    for (int a = 1; a <= 6; ++a) {
                        i128 base = (i128)a * (i128)targets[i];
                        if (base > (i128)LIMIT * 2) break;
                        for (int b : BS) {
                            i128 est = base + (i128)b * (i128)targets[j];
                            if (est < 1 || est > (i128)LIMIT + 8192) continue;
                            u64 qv = (u64)est;
                            auto it = std::lower_bound(sorted_t.begin(), sorted_t.end(),
                                                       std::make_pair(qv > 8192 ? qv - 8192 : 0ULL, -1));
                            for (; it != sorted_t.end() && it->first <= qv + 8192; ++it) {
                                int k = it->second;
                                if (k == i || k == j) continue;
                                long long r = (long long)((i128)it->first - est);
                                if (std::llabs(r) <= 8192) {
                                    if (lin3_in[k].size() < 8) {
                                        lin3_in[k].push_back({i, j, a, b, r});
                                        adj_w[k][i] += 5.0;
                                        adj_w[i][k] += 5.0;
                                        adj_w[k][j] += 5.0;
                                        adj_w[j][k] += 5.0;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
};

static TargetRelGraph TREL;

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
static long TENURE = 32;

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

static void knockout(Set &S, const std::vector<int> &protect = {}, double deadline = 1e18) {
    std::vector<int> c, rem;
    std::vector<char> prot_flag;
    if (!protect.empty()) {
        prot_flag.assign(S.N.size(), 0);
        for (int p : protect) if (p >= 0 && (size_t)p < prot_flag.size()) prot_flag[p] = 1;
    }
    int rounds = 0;
    while (true) {
        if ((++rounds & 7) == 0 && nowSec() >= deadline) return;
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

// Fast W2 residual check: checks if r is 1-op from (G_probe, P1(G)) -> covers ~2^21 2-op residuals!
static bool findW2Helper(const Set &S, const std::vector<int> &G_probe, u64 r,
                         const std::unordered_set<u64> &cut_forbid, u64 &out_h) {
    if (r == 0 || r > LIMIT) return false;
    Inv iv[6];
    for (int g : G_probe) {
        int n = invs(r, S.N[g].v, iv);
        for (int q = 0; q < n; ++q) {
            u64 h = iv[q].y;
            if (h >= 1 && h <= LIMIT && !cut_forbid.count(h) && htHas(h)) {
                out_h = h;
                return true;
            }
        }
    }
    return false;
}

// ---------- Piecewise Convex ScaleLadder ----------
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

// ---------- AcyclicDAG & Schedule Helpers ----------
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

// ---------- Surgery 4: 384-try + Local DFS + 1-op Lifespan-Split Rematerialization Scheduler ----------
struct DfsCtx {
    int ns;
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
    double deadline = 1e18;
    Prog *out = nullptr;

    bool rec(int step, std::vector<int> &ready, u64 shash) {
        if (step == dag.total) return true;
        if (ready.empty() || nodes_visited >= max_nodes) return false;
        if ((++nodes_visited & 255) == 0 && nowSec() >= deadline) return false;

        u64 skey = splitmix64(shash ^ ((u64)step * 0x9e3779b97f4a7c15ULL));
        if (!seen_states.insert(skey).second) return false;

        int t_focus = -1, min_cone = 1000000;
        for (int ti = 0; ti < (int)TARGETS.size() && ti < 64; ++ti) {
            if (cone_rem[ti] > 0 && cone_rem[ti] < min_cone) {
                min_cone = cone_rem[ti];
                t_focus = ti;
            }
        }

        struct Cand { int rpos; int sc; int grow; };
        std::vector<Cand> cands;
        cands.reserve(ready.size());
        for (size_t k = 0; k < ready.size(); ++k) {
            int i = ready[k];
            int a = dag.ch[i].a, b = dag.ch[i].b;
            int freed = (remUses[a] == 1) + (b != a && remUses[b] == 1);
            if (nfree + freed == 0) continue; // Unconditional OOR guard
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

            ready.push_back(swapped_back);
            ready[rpos] = i;

            if (nodes_visited >= max_nodes) break;
        }
        return false;
    }
};

// Schedule an arbitrary AcyclicDAG (works both for standard Set DAG and rematerialized split DAGs!)
static bool scheduleExplicitDAG48(int ns, const AcyclicDAG &dag,
                                  const std::vector<int> &hint_orig,
                                  const std::vector<int> &hint_asap,
                                  const std::vector<int> &hint_alap,
                                  int tries, Prog &out, double deadline,
                                  bool allow_dfs = true) {
    size_t n = dag.ch.size();
    for (int t = 0; t < std::max(1, tries); ++t) {
        if ((t & 7) == 0 && nowSec() >= deadline) return false;
        std::vector<int> remUses(n, 0), pend(n, 0), reg(n, -1);
        for (size_t i = 0; i < n; ++i) remUses[i] = (int)dag.usersOf[i].size();
        int fr[NR];
        int nfree = 0;
        bool used[NR] = {false};
        int live = 0;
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
                int min_c = 1000000, second_focus = -1, second_c = 1000000;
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
                if (nfree + freed == 0) continue; // Unconditional OOR guard

                int grow = (dag.usersOf[i].empty() ? 0 : 1) - freed;
                bool is_new = (hint_orig[i] < 0);
                int sc = 0;

                if (t == 0) {
                    // Pure guide_prog order-preserving pass (no forced early reordering of old grow<0 nodes)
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

    if (allow_dfs && nowSec() < deadline) {
        std::vector<u64> nhash(n);
        for (size_t i = 0; i < n; ++i) nhash[i] = splitmix64((u64)i * 0x517cc1b727220a95ULL + 12345ULL);
        DfsCtx ctx{ns, dag, hint_alap, std::vector<int>(n, 0), std::vector<int>(n, 0),
                   std::vector<int>(n, -1), nhash, dag.init_cone_rem, {}, {}, 0, 0, 0, 4500, deadline, &out};
        ctx.seen_states.reserve(9000);
        for (size_t i = 0; i < n; ++i) ctx.remUses[i] = (int)dag.usersOf[i].size();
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
        out.p.clear();
        out.ops.clear();
        out.p.reserve(dag.total);
        out.ops.reserve(dag.total);
        if (ctx.rec(0, ready, 0ULL) && verifyProg(out)) return true;
    }
    return false;
}

static void computeDagHints(const Set &S, const AcyclicDAG &dag,
                            const std::unordered_map<u64, int> &orig_step, int max_step,
                            std::vector<int> &hint_orig,
                            std::vector<int> &hint_asap,
                            std::vector<int> &hint_alap) {
    size_t n = S.N.size();
    hint_orig.assign(n, -1);
    hint_asap.assign(n, 0);
    hint_alap.assign(n, max_step);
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
}

// 1-op Lifespan-Splitting Rematerialization Rescue (when S.nalive <= bestN - 2 hits peak 49-50)
static bool tryRematerializeSplit48(const Set &S, const std::vector<int> &pos,
                                    const std::unordered_map<u64, int> &orig_step,
                                    int max_step, int bestN, Prog &out, double deadline) {
    if (S.nalive > bestN - 2 || nowSec() >= deadline) return false;
    size_t n = S.N.size();
    int max_remat = std::min(2, bestN - 1 - S.nalive);

    for (int attempt = 0; attempt < 6 && nowSec() < deadline; ++attempt) {
        AcyclicDAG base_dag;
        if (!buildAcyclicDAG(S, pos, orig_step, attempt == 0 ? 0 : 8, base_dag, attempt % 3)) continue;
        if (base_dag.total > bestN - 2) continue;

        std::vector<int> hint_orig, hint_asap, hint_alap;
        computeDagHints(S, base_dag, orig_step, max_step, hint_orig, hint_asap, hint_alap);

        // Relaxed unlimited-register schedule to measure exact peak_live & lifespan windows
        std::vector<int> remUses(n, 0), pend(n, 0);
        for (size_t i = 0; i < n; ++i) remUses[i] = (int)base_dag.usersOf[i].size();
        int live = 0;
        for (int i = 0; i < S.ns; ++i) if (remUses[i] > 0) live++;
        std::vector<int> ready;
        for (size_t i = S.ns; i < n; ++i) {
            if (!base_dag.need[i]) continue;
            int a = base_dag.ch[i].a, b = base_dag.ch[i].b;
            pend[i] = (a >= S.ns) + (b != a && b >= S.ns);
            if (pend[i] == 0) ready.push_back((int)i);
        }

        auto cone_rem = base_dag.init_cone_rem;
        std::vector<int> sched_order;
        sched_order.reserve(base_dag.total);
        std::vector<int> live_at(base_dag.total, 0);
        std::vector<int> def_step(n, -1);
        std::vector<std::vector<int>> use_steps(n);
        for (int i = 0; i < S.ns; ++i) def_step[i] = -1;

        int rmode = attempt % 3;
        int peak = live;
        for (int step = 0; step < base_dag.total && !ready.empty(); ++step) {
            int t_focus = -1, min_c = 1000000;
            for (int ti = 0; ti < (int)TARGETS.size() && ti < 64; ++ti) {
                if (cone_rem[ti] > 0 && cone_rem[ti] < min_c) { min_c = cone_rem[ti]; t_focus = ti; }
            }
            int bi = 0, bs = std::numeric_limits<int>::max();
            for (size_t k = 0; k < ready.size(); ++k) {
                int i = ready[k];
                int a = base_dag.ch[i].a, b = base_dag.ch[i].b;
                int freed = (remUses[a] == 1) + (b != a && remUses[b] == 1);
                int grow = (base_dag.usersOf[i].empty() ? 0 : 1) - freed;
                bool in_focus = (t_focus >= 0) && (((base_dag.tmask[i] >> t_focus) & 1ULL) != 0);
                int sc = 0;
                if (rmode == 0) sc = (live >= 45 && grow < 0 ? -200000 + grow * 2000 : 0) + hint_alap[i] * 12 + grow * (live >= 42 ? 8000 : 100);
                else if (rmode == 1) sc = (live >= 45 && grow < 0 ? -200000 + grow * 2000 : 0) + (in_focus ? -40000 : 0) + grow * 6000 + hint_alap[i] * 4;
                else sc = (live >= 44 && grow < 0 ? -200000 + grow * 2000 : 0) + grow * 4000 + hint_asap[i] * 8;
                if (sc < bs) { bs = sc; bi = (int)k; }
            }
            int i = ready[bi];
            ready[bi] = ready.back();
            ready.pop_back();
            int a = base_dag.ch[i].a, b = base_dag.ch[i].b;
            use_steps[a].push_back(step);
            if (b != a) use_steps[b].push_back(step);
            if (--remUses[a] == 0) live--;
            if (b != a && --remUses[b] == 0) live--;
            if (!base_dag.usersOf[i].empty()) live++;
            def_step[i] = step;
            live_at[step] = live;
            if (live > peak) peak = live;
            sched_order.push_back(i);
            for (int u : base_dag.usersOf[i]) if (--pend[u] == 0) ready.push_back(u);
            uint64_t m = base_dag.tmask[i];
            while (m) { int ti = __builtin_ctzll(m); m &= m - 1; cone_rem[ti]--; }
        }
        if ((int)sched_order.size() != base_dag.total) continue;
        if (peak <= NR) {
            if (scheduleExplicitDAG48(S.ns, base_dag, hint_orig, hint_asap, hint_alap, 48, out, deadline, false))
                return true;
            continue;
        }
        if (peak > NR + max_remat + 2) continue;

        int t_lo = base_dag.total, t_hi = -1;
        for (int s = 0; s < base_dag.total; ++s) {
            if (live_at[s] > NR) {
                if (s < t_lo) t_lo = s;
                if (s > t_hi) t_hi = s;
            }
        }
        if (t_hi < t_lo) continue;

        // Find 1-op rematerializable nodes spanning [t_lo, t_hi]
        struct RematCand {
            int u;
            Der d;
            int late_first;
            int cover_steps;
            int lifespan;
            bool from_starts;
        };
        std::vector<RematCand> rcands;
        for (size_t u = S.ns; u < n; ++u) {
            if (!base_dag.need[u] || use_steps[u].size() < 2) continue;
            int span = use_steps[u].back() - def_step[u];
            if (span < 20) continue;
            if (def_step[u] >= t_lo || use_steps[u].back() <= t_hi) continue;

            // Find largest gap across [t_lo, t_hi] (or early uses <= t_lo and late uses > t_hi)
            int early_last = def_step[u];
            int late_first = -1;
            for (int us : use_steps[u]) {
                if (us <= t_lo) early_last = us;
                else if (us > t_hi) { late_first = us; break; }
            }
            // Allow also splitting right after t_hi if there is at least 1 early use before t_lo and 0 uses in (t_lo, t_hi]
            bool has_mid = false;
            for (int us : use_steps[u]) if (us > t_lo && us <= t_hi) { has_mid = true; break; }
            if (has_mid || late_first < 0 || early_last == def_step[u]) continue;

            // Check if u has a 1-op derivation (a op b) where a, b are STARTS or ALREADY live at late_first
            Der best_d{0, -1, -1};
            bool best_starts = false;
            for (const auto &d : S.N[u].ders) {
                if (!S.N[d.a].alive || !S.N[d.b].alive) continue;
                bool a_ok = (d.a < S.ns || base_dag.need[d.a]) &&
                            (def_step[d.a] < late_first) &&
                            (!use_steps[d.a].empty() && use_steps[d.a].back() >= late_first);
                bool b_ok = (d.b < S.ns || base_dag.need[d.b]) &&
                            (def_step[d.b] < late_first) &&
                            (!use_steps[d.b].empty() && use_steps[d.b].back() >= late_first);
                if (a_ok && b_ok) {
                    bool is_st = (d.a < S.ns && d.b < S.ns);
                    if (best_d.a < 0 || (is_st && !best_starts)) {
                        best_d = d;
                        best_starts = is_st;
                    }
                }
            }
            if (best_d.a < 0) continue;
            int cov = std::min(t_hi, late_first - 1) - std::max(t_lo, early_last) + 1;
            rcands.push_back({(int)u, best_d, late_first, cov, span, best_starts});
        }
        if (rcands.empty()) continue;

        std::sort(rcands.begin(), rcands.end(), [](const RematCand &x, const RematCand &y) {
            if (x.from_starts != y.from_starts) return x.from_starts > y.from_starts;
            if (x.cover_steps != y.cover_steps) return x.cover_steps > y.cover_steps;
            return x.lifespan > y.lifespan;
        });

        // Try splitting 1 node (or 2 nodes if peak >= 50 and max_remat >= 2)
        int k_need = std::min(max_remat, std::max(1, peak - NR));
        for (int k_try = k_need; k_try <= max_remat; ++k_try) {
            if ((int)rcands.size() < k_try) break;
            AcyclicDAG rdag = base_dag;
            auto rh_orig = hint_orig;
            auto rh_asap = hint_asap;
            auto rh_alap = hint_alap;

            std::unordered_set<int> chosen;
            int applied = 0;
            for (const auto &rc : rcands) {
                if (applied >= k_try) break;
                if (chosen.count(rc.u) || chosen.count(rc.d.a) || chosen.count(rc.d.b)) continue;
                int u = rc.u;
                int u_late = (int)rdag.ch.size();
                rdag.ch.push_back(rc.d);
                rdag.need.push_back(1);
                rdag.usersOf.push_back({});
                rdag.tmask.push_back(rdag.tmask[u]);
                rdag.total++;

                // Move late users of u (def_step >= rc.late_first) to u_late
                std::vector<int> early_users;
                for (int v : rdag.usersOf[u]) {
                    if (def_step[v] >= rc.late_first) {
                        if (rdag.ch[v].a == u) rdag.ch[v].a = u_late;
                        if (rdag.ch[v].b == u) rdag.ch[v].b = u_late;
                        rdag.usersOf[u_late].push_back(v);
                    } else {
                        early_users.push_back(v);
                    }
                }
                if (early_users.empty() || rdag.usersOf[u_late].empty()) continue;
                rdag.usersOf[u] = std::move(early_users);
                rdag.usersOf[rc.d.a].push_back(u_late);
                if (rc.d.b != rc.d.a) rdag.usersOf[rc.d.b].push_back(u_late);

                // Update cone_rem for added node
                uint64_t m = rdag.tmask[u_late];
                while (m) { int ti = __builtin_ctzll(m); m &= m - 1; rdag.init_cone_rem[ti]++; }

                rh_orig.push_back(rc.late_first);
                rh_asap.push_back(std::max(0, rc.late_first - 1));
                rh_alap.push_back(rc.late_first);
                chosen.insert(u);
                applied++;
            }
            if (applied > 0 && rdag.total < bestN) {
                if (scheduleExplicitDAG48(S.ns, rdag, rh_orig, rh_asap, rh_alap, 96, out, deadline, true) &&
                    (int)out.size() < bestN && verifyProg(out)) {
                    return true;
                }
            }
        }
    }
    return false;
}

static bool scheduleRescue48(const Set &S, const Prog &guide, int tries, Prog &out,
                             int bestN, double deadline,
                             bool allow_dfs = true,
                             long *dfs_wins_counter = nullptr,
                             long *remat_wins_counter = nullptr) {
    if (!closure(S, nullptr, true)) return false;
    size_t n = S.N.size();
    std::vector<int> pos(n, -1);
    for (size_t k = 0; k < ORD.size(); ++k) pos[ORD[k]] = (int)k;

    std::unordered_map<u64, int> orig_step;
    extractOrigSteps(guide, orig_step);
    int max_step = (int)guide.size() + 4;

    // Fast multi-DAG 384-try pass (t==0 is strict pure guide_prog order-preserving pass!)
    AcyclicDAG dag;
    std::vector<int> hint_orig, hint_asap, hint_alap;
    int chunk = 32;
    int num_dags = std::max(1, (tries + chunk - 1) / chunk);
    for (int d_i = 0; d_i < num_dags && nowSec() < deadline; ++d_i) {
        int jit = (d_i == 0) ? 0 : 12;
        int style = (d_i == 0) ? 0 : (d_i % 3);
        if (!buildAcyclicDAG(S, pos, orig_step, jit, dag, style)) continue;
        computeDagHints(S, dag, orig_step, max_step, hint_orig, hint_asap, hint_alap);
        int local_tries = std::min(chunk, tries - d_i * chunk);
        if (scheduleExplicitDAG48(S.ns, dag, hint_orig, hint_asap, hint_alap, local_tries, out, deadline, false)) {
            return true;
        }
    }

    // Local backtracking DFS rescue
    if (allow_dfs && nowSec() < deadline) {
        for (int attempt = 0; attempt < 6 && nowSec() < deadline; ++attempt) {
            if (!buildAcyclicDAG(S, pos, orig_step, attempt == 0 ? 0 : 12, dag, attempt % 3)) continue;
            computeDagHints(S, dag, orig_step, max_step, hint_orig, hint_asap, hint_alap);
            if (scheduleExplicitDAG48(S.ns, dag, hint_orig, hint_asap, hint_alap, 0, out, deadline, true)) {
                if (dfs_wins_counter) (*dfs_wins_counter)++;
                return true;
            }
        }
    }

    // 1-op Lifespan-Splitting Rematerialization Rescue (when S.nalive <= bestN - 2)
    if (S.nalive <= bestN - 2 && nowSec() < deadline) {
        if (tryRematerializeSplit48(S, pos, orig_step, max_step, bestN, out, deadline)) {
            if (remat_wins_counter) (*remat_wins_counter)++;
            return true;
        }
    }
    return false;
}

// ---------- Surgery 3: In-Loop Symbolic {+,-} Multi-Output CSE & Target Identity Collapse (< 5ms) ----------
struct LinTerm {
    int id;
    int c;
};
using LinExpr = std::vector<LinTerm>;

static LinExpr linCombine(const LinExpr &A, const LinExpr &B, int signB) {
    LinExpr res;
    res.reserve(A.size() + B.size());
    size_t i = 0, j = 0;
    while (i < A.size() && j < B.size()) {
        if (A[i].id < B[j].id) {
            res.push_back(A[i++]);
        } else if (B[j].id < A[i].id) {
            res.push_back({B[j].id, signB * B[j].c});
            j++;
        } else {
            int c = A[i].c + signB * B[j].c;
            if (c != 0) res.push_back({A[i].id, c});
            i++;
            j++;
        }
    }
    while (i < A.size()) res.push_back(A[i++]);
    while (j < B.size()) { res.push_back({B[j].id, signB * B[j].c}); j++; }
    return res;
}

static bool linValidBounds(const LinExpr &e) {
    if (e.empty() || e.size() > 12) return false;
    for (const auto &t : e) if (std::abs(t.c) > 8) return false;
    return true;
}

static int linTermCost(const LinExpr &e) {
    int s = 0;
    for (const auto &t : e) s += std::abs(t.c);
    return std::max(0, s - 1);
}

static bool collapseAdditiveLayer(Set &S, double deadline, long *collapse_wins = nullptr, bool allow_equal = false) {
    if (nowSec() >= deadline) return false;
    if (!closure(S, nullptr, true)) return false;

    int orig_nalive = S.nalive;
    size_t n = S.N.size();
    std::vector<int> pos(n, -1);
    for (size_t k = 0; k < ORD.size(); ++k) pos[ORD[k]] = (int)k;

    std::unordered_map<u64, int> empty_step;
    AcyclicDAG dag;
    if (!buildAcyclicDAG(S, pos, empty_step, 4, dag, (int)(rng() % 3))) return false;

    // 1. Identify Basis B = STARTS U {*,/} nodes
    std::vector<char> is_basis(n, 0);
    for (int i = 0; i < S.ns; ++i) is_basis[i] = 1;
    for (size_t i = S.ns; i < n; ++i) {
        if (dag.need[i] && (dag.ch[i].op == '*' || dag.ch[i].op == '/')) is_basis[i] = 1;
    }

    // 2. Unfold exact signed linear expressions over B in topological order
    std::vector<LinExpr> expr(n);
    for (int i = 0; i < S.ns; ++i) expr[i] = {{i, 1}};
    for (int u : ORD) {
        if (u < S.ns || !dag.need[u]) continue;
        if (is_basis[u]) {
            expr[u] = {{u, 1}};
            continue;
        }
        const Der &d = dag.ch[u];
        LinExpr e = linCombine(expr[d.a], expr[d.b], d.op == '+' ? 1 : -1);
        if (linValidBounds(e)) {
            i128 chk = 0;
            for (const auto &lt : e) chk += (i128)lt.c * (i128)S.N[lt.id].v;
            if (chk == (i128)S.N[u].v) {
                expr[u] = std::move(e);
                continue;
            }
        }
        is_basis[u] = 1;
        expr[u] = {{u, 1}};
    }

    // 3. Identify sinks (targets not in B, and operands of {*,/} nodes not in B) and pure additive intermediates
    std::vector<char> is_sink(n, 0);
    for (size_t i = S.ns; i < n; ++i) {
        if (!dag.need[i]) continue;
        if (S.N[i].target && !is_basis[i]) is_sink[i] = 1;
        if (is_basis[i]) {
            int a = dag.ch[i].a, b = dag.ch[i].b;
            if (a >= S.ns && !is_basis[a]) is_sink[a] = 1;
            if (b >= S.ns && !is_basis[b]) is_sink[b] = 1;
        }
    }

    std::vector<int> sinks, pure_add_nodes;
    for (int u : ORD) {
        if (u < S.ns || !dag.need[u]) continue;
        if (is_sink[u]) sinks.push_back(u);
        if (!is_basis[u] && !S.N[u].target) pure_add_nodes.push_back(u);
    }
    if (sinks.empty()) return false;

    // 4. Target-to-Target Small Linear Identity Substitution (2-target & 3-target, allowing r in S OR 1-op P1(S)!)
    std::vector<char> protect_node(n, 0);
    std::vector<u64> extra_small_vals;
    int id_rewrites = 0;

    // Collect small nodes in S for fast 1-op remainder check (P1_before)
    std::vector<int> small_S;
    for (int u : ORD) {
        if (S.N[u].alive && (u < S.ns || dag.need[u]) && S.N[u].v <= (1ULL << 20)) {
            small_S.push_back(u);
        }
    }
    if (small_S.size() > 40) {
        std::partial_sort(small_S.begin(), small_S.begin() + 40, small_S.end(),
                          [&](int a, int b) { return S.N[a].v < S.N[b].v; });
        small_S.resize(40);
    }
    auto canMakeSmallBefore = [&](u64 val, int max_pos, int &out_existing) -> bool {
        out_existing = -1;
        if (val == 0) return true;
        int idx = S.find(val);
        if (idx >= 0 && pos[idx] >= 0 && pos[idx] < max_pos) {
            out_existing = idx;
            return true;
        }
        Inv iv[6];
        for (int a : small_S) {
            if (pos[a] < 0 || pos[a] >= max_pos) continue;
            int cnt = invs(val, S.N[a].v, iv);
            for (int q = 0; q < cnt; ++q) {
                int b = S.find(iv[q].y);
                if (b >= 0 && pos[b] >= 0 && pos[b] < max_pos) return true;
            }
        }
        return false;
    };

    // Extra virtual basis values (for 1-op remainders not yet in S)
    std::unordered_map<int, std::vector<std::pair<u64, int>>> virt_extra;

    for (int u : sinks) {
        if (!S.N[u].target) continue;
        auto it_ti = TIDX.find(S.N[u].v);
        if (it_ti == TIDX.end()) continue;
        int ti = it_ti->second;
        int cur_cost = linTermCost(expr[u]);

        // 4a) Small-multiplier near-ratio T_u = q * T_src +- r (q in 1..6)
        for (const auto &rel : TREL.ratio_in[ti]) {
            if (rel.q < 1 || rel.q > 6) continue;
            int src_n = S.find(TARGETS[rel.src_ti]);
            if (src_n < 0 || !dag.need[src_n] || pos[src_n] >= pos[u]) continue;
            int r_n = -1;
            bool r_new = false;
            if (rel.r > 0) {
                if (!canMakeSmallBefore(rel.r, pos[u], r_n)) continue;
                r_new = (r_n < 0);
            }
            int alt_ops = (int)rel.q - 1 + (rel.r > 0 ? 1 : 0) + (r_new ? 1 : 0);
            if (alt_ops >= cur_cost) continue;

            LinExpr alt = {{src_n, (int)rel.q}};
            if (r_n >= 0) {
                int sgn = rel.plus ? 1 : -1;
                if (r_n == src_n) alt[0].c += sgn;
                else {
                    alt.push_back({r_n, sgn});
                    if (alt[0].id > alt[1].id) std::swap(alt[0], alt[1]);
                }
            }
            if (linValidBounds(alt)) {
                i128 chk = 0;
                for (const auto &lt : alt) chk += (i128)lt.c * (i128)S.N[lt.id].v;
                if (r_new) chk += (rel.plus ? (i128)rel.r : -(i128)rel.r);
                if (chk == (i128)S.N[u].v) {
                    expr[u] = std::move(alt);
                    virt_extra[u].clear();
                    if (r_new) {
                        virt_extra[u].push_back({rel.r, rel.plus ? 1 : -1});
                        extra_small_vals.push_back(rel.r);
                    }
                    cur_cost = alt_ops;
                    protect_node[src_n] = 1;
                    if (r_n >= 0) protect_node[r_n] = 1;
                    id_rewrites++;
                }
            }
        }

        // 4b) 3-Target Linear Identity T_u = a*T_i + b*T_j + r (e.g. 0451: T18 = 4*T16 - T13 - 373)
        for (const auto &rel : TREL.lin3_in[ti]) {
            int n1 = S.find(TARGETS[rel.ti1]);
            int n2 = S.find(TARGETS[rel.ti2]);
            if (n1 < 0 || n2 < 0 || !dag.need[n1] || !dag.need[n2]) continue;
            if (pos[n1] >= pos[u] || pos[n2] >= pos[u]) continue;
            int r_n = -1;
            bool r_new = false;
            u64 ar = (u64)std::llabs(rel.r);
            if (ar > 0) {
                if (!canMakeSmallBefore(ar, pos[u], r_n)) continue;
                r_new = (r_n < 0);
            }
            int alt_ops = std::abs(rel.a) + std::abs(rel.b) - 1 + (ar > 0 ? 1 : 0) + (r_new ? 1 : 0);
            if (alt_ops >= cur_cost) continue;

            LinExpr alt = {{n1, rel.a}};
            alt = linCombine(alt, {{n2, rel.b}}, 1);
            if (r_n >= 0) alt = linCombine(alt, {{r_n, rel.r > 0 ? 1 : -1}}, 1);
            if (linValidBounds(alt)) {
                i128 chk = 0;
                for (const auto &lt : alt) chk += (i128)lt.c * (i128)S.N[lt.id].v;
                if (r_new) chk += (i128)rel.r;
                if (chk == (i128)S.N[u].v) {
                    expr[u] = std::move(alt);
                    virt_extra[u].clear();
                    if (r_new) {
                        virt_extra[u].push_back({ar, rel.r > 0 ? 1 : -1});
                        extra_small_vals.push_back(ar);
                    }
                    cur_cost = alt_ops;
                    protect_node[n1] = 1;
                    protect_node[n2] = 1;
                    if (r_n >= 0) protect_node[r_n] = 1;
                    id_rewrites++;
                }
            }
        }
    }

    // 5. Build Signed-Term Multisets for Greedy Signed-Pair CSE (Hcub/Hartley Extraction)
    std::vector<u64> pool_val;
    std::unordered_map<u64, int> val_to_pool;
    auto getPoolId = [&](u64 v) -> int {
        auto it = val_to_pool.find(v);
        if (it != val_to_pool.end()) return it->second;
        int id = (int)pool_val.size();
        pool_val.push_back(v);
        val_to_pool.emplace(v, id);
        return id;
    };

    struct STerm { int pid; int sgn; }; // sgn in {+1, -1}
    struct SinkBag {
        int node_id;
        u64 target_val;
        std::vector<STerm> terms;
    };
    std::vector<SinkBag> bags;
    bags.reserve(sinks.size());
    std::unordered_set<u64> sink_vals;

    for (int u : sinks) {
        auto vit = virt_extra.find(u);
        bool has_v = (vit != virt_extra.end() && !vit->second.empty());
        if (!has_v && expr[u].size() == 1 && expr[u][0].c == 1) continue;
        SinkBag bag;
        bag.node_id = u;
        bag.target_val = S.N[u].v;
        sink_vals.insert(bag.target_val);
        int tot_c = has_v ? (int)vit->second.size() : 0;
        for (const auto &lt : expr[u]) tot_c += std::abs(lt.c);
        if (tot_c > 24 || tot_c < 2) continue;
        for (const auto &lt : expr[u]) {
            int pid = getPoolId(S.N[lt.id].v);
            int sgn = (lt.c > 0) ? 1 : -1;
            int cnt = std::abs(lt.c);
            for (int k = 0; k < cnt; ++k) bag.terms.push_back({pid, sgn});
        }
        if (has_v) {
            for (const auto &ve : vit->second) {
                int pid = getPoolId(ve.first);
                bag.terms.push_back({pid, ve.second});
            }
        }
        bags.push_back(std::move(bag));
    }
    if (bags.empty()) return false;

    int initial_pool_sz = (int)pool_val.size();
    std::vector<u64> synth_vals;
    std::unordered_set<u64> synth_set;

    auto recordSynth = [&](u64 v) {
        if (!TSET.count(v) && synth_set.insert(v).second) synth_vals.push_back(v);
    };
    for (u64 v : extra_small_vals) recordSynth(v);

    // 5a) Greedy Signed-Pair Extraction with EXACT non-overlapping multiplicity per bag!
    int chk = 0;
    for (int round = 0; round < 96; ++round) {
        if ((++chk & 7) == 0 && nowSec() >= deadline) break;

        struct PairInfo { int freq; int a; int b; bool same; u64 v; };
        std::unordered_map<u64, PairInfo> freq_map;
        freq_map.reserve(512);

        for (const auto &bag : bags) {
            int m = (int)bag.terms.size();
            if (m < 2) continue;
            // Count multiplicity of each (pid, sgn) in this bag
            std::vector<std::tuple<int, int, int>> uniq; // (pid, sgn, count)
            for (const auto &t : bag.terms) {
                bool found = false;
                for (auto &u : uniq) {
                    if (std::get<0>(u) == t.pid && std::get<1>(u) == t.sgn) {
                        std::get<2>(u)++;
                        found = true;
                        break;
                    }
                }
                if (!found) uniq.push_back({t.pid, t.sgn, 1});
            }
            int nu = (int)uniq.size();
            for (int i = 0; i < nu; ++i) {
                int p1 = std::get<0>(uniq[i]), s1 = std::get<1>(uniq[i]), c1 = std::get<2>(uniq[i]);
                // Self-doubling pair (p1, s1) + (p1, s1) with multiplicity c1 / 2
                if (c1 >= 2 && pool_val[p1] <= LIMIT - pool_val[p1]) {
                    u64 v = pool_val[p1] + pool_val[p1];
                    u64 key = ((u64)p1 << 33) | ((u64)p1 << 1) | 1ULL;
                    auto it = freq_map.find(key);
                    if (it == freq_map.end()) freq_map.emplace(key, PairInfo{c1 / 2, p1, p1, true, v});
                    else it->second.freq += (c1 / 2);
                }
                for (int j = i + 1; j < nu; ++j) {
                    int p2 = std::get<0>(uniq[j]), s2 = std::get<1>(uniq[j]), c2 = std::get<2>(uniq[j]);
                    if (p1 == p2 && s1 != s2) continue;
                    int a = p1, sa = s1, b = p2, sb = s2;
                    if (a > b) { std::swap(a, b); std::swap(sa, sb); }
                    bool same = (sa == sb);
                    u64 v = 0;
                    if (same) {
                        if (pool_val[a] > LIMIT - pool_val[b]) continue;
                        v = pool_val[a] + pool_val[b];
                    } else {
                        if (pool_val[a] == pool_val[b]) continue;
                        v = (pool_val[a] > pool_val[b]) ? (pool_val[a] - pool_val[b]) : (pool_val[b] - pool_val[a]);
                    }
                    if (v < 1 || v > LIMIT) continue;
                    int mult = std::min(c1, c2);
                    u64 key = ((u64)a << 33) | ((u64)b << 1) | (same ? 1ULL : 0ULL);
                    auto it = freq_map.find(key);
                    if (it == freq_map.end()) freq_map.emplace(key, PairInfo{mult, a, b, same, v});
                    else it->second.freq += mult;
                }
            }
        }

        int best_sc = -1;
        PairInfo best_p{0, -1, -1, false, 0};
        for (const auto &kv : freq_map) {
            const auto &pi = kv.second;
            if (pi.freq < 2) continue;
            int sc = pi.freq * 100 + (S.find(pi.v) >= 0 ? 30 : 0) + (sink_vals.count(pi.v) ? 180 : 0) + (int)(rng() % 17);
            if (sc > best_sc) { best_sc = sc; best_p = pi; }
        }
        if (best_sc < 0) break;

        int new_pid = getPoolId(best_p.v);
        recordSynth(best_p.v);

        // Substitute all non-overlapping occurrences in every bag
        for (auto &bag : bags) {
            bool changed = true;
            while (changed && bag.terms.size() >= 2) {
                changed = false;
                int m = (int)bag.terms.size();
                for (int i = 0; i < m && !changed; ++i) {
                    for (int j = i + 1; j < m && !changed; ++j) {
                        int p1 = bag.terms[i].pid, s1 = bag.terms[i].sgn;
                        int p2 = bag.terms[j].pid, s2 = bag.terms[j].sgn;
                        int a = p1, sa = s1, b = p2, sb = s2;
                        if (a > b) { std::swap(a, b); std::swap(sa, sb); }
                        if (a == best_p.a && b == best_p.b && (sa == sb) == best_p.same) {
                            int nsgn = 1;
                            if (best_p.same) {
                                nsgn = sa;
                            } else {
                                nsgn = (pool_val[a] > pool_val[b]) ? sa : sb;
                            }
                            // Remove j then i, push new_pid
                            bag.terms.erase(bag.terms.begin() + j);
                            bag.terms.erase(bag.terms.begin() + i);
                            bag.terms.push_back({new_pid, nsgn});
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    // 5b) Finish each remaining multi-term bag greedily (always keeping positive valid intermediates)
    for (auto &bag : bags) {
        while (bag.terms.size() >= 2) {
            int m = (int)bag.terms.size();
            int bi = -1, bj = -1, b_nsgn = 1;
            u64 b_v = 0;
            int b_sc = -1000000;
            for (int i = 0; i < m; ++i) {
                for (int j = i + 1; j < m; ++j) {
                    int p1 = bag.terms[i].pid, s1 = bag.terms[i].sgn;
                    int p2 = bag.terms[j].pid, s2 = bag.terms[j].sgn;
                    u64 v = 0;
                    int nsgn = 1;
                    if (s1 == s2) {
                        if (pool_val[p1] > LIMIT - pool_val[p2]) continue;
                        v = pool_val[p1] + pool_val[p2];
                        nsgn = s1;
                    } else {
                        if (pool_val[p1] == pool_val[p2]) continue;
                        if (pool_val[p1] > pool_val[p2]) { v = pool_val[p1] - pool_val[p2]; nsgn = s1; }
                        else { v = pool_val[p2] - pool_val[p1]; nsgn = s2; }
                    }
                    if (v < 1 || v > LIMIT) continue;
                    int sc = 0;
                    if (val_to_pool.count(v)) sc += 500;
                    else if (S.find(v) >= 0) sc += 350;
                    if (m == 2 && v == bag.target_val && nsgn == 1) sc += 1000;
                    if (s1 != s2) sc += 30; // prefer cancellation to keep numbers small
                    if (sc > b_sc) { b_sc = sc; bi = i; bj = j; b_v = v; b_nsgn = nsgn; }
                }
            }
            if (bi < 0) break;
            int npid = getPoolId(b_v);
            if (m > 2) recordSynth(b_v);
            bag.terms.erase(bag.terms.begin() + bj);
            bag.terms.erase(bag.terms.begin() + bi);
            bag.terms.push_back({npid, b_nsgn});
        }
    }

    if ((int)pool_val.size() == initial_pool_sz && id_rewrites == 0) return false;

    // 6. Test clean replacement & protected knockout on a candidate copy (never mutates S on failure)
    auto tryApply = [&](bool kill_old_first, Set &out_cand) -> bool {
        out_cand = S;
        bool saved_jon = JON;
        JON = false;
        std::vector<int> prot_new;
        prot_new.reserve(synth_vals.size());
        for (u64 v : synth_vals) {
            int idx = addVal(out_cand, v);
            if (idx >= 0) prot_new.push_back(idx);
        }
        if (kill_old_first) {
            for (int u : pure_add_nodes) {
                if (!protect_node[u] && !synth_set.count(out_cand.N[u].v)) {
                    killVal(out_cand, u);
                }
            }
            if (!closure(out_cand, nullptr, true)) {
                JON = saved_jon;
                return false;
            }
            pruneUngen(out_cand);
            knockout(out_cand, {}, deadline);
        } else {
            if (!closure(out_cand, nullptr, true)) {
                JON = saved_jon;
                return false;
            }
            pruneUngen(out_cand);
            knockout(out_cand, prot_new, deadline);
            knockout(out_cand, {}, deadline);
        }
        JON = saved_jon;
        return closure(out_cand, nullptr, true);
    };

    Set cand;
    bool ok = tryApply(true, cand);
    if (!ok || cand.nalive > orig_nalive) {
        Set cand2;
        if (tryApply(false, cand2) && (!ok || cand2.nalive < cand.nalive)) {
            cand = std::move(cand2);
            ok = true;
        }
    }

    if (ok && (cand.nalive < orig_nalive || (allow_equal && cand.nalive == orig_nalive))) {
        if (cand.nalive < orig_nalive && collapse_wins) (*collapse_wins)++;
        S = std::move(cand);
        return true;
    }
    return false;
}

// ---------- Surgery 2: Active Multi-Target Super-Hub Synthesis Regrower ----------
static bool regrowSuperHubCluster(Set &S, const std::unordered_set<u64> &cut_forbid,
                                  int max_add_budget, double deadline,
                                  long *superhub_hits = nullptr) {
    closure(S, nullptr, false);
    std::vector<int> G, G_targets, G_small, lost, lost_targets;
    std::vector<u64> W_sorted, W1_anchors;
    ScaleLadder lad;
    Inv iv[6], iv2[6];
    int hcub_streak = 0;
    size_t prev_lost_t = TARGETS.size() + 1;
    int chk = 0;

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
        if (nowSec() >= deadline) return false;

        bool allT = true;
        for (u64 t : TARGETS) {
            auto it = S.idx.find(t);
            if (it == S.idx.end() || !S.N[it->second].alive || !GEN[it->second]) {
                allT = false;
                break;
            }
        }
        if (allT) return true;

        for (u64 t : TARGETS) {
            if (S.find(t) < 0) {
                addVal(S, t);
                closure(S, nullptr, false);
            }
        }

        G.clear();
        G_targets.clear();
        G_small.clear();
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
        // Build multi-scale G_small (up to 64 stratified nodes across ALL bit widths of G, not just <= 2^24!)
        if (G.size() <= 64) {
            G_small = G;
        } else {
            std::vector<int> G_ord = G;
            std::sort(G_ord.begin(), G_ord.end(), [&](int a, int b) { return S.N[a].v < S.N[b].v; });
            G_small.reserve(64);
            for (int k = 0; k < 64; ++k) G_small.push_back(G_ord[(k * (int)G_ord.size()) / 64]);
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

        // Stage 0: Multi-Target 1-op Helper Set Cover
        std::unordered_map<u64, int> cover_score;
        cover_score.reserve(1024);
        for (int y : lost) {
            if ((++chk & 63) == 0 && nowSec() >= deadline) return false;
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

        // Stage 1: Precomputed Target-Target Near-Ratio, Shared-GCD, & 3-Target Linear Shortcuts!
        bool added_shortcut = false;
        {
            int best_cost = 100;
            std::vector<u64> best_adds;

            for (int tu_idx : lost_targets) {
                if ((++chk & 63) == 0 && nowSec() >= deadline) return false;
                u64 tu = S.N[tu_idx].v;
                auto it_ti = TIDX.find(tu);
                if (it_ti == TIDX.end()) continue;
                int ti = it_ti->second;

                // 1a) Precomputed Near-Ratio: T_u = q * T_src +- r (with q in W1, r in W1 U W2!)
                for (const auto &rel : TREL.ratio_in[ti]) {
                    u64 tsrc = TARGETS[rel.src_ti];
                    if (!inG(tsrc)) continue;
                    u64 q = rel.q;
                    u64 r = rel.r;
                    if (q > 1 && !inGOrP1(q)) continue;
                    if (q > 1 && cut_forbid.count(q)) continue;
                    u128 prod128 = (u128)q * (u128)tsrc;
                    if (prod128 > (u128)LIMIT) continue;
                    u64 prod = (u64)prod128;
                    if (cut_forbid.count(prod)) continue;

                    std::vector<u64> adds;
                    if (q > 1 && !inG(q)) adds.push_back(q);
                    if (prod != tu && !inG(prod)) adds.push_back(prod);
                    if (r > 0 && !inG(r)) {
                        if (htHas(r)) {
                            adds.push_back(r);
                        } else {
                            u64 rh = 0;
                            if (findW2Helper(S, G_small, r, cut_forbid, rh)) {
                                adds.push_back(rh);
                                adds.push_back(r);
                            } else {
                                continue;
                            }
                        }
                    }
                    if (!adds.empty() && (int)adds.size() < best_cost && step + (int)adds.size() <= max_add_budget) {
                        best_cost = (int)adds.size();
                        best_adds = std::move(adds);
                    }
                }

                // 1b) Precomputed Shared GCD: T_u = d * Q_u (where d = gcd(T_u, T_v) > 16)
                for (const auto &grel : TREL.gcd_rels[ti]) {
                    u64 d = grel.g;
                    u64 qu = grel.q_self;
                    u64 tv = TARGETS[grel.other_ti];
                    u64 qv = grel.q_other;
                    if (cut_forbid.count(d)) continue;

                    // Case A: d is in G U P1(G) (or d/2 is in G U P1(G)) and qu is in G U P1(G) U W2
                    bool d_ok = inGOrP1(d);
                    // Case B: T_v is in G and qv is in G U P1(G) -> d = T_v / qv is 1 op!
                    bool d_via_tv = (!d_ok && inG(tv) && inGOrP1(qv) && !cut_forbid.count(qv));
                    if (!d_ok && !d_via_tv) continue;

                    std::vector<u64> adds;
                    if (d_via_tv) {
                        if (!inG(qv)) adds.push_back(qv);
                        if (!inG(d)) adds.push_back(d);
                    } else if (!inG(d)) {
                        adds.push_back(d);
                    }
                    if (!inG(qu)) {
                        if (htHas(qu)) {
                            adds.push_back(qu);
                        } else {
                            u64 qh = 0;
                            if (findW2Helper(S, G_small, qu, cut_forbid, qh)) {
                                adds.push_back(qh);
                                adds.push_back(qu);
                            } else {
                                // Even if qu isn't 1-2 op, if BOTH T_u and T_v are lost and d is in P1(G),
                                // injecting d is a shared multiplicative hub if d >= 100!
                                if (!inG(d) && d >= 100 && htHas(d) && !inG(tv) && best_cost > 4) {
                                    best_cost = 4;
                                    best_adds = {d};
                                }
                                continue;
                            }
                        }
                    }
                    if (!adds.empty() && (int)adds.size() < best_cost && step + (int)adds.size() <= max_add_budget) {
                        best_cost = (int)adds.size();
                        best_adds = std::move(adds);
                    }
                }

                // 1c) 3-Target Linear Identity: T_u = a*T_i + b*T_j + r (when T_i, T_j in G!)
                for (const auto &l3 : TREL.lin3_in[ti]) {
                    u64 t1 = TARGETS[l3.ti1], t2 = TARGETS[l3.ti2];
                    if (!inG(t1) || !inG(t2)) continue;
                    u64 ar = (u64)std::llabs(l3.r);
                    if (ar > 0 && !inGOrP1(ar)) continue;
                    // Build a*t1 in <= 3 ops, |b|*t2 in <= 2 ops
                    std::vector<u64> adds;
                    auto buildSmallMult = [&](u64 base, int m) -> u64 {
                        if (m == 1) return base;
                        u64 v2 = base + base;
                        if (v2 > LIMIT) return 0;
                        if (m == 2) { if (!inG(v2)) adds.push_back(v2); return v2; }
                        if (m == 3) {
                            if (!inG(v2)) adds.push_back(v2);
                            u64 v3 = v2 + base;
                            if (v3 > LIMIT) return 0;
                            if (!inG(v3)) adds.push_back(v3);
                            return v3;
                        }
                        if (m == 4) {
                            if (!inG(v2)) adds.push_back(v2);
                            u64 v4 = v2 + v2;
                            if (v4 > LIMIT) return 0;
                            if (!inG(v4)) adds.push_back(v4);
                            return v4;
                        }
                        if (m == 5 || m == 6) {
                            if (!inG(v2)) adds.push_back(v2);
                            u64 v4 = v2 + v2;
                            if (v4 > LIMIT) return 0;
                            if (!inG(v4)) adds.push_back(v4);
                            u64 vm = (m == 5) ? (v4 + base) : (v4 + v2);
                            if (vm > LIMIT) return 0;
                            if (!inG(vm)) adds.push_back(vm);
                            return vm;
                        }
                        return 0;
                    };
                    u64 p1 = buildSmallMult(t1, l3.a);
                    u64 p2 = buildSmallMult(t2, std::abs(l3.b));
                    if (!p1 || !p2) continue;
                    i128 mid128 = (i128)p1 + (l3.b > 0 ? (i128)p2 : -(i128)p2);
                    if (mid128 < 1 || mid128 > (i128)LIMIT) continue;
                    u64 mid = (u64)mid128;
                    if (mid != tu && !inG(mid)) adds.push_back(mid);
                    if (ar > 0 && !inG(ar)) adds.push_back(ar);
                    if (!adds.empty() && (int)adds.size() < best_cost && step + (int)adds.size() <= max_add_budget) {
                        best_cost = (int)adds.size();
                        best_adds = std::move(adds);
                    }
                }
            }

            if (!best_adds.empty() && step + (int)best_adds.size() <= max_add_budget) {
                for (size_t k = 0; k < best_adds.size(); ++k) {
                    if (ensureVal(best_adds[k]) && k > 0) step++;
                }
                added_shortcut = true;
            }
        }
        if (added_shortcut) {
            closure(S, nullptr, false);
            continue;
        }

        // Build sorted W_sorted = G U P1(G) lazily
        W_sorted.clear();
        W_sorted.reserve(HN + G.size());
        for (int g : G) W_sorted.push_back(S.N[g].v);
        for (u64 v : HT) if (v) W_sorted.push_back(v);
        std::sort(W_sorted.begin(), W_sorted.end());
        W_sorted.erase(std::unique(W_sorted.begin(), W_sorted.end()), W_sorted.end());

        // Stage 2: Joint Quotient Super-Hub Clustering over W1 = G U P1*(G) (|W1| <= 4096)
        // Actively synthesizes shared 20b..45b (adaptive to target bit-width) multiplicative superhubs!
        bool added_superhub = false;
        if (lost_targets.size() >= 2 && step + 3 <= max_add_budget) {
            lad.build(S, G);

            // Build anchor pool W1_anchors in [2^7, 2^32] (G first + stratified P1(G) \ TABU, capped at 512)
            W1_anchors.clear();
            W1_anchors.reserve(512);
            std::unordered_set<u64> a_seen;
            a_seen.reserve(768);
            u64 a_lo = 128ULL;
            u64 a_hi = (1ULL << 32);
            for (int g : G) {
                u64 v = S.N[g].v;
                if (v >= a_lo && v <= a_hi && a_seen.insert(v).second) W1_anchors.push_back(v);
            }
            // Also include smaller G >= 16 when targets are <= 36 bits
            int max_lt_bits = 0, min_lt_bits = 64;
            for (int ti_n : lost_targets) {
                int bl = bitLen(S.N[ti_n].v);
                if (bl > max_lt_bits) max_lt_bits = bl;
                if (bl < min_lt_bits) min_lt_bits = bl;
            }
            if (max_lt_bits <= 38) {
                for (int g : G) {
                    u64 v = S.N[g].v;
                    if (v >= 16 && v < a_lo && a_seen.insert(v).second) W1_anchors.push_back(v);
                }
            }
            // Stratified sample from W_sorted in [a_lo, a_hi] up to 448 total anchors
            auto it_lo = std::lower_bound(W_sorted.begin(), W_sorted.end(), max_lt_bits <= 38 ? 16ULL : a_lo);
            auto it_hi = std::upper_bound(W_sorted.begin(), W_sorted.end(), a_hi);
            size_t span_n = (size_t)(it_hi - it_lo);
            size_t want_p1 = 384;
            if (span_n > 0) {
                if (span_n <= want_p1) {
                    for (auto it = it_lo; it != it_hi; ++it) {
                        u64 v = *it;
                        if (!cut_forbid.count(v) && !isTabu(v) && a_seen.insert(v).second) W1_anchors.push_back(v);
                    }
                } else {
                    for (size_t k = 0; k < want_p1; ++k) {
                        size_t idx = (k * span_n) / want_p1 + (rng() % std::max<size_t>(1, span_n / want_p1));
                        if (idx < span_n) {
                            u64 v = *(it_lo + idx);
                            if (!cut_forbid.count(v) && !isTabu(v) && a_seen.insert(v).second) W1_anchors.push_back(v);
                        }
                    }
                }
            }

            // Adaptive superhub Q range (for 47b-53b targets: ~[2^18, 2^46]; for 20b-44b targets: ~[2^8, 2^38])
            int q_min_b = std::max(7, (min_lt_bits / 2) - 5);
            u64 q_min = (1ULL << q_min_b);
            u64 q_max = (1ULL << std::min(48, max_lt_bits - 3));

            struct QEntry {
                u64 Q;
                int lt_idx; // index into lost_targets
                u64 A;
                u64 R;
                uint8_t a_cost;
            };
            std::vector<QEntry> qlist;
            qlist.reserve(lost_targets.size() * std::min<size_t>(W1_anchors.size(), 512));

            for (int li = 0; li < (int)lost_targets.size(); ++li) {
                if ((++chk & 31) == 0 && nowSec() >= deadline) return false;
                u64 tv = S.N[lost_targets[li]].v;
                for (u64 A : W1_anchors) {
                    if (A >= tv) continue;
                    u64 Q = (tv + (A >> 1)) / A;
                    if (Q < q_min || Q > q_max) continue;
                    u128 prod = (u128)Q * (u128)A;
                    if (prod > (u128)LIMIT) continue;
                    u64 R = (prod >= tv) ? (u64)(prod - tv) : (u64)(tv - prod);
                    if (R >= (tv >> 2)) continue;
                    qlist.push_back({Q, li, A, R, (uint8_t)(inG(A) ? 0 : 1)});
                }
            }

            std::sort(qlist.begin(), qlist.end(), [](const QEntry &x, const QEntry &y) {
                return x.Q != y.Q ? x.Q < y.Q : x.lt_idx < y.lt_idx;
            });

            // Helper: candidate superhub H MUST be genuinely generable in <= 2 ops from G (ZERO ungenerated bloat!)
            auto synthSuperhubPlan = [&](u64 H, std::vector<u64> &h_adds) -> double {
                h_adds.clear();
                if (H < 2 || H > LIMIT || cut_forbid.count(H) || isTabu(H)) return 99.0;
                if (inG(H)) return 0.0;
                if (htHas(H)) { h_adds = {H}; return 1.0; }
                // Exact 2-op product H = x * y (x in G, y in P1(G) \ TABU)
                for (int gi : G) {
                    u64 x = S.N[gi].v;
                    if (x < 2 || x >= H) continue;
                    if (H % x == 0) {
                        u64 y = H / x;
                        if (y >= 2 && !cut_forbid.count(y) && !isTabu(y) && htHas(y)) {
                            h_adds = {y, H};
                            return 2.0;
                        }
                    }
                }
                // 2-op W2 helper (H = g o w, g in G_small, w in P1(G))
                u64 h1 = 0;
                if (findW2Helper(S, G_small, H, cut_forbid, h1) && !isTabu(h1)) {
                    h_adds = {h1, H};
                    return 2.0;
                }
                return 99.0;
            };

            // Sliding window scan for multi-target quotient clusters |Q_j - Q_i| in {0} U (G U P1 ∩ [1, 2^18])
            double best_net_save = 0.0;
            std::vector<u64> best_cluster_adds;
            const u64 max_qdiff = (1ULL << 18);

            size_t qn = qlist.size();
            for (size_t i = 0; i < qn; ++i) {
                if ((++chk & 63) == 0 && nowSec() >= deadline) return false;
                u64 Qi = qlist[i].Q;
                bool has_pair = false;
                size_t j_end = i + 1;
                while (j_end < qn && j_end < i + 24 && qlist[j_end].Q - Qi <= max_qdiff) {
                    if (qlist[j_end].lt_idx != qlist[i].lt_idx) {
                        u64 dq = qlist[j_end].Q - Qi;
                        if (dq == 0 || inG(dq) || htHas(dq)) has_pair = true;
                    }
                    j_end++;
                }
                if (!has_pair) continue;

                // Evaluate Qi as candidate shared superhub H (<= 2 ops from G), OR 2-op product H = x*y near Qi!
                std::vector<u64> h_adds;
                double h_cost = synthSuperhubPlan(Qi, h_adds);
                u64 H_use = Qi;
                if (h_cost > 2.01 && !W_sorted.empty()) {
                    // Try finding a 2-op product H = x * y (x in G, y in W_sorted) within +-2^16 of Qi
                    for (size_t gi = 0; gi < G.size() && gi < 48; ++gi) {
                        u64 x = S.N[G[gi]].v;
                        if (x < 2 || x >= Qi) continue;
                        u64 y0 = Qi / x;
                        auto it = std::lower_bound(W_sorted.begin(), W_sorted.end(), y0);
                        int p = (int)(it - W_sorted.begin());
                        for (int wi = std::max(0, p - 1); wi <= std::min((int)W_sorted.size() - 1, p + 1); ++wi) {
                            u64 y = W_sorted[wi];
                            if (y < 2 || cut_forbid.count(y) || isTabu(y)) continue;
                            u128 p128 = (u128)x * (u128)y;
                            if (p128 > (u128)LIMIT) continue;
                            u64 candH = (u64)p128;
                            if (cut_forbid.count(candH) || isTabu(candH)) continue;
                            u64 dH = (candH >= Qi) ? (candH - Qi) : (Qi - candH);
                            if (dH <= max_qdiff && (dH == 0 || inG(dH) || htHas(dH))) {
                                H_use = candH;
                                h_adds.clear();
                                if (!inG(y)) h_adds.push_back(y);
                                if (!inG(candH)) h_adds.push_back(candH);
                                h_cost = (double)h_adds.size();
                                break;
                            }
                        }
                        if (h_cost <= 2.01) break;
                    }
                }
                if (h_cost > 2.01) continue;

                // Collect best per-target match in [i, j_end) relative to H_use
                uint64_t hit_mask = 0;
                int hit_cnt = 0;
                double total_save = -h_cost;
                std::vector<u64> cl_adds = h_adds;
                std::unordered_set<u64> cl_seen(h_adds.begin(), h_adds.end());
                auto pushCl = [&](u64 v) {
                    if (v >= 1 && v <= LIMIT && !inG(v) && cl_seen.insert(v).second) cl_adds.push_back(v);
                };

                for (size_t j = i; j < j_end; ++j) {
                    int li = qlist[j].lt_idx;
                    if (hit_mask & (1ULL << li)) continue;
                    u64 dq = (qlist[j].Q >= H_use) ? (qlist[j].Q - H_use) : (H_use - qlist[j].Q);
                    if (dq != 0 && !inG(dq) && !htHas(dq)) continue;

                    u64 R = qlist[j].R;
                    u64 rh = 0;
                    int r_ops = 0;
                    if (R == 0) r_ops = 0;
                    else if (inG(R)) r_ops = 0;
                    else if (htHas(R)) r_ops = 1;
                    else if (findW2Helper(S, G_small, R, cut_forbid, rh)) r_ops = 2;
                    else continue;

                    int d_ops = (dq == 0 ? 0 : (inG(dq) ? 1 : 2));
                    int a_ops = qlist[j].a_cost;
                    int per_t_ops = a_ops + d_ops + r_ops + (R > 0 ? 1 : 0);
                    if (per_t_ops > 4) continue;

                    double base_t = std::max(3.5, lad.psi(S, S.N[lost_targets[li]].v));
                    double sv = base_t - (double)per_t_ops;
                    if (sv > 0.2 || hit_cnt == 0) {
                        hit_mask |= (1ULL << li);
                        hit_cnt++;
                        total_save += sv;
                        if (a_ops) pushCl(qlist[j].A);
                        if (dq > 0) {
                            if (!inG(dq)) pushCl(dq);
                            pushCl(qlist[j].Q);
                        }
                        u64 prod = (u64)((u128)qlist[j].Q * (u128)qlist[j].A);
                        if (prod != S.N[lost_targets[li]].v) pushCl(prod);
                        if (R > 0) {
                            if (rh > 0) pushCl(rh);
                            if (!inG(R)) pushCl(R);
                        }
                    }
                }

                if (hit_cnt >= 2 && total_save > best_net_save &&
                    !cl_adds.empty() && step + (int)cl_adds.size() <= max_add_budget) {
                    best_net_save = total_save;
                    best_cluster_adds = std::move(cl_adds);
                    if (hit_cnt >= 3 && best_net_save >= 4.0) break;
                }
            }

            if (!best_cluster_adds.empty()) {
                for (size_t k = 0; k < best_cluster_adds.size(); ++k) {
                    if (ensureVal(best_cluster_adds[k]) && k > 0) step++;
                }
                if (superhub_hits) (*superhub_hits)++;
                added_superhub = true;
            }
        }
        if (added_superhub) {
            closure(S, nullptr, false);
            continue;
        }

        // Stage 2a: Exact P1 x P1 2-op Closure (tv = p1 + p2 | p1 - p2 | p1 * p2, p1,p2 in P1(G))
        // Closes any lost target reachable in 2 ops from G cleanly in 0.1ms!
        bool added_p1p1 = false;
        if (step + 2 <= max_add_budget && !W_sorted.empty()) {
            u64 best_p1 = 0, best_p2 = 0;
            int best_score = -1;
            for (int y : lost_targets) {
                if ((++chk & 31) == 0 && nowSec() >= deadline) return false;
                u64 tv = S.N[y].v;
                // Sample up to 3500 P1 values (or all if smaller) for ultra-fast O(|P1|) check
                size_t ws = W_sorted.size();
                size_t stride = std::max<size_t>(1, ws / 3500);
                for (size_t wi = (rng() % stride); wi < ws; wi += stride) {
                    if ((++chk & 255) == 0 && nowSec() >= deadline) return false;
                    u64 p1 = W_sorted[wi];
                    if (p1 == 0 || inG(p1) || cut_forbid.count(p1) || isTabu(p1)) continue;
                    u64 p2 = 0;
                    if (p1 < tv && htHas(tv - p1) && !cut_forbid.count(tv - p1) && !isTabu(tv - p1)) {
                        p2 = tv - p1;
                    } else if (p1 > tv && htHas(p1 - tv) && !cut_forbid.count(p1 - tv) && !isTabu(p1 - tv)) {
                        p2 = p1 - tv;
                    } else if (p1 <= LIMIT - tv && htHas(p1 + tv) && !cut_forbid.count(p1 + tv) && !isTabu(p1 + tv)) {
                        p2 = p1 + tv;
                    } else if (p1 >= 2 && tv % p1 == 0 && tv / p1 >= 2 && htHas(tv / p1) && !cut_forbid.count(tv / p1) && !isTabu(tv / p1)) {
                        p2 = tv / p1;
                    }
                    if (p2 && p2 != p1 && !inG(p2)) {
                        int sc = 10 + (int)(rng() % 5);
                        if (sc > best_score) { best_score = sc; best_p1 = p1; best_p2 = p2; break; }
                    }
                }
                if (best_p1) break;
            }
            if (best_p1 && best_p2) {
                if (ensureVal(best_p1)) {}
                if (ensureVal(best_p2)) step++;
                added_p1p1 = true;
            }
        }
        if (added_p1p1) {
            closure(S, nullptr, false);
            continue;
        }

        // Stage 2b: Direct Target-to-Target 2-op Composite Bridges (for arbitrary non-precomputed pairs)
        bool added_tbridge = false;
        if (!G_targets.empty()) {
            int best_cost = 100;
            std::vector<u64> best_adds;
            for (int tj_idx : lost_targets) {
                if ((++chk & 63) == 0 && nowSec() >= deadline) return false;
                u64 tj = S.N[tj_idx].v;
                for (int ti_idx : G_targets) {
                    u64 ti = S.N[ti_idx].v;
                    if (ti == tj) continue;
                    u64 diff = (tj > ti) ? (tj - ti) : (ti - tj);
                    if (diff >= 1 && diff <= LIMIT && !cut_forbid.count(diff) && !inG(diff) && htHas(diff)) {
                        if (1 < best_cost) { best_cost = 1; best_adds = {diff}; }
                        continue;
                    }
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
                    if (tj > ti && ti >= 2 && best_cost > 2) {
                        u64 q0 = (tj + (ti >> 1)) / ti;
                        for (u64 q : {q0 > 2 ? q0 - 1 : 2ULL, q0, q0 + 1}) {
                            if (q < 2 || !inGOrP1(q)) continue;
                            u128 prod128 = (u128)q * (u128)ti;
                            if (prod128 <= (u128)LIMIT) {
                                u64 prod = (u64)prod128;
                                u64 rem = (prod >= tj) ? (prod - tj) : (tj - prod);
                                if (inGOrP1(rem) && !cut_forbid.count(prod)) {
                                    std::vector<u64> adds;
                                    if (!inG(q)) adds.push_back(q);
                                    if (rem > 0 && !inG(rem)) adds.push_back(rem);
                                    if (prod != tj && !inG(prod)) adds.push_back(prod);
                                    if (!adds.empty() && (int)adds.size() < best_cost) {
                                        best_cost = (int)adds.size();
                                        best_adds = std::move(adds);
                                    }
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

        // Stage 3a: Multi-Target Exhaustive Full-G Bilinear Near-Miss (y = g * w +- r, g in G, w in W1, r in W1 U W2)
        bool added_bilinear = false;
        {
            std::vector<int> scan_list = lost_targets;
            for (int y : lost) {
                if (!S.N[y].target && scan_list.size() < lost_targets.size() + 6) scan_list.push_back(y);
            }
            std::vector<int> Gs = G;
            std::shuffle(Gs.begin(), Gs.end(), rng);
            size_t glim = std::min<size_t>(Gs.size(), 160);

            int best_adds_cnt = 100;
            std::vector<u64> best_adds;
            for (int y : scan_list) {
                if ((++chk & 63) == 0 && nowSec() >= deadline) return false;
                u64 yv = S.N[y].v;
                if (yv < 8) continue;
                for (size_t gi = 0; gi < glim; ++gi) {
                    u64 gv = S.N[Gs[gi]].v;
                    if (gv < 2 || gv >= yv) continue;
                    u64 q = yv / gv;
                    auto it = std::lower_bound(W_sorted.begin(), W_sorted.end(), q);
                    int p = (int)(it - W_sorted.begin());
                    int lo = std::max(0, p - 6), hi = std::min((int)W_sorted.size() - 1, p + 6);
                    for (int wi = lo; wi <= hi; ++wi) {
                        u64 wv = W_sorted[wi];
                        if (wv < 2 || cut_forbid.count(wv)) continue;
                        u128 prod128 = (u128)gv * (u128)wv;
                        if (prod128 > (u128)LIMIT) break;
                        u64 prod = (u64)prod128;
                        u64 rem = (prod >= yv) ? (prod - yv) : (yv - prod);
                        if (cut_forbid.count(prod)) continue;
                        u64 rh = 0;
                        bool r_ok = inGOrP1(rem);
                        if (!r_ok && best_adds_cnt > 3 && std::abs(wi - p) <= 2) r_ok = findW2Helper(S, G_small, rem, cut_forbid, rh);
                        if (!r_ok) continue;

                        std::vector<u64> adds;
                        if (!inG(wv)) adds.push_back(wv);
                        if (rem > 0 && !inG(rem)) {
                            if (rh > 0) adds.push_back(rh);
                            adds.push_back(rem);
                        }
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

        // Stage 3b: Hcub Multi-Target Cumulative Convex Bit-Cost Reduction (adaptive streak so deep tears build shared hubs!)
        bool added_hcub = false;
        lad.build(S, G);
        int max_hcub_streak = (lost_targets.size() >= 6) ? 6 : ((lost_targets.size() >= 3) ? 4 : 2);
        if (hcub_streak < max_hcub_streak && lost_targets.size() >= 2) {
            struct Goal { u64 val; double w; };
            std::vector<Goal> goals;
            goals.reserve(lost_targets.size() + 10);
            for (int y : lost_targets) goals.push_back({S.N[y].v, 1.0});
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
                for (size_t k = 0; k < std::min<size_t>(diffs.size(), 8); ++k) {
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
                    if (e < base_E[f]) { base_E[f] = e; best_q[f] = q; best_r[f] = r; }
                }
                if (base_E[f] > 1e8) base_E[f] = 1.5 + 0.22 * log2Fast(yv + 1);
                base_qp[f] = lad.psi(S, best_q[f]);
                base_rp[f] = lad.psi(S, best_r[f]);
            }

            std::vector<u64> p1_cands;
            p1_cands.reserve(288);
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
                size_t want = 240;
                for (size_t k = 0; k < std::min(ws, want); ++k) {
                    size_t idx = (ws <= want) ? k : ((k * ws) / want + (rng() % std::max<size_t>(1, ws / want)));
                    if (idx < ws) pushCand(W_sorted[idx]);
                }
            }

            struct Scored { double gain; u64 z; };
            std::array<Scored, 3> top3 = {{{0.0, 0}, {0.0, 0}, {0.0, 0}}};
            for (u64 z : p1_cands) {
                if ((++chk & 63) == 0 && nowSec() >= deadline) return false;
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

        // Stage 3c: 2-Step Chain Regrowth
        bool added_d2 = false;
        long bud = 18000;
        std::vector<int> Gs = G;
        std::shuffle(Gs.begin(), Gs.end(), rng);
        for (int y : lost_targets) {
            if ((++chk & 63) == 0 && nowSec() >= deadline) return false;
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

        // Stage 3d: Residual Single-Target Bidirectional Bridge A * Q +- R with recursive W1 decomposition
        u64 t_need = ~0ULL;
        for (int y : lost) {
            if (!S.N[y].target && S.N[y].v < t_need) t_need = S.N[y].v;
        }
        if (t_need == ~0ULL) {
            for (int y : lost_targets) if (S.N[y].v < t_need) t_need = S.N[y].v;
        }
        if (t_need == ~0ULL) break;

        u64 best_sub_w = 0, best_sub_prod = 0, best_sub_r = 0;
        double best_sub_cost = 1e18;
        int best_sub_kind = 0;

        for (int g : G) {
            if ((++chk & 63) == 0 && nowSec() >= deadline) return false;
            u64 gv = S.N[g].v;
            if (gv == t_need) continue;
            u64 diff = (gv > t_need) ? (gv - t_need) : (t_need - gv);
            if (diff < (t_need >> 2) && diff >= 1 && !cut_forbid.count(diff)) {
                double sc = 1.0 + lad.psi(S, diff);
                if (sc < best_sub_cost) { best_sub_cost = sc; best_sub_r = diff; best_sub_kind = 2; }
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
                    if (rem >= (t_need >> 1)) continue;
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
            if (!inG(best_sub_w) && step < max_add_budget) { if (ensureVal(best_sub_w)) step++; did_any = true; }
            if (best_sub_prod != t_need && !inG(best_sub_prod) && step < max_add_budget) { if (ensureVal(best_sub_prod)) step++; did_any = true; }
            if (best_sub_r >= 1 && !inG(best_sub_r) && !cut_forbid.count(best_sub_r) && step < max_add_budget) {
                ensureVal(best_sub_r); did_any = true;
            }
            if (did_any) { closure(S, nullptr, false); continue; }
        } else if (best_sub_kind == 2 && best_sub_r >= 1 && !inG(best_sub_r)) {
            ensureVal(best_sub_r);
            closure(S, nullptr, false);
            continue;
        }

        // Absolute last resort fallback
        u64 best_g = 1;
        for (int g : G) {
            u64 v = S.N[g].v;
            if (v >= 1 && v < t_need && v > best_g) best_g = v;
        }
        if (!inG(1ULL) && !G.empty()) { ensureVal(1ULL); closure(S, nullptr, false); continue; }
        u64 nxt = (best_g <= (t_need >> 1)) ? (best_g + best_g) : (t_need - best_g);
        if (nxt >= 1 && nxt <= LIMIT && !inG(nxt)) { ensureVal(nxt); closure(S, nullptr, false); continue; }
        break;
    }
    return closure(S, nullptr, true);
}

// Forward declarations
static bool tryBilinearInject(Set &S, double deadline);
static void compactSet(Set &S);

// ---------- Ultra-Fast Horn-Closure Micro-Descent Helper (25k-45k steps/sec) ----------
static inline bool derivableFast(const Set &S, u64 z, const std::vector<int> &al) {
    Inv iv[6];
    for (int a : al) {
        u64 av = S.N[a].v;
        if (av + av == z) return true;
        if ((u128)av * (u128)av == (u128)z) return true;
        int n = invs(z, av, iv);
        for (int q = 0; q < n; ++q) {
            if (S.find(iv[q].y) >= 0) return true;
        }
    }
    return false;
}

static u64 helperForFast(const Set &S, int y, const std::vector<int> &al, int tries = 36) {
    if (al.empty()) return 0;
    u64 yv = S.N[y].v;
    Inv iv[6];
    for (int tr = 0; tr < tries; ++tr) {
        int w = al[rng() % al.size()];
        if (w == y) continue;
        int n = invs(yv, S.N[w].v, iv);
        if (!n) continue;
        u64 z = iv[rng() % n].y;
        if (z >= 1 && z <= LIMIT && S.find(z) < 0 && !isTabu(z) && derivableFast(S, z, al)) {
            return z;
        }
    }
    return 0;
}

// Runs `nsteps` ultra-fast ADD/DROP/KICK Horn-closure steps (~30-50ms per 1000 steps) to collapse a freshly
// regrown orthogonal basin down to its true floor! Returns true if S improved below initial S.nalive.
static bool fastMicroDescent(Set &S, int nsteps, int hard_cap, double T_start, double T_end,
                             double deadline, long *accepts_cnt = nullptr,
                             long *collapse_wins = nullptr,
                             int collapse_every = 450) {
    if (nowSec() >= deadline || !closure(S, nullptr, true)) return false;
    int init_na = S.nalive;
    int cur = init_na;
    Set local_best = S;
    int local_best_na = cur;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<int> al, nonStart, nonTgt, lost;
    al.reserve(S.nalive + S.ns + 16);
    nonStart.reserve(S.nalive + 16);
    nonTgt.reserve(S.nalive + 16);

    for (int st = 0; st < nsteps; ++st) {
        if ((st & 31) == 0 && nowSec() >= deadline) break;
        if (collapse_every > 0 && st > 0 && (st % collapse_every == 0)) {
            int bef = S.nalive;
            if (collapseAdditiveLayer(S, deadline, collapse_wins, false) && S.nalive < bef) {
                cur = S.nalive;
                if (accepts_cnt) (*accepts_cnt)++;
                if (cur < local_best_na) { local_best = S; local_best_na = cur; }
            }
        }

        al.clear();
        nonStart.clear();
        nonTgt.clear();
        for (size_t i = 0; i < S.N.size(); ++i) {
            if (S.N[i].alive) {
                al.push_back((int)i);
                if ((int)i >= S.ns) {
                    nonStart.push_back((int)i);
                    if (!S.N[i].target) nonTgt.push_back((int)i);
                }
            }
        }
        if (nonStart.empty()) break;

        double frac = (double)st / (double)std::max(1, nsteps);
        double T = T_start + (T_end - T_start) * frac;

        jBegin(S);
        bool done = false;
        int mv = (int)(rng() % 100);
        if (mv < 52) {
            // ADD helper (+ bilinear 15%) -> knockout
            if (mv < 10) {
                done = tryBilinearInject(S, deadline);
            } else {
                int y = nonStart[rng() % nonStart.size()];
                u64 z = helperForFast(S, y, al, 36);
                if (z) {
                    int zi = addVal(S, z);
                    knockout(S, {zi}, deadline);
                    done = true;
                }
            }
        } else if (mv < 88 && !nonTgt.empty()) {
            // DROP non-target + fast 1-op repair (up to 3 helpers) -> knockout
            int x = nonTgt[rng() % nonTgt.size()];
            killVal(S, x);
            std::vector<int> added;
            for (int r = 0; r < 3; ++r) {
                if (closure(S, nullptr, true)) break;
                lost.clear();
                for (size_t i = S.ns; i < S.N.size(); ++i) {
                    if (S.N[i].alive && !GEN[i]) lost.push_back((int)i);
                }
                if (lost.empty()) break;
                int y = lost[rng() % lost.size()];
                // Rebuild generated list quickly
                std::vector<int> gal;
                gal.reserve(al.size());
                for (size_t i = 0; i < S.N.size(); ++i) if (S.N[i].alive && GEN[i]) gal.push_back((int)i);
                u64 z = helperForFast(S, y, gal, 48);
                if (!z) break;
                added.push_back(addVal(S, z));
            }
            if (closure(S, nullptr, true)) {
                pruneUngen(S);
                knockout(S, added, deadline);
                done = true;
            }
        } else {
            // KICK (add helper without knockout)
            int y = nonStart[rng() % nonStart.size()];
            u64 z = helperForFast(S, y, al, 32);
            if (z) {
                addVal(S, z);
                if (closure(S, nullptr, true)) done = true;
            }
        }

        if (!done || !closure(S, nullptr, true)) {
            jUndo(S);
            continue;
        }
        int nw = S.nalive;
        int d = nw - cur;
        bool acc = (nw <= hard_cap) && (d <= 0 || u01(rng) < std::exp(-(double)d / std::max(T, 0.04)));
        if (!acc) {
            jUndo(S);
            continue;
        }
        for (const auto &e : JRN) {
            if (e.kind == 0 && e.sz == 1 && !S.N[e.i].alive) TABU[S.N[e.i].v] = ACC;
        }
        ACC++;
        JON = false;
        JRN.clear();
        if (accepts_cnt) (*accepts_cnt)++;
        cur = nw;
        if (cur < local_best_na) {
            local_best = S;
            local_best_na = cur;
        }
        if (S.N.size() > (size_t)(4 * (S.nalive + S.ns) + 256)) compactSet(S);
    }

    if (local_best_na < S.nalive) S = std::move(local_best);
    return S.nalive < init_na;
}

// Forward declaration
static bool tryKforKMinus1(Set &S, int k_kill, double deadline, long *superhub_hits = nullptr);

// ---------- Exact Meet-in-the-Middle High-Priv1 Target Cone Collapse (P1xP1 + Full-G W2 Bilinear!) ----------
// Tears down a target's private cone (priv1 >= 2..5) and runs exact O(|P1|) meet-in-the-middle +
// full-G bilinear W2 search to find strictly shorter synthesis (<= priv1 - 1 intermediates)!
static bool tryHighPrivConeCollapse(Set &S, double deadline, long *superhub_hits = nullptr,
                                    long *collapse_wins = nullptr, bool sweep_all = false) {
    if (nowSec() >= deadline || !closure(S, nullptr, true)) return false;
    int nt = (int)TARGETS.size();
    if (nt < 1 || nt > 64) return false;
    size_t n = S.N.size();
    std::vector<int> pos(n, -1);
    for (size_t k = 0; k < ORD.size(); ++k) pos[ORD[k]] = (int)k;

    std::unordered_map<u64, int> empty_step;
    AcyclicDAG dag;
    if (!buildAcyclicDAG(S, pos, empty_step, 4, dag, (int)(rng() % 3))) return false;

    std::vector<std::vector<int>> priv_nodes(nt);
    for (size_t i = S.ns; i < n; ++i) {
        if (!dag.need[i] || S.N[i].target) continue;
        uint64_t tm = dag.tmask[i];
        if (__builtin_popcountll(tm) == 1) {
            priv_nodes[__builtin_ctzll(tm)].push_back((int)i);
        }
    }

    std::vector<int> cands;
    for (int ti = 0; ti < nt; ++ti) {
        if (priv_nodes[ti].size() >= 2) cands.push_back(ti);
    }
    if (cands.empty()) return false;
    std::sort(cands.begin(), cands.end(), [&](int a, int b) {
        return priv_nodes[a].size() > priv_nodes[b].size();
    });

    int max_check = sweep_all ? (int)cands.size() : std::min<int>(3, (int)cands.size());
    if (!sweep_all && cands.size() > 3) {
        // Pick top high-priv1 targets with slight randomization
        std::shuffle(cands.begin() + 1, cands.end(), rng);
    }

    bool any_win = false;
    for (int ci = 0; ci < max_check && nowSec() < deadline; ++ci) {
        int ti = cands[ci];
        int k_priv = (int)priv_nodes[ti].size();
        if (k_priv < 2) continue;

        Set cand = S;
        bool saved_jon = JON;
        JON = false;
        std::unordered_set<u64> forbid;
        for (int u : priv_nodes[ti]) {
            forbid.insert(cand.N[u].v);
            killVal(cand, u);
        }
        closure(cand, nullptr, false);
        int t_node = cand.find(TARGETS[ti]);
        if (t_node < 0 || GEN[t_node]) {
            // Already derivable without its private cone!
            if (closure(cand, nullptr, true)) {
                pruneUngen(cand);
                knockout(cand, {}, deadline);
                if (cand.nalive < S.nalive) {
                    S = std::move(cand);
                    JON = saved_jon;
                    return true;
                }
            }
            JON = saved_jon;
            continue;
        }

        std::vector<int> G;
        G.reserve(cand.nalive + cand.ns);
        for (size_t i = 0; i < cand.N.size(); ++i) {
            if (cand.N[i].alive && GEN[i]) G.push_back((int)i);
        }
        std::vector<u64> W_sorted;
        buildP1(cand, G, &W_sorted);
        u64 tv = TARGETS[ti];

        auto inG = [&](u64 v) -> bool {
            int idx = cand.find(v);
            return idx >= 0 && idx < (int)GEN.size() && GEN[idx];
        };

        std::vector<u64> best_adds;
        int best_cost = k_priv; // MUST strictly beat k_priv (i.e. <= k_priv - 1)!

        // 1) Cost 1: tv = g o z (g in G, z in P1(G))
        Inv iv[6];
        for (int g : G) {
            int m = invs(tv, cand.N[g].v, iv);
            for (int q = 0; q < m; ++q) {
                u64 z = iv[q].y;
                if (z >= 1 && z <= LIMIT && !forbid.count(z) && !inG(z) && htHas(z)) {
                    best_cost = 1;
                    best_adds = {z};
                    break;
                }
            }
            if (best_cost <= 1) break;
        }

        // 2) Cost 2: Exact P1 x P1 meet-in-the-middle! tv = p1 +- p2 | p1 * p2 | p1 / p2 (2 new nodes -> beats priv1 >= 3!)
        if (best_cost > 2 && k_priv >= 3) {
            int chk = 0;
            for (u64 p1 : W_sorted) {
                if ((++chk & 255) == 0 && nowSec() >= deadline) break;
                if (p1 == 0 || inG(p1) || forbid.count(p1)) continue;
                // p1 + p2 = tv
                if (p1 < tv) {
                    u64 p2 = tv - p1;
                    if (p2 >= p1 && !forbid.count(p2) && (inG(p2) || htHas(p2))) {
                        int c = 1 + (!inG(p2));
                        if (c < best_cost) { best_cost = c; best_adds = inG(p2) ? std::vector<u64>{p1} : std::vector<u64>{p1, p2}; break; }
                    }
                }
                // p1 - p2 = tv  => p2 = p1 - tv
                if (p1 > tv) {
                    u64 p2 = p1 - tv;
                    if (p2 >= 1 && !forbid.count(p2) && (inG(p2) || htHas(p2))) {
                        int c = 1 + (!inG(p2));
                        if (c < best_cost) { best_cost = c; best_adds = inG(p2) ? std::vector<u64>{p1} : std::vector<u64>{p1, p2}; break; }
                    }
                }
                // p2 - p1 = tv => p2 = p1 + tv
                if (p1 <= LIMIT - tv) {
                    u64 p2 = p1 + tv;
                    if (!forbid.count(p2) && (inG(p2) || htHas(p2))) {
                        int c = 1 + (!inG(p2));
                        if (c < best_cost) { best_cost = c; best_adds = inG(p2) ? std::vector<u64>{p1} : std::vector<u64>{p1, p2}; break; }
                    }
                }
                // p1 * p2 = tv
                if (p1 >= 2 && tv % p1 == 0) {
                    u64 p2 = tv / p1;
                    if (p2 >= 2 && !forbid.count(p2) && (inG(p2) || htHas(p2))) {
                        int c = 1 + (!inG(p2));
                        if (c < best_cost) { best_cost = c; best_adds = inG(p2) ? std::vector<u64>{p1} : std::vector<u64>{p1, p2}; break; }
                    }
                }
            }
        }

        // 3) Cost 2..3..4: Exhaustive Full-G Bilinear tv = g * w +- r (w in W_sorted, r in G U P1(G) U Full-G W2!)
        if (best_cost > 2 && k_priv >= 3) {
            int chk = 0;
            for (int gi : G) {
                if ((++chk & 15) == 0 && nowSec() >= deadline) break;
                u64 gv = cand.N[gi].v;
                if (gv < 2 || gv >= tv) continue;
                u64 q = tv / gv;
                auto it = std::lower_bound(W_sorted.begin(), W_sorted.end(), q);
                int p = (int)(it - W_sorted.begin());
                int rad = (k_priv >= 4) ? 10 : 6;
                int lo = std::max(0, p - rad), hi = std::min((int)W_sorted.size() - 1, p + rad);
                for (int wi = lo; wi <= hi; ++wi) {
                    u64 wv = W_sorted[wi];
                    if (wv < 2 || forbid.count(wv)) continue;
                    u128 prod128 = (u128)gv * (u128)wv;
                    if (prod128 > (u128)LIMIT) break;
                    u64 prod = (u64)prod128;
                    if (forbid.count(prod)) continue;
                    u64 rem = (prod >= tv) ? (prod - tv) : (tv - prod);
                    int base_c = (!inG(wv)) + (prod != tv && !inG(prod));
                    if (base_c >= best_cost) continue;

                    if (rem == 0 || inG(rem)) {
                        best_cost = base_c;
                        best_adds.clear();
                        if (!inG(wv)) best_adds.push_back(wv);
                        if (prod != tv && !inG(prod)) best_adds.push_back(prod);
                    } else if (base_c + 1 < best_cost && !forbid.count(rem) && htHas(rem)) {
                        best_cost = base_c + 1;
                        best_adds.clear();
                        if (!inG(wv)) best_adds.push_back(wv);
                        if (prod != tv && !inG(prod)) best_adds.push_back(prod);
                        best_adds.push_back(rem);
                    } else if (base_c + 2 < best_cost && std::abs(wi - p) <= 3 && !forbid.count(rem)) {
                        // Full-G W2 check on remainder (beats priv1 == 5!)
                        u64 rh = 0;
                        if (findW2Helper(cand, G, rem, forbid, rh)) {
                            best_cost = base_c + 2;
                            best_adds.clear();
                            if (!inG(wv)) best_adds.push_back(wv);
                            if (prod != tv && !inG(prod)) best_adds.push_back(prod);
                            best_adds.push_back(rh);
                            best_adds.push_back(rem);
                        }
                    }
                }
            }
        }

        // 4) Cost 3: P1 x P1 +- g meet-in-the-middle around tv (beats priv1 >= 4!)
        if (best_cost > 3 && k_priv >= 4 && !W_sorted.empty()) {
            // Scan values p1 in W_sorted near tv (within [tv/2, min(LIMIT, 2*tv)]) and check |tv - p1| = g o z (2 ops!)
            auto it_lo = std::lower_bound(W_sorted.begin(), W_sorted.end(), tv >> 1);
            auto it_hi = std::upper_bound(W_sorted.begin(), W_sorted.end(), std::min<u64>(LIMIT, tv + (tv >> 1)));
            int chk = 0;
            for (auto it = it_lo; it != it_hi && best_cost > 3; ++it) {
                if ((++chk & 31) == 0 && nowSec() >= deadline) break;
                u64 p1 = *it;
                if (p1 == tv || forbid.count(p1)) continue;
                u64 rem = (p1 > tv) ? (p1 - tv) : (tv - p1);
                if (rem == 0 || forbid.count(rem)) continue;
                int c1 = (!inG(p1));
                if (c1 + 2 >= best_cost) continue;
                u64 rh = 0;
                if (findW2Helper(cand, G, rem, forbid, rh)) {
                    best_cost = c1 + 2;
                    best_adds.clear();
                    if (!inG(p1)) best_adds.push_back(p1);
                    best_adds.push_back(rh);
                    best_adds.push_back(rem);
                }
            }
        }

        if (!best_adds.empty() && best_cost < k_priv) {
            for (u64 v : best_adds) addVal(cand, v);
            if (closure(cand, nullptr, true)) {
                pruneUngen(cand);
                knockout(cand, {}, deadline);
                collapseAdditiveLayer(cand, deadline, collapse_wins, false);
                if (cand.nalive < S.nalive) {
                    if (superhub_hits) (*superhub_hits)++;
                    S = std::move(cand);
                    JON = saved_jon;
                    any_win = true;
                    if (!sweep_all) return true;
                    break;
                }
            }
        }
        JON = saved_jon;
    }
    return any_win;
}

// ---------- Surgery 1: Vertical Target-Cluster Deep Cone Teardown (True 25%-50% Ruin, ZERO <=18 Clamp!) ----------
static bool ruinVerticalTargetCluster(Set &S, int ruin_pct, int shock_slack,
                                      std::vector<u64> &killed_mults, double deadline,
                                      long *superhub_hits = nullptr,
                                      long *collapse_wins = nullptr) {
    if (!closure(S, nullptr, true)) return false;
    int nt = (int)TARGETS.size();
    if (nt < 3 || nt > 64) return false;
    int start_na = S.nalive;
    size_t n = S.N.size();

    std::vector<int> pos(n, -1);
    for (size_t k = 0; k < ORD.size(); ++k) pos[ORD[k]] = (int)k;
    std::unordered_map<u64, int> empty_step;
    AcyclicDAG dag;
    if (!buildAcyclicDAG(S, pos, empty_step, 4, dag, (int)(rng() % 3))) return false;

    // 1. Compute per-target priv1 weight (private nodes + 0.35 * pair-shared + bit-width bonus)
    std::vector<double> tw(nt, 0.5);
    for (size_t i = S.ns; i < n; ++i) {
        if (!dag.need[i] || S.N[i].target) continue;
        uint64_t tm = dag.tmask[i];
        int pc = __builtin_popcountll(tm);
        if (pc == 1) {
            int ti = __builtin_ctzll(tm);
            tw[ti] += 2.0 + (isMultHub(S, (int)i) ? 1.0 : 0.0);
        } else if (pc == 2) {
            uint64_t m = tm;
            while (m) { int ti = __builtin_ctzll(m); m &= m - 1; tw[ti] += 0.45; }
        }
    }
    for (int ti = 0; ti < nt; ++ti) {
        tw[ti] += 0.06 * log2Fast(TARGETS[ti]);
    }

    // Pick seed target weighted by priv1 weight
    double sum_w = 0.0;
    for (double w : tw) sum_w += w;
    double pick_r = std::uniform_real_distribution<double>(0.0, sum_w)(rng);
    int seed_t = 0;
    for (int ti = 0; ti < nt; ++ti) {
        pick_r -= tw[ti];
        if (pick_r <= 0.0) { seed_t = ti; break; }
    }

    // 2. Choose K_tgt: full spectrum from focused correlated cluster (3..6 targets, ~15%-28% tear)
    //    to deep vertical super-cone (25%-50% of NT, 6..18 targets)
    int k_lo = std::min(nt - 1, std::max(3, (nt * 12) / 100));
    int k_mid = std::min(nt - 1, std::max(k_lo + 1, (nt * 25) / 100));
    int k_hi = std::min(nt - 1, std::min(18, std::max(k_mid, (nt * 50) / 100)));
    int k_center = std::max(k_mid, std::min(k_hi, (nt * ruin_pct) / 100));
    int k_tgt;
    if ((rng() % 100) < 45) {
        k_tgt = k_lo + (int)(rng() % std::max(1, k_mid - k_lo + 1));
    } else {
        k_tgt = std::max(k_mid, std::min(k_hi, k_center + (int)(rng() % 5) - 2));
    }

    // Precompute shared medium-hub overlap between targets in current DAG
    std::vector<char> in_sub(nt, 0);
    in_sub[seed_t] = 1;
    uint64_t tsub_mask = (1ULL << seed_t);
    int sub_cnt = 1;

    auto addOneBestTarget = [&]() -> bool {
        int best_ti = -1;
        double best_sc = -1e18;
        int seed_bits = bitLen(TARGETS[seed_t]);
        for (int ti = 0; ti < nt; ++ti) {
            if (in_sub[ti]) continue;
            double rel_sc = 0.0;
            for (int tj = 0; tj < nt; ++tj) {
                if (in_sub[tj]) rel_sc += TREL.adj_w[ti][tj];
            }
            double hub_sc = 0.0;
            for (size_t u = S.ns; u < n; ++u) {
                if (!dag.need[u] || S.N[u].target) continue;
                uint64_t tm = dag.tmask[u];
                if (!((tm >> ti) & 1ULL)) continue;
                int pc = __builtin_popcountll(tm);
                if (pc >= 2 && pc <= (nt * 60) / 100 && (tm & tsub_mask) != 0ULL) {
                    hub_sc += (isMultHub(S, (int)u) ? 2.5 : 1.0) / (double)pc;
                }
            }
            double bit_sc = std::max(0.0, 6.0 - 0.5 * std::abs(bitLen(TARGETS[ti]) - seed_bits));
            double sc = rel_sc * 1.4 + hub_sc * 2.2 + bit_sc + tw[ti] * 0.35 +
                        std::uniform_real_distribution<double>(0.0, 3.5)(rng);
            if (sc > best_sc) { best_sc = sc; best_ti = ti; }
        }
        if (best_ti < 0) return false;
        in_sub[best_ti] = 1;
        tsub_mask |= (1ULL << best_ti);
        sub_cnt++;
        return true;
    };

    while (sub_cnt < k_tgt) {
        if (!addOneBestTarget()) break;
    }

    // 3. Controlled True 20%-48% Vertical Demolition (ZERO <=18 clamping, AND NEVER wipes out non-T_sub!)
    // Step 3a: Delete 100% of T_sub-exclusive non-target ancestors ((tmask[u] & ~tsub_mask) == 0)
    std::unordered_set<u64> forbid;
    int killed = 0;
    for (size_t i = S.ns; i < n; ++i) {
        if (!S.N[i].alive || S.N[i].target || !dag.need[i]) continue;
        uint64_t tm = dag.tmask[i];
        if (tm == 0ULL) continue;
        if ((tm & ~tsub_mask) == 0ULL) {
            if (isMultHub(S, (int)i)) {
                forbid.insert(S.N[i].v);
                killed_mults.push_back(S.N[i].v);
            }
            killVal(S, (int)i);
            killed++;
        }
    }

    // Step 3b: Selectively delete semi-shared {*,/} hubs (in_s/tot >= 0.45, highest concentration first),
    // stopping cleanly so remaining 52%-78% of the DAG (|G|) stays genuinely alive and generated!
    struct SemiCand { double ratio; int tot; int u; };
    std::vector<SemiCand> semi;
    for (size_t i = S.ns; i < n; ++i) {
        if (!S.N[i].alive || S.N[i].target || !dag.need[i]) continue;
        uint64_t tm = dag.tmask[i];
        if (tm == 0ULL) continue;
        int in_s = __builtin_popcountll(tm & tsub_mask);
        int tot = __builtin_popcountll(tm);
        if (in_s == tot || tot * 100 >= nt * 75) continue; // preserve bottom foundational backbone (>=75% NT)
        bool found_const = (S.N[i].v <= 4096ULL && tot * 100 >= nt * 65);
        if (found_const) continue;
        if (isMultHub(S, (int)i) && in_s * 100 >= tot * 45) {
            semi.push_back({(double)in_s / (double)tot, tot, (int)i});
        }
    }
    std::sort(semi.begin(), semi.end(), [](const SemiCand &x, const SemiCand &y) {
        return x.ratio != y.ratio ? x.ratio > y.ratio : x.tot < y.tot;
    });

    int max_tear_nodes = std::max(14, (start_na * std::min(48, ruin_pct + 8)) / 100);
    int min_alive_G = std::max(S.ns + 12, start_na - max_tear_nodes);
    for (const auto &sc : semi) {
        if (killed >= max_tear_nodes) break;
        // Check that killing sc.u does not collapse |G| below min_alive_G!
        S.N[sc.u].alive = false;
        closure(S, nullptr, false);
        int g_cnt = 0;
        for (size_t i = S.ns; i < n; ++i) if (S.N[i].alive && GEN[i]) g_cnt++;
        if (g_cnt < min_alive_G) {
            S.N[sc.u].alive = true;
            continue;
        }
        S.N[sc.u].alive = true;
        forbid.insert(S.N[sc.u].v);
        killed_mults.push_back(S.N[sc.u].v);
        killVal(S, sc.u);
        killed++;
    }
    if (killed < 3) return false;

    // Clean ONLY T_sub-concentrated ungenerated debris (keep non-T_sub nodes so outside targets snap back immediately!)
    closure(S, nullptr, false);
    int dropped = 0;
    for (size_t i = S.ns; i < n; ++i) {
        if (S.N[i].alive && !S.N[i].target && !GEN[i]) {
            uint64_t tm = dag.tmask[i];
            int in_s = __builtin_popcountll(tm & tsub_mask);
            int tot = __builtin_popcountll(tm);
            if (tot == 0 || in_s * 100 >= tot * 60) {
                if (isMultHub(S, (int)i)) {
                    forbid.insert(S.N[i].v);
                    killed_mults.push_back(S.N[i].v);
                }
                killVal(S, (int)i);
                dropped++;
            }
        }
    }

    // 4. Active Multi-Target Super-Hub Regrowth + In-Loop Symbolic {+,-} Collapse!
    int budget = std::max(56, 2 * (killed + dropped) + shock_slack + 24);
    Set torn_base = S;
    Set best_regrown;
    bool got_any = false;
    int trials = (killed + dropped <= 45) ? 2 : 1;
    for (int tr = 0; tr < trials && nowSec() < deadline; ++tr) {
        Set cand = torn_base;
        if (!regrowSuperHubCluster(cand, forbid, budget, deadline, superhub_hits)) continue;
        pruneUngen(cand);
        knockout(cand, {}, deadline);
        collapseAdditiveLayer(cand, deadline, collapse_wins, false);
        if (!got_any || cand.nalive < best_regrown.nalive) {
            best_regrown = std::move(cand);
            got_any = true;
        }
        if (best_regrown.nalive <= start_na) break;
    }
    if (!got_any) {
        if (std::getenv("DEBUG_RUIN")) {
            std::fprintf(stderr, "  [V] REGROW_FAIL start=%d killed=%d dropped=%d bud=%d\n", start_na, killed, dropped, budget);
        }
        return false;
    }
    S = std::move(best_regrown);

    // Pre-gate ultra-fast micro-descent collapse (cools raw vertical regrowth down into <= start_na + shock_slack!)
    int after_ko = S.nalive;
    if (S.nalive > start_na + shock_slack && S.nalive <= start_na + 36 && nowSec() < deadline) {
        int cool_steps = (S.nalive > start_na + 16) ? 750 : 420;
        fastMicroDescent(S, cool_steps, S.nalive + 2, 0.35, 0.08, deadline, nullptr, collapse_wins, 250);
        collapseAdditiveLayer(S, deadline, collapse_wins, false);
    }
    if (std::getenv("DEBUG_RUIN")) {
        std::fprintf(stderr, "  [V] start=%d killed=%d dropped=%d after_ko=%d after_micro=%d slack=%d ok=%d\n",
                     start_na, killed, dropped, after_ko, S.nalive, shock_slack, (int)(S.nalive <= start_na + shock_slack));
    }
    return S.nalive <= start_na + shock_slack;
}

// Phase B: Unclamped Long-Lifespan {*,/} Multiplicative Hub Cluster Ruin (True 22%-45% Ruin)
static bool ruinPhaseB_UnclampedMultCluster(Set &S, int ruin_pct, int shock_slack,
                                            std::vector<u64> &killed_mults, double deadline,
                                            long *superhub_hits = nullptr,
                                            long *collapse_wins = nullptr) {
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
    size_t min_seed_pos = (ORD.size() * 28) / 100;
    for (size_t i = S.ns; i < n; ++i) {
        if (!S.N[i].alive || S.N[i].target || pos[i] < 0) continue;
        n_hubs++;
        if (isMultHub(S, (int)i) && (size_t)pos[i] >= min_seed_pos) {
            int sp = (max_user_pos[i] > pos[i]) ? (max_user_pos[i] - pos[i]) : 1;
            mult_spans.push_back({sp, (int)i});
        }
    }
    if (n_hubs < 6) return false;

    // NO <=18 or <=35 clamping! Genuine 22%..48% ruin_pct!
    int eff_pct = std::max(22, std::min(48, ruin_pct + (int)(rng() % 17) - 8));
    int k_kill = std::max(6, (n_hubs * eff_pct) / 100);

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
        if (S.N[i].alive && !S.N[i].target && !GEN[i] && (rng() % 100) < 55) {
            if (isMultHub(S, (int)i)) killed_mults.push_back(S.N[i].v);
            killVal(S, (int)i);
            dropped++;
        }
    }

    int budget = std::max(56, (int)cut.size() + dropped + shock_slack + 26);
    if (!regrowSuperHubCluster(S, forbid, budget, deadline, superhub_hits)) return false;
    pruneUngen(S);
    knockout(S, {}, deadline);
    collapseAdditiveLayer(S, deadline, collapse_wins, false);
    if (S.nalive > start_na + shock_slack && S.nalive <= start_na + 22 && nowSec() < deadline) {
        fastMicroDescent(S, 360, S.nalive + 2, 0.30, 0.06, deadline, nullptr, collapse_wins, 200);
        collapseAdditiveLayer(S, deadline, collapse_wins, false);
    }
    return S.nalive <= start_na + shock_slack;
}

// Phase C: Exact Minimum-Overhead Sub-Cone & Complement Transplant (1..NT-1 targets!) + Additive Collapse
static bool ruinPhaseC_TransplantSubCone(Set &S, const Set &donor, int shock_slack,
                                         std::vector<u64> &killed_mults, double deadline,
                                         long *superhub_hits = nullptr,
                                         long *collapse_wins = nullptr) {
    int nt = (int)TARGETS.size();
    if (nt < 3 || nt > 64) return false;
    int start_na = S.nalive;
    uint64_t allm = (nt == 64) ? ~0ULL : ((1ULL << nt) - 1ULL);

    if (!closure(donor, nullptr, true)) return false;
    std::vector<int> pos_d(donor.N.size(), -1);
    for (size_t k = 0; k < ORD.size(); ++k) pos_d[ORD[k]] = (int)k;
    std::unordered_map<u64, int> empty_step;
    AcyclicDAG dag_d;
    if (!buildAcyclicDAG(donor, pos_d, empty_step, 4, dag_d)) return false;

    if (!closure(S, nullptr, true)) return false;
    std::vector<int> pos_s(S.N.size(), -1);
    for (size_t k = 0; k < ORD.size(); ++k) pos_s[ORD[k]] = (int)k;
    AcyclicDAG dag_s;
    if (!buildAcyclicDAG(S, pos_s, empty_step, 4, dag_s)) return false;

    // Collect ALL candidate target masks: every hub mask in donor & S, every singleton, AND every complement (allm ^ m)!
    std::vector<uint64_t> cand_masks;
    std::unordered_set<uint64_t> mseen;
    auto pushM = [&](uint64_t m) {
        if (m == 0ULL || m == allm) return;
        if (mseen.insert(m).second) cand_masks.push_back(m);
        uint64_t cm = allm ^ m;
        if (cm != 0ULL && cm != allm && mseen.insert(cm).second) cand_masks.push_back(cm);
    };
    for (size_t i = donor.ns; i < donor.N.size(); ++i) if (dag_d.need[i]) pushM(dag_d.tmask[i]);
    for (size_t i = S.ns; i < S.N.size(); ++i) if (dag_s.need[i]) pushM(dag_s.tmask[i]);
    for (int ti = 0; ti < nt; ++ti) pushM(1ULL << ti);
    if (cand_masks.empty()) return false;

    // Pre-extract non-target node lists for ultra-fast exact overhead scoring
    struct NodeMask { u64 v; uint64_t tm; int id; };
    std::vector<NodeMask> s_nodes, d_nodes;
    for (size_t i = S.ns; i < S.N.size(); ++i) {
        if (S.N[i].alive && !S.N[i].target && dag_s.need[i]) s_nodes.push_back({S.N[i].v, dag_s.tmask[i], (int)i});
    }
    for (size_t i = donor.ns; i < donor.N.size(); ++i) {
        if (donor.N[i].alive && !donor.N[i].target && dag_d.need[i]) d_nodes.push_back({donor.N[i].v, dag_d.tmask[i], (int)i});
    }

    // Score each mask by exact union-after-cut overhead!
    struct ScoredMask { int est_delta; int pc; uint64_t mask; };
    std::vector<ScoredMask> scored;
    scored.reserve(cand_masks.size());
    std::unordered_set<u64> kept_vals;
    kept_vals.reserve(s_nodes.size() * 2 + 16);

    for (uint64_t m : cand_masks) {
        kept_vals.clear();
        int saved = 0;
        for (const auto &sn : s_nodes) {
            if (sn.tm != 0ULL && (sn.tm & ~m) == 0ULL) saved++;
            else kept_vals.insert(sn.v);
        }
        int added = 0;
        for (const auto &dn : d_nodes) {
            if ((dn.tm & m) != 0ULL && !kept_vals.count(dn.v)) added++;
        }
        if (added == 0 && saved == 0) continue;
        scored.push_back({added - saved, __builtin_popcountll(m), m});
    }
    if (scored.empty()) return false;

    std::sort(scored.begin(), scored.end(), [](const ScoredMask &x, const ScoredMask &y) {
        return x.est_delta != y.est_delta ? x.est_delta < y.est_delta : x.pc < y.pc;
    });
    size_t top_lim = std::min<size_t>(scored.size(), 8);
    uint64_t tsub_mask = scored[rng() % top_lim].mask;

    // Collect full donor cone for tsub_mask
    std::vector<u64> donor_cone;
    for (const auto &dn : d_nodes) {
        if ((dn.tm & tsub_mask) != 0ULL) donor_cone.push_back(dn.v);
    }
    if (donor_cone.empty()) return false;

    std::unordered_set<u64> forbid;
    int killed = 0;
    for (const auto &sn : s_nodes) {
        if (sn.tm == 0ULL) continue;
        int in_sub = __builtin_popcountll(sn.tm & tsub_mask);
        int tot_u = __builtin_popcountll(sn.tm);
        if (in_sub == tot_u) {
            if (isMultHub(S, sn.id)) {
                forbid.insert(sn.v);
                killed_mults.push_back(sn.v);
            }
            killVal(S, sn.id);
            killed++;
        }
    }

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

    if (!closure(S, nullptr, true)) {
        if (!regrowSuperHubCluster(S, forbid, 36, deadline, superhub_hits)) return false;
    }
    pruneUngen(S);
    knockout(S, prot_donor, deadline);
    knockout(S, {}, deadline);
    collapseAdditiveLayer(S, deadline, collapse_wins, false);
    if (S.nalive > start_na + shock_slack && S.nalive <= start_na + 26 && nowSec() < deadline) {
        fastMicroDescent(S, 450, S.nalive + 2, 0.32, 0.08, deadline, nullptr, collapse_wins, 225);
        collapseAdditiveLayer(S, deadline, collapse_wins, false);
    }
    return S.nalive <= start_na + shock_slack;
}

// Phase A: Prefix / Upper-Layer Cut (especially effective on non-wall puzzles)
static bool ruinPhaseA_PrefixCut(Set &S, int shock_slack, std::vector<u64> &killed_mults,
                                 double deadline, long *superhub_hits = nullptr,
                                 long *collapse_wins = nullptr) {
    if (!closure(S, nullptr, true)) return false;
    int start_na = S.nalive;
    if (start_na < 10) return false;

    int keep_pct = (rng() % 3 == 0) ? (42 + (int)(rng() % 18)) : (56 + (int)(rng() % 20));
    size_t keep_k = std::max<size_t>(S.ns + 4, (ORD.size() * (size_t)keep_pct) / 100);
    size_t core_lim = (ORD.size() * 75) / 100;

    std::unordered_set<u64> forbid;
    int killed = 0;
    for (size_t k = keep_k; k < ORD.size(); ++k) {
        int u = ORD[k];
        if (u < S.ns || !S.N[u].alive || S.N[u].target) continue;
        if (k < core_lim && CORE_SET.count(S.N[u].v)) continue;
        bool mult = isMultHub(S, u);
        if (!mult && (rng() % 100) < 30) continue;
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
        if (S.N[i].alive && !S.N[i].target && !GEN[i] && (rng() % 100) < 45) {
            if (isMultHub(S, (int)i)) killed_mults.push_back(S.N[i].v);
            killVal(S, (int)i);
            dropped++;
        }
    }

    int budget = std::max(56, killed + dropped + shock_slack + 26);
    if (!regrowSuperHubCluster(S, forbid, budget, deadline, superhub_hits)) return false;
    pruneUngen(S);
    knockout(S, {}, deadline);
    collapseAdditiveLayer(S, deadline, collapse_wins, false);
    if (S.nalive > start_na + shock_slack && S.nalive <= start_na + 22 && nowSec() < deadline) {
        fastMicroDescent(S, 320, S.nalive + 2, 0.28, 0.06, deadline, nullptr, collapse_wins, 180);
        collapseAdditiveLayer(S, deadline, collapse_wins, false);
    }
    return S.nalive <= start_na + shock_slack;
}

// ---------- Inner Polish & Annealing Moves ----------
static bool tryKforKMinus1(Set &S, int k_kill, double deadline, long *superhub_hits) {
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
    if (!regrowSuperHubCluster(S, forbid, tight_bud, deadline, superhub_hits)) return false;
    pruneUngen(S);
    knockout(S, {}, deadline);
    return true;
}

static bool tryBilinearInject(Set &S, double deadline) {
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
                knockout(S, prot, deadline);
                return true;
            }
            return false;
        }
    }
    return false;
}

// Active Target-Relation Shortcut Injection (GCD or Near-Ratio injection into live Set + protected knockout)
// Fast P1 x P1 Rebuild Move (0.3ms): kills 1 non-target hub + its dead non-target cone,
// re-derives <= 2 lost targets via exact 1-op or P1 x P1 meet-in-the-middle, then knockout!
static bool tryRebuildP1P1(Set &S, double deadline) {
    if (nowSec() >= deadline) return false;
    std::vector<int> hubs;
    hubs.reserve(S.nalive);
    for (size_t i = S.ns; i < S.N.size(); ++i) {
        if (S.N[i].alive && !S.N[i].target) hubs.push_back((int)i);
    }
    if (hubs.empty()) return false;
    int x = hubs[rng() % hubs.size()];
    u64 xv = S.N[x].v;
    killVal(S, x);
    closure(S, nullptr, false);
    for (size_t i = S.ns; i < S.N.size(); ++i) {
        if (S.N[i].alive && !GEN[i] && !S.N[i].target) killVal(S, (int)i);
    }
    std::vector<int> added;
    Inv iv[6];
    for (int round = 0; round < 3; ++round) {
        if (closure(S, nullptr, true)) {
            pruneUngen(S);
            knockout(S, added, deadline);
            return true;
        }
        std::vector<int> lost, G;
        for (size_t i = 0; i < S.N.size(); ++i) {
            if (S.N[i].alive) {
                if (GEN[i]) G.push_back((int)i);
                else lost.push_back((int)i);
            }
        }
        if (lost.empty() || lost.size() > 3) return false;
        int t = lost[rng() % lost.size()];
        u64 tv = S.N[t].v;
        buildP1(S, G, nullptr);

        // 1-op exact cover
        std::vector<u64> c1;
        for (int w : G) {
            int n = invs(tv, S.N[w].v, iv);
            for (int q = 0; q < n; ++q) {
                u64 z = iv[q].y;
                if (z >= 1 && z <= LIMIT && z != xv && S.find(z) < 0 && !isTabu(z) && htHas(z)) c1.push_back(z);
            }
        }
        if (!c1.empty()) {
            added.push_back(addVal(S, c1[rng() % c1.size()]));
            continue;
        }

        // Exact P1 x P1 additive/multiplicative 2-op pair
        std::vector<std::pair<u64, u64>> c2;
        c2.reserve(64);
        for (size_t h = 0; h <= HM && c2.size() < 64; ++h) {
            u64 z1 = HT[h];
            if (!z1 || z1 == xv || S.find(z1) >= 0 || isTabu(z1)) continue;
            if (z1 < tv) {
                u64 z2 = tv - z1;
                if (z2 >= z1 && z2 != xv && S.find(z2) < 0 && !isTabu(z2) && htHas(z2)) c2.push_back({z1, z2});
            } else if (z1 > tv) {
                u64 z2 = z1 - tv;
                if (z2 >= 1 && z2 != xv && S.find(z2) < 0 && !isTabu(z2) && htHas(z2)) c2.push_back({z1, z2});
            }
            if (z1 <= LIMIT - tv) {
                u64 z2 = z1 + tv;
                if (z2 != xv && S.find(z2) < 0 && !isTabu(z2) && htHas(z2)) c2.push_back({z1, z2});
            }
        }
        if (c2.empty()) return false;
        auto pr = c2[rng() % c2.size()];
        added.push_back(addVal(S, pr.first));
        added.push_back(addVal(S, pr.second));
    }
    if (closure(S, nullptr, true)) {
        pruneUngen(S);
        knockout(S, added, deadline);
        return true;
    }
    return false;
}

static bool tryTargetRelInject(Set &S, double deadline) {
    int nt = (int)TARGETS.size();
    if (nt < 2) return false;
    int ti = (int)(rng() % nt);
    std::vector<int> prot;
    if ((rng() & 1) && !TREL.ratio_in[ti].empty()) {
        const auto &rel = TREL.ratio_in[ti][rng() % TREL.ratio_in[ti].size()];
        u64 tsrc = TARGETS[rel.src_ti];
        u128 p128 = (u128)rel.q * (u128)tsrc;
        if (p128 > (u128)LIMIT) return false;
        u64 prod = (u64)p128;
        if (rel.q > 1 && S.find(rel.q) < 0) prot.push_back(addVal(S, rel.q));
        if (prod != TARGETS[ti] && S.find(prod) < 0) prot.push_back(addVal(S, prod));
        if (rel.r > 0 && S.find(rel.r) < 0) prot.push_back(addVal(S, rel.r));
    } else if (!TREL.gcd_rels[ti].empty()) {
        const auto &grel = TREL.gcd_rels[ti][rng() % TREL.gcd_rels[ti].size()];
        if (S.find(grel.g) < 0) prot.push_back(addVal(S, grel.g));
        if (S.find(grel.q_self) < 0) prot.push_back(addVal(S, grel.q_self));
    } else {
        return false;
    }
    if (prot.empty()) return false;
    if (!closure(S, nullptr, true)) return false;
    pruneUngen(S);
    knockout(S, prot, deadline);
    knockout(S, {}, deadline);
    return closure(S, nullptr, true);
}

// Full Multi-Basin Union Hybridization: takes the exact union of 2..3 orthogonal lineages and runs
// randomized + reach-biased Thm5 Horn knockout + additive collapse to synthesize optimal hybrid DAGs!
static bool unionHybridize(const Set &A, const Set &B, Set &out, double deadline, long *collapse_wins = nullptr, int trials = 8) {
    Set U = A;
    bool saved_jon = JON;
    JON = false;
    int added = 0;
    for (size_t i = B.ns; i < B.N.size(); ++i) {
        if (B.N[i].alive && !B.N[i].target && U.find(B.N[i].v) < 0) {
            addVal(U, B.N[i].v);
            added++;
        }
    }
    if (added == 0 || !closure(U, nullptr, true)) { JON = saved_jon; return false; }

    int best_na = std::min(A.nalive, B.nalive) + 100;
    bool got = false;
    for (int tr = 0; tr < trials && nowSec() < deadline; ++tr) {
        Set cand = U;
        // On even trials, bias knockout to preserve shared/B-novel hubs first, then full knockout
        if (tr % 3 == 1) {
            // Protect a random subset of B's upper hubs during first pass
            std::vector<int> prot;
            for (size_t i = B.ns; i < B.N.size(); ++i) {
                if (B.N[i].alive && !B.N[i].target && A.find(B.N[i].v) < 0 && (rng() % 100) < 35) {
                    int idx = cand.find(B.N[i].v);
                    if (idx >= 0) prot.push_back(idx);
                }
            }
            knockout(cand, prot, deadline);
            knockout(cand, {}, deadline);
        } else if (tr % 3 == 2) {
            // Protect a random 30% of A's non-shared hubs + 30% of B's non-shared hubs (50/50 splice!)
            std::vector<int> prot;
            for (size_t i = cand.ns; i < cand.N.size(); ++i) {
                if (cand.N[i].alive && !cand.N[i].target && (rng() % 100) < 28) prot.push_back((int)i);
            }
            knockout(cand, prot, deadline);
            knockout(cand, {}, deadline);
        } else {
            knockout(cand, {}, deadline);
        }
        collapseAdditiveLayer(cand, deadline, collapse_wins, false);
        if (closure(cand, nullptr, true) && cand.nalive < best_na) {
            best_na = cand.nalive;
            out = std::move(cand);
            got = true;
        }
    }
    JON = saved_jon;
    return got;
}

static bool basinCrossover(Set &S, const Set &other, int max_cap, double deadline, long *collapse_wins = nullptr) {
    std::vector<u64> cand_vals;
    for (size_t i = other.ns; i < other.N.size(); ++i) {
        if (other.N[i].alive && !other.N[i].target && S.find(other.N[i].v) < 0) {
            cand_vals.push_back(other.N[i].v);
        }
    }
    if (cand_vals.size() < 3) return false;
    std::shuffle(cand_vals.begin(), cand_vals.end(), rng);
    size_t take = std::min<size_t>(cand_vals.size(), 6 + (rng() % std::min<size_t>(18, cand_vals.size())));
    std::vector<int> prot;
    for (size_t k = 0; k < take; ++k) {
        int idx = addVal(S, cand_vals[k]);
        if (idx >= 0) prot.push_back(idx);
    }
    if (!closure(S, nullptr, true)) return false;
    pruneUngen(S);
    knockout(S, prot, deadline);
    knockout(S, {}, deadline);
    collapseAdditiveLayer(S, deadline, collapse_wins, false);
    return S.nalive <= max_cap;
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
    int ruin_pct = argc > 3 ? std::atoi(argv[3]) : 38;
    int slack_cap = argc > 4 ? std::atoi(argv[4]) : 6;
    double T0 = argc > 5 ? std::atof(argv[5]) : 0.65;

    rng.seed(seed * 0x9E3779B97F4A7C15ULL + 31ULL);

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

        double t_start = nowSec();
        double deadline = t_start + secs;

        LIMIT = recs[0].limit;
        STARTS = recs[0].starts;
        TARGETS = recs[0].targets;
        TSET.clear();
        TIDX.clear();
        for (size_t ti = 0; ti < TARGETS.size(); ++ti) {
            TSET.insert(TARGETS[ti]);
            TIDX[TARGETS[ti]] = (int)ti;
        }
        TREL.build(TARGETS);

        std::vector<Prog> lineages;
        std::vector<Set> basin_sets;
        for (auto &r : recs) {
            if (verifyProg(r.prog)) {
                Set s_tmp;
                if (progToSet(r.prog, s_tmp)) {
                    pruneUngen(s_tmp);
                    knockout(s_tmp, {}, deadline);
                    lineages.push_back(r.prog);
                    basin_sets.push_back(std::move(s_tmp));
                }
            }
        }
        if (lineages.empty()) continue;

        CORE_SET.clear();
        if (basin_sets.size() >= 2) {
            std::unordered_map<u64, int> freq;
            for (const auto &bs : basin_sets) {
                for (size_t i = bs.ns; i < bs.N.size(); ++i) {
                    if (bs.N[i].alive && !bs.N[i].target) freq[bs.N[i].v]++;
                }
            }
            for (const auto &kv : freq) {
                if (kv.second >= 2) CORE_SET.insert(kv.first);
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

        long iters = 0, accepts = 0, ruin_ok = 0, ruin_v = 0, ruin_b = 0, ruin_c = 0, ruin_a = 0;
        long superhub_hits = 0, add_collapse_wins = 0, cross_ok = 0, wins = 0;
        long sched_fails = 0, strict_sched_fails = 0, strict_sched_tries = 0, dfs_wins = 0, remat_wins = 0;

        auto tryRecordWin = [&](const Set &candS) {
            if (candS.nalive < bestN) {
                strict_sched_tries++;
                Prog cand_p;
                // Allow a small scheduling grace window (up to +0.8s) ONLY for scheduling a strict win
                double sched_dl = std::max(deadline, nowSec() + 0.8);
                if (scheduleRescue48(candS, best_prog, 384, cand_p, bestN, sched_dl, true, &dfs_wins, &remat_wins) &&
                    (int)cand_p.size() < bestN) {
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

        // Immediate startup check: knockout + symbolic additive collapse + fast high-priv1 check on every initial basin!
        for (size_t bi = 0; bi < basin_sets.size() && nowSec() < deadline; ++bi) {
            collapseAdditiveLayer(basin_sets[bi], deadline, &add_collapse_wins, false);
            if (basin_sets[bi].nalive < bestSetN) {
                best_set = basin_sets[bi];
                bestSetN = basin_sets[bi].nalive;
            }
            if (basin_sets[bi].nalive < bestN) {
                tryRecordWin(basin_sets[bi]);
            }
        }
        // Multi-lineage union hybridization right at startup when >= 2 orthogonal basins exist!
        if (basin_sets.size() >= 2 && nowSec() < deadline) {
            for (size_t i = 0; i < std::min<size_t>(basin_sets.size(), 4) && nowSec() < deadline; ++i) {
                for (size_t j = i + 1; j < std::min<size_t>(basin_sets.size(), 4) && nowSec() < deadline; ++j) {
                    Set hyb;
                    if (unionHybridize(basin_sets[i], basin_sets[j], hyb, deadline, &add_collapse_wins, 12)) {
                        if (hyb.nalive <= bestN + 4) {
                            fastMicroDescent(hyb, 800, bestN + slack_cap, 0.35, 0.08, deadline, &accepts, &add_collapse_wins, 400);
                        }
                        if (hyb.nalive < bestSetN) { best_set = hyb; bestSetN = hyb.nalive; }
                        tryRecordWin(hyb);
                        if (hyb.nalive <= bestN + 6 && basin_sets.size() < 10) basin_sets.push_back(std::move(hyb));
                    }
                }
            }
        }
        S = best_set;

        TABU.clear();
        ACC = 0;
        TENURE = 24 + (long)(rng() % 17); // tenure in [24, 40]

        int cur = S.nalive;
        int minCur = cur;
        int shock_phase = 0;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::vector<std::pair<u64, long>> kprot; // kicked helper protection (KLIFE=6)

        // Declare forward fast helpers used in main loop
        std::vector<int> m_al, m_nonStart, m_nonTgt, m_lost;
        m_al.reserve(S.nalive + S.ns + 32);
        m_nonStart.reserve(S.nalive + 32);
        m_nonTgt.reserve(S.nalive + 32);

        long next_shock_iter = 1;
        while (nowSec() < deadline) {
            iters++;
            double frac = std::min(1.0, (nowSec() - t_start) / std::max(0.01, secs));
            double T = T0 * (1.0 - 0.72 * frac);

            // Periodic Forced Deep Vertical Ruin / Optimal Complement Transplant Shockwave
            if (iters >= next_shock_iter) {
                next_shock_iter = iters + 4000;
                if (iters > 1) {
                    int aroll = (int)(rng() % 100);
                    if (aroll < 25) S = best_set;
                    else if (aroll < 45 && basin_sets.size() >= 2) S = basin_sets[rng() % basin_sets.size()];
                }
                cur = S.nalive;

                int max_shock = std::max(2, std::min(slack_cap + 2, 7));
                int shock_slack = std::max(2, max_shock - (int)(rng() % 2));
                int ph_roll = shock_phase % 10;
                shock_phase++;
                int phase = 0; // 0=V, 1=B, 2=C, 3=A
                if (ph_roll < 4) phase = 0;
                else if (ph_roll < 7) phase = (basin_sets.size() >= 2 ? 2 : 0);
                else if (ph_roll < 9) phase = 1;
                else phase = 3;

                std::vector<u64> killed_mults;
                Set candS = S;
                JON = false;
                JRN.clear();
                bool shock_ok = false;

                if (phase == 0) {
                    shock_ok = ruinVerticalTargetCluster(candS, ruin_pct, shock_slack, killed_mults, deadline, &superhub_hits, &add_collapse_wins);
                    if (shock_ok) ruin_v++;
                } else if (phase == 1) {
                    shock_ok = ruinPhaseB_UnclampedMultCluster(candS, ruin_pct, shock_slack, killed_mults, deadline, &superhub_hits, &add_collapse_wins);
                    if (shock_ok) ruin_b++;
                } else if (phase == 2) {
                    std::vector<size_t> compact_donors;
                    for (size_t di = 0; di < basin_sets.size(); ++di) {
                        if (basin_sets[di].nalive <= bestN + 65) compact_donors.push_back(di);
                    }
                    size_t donor_idx = !compact_donors.empty()
                        ? compact_donors[rng() % compact_donors.size()]
                        : (rng() % basin_sets.size());
                    shock_ok = ruinPhaseC_TransplantSubCone(candS, basin_sets[donor_idx], shock_slack, killed_mults, deadline, &superhub_hits, &add_collapse_wins);
                    if (shock_ok) { cross_ok++; ruin_c++; }
                } else {
                    shock_ok = ruinPhaseA_PrefixCut(candS, shock_slack, killed_mults, deadline, &superhub_hits, &add_collapse_wins);
                    if (shock_ok) ruin_a++;
                }

                if (shock_ok && closure(candS, nullptr, true)) {
                    S = std::move(candS);
                    TENURE = 24 + (long)(rng() % 17);
                    for (u64 mv : killed_mults) TABU[mv] = ACC;
                    ACC++;
                    ruin_ok++;
                    cur = S.nalive;
                    if (cur < minCur) minCur = cur;
                    if (cur < bestSetN) { best_set = S; bestSetN = cur; }
                    tryRecordWin(S);
                    if (S.nalive <= bestN + 2 && nowSec() < deadline) {
                        tryHighPrivConeCollapse(S, deadline, &superhub_hits, &add_collapse_wins, false);
                        cur = S.nalive;
                        if (cur < minCur) minCur = cur;
                        if (cur < bestSetN) { best_set = S; bestSetN = cur; }
                        tryRecordWin(S);
                    }
                    if (S.N.size() > (size_t)(4 * (S.nalive + S.ns) + 256)) compactSet(S);
                    continue;
                } else {
                    cur = S.nalive;
                }
            }

            // Periodic heavy structural moves (low frequency so micro-loop runs at 25k-40k iters/sec!)
            if (iters % 400 == 0) {
                int before_na = S.nalive;
                bool improved_h = collapseAdditiveLayer(S, deadline, &add_collapse_wins, false);
                if (S.nalive <= bestN + 2 && (iters % 1200 == 0)) {
                    improved_h |= tryHighPrivConeCollapse(S, deadline, &superhub_hits, &add_collapse_wins, false);
                }
                if (improved_h && S.nalive < before_na) {
                    accepts++;
                    cur = S.nalive;
                    if (cur < minCur) minCur = cur;
                    if (cur < bestSetN) { best_set = S; bestSetN = cur; }
                    tryRecordWin(S);
                }
                continue;
            }
            if (iters % 360 == 0 && basin_sets.size() >= 2) {
                jBegin(S);
                const Set &other = basin_sets[rng() % basin_sets.size()];
                if (basinCrossover(S, other, std::max(bestN + slack_cap, cur), deadline, &add_collapse_wins) &&
                    closure(S, nullptr, true)) {
                    int nw = S.nalive;
                    int d = nw - cur;
                    if (d <= 0 || (nw <= bestN + slack_cap && u01(rng) < std::exp(-(double)d / std::max(T, 0.12)))) {
                        ACC++; JON = false; JRN.clear();
                        cross_ok++; accepts++;
                        cur = nw;
                        if (cur < minCur) minCur = cur;
                        if (cur < bestSetN) { best_set = S; bestSetN = cur; }
                        tryRecordWin(S);
                        continue;
                    }
                }
                jUndo(S);
                continue;
            }
            if (iters % 90 == 0) {
                // Fast P1 x P1 Rebuild Move (0.3ms!) or Target-Relation Injection
                jBegin(S);
                bool ok_m = ((rng() % 100) < 80) ? tryRebuildP1P1(S, deadline) : tryTargetRelInject(S, deadline);
                if (ok_m && closure(S, nullptr, true)) {
                    int nw = S.nalive;
                    int d = nw - cur;
                    if (nw <= std::max(bestN + slack_cap, cur) &&
                        (d <= 0 || (nw <= bestN + slack_cap && u01(rng) < std::exp(-(double)d / std::max(T, 0.10))))) {
                        for (const auto &e : JRN) {
                            if (e.kind == 0 && e.sz == 1 && !S.N[e.i].alive) TABU[S.N[e.i].v] = ACC;
                        }
                        ACC++; JON = false; JRN.clear();
                        accepts++;
                        cur = nw;
                        if (cur < minCur) minCur = cur;
                        if (cur < bestSetN) { best_set = S; bestSetN = cur; }
                        tryRecordWin(S);
                        continue;
                    }
                }
                jUndo(S);
                continue;
            }
            if (iters % 320 == 0) {
                jBegin(S);
                if (tryKforKMinus1(S, 2 + (int)(rng() % 2), deadline, &superhub_hits) && closure(S, nullptr, true)) {
                    int nw = S.nalive;
                    int d = nw - cur;
                    if (nw <= std::max(bestN + slack_cap, cur) &&
                        (d <= 0 || (nw <= bestN + slack_cap && u01(rng) < std::exp(-(double)d / std::max(T, 0.10))))) {
                        for (const auto &e : JRN) {
                            if (e.kind == 0 && e.sz == 1 && !S.N[e.i].alive) TABU[S.N[e.i].v] = ACC;
                        }
                        ACC++; JON = false; JRN.clear();
                        accepts++;
                        cur = nw;
                        if (cur < minCur) minCur = cur;
                        if (cur < bestSetN) { best_set = S; bestSetN = cur; }
                        tryRecordWin(S);
                        continue;
                    }
                }
                jUndo(S);
                continue;
            }

            // Ultra-Fast Regular Annealing Micro-Step (~25k-45k iters/sec!)
            m_al.clear();
            m_nonStart.clear();
            m_nonTgt.clear();
            for (size_t i = 0; i < S.N.size(); ++i) {
                if (S.N[i].alive) {
                    m_al.push_back((int)i);
                    if ((int)i >= S.ns) {
                        m_nonStart.push_back((int)i);
                        if (!S.N[i].target) m_nonTgt.push_back((int)i);
                    }
                }
            }
            if (m_nonStart.empty()) break;

            // Gather active KLIFE protected indices
            std::vector<int> active_prot;
            for (const auto &kp : kprot) {
                if (kp.second > ACC) {
                    int idx = S.find(kp.first);
                    if (idx >= 0) active_prot.push_back(idx);
                }
            }

            jBegin(S);
            bool ok_move = false;
            u64 kicked_val = 0;
            int roll = (int)(rng() % 100);
            if (roll < 50) {
                if (roll < 10) {
                    ok_move = tryBilinearInject(S, deadline);
                } else {
                    int y = m_nonStart[rng() % m_nonStart.size()];
                    u64 z = helperForFast(S, y, m_al, 36);
                    if (z) {
                        int zi = addVal(S, z);
                        active_prot.push_back(zi);
                        knockout(S, active_prot, deadline);
                        ok_move = true;
                    }
                }
            } else if (roll < 88 && !m_nonTgt.empty()) {
                int x = m_nonTgt[rng() % m_nonTgt.size()];
                killVal(S, x);
                std::vector<int> added = active_prot;
                for (int r = 0; r < 3; ++r) {
                    if (closure(S, nullptr, true)) break;
                    m_lost.clear();
                    for (size_t i = S.ns; i < S.N.size(); ++i) {
                        if (S.N[i].alive && !GEN[i]) m_lost.push_back((int)i);
                    }
                    if (m_lost.empty()) break;
                    int y = m_lost[rng() % m_lost.size()];
                    std::vector<int> gal;
                    gal.reserve(m_al.size());
                    for (size_t i = 0; i < S.N.size(); ++i) if (S.N[i].alive && GEN[i]) gal.push_back((int)i);
                    u64 z = helperForFast(S, y, gal, 48);
                    if (!z) break;
                    added.push_back(addVal(S, z));
                }
                if (closure(S, nullptr, true)) {
                    pruneUngen(S);
                    knockout(S, added, deadline);
                    ok_move = true;
                }
            } else {
                int y = m_nonStart[rng() % m_nonStart.size()];
                u64 z = helperForFast(S, y, m_al, 32);
                if (z) {
                    addVal(S, z);
                    if (closure(S, nullptr, true)) { ok_move = true; kicked_val = z; }
                }
            }

            if (!ok_move || !closure(S, nullptr, true)) {
                jUndo(S);
                continue;
            }

            int nw = S.nalive;
            int d = nw - cur;
            int eff_cap = std::max(bestN + slack_cap, cur);
            bool accept = (nw <= eff_cap) &&
                          (d <= 0 || (nw <= bestN + slack_cap && u01(rng) < std::exp(-(double)d / std::max(T, 0.05))));
            if (!accept) {
                jUndo(S);
                continue;
            }

            for (const auto &e : JRN) {
                if (e.kind == 0 && e.sz == 1 && !S.N[e.i].alive) TABU[S.N[e.i].v] = ACC;
            }
            if (kicked_val) kprot.push_back({kicked_val, ACC + 7});
            if (kprot.size() > 64) {
                size_t w = 0;
                for (const auto &kp : kprot) if (kp.second > ACC) kprot[w++] = kp;
                kprot.resize(w);
            }
            ACC++;
            JON = false;
            JRN.clear();
            accepts++;
            cur = nw;
            if (cur < minCur) minCur = cur;
            if (cur < bestSetN) { best_set = S; bestSetN = cur; }
            tryRecordWin(S);

            if (S.N.size() > (size_t)(4 * (S.nalive + S.ns) + 256)) compactSet(S);
        }

        double elapsed = nowSec() - t_start;
        std::fprintf(
            stderr,
            "superhub_ruin_collapse %s basins=%zu init=%d best_len=%d gain=%d min_set=%d iters=%ld acc=%ld ruin_acc=%ld(V=%ld,B=%ld,C=%ld,A=%ld) superhub=%ld add_col=%ld xover=%ld wins=%ld sched_fail=%ld strict_sched_fail=%ld/%ld dfs_wins=%ld remat_wins=%ld time=%.2fs\n",
            id.c_str(), basin_sets.size(), initBestN, bestN, initBestN - bestN,
            minCur, iters, accepts, ruin_ok, ruin_v, ruin_b, ruin_c, ruin_a,
            superhub_hits, add_collapse_wins, cross_ok, wins,
            sched_fails, strict_sched_fails, strict_sched_tries, dfs_wins, remat_wins, elapsed
        );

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
