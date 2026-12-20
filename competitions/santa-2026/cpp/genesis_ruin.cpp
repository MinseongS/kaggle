// Santa 2026 — Clean-Slate Multi-Target Deep Ruin & Slack-Annealed Value-Set Engine (bin/genesis_ruin)
//
// Paradigm: Tears down 20%-50% of backbone hubs (including {*, /} multiplicative anchors) with Tabu protection,
// regrows lost targets jointly via Multi-Target Bilinear Near-Miss (A*B +- R) + 1/2-step Shared Cover,
// crosses multiple basins (e.g. independent Hcub blank-slate seeds + ruined backbones),
// allows uphill slack (+1..+cap) with Metropolis annealing + 64-way bit-parallel Thm5 Horn knockout collapse,
// and rescues every strict set reduction into <=48 registers via an nfree+freed==0 guarded,
// guide_prog order-hinted 320-try + 12-step local DFS backtracking scheduler.
//
// Compile:
//   g++ -O3 -std=c++20 -march=native cpp/genesis_ruin.cpp -o bin/genesis_ruin
//
// CLI (100% compatible with farm.py / toolbox.json / multi-lineage stdin):
//   bin/genesis_ruin <secs> <seed> [ruin_pct=35] [slack_cap=5] [T0=0.65]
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
static long TENURE = 18;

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

static void knockout(Set &S, const std::vector<int> &protect = {}) {
    std::vector<int> c, rem;
    while (true) {
        if (!closure(S, nullptr, true)) return;
        pruneUngen(S);
        c.clear();
        rem.clear();
        for (size_t i = S.ns; i < S.N.size(); ++i) {
            if (S.N[i].alive && !S.N[i].target &&
                std::find(protect.begin(), protect.end(), (int)i) == protect.end()) {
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

// ---------- Order-Guided + Minimum-Live + Local DFS Rescue Scheduler (<= 48 regs) ----------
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

static bool scheduleRescue48(const Set &S, const Prog &guide, int tries, Prog &out) {
    if (!closure(S, nullptr, true)) return false;
    size_t n = S.N.size();
    std::vector<int> pos(n, -1);
    for (size_t k = 0; k < ORD.size(); ++k) pos[ORD[k]] = (int)k;

    std::unordered_map<u64, int> orig_step;
    extractOrigSteps(guide, orig_step);
    int max_step = (int)guide.size() + 4;

    for (int t = 0; t < std::max(1, tries); ++t) {
        // 1. Choose acyclic DAG derivations (prefer shared/already-needed & orig_step proximity)
        std::vector<Der> ch(n, Der{0, -1, -1});
        std::vector<char> need(n, 0);
        std::vector<int> st;
        for (u64 tv : TARGETS) {
            int i = S.idx.at(tv);
            if (!need[i]) { need[i] = 1; st.push_back(i); }
        }
        bool dag_ok = true;
        while (!st.empty()) {
            int i = st.back();
            st.pop_back();
            if (S.N[i].start) continue;
            std::vector<const Der *> ok_ders;
            for (const auto &d : S.N[i].ders) {
                if (S.N[d.a].alive && S.N[d.b].alive &&
                    pos[d.a] >= 0 && pos[d.b] >= 0 && pos[d.a] < pos[i] && pos[d.b] < pos[i]) {
                    ok_ders.push_back(&d);
                }
            }
            if (ok_ders.empty()) { dag_ok = false; break; }
            const Der *best_d = nullptr;
            int bs = std::numeric_limits<int>::max();
            for (const auto *d : ok_ders) {
                int extra_need = (!need[d->a]) + (!need[d->b]);
                bool orig_a = orig_step.count(S.N[d->a].v) > 0;
                bool orig_b = orig_step.count(S.N[d->b].v) > 0;
                int sc = extra_need * 16 - (orig_a + orig_b) * 3 + (t > 2 ? (int)(rng() % 12) : 0);
                if (sc < bs) { bs = sc; best_d = d; }
            }
            ch[i] = *best_d;
            for (int u : {best_d->a, best_d->b}) {
                if (!need[u]) { need[u] = 1; st.push_back(u); }
            }
        }
        if (!dag_ok) continue;

        // Topological hints (ASAP / ALAP from guide_prog)
        std::vector<std::vector<int>> usersOf(n);
        int total = 0;
        for (size_t i = S.ns; i < n; ++i) {
            if (!need[i]) continue;
            total++;
            usersOf[ch[i].a].push_back((int)i);
            if (ch[i].b != ch[i].a) usersOf[ch[i].b].push_back((int)i);
        }

        std::vector<int> hint_orig(n, -1), hint_asap(n, 0), hint_alap(n, max_step);
        for (size_t i = 0; i < n; ++i) {
            if (!need[i] && !S.N[i].start) continue;
            if (S.N[i].start) {
                hint_orig[i] = 0;
                hint_asap[i] = 0;
            } else {
                auto it = orig_step.find(S.N[i].v);
                if (it != orig_step.end()) hint_orig[i] = it->second;
            }
        }
        for (int u : ORD) {
            if (u < S.ns || !need[u]) continue;
            if (hint_orig[u] >= 0) hint_asap[u] = hint_orig[u];
            else hint_asap[u] = std::max(hint_asap[ch[u].a], hint_asap[ch[u].b]);
        }
        for (int idx = (int)ORD.size() - 1; idx >= 0; --idx) {
            int u = ORD[idx];
            if (u < S.ns || !need[u]) continue;
            if (hint_orig[u] >= 0) hint_alap[u] = hint_orig[u];
            else if (usersOf[u].empty()) hint_alap[u] = hint_asap[u];
            else {
                int mn = max_step;
                for (int v : usersOf[u]) mn = std::min(mn, hint_alap[v]);
                hint_alap[u] = std::max(hint_asap[u], mn);
            }
        }

        std::vector<int> remUses(n, 0), pend(n, 0), reg(n, -1);
        for (size_t i = 0; i < n; ++i) remUses[i] = (int)usersOf[i].size();
        int fr[NR];
        int nfree = 0;
        bool used[NR] = {false};
        int live = 0;
        for (int i = 0; i < S.ns; ++i) { reg[i] = i; used[i] = true; live++; }
        for (int r = NR - 1; r >= 0; --r) if (!used[r]) fr[nfree++] = r;
        for (int i = 0; i < S.ns; ++i) if (remUses[i] == 0) { fr[nfree++] = reg[i]; live--; }

        std::vector<int> ready;
        for (size_t i = S.ns; i < n; ++i) {
            if (!need[i]) continue;
            int a = ch[i].a, b = ch[i].b;
            pend[i] = (!S.N[a].start) + (b != a && !S.N[b].start);
            if (pend[i] == 0) ready.push_back((int)i);
        }

        out.p.clear();
        out.ops.clear();
        out.p.reserve(total);
        out.ops.reserve(total);
        bool ok = true;

        for (int step = 0; step < total; ++step) {
            if (ready.empty()) { ok = false; break; }
            int bi = -1;
            int bs = std::numeric_limits<int>::max();
            for (size_t k = 0; k < ready.size(); ++k) {
                int i = ready[k];
                int a = ch[i].a, b = ch[i].b;
                int freed = (remUses[a] == 1) + (b != a && remUses[b] == 1);
                if (!usersOf[i].empty() && nfree + freed == 0) continue; // CRITICAL OOR Death Guard!
                int grow = (usersOf[i].empty() ? 0 : 1) - freed;
                bool is_new = (hint_orig[i] < 0);

                int sc = 0;
                int mode = t % 6;
                if (mode == 0) {
                    if (live >= 46 && grow < 0) sc = -300000 + grow * 2000 + hint_alap[i];
                    else if (is_new && usersOf[i].empty() && grow <= 0) sc = -50000 + hint_alap[i];
                    else sc = hint_alap[i] * 16 + (live >= 44 ? grow * 12000 : 0) + (t >= 6 ? (int)(rng() % 24) : 0);
                } else if (mode == 1) {
                    if (live >= 46 && grow < 0) sc = -300000 + grow * 2000 + hint_asap[i];
                    else if (is_new && usersOf[i].empty()) sc = -50000 + hint_asap[i];
                    else sc = hint_asap[i] * 16 + (live >= 44 ? grow * 12000 : 0) + (t >= 6 ? (int)(rng() % 24) : 0);
                } else if (mode == 2) {
                    int h = (hint_alap[i] + hint_asap[i]) / 2;
                    if (live >= 42 && grow < 0) sc = -200000 + grow * 3000 + h;
                    else sc = h * 12 + grow * 64 + (int)(rng() % 48);
                } else {
                    // Minimum-live aggressive drain (for heavily ruined / blank-slate sets far from guide_prog)
                    sc = grow * 256 - (usersOf[i].empty() ? 32 : 0) + (int)usersOf[i].size() * 6 + (int)(rng() % 64);
                }
                if (sc < bs) { bs = sc; bi = (int)k; }
            }
            if (bi < 0) { ok = false; break; }

            int i = ready[bi];
            ready[bi] = ready.back();
            ready.pop_back();
            int a = ch[i].a, b = ch[i].b;
            int ra = reg[a], rb = reg[b];
            if (--remUses[a] == 0) { fr[nfree++] = ra; live--; }
            if (b != a && --remUses[b] == 0) { fr[nfree++] = rb; live--; }
            int d = 0;
            if (usersOf[i].empty()) {
                d = (nfree > 0) ? fr[nfree - 1] : 0; // dead-on-arrival target can safely overwrite any free or non-live slot!
                if (nfree == 0) { ok = false; break; }
            } else {
                if (nfree == 0) { ok = false; break; }
                d = fr[--nfree];
                live++;
            }
            reg[i] = d;
            out.p.push_back({0, ra, rb, d});
            out.ops.push_back(ch[i].op);
            for (int u : usersOf[i]) if (--pend[u] == 0) ready.push_back(u);
        }

        if (ok && verifyProg(out)) return true;
    }
    return false;
}

// ---------- Multi-Target Joint Regrowth (1-op Cover + Bilinear A*B+-R + 2-op Shared Bridge) ----------
static bool regrowMultiTarget(Set &S, const std::unordered_set<u64> &cut_forbid, int max_add_budget) {
    closure(S, nullptr, false);
    std::vector<int> G, lost;
    std::vector<u64> W_sorted;
    Inv iv[6], iv2[6];

    for (int step = 0; step < max_add_budget; ++step) {
        bool allT = true;
        for (u64 t : TARGETS) {
            auto it = S.idx.find(t);
            if (it == S.idx.end() || !S.N[it->second].alive || !GEN[it->second]) {
                allT = false;
                break;
            }
        }
        if (allT) return true;

        G.clear();
        lost.clear();
        for (size_t i = 0; i < S.N.size(); ++i) {
            if (!S.N[i].alive) continue;
            if (GEN[i]) G.push_back((int)i);
            else lost.push_back((int)i);
        }
        // Ensure all targets are alive in S so they appear in `lost` if ungenerated
        for (u64 t : TARGETS) {
            int ti = S.find(t);
            if (ti < 0) {
                ti = addVal(S, t);
                closure(S, nullptr, false);
                if (!GEN[ti]) lost.push_back(ti);
            }
        }
        if (lost.empty()) return closure(S, nullptr, true);

        buildP1(S, G, &W_sorted);

        // 1) Multi-Target 1-new Helper Set Cover (weighted 3x for targets, 1x for intermediate hubs!)
        std::unordered_map<u64, int> cover_score;
        cover_score.reserve(1024);
        for (int y : lost) {
            u64 yv = S.N[y].v;
            int w_bonus = S.N[y].target ? 3 : 1;
            if (htHas(yv) && !cut_forbid.count(yv)) {
                // y itself is already 1-op from G! (should already be GEN unless ders missed, refresh deriveAll)
                deriveAll(S, y);
            }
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

        // 2) Multi-Target Bilinear Near-Miss (y = g * w +- r, with g in G, w in G U P1(G), r in G U P1(G))
        std::shuffle(lost.begin(), lost.end(), rng);
        bool added_bilinear = false;
        for (size_t li = 0; li < std::min<size_t>(lost.size(), 8) && !added_bilinear; ++li) {
            u64 yv = S.N[lost[li]].v;
            if (yv < 8) continue;
            // Sample divisors g from G
            std::vector<int> Gs = G;
            std::shuffle(Gs.begin(), Gs.end(), rng);
            size_t glim = std::min<size_t>(Gs.size(), 48);
            for (size_t gi = 0; gi < glim && !added_bilinear; ++gi) {
                u64 gv = S.N[Gs[gi]].v;
                if (gv < 2 || gv >= yv) continue;
                u64 q = yv / gv;
                auto it = std::lower_bound(W_sorted.begin(), W_sorted.end(), q);
                int pos = (int)(it - W_sorted.begin());
                int lo = std::max(0, pos - 6);
                int hi = std::min((int)W_sorted.size() - 1, pos + 6);
                for (int wi = lo; wi <= hi; ++wi) {
                    u64 wv = W_sorted[wi];
                    if (wv < 2) continue;
                    u128 prod128 = (u128)gv * (u128)wv;
                    if (prod128 > (u128)LIMIT) break;
                    u64 prod = (u64)prod128;
                    u64 rem = (prod >= yv) ? (prod - yv) : (yv - prod);
                    bool rem_ok = (rem == 0) || (S.find(rem) >= 0) || htHas(rem);
                    if (!rem_ok) continue;
                    int needed_adds = (S.find(wv) < 0) + (prod != yv && S.find(prod) < 0) + (rem > 0 && S.find(rem) < 0);
                    if (needed_adds == 0 || step + needed_adds > max_add_budget) continue;
                    if (cut_forbid.count(prod)) continue;
                    if (S.find(wv) < 0) { addVal(S, wv); step++; }
                    if (rem > 0 && S.find(rem) < 0) { addVal(S, rem); step++; }
                    if (prod != yv && S.find(prod) < 0) { addVal(S, prod); }
                    added_bilinear = true;
                    break;
                }
            }
        }
        if (added_bilinear) {
            closure(S, nullptr, false);
            continue;
        }

        // 3) 2-Step Chain Regrowth (z1 in P1(G) -> z2 = z1 o g -> y = z2 o w)
        bool added_d2 = false;
        long bud = 24000;
        std::vector<int> Gs = G;
        std::shuffle(Gs.begin(), Gs.end(), rng);
        for (int y : lost) {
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

        // 4) Binary-doubling / mixed-radix fallback for highest-gap ungenerated target so deep 40% ruins ALWAYS close!
        u64 t_need = 0;
        for (u64 t : TARGETS) {
            int ti = S.find(t);
            if (ti < 0 || !GEN[ti]) { t_need = t; break; }
        }
        if (t_need == 0) break;
        // Find largest generated value <= t_need
        u64 best_g = 1;
        for (int g : G) {
            u64 v = S.N[g].v;
            if (v >= 1 && v < t_need && v > best_g) best_g = v;
        }
        if (S.find(1ULL) < 0 && !G.empty()) {
            addVal(S, 1ULL); // g / g = 1
            closure(S, nullptr, false);
            continue;
        }
        u64 nxt = (best_g <= (t_need >> 1)) ? (best_g + best_g) : (t_need - best_g);
        if (nxt >= 1 && nxt <= LIMIT && S.find(nxt) < 0) {
            addVal(S, nxt);
            closure(S, nullptr, false);
            continue;
        }
        break;
    }
    return closure(S, nullptr, true);
}

// ---------- Deep Backbone Ruin Shockwave (tears down 20%..45% of hubs incl. {*, /}) ----------
static bool deepBackboneRuin(Set &S, int ruin_pct, int max_slack_over_cur) {
    std::vector<int> hubs, mult_hubs;
    for (size_t i = S.ns; i < S.N.size(); ++i) {
        if (!S.N[i].alive || S.N[i].target) continue;
        hubs.push_back((int)i);
        bool is_mult = false;
        for (const auto &d : S.N[i].ders) if (d.op == '*' || d.op == '/') { is_mult = true; break; }
        if (is_mult) mult_hubs.push_back((int)i);
    }
    if (hubs.size() < 4) return false;

    int start_na = S.nalive;
    int k_kill = std::max(2, std::min<int>((int)hubs.size() - 1, (int)(hubs.size() * ruin_pct / 100)));
    k_kill = std::min(k_kill, 18); // bounded so multi-target regrowth stays razor-sharp

    std::unordered_set<u64> forbid;
    // Seed cut from a multiplicative hub and expand along connected operands/users
    std::vector<int> cut;
    int seed_u = !mult_hubs.empty() ? mult_hubs[rng() % mult_hubs.size()] : hubs[rng() % hubs.size()];
    cut.push_back(seed_u);
    for (int step = 1; step < k_kill; ++step) {
        std::vector<int> nb;
        for (int c : cut) {
            for (const auto &d : S.N[c].ders) {
                for (int u : {d.a, d.b}) {
                    if (u >= S.ns && S.N[u].alive && !S.N[u].target) nb.push_back(u);
                }
            }
            for (size_t y = S.ns; y < S.N.size(); ++y) {
                if (S.N[y].alive && !S.N[y].target) {
                    for (const auto &d : S.N[y].ders) if (d.a == c || d.b == c) { nb.push_back((int)y); break; }
                }
            }
        }
        std::vector<int> fresh;
        for (int u : nb) if (std::find(cut.begin(), cut.end(), u) == cut.end()) fresh.push_back(u);
        if (fresh.empty()) {
            for (int u : hubs) if (std::find(cut.begin(), cut.end(), u) == cut.end()) fresh.push_back(u);
        }
        if (fresh.empty()) break;
        cut.push_back(fresh[rng() % fresh.size()]);
    }

    for (int u : cut) {
        forbid.insert(S.N[u].v);
        killVal(S, u);
    }
    // Also drop non-target deadweight that depended exclusively on the cut so regrowth builds clean hubs
    closure(S, nullptr, false);
    int dropped_dep = 0;
    for (size_t i = S.ns; i < S.N.size(); ++i) {
        if (S.N[i].alive && !S.N[i].target && !GEN[i] && (rng() % 100) < 65) {
            killVal(S, (int)i);
            dropped_dep++;
        }
    }

    int budget = (int)cut.size() + dropped_dep + max_slack_over_cur + 4;
    if (!regrowMultiTarget(S, forbid, budget)) return false;
    pruneUngen(S);
    knockout(S);
    return S.nalive <= start_na + max_slack_over_cur;
}

// ---------- Multi-Basin Set Crossover (collapses union of two distinct basins via Thm5 Knockout) ----------
static bool basinCrossover(Set &S, const Set &other, int max_cap) {
    // Inject 40%..70% of generated backbone values from `other` into `S`, then randomized Horn knockout
    std::vector<u64> cand_vals;
    for (size_t i = other.ns; i < other.N.size(); ++i) {
        if (other.N[i].alive && !other.N[i].target && S.find(other.N[i].v) < 0) {
            cand_vals.push_back(other.N[i].v);
        }
    }
    if (cand_vals.size() < 3) return false;
    std::shuffle(cand_vals.begin(), cand_vals.end(), rng);
    size_t take = std::min<size_t>(cand_vals.size(), 6 + (rng() % std::min<size_t>(16, cand_vals.size())));
    for (size_t k = 0; k < take; ++k) addVal(S, cand_vals[k]);
    if (!closure(S, nullptr, true)) return false;
    pruneUngen(S);
    knockout(S);
    return S.nalive <= max_cap;
}

// ---------- Build Set from Program ----------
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
    int ruin_pct = argc > 3 ? std::atoi(argv[3]) : 35;
    int slack_cap = argc > 4 ? std::atoi(argv[4]) : 5;
    double T0 = argc > 5 ? std::atof(argv[5]) : 0.65;

    rng.seed(seed * 0x9E3779B97F4A7C15ULL + 17ULL);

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

        LIMIT = recs[0].limit;
        STARTS = recs[0].starts;
        TARGETS = recs[0].targets;
        TSET.clear();
        for (u64 t : TARGETS) TSET.insert(t);

        std::vector<Prog> lineages;
        std::vector<Set> basin_sets;
        for (auto &r : recs) {
            if (verifyProg(r.prog)) {
                Set s_tmp;
                if (progToSet(r.prog, s_tmp)) {
                    pruneUngen(s_tmp);
                    knockout(s_tmp);
                    lineages.push_back(r.prog);
                    basin_sets.push_back(std::move(s_tmp));
                }
            }
        }
        if (lineages.empty()) continue;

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

        // Immediate check if Horn knockout on initial set already shrank below bestN!
        if (S.nalive < bestN) {
            Prog p0;
            if (scheduleRescue48(S, best_prog, 320, p0) && (int)p0.size() < bestN) {
                best_prog = p0;
                bestN = (int)best_prog.size();
            }
        }

        double t_start = nowSec();
        double deadline = t_start + secs;
        TABU.clear();
        ACC = 0;

        int cur = S.nalive;
        int minCur = cur;
        long iters = 0, accepts = 0, ruin_ok = 0, cross_ok = 0, wins = 0, sched_fails = 0;
        int stag = 0;
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        while (true) {
            if ((++iters & 31) == 0) {
                if (nowSec() >= deadline) break;
            }
            double frac = std::min(1.0, (nowSec() - t_start) / std::max(0.01, secs));
            double T = T0 * (1.0 - 0.72 * frac);

            // Periodic Deep Ruin or Multi-Basin Reset when stagnating
            if (stag >= 320) {
                stag = 0;
                if (basin_sets.size() >= 2 && (rng() % 100) < 40) {
                    S = basin_sets[rng() % basin_sets.size()];
                } else {
                    S = best_set;
                }
                jBegin(S);
                if (deepBackboneRuin(S, ruin_pct, slack_cap + 2)) {
                    JON = false;
                    JRN.clear();
                    cur = S.nalive;
                    ruin_ok++;
                    if (cur < bestN) {
                        Prog pr;
                        if (scheduleRescue48(S, best_prog, 320, pr) && (int)pr.size() < bestN) {
                            best_prog = pr;
                            bestN = (int)pr.size();
                            best_set = S;
                            bestSetN = cur;
                            wins++;
                        } else {
                            sched_fails++;
                        }
                    }
                    continue;
                } else {
                    jUndo(S);
                    cur = S.nalive;
                }
            }

            jBegin(S);
            bool ok_move = false;
            int roll = (int)(rng() % 100);

            if (roll < 38) {
                // Move 1: Connected K=1..4 Multiplicative/Shared Hub Cut + Multi-Target Bilinear/Cover Regrowth
                int k_pct = (roll < 10) ? std::max(15, ruin_pct) : 8;
                int k_nodes = (roll < 10) ? std::max(3, ruin_pct / 8) : (1 + (int)(rng() % 3));
                std::vector<int> hubs;
                for (size_t i = S.ns; i < S.N.size(); ++i) {
                    if (S.N[i].alive && !S.N[i].target) hubs.push_back((int)i);
                }
                if (!hubs.empty()) {
                    std::unordered_set<u64> forbid;
                    std::vector<int> cut{hubs[rng() % hubs.size()]};
                    for (int c = 1; c < k_nodes; ++c) {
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
                    (void)k_pct;
                    for (int u : cut) {
                        forbid.insert(S.N[u].v);
                        killVal(S, u);
                    }
                    if (regrowMultiTarget(S, forbid, (int)cut.size() + slack_cap + 2)) {
                        pruneUngen(S);
                        knockout(S);
                        ok_move = true;
                    }
                }
            } else if (roll < 70) {
                // Move 2: Bilinear Near-Miss Anchor Injection (y = A*B +- R) + Global Horn Knockout
                std::vector<int> al, nonS;
                for (size_t i = 0; i < S.N.size(); ++i) {
                    if (S.N[i].alive) {
                        al.push_back((int)i);
                        if ((int)i >= S.ns) nonS.push_back((int)i);
                    }
                }
                if (!nonS.empty() && al.size() >= 2) {
                    int y = nonS[rng() % nonS.size()];
                    u64 t = S.N[y].v;
                    for (int tr = 0; tr < 36 && !ok_move; ++tr) {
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
                            // Check if R is alive or 1-op derivable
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
                                knockout(S, prot);
                                ok_move = true;
                            }
                            break;
                        }
                    }
                }
            } else if (roll < 82 && basin_sets.size() >= 2) {
                // Move 3: Multi-Basin Set Crossover + Horn Knockout Collapse
                const Set &other = basin_sets[rng() % basin_sets.size()];
                if (basinCrossover(S, other, bestN + slack_cap)) {
                    cross_ok++;
                    ok_move = true;
                }
            } else {
                // Move 4: Shared 1-op Helper Bridge + Knockout (or Uphill Kick)
                std::vector<int> al, nonS;
                for (size_t i = 0; i < S.N.size(); ++i) {
                    if (S.N[i].alive) {
                        al.push_back((int)i);
                        if ((int)i >= S.ns) nonS.push_back((int)i);
                    }
                }
                if (!nonS.empty()) {
                    int y = nonS[rng() % nonS.size()];
                    Inv iv[6];
                    for (int tr = 0; tr < 32 && !ok_move; ++tr) {
                        int w = al[rng() % al.size()];
                        if (w == y) continue;
                        int n = invs(S.N[y].v, S.N[w].v, iv);
                        if (!n) continue;
                        u64 z = iv[rng() % n].y;
                        if (z < 1 || z > LIMIT || S.find(z) >= 0 || isTabu(z)) continue;
                        // Check z is 1-op derivable from alive
                        bool z_der = false;
                        Inv iv2[6];
                        for (int a : al) {
                            int m = invs(z, S.N[a].v, iv2);
                            for (int k = 0; k < m; ++k) if (S.find(iv2[k].y) >= 0) { z_der = true; break; }
                            if (z_der) break;
                        }
                        if (!z_der) continue;
                        int zi = addVal(S, z);
                        if (closure(S, nullptr, true)) {
                            if (roll < 94) knockout(S, {zi});
                            ok_move = true;
                        }
                    }
                }
            }

            if (!ok_move || !closure(S, nullptr, true)) {
                jUndo(S);
                stag++;
                continue;
            }

            int nw = S.nalive;
            int d = nw - cur;
            bool accept = (nw <= bestN + slack_cap) &&
                          (d <= 0 || u01(rng) < std::exp(-(double)d / std::max(T, 0.05)));
            if (!accept) {
                jUndo(S);
                stag++;
                continue;
            }

            for (const auto &e : JRN) {
                if (e.kind == 0 && e.sz == 1 && !S.N[e.i].alive) TABU[S.N[e.i].v] = ACC;
            }
            ACC++;
            JON = false;
            JRN.clear();
            accepts++;
            if (nw < cur) stag = 0; else stag++;
            cur = nw;
            if (cur < minCur) minCur = cur;

            if (cur < bestSetN) {
                best_set = S;
                bestSetN = cur;
            }

            if (cur < bestN) {
                Prog cand_p;
                if (scheduleRescue48(S, best_prog, 320, cand_p) && (int)cand_p.size() < bestN) {
                    best_prog = cand_p;
                    bestN = (int)cand_p.size();
                    wins++;
                    stag = 0;
                    // Add newly discovered collapsed basin to crossover pool!
                    if (basin_sets.size() < 8) basin_sets.push_back(S);
                } else {
                    sched_fails++;
                }
            }

            // Periodic dead-node compaction
            if (S.N.size() > (size_t)(4 * (S.nalive + S.ns) + 256)) {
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
        }

        double elapsed = nowSec() - t_start;
        std::fprintf(
            stderr,
            "genesis_ruin %s basins=%zu init=%d best=%d gain=%d minSet=%d iters=%ld acc=%ld ruin=%ld cross=%ld wins=%ld schedFail=%ld time=%.2fs\n",
            id.c_str(), basin_sets.size(), initBestN, bestN, initBestN - bestN,
            minCur, iters, accepts, ruin_ok, cross_ok, wins, sched_fails, elapsed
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
