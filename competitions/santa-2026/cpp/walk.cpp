// Santa 2026 — own value-set local search ("walk") v1.
// State = set of values with one derivation each (DAG). Score = #non-start values.
// Move  = pick value x, remove x + its private cone, re-derive x from the remaining set with
//         c new values (c = 1..4) via meet-in-the-middle; accept if c <= |cone| (+ annealing slack).
// Every accepted state that improves the best is register-scheduled (<=48 live) before being kept.
//
// stdin : per puzzle 2 lines:  "id limit ns s.. nt t.."  then  "n op a b d ..." (initial program)
// stdout: per puzzle 1 line :  "id n op a b d ..."  (best program found)
// args  : seconds_per_puzzle seed
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

typedef unsigned long long u64;
typedef __uint128_t u128;
static const int NR = 48;
static u64 LIMIT;

static inline bool apply(char op, u64 a, u64 b, u64 &out) {
    switch (op) {
        case '+': { u64 s = a + b; if (s < a || s > LIMIT) return false; out = s; return true; }
        case '-': if (a <= b) return false; out = a - b; return true;
        case '*': { u128 p = (u128)a * b; if (p > LIMIT) return false; out = (u64)p; return true; }
        case '/': if (b == 0 || a % b) return false; out = a / b; return true;
    }
    return false;
}

// ---------- fast open-addressing set/map u64 -> int ----------
struct HMap {
    std::vector<u64> k; std::vector<int> v; std::vector<uint32_t> g; uint32_t gen = 1; size_t mask = 0;
    void reset(size_t cap) {
        size_t n = 16; while (n < cap * 2) n <<= 1;
        if (n > k.size()) { k.assign(n, 0); v.assign(n, 0); g.assign(n, 0); gen = 0; }
        mask = k.size() - 1; ++gen;
    }
    static inline size_t h(u64 x) { x ^= x >> 31; x *= 0x9E3779B97F4A7C15ULL; x ^= x >> 29; return (size_t)x; }
    inline int get(u64 key) const { size_t i = h(key) & mask; while (g[i] == gen) { if (k[i] == key) return v[i]; i = (i + 1) & mask; } return -1; }
    inline bool put(u64 key, int val) { size_t i = h(key) & mask; while (g[i] == gen) { if (k[i] == key) return false; i = (i + 1) & mask; } g[i] = gen; k[i] = key; v[i] = val; return true; }
};

// ---------- state ----------
struct Val { u64 v; char op; int a, b; bool start, target; bool alive; };
struct State {
    std::vector<Val> V;  // index space; dead entries have alive=false
    int ns = 0;
    int cost() const { int c = 0; for (auto &x : V) if (x.alive && !x.start) c++; return c; }
};

static std::vector<u64> STARTS, TARGETS;
static std::unordered_set<u64> TSET;
static std::mt19937_64 rng(1);

// ---------- program <-> state ----------
static bool fromProgram(const std::vector<std::array<int, 4>> &prog, const std::vector<char> &ops, State &S) {
    S.V.clear(); S.ns = (int)STARTS.size();
    std::unordered_map<u64, int> idx;
    for (int i = 0; i < S.ns; i++) { S.V.push_back({STARTS[i], 0, -1, -1, true, (bool)TSET.count(STARTS[i]), true}); idx.emplace(STARTS[i], i); }
    int reg[NR]; for (int i = 0; i < NR; i++) reg[i] = -1;
    for (int i = 0; i < S.ns; i++) reg[i] = idx[STARTS[i]];
    for (size_t k = 0; k < prog.size(); k++) {
        auto &p = prog[k]; char op = ops[k];
        int ia = reg[p[1]], ib = reg[p[2]]; if (ia < 0 || ib < 0) return false;
        u64 out; if (!apply(op, S.V[ia].v, S.V[ib].v, out)) return false;
        auto it = idx.find(out);
        if (it == idx.end()) { S.V.push_back({out, op, ia, ib, false, (bool)TSET.count(out), true}); int id = (int)S.V.size() - 1; idx.emplace(out, id); reg[p[3]] = id; }
        else reg[p[3]] = it->second;  // recomputation: keep first derivation
    }
    for (u64 t : TARGETS) if (!idx.count(t)) return false;
    return true;
}

// users count & dead-code elimination
static void computeUsers(const State &S, std::vector<int> &users) {
    users.assign(S.V.size(), 0);
    for (auto &x : S.V) if (x.alive && !x.start) { users[x.a]++; users[x.b]++; }
}
static void dce(State &S) {
    std::vector<int> users; computeUsers(S, users);
    bool ch = true;
    while (ch) {
        ch = false;
        for (size_t i = 0; i < S.V.size(); i++) {
            auto &x = S.V[i];
            if (x.alive && !x.start && !x.target && users[i] == 0) { x.alive = false; users[x.a]--; users[x.b]--; ch = true; }
        }
    }
}

// topological order (DFS); returns false on cycle
static bool topo(const State &S, std::vector<int> &order) {
    order.clear(); std::vector<char> st(S.V.size(), 0);
    std::vector<std::pair<int, int>> stk;
    for (size_t r = 0; r < S.V.size(); r++) {
        if (!S.V[r].alive || st[r]) continue;
        stk.push_back({(int)r, 0});
        while (!stk.empty()) {
            auto &[u, ph] = stk.back();
            const Val &x = S.V[u];
            if (ph == 0) {
                if (st[u] == 2) { stk.pop_back(); continue; }
                if (st[u] == 1) return false;
                st[u] = 1; ph = 1;
                if (!x.start) { int a = x.a, b = x.b; if (st[b] != 2) stk.push_back({b, 0}); if (st[a] != 2) stk.push_back({a, 0}); }
                continue;
            }
            // children done?
            if (!x.start && (st[x.a] != 2 || st[x.b] != 2)) {
                if (st[x.a] == 1 && x.a != u) return false;
                if (st[x.b] == 1 && x.b != u) return false;
                // push unfinished children again
                if (st[x.a] == 0) { stk.push_back({x.a, 0}); continue; }
                if (st[x.b] == 0) { stk.push_back({x.b, 0}); continue; }
            }
            st[u] = 2; order.push_back(u); stk.pop_back();
        }
    }
    return true;
}

// ---------- register scheduling ----------
// list scheduling: among ready nodes choose the one minimising live-register growth; random tie-break.
static bool schedule(const State &S, std::vector<std::array<int, 4>> &prog, std::vector<char> &ops, int tries) {
    int n = (int)S.V.size();
    std::vector<std::vector<int>> usersOf(n);
    std::vector<int> nOps(n, 0);
    for (int i = 0; i < n; i++) if (S.V[i].alive && !S.V[i].start) {
        usersOf[S.V[i].a].push_back(i); if (S.V[i].b != S.V[i].a) usersOf[S.V[i].b].push_back(i);
    }
    for (int t = 0; t < std::max(1, tries); t++) {
        std::vector<int> remUses(n, 0), pend(n, 0), reg(n, -1);
        for (int i = 0; i < n; i++) if (S.V[i].alive) remUses[i] = (int)usersOf[i].size();
        int free_[NR]; int nfree = 0; bool used[NR] = {false};
        int live = 0;
        for (int i = 0; i < S.ns; i++) { reg[i] = i; used[i] = true; live++; }
        for (int r = NR - 1; r >= 0; r--) if (!used[r]) free_[nfree++] = r;
        // starts with no uses free immediately
        for (int i = 0; i < S.ns; i++) if (remUses[i] == 0) { free_[nfree++] = reg[i]; live--; }
        std::vector<int> ready;
        for (int i = 0; i < n; i++) if (S.V[i].alive && !S.V[i].start) {
            int a = S.V[i].a, b = S.V[i].b;
            pend[i] = (!S.V[a].start) + (b != a && !S.V[b].start);
            if (pend[i] == 0) ready.push_back(i);
        }
        prog.clear(); ops.clear();
        int total = 0; for (int i = 0; i < n; i++) if (S.V[i].alive && !S.V[i].start) total++;
        bool ok = true;
        for (int step = 0; step < total; step++) {
            if (ready.empty()) { ok = false; break; }
            int bi = -1, bs = 1 << 30;
            for (size_t k = 0; k < ready.size(); k++) {
                int i = ready[k]; const Val &x = S.V[i];
                int freed = (remUses[x.a] == 1) + (x.b != x.a && remUses[x.b] == 1);
                int grow = (usersOf[i].empty() ? 0 : 1) - freed;
                int sc = grow * 4 + (t ? (int)(rng() % 4) : 0);
                if (sc < bs) { bs = sc; bi = (int)k; }
            }
            int i = ready[bi]; ready[bi] = ready.back(); ready.pop_back();
            const Val &x = S.V[i];
            int ra = reg[x.a], rb = reg[x.b];
            // free operands whose last use this is (dest may reuse them)
            if (--remUses[x.a] == 0) { free_[nfree++] = ra; live--; }
            if (x.b != x.a && --remUses[x.b] == 0) { free_[nfree++] = rb; live--; }
            if (nfree == 0) { ok = false; break; }
            int d = free_[--nfree]; live++;
            reg[i] = d;
            prog.push_back({0, ra, rb, d}); ops.push_back(x.op);
            if (usersOf[i].empty()) { free_[nfree++] = d; live--; }
            for (int u : usersOf[i]) if (--pend[u] == 0) ready.push_back(u);
        }
        if (ok) return true;
    }
    return false;
}

// ---------- rebuild move ----------
struct Inv { u64 y; char op; bool xFirst; };
static inline int invs(u64 t, u64 a, Inv *o) {
    int n = 0;
    if (t > a) o[n++] = {t - a, '+', true};
    if (a > t) o[n++] = {a - t, '-', true};
    if (t + a > t && t + a <= LIMIT) o[n++] = {t + a, '-', false};
    if (a > 1 && t % a == 0) o[n++] = {t / a, '*', true};
    if (a % t == 0 && a / t > 1) o[n++] = {a / t, '/', true};
    if (a > 1) { u128 p = (u128)t * a; if (p <= LIMIT) o[n++] = {(u64)p, '/', false}; }
    return n;
}

static HMap HW, HP;  // HW: remaining values; HP: pair values of remaining set
struct PairV { u64 v; char op; int a, b; };
static std::vector<PairV> pairs;
static std::vector<int> Widx;

// derivation plan: new values to append (each refers to state indices or plan indices encoded as -(k+1))
struct NewV { u64 v; char op; int a, b; };

static void buildPairs(const State &S) {
    pairs.clear();
    const char opsArr[4] = {'+', '-', '*', '/'};
    HP.reset(Widx.size() * Widx.size() * 2 + 16);
    for (size_t i = 0; i < Widx.size(); i++) for (size_t j = 0; j < Widx.size(); j++) {
        int a = Widx[i], b = Widx[j];
        for (char op : opsArr) {
            if ((op == '+' || op == '*') && j < i) continue;
            u64 v; if (!apply(op, S.V[a].v, S.V[b].v, v)) continue;
            if (HW.get(v) >= 0) continue;
            if (HP.put(v, (int)pairs.size())) pairs.push_back({v, op, a, b});
        }
    }
}

// find derivation of t with exactly c new values (c=1..3; c=4 partially). Returns plan (last = t).
static char avoidOp; static int avoidA, avoidB;
static bool derive(const State &S, u64 t, int c, std::vector<NewV> &plan) {
    Inv iv[6], iv2[6];
    plan.clear();
    if (c == 1) {
        std::vector<NewV> hits;
        for (int a : Widx) { int n = invs(t, S.V[a].v, iv); for (int q = 0; q < n; q++) { int b = HW.get(iv[q].y); if (b >= 0) {
            NewV h{t, iv[q].op, iv[q].xFirst ? a : b, iv[q].xFirst ? b : a};
            if (h.op == avoidOp && ((h.a == avoidA && h.b == avoidB) || ((h.op == '+' || h.op == '*') && h.a == avoidB && h.b == avoidA))) continue;
            hits.push_back(h); } } }
        if (hits.empty()) return false;
        plan.push_back(hits[rng() % hits.size()]); return true;
    }
    if (c == 2) {
        std::vector<std::pair<int, Inv>> hits; std::vector<int> pa;
        for (int a : Widx) { int n = invs(t, S.V[a].v, iv); for (int q = 0; q < n; q++) { int p = HP.get(iv[q].y); if (p >= 0) { hits.push_back({p, iv[q]}); pa.push_back(a); } } }
        if (hits.empty()) return false;
        size_t k = rng() % hits.size(); int p = hits[k].first; Inv w = hits[k].second; int a = pa[k];
        auto &P = pairs[p]; plan.push_back({P.v, P.op, P.a, P.b});
        plan.push_back({t, w.op, w.xFirst ? a : -1, w.xFirst ? -1 : a}); return true;
    }
    if (c == 3) {
        // p o q, both pairs
        size_t start = rng() % (pairs.size() + 1);
        for (size_t kk = 0; kk < pairs.size(); kk++) {
            size_t k = (start + kk) % pairs.size();
            int n = invs(t, pairs[k].v, iv);
            for (int q = 0; q < n; q++) { int p2 = HP.get(iv[q].y); if (p2 >= 0 && p2 != (int)k) {
                auto &A = pairs[k], &B = pairs[p2];
                plan.push_back({A.v, A.op, A.a, A.b}); plan.push_back({B.v, B.op, B.a, B.b});
                plan.push_back({t, iv[q].op, iv[q].xFirst ? -1 : -2, iv[q].xFirst ? -2 : -1}); return true; } }
        }
        // chain a o (b o pair)
        for (int a : Widx) { int n = invs(t, S.V[a].v, iv); for (int q = 0; q < n; q++) {
            u64 y = iv[q].y;
            for (int b : Widx) { int n2 = invs(y, S.V[b].v, iv2); for (int q2 = 0; q2 < n2; q2++) { int p = HP.get(iv2[q2].y); if (p >= 0) {
                auto &P = pairs[p]; plan.push_back({P.v, P.op, P.a, P.b});
                plan.push_back({y, iv2[q2].op, iv2[q2].xFirst ? b : -1, iv2[q2].xFirst ? -1 : b});
                plan.push_back({t, iv[q].op, iv[q].xFirst ? a : -2, iv[q].xFirst ? -2 : a}); return true; } } }
        } }
        return false;
    }
    return false;
}

// private cone of x: x plus non-target non-start ancestors used only within the cone
static void privateCone(const State &S, int x, const std::vector<int> &users, std::vector<int> &cone) {
    cone.clear(); cone.push_back(x);
    std::vector<int> cnt(S.V.size(), 0);  // uses from inside cone
    std::vector<char> in(S.V.size(), 0); in[x] = 1;
    for (size_t h = 0; h < cone.size(); h++) {
        const Val &v = S.V[cone[h]]; if (v.start) continue;
        int ch[2] = {v.a, v.b};
        for (int k = 0; k < (v.a == v.b ? 1 : 2); k++) {
            int u = ch[k]; cnt[u] += (v.a == v.b) ? 2 : 1;
            const Val &w = S.V[u];
            if (!in[u] && !w.start && !w.target && cnt[u] == users[u]) { in[u] = 1; cone.push_back(u); }
        }
    }
}

static bool reaches(const State &S, int from, int target) {  // does `from` depend on `target`?
    std::vector<int> st{from}; std::vector<char> seen(S.V.size(), 0);
    while (!st.empty()) { int u = st.back(); st.pop_back(); if (u == target) return true; if (seen[u]) continue; seen[u] = 1; const Val &x = S.V[u]; if (!x.start) { st.push_back(x.a); st.push_back(x.b); } }
    return false;
}

// try to re-derive x with fewer/equal values; returns delta (new - old) or 99 if none
static int tryRebuild(State &S, int x, int slack, bool apply_) {
    std::vector<int> users; computeUsers(S, users);
    std::vector<int> cone; privateCone(S, x, users, cone);
    int old = (int)cone.size();
    std::vector<char> inCone(S.V.size(), 0); for (int c : cone) inCone[c] = 1;
    Widx.clear(); HW.reset(S.V.size() + 16);
    for (size_t i = 0; i < S.V.size(); i++) if (S.V[i].alive && !inCone[i]) { Widx.push_back((int)i); HW.put(S.V[i].v, (int)i); }
    // values that depend on x must not be used as operands (cycle) -> exclude descendants of x
    {
        std::vector<int> bad;
        for (int w : Widx) if (reaches(S, w, x)) bad.push_back(w);
        if (!bad.empty()) {
            std::vector<char> isBad(S.V.size(), 0); for (int b : bad) isBad[b] = 1;
            std::vector<int> W2; HW.reset(S.V.size() + 16);
            for (int w : Widx) if (!isBad[w]) { W2.push_back(w); HW.put(S.V[w].v, w); }
            Widx.swap(W2);
        }
    }
    u64 t = S.V[x].v;
    std::vector<NewV> plan;
    int maxc = std::min(3, old + slack);
    bool pairsBuilt = false;
    for (int c = 1; c <= maxc; c++) {
        if (c >= 2 && !pairsBuilt) { buildPairs(S); pairsBuilt = true; }
        avoidOp = S.V[x].op; avoidA = S.V[x].a; avoidB = S.V[x].b;
        if (!derive(S, t, c, plan)) continue;
        int delta = c - old;
        if (!apply_) return delta;
        // apply: kill cone, append new values (except last -> reuse x slot)
        for (int cidx : cone) if (cidx != x) S.V[cidx].alive = false;
        std::vector<int> ids;
        for (size_t k = 0; k < plan.size(); k++) {
            auto &p = plan[k];
            int a = p.a < 0 ? ids[-p.a - 1] : p.a, b = p.b < 0 ? ids[-p.b - 1] : p.b;
            if (k + 1 == plan.size()) { S.V[x].op = p.op; S.V[x].a = a; S.V[x].b = b; ids.push_back(x); }
            else {
                int hit = HW.get(p.v);
                if (hit >= 0) { ids.push_back(hit); continue; }
                S.V.push_back({p.v, p.op, a, b, false, (bool)TSET.count(p.v), true}); ids.push_back((int)S.V.size() - 1);
            }
        }
        return delta;
    }
    return 99;
}


// helper move: add z = a o b (pair of existing values) that re-derives >=1 existing values y as y = z o w
// (w existing), freeing y's private cone. gain = sum(cone(y)-1) - 1.
static int tryHelper(State &S, int samples) {
    std::vector<int> users; computeUsers(S, users);
    Widx.clear(); HW.reset(S.V.size() + 16);
    for (size_t i = 0; i < S.V.size(); i++) if (S.V[i].alive) { Widx.push_back((int)i); HW.put(S.V[i].v, (int)i); }
    buildPairs(S);
    if (pairs.empty()) return 99;
    std::vector<int> coneSz(S.V.size(), 0); std::vector<int> cone;
    for (int y : Widx) if (!S.V[y].start) { privateCone(S, y, users, cone); coneSz[y] = (int)cone.size(); }
    Inv iv[6];
    int bestGain = 0; int bestP = -1;
    for (int sIt = 0; sIt < samples; sIt++) {
        int p = (int)(rng() % pairs.size()); u64 z = pairs[p].v;
        int gain = -1;
        for (int y : Widx) {
            if (S.V[y].start || coneSz[y] < 2) continue;
            int n = invs(S.V[y].v, z, iv);
            for (int q = 0; q < n; q++) { int w = HW.get(iv[q].y); if (w >= 0 && w != y && !reaches(S, w, y)) { gain += coneSz[y] - 1; break; } }
        }
        if (gain > bestGain || (gain == bestGain && gain >= 0 && bestP < 0)) { bestGain = gain; bestP = p; }
    }
    if (bestP < 0) return 99;
    // apply: add z, re-derive each beneficiary
    auto P = pairs[bestP];
    S.V.push_back({P.v, P.op, P.a, P.b, false, (bool)TSET.count(P.v), true});
    int zi = (int)S.V.size() - 1;
    for (int y : Widx) {
        if (S.V[y].start || coneSz[y] < 2) continue;
        int n = invs(S.V[y].v, P.v, iv);
        for (int q = 0; q < n; q++) { int w = HW.get(iv[q].y); if (w >= 0 && w != y && !reaches(S, w, y)) {
            S.V[y].op = iv[q].op; S.V[y].a = iv[q].xFirst ? zi : w; S.V[y].b = iv[q].xFirst ? w : zi; break; } }
    }
    return -bestGain;
}

static void compact(State &S) {
    std::vector<int> mp(S.V.size(), -1); std::vector<Val> nv;
    for (size_t i = 0; i < S.V.size(); i++) if (S.V[i].alive) { mp[i] = (int)nv.size(); nv.push_back(S.V[i]); }
    for (auto &x : nv) if (!x.start) { x.a = mp[x.a]; x.b = mp[x.b]; }
    S.V.swap(nv);
}

int main(int argc, char **argv) {
    double secs = argc > 1 ? atof(argv[1]) : 10; u64 seed = argc > 2 ? strtoull(argv[2], 0, 10) : 1;
    rng.seed(seed);
    std::string l1, l2;
    while (std::getline(std::cin, l1) && std::getline(std::cin, l2)) {
        std::istringstream s1(l1), s2(l2);
        std::string id; s1 >> id >> LIMIT;
        int ns; s1 >> ns; STARTS.assign(ns, 0); for (auto &x : STARTS) s1 >> x;
        int nt; s1 >> nt; TARGETS.assign(nt, 0); for (auto &x : TARGETS) s1 >> x;
        TSET.clear(); for (u64 t : TARGETS) TSET.insert(t);
        int n; s2 >> n; std::vector<std::array<int, 4>> prog(n); std::vector<char> ops(n);
        for (int i = 0; i < n; i++) { std::string op; s2 >> op >> prog[i][1] >> prog[i][2] >> prog[i][3]; ops[i] = op[0]; }
        State S; bool ok = fromProgram(prog, ops, S);
        std::vector<std::array<int, 4>> bestProg = prog; std::vector<char> bestOps = ops;
        if (ok) {
            dce(S); compact(S);
            int cur = S.cost(), best = n;
            {   std::vector<std::array<int, 4>> p2; std::vector<char> o2;
                if (cur < best && schedule(S, p2, o2, 50)) { best = cur; bestProg = p2; bestOps = o2; } }
            auto t0 = std::chrono::steady_clock::now();
            long it = 0;
            while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs) {
                it++;
                std::vector<int> cand; for (size_t i = 0; i < S.V.size(); i++) if (S.V[i].alive && !S.V[i].start) cand.push_back((int)i);
                if (cand.empty()) break;
                int x = cand[rng() % cand.size()];
                State backup = S;
                int slack = (rng() % 100 < 3) ? 1 : 0;
                int d = (rng() % 100 < 10) ? tryHelper(S, 200) : tryRebuild(S, x, slack, true);
                if (d == 99) { S = backup; continue; }
                dce(S);
                std::vector<int> ord; if (!topo(S, ord)) { S = backup; continue; }
                compact(S);
                cur = S.cost();
                if (cur < best) {
                    std::vector<std::array<int, 4>> p2; std::vector<char> o2;
                    if (schedule(S, p2, o2, 50)) { best = cur; bestProg = p2; bestOps = o2; }
                    else { S = backup; cur = S.cost(); }
                } else if (cur > best + 3) { S = backup; cur = S.cost(); }
            }
            fprintf(stderr, "%s start %d best %d iters %ld cur %d\n", id.c_str(), n, best, it, cur);
        }
        printf("%s %zu", id.c_str(), bestProg.size());
        for (size_t i = 0; i < bestProg.size(); i++) printf(" %c %d %d %d", bestOps[i], bestProg[i][1], bestProg[i][2], bestProg[i][3]);
        printf("\n"); fflush(stdout);
    }
}
