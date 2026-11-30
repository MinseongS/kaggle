// Shared core extracted from walk.cpp: state, DCE, topo, register scheduler, inverse ops.
#pragma once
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
static void compact(State &S) {
    std::vector<int> mp(S.V.size(), -1); std::vector<Val> nv;
    for (size_t i = 0; i < S.V.size(); i++) if (S.V[i].alive) { mp[i] = (int)nv.size(); nv.push_back(S.V[i]); }
    for (auto &x : nv) if (!x.start) { x.a = mp[x.a]; x.b = mp[x.b]; }
    S.V.swap(nv);
}
