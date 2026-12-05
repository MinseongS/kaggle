// Santa 2026 — vwalk v0 (track E1): value-SET annealing with exact knockout.
// Design sources (read only, not run): goodpjw2008 triwalk (Apache-2.0) set state / swap / rebuild,
// Ross Wade setwalk (CC0) knockout-by-closure and slack annealing. Own code; see research/engine/PLAN.md.
//
// State   : set V of computed values (+ fixed starts). Valid iff every target is generable from starts using
//           derivations whose operands are in V (Horn closure). Values not needed are knocked out.
// Table   : for each value, ALL derivations a∘b within the current set (maintained incrementally).
// Moves   : ADD   z = a∘b that also re-derives an existing value (z∘w = y), then greedy knockout pass.
//           DROP  non-target x, repair lost targets/values with up to 3 targeted adds, then knockout.
//           KICK  add a random helper without knockout (growth), cost capped at best+cap.
// Accept  : Metropolis on |V| (temperature T), hard cap best+cap. Registers: on every new best, derivations are
//           chosen from the closure order and list-scheduled to 48 regs (several randomised tries).
// I/O     : same protocol as bin/walk:  vwalk secs seed [T cap nearMissPct]   (T<=0: threshold mode, slack cycles 0..cap)
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

typedef unsigned long long u64;
typedef __uint128_t u128;
static const int NR = 48;
static u64 LIMIT;
static std::mt19937_64 rng(1);

static inline bool apply(char op, u64 a, u64 b, u64 &out) {
    switch (op) {
        case '+': { u64 s = a + b; if (s < a || s > LIMIT) return false; out = s; return true; }
        case '-': if (a <= b) return false; out = a - b; return true;
        case '*': { u128 p = (u128)a * b; if (p > LIMIT) return false; out = (u64)p; return true; }
        case '/': if (b == 0 || a % b) return false; out = a / b; return true;
    }
    return false;
}
// all (y, op, xFirst) with  x op y = t (xFirst) or y op x = t
struct Inv { u64 y; char op; bool xFirst; };
static inline int invs(u64 t, u64 x, Inv *o) {
    int n = 0;
    if (t > x) o[n++] = {t - x, '+', true};
    if (x > t) o[n++] = {x - t, '-', true};
    if (t + x > t && t + x <= LIMIT) o[n++] = {t + x, '-', false};
    if (x > 1 && t % x == 0) o[n++] = {t / x, '*', true};
    if (x % t == 0 && x / t > 1) o[n++] = {x / t, '/', true};
    if (x > 1) { u128 p = (u128)t * x; if (p <= LIMIT) o[n++] = {(u64)p, '/', false}; }
    return n;
}

struct Der { char op; int a, b; };
struct Node { u64 v; bool start, target, alive; std::vector<Der> ders; };

struct Set {
    std::vector<Node> N;
    std::unordered_map<u64, int> idx;  // value -> node (alive or dead; dead nodes revived on re-add)
    int ns = 0, nalive = 0;            // nalive = alive non-start nodes
    int find(u64 v) const { auto it = idx.find(v); return (it == idx.end() || !N[it->second].alive) ? -1 : it->second; }
};

static std::vector<u64> STARTS, TARGETS;

// enumerate derivations of node i from alive nodes (O(n))
static void deriveAll(Set &S, int i) {
    auto &nd = S.N[i]; nd.ders.clear(); if (nd.start) return;
    Inv iv[6];
    for (size_t a = 0; a < S.N.size(); a++) {
        if (!S.N[a].alive || (int)a == i) continue;
        int n = invs(nd.v, S.N[a].v, iv);
        for (int q = 0; q < n; q++) {
            int b = S.find(iv[q].y); if (b < 0 || b == i) continue;
            Der d{iv[q].op, iv[q].xFirst ? (int)a : b, iv[q].xFirst ? b : (int)a};
            if ((d.op == '+' || d.op == '*') && d.a > d.b) continue;  // canonical for commutative
            nd.ders.push_back(d);
        }
        // a∘a forms
        u64 o;
        if ((int)a < (int)S.N.size()) {
            if (apply('+', S.N[a].v, S.N[a].v, o) && o == nd.v) nd.ders.push_back({'+', (int)a, (int)a});
            if (apply('*', S.N[a].v, S.N[a].v, o) && o == nd.v) nd.ders.push_back({'*', (int)a, (int)a});
        }
    }
    std::sort(nd.ders.begin(), nd.ders.end(), [](const Der &x, const Der &y) { return x.op != y.op ? x.op < y.op : x.a != y.a ? x.a < y.a : x.b < y.b; });
    nd.ders.erase(std::unique(nd.ders.begin(), nd.ders.end(), [](const Der &x, const Der &y) { return x.op == y.op && x.a == y.a && x.b == y.b; }), nd.ders.end());
}

// add value z (alive); register its derivations and derivations of others that use z
static int addVal(Set &S, u64 z) {
    int i;
    auto it = S.idx.find(z);
    if (it != S.idx.end()) { i = it->second; if (S.N[i].alive) return i; S.N[i].alive = true; }
    else { i = (int)S.N.size(); S.N.push_back({z, false, false, true, {}}); S.idx.emplace(z, i); }
    S.nalive++;
    deriveAll(S, i);
    Inv iv[6];
    for (size_t y = 0; y < S.N.size(); y++) {
        auto &ny = S.N[y]; if (!ny.alive || ny.start || (int)y == i) continue;
        int n = invs(ny.v, z, iv);
        for (int q = 0; q < n; q++) {
            int w = S.find(iv[q].y); if (w < 0 || w == (int)y) continue;
            Der d{iv[q].op, iv[q].xFirst ? i : w, iv[q].xFirst ? w : i};
            if ((d.op == '+' || d.op == '*') && d.a > d.b) std::swap(d.a, d.b);
            ny.ders.push_back(d);
        }
        u64 o;
        if (apply('+', z, z, o) && o == ny.v) ny.ders.push_back({'+', i, i});
        if (apply('*', z, z, o) && o == ny.v) ny.ders.push_back({'*', i, i});
    }
    return i;
}
static void killVal(Set &S, int i) { if (S.N[i].alive && !S.N[i].start) { S.N[i].alive = false; S.nalive--; } }

// Horn closure over alive nodes, optionally excluding one node. Fills `ord` (generation order) and `gen`.
static std::vector<int> ORD; static std::vector<char> GEN; static std::vector<int> PEND;
static bool closure(const Set &S, int excl, bool needAllTargets = true) {
    size_t n = S.N.size(); GEN.assign(n, 0); ORD.clear();
    for (int i = 0; i < S.ns; i++) { GEN[i] = 1; ORD.push_back(i); }
    PEND.clear();
    for (size_t i = S.ns; i < n; i++) if (S.N[i].alive && (int)i != excl) PEND.push_back((int)i);
    bool ch = true;
    while (ch && !PEND.empty()) {
        ch = false; size_t w = 0;
        for (size_t k = 0; k < PEND.size(); k++) {
            int i = PEND[k]; bool ok = false;
            for (auto &d : S.N[i].ders) if (GEN[d.a] && GEN[d.b] && d.a != excl && d.b != excl && S.N[d.a].alive && S.N[d.b].alive) { ok = true; break; }
            if (ok) { GEN[i] = 1; ORD.push_back(i); ch = true; } else PEND[w++] = i;
        }
        PEND.resize(w);
    }
    if (!needAllTargets) return true;
    for (u64 t : TARGETS) { auto it = S.idx.find(t); if (it == S.idx.end() || !GEN[it->second]) return false; }
    return true;
}
// remove alive nodes not generated by the last closure
static void pruneUngen(Set &S) { for (size_t i = S.ns; i < S.N.size(); i++) if (S.N[i].alive && !GEN[i]) killVal(S, (int)i); }

// greedy knockout: random order, drop x if targets still close (also drops what x alone supported)
static void knockout(Set &S, const std::vector<int> &protect = {}) {
    std::vector<int> c; for (size_t i = S.ns; i < S.N.size(); i++) if (S.N[i].alive && !S.N[i].target && std::find(protect.begin(), protect.end(), (int)i) == protect.end()) c.push_back((int)i);
    std::shuffle(c.begin(), c.end(), rng);
    for (int x : c) { if (!S.N[x].alive) continue; if (closure(S, x)) { killVal(S, x); pruneUngen(S); } }
    // drop values no derivation uses (dead ends) — knockout above already covers it
}

// ---------- program extraction + register scheduling ----------
struct Prog { std::vector<std::array<int, 4>> p; std::vector<char> ops; };
static bool schedule(const Set &S, int tries, Prog &out) {
    if (!closure(S, -1)) return false;
    size_t n = S.N.size();
    std::vector<int> pos(n, -1); for (size_t k = 0; k < ORD.size(); k++) pos[ORD[k]] = (int)k;
    // needed set from targets backward, choosing derivation with earliest operands (randomised per try)
    for (int t = 0; t < std::max(1, tries); t++) {
        std::vector<Der> ch(n, Der{0, -1, -1}); std::vector<char> need(n, 0);
        std::vector<int> st;
        for (u64 tv : TARGETS) { int i = S.idx.at(tv); if (!need[i]) { need[i] = 1; st.push_back(i); } }
        while (!st.empty()) {
            int i = st.back(); st.pop_back(); if (S.N[i].start) continue;
            std::vector<const Der *> ok;
            for (auto &d : S.N[i].ders) if (S.N[d.a].alive && S.N[d.b].alive && pos[d.a] >= 0 && pos[d.b] >= 0 && pos[d.a] < pos[i] && pos[d.b] < pos[i]) ok.push_back(&d);
            if (ok.empty()) return false;
            // prefer derivations whose operands are already needed (fewer live values)
            const Der *best = nullptr; int bs = 1 << 30;
            for (auto *d : ok) { int sc = (!need[d->a]) + (!need[d->b]); sc = sc * 8 + (t ? (int)(rng() % 8) : 0); if (sc < bs) { bs = sc; best = d; } }
            ch[i] = *best;
            for (int u : {best->a, best->b}) if (!need[u]) { need[u] = 1; st.push_back(u); }
        }
        // list scheduling (same rule as walk v1)
        std::vector<std::vector<int>> usersOf(n); std::vector<int> pend(n, 0), remUses(n, 0), reg(n, -1);
        int total = 0;
        for (size_t i = S.ns; i < n; i++) if (need[i]) { total++; usersOf[ch[i].a].push_back((int)i); if (ch[i].b != ch[i].a) usersOf[ch[i].b].push_back((int)i); }
        for (size_t i = 0; i < n; i++) remUses[i] = (int)usersOf[i].size();
        int fr[NR]; int nf = 0; bool used[NR] = {false};
        for (int i = 0; i < S.ns; i++) { reg[i] = i; used[i] = true; }
        for (int r = NR - 1; r >= 0; r--) if (!used[r]) fr[nf++] = r;
        for (int i = 0; i < S.ns; i++) if (remUses[i] == 0) fr[nf++] = reg[i];
        std::vector<int> ready;
        for (size_t i = S.ns; i < n; i++) if (need[i]) { int a = ch[i].a, b = ch[i].b; pend[i] = (!S.N[a].start) + (b != a && !S.N[b].start); if (!pend[i]) ready.push_back((int)i); }
        out.p.clear(); out.ops.clear(); bool ok = true;
        for (int s = 0; s < total; s++) {
            if (ready.empty()) { ok = false; break; }
            int bi = -1, bs = 1 << 30;
            for (size_t k = 0; k < ready.size(); k++) {
                int i = ready[k]; int a = ch[i].a, b = ch[i].b;
                int freed = (remUses[a] == 1) + (b != a && remUses[b] == 1);
                int grow = (usersOf[i].empty() ? 0 : 1) - freed;
                int sc = grow * 4 + (t ? (int)(rng() % 4) : 0);
                if (sc < bs) { bs = sc; bi = (int)k; }
            }
            int i = ready[bi]; ready[bi] = ready.back(); ready.pop_back();
            int a = ch[i].a, b = ch[i].b, ra = reg[a], rb = reg[b];
            if (--remUses[a] == 0) fr[nf++] = ra;
            if (b != a && --remUses[b] == 0) fr[nf++] = rb;
            if (nf == 0) { ok = false; break; }
            int d = fr[--nf]; reg[i] = d;
            out.p.push_back({0, ra, rb, d}); out.ops.push_back(ch[i].op);
            if (usersOf[i].empty()) fr[nf++] = d;
            for (int u : usersOf[i]) if (--pend[u] == 0) ready.push_back(u);
        }
        if (ok) return true;
    }
    return false;
}

// ---------- moves ----------
static std::vector<int> aliveIdx(const Set &S, bool withStarts) {
    std::vector<int> v; for (size_t i = withStarts ? 0 : S.ns; i < S.N.size(); i++) if (S.N[i].alive) v.push_back((int)i); return v;
}
// is z derivable in one op from alive values? O(n)
static bool derivable(const Set &S, u64 z) {
    Inv iv[6];
    for (size_t a = 0; a < S.N.size(); a++) if (S.N[a].alive) { int n = invs(z, S.N[a].v, iv); for (int q = 0; q < n; q++) if (S.find(iv[q].y) >= 0) return true; }
    return false;
}
// helper for y: z with z∘w = y (w alive) and z derivable from the set; returns 0 if none found in `tries`
static u64 helperFor(const Set &S, int y, const std::vector<int> &al, int tries) {
    Inv iv[6];
    for (int t = 0; t < tries; t++) {
        int w = al[rng() % al.size()]; if (w == y) continue;
        int n = invs(S.N[y].v, S.N[w].v, iv); if (!n) continue;
        int q = (int)(rng() % n); u64 z = iv[q].y;
        if (z == 0 || S.find(z) >= 0) continue;
        if (derivable(S, z)) return z;
    }
    return 0;
}

// near-miss helper for y:  y = A*B ± R  with A,B alive (B ~ y/A), R alive or 1-op derivable.
// Returns the new values to add (A*B and/or R) in `out`; false if none found in `tries`.
static bool nearMiss(const Set &S, int y, const std::vector<int> &al, int tries, std::vector<u64> &out) {
    u64 t = S.N[y].v;
    for (int k = 0; k < tries; k++) {
        int a = al[rng() % al.size()]; u64 A = S.N[a].v; if (A < 2 || A >= t) continue;
        u64 q = t / A;
        for (u64 B : {q, q + 1}) {
            if (B < 2 || S.find(B) < 0) continue;
            u128 P = (u128)A * B; if (P > LIMIT || P == t) continue;
            u64 p = (u64)P, R = p > t ? p - t : t - p;
            if (R == 0) continue;
            bool pIn = S.find(p) >= 0, rIn = S.find(R) >= 0;
            if (pIn && rIn) continue;  // y already derivable this way
            if (!rIn && !derivable(S, R)) continue;
            out.clear(); if (!pIn) out.push_back(p); if (!rIn) out.push_back(R);
            return true;
        }
    }
    return false;
}

int main(int argc, char **argv) {
    double secs = argc > 1 ? atof(argv[1]) : 10; u64 seed = argc > 2 ? strtoull(argv[2], 0, 10) : 1;
    double T0 = argc > 3 ? atof(argv[3]) : 0.6; int cap = argc > 4 ? atoi(argv[4]) : 4; int nmPct = argc > 5 ? atoi(argv[5]) : 0;  // near-miss share of ADD moves
    rng.seed(seed * 7919 + 17);
    std::string l1, l2;
    while (std::getline(std::cin, l1) && std::getline(std::cin, l2)) {
        std::istringstream s1(l1), s2(l2);
        std::string id; s1 >> id >> LIMIT;
        int ns; s1 >> ns; STARTS.assign(ns, 0); for (auto &x : STARTS) s1 >> x;
        int nt; s1 >> nt; TARGETS.assign(nt, 0); for (auto &x : TARGETS) s1 >> x;
        int n; s2 >> n; Prog init; init.p.resize(n); init.ops.resize(n);
        for (int i = 0; i < n; i++) { std::string op; s2 >> op >> init.p[i][1] >> init.p[i][2] >> init.p[i][3]; init.ops[i] = op[0]; }
        Prog best = init; int bestN = n;
        // build set from program values
        Set S; S.ns = ns;
        for (int i = 0; i < ns; i++) { S.N.push_back({STARTS[i], true, false, true, {}}); S.idx.emplace(STARTS[i], i); }
        {
            u64 R[NR] = {0}; for (int i = 0; i < ns; i++) R[i] = STARTS[i];
            std::vector<u64> vals;
            for (int k = 0; k < n; k++) { u64 o; if (!apply(init.ops[k], R[init.p[k][1]], R[init.p[k][2]], o)) { vals.clear(); break; } R[init.p[k][3]] = o; vals.push_back(o); }
            for (u64 v : vals) if (!S.idx.count(v)) { int i = (int)S.N.size(); S.N.push_back({v, false, false, true, {}}); S.idx.emplace(v, i); S.nalive++; }
        }
        for (u64 t : TARGETS) { auto it = S.idx.find(t); if (it != S.idx.end()) S.N[it->second].target = true; }
        for (size_t i = ns; i < S.N.size(); i++) deriveAll(S, (int)i);
        bool ok = closure(S, -1);
        long it = 0, acc = 0, nbest = 0; double T = T0; int slackCur = 0, minCur = 1 << 30, initSet = -1, schedFail = 0, cur = 0;
        if (ok) {
            pruneUngen(S); knockout(S);
            Prog p; if (S.nalive < bestN && schedule(S, 30, p)) { best = p; bestN = (int)p.p.size(); nbest++; }
            auto t0 = std::chrono::steady_clock::now();
            cur = S.nalive; initSet = cur;
            while (true) {
                if ((++it & 63) == 0) {
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    if (el >= secs) break;
                    T = T0 * (1.0 - 0.7 * el / secs);
                }
                Set B = S;
                auto al = aliveIdx(S, true), nonStart = aliveIdx(S, false);
                if (nonStart.empty()) break;
                int mv = (int)(rng() % 100);
                bool done = false;
                if (mv < 55) {  // ADD helper (or near-miss pair) for a random value, then knockout
                    int y = nonStart[rng() % nonStart.size()];
                    std::vector<u64> zs;
                    if ((int)(rng() % 100) < nmPct) { if (!nearMiss(S, y, al, 40, zs)) zs.clear(); }
                    else { u64 z = helperFor(S, y, al, 40); if (z) zs.push_back(z); }
                    if (!zs.empty()) { std::vector<int> pr; for (u64 z : zs) pr.push_back(addVal(S, z)); knockout(S, pr); done = true; }
                } else if (mv < 90) {  // DROP + repair
                    std::vector<int> c; for (int x : nonStart) if (!S.N[x].target) c.push_back(x);
                    if (!c.empty()) {
                        int x = c[rng() % c.size()]; killVal(S, x); std::vector<int> added;
                        for (int r = 0; r < 4; r++) {
                            if (closure(S, -1)) break;
                            // pick an ungenerated alive value (prefer targets) and add a helper for it
                            std::vector<int> lost; for (size_t i = S.ns; i < S.N.size(); i++) if (S.N[i].alive && !GEN[i]) lost.push_back((int)i);
                            if (lost.empty()) break;
                            int y = lost[rng() % lost.size()];
                            auto al2 = aliveIdx(S, true);
                            // helper must be generable: restrict to generated operands by retrying
                            u64 z = helperFor(S, y, al2, 60); if (!z) break;
                            added.push_back(addVal(S, z));
                        }
                        if (closure(S, -1)) { pruneUngen(S); knockout(S, added); done = true; }
                    }
                } else {  // KICK: add helper, no knockout
                    int y = nonStart[rng() % nonStart.size()];
                    u64 z = helperFor(S, y, al, 40);
                    if (z) { addVal(S, z); if (closure(S, -1)) done = true; }
                }
                if (!done || !closure(S, -1)) { S = std::move(B); continue; }
                int nw = S.nalive, d = nw - cur;
                if (T0 <= 0 && (it % 4096) == 0) slackCur = (int)(rng() % (cap + 1));
                bool accept = T0 <= 0 ? (d <= 0 || nw <= bestN + slackCur)
                                      : (nw <= bestN + cap && (d <= 0 || std::uniform_real_distribution<double>(0, 1)(rng) < std::exp(-d / std::max(T, 1e-3))));
                if (!accept) { S = std::move(B); continue; }
                acc++; cur = nw; minCur = std::min(minCur, cur);
                if (cur < bestN) { Prog p2; if (schedule(S, 200, p2) && (int)p2.p.size() < bestN) { best = p2; bestN = (int)p2.p.size(); nbest++; } else schedFail++; }
                // garbage-collect dead nodes occasionally
                if (S.N.size() > (size_t)(4 * (S.nalive + S.ns) + 256)) {
                    Set C; C.ns = S.ns;
                    for (size_t i = 0; i < S.N.size(); i++) if (S.N[i].alive) { C.idx.emplace(S.N[i].v, (int)C.N.size()); C.N.push_back({S.N[i].v, S.N[i].start, S.N[i].target, true, {}}); }
                    C.nalive = (int)C.N.size() - C.ns;
                    for (size_t i = C.ns; i < C.N.size(); i++) deriveAll(C, (int)i);
                    S = std::move(C);
                }
            }
        }
        fprintf(stderr, "%s start %d best %d iters %ld acc %ld newbest %ld initSet %d minCur %d cur %d schedFail %d\n", id.c_str(), n, bestN, it, acc, nbest, initSet, minCur, cur, schedFail);
        printf("%s %zu", id.c_str(), best.p.size());
        for (size_t i = 0; i < best.p.size(); i++) printf(" %c %d %d %d", best.ops[i], best.p[i][1], best.p[i][2], best.p[i][3]);
        printf("\n"); fflush(stdout);
    }
}
