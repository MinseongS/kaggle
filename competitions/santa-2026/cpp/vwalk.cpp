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
// I/O     : same protocol as bin/walk:  vwalk secs seed [T cap nearMissPct rebuildPct tabu klife slackAll]
//           (T<=0: threshold mode). Defaults = v1 (12-05 21:00): only the throughput changes are on.
// v1 (12-05 21h): bit-parallel exclusion closure for knockout (64 candidates/pass, Thm5 idea) + undo journal instead of
//   copying the Set per move -> ~6-7x iterations. Experimental, default off (all measured worse or equal, see PLAN.md):
//   rebuildPct (exact 1-new / additive 2-new re-derivation over the P1 table), tabu (no re-adding recently removed
//   values), klife (protect added values for klife accepts; slackAll=1 for every added value, restart from best set
//   when slack reaches cap).
// v2 (12-06): TARGETED-REPLACE move (args 10 trPct, 11 maxHelpers, 12 chain): drop a shared value, greedy set cover
//   of the values that lose generability with 1-new helpers. 10s dev bench recov ~2-3x over v1. Default off until 60s bench.
// v3 (12-11 21h): TRDEEP (args 17 deep, 18 budget): when no 1-new helper covers a lost value, regrow it with a 2-new chain
//   z1 in P1(G), z2 = z1 o g, y = z2 o w (budgeted inverse search). 10s recov +20-50% over TR alone at budget 8k-60k.
// 12-12: TRDEEP=3 picks z2 by how many lost values it covers (count order) instead of the first chain found.
// 12-12 21h (all default off, measured worse): TRBEST (arg 19/20) best-of-k regrowths per cut via nested rollback jUndoTo;
//   TRDEEP=5 (arg 21 D2G) depth-2 inner g restricted to the D2G smallest generated values.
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

static std::vector<int> MOVEADD; static int SLACKALL = 0;
// undo journal (replaces copying the whole Set per move)
struct JE { int kind, i, sz; std::vector<Der> saved; };  // kind 0: alive flag was `sz`; 1: ders size was `sz`; 2: ders were `saved`
static std::unordered_map<u64, long> TABU; static long ACC = 0, TENURE = 0;
static inline bool tabu(u64 z) { if (TENURE <= 0) return false; auto it = TABU.find(z); return it != TABU.end() && ACC - it->second < TENURE; }
static std::vector<JE> JRN; static bool JON = false; static int JNALIVE = 0;
static void jBegin(const Set &S) { JRN.clear(); MOVEADD.clear(); JON = true; JNALIVE = S.nalive; }
static void jUndoTo(Set &S, size_t mark, int nalive) {  // 12-12: nested rollback inside one move
    for (size_t k = JRN.size(); k-- > mark;) {
        JE &e = JRN[k];
        if (e.kind == 0) S.N[e.i].alive = e.sz; else if (e.kind == 1) S.N[e.i].ders.resize(e.sz); else S.N[e.i].ders.swap(e.saved);
    }
    JRN.resize(mark); S.nalive = nalive;
}
static void jUndo(Set &S) {
    for (size_t k = JRN.size(); k-- > 0;) {
        JE &e = JRN[k];
        if (e.kind == 0) S.N[e.i].alive = e.sz; else if (e.kind == 1) S.N[e.i].ders.resize(e.sz); else S.N[e.i].ders.swap(e.saved);
    }
    S.nalive = JNALIVE; JRN.clear();
}

// enumerate derivations of node i from alive nodes (O(n))
static void deriveAll(Set &S, int i) {
    auto &nd = S.N[i]; if (nd.start) return;
    if (JON) { JRN.push_back({2, i, 0, {}}); JRN.back().saved.swap(nd.ders); } else nd.ders.clear();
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
    if (JON) { JRN.push_back({0, i, 0, {}}); MOVEADD.push_back(i); }
    S.nalive++;
    deriveAll(S, i);
    Inv iv[6];
    for (size_t y = 0; y < S.N.size(); y++) {
        auto &ny = S.N[y]; if (!ny.alive || ny.start || (int)y == i) continue;
        size_t osz = ny.ders.size();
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
        if (JON && ny.ders.size() != osz) JRN.push_back({1, (int)y, (int)osz, {}});
    }
    return i;
}
static void killVal(Set &S, int i) { if (S.N[i].alive && !S.N[i].start) { if (JON) JRN.push_back({0, i, 1, {}}); S.N[i].alive = false; S.nalive--; } }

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

// bit-parallel exclusion closure (idea: Ross Wade setwalk Thm5, CC0): for up to 64 candidates at once,
// GM[i] bit j = "i generable when candidate j is removed". Least fixpoint over the last full closure's ORD.
static std::vector<u64> GM, SELF;
static u64 batchRemovable(const Set &S, const int *cand, int k) {
    size_t n = S.N.size(); GM.assign(n, 0); SELF.assign(n, 0);
    u64 all = k == 64 ? ~0ULL : ((1ULL << k) - 1);
    for (int j = 0; j < k; j++) SELF[cand[j]] |= 1ULL << j;
    for (int i = 0; i < S.ns; i++) GM[i] = all;
    bool ch = true;
    while (ch) {
        ch = false;
        for (size_t q = S.ns; q < ORD.size(); q++) {
            int i = ORD[q]; u64 m = 0;
            for (auto &d : S.N[i].ders) { m |= GM[d.a] & GM[d.b]; if (m == all) break; }
            m &= ~SELF[i];
            if (m != GM[i]) { GM[i] = m; ch = true; }
        }
    }
    u64 r = all;
    for (u64 t : TARGETS) r &= GM[S.idx.at(t)];
    return r;
}
static long KO_ROUNDS = 0;
static std::vector<std::pair<u64, long>> KPROT; static long KLIFE = 0;  // kicked values protected until ACC >= expiry
// greedy knockout: repeatedly find all removable candidates (batched), drop a random one, prune
static void knockout(Set &S, const std::vector<int> &protect = {}) {
    std::vector<int> c, rem; std::vector<int> prot = protect;
    for (auto &kp : KPROT) if (kp.second > ACC) { int j = S.find(kp.first); if (j >= 0) prot.push_back(j); }
    while (true) {
        if (!closure(S, -1)) return;
        pruneUngen(S);
        c.clear(); rem.clear();
        for (size_t i = S.ns; i < S.N.size(); i++) if (S.N[i].alive && !S.N[i].target && std::find(prot.begin(), prot.end(), (int)i) == prot.end()) c.push_back((int)i);
        for (size_t o = 0; o < c.size(); o += 64) {
            int k = (int)std::min<size_t>(64, c.size() - o);
            u64 m = batchRemovable(S, c.data() + o, k); KO_ROUNDS++;
            while (m) { int j = __builtin_ctzll(m); m &= m - 1; rem.push_back(c[o + j]); }
        }
        if (rem.empty()) return;
        killVal(S, rem[rng() % rem.size()]);
    }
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
        if (z == 0 || S.find(z) >= 0 || tabu(z)) continue;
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

// ---------- REBUILD (triwalk-style, own implementation) ----------
// P1 = every value one op away from the generated set G (open-addressing hash, 0 = empty).
static std::vector<u64> HT; static int HB = 0; static size_t HM = 0, HN = 0;
static inline size_t hpos(u64 v) { return (size_t)((v * 0x9E3779B97F4A7C15ULL) >> (64 - HB)); }
static inline void htIns(u64 v) { if (HN * 4 > HM * 3) return; size_t h = hpos(v); while (HT[h] && HT[h] != v) h = (h + 1) & HM; if (!HT[h]) HN++; HT[h] = v; }  // load-capped (chained inserts)
static inline bool htHas(u64 v) { size_t h = hpos(v); while (HT[h]) { if (HT[h] == v) return true; h = (h + 1) & HM; } return false; }
static void buildP1(const Set &S, const std::vector<int> &G, size_t minN = 0) {
    size_t gn = std::max(G.size(), minN), need = 3 * gn * gn + 64; HB = 4; while (((size_t)1 << HB) < 2 * need) HB++;
    HM = ((size_t)1 << HB) - 1; HT.assign(HM + 1, 0); HN = 0;
    for (size_t x = 0; x < G.size(); x++) {
        u64 a = S.N[G[x]].v, o;
        for (size_t y = x; y < G.size(); y++) {
            u64 b = S.N[G[y]].v;
            if (apply('+', a, b, o)) htIns(o);
            if (apply('*', a, b, o)) htIns(o);
            if (a != b) htIns(a > b ? a - b : b - a);
            if (apply('/', a, b, o)) htIns(o);
            if (apply('/', b, a, o)) htIns(o);
        }
    }
}
static std::vector<u64> INIT0;
static long RB_TRY = 0, RB_1 = 0, RB_2 = 0, RB_FAIL = 0;
// remove x and everything that only x supported, then re-derive lost targets with 1 (exact) or 2 (additive pair) new values
static bool rebuildMove(Set &S, int x, std::vector<int> &added) {
    RB_TRY++;
    killVal(S, x);
    closure(S, -1, false);
    for (size_t i = S.ns; i < S.N.size(); i++) if (S.N[i].alive && !GEN[i] && !S.N[i].target) killVal(S, (int)i);
    if (S.N[x].target) { /* re-add as a lost target: alive but ungenerated */ addVal(S, S.N[x].v); }
    for (int round = 0; round < 3; round++) {
        if (closure(S, -1)) return true;
        std::vector<int> lost, G;
        for (size_t i = 0; i < S.N.size(); i++) if (S.N[i].alive) { if (GEN[i]) G.push_back((int)i); else lost.push_back((int)i); }
        if (lost.empty() || lost.size() > 2) return false;
        int t = lost[rng() % lost.size()]; u64 tv = S.N[t].v;
        buildP1(S, G);
        // 1 new value: z in P1, tv = z o w with w in G
        std::vector<u64> c1; Inv iv[6];
        for (int w : G) { int n = invs(tv, S.N[w].v, iv); for (int q = 0; q < n; q++) { u64 z = iv[q].y; if (z && S.find(z) < 0 && !tabu(z) && htHas(z)) c1.push_back(z); } }
        if (!c1.empty()) { RB_1++; added.push_back(addVal(S, c1[rng() % c1.size()])); continue; }
        // 2 new values: tv = z1 + z2 | z1 - z2  with z1, z2 in P1
        std::vector<std::pair<u64, u64>> c2;
        for (size_t h = 0; h <= HM && c2.size() < 4096; h++) {
            u64 z1 = HT[h]; if (!z1 || S.find(z1) >= 0) continue;
            if (z1 < tv) { u64 z2 = tv - z1; if (z2 >= z1 && S.find(z2) < 0 && htHas(z2)) c2.push_back({z1, z2}); }
            if (tv + z1 > tv && tv + z1 <= LIMIT) { u64 z2 = tv + z1; if (S.find(z2) < 0 && htHas(z2)) c2.push_back({z2, z1}); }
        }
        if (!c2.empty()) { RB_2++; auto pr = c2[rng() % c2.size()]; added.push_back(addVal(S, pr.first)); added.push_back(addVal(S, pr.second)); continue; }
        RB_FAIL++; return false;
    }
    return closure(S, -1);
}


// ---------- TARGETED-REPLACE (own, 12-06): drop a shared backbone value v and re-cover everything that loses
// generability with a greedy set cover of 1-new helpers z (z in P1(G\v), z o w = y, w in G\v). Net = |H| - 1 - knocked.
static long TR_TRY = 0, TR_OK = 0, TR_H = 0;
static int TRMAXH = 6, TRCHAIN = 0, TRCACHE = 0, TRUMAX = 1 << 30, TRDIRECT = 0, TRK = 1;  // TRK (12-11 09h): cut v plus TRK-1 linked non-target neighbours. TRDIRECT (12-11 09h): no P1 build, lazy derivability check in count order
static long STEPOCH = 0, P1EPOCH = -1;  // P1 cache (12-11): built from the accepted state, reused until the next accept
static long TR_CACHEHIT = 0, TR_VFAIL = 0;
static int D2G = 16; static int TRBEST = 1, TRBEST_EARLY = 0; static long TR_BEST = 0;
static const bool D2DIAG = getenv("VW_D2DIAG") && atoi(getenv("VW_D2DIAG")); static long D2D_N[2], D2D_OK[2], D2D_SOL[2], D2D_LOOK[2], D2D_FIRST[2], D2D_LOST[2], D2D_YSOL[2];
static long D2YBUD = 0;
static int TRDEEP = 0; static long TRD2BUD = 400000; static long TR_D2 = 0, TR_D2FAIL = 0;  // TRDEEP (12-11 21h): 2-new regrowth (z1 in P1(G), z2 = z1 o g, y = z2 o w) when no 1-new helper covers a lost value
// z derivable in one op from values with inG set?
static bool derivableFrom(const Set &S, u64 z, const std::vector<int> &G, const std::vector<char> &inG) {
    Inv iv[6];
    for (int w : G) { int n = invs(z, S.N[w].v, iv); for (int q = 0; q < n; q++) { int j = S.find(iv[q].y); if (j >= 0 && j < (int)inG.size() && inG[j]) return true; } }
    return false;
}
// 12-17 TRPROV (arg 22): P1 provenance cache. Built once per accepted state from ALL alive values; each entry keeps up to
// PSLOT operand pairs (node indices). A TR try accepts z iff some stored pair has both operands in G (= generated without the
// cut), which drops exactly the entries that depended on v / lost values (the e027 failure) at O(1) per lookup.
static int TRPROV = 0; static long DIS_PN = 0, DIS_NP = 0; static const int PSLOT = 6;
static std::vector<u64> PK; static std::vector<std::array<int, 2 * PSLOT>> PP; static std::vector<unsigned char> PC;
static int PBITS = 0; static size_t PMSK = 0, PNN = 0; static long PEPOCH = -2, TR_PBUILD = 0;
static inline size_t ppos(u64 v) { return (size_t)((v * 0x9E3779B97F4A7C15ULL) >> (64 - PBITS)); }
static inline void pIns(u64 v, int a, int b) {
    if (PNN * 4 > PMSK * 3) return;
    size_t h = ppos(v); while (PK[h] && PK[h] != v) h = (h + 1) & PMSK;
    if (!PK[h]) { PK[h] = v; PC[h] = 0; PNN++; }
    if (PC[h] < PSLOT) { PP[h][2 * PC[h]] = a; PP[h][2 * PC[h] + 1] = b; PC[h]++; }
}
static void buildProv(const Set &S) {
    auto A = aliveIdx(S, true); size_t need = 3 * A.size() * A.size() + 64; PBITS = 4; while (((size_t)1 << PBITS) < 2 * need) PBITS++;
    PMSK = ((size_t)1 << PBITS) - 1; PK.assign(PMSK + 1, 0); PP.resize(PMSK + 1); PC.assign(PMSK + 1, 0); PNN = 0; TR_PBUILD++;
    for (size_t x = 0; x < A.size(); x++) {
        int ia = A[x]; u64 a = S.N[ia].v, o;
        for (size_t y = x; y < A.size(); y++) {
            int ib = A[y]; u64 b = S.N[ib].v;
            if (apply('+', a, b, o)) pIns(o, ia, ib);
            if (apply('*', a, b, o)) pIns(o, ia, ib);
            if (a != b) pIns(a > b ? a - b : b - a, ia, ib);
            if (apply('/', a, b, o)) pIns(o, ia, ib);
            if (apply('/', b, a, o)) pIns(o, ia, ib);
        }
    }
}
static inline bool provOk(u64 z, const std::vector<char> &inG) {
    size_t h = ppos(z);
    while (PK[h]) {
        if (PK[h] == z) { for (int k = 0; k < PC[h]; k++) { int a = PP[h][2 * k], b = PP[h][2 * k + 1]; if (a < (int)inG.size() && b < (int)inG.size() && inG[a] && inG[b]) return true; } return false; }
        h = (h + 1) & PMSK;
    }
    return false;
}
static bool targetedReplace(Set &S, const std::vector<int> &nonStart) {
    // pick v: non-target alive value referenced by >= 2 alive users
    int v = -1;
    for (int t = 0; t < 30 && v < 0; t++) {
        int x = nonStart[rng() % nonStart.size()]; if (S.N[x].target) continue;
        int users = 0;
        int ulim = TRUMAX < 0 ? -TRUMAX : TRUMAX < (1 << 30) ? TRUMAX + 1 : 2;
        for (size_t y = S.ns; y < S.N.size() && users < ulim; y++) if (S.N[y].alive && (int)y != x) for (auto &d : S.N[y].ders) if (d.a == x || d.b == x) { users++; break; }
        if (TRUMAX < 0 ? users >= -TRUMAX : (users >= 2 && users <= TRUMAX)) v = x;
    }
    if (v < 0) return false;
    TR_TRY++;
    // multi-cut (12-11 09h): also drop TRK-1 linked non-target values (operand of / user of a cut value)
    std::vector<u64> cutV{S.N[v].v};
    if (TRK > 1) {
        std::vector<int> cut{v};
        for (int k = 1; k < TRK; k++) {
            std::vector<int> nb;
            for (int c : cut) {
                for (auto &d : S.N[c].ders) for (int u : {d.a, d.b}) if (u >= S.ns && S.N[u].alive && !S.N[u].target) nb.push_back(u);
                for (size_t y = S.ns; y < S.N.size(); y++) if (S.N[y].alive && !S.N[y].target) for (auto &d : S.N[y].ders) if (d.a == c || d.b == c) { nb.push_back((int)y); break; }
            }
            nb.erase(std::remove_if(nb.begin(), nb.end(), [&](int u) { return std::find(cut.begin(), cut.end(), u) != cut.end(); }), nb.end());
            if (nb.empty()) break;
            int u = nb[rng() % nb.size()]; cut.push_back(u); cutV.push_back(S.N[u].v); killVal(S, u);
        }
    }
    auto inCut = [&](u64 z) { return std::find(cutV.begin(), cutV.end(), z) != cutV.end(); };
    closure(S, v, false);
    std::vector<int> G; for (size_t i = 0; i < S.N.size(); i++) if (S.N[i].alive && GEN[i] && (int)i != v) G.push_back((int)i);
    bool direct = TRDIRECT && !TRCHAIN;
    bool cached = (TRCACHE || direct) && !TRCHAIN;
    if (TRPROV) { if (PEPOCH != STEPOCH) { buildProv(S); PEPOCH = STEPOCH; } else TR_CACHEHIT++; if (TRPROV == 2) buildP1(S, G); }
    else if (direct) {}
    else if (!cached) buildP1(S, G, TRCHAIN ? (size_t)(S.nalive + S.ns + TRMAXH) : 0);
    else if (P1EPOCH != STEPOCH) { auto A = aliveIdx(S, true); buildP1(S, A); P1EPOCH = STEPOCH; } else TR_CACHEHIT++;
    auto regrow = [&]() -> bool {
    std::vector<int> G; for (size_t i = 0; i < S.N.size(); i++) if (S.N[i].alive && GEN[i] && (int)i != v) G.push_back((int)i);
    std::vector<char> inG(S.N.size() + TRMAXH + 8, 0); for (int g : G) inG[g] = 1;
    std::vector<char> inG0; if (TRPROV == 3) inG0 = inG;
    auto P1OK = [&](u64 z) { if (TRPROV == 2) { bool a = provOk(z, inG), b = htHas(z); if (a && !b) DIS_PN++; if (b && !a) DIS_NP++; return b; } return TRPROV == 3 ? provOk(z, inG0) : TRPROV ? provOk(z, inG) : htHas(z); };
    int nh = 0; Inv iv[6];
    std::unordered_map<u64, int> cnt;
    for (int round = 0; round < TRMAXH; round++) {
        bool allT = true; for (u64 t : TARGETS) { auto it = S.idx.find(t); if (!GEN[it->second]) { allT = false; break; } }
        if (allT) break;
        cnt.clear();
        for (size_t y = S.ns; y < S.N.size(); y++) {
            if (!S.N[y].alive || GEN[y] || (int)y == v) continue;
            for (int w : G) {
                int n = invs(S.N[y].v, S.N[w].v, iv);
                for (int q = 0; q < n; q++) { u64 z = iv[q].y; if (z && !inCut(z) && S.find(z) < 0 && !tabu(z) && (direct || P1OK(z))) cnt[z]++; }
            }
        }
        if (cnt.empty() || (TRDEEP >= 2 && round == 0 && (int)(rng() % 100) < 30)) {  // depth-2 regrowth
            if (!TRDEEP) return false;
            std::vector<int> lost; for (size_t y = S.ns; y < S.N.size(); y++) if (S.N[y].alive && !GEN[y] && (int)y != v) lost.push_back((int)y);
            if (lost.empty()) return false;
            std::shuffle(lost.begin(), lost.end(), rng);
            u64 f1 = 0, f2 = 0; Inv iv2[6]; long budget = TRD2BUD;
            std::vector<int> Gs = G; std::shuffle(Gs.begin(), Gs.end(), rng);
            if (TRDEEP >= 3) {  // 12-12: count-based z2 (covers most lost values), then search a 1-op-from-P1 support z1
                std::unordered_map<u64, int> c2;
                for (int y : lost) for (int w : G) { int n = invs(S.N[y].v, S.N[w].v, iv); for (int q = 0; q < n; q++) { u64 z2 = iv[q].y; if (z2 && !inCut(z2) && S.find(z2) < 0 && !tabu(z2)) c2[z2]++; } }
                std::vector<std::pair<int, u64>> cand; cand.reserve(c2.size());
                for (auto &kv : c2) cand.push_back({kv.second, kv.first});
                std::shuffle(cand.begin(), cand.end(), rng);
                std::stable_sort(cand.begin(), cand.end(), [](auto &a, auto &b) { return a.first > b.first; });
                for (auto &c : cand) {
                    u64 z2 = c.second;
                    for (int g : Gs) {
                        int m = invs(z2, S.N[g].v, iv2); budget -= m;
                        for (int r = 0; r < m; r++) { u64 z1 = iv2[r].y; if (z1 && z1 != z2 && !inCut(z1) && S.find(z1) < 0 && !tabu(z1) && P1OK(z1)) { f1 = z1; f2 = z2; break; } }
                        if (f1) break;
                    }
                    if (f1 || budget < 0) break;
                }
                lost.clear();
            }
            std::vector<int> Gsm;  // 12-12 21h TRDEEP=5: inner g restricted to the D2G smallest generated values (toolkit constants)
            if (TRDEEP == 5) { Gsm = G; std::sort(Gsm.begin(), Gsm.end(), [&](int a, int b) { return S.N[a].v < S.N[b].v; }); if ((int)Gsm.size() > D2G) Gsm.resize(D2G); }
            std::vector<std::pair<u64, u64>> pairs; int want = TRDEEP == 4 ? 16 : 1;  // 12-12: TRDEEP=4 collects pairs, scores by lost values covered
            for (int y : lost) {
                long ystart = budget;  // 12-18 D2YBUD (arg 23): per-lost-value budget cap -> probe more lost values (only ~13% have a chain)
                for (int w : Gs) {
                    if (D2YBUD > 0 && ystart - budget > D2YBUD) break;
                    int n = invs(S.N[y].v, S.N[w].v, iv);
                    for (int q = 0; q < n && (int)pairs.size() < want; q++) {
                        u64 z2 = iv[q].y; if (!z2 || inCut(z2) || S.find(z2) >= 0 || tabu(z2)) continue;
                        bool got = false;
                        for (int g : (TRDEEP == 5 ? Gsm : G)) {
                            int m = invs(z2, S.N[g].v, iv2); budget -= m;
                            for (int r = 0; r < m; r++) { u64 z1 = iv2[r].y; if (z1 && z1 != z2 && !inCut(z1) && S.find(z1) < 0 && !tabu(z1) && P1OK(z1)) { pairs.push_back({z1, z2}); got = true; break; } }
                            if (got) break;
                        }
                    }
                    if ((int)pairs.size() >= want || budget < 0) break;
                }
                if ((int)pairs.size() >= want || budget < 0) break;
            }
            if (D2DIAG && pairs.empty() && TRDEEP <= 2) {  // 12-18 diag: does an exhaustive depth-2 search find a chain when the budgeted one fails?
                bool exh = budget < 0; long look = 0, found = 0, firstAt = -1; int ysol = 0;
                std::vector<int> lost2; for (size_t y = S.ns; y < S.N.size(); y++) if (S.N[y].alive && !GEN[y] && (int)y != v) lost2.push_back((int)y);
                for (int y : lost2) {
                    bool yok = false;
                    for (int w : G) {
                        int n = invs(S.N[y].v, S.N[w].v, iv);
                        for (int q = 0; q < n; q++) {
                            u64 z2 = iv[q].y; if (!z2 || inCut(z2) || S.find(z2) >= 0 || tabu(z2)) continue;
                            for (int g : G) {
                                int m = invs(z2, S.N[g].v, iv2); look += m;
                                for (int r = 0; r < m; r++) { u64 z1 = iv2[r].y; if (z1 && z1 != z2 && !inCut(z1) && S.find(z1) < 0 && !tabu(z1) && P1OK(z1)) { found++; yok = true; if (firstAt < 0) firstAt = look; } }
                            }
                        }
                    }
                    ysol += yok;
                }
                int b = exh ? 0 : 1; D2D_N[b]++; D2D_OK[b] += found > 0; D2D_SOL[b] += found; D2D_LOOK[b] += look; if (firstAt >= 0) D2D_FIRST[b] += firstAt;
                D2D_LOST[b] += lost2.size(); D2D_YSOL[b] += ysol;
            }
            if (!pairs.empty()) {
                size_t bi = 0;
                if (pairs.size() > 1) {
                    int bsc = -1, ties = 0;
                    for (size_t k = 0; k < pairs.size(); k++) {
                        u64 Z[2] = {pairs[k].first, pairs[k].second}; int sc = 0;
                        for (int y : lost) {
                            bool cov = false;
                            for (int zz = 0; zz < 2 && !cov; zz++) {
                                if (S.N[y].v == Z[zz]) { cov = true; break; }
                                for (int w : G) { int n = invs(S.N[y].v, S.N[w].v, iv); for (int q = 0; q < n; q++) if (iv[q].y == Z[0] || iv[q].y == Z[1]) { cov = true; break; } if (cov) break; }
                                if (!cov) { u64 o; for (char op : {'+', '*', '-', '/'}) { u64 a = Z[0], b = Z[1]; if (op == '-') { o = a > b ? a - b : b - a; if (o == S.N[y].v) cov = true; } else if (apply(op, a, b, o) && o == S.N[y].v) cov = true; else if (op == '/' && apply('/', b, a, o) && o == S.N[y].v) cov = true; } }
                            }
                            sc += cov;
                        }
                        if (sc > bsc) { bsc = sc; bi = k; ties = 1; } else if (sc == bsc && (int)(rng() % ++ties) == 0) bi = k;
                    }
                }
                f1 = pairs[bi].first; f2 = pairs[bi].second;
            }
            if (!f1) { TR_D2FAIL++; return false; }
            TR_D2++; addVal(S, f1); addVal(S, f2); nh += 2;
            closure(S, v, false);
            G.clear(); for (size_t i = 0; i < S.N.size(); i++) if (S.N[i].alive && GEN[i] && (int)i != v) G.push_back((int)i);
            if (inG.size() < S.N.size()) inG.resize(S.N.size(), 0);
            for (int g : G) inG[g] = 1;
            continue;
        }
        int bc = 0; u64 bz = 0; int ties = 0;
        if (!cached) {
            for (auto &kv : cnt) { if (kv.second > bc) { bc = kv.second; bz = kv.first; ties = 1; } else if (kv.second == bc && (int)(rng() % ++ties) == 0) bz = kv.first; }
        } else {  // P1 came from the full set (incl. v / values that lose generability): verify lazily in count order
            std::vector<std::pair<int, u64>> cand; cand.reserve(cnt.size());
            for (auto &kv : cnt) cand.push_back({kv.second, kv.first});
            std::shuffle(cand.begin(), cand.end(), rng);
            std::stable_sort(cand.begin(), cand.end(), [](auto &a, auto &b) { return a.first > b.first; });
            for (auto &c : cand) { if (derivableFrom(S, c.second, G, inG)) { bz = c.second; bc = c.first; break; } TR_VFAIL++; }
            if (!bz) return false;
        }
        int zi = addVal(S, bz); nh++;
        if (TRCHAIN) {  // chained helpers: values one op from the new helper join P1 (A1: 62% of new operands are new values)
            u64 a = bz, o;
            for (int g : G) { u64 b = S.N[g].v; if (apply('+', a, b, o)) htIns(o); if (apply('*', a, b, o)) htIns(o); if (a != b) htIns(a > b ? a - b : b - a); if (apply('/', a, b, o)) htIns(o); if (apply('/', b, a, o)) htIns(o); }
            if (apply('+', a, a, o)) htIns(o); if (apply('*', a, a, o)) htIns(o);
            (void)zi;
        }
        closure(S, v, false);
        G.clear(); for (size_t i = 0; i < S.N.size(); i++) if (S.N[i].alive && GEN[i] && (int)i != v) G.push_back((int)i);
        if (inG.size() < S.N.size()) inG.resize(S.N.size(), 0);
        for (int g : G) inG[g] = 1;
    }
    killVal(S, v);
    if (!closure(S, -1)) return false;
    TR_OK++; TR_H += nh;
    pruneUngen(S); knockout(S);
    return true;
    };
    if (TRBEST <= 1) return regrow();
    // 12-12 21h TRBEST: same cut, k independent regrowths (P1 built once), keep the one with the smallest set after knockout
    size_t mark = JRN.size(); int na0 = S.nalive; int bestNa = 1 << 30; std::mt19937_64 bestRs; bool any = false;
    for (int a = 0; a < TRBEST; a++) {
        auto rs = rng; bool ok = regrow();
        if (ok && S.nalive < bestNa) { bestNa = S.nalive; bestRs = rs; any = true; }
        jUndoTo(S, mark, na0); closure(S, v, false);
        if (ok && TRBEST_EARLY && bestNa < na0) break;  // net gain found: stop early
    }
    if (!any) return false;
    TR_BEST++; rng = bestRs; return regrow();
}

// 12-12: VW_CPU=1 -> time budget in thread CPU seconds (machine shared with other jobs; wall-clock benches are not comparable under load)
#include <ctime>
static long DH[2][3] = {{0}};
static int TRC2 = 0, TRC2SEL = 0; static long C2_N = 0, C2_TRY = 0, C2_OK = 0, C2_NEG = 0, C2_FIN[3] = {0};  // 12-18 21h: chained TR (plateau escape)  // 12-17: accepted-move net histogram [other|TR][neg|zero|pos]
static const bool USECPU = getenv("VW_CPU") && atoi(getenv("VW_CPU"));
static double cpuNow() { timespec ts; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
int main(int argc, char **argv) {
    double secs = argc > 1 ? atof(argv[1]) : 10; u64 seed = argc > 2 ? strtoull(argv[2], 0, 10) : 1;
    double T0 = argc > 3 ? atof(argv[3]) : 0.6; int cap = argc > 4 ? atoi(argv[4]) : 4; int nmPct = argc > 5 ? atoi(argv[5]) : 0;  // near-miss share of ADD moves
    int rbPct = argc > 6 ? atoi(argv[6]) : 0;  // REBUILD share of moves
    TENURE = argc > 7 ? atol(argv[7]) : 0;
    KLIFE = argc > 8 ? atol(argv[8]) : 0;
    SLACKALL = argc > 9 ? atoi(argv[9]) : 0;
    int trPct = argc > 10 ? atoi(argv[10]) : 0;  // TARGETED-REPLACE share of moves (12-06)
    TRMAXH = argc > 11 ? atoi(argv[11]) : 6;
    TRCHAIN = argc > 12 ? atoi(argv[12]) : 0;
    TRCACHE = argc > 13 ? atoi(argv[13]) : 0;  // 12-11: reuse P1 of the accepted state across rejected TR tries
    TRDIRECT = argc > 15 ? atoi(argv[15]) : 0;
    TRK = argc > 16 ? atoi(argv[16]) : 1;
    TRDEEP = argc > 17 ? atoi(argv[17]) : 0;
    TRD2BUD = argc > 18 ? atol(argv[18]) : 400000;
    TRBEST = argc > 19 ? atoi(argv[19]) : 1;  // 12-12 21h: best-of-k regrowths per cut (arg 20: stop at first net gain)
    TRBEST_EARLY = argc > 20 ? atoi(argv[20]) : 0;
    D2G = argc > 21 ? atoi(argv[21]) : 16;
    TRPROV = argc > 22 ? atoi(argv[22]) : 0;
    D2YBUD = argc > 23 ? atol(argv[23]) : 0;
    TRC2 = argc > 24 ? atoi(argv[24]) : 0;  // 12-18 21h: after a TR with net >= 0, up to TRC2 more TRs inside the same move
    TRC2SEL = argc > 25 ? atoi(argv[25]) : 0;  // 0: random v; 1: v among operands/users of values this move added
    TRUMAX = argc > 14 ? atoi(argv[14]) : (1 << 30);  // 12-11: only target v with <= TRUMAX users (negative: >= -TRUMAX users)  // 1: every value added by an accepted move is protected for KLIFE accepts  // accepted moves a KICKed helper is protected from knockout      // tabu tenure (accepted moves) on re-adding removed values
    rng.seed(seed * 7919 + 17);
    std::string l1, l2;
    while (std::getline(std::cin, l1) && std::getline(std::cin, l2)) {
        std::istringstream s1(l1), s2(l2);
        std::string id; s1 >> id >> LIMIT;
        TABU.clear(); ACC = 0; KPROT.clear(); STEPOCH++;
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
        long it = 0, acc = 0, nbest = 0, nRestart = 0; double T = T0; int slackCur = 0, minCur = 1 << 30, initSet = -1, schedFail = 0, cur = 0;
        if (ok) {
            pruneUngen(S); knockout(S);
            Prog p; if (S.nalive < bestN && schedule(S, 30, p)) { best = p; bestN = (int)p.p.size(); nbest++; }
            auto t0 = std::chrono::steady_clock::now(); double c0 = cpuNow();
            cur = S.nalive; initSet = cur; Set BS = S; int bestSetN = cur;
            std::vector<u64> init0; for (size_t i = S.ns; i < S.N.size(); i++) if (S.N[i].alive) init0.push_back(S.N[i].v);
            INIT0 = init0;
            while (true) {
                if ((++it & 63) == 0) {
                    double el = USECPU ? cpuNow() - c0 : std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    if (el >= secs) break;
                    T = T0 * (1.0 - 0.7 * el / secs);
                }
                jBegin(S);
                auto al = aliveIdx(S, true), nonStart = aliveIdx(S, false);
                if (nonStart.empty()) break;
                int mv = (int)(rng() % 100);
                bool done = false; int mk = 0;
                if ((int)(rng() % 100) < trPct) { mk = 1;
                    done = targetedReplace(S, nonStart);
                    if (done && TRC2 > 0 && closure(S, -1) && S.nalive >= cur) {  // chained TR: judge the composite move
                        C2_N++;
                        for (int c = 0; c < TRC2 && S.nalive >= cur; c++) {
                            std::vector<int> pool;
                            if (TRC2SEL == 1) {
                                std::vector<char> near(S.N.size(), 0);
                                for (int j : MOVEADD) if (j < (int)S.N.size() && S.N[j].alive) {
                                    for (auto &d : S.N[j].ders) { near[d.a] = 1; near[d.b] = 1; }
                                    for (size_t y = S.ns; y < S.N.size(); y++) if (S.N[y].alive) for (auto &d : S.N[y].ders) if (d.a == j || d.b == j) { near[y] = 1; break; }
                                }
                                for (size_t y = S.ns; y < S.N.size(); y++) if (near[y] && S.N[y].alive && !S.N[y].target) pool.push_back((int)y);
                            }
                            if (pool.empty()) pool = aliveIdx(S, false);
                            if (pool.empty()) break;
                            size_t mark = JRN.size(); int na = S.nalive; C2_TRY++;
                            if (targetedReplace(S, pool) && closure(S, -1)) C2_OK++; else { jUndoTo(S, mark, na); closure(S, -1); break; }
                        }
                        int dd = S.nalive - cur; C2_FIN[dd < 0 ? 0 : dd == 0 ? 1 : 2]++; if (dd < 0) C2_NEG++;
                    }
                } else if (mv < rbPct) {
                    int x = nonStart[rng() % nonStart.size()]; std::vector<int> added;
                    if (rebuildMove(S, x, added)) { pruneUngen(S); knockout(S, added); done = true; }
                } else if ((mv = rbPct + (mv - rbPct) * (100 - 0) / 100, mv < rbPct + (100 - rbPct) * 55 / 100)) {  // ADD helper (or near-miss pair) for a random value, then knockout
                    int y = nonStart[rng() % nonStart.size()];
                    std::vector<u64> zs;
                    if ((int)(rng() % 100) < nmPct) { if (!nearMiss(S, y, al, 40, zs)) zs.clear(); }
                    else { u64 z = helperFor(S, y, al, 40); if (z) zs.push_back(z); }
                    if (!zs.empty()) { std::vector<int> pr; for (u64 z : zs) pr.push_back(addVal(S, z)); knockout(S, pr); done = true; }
                } else if (mv < rbPct + (100 - rbPct) * 90 / 100) {  // DROP + repair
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
                    if (z) { addVal(S, z); if (closure(S, -1)) { done = true; if (KLIFE > 0) KPROT.push_back({z, ACC + 1 + KLIFE}); } }
                }
                if (!done || !closure(S, -1)) { jUndo(S); continue; }
                int nw = S.nalive, d = nw - cur;
                if (T0 <= 0 && (it % 4096) == 0) slackCur = (int)(rng() % (cap + 1));
                bool accept = T0 <= 0 ? (d <= 0 || nw <= bestN + slackCur)
                                      : (nw <= bestN + cap && (d <= 0 || std::uniform_real_distribution<double>(0, 1)(rng) < std::exp(-d / std::max(T, 1e-3))));
                if (!accept) { jUndo(S); continue; }
                DH[mk][d < 0 ? 0 : d == 0 ? 1 : 2]++;
                for (auto &e : JRN) if (e.kind == 0 && e.sz == 1 && !S.N[e.i].alive) TABU[S.N[e.i].v] = ACC;
                if (SLACKALL && KLIFE > 0) for (int j : MOVEADD) if (S.N[j].alive) KPROT.push_back({S.N[j].v, ACC + 1 + KLIFE});
                ACC++; JON = false; STEPOCH++;
                if (nw < bestSetN) { BS = S; bestSetN = nw; }
                if (SLACKALL && nw >= bestSetN + cap) { STEPOCH++; S = BS; cur = nw = bestSetN; KPROT.clear(); nRestart++; continue; }  // slack full: restart from best set (tabu steers elsewhere)
                if (KPROT.size() > 256) { size_t w = 0; for (auto &kp : KPROT) if (kp.second > ACC) KPROT[w++] = kp; KPROT.resize(w); } acc++; cur = nw; minCur = std::min(minCur, cur);
                if (cur < bestN) { Prog p2; if (schedule(S, 200, p2) && (int)p2.p.size() < bestN) { best = p2; bestN = (int)p2.p.size(); nbest++; } else schedFail++; }
                // garbage-collect dead nodes occasionally
                if (S.N.size() > (size_t)(4 * (S.nalive + S.ns) + 256)) {
                    Set C; C.ns = S.ns;
                    for (size_t i = 0; i < S.N.size(); i++) if (S.N[i].alive) { C.idx.emplace(S.N[i].v, (int)C.N.size()); C.N.push_back({S.N[i].v, S.N[i].start, S.N[i].target, true, {}}); }
                    C.nalive = (int)C.N.size() - C.ns;
                    for (size_t i = C.ns; i < C.N.size(); i++) deriveAll(C, (int)i);
                    S = std::move(C); STEPOCH++;
                }
            }
        }
        int kept = 0; for (u64 v : INIT0) kept += S.find(v) >= 0;
        fprintf(stderr, "kept %d/%zu ", kept, INIT0.size());
        fprintf(stderr, "%s start %d best %d iters %ld acc %ld newbest %ld initSet %d minCur %d cur %d schedFail %d restarts %ld rb %ld/%ld/%ld/%ld tr %ld/%ld/%ld hit %ld vfail %ld d2 %ld/%ld trbest %ld pbuild %ld dis %ld/%ld dh %ld/%ld/%ld tr %ld/%ld/%ld\n", id.c_str(), n, bestN, it, acc, nbest, initSet, minCur, cur, schedFail, nRestart, RB_TRY, RB_1, RB_2, RB_FAIL, TR_TRY, TR_OK, TR_H, TR_CACHEHIT, TR_VFAIL, TR_D2, TR_D2FAIL, TR_BEST, TR_PBUILD, DIS_PN, DIS_NP, DH[0][0], DH[0][1], DH[0][2], DH[1][0], DH[1][1], DH[1][2]);
        if (TRC2) fprintf(stderr, "TRC2 %s n %ld try %ld ok %ld fin %ld/%ld/%ld\n", id.c_str(), C2_N, C2_TRY, C2_OK, C2_FIN[0], C2_FIN[1], C2_FIN[2]);
        if (D2DIAG) for (int b = 0; b < 2; b++) fprintf(stderr, "D2DIAG %s %s n %ld ok %ld sol %ld look %ld first %ld lost %ld ysol %ld\n", id.c_str(), b ? "nobud" : "budexh", D2D_N[b], D2D_OK[b], D2D_SOL[b], D2D_LOOK[b], D2D_FIRST[b], D2D_LOST[b], D2D_YSOL[b]);
        printf("%s %zu", id.c_str(), best.p.size());
        for (size_t i = 0; i < best.p.size(); i++) printf(" %c %d %d %d", best.ops[i], best.p[i][1], best.p[i][2], best.p[i][3]);
        printf("\n"); fflush(stdout);
    }
}
