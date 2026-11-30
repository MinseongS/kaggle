// Santa 2026 solver v0: greedy cheapest-target-first with meet-in-the-middle expression search.
// Input (stdin):  per puzzle one line: id limit ns s1..sns nt t1..tnt
// Output (stdout): per puzzle one line: id ninstr op a b d op a b d ...
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_set>

typedef unsigned long long u64;
typedef __uint128_t u128;
static const int NR = 48;
static u64 LIMIT;

struct Node { u64 v; char op; int a, b; int lvl; };  // refs: <NR register, >=NR node index+NR
static std::vector<Node> nodes;

// ---------------- hash: value -> ref ----------------
struct Hash {
    std::vector<u64> key; std::vector<int> val; std::vector<uint32_t> gen; uint32_t g = 1; u64 mask = 0;
    void init(size_t cap) {
        size_t n = 1; while (n < cap * 2) n <<= 1;
        if (n > key.size()) { key.assign(n, 0); val.assign(n, 0); gen.assign(n, 0); g = 1; }
        mask = key.size() - 1; ++g;
    }
    static inline u64 h(u64 x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x; }
    inline int get(u64 k) const {
        u64 i = h(k) & mask;
        while (gen[i] == g) { if (key[i] == k) return val[i]; i = (i + 1) & mask; }
        return -1;
    }
    inline bool put(u64 k, int v) {  // insert if absent
        u64 i = h(k) & mask;
        while (gen[i] == g) { if (key[i] == k) return false; i = (i + 1) & mask; }
        gen[i] = g; key[i] = k; val[i] = v; return true;
    }
};
static Hash H;

static u64 R[NR]; static bool def[NR];
static inline int lvl(int ref) { return ref < NR ? 0 : nodes[ref - NR].lvl; }
static inline u64 valof(int ref) { return ref < NR ? R[ref] : nodes[ref - NR].v; }

static inline bool apply(char op, u64 a, u64 b, u64 &out) {
    switch (op) {
        case '+': { u64 s = a + b; if (s < a || s > LIMIT) return false; out = s; return true; }
        case '-': if (a <= b) return false; out = a - b; return true;
        case '*': { u128 p = (u128)a * b; if (p > LIMIT) return false; out = (u64)p; return true; }
        case '/': if (b == 0 || a % b) return false; out = a / b; return true;
    }
    return false;
}

static std::vector<int> L1refs, L2refs;
static int addNode(u64 v, char op, int a, int b, int l) { nodes.push_back({v, op, a, b, l}); return NR + (int)nodes.size() - 1; }

static void tryAdd(char op, int a, int b, int l, std::vector<int> &lst) {
    u64 v; if (!apply(op, valof(a), valof(b), v)) return;
    if (H.get(v) >= 0) return;
    int r = addNode(v, op, a, b, l);
    H.put(v, r); lst.push_back(r);
}

static bool buildL2 = true;
static void build() {
    nodes.clear(); L1refs.clear(); L2refs.clear();
    H.init(buildL2 ? (1u << 21) : (1u << 14));
    std::vector<int> regs;
    for (int i = 0; i < NR; i++) if (def[i]) { if (H.put(R[i], i)) regs.push_back(i); }
    const char ops[4] = {'+', '-', '*', '/'};
    for (size_t x = 0; x < regs.size(); x++) for (size_t y = 0; y < regs.size(); y++) {
        int a = regs[x], b = regs[y];
        for (char op : ops) { if ((op == '+' || op == '*') && y < x) continue; tryAdd(op, a, b, 1, L1refs); }
    }
    if (!buildL2) return;
    size_t n1 = L1refs.size();
    for (size_t k = 0; k < n1; k++) {
        int d = L1refs[k];
        for (int a : regs) for (char op : ops) { tryAdd(op, d, a, 2, L2refs); if (op == '-' || op == '/') tryAdd(op, a, d, 2, L2refs); }
        tryAdd('+', d, d, 2, L2refs); tryAdd('*', d, d, 2, L2refs);
    }
}

// inverse: given t and x-value a, list (y, op, xFirst) such that  (xFirst ? a op y : y op a) == t
struct Inv { u64 y; char op; bool xFirst; };
static inline int invs(u64 t, u64 a, Inv *out) {
    int n = 0;
    if (t > a) out[n++] = {t - a, '+', true};
    if (a > t) out[n++] = {a - t, '-', true};
    if (t + a <= LIMIT && t + a > t) out[n++] = {t + a, '-', false};
    if (a > 1 && t % a == 0) out[n++] = {t / a, '*', true};
    if (a % t == 0 && a / t > 1) out[n++] = {a / t, '/', true};
    if (a > 1) { u128 p = (u128)t * a; if (p <= LIMIT) out[n++] = {(u64)p, '/', false}; }
    return n;
}

struct Plan { int cost = 1 << 30; int root = -1; };
// make node for combination (temp, lvl = cost)
static int mk(const Inv &iv, int xref, int yref, int cost) {
    u64 t; int a = iv.xFirst ? xref : yref, b = iv.xFirst ? yref : xref;
    apply(iv.op, valof(a), valof(b), t);
    return addNode(t, iv.op, a, b, cost);
}

// search t with cost <= B. Forms: H, X o H, X o (X' o H), [B>=5] L2 o H.
static Plan search(u64 t, int B) {
    Plan best;
    int r = H.get(t);
    if (r >= 0) { best.cost = lvl(r); best.root = r; return best; }
    Inv iv[6], iv2[6];
    std::vector<int> X;  // top-level x candidates: regs + L1
    for (int i = 0; i < NR; i++) if (def[i] && H.get(R[i]) == i) X.push_back(i);
    size_t nreg = X.size();
    X.insert(X.end(), L1refs.begin(), L1refs.end());
    // X o H
    for (int pass = 0; pass < 2; pass++) for (size_t k = 0; k < X.size(); k++) {
        int x = X[k]; int lx = lvl(x); if (lx + 1 >= best.cost || lx + 1 > B) continue;
        int n = invs(t, valof(x), iv);
        for (int q = 0; q < n; q++) {
            int y = H.get(iv[q].y); if (y < 0) continue;
            int c = lx + lvl(y) + 1;
            if (c < best.cost && c <= B) { best.cost = c; best.root = mk(iv[q], x, y, c); }
        }
        (void)pass; break;
    }
    if (best.cost <= 3 || B <= 3) return best;
    // X o (X' o H): if x is reg -> X' over regs+L1, else X' over regs
    for (size_t k = 0; k < X.size(); k++) {
        int x = X[k]; int lx = lvl(x); if (lx + 2 >= best.cost) continue;
        int n = invs(t, valof(x), iv);
        size_t lim2 = (k < nreg) ? X.size() : nreg;
        for (int q = 0; q < n; q++) {
            u64 y = iv[q].y;
            for (size_t k2 = 0; k2 < lim2; k2++) {
                int x2 = X[k2]; int lx2 = lvl(x2); if (lx + lx2 + 2 >= best.cost) continue;
                int n2 = invs(y, valof(x2), iv2);
                for (int q2 = 0; q2 < n2; q2++) {
                    int z = H.get(iv2[q2].y); if (z < 0) continue;
                    int c = lx + lx2 + lvl(z) + 2;
                    if (c < best.cost && c <= B) {
                        int inner = mk(iv2[q2], x2, z, lx2 + lvl(z) + 1);
                        best.cost = c; best.root = mk(iv[q], x, inner, c);
                    }
                }
            }
        }
    }
    if (best.cost <= 4 || B <= 4) return best;
    for (int x : L2refs) {
        int n = invs(t, valof(x), iv);
        for (int q = 0; q < n; q++) {
            int y = H.get(iv[q].y); if (y < 0 || lvl(y) < 2) continue;
            int c = 2 + lvl(y) + 1;
            if (c < best.cost) { best.cost = c; best.root = mk(iv[q], x, y, c); return best; }
        }
    }
    return best;
}

// ---------------- emission with LRU registers ----------------
static std::vector<std::array<int, 4>> prog;  // op char code, a, b, d
static long long lastUse[NR]; static long long clockT = 0;
static std::vector<u64> remaining;
static std::unordered_set<u64> remSet;

static int allocReg(const std::vector<int> &pinned) {
    for (int i = 0; i < NR; i++) if (!def[i]) return i;
    int best = -1;
    for (int i = 0; i < NR; i++) {
        if (std::find(pinned.begin(), pinned.end(), i) != pinned.end()) continue;
        if (best < 0 || lastUse[i] < lastUse[best]) best = i;
    }
    return best;
}

// emit node ref (post-order). memo maps node index -> register
static int emit(int ref, std::vector<int> &memo, std::vector<int> &pinned) {
    if (ref < NR) { lastUse[ref] = ++clockT; return ref; }
    int idx = ref - NR;
    if (memo[idx] >= 0) return memo[idx];
    Node nd = nodes[idx];
    int ra = emit(nd.a, memo, pinned);
    pinned.push_back(ra);
    int rb = emit(nd.b, memo, pinned);
    pinned.push_back(rb);
    int d = allocReg(pinned);
    prog.push_back({(int)nd.op, ra, rb, d});
    R[d] = nd.v; def[d] = true; lastUse[d] = ++clockT;
    lastUse[ra] = lastUse[rb] = clockT;
    if (remSet.erase(nd.v)) {}
    memo[idx] = d;
    pinned.push_back(d);
    return d;
}

static void collectRegs(int ref, std::vector<int> &out, std::vector<char> &seen) {
    if (ref < NR) { out.push_back(ref); return; }
    int idx = ref - NR; if (seen[idx]) return; seen[idx] = 1;
    collectRegs(nodes[idx].a, out, seen); collectRegs(nodes[idx].b, out, seen);
}

static void emitPlan(int root) {
    std::vector<int> memo(nodes.size(), -1), pinned; std::vector<char> seen(nodes.size(), 0);
    collectRegs(root, pinned, seen);
    emit(root, memo, pinned);
}

// ---------------- recursive mixed-radix construction ----------------
static int ce(u64 v) {
    int r = H.get(v); if (r >= 0) return lvl(r);
    int bits = 64 - __builtin_clzll(v);
    return bits <= 26 ? 3 : 3 + (bits - 26 + 7) / 8;
}
static std::vector<int> Xall;  // regs + L1
static int KTOP = 6, MAXD = 3;
static Plan construct(u64 t, int depth) {
    Plan p = search(t, 3);
    if (p.root >= 0) return p;
    struct C { int est; int a; u64 q, r; char op; };
    std::vector<C> cs;
    for (int a : Xall) {
        u64 va = valof(a); if (va < 2 || va >= t) continue;
        u64 q0 = t / va, r0 = t % va;
        int la = lvl(a);
        cs.push_back({la + 1 + ce(q0) + (r0 ? 1 + ce(r0) : 0), a, q0, r0, '+'});
        u128 up = (u128)va * (q0 + 1);
        if (r0 && up <= LIMIT) cs.push_back({la + 1 + ce(q0 + 1) + 1 + ce(va - r0), a, q0 + 1, va - r0, '-'});
    }
    if (cs.empty() || depth >= MAXD) {
        // last resort: t = 2*h (+1) via halving recursion on small register set
        Plan best;
        if (depth >= MAXD + 3) return best;
        // pick largest value < t
        int a = -1; for (int x : Xall) { u64 v = valof(x); if (v >= 2 && v < t && (a < 0 || v > valof(a))) a = x; }
        if (a < 0) return best;
        u64 va = valof(a), q = t / va, r = t % va;
        Plan pq = q > 1 ? construct(q, depth + 1) : Plan{0, -1};
        if (q > 1 && pq.root < 0) return best;
        int m = q > 1 ? addNode(va * q, '*', a, pq.root, lvl(a) + pq.cost + 1) : a;
        int cm = q > 1 ? lvl(a) + pq.cost + 1 : lvl(a);
        if (!r) { best.cost = cm; best.root = m; return best; }
        Plan pr = construct(r, depth + 1); if (pr.root < 0) return best;
        best.cost = cm + pr.cost + 1; best.root = addNode(t, '+', m, pr.root, best.cost); return best;
    }
    int k = std::min((int)cs.size(), KTOP);
    std::partial_sort(cs.begin(), cs.begin() + k, cs.end(), [](const C &x, const C &y) { return x.est < y.est; });
    Plan best;
    for (int i = 0; i < k; i++) {
        C c = cs[i];
        Plan pq; if (c.q == 1) { pq.cost = 0; pq.root = -2; } else pq = construct(c.q, depth + 1);
        if (pq.root == -1) continue;
        int cost = lvl(c.a) + (c.q == 1 ? 0 : pq.cost + 1);
        Plan pr; if (c.r) { pr = construct(c.r, depth + 1); if (pr.root < 0) continue; cost += pr.cost + 1; }
        if (cost >= best.cost) continue;
        int m = c.q == 1 ? c.a : addNode(valof(c.a) * c.q, '*', c.a, pq.root, lvl(c.a) + pq.cost + 1);
        int root = c.r ? addNode(t, c.op, m, pr.root, cost) : m;
        best.cost = cost; best.root = root;
    }
    return best;
}

// last-resort generic construction of t via binary from 1 (always valid)
static void fallback(u64 t) {
    std::vector<int> pinned;
    int src = -1; for (int i = 0; i < NR; i++) if (def[i]) { src = i; break; }
    int one = -1; for (int i = 0; i < NR; i++) if (def[i] && R[i] == 1) one = i;
    if (one < 0) { one = allocReg(pinned); prog.push_back({'/', src, src, one}); R[one] = 1; def[one] = true; lastUse[one] = ++clockT; }
    pinned.push_back(one);
    int hb = 63 - __builtin_clzll(t);
    int acc = allocReg(pinned); prog.push_back({'/', one, one, acc}); R[acc] = 1; def[acc] = true; pinned.push_back(acc);
    for (int b = hb - 1; b >= 0; b--) {
        prog.push_back({'+', acc, acc, acc}); R[acc] *= 2;
        if ((t >> b) & 1) { prog.push_back({'+', acc, one, acc}); R[acc] += 1; }
        lastUse[acc] = ++clockT;
    }
    remSet.erase(t);
}

int main(int argc, char **argv) {
    int maxB = 5; if (argc > 1) maxB = atoi(argv[1]);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string id; ss >> id >> LIMIT;
        int ns; ss >> ns; std::vector<u64> st(ns); for (auto &x : st) ss >> x;
        int nt; ss >> nt; std::vector<u64> tg(nt); for (auto &x : tg) ss >> x;
        memset(def, 0, sizeof def); prog.clear(); clockT = 0;
        for (int i = 0; i < NR; i++) lastUse[i] = 0;
        for (int i = 0; i < ns; i++) { R[i] = st[i]; def[i] = true; }
        remSet.clear(); for (u64 t : tg) remSet.insert(t);
        for (int i = 0; i < ns; i++) remSet.erase(st[i]);
        while (!remSet.empty()) {
            buildL2 = true; build();
            Xall.clear(); for (int i = 0; i < NR; i++) if (def[i] && H.get(R[i]) == i) Xall.push_back(i);
            Xall.insert(Xall.end(), L1refs.begin(), L1refs.end());
            Plan best;
            for (u64 t : remSet) { Plan p = search(t, 3); if (p.root >= 0 && p.cost < best.cost) best = p; }
            if (best.root < 0 && maxB >= 4) {
                std::vector<u64> ts(remSet.begin(), remSet.end()); std::sort(ts.begin(), ts.end());
                for (u64 t : ts) { Plan p = search(t, 4); if (p.root >= 0) { best = p; break; } }
            }
            if (best.root < 0) {
                u64 t = *std::min_element(remSet.begin(), remSet.end());
                best = construct(t, 0);
            }
            if (best.root >= 0) emitPlan(best.root);
            else fallback(*std::min_element(remSet.begin(), remSet.end()));
        }
        printf("%s %zu", id.c_str(), prog.size());
        for (auto &o : prog) printf(" %c %d %d %d", (char)o[0], o[1], o[2], o[3]);
        printf("\n"); fflush(stdout);
    }
}
