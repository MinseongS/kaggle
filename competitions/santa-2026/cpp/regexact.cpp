// H4 M1: exact window repair for register-wall scheduling.
// stdin: same problem format as regsched*.cpp. argv: orderfile secs pad
// orderfile: regsched2 output (first line header, then "x op a b" in time order).
// Takes the window [minOver-pad, maxOver+pad] and searches ALL orders + derivation choices
// of the window values (DFS over (computed set, live set) with memo, explicit drops when tight)
// so that live <= R everywhere. Pre/post window schedule fixed. Output same format as regsched2.
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>
using namespace std;
struct D { char op; int a, b; };
int nS, nV, R, N;
vector<int> isT;
vector<vector<D>> der;
vector<int> ord, ch, pos;
using W4 = array<uint64_t, 4>;
struct H { size_t operator()(const pair<W4, W4>& k) const { uint64_t h = 1469598103934665603ULL; for (auto x : k.first) h = (h ^ x) * 1099511628211ULL; for (auto x : k.second) h = (h ^ x) * 1099511628211ULL; return h; } };
inline bool tb(const W4& w, int i) { return w[i >> 6] >> (i & 63) & 1; }
inline void sb(W4& w, int i) { w[i >> 6] |= 1ULL << (i & 63); }
inline void cb(W4& w, int i) { w[i >> 6] &= ~(1ULL << (i & 63)); }
inline int pc(const W4& w) { int s = 0; for (auto x : w) s += __builtin_popcountll(x); return s; }

// window data (pool indices)
vector<int> poolG;            // pool idx -> global value idx
vector<int> gpool;            // global -> pool idx or -1
vector<int> Wp;               // pool idx of window values (to compute)
vector<char> inW, need;       // by pool idx
vector<vector<pair<int,int>>> wder;  // per pool idx (window values): (pa,pb) operand pool idx; derivation idx stored separately
vector<vector<int>> wderIdx;
vector<vector<pair<int,int>>> usesOf;  // pool x -> list of (window pool y, deriv k) that read x
unordered_set<pair<W4, W4>, H> seen;
vector<pair<int,int>> path, bestPath;  // (pool y, deriv k)
chrono::steady_clock::time_point t0; double secs; long nodes = 0; bool timeout = false;

inline bool avail(int x, const W4& C, const W4& L) { return tb(L, x) || (inW[x] && !tb(C, x)); }
bool derOK(int y, int k, const W4& C, const W4& L) { auto [a, b] = wder[y][k]; return avail(a, C, L) && avail(b, C, L); }
bool alive(int x, const W4& C, const W4& L) {
    if (need[x]) return true;
    for (auto [y, k] : usesOf[x]) if (!tb(C, y) && derOK(y, k, C, L)) return true;
    return false;
}
// prune dead live values; return false if some uncomputed window value has no possible derivation
bool normalize(const W4& C, W4& L) {
    bool ch = true;
    while (ch) {
        ch = false;
        for (int x = 0; x < (int)poolG.size(); x++) if (tb(L, x) && !alive(x, C, L)) { cb(L, x); ch = true; }
    }
    for (int y : Wp) if (!tb(C, y)) {
        bool ok = false; for (int k = 0; k < (int)wder[y].size() && !ok; k++) ok = derOK(y, k, C, L);
        if (!ok) return false;
    }
    return true;
}
bool dfs(W4 C, W4 L, int done) {
    if (timeout) return false;
    if ((++nodes & 4095) == 0 && chrono::duration<double>(chrono::steady_clock::now() - t0).count() > secs) { timeout = true; return false; }
    if (done == (int)Wp.size()) { bestPath = path; return true; }
    if (!seen.insert({C, L}).second) return false;
    // compute moves
    struct M { int y, k, sz; W4 C2, L2; };
    vector<M> ms;
    for (int y : Wp) if (!tb(C, y)) for (int k = 0; k < (int)wder[y].size(); k++) {
        auto [a, b] = wder[y][k];
        if (!tb(L, a) || !tb(L, b)) continue;
        W4 C2 = C, L2 = L; sb(C2, y);
        if (!normalize(C2, L2)) continue;   // y not yet in L2: L2 = values kept after this step (operands freed if dead)
        if (pc(L2) + 1 > R) continue;
        if (alive(y, C2, L2)) sb(L2, y);
        ms.push_back({y, k, pc(L2), C2, L2});
    }
    sort(ms.begin(), ms.end(), [](const M& p, const M& q) { return p.sz < q.sz; });
    for (auto& m : ms) { path.push_back({m.y, m.k}); if (dfs(m.C2, m.L2, done + 1)) return true; path.pop_back(); if (timeout) return false; }
    // explicit drop moves (only when tight)
    if (pc(L) >= R - 1) {
        for (int x = 0; x < (int)poolG.size(); x++) if (tb(L, x) && !need[x]) {
            W4 L2 = L; cb(L2, x);
            if (!normalize(C, L2)) continue;
            if (dfs(C, L2, done)) return true;
            if (timeout) return false;
        }
    }
    return false;
}

int main(int argc, char** argv) {
    cin >> nS >> nV >> R; N = nS + nV;
    isT.resize(nV); der.resize(nV);
    for (int i = 0; i < nV; i++) { int k; cin >> isT[i] >> k; for (int j = 0; j < k; j++) { string op; D d; cin >> op >> d.a >> d.b; d.op = op[0]; der[i].push_back(d); } }
    secs = atof(argv[2]); int pad = atoi(argv[3]);
    { ifstream f(argv[1]); string line; getline(f, line); int x, a, b; string op;
      ch.assign(nV, -1);
      while (f >> x >> op >> a >> b) { ord.push_back(x); auto& ds = der[x - nS];
        for (int j = 0; j < (int)ds.size(); j++) if (ds[j].op == op[0] && ds[j].a == a && ds[j].b == b) ch[x - nS] = j; } }
    if ((int)ord.size() != nV) { fprintf(stderr, "bad order\n"); return 1; }
    pos.assign(N, -1); for (int k = 0; k < nV; k++) pos[ord[k]] = k;
    // live profile (same convention as regsched2)
    vector<int> last(N, -1);
    for (int i = 0; i < nV; i++) { auto& d = der[i][ch[i]]; int p = pos[nS + i]; last[d.a] = max(last[d.a], p); last[d.b] = max(last[d.b], p); }
    vector<int> cnt(nV + 1, 0);
    auto interval = [&](int x, int& s, int& e) { if (x < nS) { s = 0; e = last[x] > 0 ? last[x] : 0; } else { s = pos[x]; e = max(last[x], s + 1); } };
    for (int x = 0; x < N; x++) { int s, e; interval(x, s, e); for (int k = s; k < e; k++) cnt[k]++; }
    int lo = INT_MAX, hi = -1, pk = 0;
    for (int k = 0; k < nV; k++) { pk = max(pk, cnt[k]); if (cnt[k] > R) { lo = min(lo, k); hi = max(hi, k); } }
    fprintf(stderr, "peak %d over-range [%d,%d]\n", pk, hi < 0 ? -1 : lo, hi);
    auto emit = [&](const char* tag, int peak) {
        printf("%s PEAK %d\n", tag, peak);
        for (int x : ord) { auto& d = der[x - nS][ch[x - nS]]; printf("%d %c %d %d\n", x, d.op, d.a, d.b); }
    };
    if (hi < 0) { emit("OK", pk); return 0; }
    lo = max(0, lo - pad); hi = min(nV - 1, hi + pad);
    // pool: window values + values live entering lo (interval covers lo, computed before lo)
    gpool.assign(N, -1);
    auto addp = [&](int g) { if (gpool[g] < 0) { gpool[g] = poolG.size(); poolG.push_back(g); } return gpool[g]; };
    W4 L0{}, C0{};
    for (int x = 0; x < N; x++) { int s, e; interval(x, s, e); if (s < lo && e > lo) sb(L0, addp(x)); }
    for (int k = lo; k <= hi; k++) Wp.push_back(addp(ord[k]));
    int P = poolG.size();
    if (P > 256) { fprintf(stderr, "pool too big %d\n", P); emit("FAIL", pk); return 0; }
    inW.assign(P, 0); need.assign(P, 0);
    for (int y : Wp) inW[y] = 1;
    for (int k = hi + 1; k < nV; k++) { auto& d = der[ord[k] - nS][ch[ord[k] - nS]]; for (int g : {d.a, d.b}) if (gpool[g] >= 0) need[gpool[g]] = 1; }
    wder.assign(P, {}); wderIdx.assign(P, {}); usesOf.assign(P, {});
    for (int y : Wp) { int i = poolG[y] - nS;
        for (int j = 0; j < (int)der[i].size(); j++) { int a = gpool[der[i][j].a], b = gpool[der[i][j].b];
            if (a < 0 || b < 0) continue;
            int k = wder[y].size(); wder[y].push_back({a, b}); wderIdx[y].push_back(j);
            usesOf[a].push_back({y, k}); if (b != a) usesOf[b].push_back({y, k}); } }
    fprintf(stderr, "window [%d,%d] |W| %zu pool %d live-in %d\n", lo, hi, Wp.size(), P, pc(L0));
    t0 = chrono::steady_clock::now();
    W4 L = L0;
    if (!normalize(C0, L)) { fprintf(stderr, "infeasible start\n"); emit("FAIL", pk); return 0; }
    bool ok = dfs(C0, L, 0);
    fprintf(stderr, "dfs %s nodes %ld states %zu timeout %d\n", ok ? "FOUND" : "none", nodes, seen.size(), (int)timeout);
    if (!ok) { emit(timeout ? "TIMEOUT" : "INFEASIBLE", pk); return 0; }
    for (int k = 0; k < (int)bestPath.size(); k++) { auto [y, kk] = bestPath[k]; int g = poolG[y]; ord[lo + k] = g; ch[g - nS] = wderIdx[y][kk]; }
    emit("FIXED", R);
}
