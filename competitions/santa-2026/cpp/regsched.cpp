// H4 M0: register-wall exact scheduler (no recompute).
// Given a value set (starts + values) and per-value derivation alternatives, search
// (priority order, derivation choice) by SA so that a straight-line program of the kept
// values fits in R registers. Kept = targets + closure of chosen derivations (unused
// non-target values are dropped => each drop is -1 instruction).
// Decoder: list scheduling by priority (any topological order reachable).
// stdin: nS nV R ; nV lines "isTarget k (op ia ib)*k" (indices: 0..nS-1 starts, nS+i values)
// stdout: best cost line then kept order lines "vi op ia ib".
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <queue>
#include <random>
#include <string>
#include <vector>
using namespace std;
struct D { char op; int a, b; };
int nS, nV, R;
vector<int> isT;
vector<vector<D>> der;
mt19937_64 rng(12345);

struct Eval { long long cost; int peak, over, kept; bool ok; vector<int> order; };

Eval evaluate(const vector<double>& pri, const vector<int>& ch) {
    Eval e; e.ok = false; e.cost = LLONG_MAX / 4;
    int N = nS + nV;
    // kept closure
    vector<char> keep(N, 0);
    vector<int> st;
    for (int i = 0; i < nV; i++) if (isT[i]) { keep[nS + i] = 1; st.push_back(nS + i); }
    while (!st.empty()) {
        int x = st.back(); st.pop_back();
        if (x < nS) continue;
        const D& d = der[x - nS][ch[x - nS]];
        for (int y : {d.a, d.b}) if (!keep[y]) { keep[y] = 1; st.push_back(y); }
    }
    // indegree
    vector<int> indeg(N, 0);
    vector<vector<int>> succ(N);
    for (int x = nS; x < N; x++) if (keep[x]) {
        const D& d = der[x - nS][ch[x - nS]];
        if (d.a >= nS) { indeg[x]++; succ[d.a].push_back(x); }
        if (d.b >= nS && d.b != d.a) { indeg[x]++; succ[d.b].push_back(x); }
    }
    priority_queue<pair<double, int>> pq;
    int kept = 0;
    for (int x = nS; x < N; x++) if (keep[x]) { kept++; if (!indeg[x]) pq.push({pri[x - nS], x}); }
    vector<int> order; order.reserve(kept);
    while (!pq.empty()) {
        int x = pq.top().second; pq.pop(); order.push_back(x);
        for (int y : succ[x]) if (--indeg[y] == 0) pq.push({pri[y - nS], y});
    }
    if ((int)order.size() != kept) { e.kept = kept; e.cost = 1000000LL * (kept - (long long)order.size()) + kept; return e; }
    int T = order.size();
    vector<int> pos(N, -1), last(N, -1);
    for (int i = 0; i < nS; i++) pos[i] = -1;
    for (int k = 0; k < T; k++) pos[order[k]] = k;
    for (int k = 0; k < T; k++) {
        const D& d = der[order[k] - nS][ch[order[k] - nS]];
        last[d.a] = max(last[d.a], k); last[d.b] = max(last[d.b], k);
    }
    // live after step k: defined (pos<=k) and last>k, plus the value at k itself
    vector<int> diff(T + 2, 0);
    for (int x = 0; x < N; x++) {
        if (x >= nS && !keep[x]) continue;
        int s = x < nS ? 0 : pos[x];
        int t = last[x];  // live on steps s..t-1 (after-step counts), and itself at s
        // count at step k (after executing k) for k in [s, t-1]; if t<=s count at s only (for computed)
        if (x < nS) { if (t > 0) { diff[0]++; diff[t]--; } }
        else { int en = max(t, s + 1); diff[s]++; diff[en]--; }
    }
    int cur = 0, peak = 0, over = 0;
    for (int k = 0; k < T; k++) { cur += diff[k]; peak = max(peak, cur); over += max(0, cur - R); }
    e.ok = true; e.peak = peak; e.over = over; e.kept = kept; e.order = order;
    e.cost = 3LL * over + kept;
    return e;
}

int main(int argc, char** argv) {
    double secs = argc > 1 ? atof(argv[1]) : 60;
    if (argc > 2) rng.seed(atoll(argv[2]));
    cin >> nS >> nV >> R;
    isT.resize(nV); der.resize(nV);
    for (int i = 0; i < nV; i++) {
        int k; cin >> isT[i] >> k;
        for (int j = 0; j < k; j++) { string op; D d; cin >> op >> d.a >> d.b; d.op = op[0]; der[i].push_back(d); }
    }
    vector<int> ch(nV, 0);
    vector<double> pri(nV);
    // init: priority = -(value magnitude rank) proxy: input order index (python sorts ascending)
    for (int i = 0; i < nV; i++) pri[i] = -i;
    // acyclic init: BFS reachability from starts, pick first derivation whose operands are reached
    {
        vector<char> rc(nS + nV, 0); for (int i = 0; i < nS; i++) rc[i] = 1;
        bool chg = true; int lvl = 0; vector<int> L(nV, -1);
        while (chg) {
            chg = false; lvl++;
            vector<int> newly;
            for (int i = 0; i < nV; i++) if (!rc[nS + i])
                for (int j = 0; j < (int)der[i].size(); j++) if (rc[der[i][j].a] && rc[der[i][j].b]) { ch[i] = j; newly.push_back(i); break; }
            for (int i : newly) { rc[nS + i] = 1; L[i] = lvl; pri[i] = -lvl * 1000.0 - i * 0.001; chg = true; }
        }
        int un = 0; for (int i = 0; i < nV; i++) if (!rc[nS + i]) un++;
        vector<int> id(nV); for (int i = 0; i < nV; i++) id[i] = i;
        sort(id.begin(), id.end(), [&](int a, int b) { return pri[a] > pri[b]; });
        for (int r = 0; r < nV; r++) pri[id[r]] = -r;
        fprintf(stderr, "unreachable values %d, levels %d\n", un, lvl);
    }
    Eval cur = evaluate(pri, ch), best = cur; vector<int> bestCh = ch;
    fprintf(stderr, "init cost %lld peak %d over %d kept %d ok %d\n", cur.cost, cur.peak, cur.over, cur.kept, cur.ok);
    auto t0 = chrono::steady_clock::now();
    double T0 = 2.0, T1 = 0.05;
    long it = 0;
    uniform_real_distribution<double> U(0, 1);
    while (true) {
        if ((it & 255) == 0) {
            double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            if (el > secs) break;
        }
        double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        double Tm = T0 * pow(T1 / T0, el / secs);
        it++;
        int mv = rng() % 10;
        vector<double> np = pri; vector<int> nc = ch;
        if (mv < 3) { int i = rng() % nV; np[i] = -U(rng) * nV; }
        else if (mv < 5) { int i = rng() % nV, j = rng() % nV; swap(np[i], np[j]); }
        else if (mv < 8) {
            int i = rng() % nV; vector<pair<int,int>> nb;  // (node, +1 succ / -1 pred)
            const D& d = der[i][ch[i]];
            if (d.a >= nS) nb.push_back({d.a - nS, -1});
            if (d.b >= nS) nb.push_back({d.b - nS, -1});
            for (int y = 0; y < nV; y++) { const D& e2 = der[y][ch[y]]; if (e2.a == nS + i || e2.b == nS + i) nb.push_back({y, +1}); }
            if (nb.empty()) continue;
            auto [j, dir] = nb[rng() % nb.size()];
            double eps = 1e-3 * (1 + U(rng));
            np[i] = dir > 0 ? pri[j] + eps : pri[j] - eps;   // just before successor / just after predecessor
        }
        else { int i = rng() % nV; if (der[i].size() < 2) continue; nc[i] = rng() % der[i].size(); }
        Eval e = evaluate(np, nc);
        long long dc = e.cost - cur.cost;
        if (dc <= 0 || U(rng) < exp(-dc / Tm)) {
            pri = np; ch = nc; cur = e;
            if (cur.cost < best.cost) { best = cur; bestCh = ch; fprintf(stderr, "[%.1fs] cost %lld peak %d over %d kept %d\n", el, best.cost, best.peak, best.over, best.kept); }
        }
    }
    printf("COST %lld PEAK %d OVER %d KEPT %d ITERS %ld\n", best.cost, best.peak, best.over, best.kept, it);
    for (int x : best.order) { const D& d = der[x - nS][bestCh[x - nS]]; printf("%d %c %d %d\n", x, d.op, d.a, d.b); }
    return 0;
}
