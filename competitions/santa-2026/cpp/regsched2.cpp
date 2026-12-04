// H4 M0b: register-wall scheduler, direct-order SA (window insertion moves + derivation switch).
// Same stdin/stdout format as regsched.cpp. All values kept (value sets are already minimal).
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <vector>
using namespace std;
struct D { char op; int a, b; };
int nS, nV, R, N;
vector<int> isT;
vector<vector<D>> der;
mt19937_64 rng(1);

// state
vector<int> ord, pos, ch;  // ord: value idx (nS..N-1) in time order; pos[x]
vector<vector<int>> users;   // users[x] = values whose chosen derivation reads x

void rebuildUsers() {
    users.assign(N, {});
    for (int i = 0; i < nV; i++) {
        const D& d = der[i][ch[i]];
        users[d.a].push_back(nS + i);
        if (d.b != d.a) users[d.b].push_back(nS + i);
    }
}
int lastUse(int x) { int t = -1; for (int u : users[x]) t = max(t, pos[u]); return t; }

vector<int> diffb;
long long cost(int& peak, int& over) {
    int T = nV;
    diffb.assign(T + 2, 0);
    for (int x = 0; x < N; x++) {
        int t = lastUse(x);
        if (x < nS) { if (t > 0) { diffb[0]++; diffb[t]--; } }
        else { int s = pos[x]; int en = max(t, s + 1); diffb[s]++; diffb[en]--; }
    }
    int cur = 0; peak = 0; over = 0; long long sq = 0;
    for (int k = 0; k < T; k++) { cur += diffb[k]; peak = max(peak, cur); int o = max(0, cur - R); over += o; sq += (long long)o * o; }
    return 4LL * over + sq;
}

void moveTo(int p, int q) {  // move element at p to q
    int x = ord[p];
    if (p < q) for (int k = p; k < q; k++) { ord[k] = ord[k + 1]; pos[ord[k]] = k; }
    else for (int k = p; k > q; k--) { ord[k] = ord[k - 1]; pos[ord[k]] = k; }
    ord[q] = x; pos[x] = q;
}

int main(int argc, char** argv) {
    double secs = argc > 1 ? atof(argv[1]) : 60;
    if (argc > 2) rng.seed(atoll(argv[2]));
    cin >> nS >> nV >> R; N = nS + nV;
    isT.resize(nV); der.resize(nV);
    for (int i = 0; i < nV; i++) {
        int k; cin >> isT[i] >> k;
        for (int j = 0; j < k; j++) { string op; D d; cin >> op >> d.a >> d.b; d.op = op[0]; der[i].push_back(d); }
    }
    ch.assign(nV, 0); pos.assign(N, -1);
    // acyclic init by BFS levels
    vector<char> rc(N, 0); for (int i = 0; i < nS; i++) rc[i] = 1;
    while ((int)ord.size() < nV) {
        vector<int> nw;
        for (int i = 0; i < nV; i++) if (!rc[nS + i])
            for (int j = 0; j < (int)der[i].size(); j++) if (rc[der[i][j].a] && rc[der[i][j].b]) { ch[i] = j; nw.push_back(i); break; }
        if (nw.empty()) { fprintf(stderr, "unreachable\n"); return 1; }
        for (int i : nw) { rc[nS + i] = 1; pos[nS + i] = ord.size(); ord.push_back(nS + i); }
    }
    if (argc > 5) {  // seed file: nV lines "valueIdx derivIdx" in time order
        FILE* f = fopen(argv[5], "r"); vector<int> so; int x, j;
        while (fscanf(f, "%d %d", &x, &j) == 2) { so.push_back(x); ch[x - nS] = j; }
        fclose(f);
        if ((int)so.size() == nV) { ord = so; for (int k = 0; k < nV; k++) pos[ord[k]] = k; fprintf(stderr, "seeded\n"); }
    }
    rebuildUsers();
    int peak, over; long long c = cost(peak, over);
    long long bestc = c; int bpk = peak, bov = over; vector<int> bord = ord, bch = ch;
    fprintf(stderr, "init cost %lld peak %d over %d\n", c, peak, over);
    uniform_real_distribution<double> U(0, 1);
    auto t0 = chrono::steady_clock::now();
    double T0 = argc > 3 ? atof(argv[3]) : 3.0, T1 = argc > 4 ? atof(argv[4]) : 0.2, Tm = T0, el = 0;
    long it = 0;
    while (true) {
        if ((it & 1023) == 0) {
            el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            if (el > secs || bov == 0) break;
            Tm = T0 * pow(T1 / T0, el / secs);
        }
        it++;
        if (rng() % 8) {
            int p = rng() % nV, x = ord[p];
            const D& d = der[x - nS][ch[x - nS]];
            int lo = max(d.a >= nS ? pos[d.a] : -1, d.b >= nS ? pos[d.b] : -1) + 1;
            int hi = nV - 1; for (int u : users[x]) hi = min(hi, pos[u] - 1);
            if (hi <= lo) continue;
            int q = lo + rng() % (hi - lo + 1);
            if (q == p) continue;
            moveTo(p, q);
            int pk, ov; long long nc = cost(pk, ov);
            if (nc <= c || U(rng) < exp(-(nc - c) / Tm)) { c = nc; peak = pk; over = ov; }
            else moveTo(q, p);
        } else {
            int i = rng() % nV; if (der[i].size() < 2) continue;
            int j = rng() % der[i].size(); if (j == ch[i]) continue;
            const D& d = der[i][j]; int p = pos[nS + i];
            if ((d.a >= nS && pos[d.a] >= p) || (d.b >= nS && pos[d.b] >= p)) continue;
            int old = ch[i]; ch[i] = j; rebuildUsers();
            int pk, ov; long long nc = cost(pk, ov);
            if (nc <= c || U(rng) < exp(-(nc - c) / Tm)) { c = nc; peak = pk; over = ov; }
            else { ch[i] = old; rebuildUsers(); }
        }
        if (c < bestc) { bestc = c; bpk = peak; bov = over; bord = ord; bch = ch;
            fprintf(stderr, "[%.1fs] cost %lld peak %d over %d\n", el, c, peak, over); }
    }
    printf("COST %lld PEAK %d OVER %d KEPT %d ITERS %ld\n", bestc, bpk, bov, nV, it);
    for (int x : bord) { const D& d = der[x - nS][bch[x - nS]]; printf("%d %c %d %d\n", x, d.op, d.a, d.b); }
}
