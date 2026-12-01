// H2 M0: toolkit measurement + "toolkit -> target finishing cost" evaluator.
// Toolkit K = non-start, non-target values with no target ancestor (pure constants built from starts).
// Post P = everything else (targets + target-dependent helpers). Frontier cost = |K| + |P|.
// Evaluator: greedy finisher from S = starts ∪ K. Repeatedly finish the cheapest remaining target with
// depth ≤3 shapes (1: S∘S, 2: S∘D1 / x+x / x*x, 3: D1∘D1 or S∘(S∘D1)), adding the target and its
// intermediates to S (registers ignored). Unreached targets are charged FALLBACK each.
// stdin: puzzle line + program line (as walk). stdout per puzzle:
//   id ns nt K P greedy unreached dropgain realgain nfull
// realgain: best real delta vs frontier among drops whose greedy reaches every target (unreached=0); nfull = such drops
// dropgain (mode 1): best of  [ |K|-|drop set| + greedy(S without k and its K-only dependents) ] - (|K|+greedy(S))
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

typedef unsigned long long u64;
typedef __uint128_t u128;
static u64 LIMIT;
static int FALLBACK = 6;

static inline bool app(char op, u64 a, u64 b, u64 &o) {
    switch (op) {
        case '+': { u64 s = a + b; if (s < a || s > LIMIT) return false; o = s; return true; }
        case '-': if (a <= b) return false; o = a - b; return true;
        case '*': { u128 p = (u128)a * b; if (p > LIMIT) return false; o = (u64)p; return true; }
        case '/': if (!b || a % b) return false; o = a / b; return true;
    }
    return false;
}
static inline int invs(u64 t, u64 a, u64 *o) {
    int n = 0;
    if (t > a) o[n++] = t - a;
    if (a > t) o[n++] = a - t;
    if (t + a > t && t + a <= LIMIT) o[n++] = t + a;
    if (a > 1 && t % a == 0) o[n++] = t / a;
    if (a % t == 0 && a / t > 1) o[n++] = a / t;
    if (a > 1) { u128 p = (u128)t * a; if (p <= LIMIT) o[n++] = (u64)p; }
    return n;
}
static u64 isqrt(u64 x) { u64 r = (u64)__builtin_sqrtl((long double)x); while (r * r > x) r--; while ((r + 1) * (r + 1) <= x) r++; return r; }

// greedy finisher; returns total ops added, counts unreached
static int greedy(std::vector<u64> S, std::vector<u64> R, int &unreached) {
    unreached = 0; int cost = 0;
    std::unordered_set<u64> inS(S.begin(), S.end());
    // targets already present cost 0
    { std::vector<u64> r2; for (u64 t : R) if (!inS.count(t)) r2.push_back(t); R.swap(r2); }
    const char OPS[4] = {'+', '-', '*', '/'};
    while (!R.empty()) {
        // D1 = one-op values from S (not in S)
        std::unordered_set<u64> D1; D1.reserve(S.size() * S.size() * 4);
        for (size_t i = 0; i < S.size(); i++) for (size_t j = 0; j < S.size(); j++) for (char op : OPS) {
            u64 o; if (app(op, S[i], S[j], o) && !inS.count(o)) D1.insert(o);
        }
        int bestc = 99; size_t bi = 0; std::vector<u64> bextra;
        for (size_t ri = 0; ri < R.size() && bestc > 1; ri++) {
            u64 t = R[ri]; u64 y[6], x[6]; int c = 99; std::vector<u64> extra;
            if (D1.count(t)) c = 1;
            if (c > 2) {
                for (u64 a : S) { int n = invs(t, a, y); for (int k = 0; k < n; k++) if (D1.count(y[k])) { c = 2; extra = {y[k]}; break; } if (c == 2) break; }
                if (c > 2 && t % 2 == 0 && D1.count(t / 2)) { c = 2; extra = {t / 2}; }
                if (c > 2) { u64 r = isqrt(t); if (r * r == t && D1.count(r)) { c = 2; extra = {r}; } }
            }
            if (c > 3 && bestc > 3) {
                for (u64 d : D1) { int n = invs(t, d, y); for (int k = 0; k < n; k++) if (y[k] != d && D1.count(y[k])) { c = 3; extra = {d, y[k]}; break; } if (c == 3) break; }
                if (c > 3) for (u64 a : S) {
                    int n = invs(t, a, y);
                    for (int k = 0; k < n && c > 3; k++) { if (inS.count(y[k]) || D1.count(y[k])) continue;
                        for (u64 b : S) { int m = invs(y[k], b, x); for (int q = 0; q < m; q++) if (D1.count(x[q])) { c = 3; extra = {x[q], y[k]}; break; } if (c == 3) break; } }
                    if (c == 3) break;
                }
            }
            if (c < bestc) { bestc = c; bi = ri; bextra = extra; }
        }
        if (bestc == 99) { unreached += (int)R.size(); cost += FALLBACK * (int)R.size(); break; }
        cost += bestc;
        for (u64 e : bextra) if (inS.insert(e).second) S.push_back(e);
        u64 t = R[bi]; if (inS.insert(t).second) S.push_back(t);
        R.erase(R.begin() + bi);
        std::vector<u64> r2; for (u64 q : R) if (!inS.count(q)) r2.push_back(q); R.swap(r2);
    }
    return cost;
}

int main(int argc, char **argv) {
    int mode = argc > 1 ? atoi(argv[1]) : 0; if (argc > 2) FALLBACK = atoi(argv[2]);
    std::string l1, l2;
    while (std::getline(std::cin, l1) && std::getline(std::cin, l2)) {
        std::istringstream s1(l1), s2(l2);
        std::string id; s1 >> id >> LIMIT;
        int ns; s1 >> ns; std::vector<u64> st(ns); for (auto &x : st) s1 >> x;
        int nt; s1 >> nt; std::vector<u64> tg(nt); for (auto &x : tg) s1 >> x;
        std::unordered_set<u64> T(tg.begin(), tg.end());
        int n; s2 >> n;
        std::vector<u64> val; std::vector<int> A, B; std::unordered_map<u64, int> idx;
        for (int i = 0; i < ns; i++) { idx[st[i]] = (int)val.size(); val.push_back(st[i]); A.push_back(-1); B.push_back(-1); }
        int reg[48]; for (int i = 0; i < 48; i++) reg[i] = i < ns ? i : -1;
        for (int i = 0; i < n; i++) {
            std::string op; int a, b, d; s2 >> op >> a >> b >> d;
            u64 o; app(op[0], val[reg[a]], val[reg[b]], o);
            auto it = idx.find(o);
            if (it == idx.end()) { idx[o] = (int)val.size(); val.push_back(o); A.push_back(reg[a]); B.push_back(reg[b]); reg[d] = (int)val.size() - 1; }
            else reg[d] = it->second;
        }
        int N = (int)val.size();
        std::vector<char> tdep(N, 0);  // depends on (or is) a target
        for (int i = ns; i < N; i++) tdep[i] = T.count(val[i]) || tdep[A[i]] || tdep[B[i]];
        std::vector<int> K; int P = 0;
        for (int i = ns; i < N; i++) { if (tdep[i]) P++; else K.push_back(i); }
        std::vector<u64> S(st); for (int k : K) S.push_back(val[k]);
        int un; int g = greedy(S, tg, un);
        int dropgain = 0, realgain = 0, nfull = 0;
        if (mode == 1) {
            int base = (int)K.size() + g;
            // drop one toolkit value k plus its K-descendants
            for (int k : K) {
                std::vector<char> rm(N, 0); rm[k] = 1; int nrm = 0;
                for (int i = ns; i < N; i++) if (!tdep[i] && i != k && (rm[A[i]] || rm[B[i]])) rm[i] = 1;
                std::vector<u64> S2(st); for (int q : K) { if (rm[q]) nrm++; else S2.push_back(val[q]); }
                int u2; int g2 = greedy(S2, tg, u2);
                int c = (int)K.size() - nrm + g2 - base;
                if (u2 == 0) { nfull++; int r = g2 - nrm - P; if (r < realgain) realgain = r; }
                if (c < dropgain) { dropgain = c; if (getenv("DBG")) fprintf(stderr, "%s k=%d nrm=%d g2=%d un2=%d\n", id.c_str(), k, nrm, g2, u2); }
            }
        }
        printf("%s %d %d %zu %d %d %d %d %d %d\n", id.c_str(), ns, nt, K.size(), P, g, un, dropgain, realgain, nfull);
        fflush(stdout);
    }
}
