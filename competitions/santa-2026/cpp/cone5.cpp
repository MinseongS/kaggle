// H3 falsification probe: for every target's private cone (size k), search a re-derivation with
// d <= min(k-1, 5) instructions from the remaining value set W (registers ignored), using
// meet-in-the-middle over V1 = W∘W, V2 = V1∘(W ∪ self).  Shapes: d1 W∘W | d2 W∘V1 | d3 V1∘V1, W∘V2 |
// d4 V1∘V2, W∘(W∘V2) | d5 V2∘V2, V1∘(W∘V2), W∘(W∘(W∘V2)).
// stdin: puzzle line + program line (as walk). stdout: per puzzle "id ntargets nprobed nimproved sumgain"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

typedef unsigned long long u64;
typedef __uint128_t u128;
static u64 LIMIT;

static inline bool app(char op, u64 a, u64 b, u64 &o) {
    switch (op) {
        case '+': { u64 s = a + b; if (s < a || s > LIMIT) return false; o = s; return true; }
        case '-': if (a <= b) return false; o = a - b; return true;
        case '*': { u128 p = (u128)a * b; if (p > LIMIT) return false; o = (u64)p; return true; }
        case '/': if (!b || a % b) return false; o = a / b; return true;
    }
    return false;
}
struct Inv { u64 y; };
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
struct HSet {
    std::vector<u64> k; size_t mask = 0; size_t n = 0;
    void reset(size_t cap) { size_t m = 16; while (m < cap * 2) m <<= 1; k.assign(m, 0); mask = m - 1; n = 0; }
    static inline size_t h(u64 x) { x ^= x >> 31; x *= 0x9E3779B97F4A7C15ULL; x ^= x >> 29; return (size_t)x; }
    inline bool has(u64 x) const { size_t i = h(x) & mask; while (k[i]) { if (k[i] == x) return true; i = (i + 1) & mask; } return false; }
    inline bool add(u64 x) { size_t i = h(x) & mask; while (k[i]) { if (k[i] == x) return false; i = (i + 1) & mask; } k[i] = x; n++; return true; }
};

int main(int argc, char **argv) {
    int maxD = argc > 1 ? atoi(argv[1]) : 5;
    std::string l1, l2;
    while (std::getline(std::cin, l1) && std::getline(std::cin, l2)) {
        std::istringstream s1(l1), s2(l2);
        std::string id; s1 >> id >> LIMIT;
        int ns; s1 >> ns; std::vector<u64> st(ns); for (auto &x : st) s1 >> x;
        int nt; s1 >> nt; std::vector<u64> tg(nt); for (auto &x : tg) s1 >> x;
        std::unordered_set<u64> T(tg.begin(), tg.end());
        int n; s2 >> n;
        // replay -> unique values with first derivation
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
        std::vector<int> users(N, 0);
        for (int i = ns; i < N; i++) { users[A[i]]++; users[B[i]]++; }
        int probed = 0, improved = 0, gain = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (int ti = ns; ti < N; ti++) {
            if (!T.count(val[ti])) continue;
            // private cone
            std::vector<int> cone{ti}, cnt(N, 0); std::vector<char> in(N, 0); in[ti] = 1;
            for (size_t h = 0; h < cone.size(); h++) {
                int v = cone[h]; if (v < ns) continue;
                int ch[2] = {A[v], B[v]};
                for (int k = 0; k < (A[v] == B[v] ? 1 : 2); k++) {
                    int u = ch[k]; cnt[u] += (A[v] == B[v]) ? 2 : 1;
                    if (!in[u] && u >= ns && !T.count(val[u]) && cnt[u] == users[u]) { in[u] = 1; cone.push_back(u); }
                }
            }
            int k = (int)cone.size();
            if (k < 2) continue;
            // descendants of ti are forbidden operands
            std::vector<char> bad(N, 0); bad[ti] = 1;
            for (int i = ns; i < N; i++) if (bad[A[i]] || bad[B[i]]) bad[i] = 1;  // values are in topo order by index
            std::vector<u64> W; HSet HW; HW.reset(N + 8);
            for (int i = 0; i < N; i++) if (!in[i] && !bad[i]) { W.push_back(val[i]); HW.add(val[i]); }
            u64 t = val[ti];
            int budget = std::min(k - 1, maxD);
            probed++;
            // V1
            HSet H1; H1.reset(W.size() * W.size() * 2 + 16); std::vector<u64> V1;
            const char ops[4] = {'+', '-', '*', '/'};
            for (size_t i = 0; i < W.size(); i++) for (size_t j = 0; j < W.size(); j++) for (char op : ops) {
                if ((op == '+' || op == '*') && j < i) continue;
                u64 o; if (app(op, W[i], W[j], o) && !HW.has(o) && H1.add(o)) V1.push_back(o);
            }
            int found = 99; u64 iv[6], iv2[6], iv3[6];
            auto inW = [&](u64 x) { return HW.has(x); };
            auto inV1 = [&](u64 x) { return H1.has(x); };
            // d1
            if (budget >= 1) for (u64 a : W) { int m = invs(t, a, iv); for (int q = 0; q < m; q++) if (inW(iv[q])) { found = 1; goto done; } }
            if (budget >= 2) for (u64 a : W) { int m = invs(t, a, iv); for (int q = 0; q < m; q++) if (inV1(iv[q])) { found = 2; goto done; } }
            if (budget >= 3) {
                for (u64 a : V1) { int m = invs(t, a, iv); for (int q = 0; q < m; q++) if (inV1(iv[q])) { found = 3; goto done; } }
                // W∘V2 : y = t inv w ; y = w' ∘ v1  (or v1∘v1 self)
                for (u64 a : W) { int m = invs(t, a, iv); for (int q = 0; q < m; q++) { u64 y = iv[q];
                    for (u64 b : W) { int m2 = invs(y, b, iv2); for (int q2 = 0; q2 < m2; q2++) if (inV1(iv2[q2])) { found = 3; goto done; } }
                    if (y % 2 == 0 && inV1(y / 2)) { found = 3; goto done; }
                } }
            }
            if (budget >= 4 || budget >= 5) {
                // build V2 = V1 ∘ W (+ self)
                HSet H2; size_t cap = V1.size() * W.size() * 3 + 16; if (cap > (1u << 27)) cap = 1u << 27;
                H2.reset(cap); std::vector<u64> V2;
                for (u64 x : V1) {
                    for (u64 w : W) for (char op : ops) {
                        u64 o; if (H2.n * 2 >= H2.k.size() * 0.45) break;
                        if (app(op, x, w, o) && !HW.has(o) && !H1.has(o) && H2.add(o)) V2.push_back(o);
                        if ((op == '-' || op == '/') && app(op, w, x, o) && !HW.has(o) && !H1.has(o) && H2.add(o)) V2.push_back(o);
                    }
                    u64 o; if (app('+', x, x, o) && !HW.has(o) && H2.add(o)) V2.push_back(o);
                    if (app('*', x, x, o) && !HW.has(o) && H2.add(o)) V2.push_back(o);
                }
                auto inV2 = [&](u64 x) { return H2.has(x); };
                if (budget >= 4) {
                    for (u64 a : V1) { int m = invs(t, a, iv); for (int q = 0; q < m; q++) if (inV2(iv[q])) { found = 4; goto done; } }
                    for (u64 a : W) { int m = invs(t, a, iv); for (int q = 0; q < m; q++) { u64 y = iv[q];
                        for (u64 b : W) { int m2 = invs(y, b, iv2); for (int q2 = 0; q2 < m2; q2++) if (inV2(iv2[q2])) { found = 4; goto done; } } } }
                }
                if (budget >= 5) {
                    for (u64 a : V2) { int m = invs(t, a, iv); for (int q = 0; q < m; q++) if (inV2(iv[q])) { found = 5; goto done; } }
                    for (u64 a : V1) { int m = invs(t, a, iv); for (int q = 0; q < m; q++) { u64 y = iv[q];
                        for (u64 b : W) { int m2 = invs(y, b, iv2); for (int q2 = 0; q2 < m2; q2++) if (inV2(iv2[q2])) { found = 5; goto done; } } } }
                    for (u64 a : W) { int m = invs(t, a, iv); for (int q = 0; q < m; q++) { u64 y = iv[q];
                        for (u64 b : W) { int m2 = invs(y, b, iv2); for (int q2 = 0; q2 < m2; q2++) { u64 z = iv2[q2];
                            for (u64 c : W) { int m3 = invs(z, c, iv3); for (int q3 = 0; q3 < m3; q3++) if (inV2(iv3[q3])) { found = 5; goto done; } } } } } }
                }
            }
        done:
            if (found < k) { improved++; gain += k - found; }
        }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("%s targets %d probed %d improved %d gain %d sec %.1f\n", id.c_str(), nt, probed, improved, gain, sec);
        fflush(stdout);
    }
}
