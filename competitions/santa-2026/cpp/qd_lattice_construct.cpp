// Santa 2026 — Pure Blank-Slate Cross-Scale Quotient-Difference (L_div U L_add) MITM
// & Multi-Target Hyperplane Lattice Constructor (cpp/qd_lattice_construct.cpp)
// Compile: clang++ -O3 -std=c++17 cpp/qd_lattice_construct.cpp -o bin/qd_lattice_construct
// CLI:     bin/qd_lattice_construct <secs> <seed> [d1_budget=22] [d2_budget=14] [--multi-out K]
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using u64 = unsigned long long;
using u128 = __uint128_t;
using i64 = long long;
using i128 = __int128_t;

static constexpr int NR = 48, MAX_PINS = 14;
static u64 LIMIT = 0;
static bool USE_CPU = false;

static inline double nowSec() {
    if (USE_CPU) { timespec ts; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
    static auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
static inline bool applyOp(char op, u64 a, u64 b, u64 &out) {
    if (!a || !b) return false;
    if (op == '+') { u128 s = (u128)a + b; if (s > LIMIT) return false; out = (u64)s; return true; }
    if (op == '-') { if (a <= b) return false; out = a - b; return true; }
    if (op == '*') { u128 p = (u128)a * b; if (p > LIMIT) return false; out = (u64)p; return true; }
    if (op == '/') { if (a % b) return false; out = a / b; return true; }
    return false;
}
static inline int bitLen(u64 v) { return v ? (64 - __builtin_clzll(v)) : 0; }
static inline double log2Fast(u64 v) { return (v <= 1) ? 0.0 : std::log2((double)v); }
static inline u64 hash64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct FlatMap {
    std::vector<u64> keys; std::vector<uint32_t> vals, gens;
    uint32_t gen = 1; size_t mask = 0, count = 0, capLimit = 0;
    void init(size_t pow2, size_t maxLoad) {
        keys.assign(pow2, 0); vals.assign(pow2, 0); gens.assign(pow2, 0);
        mask = pow2 - 1; capLimit = maxLoad; gen = 1; count = 0;
    }
    void clear() { count = 0; if (++gen == 0) { std::fill(gens.begin(), gens.end(), 0); gen = 1; } }
    inline bool put(u64 k, uint32_t v) {
        if (count >= capLimit) return false;
        size_t i = (size_t)hash64(k) & mask;
        while (gens[i] == gen) { if (keys[i] == k) return false; i = (i + 1) & mask; }
        gens[i] = gen; keys[i] = k; vals[i] = v; ++count; return true;
    }
    inline int get(u64 k) const {
        size_t i = (size_t)hash64(k) & mask;
        while (gens[i] == gen) { if (keys[i] == k) return (int)vals[i]; i = (i + 1) & mask; }
        return -1;
    }
};

struct Instr { char op; uint8_t a, b, d; };
struct HyperEdge {
    int hi = -1, deps[4] = {-1,-1,-1,-1}, sgn[4] = {0,0,0,0}, ndep = 0, qIdx = -1, estCost = 99, saving = 0;
    u64 q = 1; i64 resid = 0;
};
struct SubGoal { u64 val; double weight; };
struct StageAResult {
    std::vector<HyperEdge> bestEdge; std::vector<SubGoal> subGoals;
    std::vector<int> childCount, dfsOrder; int nHyper = 0;
};

static inline int estConstOps(u64 v) { int b = bitLen(v); return !v ? 0 : (b <= 7 ? 1 : (b <= 16 ? 2 : (b <= 26 ? 3 : 4))); }
static inline int estIndepOps(u64 t) { int b = bitLen(t); return b <= 12 ? 2 : (b <= 20 ? 3 : (b <= 28 ? 4 : (b <= 35 ? 5 : (b <= 42 ? 6 : 7)))); }

static void orientAndEval(const std::vector<u64> &T, int nT, const int *idx, const int *coef,
                          int qPos, u64 qVal, i64 rhs, std::vector<HyperEdge> &bestEdge) {
    int hiPos = -1, hi = -1;
    for (int k = 0; k < nT; ++k) if (idx[k] > hi) { hi = idx[k]; hiPos = k; }
    if (hiPos < 0 || hiPos == qPos) return;
    for (int a = 0; a < nT; ++a) for (int b = a + 1; b < nT; ++b) if (idx[a] == idx[b]) return;
    int hs = coef[hiPos];
    HyperEdge e; e.hi = hi; e.ndep = 0; e.qIdx = -1; e.q = 1;
    for (int k = 0; k < nT; ++k) if (k != hiPos) {
        e.deps[e.ndep] = idx[k]; e.sgn[e.ndep] = -hs * coef[k];
        if (k == qPos && qVal > 1) { e.qIdx = e.ndep; e.q = qVal; if ((u128)qVal * T[idx[k]] > LIMIT) return; }
        e.ndep++;
    }
    e.resid = (hs > 0) ? rhs : -rhs;
    u64 rAbs = (u64)std::llabs(e.resid);
    i128 chk = e.resid;
    for (int k = 0; k < e.ndep; ++k) chk += (e.sgn[k] > 0 ? 1 : -1) * (i128)T[e.deps[k]] * (k == e.qIdx ? (i128)e.q : 1);
    if (chk != (i128)T[hi]) return;
    int ops = (e.ndep - 1) + (e.qIdx >= 0 ? (1 + estConstOps(e.q) / 2) : 0) + (rAbs ? (1 + estConstOps(rAbs) / 2) : 0);
    int indep = estIndepOps(T[hi]), saving = indep - ops;
    if (rAbs == 0 && e.ndep <= 2 && e.q <= 32768) saving = std::max(saving, 3);
    if (rAbs <= 65535 && ops <= indep) saving = std::max(saving, 2);
    e.estCost = ops; e.saving = saving;
    if (saving >= 2) {
        auto &cur = bestEdge[hi];
        auto rankEdge = [](const HyperEdge &x) -> int {
            u64 ra = (u64)std::llabs(x.resid);
            int pen = (ra == 0) ? 0 : (ra <= 65535 ? 1 : (ra <= (1ULL << 20) ? 4 : 10));
            return x.estCost * 4 + pen;
        };
        if (cur.hi < 0 || rankEdge(e) < rankEdge(cur) || (rankEdge(e) == rankEdge(cur) && rAbs < (u64)std::llabs(cur.resid))) cur = e;
    }
}

static StageAResult runStageA(const std::vector<u64> &T, bool strictOnly) {
    int nt = (int)T.size();
    StageAResult res; res.bestEdge.assign(nt, HyperEdge{}); res.childCount.assign(nt, 0);
    for (int i = 0; i < nt; ++i) for (int j = i + 1; j < nt; ++j) {
        u64 q = (T[j] + T[i] / 2) / T[i];
        if (q < 1 || q > 32768 || (u128)q * T[i] > LIMIT) continue;
        i128 diff = (i128)T[j] - (i128)q * T[i];
        u64 rAbs = (diff >= 0) ? (u64)diff : (u64)(-diff);
        if (rAbs <= std::min(T[j] / 8, 1ULL << 28)) {
            int idx[2] = {j, i}, c[2] = {1, -1};
            orientAndEval(T, 2, idx, c, (q > 1) ? 1 : -1, q, (i64)diff, res.bestEdge);
        }
    }
    struct PV { u64 val; uint8_t i, j; int8_t sgn; };
    std::vector<PV> S2; S2.reserve(nt * nt);
    for (int i = 0; i < nt; ++i) for (int j = i + 1; j < nt; ++j) {
        S2.push_back({T[j] - T[i], (uint8_t)i, (uint8_t)j, -1});
        if ((u128)T[j] + T[i] <= (u128)2 * LIMIT) S2.push_back({T[j] + T[i], (uint8_t)i, (uint8_t)j, +1});
    }
    std::sort(S2.begin(), S2.end(), [](const PV &a, const PV &b) { return a.val < b.val; });

    const u64 THR3 = 1ULL << 28, THR4 = 1ULL << 27;
    for (int k = 0; k < nt; ++k) {
        u64 lo = (T[k] > THR3) ? (T[k] - THR3) : 0, hi = T[k] + THR3;
        auto it = std::lower_bound(S2.begin(), S2.end(), lo, [](const PV &p, u64 v) { return p.val < v; });
        for (; it != S2.end() && it->val <= hi; ++it) if (k != it->i && k != it->j) {
            int idx[3] = {k, it->j, it->i}, c[3] = {1, -1, -it->sgn};
            orientAndEval(T, 3, idx, c, -1, 1, (i64)((i128)T[k] - (i128)it->val), res.bestEdge);
        }
    }
    for (size_t p = 0; p < S2.size(); ++p) {
        for (size_t q = p + 1; q < S2.size() && S2[q].val - S2[p].val <= THR4; ++q) {
            const auto &A = S2[q], &B = S2[p];
            if (A.i == B.i || A.i == B.j || A.j == B.i || A.j == B.j) continue;
            u64 diff = A.val - B.val;
            int idx4[4] = {A.j, A.i, B.j, B.i}, c4[4] = {1, A.sgn, -1, -B.sgn};
            orientAndEval(T, 4, idx4, c4, -1, 1, (i64)diff, res.bestEdge);
            if (diff > 65535) {
                auto it = std::lower_bound(T.begin(), T.end(), diff);
                for (int d = -1; d <= 0; ++d) {
                    int m = (int)(it - T.begin()) + d;
                    if (m < 0 || m >= nt || m == A.i || m == A.j || m == B.i || m == B.j) continue;
                    i64 r5 = (i64)diff - (i64)T[m];
                    if (std::llabs(r5) <= 65535) {
                        int hi4 = std::max({(int)A.i, (int)A.j, (int)B.i, (int)B.j, m});
                        if (hi4 == m) continue;
                        int allI[5] = {A.j, A.i, B.j, B.i, m}, allC[5] = {1, A.sgn, -1, -B.sgn, -1}, hiP = -1;
                        for (int z = 0; z < 5; ++z) if (allI[z] == hi4) hiP = z;
                        HyperEdge e; e.hi = hi4; e.ndep = 0; e.qIdx = -1; e.q = 1; int hs = allC[hiP];
                        for (int z = 0; z < 5; ++z) if (z != hiP) { e.deps[e.ndep] = allI[z]; e.sgn[e.ndep++] = -hs * allC[z]; }
                        e.resid = (hs > 0) ? r5 : -r5; e.estCost = 4 + (r5 != 0); e.saving = 2;
                        if (res.bestEdge[hi4].hi < 0 || e.estCost < res.bestEdge[hi4].estCost) res.bestEdge[hi4] = e;
                    }
                }
            }
        }
    }
    for (int m = 0; m < nt; ++m) if (T[m] && T[m] < (1ULL << 32)) {
        for (const auto &e2 : S2) if (e2.i != m && e2.j != m) {
            u64 q = (e2.val + T[m] / 2) / T[m];
            if (q < 2 || q > 16384 || (u128)q * T[m] > LIMIT) continue;
            i128 diff = (i128)e2.val - (i128)q * T[m];
            u64 rAbs = (diff >= 0) ? (u64)diff : (u64)(-diff);
            if (rAbs <= (1ULL << 27)) {
                int idx[3] = {e2.j, e2.i, m}, c[3] = {1, e2.sgn, -1};
                orientAndEval(T, 3, idx, c, 2, q, (i64)diff, res.bestEdge);
                auto it = std::lower_bound(T.begin(), T.end(), rAbs);
                for (int d = -1; d <= 0; ++d) {
                    int w = (int)(it - T.begin()) + d;
                    if (w < 0 || w >= nt || w == e2.i || w == e2.j || w == m) continue;
                    int sW = (diff > 0) ? -1 : +1;
                    i64 rSm = (i64)diff + sW * (i64)T[w];
                    if (std::llabs(rSm) <= (1LL << 19)) {
                        int idx4[4] = {e2.j, e2.i, m, w}, c4[4] = {1, e2.sgn, -1, sW};
                        orientAndEval(T, 4, idx4, c4, 2, q, rSm, res.bestEdge);
                    }
                }
            }
        }
    }
    std::unordered_map<u64, double> sgMap;
    std::vector<std::vector<int>> children(nt);
    for (int t = 0; t < nt; ++t) {
        auto &e = res.bestEdge[t];
        if (strictOnly && e.hi >= 0 && e.saving < 3 && std::llabs(e.resid) > 65535) e.hi = -1;
        if (e.hi < 0) continue;
        res.nHyper++;
        bool strongPin = (std::llabs(e.resid) <= (1LL << 20));
        if (strongPin) for (int k = 0; k < e.ndep; ++k) { res.childCount[e.deps[k]]++; children[e.deps[k]].push_back(t); }
        if (e.qIdx >= 0 && e.q > 1) sgMap[e.q] += (strongPin ? 5.0 : 2.5);
        u64 rAbs = (u64)std::llabs(e.resid);
        if (rAbs >= 2 && rAbs <= (1ULL << 28)) sgMap[rAbs] += (rAbs <= 65535 ? 4.5 : 1.5);
    }
    for (auto &kv : sgMap) res.subGoals.push_back({kv.first, kv.second});
    std::sort(res.subGoals.begin(), res.subGoals.end(), [](const SubGoal &a, const SubGoal &b) { return a.weight > b.weight; });
    return res;
}

struct RegState {
    u64 R[NR] = {}, bigThresh = 1ULL << 31;
    bool pinned[NR] = {}, isTgt[NR] = {};
    double util[NR] = {}; int born[NR] = {}, nPinned = 0, remTargets = 0;
    std::vector<u64> T; std::vector<bool> done; std::vector<int> targetReg, childRem;
    std::vector<HyperEdge> edges; std::vector<Instr> prog;

    void init(const std::vector<u64> &starts, const std::vector<u64> &targets, const StageAResult &sa) {
        std::memset(R, 0, sizeof(R)); std::memset(pinned, 0, sizeof(pinned)); std::memset(isTgt, 0, sizeof(isTgt));
        std::memset(util, 0, sizeof(util)); std::memset(born, 0, sizeof(born)); nPinned = 0;
        T = targets; u64 maxT = T.empty() ? 1 : T.back();
        bigThresh = (maxT >= (1ULL << 32)) ? (1ULL << 31) : std::max(1ULL << 14, maxT >> 8);
        int nt = (int)T.size(); done.assign(nt, false); targetReg.assign(nt, -1);
        childRem = sa.childCount; edges = sa.bestEdge; remTargets = nt; prog.clear(); prog.reserve(256);
        for (int i = 0; i < (int)starts.size() && i < NR; ++i) { R[i] = starts[i]; util[i] = 3.0; onValueReady(i, starts[i]); }
    }
    inline int findReg(u64 val) const { for (int r = 0; r < NR; ++r) if (R[r] == val) return r; return -1; }
    inline int countLive() const { int c = 0; for (int r = 0; r < NR; ++r) if (R[r]) ++c; return c; }
    void onValueReady(int dst, u64 val) {
        auto it = std::lower_bound(T.begin(), T.end(), val);
        if (it == T.end() || *it != val) return;
        int tid = (int)(it - T.begin()); targetReg[tid] = dst; isTgt[dst] = true;
        if (!done[tid]) {
            done[tid] = true; remTargets--;
            if (childRem[tid] > 0 && !pinned[dst] && nPinned < MAX_PINS) { pinned[dst] = true; nPinned++; }
            if (edges[tid].hi == tid) for (int k = 0; k < edges[tid].ndep; ++k) {
                int dep = edges[tid].deps[k];
                if (childRem[dep] > 0 && --childRem[dep] == 0) {
                    int dr = targetReg[dep];
                    if (dr >= 0 && pinned[dr]) { pinned[dr] = false; nPinned--; util[dr] = std::max(util[dr], 4.5); }
                }
            }
        }
        if (val >= bigThresh) util[dst] = std::max(util[dst], 5.5);
    }
    int allocSlot(u64 avoidMask, u64 newVal = 0) {
        for (int r = 0; r < NR; ++r) if (!R[r] && !((avoidMask >> r) & 1ULL)) return r;
        for (int r = 0; r < NR; ++r) if (!pinned[r] && !((avoidMask >> r) & 1ULL))
            for (int r2 = 0; r2 < NR; ++r2) if (r2 != r && R[r2] == R[r]) return r;

        int nD1 = 0, nD2 = 0, nBigU = 0;
        int oldestBig = -1, oldestBigBorn = 1e9;
        for (int r = 0; r < NR; ++r) {
            if (!R[r]) continue;
            if (R[r] <= 65535) nD1++;
            else if (R[r] < bigThresh) nD2++;
            else if (!pinned[r]) {
                nBigU++;
                if (!((avoidMask >> r) & 1ULL) && born[r] < oldestBigBorn) { oldestBigBorn = born[r]; oldestBig = r; }
            }
        }
        // True Rolling Big-Anchor Ring Buffer: never let >=bigThresh values starve D_1 / D_2!
        if (oldestBig >= 0 && (nBigU >= 10 || (newVal >= bigThresh && nBigU >= 8))) return oldestBig;

        int bigR[NR], nBig = 0;
        for (int r = 0; r < NR; ++r) if (R[r] >= bigThresh && isTgt[r]) bigR[nBig++] = r;
        std::sort(bigR, bigR + nBig, [&](int a, int b) { return born[a] > born[b]; });
        u64 prot = 0; for (int k = 0; k < std::min(nBig, 8); ++k) prot |= (1ULL << bigR[k]);

        int best = -1, curStep = (int)prog.size(); double bestSc = 1e30;
        for (int r = 0; r < NR; ++r) {
            if (pinned[r] || ((avoidMask >> r) & 1ULL)) continue;
            double sc = util[r];
            if (R[r] == 1) sc += 100.0;
            else if (R[r] <= 65535) sc += (nD1 <= 16 ? 18.0 : 8.0);
            else if (R[r] < bigThresh) sc += (nD2 <= 10 ? 14.0 : 5.0);
            else sc += (((prot >> r) & 1ULL) ? 12.0 : 1.0);
            sc -= std::min(3.0, 0.015 * (curStep - born[r]));
            if (sc < bestSc) { bestSc = sc; best = r; }
        }
        if (best >= 0) return best;
        for (int r = 0; r < NR; ++r) if (!((avoidMask >> r) & 1ULL)) { if (pinned[r]) { pinned[r] = false; nPinned--; } return r; }
        return 0;
    }
    bool emit(char op, int ra, int rb, int dst, double newUtil = 1.5) {
        if (ra < 0 || ra >= NR || rb < 0 || rb >= NR || dst < 0 || dst >= NR) return false;
        u64 out = 0; if (!applyOp(op, R[ra], R[rb], out)) return false;
        if (R[dst] && isTgt[dst]) {
            auto it = std::lower_bound(T.begin(), T.end(), R[dst]);
            if (it != T.end() && *it == R[dst]) {
                int tid = (int)(it - T.begin());
                if (targetReg[tid] == dst) {
                    targetReg[tid] = -1;
                    for (int r = 0; r < NR; ++r) if (r != dst && R[r] == R[dst]) { targetReg[tid] = r; break; }
                }
            }
        }
        if (pinned[dst]) { pinned[dst] = false; nPinned--; }
        R[dst] = out; isTgt[dst] = false; util[dst] = newUtil; born[dst] = (int)prog.size() + 1;
        util[ra] = std::min(util[ra] + 0.35, 12.0); util[rb] = std::min(util[rb] + 0.35, 12.0);
        prog.push_back({op, (uint8_t)ra, (uint8_t)rb, (uint8_t)dst});
        onValueReady(dst, out); return true;
    }
};

struct V1Entry { u64 val; char op; uint8_t ra, rb; };
struct SearchCtx {
    FlatMap mapU, mapV1, mapV2;
    std::vector<V1Entry> V1; std::vector<std::pair<u64, int>> V1S; std::vector<int> V1Small;
    int Uregs[NR], nU = 0, Bregs[16], nB = 0; u64 Uvals[NR], Bvals[16];
    struct B2Entry { u128 val; uint8_t b1, b2; char op; };
    std::vector<B2Entry> B2;

    SearchCtx() {
        mapU.init(256, 128); mapV1.init(1 << 14, 1 << 13); mapV2.init(1 << 19, 280000);
        V1.reserve(4800); V1S.reserve(4800); V1Small.reserve(2400); B2.reserve(256);
    }
    void build(const RegState &S) {
        mapU.clear(); mapV1.clear(); mapV2.clear(); V1.clear(); V1S.clear(); V1Small.clear(); B2.clear();
        nU = 0;
        for (int r = 0; r < NR; ++r) if (S.R[r] && mapU.put(S.R[r], (uint32_t)r)) { Uregs[nU] = r; Uvals[nU] = S.R[r]; nU++; }
        auto addV1 = [&](u64 val, char op, int ra, int rb) {
            if (!val || mapU.get(val) >= 0 || V1.size() >= 8190) return;
            int idx = (int)V1.size();
            if (mapV1.put(val, (uint32_t)idx)) {
                V1.push_back({val, op, (uint8_t)ra, (uint8_t)rb});
                if (val >= 2 && val <= (1ULL << 18)) V1Small.push_back(idx);
            }
        };
        for (int i = 0; i < nU; ++i) for (int j = i; j < nU; ++j) { u64 o; if (applyOp('*', Uvals[i], Uvals[j], o)) addV1(o, '*', Uregs[i], Uregs[j]); }
        for (int i = 0; i < nU; ++i) for (int j = 0; j < nU; ++j) { u64 o; if (applyOp('/', Uvals[i], Uvals[j], o)) addV1(o, '/', Uregs[i], Uregs[j]); }
        for (int i = 0; i < nU; ++i) for (int j = i; j < nU; ++j) { u64 o; if (applyOp('+', Uvals[i], Uvals[j], o)) addV1(o, '+', Uregs[i], Uregs[j]); }
        for (int i = 0; i < nU; ++i) for (int j = 0; j < nU; ++j) if (i != j) { u64 o; if (applyOp('-', Uvals[i], Uvals[j], o)) addV1(o, '-', Uregs[i], Uregs[j]); }

        V1S.resize(V1.size());
        for (size_t i = 0; i < V1.size(); ++i) V1S[i] = {V1[i].val, (int)i};
        std::sort(V1S.begin(), V1S.end());

        for (size_t vi = 0; vi < V1.size() && mapV2.count < mapV2.capLimit; ++vi) {
            u64 v1 = V1[vi].val;
            for (int j = 0; j < nU; ++j) {
                u64 u = Uvals[j]; uint32_t bm = (uint32_t)vi | ((uint32_t)Uregs[j] << 13);
                u128 sm = (u128)v1 + u;
                if (sm <= LIMIT && mapU.get((u64)sm) < 0 && mapV1.get((u64)sm) < 0) mapV2.put((u64)sm, bm);
                if (v1 > u) { u64 d = v1 - u; if (mapU.get(d) < 0 && mapV1.get(d) < 0) mapV2.put(d, bm | (1u << 19)); }
                else if (u > v1) { u64 d = u - v1; if (mapU.get(d) < 0 && mapV1.get(d) < 0) mapV2.put(d, bm | (2u << 19)); }
            }
        }
        std::vector<int> bc;
        for (int k = 0; k < nU; ++k) if (Uvals[k] >= S.bigThresh) bc.push_back(Uregs[k]);
        std::sort(bc.begin(), bc.end(), [&](int a, int b) {
            if (S.isTgt[a] != S.isTgt[b]) return S.isTgt[a] > S.isTgt[b];
            return S.born[a] > S.born[b];
        });
        nB = std::min((int)bc.size(), 16);
        for (int k = 0; k < nB; ++k) { Bregs[k] = bc[k]; Bvals[k] = S.R[bc[k]]; }
        for (int i = 0; i < nB; ++i) for (int j = i + 1; j < nB; ++j) {
            u128 sm = (u128)Bvals[i] + Bvals[j];
            if (sm <= (u128)2 * LIMIT) B2.push_back({sm, (uint8_t)Bregs[i], (uint8_t)Bregs[j], '+'});
            if (Bvals[i] > Bvals[j]) B2.push_back({Bvals[i] - Bvals[j], (uint8_t)Bregs[i], (uint8_t)Bregs[j], '-'});
            else if (Bvals[j] > Bvals[i]) B2.push_back({Bvals[j] - Bvals[i], (uint8_t)Bregs[j], (uint8_t)Bregs[i], '-'});
        }
    }
    bool findMulDiv2(u64 X, int &v1i, int &ur, char &op, bool &vf) const {
        for (int j = 0; j < nU; ++j) {
            u64 u = Uvals[j];
            if (u > 1 && X % u == 0) { int vi = mapV1.get(X / u); if (vi >= 0) { v1i = vi; ur = Uregs[j]; op = '*'; vf = true; return true; } }
            if (u > 1 && (u128)X * u <= LIMIT) { int vi = mapV1.get(X * u); if (vi >= 0) { v1i = vi; ur = Uregs[j]; op = '/'; vf = true; return true; } }
            if (u > X && X && u % X == 0) { int vi = mapV1.get(u / X); if (vi >= 0) { v1i = vi; ur = Uregs[j]; op = '/'; vf = false; return true; } }
        }
        return false;
    }
    bool findV1Pair(u64 D, int &va, int &vb, char &op) const {
        int n = (int)V1S.size(); if (n < 2) return false;
        if (D <= 2ULL * V1S.back().first) {
            auto it = std::lower_bound(V1S.begin(), V1S.end(), std::make_pair(D, 0));
            int hi = std::min(n - 1, (int)(it - V1S.begin()) - 1), lo = 0;
            while (lo <= hi) {
                u128 s = (u128)V1S[lo].first + V1S[hi].first;
                if (s == D) { va = V1S[lo].second; vb = V1S[hi].second; op = '+'; return true; }
                if (s < D) ++lo; else --hi;
            }
        }
        if (V1S[0].first + D <= V1S.back().first) {
            auto it = std::lower_bound(V1S.begin(), V1S.end(), std::make_pair(V1S[0].first + D, 0));
            int hi = (int)(it - V1S.begin()), lo = 0;
            while (hi < n) {
                if (lo == hi) { ++hi; continue; }
                u64 d = V1S[hi].first - V1S[lo].first;
                if (d == D) { va = V1S[hi].second; vb = V1S[lo].second; op = '-'; return true; }
                if (d < D) ++hi; else ++lo;
            }
        }
        return false;
    }
    inline int fastCost(u64 X) const {
        if (!X || X > LIMIT) return 99;
        if (mapU.get(X) >= 0) return 0;
        if (mapV1.get(X) >= 0) return 1;
        if (mapV2.get(X) >= 0) return 2;
        return 99;
    }
};

struct Step { char op; int a, b; };
struct Plan {
    int tid = -1, cost = 99, ch = -1, nSteps = 0; Step steps[9]; double score = -1e18;
    int addStep(char op, int a, int b) { int id = nSteps++; steps[id] = {op, a, b}; return -(id + 1); }
};

static int appendSynth(const SearchCtx &C, Plan &pl, u64 X, int maxOps, bool allowMD = true, bool allowPair = false) {
    if (!X || X > LIMIT) return -999;
    int r = C.mapU.get(X); if (r >= 0) return r;
    if (maxOps <= 0) return -999;
    int vi = C.mapV1.get(X);
    if (vi >= 0) return pl.addStep(C.V1[vi].op, C.V1[vi].ra, C.V1[vi].rb);
    if (maxOps <= 1) return -999;
    int meta = C.mapV2.get(X);
    if (meta >= 0) {
        const auto &e = C.V1[meta & 0x1FFF]; int ur = (meta >> 13) & 0x3F, mode = (meta >> 19) & 0x3;
        int r1 = pl.addStep(e.op, e.ra, e.rb);
        return (mode == 0) ? pl.addStep('+', r1, ur) : (mode == 1 ? pl.addStep('-', r1, ur) : pl.addStep('-', ur, r1));
    }
    if (allowMD) {
        int v1i, ur; char mop; bool vf;
        if (C.findMulDiv2(X, v1i, ur, mop, vf)) {
            const auto &e = C.V1[v1i]; int r1 = pl.addStep(e.op, e.ra, e.rb);
            return vf ? pl.addStep(mop, r1, ur) : pl.addStep(mop, ur, r1);
        }
    }
    if (allowPair && maxOps >= 3) {
        int va, vb; char pop;
        if (C.findV1Pair(X, va, vb, pop)) {
            int r1 = pl.addStep(C.V1[va].op, C.V1[va].ra, C.V1[va].rb);
            int r2 = pl.addStep(C.V1[vb].op, C.V1[vb].ra, C.V1[vb].rb);
            return pl.addStep(pop, r1, r2);
        }
    }
    return -999;
}

static bool dryRunPlan(const RegState &S, const Plan &pl, u64 expectVal, u64 *outVals = nullptr) {
    if (pl.nSteps <= 0 || pl.nSteps > 9) return false;
    u64 vals[9];
    for (int k = 0; k < pl.nSteps; ++k) {
        const auto &st = pl.steps[k];
        u64 va = (st.a >= 0) ? S.R[st.a] : vals[-st.a - 1], vb = (st.b >= 0) ? S.R[st.b] : vals[-st.b - 1];
        if (!applyOp(st.op, va, vb, vals[k])) return false;
        if (outVals) outVals[k] = vals[k];
    }
    return vals[pl.nSteps - 1] == expectVal;
}

static bool emitPlan(RegState &S, const Plan &pl, u64 expectVal, bool keepLastBig = false) {
    if (!dryRunPlan(S, pl, expectVal)) return false;
    int lastReg[NR], lastSt[9]; std::fill(lastReg, lastReg + NR, -1); std::fill(lastSt, lastSt + 9, -1);
    for (int k = 0; k < pl.nSteps; ++k) {
        if (pl.steps[k].a >= 0) lastReg[pl.steps[k].a] = k; else lastSt[-pl.steps[k].a - 1] = k;
        if (pl.steps[k].b >= 0) lastReg[pl.steps[k].b] = k; else lastSt[-pl.steps[k].b - 1] = k;
    }
    int stepReg[9];
    for (int k = 0; k < pl.nSteps; ++k) {
        const auto &st = pl.steps[k];
        int ra = (st.a >= 0) ? st.a : stepReg[-st.a - 1], rb = (st.b >= 0) ? st.b : stepReg[-st.b - 1];
        u64 out = 0; if (!applyOp(st.op, S.R[ra], S.R[rb], out)) return false;
        int ex = S.findReg(out);
        if (ex >= 0 && k < pl.nSteps - 1) { stepReg[k] = ex; continue; }
        u64 avoid = 0;
        for (int r = 0; r < NR; ++r) if (lastReg[r] > k) avoid |= (1ULL << r);
        for (int j = 0; j < k; ++j) if (lastSt[j] > k) avoid |= (1ULL << stepReg[j]);
        int dst = -1;
        for (int j = 0; j < k; ++j) if (lastSt[j] == k) {
            int c = stepReg[j];
            if (!S.pinned[c] && !S.isTgt[c] && !((avoid >> c) & 1ULL)) { dst = c; break; }
        }
        if (dst < 0) dst = S.allocSlot(avoid, out);
        double nu = (k == pl.nSteps - 1) ? (keepLastBig ? 7.0 : 4.0) : 1.0;
        if (!S.emit(st.op, ra, rb, dst, nu)) return false;
        stepReg[k] = dst;
    }
    return true;
}

static void runStageB(RegState &S, const StageAResult &sa, int d1Budget, int d2Budget,
                      double temp, std::mt19937_64 &rng) {
    if (S.findReg(1) < 0 && S.R[0]) S.emit('/', 0, 0, S.allocSlot(0), 8.0);
    std::unordered_map<u64, double> sgW;
    for (const auto &g : sa.subGoals) sgW[g.val] = g.weight;

    for (int step = 0; step < d1Budget && S.remTargets > 0 && S.countLive() < 26; ++step) {
        int nL = 0, lR[NR], bHist[17] = {}; u64 lV[NR];
        std::unordered_set<u64> liveSet; liveSet.reserve(128);
        for (int r = 0; r < NR; ++r) if (S.R[r]) {
            lR[nL] = r; lV[nL] = S.R[r]; liveSet.insert(lV[nL]);
            int b = bitLen(lV[nL]); if (b <= 16) bHist[b]++; nL++;
        }
        struct C1 { u64 val; char op; int ra, rb; double sc; };
        std::vector<C1> cands; std::unordered_set<u64> seen = liveSet;
        auto tryC = [&](char op, int i, int j) {
            u64 v; if (!applyOp(op, lV[i], lV[j], v) || !seen.insert(v).second) return;
            auto tit = std::lower_bound(S.T.begin(), S.T.end(), v);
            if (tit != S.T.end() && *tit == v && !S.done[tit - S.T.begin()]) { cands.push_back({v, op, lR[i], lR[j], 1e6 + (double)v}); return; }
            if (v < 2 || v > 65535) return;
            double sc = 0.0;
            if (auto it = sgW.find(v); it != sgW.end()) sc += 15.0 * it->second;
            for (const auto &g : sa.subGoals) if (g.val <= 65535 && !liveSet.count(g.val)) {
                if ((g.val > v && liveSet.count(g.val - v)) || (v > g.val && liveSet.count(v - g.val)) ||
                    (g.val % v == 0 && liveSet.count(g.val / v))) sc += 6.0 * g.weight;
                else if (g.val > v) { u64 rm = std::min(g.val % v, v - g.val % v); sc += (rm == 0 ? 3.5 : (rm <= std::min(v / 8, 256ULL) ? 2.0 : 0.0)) * g.weight; }
            }
            u64 rThr = std::min(v / 16, 1024ULL);
            for (size_t t = 0; t < S.T.size(); ++t) if (!S.done[t] && S.T[t] > v) {
                u64 rm = std::min(S.T[t] % v, v - S.T[t] % v);
                if (rm == 0) sc += 6.0; else if (liveSet.count(rm)) sc += 5.0; else if (rm <= rThr) sc += 2.5;
            }
            int b = bitLen(v);
            if (b >= 5 && b <= 15) sc += 3.0 / (1.0 + bHist[b]);
            if (b >= 10 && b <= 15 && step >= 3) sc += 2.5;
            cands.push_back({v, op, lR[i], lR[j], sc + (op == '*' ? 0.4 : 0.0)});
        };
        for (int i = 0; i < nL; ++i) {
            for (int j = i; j < nL; ++j) { tryC('+', i, j); tryC('*', i, j); }
            for (int j = 0; j < nL; ++j) if (i != j) { tryC('-', i, j); tryC('/', i, j); }
        }
        if (cands.empty()) break;
        std::sort(cands.begin(), cands.end(), [](const C1 &a, const C1 &b) { return a.sc > b.sc; });
        int pick = 0;
        if (temp > 1e-6 && cands.size() > 1 && cands[0].sc < 1e5) {
            int topK = std::min((int)cands.size(), 3); double w[3], tot = 0;
            for (int k = 0; k < topK; ++k) { w[k] = std::exp((cands[k].sc - cands[0].sc) / std::max(0.5, temp * 4.0)); tot += w[k]; }
            double u = std::uniform_real_distribution<double>(0.0, tot)(rng);
            for (int k = 0; k < topK; ++k) if ((u -= w[k]) <= 0) { pick = k; break; }
        }
        S.emit(cands[pick].op, cands[pick].ra, cands[pick].rb, S.allocSlot(0), 3.2);
    }

    u64 maxT = S.T.empty() ? 1 : S.T.back();
    u64 loD2 = (maxT >= (1ULL << 30)) ? (1ULL << 18) : std::max(1ULL << 10, maxT >> 11);
    u64 hiD2 = std::min(1ULL << 29, maxT), resThr = std::min(1ULL << 27, std::max(1ULL << 16, maxT >> 12));
    for (int step = 0; step < d2Budget && S.remTargets > 0 && S.countLive() < 38; ++step) {
        int nL = 0, lR[NR], d2Hist[32] = {}; u64 lV[NR];
        std::unordered_set<u64> kD1, kSet, seenM; kD1.insert(1); kSet.insert(1);
        for (int r = 0; r < NR; ++r) if (S.R[r]) {
            lR[nL] = r; lV[nL] = S.R[r]; seenM.insert(lV[nL]);
            int b = bitLen(lV[nL]); if (b < 32) d2Hist[b]++;
            if (lV[nL] <= 65535) { kD1.insert(lV[nL]); kSet.insert(lV[nL]); }
            nL++;
        }
        for (int i = 0; i < nL; ++i) if (lV[i] <= 65535) for (int j = i; j < nL; ++j) if (lV[j] <= 65535) {
            kSet.insert(lV[i] + lV[j]);
            if (lV[i] != lV[j]) kSet.insert(lV[i] > lV[j] ? lV[i] - lV[j] : lV[j] - lV[i]);
            u64 p; if (applyOp('*', lV[i], lV[j], p) && p <= 65535) kSet.insert(p);
        }
        struct HC { u64 M; int ra, rb, rw; char wop; double sc; };
        std::vector<HC> hubs;
        auto evalH = [&](u64 M, int ra, int rb, int rw, char wop) {
            if (M < loD2 || M > hiD2 || !seenM.insert(M).second) return;
            auto tit = std::lower_bound(S.T.begin(), S.T.end(), M);
            if (tit != S.T.end() && *tit == M && !S.done[tit - S.T.begin()]) { hubs.push_back({M, ra, rb, rw, wop, 1e6}); return; }
            double sc = 0.0; u64 rems[64]; int nRem = 0;
            for (size_t t = 0; t < S.T.size(); ++t) if (!S.done[t] && S.T[t] >= M) {
                u64 k = (S.T[t] + M / 2) / M; if (!k || (u128)k * M > LIMIT) continue;
                u64 rA = (S.T[t] >= (u128)k * M) ? (S.T[t] - k * M) : (k * M - S.T[t]);
                if (kD1.count(k)) { sc += (rA == 0 ? 18.0 : (rA <= 65535 ? 10.0 : (rA <= resThr ? 6.0 : 2.0))); if (nRem < 64) rems[nRem++] = rA; }
                else if (kSet.count(k) && rA <= resThr) { sc += (rA <= 65535 ? 6.5 : 3.5); if (nRem < 64) rems[nRem++] = rA; }
                else if (k <= 65535 && rA <= resThr) { sc += 1.2 * (1.0 - log2Fast(rA + 1) / 29.0); if (nRem < 64) rems[nRem++] = rA; }
            }
            std::sort(rems, rems + nRem);
            for (int a = 1; a < nRem; ++a) if (rems[a] - rems[a - 1] <= 65535) sc += 3.0;
            int b = bitLen(M); if (b >= 18 && b <= 29) sc += 2.5 / (1.0 + d2Hist[b]);
            if (rw >= 0) sc *= 0.65;
            if (sc > 0.4) hubs.push_back({M, ra, rb, rw, wop, sc});
        };
        std::vector<std::tuple<u64, int, int>> prods;
        for (int i = 0; i < nL; ++i) for (int j = i; j < nL; ++j) {
            u64 p; if (applyOp('*', lV[i], lV[j], p) && p >= loD2 && p <= hiD2) { evalH(p, lR[i], lR[j], -1, 0); prods.push_back({p, lR[i], lR[j]}); }
        }
        for (int idx = 0; idx < std::min((int)prods.size(), 16); ++idx) {
            auto [p, ra, rb] = prods[idx];
            for (int wi = 0; wi < nL; ++wi) if (lV[wi] <= 65535) {
                u64 m1, m2;
                if (applyOp('+', p, lV[wi], m1)) evalH(m1, ra, rb, lR[wi], '+');
                if (applyOp('-', p, lV[wi], m2)) evalH(m2, ra, rb, lR[wi], '-');
            }
        }
        if (hubs.empty()) break;
        std::sort(hubs.begin(), hubs.end(), [](const HC &a, const HC &b) { return a.sc > b.sc; });
        int pick = (temp > 1e-6 && hubs.size() > 1 && hubs[0].sc < 1e5) ? (int)(rng() % std::min((int)hubs.size(), 3)) : 0;
        const auto &h = hubs[pick];
        if (h.rw < 0) S.emit('*', h.ra, h.rb, S.allocSlot(0), 3.8);
        else { int tmp = S.allocSlot(1ULL << h.rw); if (S.emit('*', h.ra, h.rb, tmp, 1.0)) S.emit(h.wop, tmp, h.rw, tmp, 3.8); }
    }
}

static bool buildHyperPlan(const RegState &S, const SearchCtx &C, int tid, int maxCost, Plan &outPlan) {
    const auto &e = S.edges[tid]; if (e.hi != tid) return false;
    int depReg[4]; for (int k = 0; k < e.ndep; ++k) { depReg[k] = S.targetReg[e.deps[k]]; if (depReg[k] < 0) return false; }
    Plan pl; pl.tid = tid; pl.ch = 0;
    struct Term { u64 val; int ref; }; std::vector<Term> pos, neg;
    for (int k = 0; k < e.ndep; ++k) {
        int ref = depReg[k]; u64 val = S.T[e.deps[k]];
        if (k == e.qIdx && e.q > 1) {
            u64 prod = val * e.q; int ex = C.mapU.get(prod);
            if (ex >= 0) { ref = ex; val = prod; }
            else { int qR = appendSynth(C, pl, e.q, 2, true, false); if (qR == -999) return false; ref = pl.addStep('*', qR, depReg[k]); val = prod; }
        }
        (e.sgn[k] > 0 ? pos : neg).push_back({val, ref});
    }
    if (e.resid != 0) {
        u64 rAbs = (u64)std::llabs(e.resid);
        int maxR = std::max(0, maxCost - pl.nSteps - (e.ndep - 1));
        int rR = appendSynth(C, pl, rAbs, std::min(3, maxR), true, maxR >= 3);
        if (rR == -999) return false;
        (e.resid > 0 ? pos : neg).push_back({rAbs, rR});
    }
    if (pos.empty()) return false;
    std::sort(pos.begin(), pos.end(), [](const Term &a, const Term &b) { return a.val > b.val; });
    std::sort(neg.begin(), neg.end(), [](const Term &a, const Term &b) { return a.val > b.val; });
    u64 acc = pos[0].val; int accRef = pos[0].ref; pos.erase(pos.begin());
    while (!pos.empty() || !neg.empty()) {
        if (pl.nSteps >= maxCost) return false;
        bool did = false;
        if (!neg.empty() && (pos.empty() || (u128)acc + pos[0].val > LIMIT))
            for (size_t i = 0; i < neg.size(); ++i) if (neg[i].val < acc) { acc -= neg[i].val; accRef = pl.addStep('-', accRef, neg[i].ref); neg.erase(neg.begin() + i); did = true; break; }
        if (!did && !pos.empty())
            for (size_t i = 0; i < pos.size(); ++i) if ((u128)acc + pos[i].val <= LIMIT) { acc += pos[i].val; accRef = pl.addStep('+', accRef, pos[i].ref); pos.erase(pos.begin() + i); did = true; break; }
        if (!did && !neg.empty())
            for (size_t i = 0; i < neg.size(); ++i) if (neg[i].val < acc) { acc -= neg[i].val; accRef = pl.addStep('-', accRef, neg[i].ref); neg.erase(neg.begin() + i); did = true; break; }
        if (!did) return false;
    }
    if (acc != S.T[tid] || pl.nSteps > maxCost) return false;
    pl.cost = pl.nSteps; if (!dryRunPlan(S, pl, S.T[tid])) return false;
    outPlan = pl; return true;
}

static bool findBestTargetPlan(const RegState &S, const SearchCtx &C, Plan &best,
                               int orderMode, double jitter, std::mt19937_64 &rng) {
    best = Plan{}; best.cost = 99;
    int nt = (int)S.T.size();
    auto consider = [&](Plan &cand) {
        if (cand.nSteps <= 0 || cand.nSteps > 7) return;
        cand.cost = cand.nSteps; if (cand.cost > best.cost) return;
        u64 vals[9];
        if (!dryRunPlan(S, cand, S.T[cand.tid], vals)) return;
        // Count effective new instructions (skipping intermediates already in U)
        int effCost = 0;
        for (int k = 0; k < cand.nSteps; ++k) if (k == cand.nSteps - 1 || C.mapU.get(vals[k]) < 0) effCost++;
        cand.cost = effCost;
        if (cand.cost > best.cost) return;
        double tie = (S.childRem[cand.tid] > 0 ? 4.0 : 0.0) + (cand.ch == 0 ? 3.5 : 0.0);
        if (S.edges[cand.tid].hi == cand.tid)
            for (int k = 0; k < S.edges[cand.tid].ndep; ++k) if (S.childRem[S.edges[cand.tid].deps[k]] == 1) tie += 2.5;
        // Intermediate reuse bonus across other unfinished targets!
        for (int k = 0; k < cand.nSteps - 1; ++k) {
            u64 mv = vals[k];
            if (mv < 3) continue;
            for (int t2 = 0; t2 < nt; ++t2) if (t2 != cand.tid && !S.done[t2]) {
                u64 T2 = S.T[t2];
                if (mv == T2) tie += 40.0; // accidental 2-for-1 target hit!!
                else if (mv <= 65535 && T2 % mv == 0) tie += 1.2;
                else if ((T2 > mv ? T2 - mv : mv - T2) <= 65535) tie += 2.0;
            }
        }
        double bt = log2Fast(S.T[cand.tid]) * 0.06;
        tie += (orderMode == 0) ? bt : (orderMode == 1 ? -bt : 0.0);
        if (jitter > 0) tie += std::uniform_real_distribution<double>(0.0, jitter)(rng);
        cand.score = -100.0 * cand.cost + tie;
        if (cand.cost < best.cost || (cand.cost == best.cost && cand.score > best.score)) best = cand;
    };

    for (int tid = 0; tid < nt; ++tid) {
        if (S.done[tid]) continue;
        u64 T = S.T[tid];
        Plan p0; if (buildHyperPlan(S, C, tid, std::min(6, best.cost), p0)) consider(p0);
        {
            Plan p1; p1.tid = tid; p1.ch = 1;
            if (appendSynth(C, p1, T, std::min(2, best.cost), true, false) != -999) consider(p1);
            if (best.cost >= 3) { Plan p1b; p1b.tid = tid; p1b.ch = 1; if (appendSynth(C, p1b, T, 3, false, true) != -999) consider(p1b); }
        }
        if (best.cost == 1) continue;

        // Ch2: L_add Big-Anchor B (1-anchor, u*v_b+-r on D=|T-b1|, and 2-anchor B2)
        int lim2 = std::min(4, best.cost);
        for (int bi = 0; bi < C.nB; ++bi) {
            u64 b1 = C.Bvals[bi]; int br = C.Bregs[bi];
            auto tryB1 = [&](u64 D, char fop, bool bf) {
                Plan p; p.tid = tid; p.ch = 2;
                int ref = appendSynth(C, p, D, lim2 - 1, true, false);
                if (ref != -999) { p.addStep(fop, bf ? br : ref, bf ? ref : br); consider(p); }
            };
            if (T > b1) tryB1(T - b1, '+', true);
            if (b1 > T) tryB1(b1 - T, '-', true);
            if ((u128)T + b1 <= LIMIT) tryB1(T + b1, '-', false);
        }
        // Fast O(nU log |V1|) Big-Anchor Quotient-Diff: T = b1 +- (u * v_b) +- r on top 3 closest b1 (3..6 ops!)
        if (C.nB > 0 && best.cost >= 3 && !C.V1S.empty()) {
            std::pair<u64, int> nearB[16];
            for (int bi = 0; bi < C.nB; ++bi) nearB[bi] = {(T > C.Bvals[bi] ? T - C.Bvals[bi] : C.Bvals[bi] - T), bi};
            int nChk = std::min(C.nB, 3); std::partial_sort(nearB, nearB + nChk, nearB + C.nB);
            for (int k = 0; k < nChk && best.cost >= 3; ++k) {
                int bi = nearB[k].second; u64 b1 = C.Bvals[bi]; int br = C.Bregs[bi];
                if (T == b1) continue;
                u64 D = (T > b1) ? (T - b1) : (b1 - T); char fop = (T > b1) ? '+' : '-';
                for (int ui = 0; ui < C.nU; ++ui) {
                    u64 u = C.Uvals[ui]; if (u < 2 || u >= D) continue;
                    auto it = std::lower_bound(C.V1S.begin(), C.V1S.end(), std::make_pair(D / u, 0));
                    int pos = (int)(it - C.V1S.begin());
                    for (int idx = std::max(0, pos - 1); idx < std::min((int)C.V1S.size(), pos + 2); ++idx) {
                        u64 M = C.V1S[idx].first; if ((u128)u * M > LIMIT) continue;
                        u64 um = u * M, r = (D >= um) ? (D - um) : (um - D);
                        int cr = r ? C.fastCost(r) : 0;
                        int tot = 3 + (r ? cr + 1 : 0);
                        if (tot <= std::min(6, best.cost)) {
                            int vi = C.V1S[idx].second;
                            Plan p; p.tid = tid; p.ch = 2;
                            int rM = p.addStep(C.V1[vi].op, C.V1[vi].ra, C.V1[vi].rb);
                            int rum = p.addStep('*', rM, C.Uregs[ui]);
                            // Compute b1 fop um first (stays close to T, <= LIMIT), then +- r!
                            u64 midVal = 0;
                            if (applyOp(fop, b1, um, midVal)) {
                                int rMid = p.addStep(fop, br, rum);
                                if (r) {
                                    int rR = appendSynth(C, p, r, cr, false, false);
                                    if (rR == -999) continue;
                                    p.addStep(T >= midVal ? '+' : '-', rMid, rR);
                                }
                                consider(p);
                            } else if (r) {
                                int rR = appendSynth(C, p, r, cr, false, false);
                                if (rR == -999) continue;
                                int rD = p.addStep(D >= um ? '+' : '-', rum, rR);
                                p.addStep(fop, br, rD);
                                consider(p);
                            }
                        }
                    }
                }
            }
        }
        if (best.cost >= 2) {
            int maxRem = std::min(2, best.cost - 2);
            for (const auto &bp : C.B2) {
                if (bp.val <= LIMIT) {
                    u64 bv = (u64)bp.val;
                    auto tryB2 = [&](u64 D, char fop, bool bvf) {
                        Plan p; p.tid = tid; p.ch = 2; int rD = appendSynth(C, p, D, maxRem, false, false);
                        if (rD != -999) { int rB = p.addStep(bp.op, bp.b1, bp.b2); p.addStep(fop, bvf ? rB : rD, bvf ? rD : rB); consider(p); }
                    };
                    if (T > bv) tryB2(T - bv, '+', true); else if (bv > T) tryB2(bv - T, '-', true);
                    if ((u128)T + bv <= LIMIT) tryB2(T + bv, '-', false);
                } else if (bp.op == '+' && bp.val > T && bp.val - T <= LIMIT) {
                    u64 D = (u64)(bp.val - T);
                    int fb = (S.R[bp.b1] > D) ? bp.b1 : ((S.R[bp.b2] > D) ? bp.b2 : -1), sb = (fb == bp.b1) ? bp.b2 : bp.b1;
                    if (fb >= 0) { Plan p; p.tid = tid; p.ch = 2; int rD = appendSynth(C, p, D, maxRem, false, false); if (rD != -999) { int r1 = p.addStep('-', fb, rD); p.addStep('+', r1, sb); consider(p); } }
                }
            }
        }
        for (int di = 0; di < C.nU; ++di) {
            u64 d = C.Uvals[di]; int dr = C.Uregs[di]; if (d < 2) continue;
            if ((u128)T * d <= LIMIT) {
                u64 X = T * d; Plan p; p.tid = tid; p.ch = 3;
                int ref = appendSynth(C, p, X, std::min(2, best.cost - 1), true, false);
                if (ref != -999) { p.addStep('/', ref, dr); consider(p); }
                if (best.cost >= 4 && !C.V1S.empty()) {
                    auto it = std::lower_bound(C.V1S.begin(), C.V1S.end(), std::make_pair(X, 0));
                    int pos = (int)(it - C.V1S.begin());
                    for (int k = std::max(0, pos - 2); k < std::min((int)C.V1S.size(), pos + 2); ++k) {
                        u64 v1 = C.V1S[k].first, diff = (X > v1) ? (X - v1) : (v1 - X); if (!diff) continue;
                        int vi2 = C.mapV1.get(diff);
                        if (vi2 >= 0) {
                            int vi1 = C.V1S[k].second; Plan px; px.tid = tid; px.ch = 3;
                            int r1 = px.addStep(C.V1[vi1].op, C.V1[vi1].ra, C.V1[vi1].rb), r2 = px.addStep(C.V1[vi2].op, C.V1[vi2].ra, C.V1[vi2].rb);
                            int rX = px.addStep(X > v1 ? '+' : '-', r1, r2); px.addStep('/', rX, dr); consider(px);
                        }
                    }
                }
            }
            if (d <= (1ULL << 20)) {
                u64 rem = T % d;
                if (rem == 0) { Plan p; p.tid = tid; p.ch = 3; int ref = appendSynth(C, p, T / d, std::min(2, best.cost - 1), true, false); if (ref != -999) { p.addStep('*', ref, dr); consider(p); } }
                else {
                    auto tryDR = [&](u64 rVal, char aop, u64 Q) {
                        if (!Q || (u128)Q * d > LIMIT) return;
                        int cr = C.fastCost(rVal), cq = C.fastCost(Q);
                        if (cr + cq + 2 <= std::min(5, best.cost)) {
                            Plan p; p.tid = tid; p.ch = 3;
                            int qR = appendSynth(C, p, Q, cq, false, false), rR = appendSynth(C, p, rVal, cr, false, false);
                            if (qR != -999 && rR != -999) { int qd = p.addStep('*', qR, dr); p.addStep(aop, qd, rR); consider(p); }
                        }
                    };
                    if (T > rem) tryDR(rem, '+', (T - rem) / d);
                    if ((u128)T + (d - rem) <= LIMIT) tryDR(d - rem, '-', (T + d - rem) / d);
                    if (best.cost >= 3) for (int ui = 0; ui < C.nU; ++ui) {
                        u64 u = C.Uvals[ui]; if (u <= d) continue;
                        if (u < T && (u % d) == rem) { u64 Q = (T - u) / d; int cq = C.fastCost(Q); if (cq + 2 <= std::min(4, best.cost)) { Plan p; p.tid = tid; p.ch = 3; int qR = appendSynth(C, p, Q, cq, false, false); if (qR != -999) { int qd = p.addStep('*', qR, dr); p.addStep('+', qd, C.Uregs[ui]); consider(p); } } }
                        if ((u128)T + u <= LIMIT && ((T + u) % d) == 0) { u64 Q = (T + u) / d; int cq = C.fastCost(Q); if (cq + 2 <= std::min(4, best.cost)) { Plan p; p.tid = tid; p.ch = 3; int qR = appendSynth(C, p, Q, cq, false, false); if (qR != -999) { int qd = p.addStep('*', qR, dr); p.addStep('-', qd, C.Uregs[ui]); consider(p); } } }
                    }
                }
            }
            if (d < T && !C.V1S.empty()) {
                auto it = std::lower_bound(C.V1S.begin(), C.V1S.end(), std::make_pair(T / d, 0));
                int pos = (int)(it - C.V1S.begin());
                for (int k = std::max(0, pos - 2); k < std::min((int)C.V1S.size(), pos + 2); ++k) {
                    u64 M = C.V1S[k].first; if ((u128)d * M > LIMIT) continue;
                    u64 dm = d * M, r = (T >= dm) ? (T - dm) : (dm - T);
                    int cr = r ? C.fastCost(r) : 0;
                    if (2 + (r ? cr + 1 : 0) <= std::min(5, best.cost)) {
                        int vi = C.V1S[k].second; Plan p; p.tid = tid; p.ch = 3;
                        int rM = p.addStep(C.V1[vi].op, C.V1[vi].ra, C.V1[vi].rb), rdm = p.addStep('*', rM, dr);
                        if (r) { int rR = appendSynth(C, p, r, cr, false, false); if (rR == -999) continue; p.addStep(T >= dm ? '+' : '-', rdm, rR); }
                        consider(p);
                    }
                }
            }
            if (d >= (1ULL << 12) && d < T) {
                u64 q0 = T / d;
                for (u64 q = q0; q <= q0 + 1; ++q) {
                    if (!q || (u128)q * d > LIMIT) continue;
                    int cq = C.fastCost(q); if (cq > 2) continue;
                    u64 qd = q * d, r = (T >= qd) ? (T - qd) : (qd - T);
                    int cr = r ? C.fastCost(r) : 0;
                    if (cq + 1 + (r ? cr + 1 : 0) <= std::min(6, best.cost)) {
                        Plan p; p.tid = tid; p.ch = 3; int qR = appendSynth(C, p, q, cq, false, false); if (qR == -999) continue;
                        int rqd = p.addStep('*', qR, dr);
                        if (r) { int rR = appendSynth(C, p, r, cr, false, false); if (rR == -999) continue; p.addStep(T >= qd ? '+' : '-', rqd, rR); }
                        consider(p);
                    }
                }
            }
        }
        if (best.cost >= 3) for (int vi : C.V1Small) {
            u64 d = C.V1[vi].val; if (T % d != 0) continue;
            u64 Q = T / d; int cq = C.fastCost(Q);
            if (cq + 2 <= std::min(4, best.cost)) {
                Plan p; p.tid = tid; p.ch = 3; int rd = p.addStep(C.V1[vi].op, C.V1[vi].ra, C.V1[vi].rb);
                int rq = appendSynth(C, p, Q, cq, false, false);
                if (rq != -999) { p.addStep('*', rd, rq); consider(p); }
            }
        }
    }
    if (best.cost <= 3) return true;

    // Tier 2B (only if best.cost >= 4):
    //   (a) 4-op V1 +- V1 on TOP 4 closest anchors b1 in B
    //   (b) Cross-Scale Bilinear MITM: T = v_a * v_b +- r (v_a, v_b in V1S, binary search T / v_a -> 3..6 ops!)
    for (int tid = 0; tid < nt && best.cost >= 4; ++tid) if (!S.done[tid]) {
        u64 T = S.T[tid];
        // (b) T = v_a * v_b +- r  (v_a <= sqrt(T), binary search T / v_a in V1S: O(|V1| log |V1|), covers ~2.8M products!)
        int nV1 = (int)C.V1S.size();
        for (int ia = 0; ia < nV1; ++ia) {
            u64 va = C.V1S[ia].first;
            if (va < 2) continue;
            if ((u128)va * va > (u128)T + (u128)T / 4 + 1024) break;
            u64 targetB = T / va;
            auto it = std::lower_bound(C.V1S.begin() + ia, C.V1S.end(), std::make_pair(targetB, 0));
            int pos = (int)(it - C.V1S.begin());
            for (int ib = std::max(ia, pos - 1); ib < std::min(nV1, pos + 2); ++ib) {
                u64 vb = C.V1S[ib].first;
                if ((u128)va * vb > LIMIT) continue;
                u64 prod = va * vb, r = (T >= prod) ? (T - prod) : (prod - T);
                int baseC = (ia == ib) ? 2 : 3; // va^2 takes 2 ops, va*vb takes 3 ops
                int cr = r ? C.fastCost(r) : 0;
                int tot = baseC + (r ? cr + 1 : 0);
                if (tot <= std::min(6, best.cost)) {
                    int via = C.V1S[ia].second, vib = C.V1S[ib].second;
                    Plan p; p.tid = tid; p.ch = 3;
                    int rA = p.addStep(C.V1[via].op, C.V1[via].ra, C.V1[via].rb);
                    int rB = (via == vib) ? rA : p.addStep(C.V1[vib].op, C.V1[vib].ra, C.V1[vib].rb);
                    int rP = p.addStep('*', rA, rB);
                    if (r) {
                        int rR = appendSynth(C, p, r, cr, false, false);
                        if (rR == -999) continue;
                        p.addStep(T >= prod ? '+' : '-', rP, rR);
                    }
                    consider(p);
                }
            }
        }
        // (a) 4-op b1 +- (v_a +- v_b) on top 4 closest anchors
        if (C.nB > 0 && best.cost >= 4) {
            std::pair<u64, int> nearB[16];
            for (int bi = 0; bi < C.nB; ++bi) nearB[bi] = {(T > C.Bvals[bi] ? T - C.Bvals[bi] : C.Bvals[bi] - T), bi};
            int nChk = std::min(C.nB, 4); std::partial_sort(nearB, nearB + nChk, nearB + C.nB);
            for (int k = 0; k < nChk && best.cost >= 4; ++k) {
                int bi = nearB[k].second; u64 b1 = C.Bvals[bi]; int br = C.Bregs[bi];
                auto tryP = [&](u64 D, char fop, bool bf) {
                    int va, vb; char pop; if (!C.findV1Pair(D, va, vb, pop)) return;
                    Plan p; p.tid = tid; p.ch = 2;
                    int r1 = p.addStep(C.V1[va].op, C.V1[va].ra, C.V1[va].rb), r2 = p.addStep(C.V1[vb].op, C.V1[vb].ra, C.V1[vb].rb);
                    int rD = p.addStep(pop, r1, r2); p.addStep(fop, bf ? br : rD, bf ? rD : br); consider(p);
                };
                if (T > b1) tryP(T - b1, '+', true);
                if (b1 > T) tryP(b1 - T, '-', true);
                if ((u128)T + b1 <= LIMIT) tryP(T + b1, '-', false);
            }
            // (c) Bilinear va*vb +- r on top 3 closest Big-Anchor diffs D = |T - b1| (when D < T/2 -> 4..6 ops!)
            for (int kb = 0; kb < std::min(nChk, 3) && best.cost >= 4; ++kb) {
                if (nearB[kb].first >= T / 2 || nearB[kb].first <= (1ULL << 16)) continue;
                int bi = nearB[kb].second; u64 b1 = C.Bvals[bi]; int br = C.Bregs[bi];
                u64 D = nearB[kb].first; char fop = (T > b1) ? '+' : '-';
                for (int ia = 0; ia < nV1 && best.cost >= 4; ++ia) {
                    u64 va = C.V1S[ia].first;
                    if (va < 2) continue;
                    if ((u128)va * va > (u128)D + (u128)D / 4 + 1024) break;
                    auto it = std::lower_bound(C.V1S.begin() + ia, C.V1S.end(), std::make_pair(D / va, 0));
                    int pos = (int)(it - C.V1S.begin());
                    for (int ib = std::max(ia, pos - 1); ib < std::min(nV1, pos + 2); ++ib) {
                        u64 vb = C.V1S[ib].first; if ((u128)va * vb > LIMIT) continue;
                        u64 prod = va * vb, r = (D >= prod) ? (D - prod) : (prod - D);
                        int baseC = (ia == ib) ? 3 : 4;
                        int cr = r ? C.fastCost(r) : 0;
                        if (baseC + (r ? cr + 1 : 0) <= std::min(6, best.cost)) {
                            int via = C.V1S[ia].second, vib = C.V1S[ib].second;
                            Plan p; p.tid = tid; p.ch = 2;
                            int rA = p.addStep(C.V1[via].op, C.V1[via].ra, C.V1[via].rb);
                            int rB = (via == vib) ? rA : p.addStep(C.V1[vib].op, C.V1[vib].ra, C.V1[vib].rb);
                            int rP = p.addStep('*', rA, rB);
                            u64 midVal = 0;
                            if (applyOp(fop, b1, prod, midVal)) {
                                int rMid = p.addStep(fop, br, rP);
                                if (r) { int rR = appendSynth(C, p, r, cr, false, false); if (rR == -999) continue; p.addStep(T >= midVal ? '+' : '-', rMid, rR); }
                                consider(p);
                            } else if (r) {
                                int rR = appendSynth(C, p, r, cr, false, false); if (rR == -999) continue;
                                int rD = p.addStep(D >= prod ? '+' : '-', rP, rR); p.addStep(fop, br, rD); consider(p);
                            }
                        }
                    }
                }
            }
        }
    }
    if (best.cost <= 4) return true;

    for (int tid = 0; tid < nt && best.cost >= 5; ++tid) if (!S.done[tid]) {
        u64 T = S.T[tid];
        for (int mi = 0; mi < C.nU && best.cost >= 5; ++mi) {
            u64 M = C.Uvals[mi]; if (M < (1ULL << 15) || M >= T) continue;
            u64 q0 = T / M;
            for (u64 q = q0; q <= q0 + 1 && best.cost >= 5; ++q) {
                if (!q || (u128)q * M > LIMIT) continue;
                int cq = C.fastCost(q); if (cq + 5 > best.cost || cq > 1) continue;
                u64 qm = q * M, r = (T >= qm) ? (T - qm) : (qm - T); int va, vb; char pop;
                if (r && C.findV1Pair(r, va, vb, pop)) {
                    Plan p; p.tid = tid; p.ch = 3; int qR = appendSynth(C, p, q, cq, false, false); if (qR == -999) continue;
                    int rqm = p.addStep('*', qR, C.Uregs[mi]), r1 = p.addStep(C.V1[va].op, C.V1[va].ra, C.V1[va].rb);
                    int r2 = p.addStep(C.V1[vb].op, C.V1[vb].ra, C.V1[vb].rb), rR = p.addStep(pop, r1, r2);
                    p.addStep(T >= qm ? '+' : '-', rqm, rR); consider(p);
                }
            }
        }
        if (C.nB > 0) {
            std::pair<u64, int> nearB[16];
            for (int bi = 0; bi < C.nB; ++bi) nearB[bi] = {(T > C.Bvals[bi] ? T - C.Bvals[bi] : C.Bvals[bi] - T), bi};
            int nChk = std::min(C.nB, 4); std::partial_sort(nearB, nearB + nChk, nearB + C.nB);
            for (int k = 0; k < nChk && best.cost >= 5; ++k) {
                int bi = nearB[k].second; u64 b1 = C.Bvals[bi]; int br = C.Bregs[bi];
                u64 D = (T > b1) ? (T - b1) : (b1 - T); char fop = (T > b1) ? '+' : '-'; if (D < (1ULL << 18)) continue;
                for (int mi = 0; mi < C.nU && best.cost >= 5; ++mi) {
                    u64 M = C.Uvals[mi]; if (M < (1ULL << 14) || M >= D) continue;
                    u64 q0 = D / M;
                    for (u64 q = q0; q <= q0 + 1; ++q) {
                        if (!q || (u128)q * M > LIMIT) continue;
                        int cq = C.fastCost(q); if (cq > 2) continue;
                        u64 qm = q * M, r = (D >= qm) ? (D - qm) : (qm - D); int cr = r ? C.fastCost(r) : 0;
                        if (cq + 1 + (r ? cr + 1 : 0) + 1 <= std::min(6, best.cost)) {
                            Plan p; p.tid = tid; p.ch = 2; int qR = appendSynth(C, p, q, cq, false, false); if (qR == -999) continue;
                            int rqm = p.addStep('*', qR, C.Uregs[mi]), rD = rqm;
                            if (r) { int rR = appendSynth(C, p, r, cr, false, false); if (rR == -999) continue; rD = p.addStep(D >= qm ? '+' : '-', rqm, rR); }
                            p.addStep(fop, br, rD); consider(p);
                        }
                    }
                }
            }
        }
    }
    return best.cost <= 6;
}

// Reverse-indexed shared 1-op super-hub detector (unlocks >=2 targets simultaneously -> beats greedy 3-4op!)
static bool emitSharedSuperHub(RegState &S, const SearchCtx &C, int curBestCost, double temp, std::mt19937_64 &rng) {
    if (C.V1.empty() || S.remTargets < 2) return false;
    std::vector<double> sc(C.V1.size(), 0.0);
    std::vector<int> hits(C.V1.size(), 0);
    int nt = (int)S.T.size();
    for (int t = 0; t < nt; ++t) if (!S.done[t]) {
        u64 T = S.T[t];
        std::unordered_set<int> touched;
        auto mark = [&](u64 val, double w) {
            int vi = C.mapV1.get(val);
            if (vi >= 0 && touched.insert(vi).second) { sc[vi] += w; hits[vi]++; }
        };
        // Values in V1 that make T reachable via b1 +- (h +- u) or h*u +- r
        for (int bi = 0; bi < C.nB; ++bi) {
            u64 b1 = C.Bvals[bi], D = (T > b1) ? (T - b1) : (b1 - T);
            for (int ui = 0; ui < C.nU; ++ui) {
                u64 u = C.Uvals[ui];
                if (D > u) mark(D - u, 1.5);
                if ((u128)D + u <= LIMIT) mark(D + u, 1.5);
                if (u > D) mark(u - D, 1.5);
                if (u > 1 && D % u == 0) mark(D / u, 1.8);
            }
        }
        for (int mi = 0; mi < C.nU; ++mi) {
            u64 M = C.Uvals[mi]; if (M < 2 || M >= T) continue;
            u64 q0 = T / M;
            for (u64 q = q0; q <= q0 + 1; ++q) if (q >= 2 && (u128)q * M <= LIMIT) {
                u64 r = (T >= q * M) ? (T - q * M) : (q * M - T);
                if (r <= (1ULL << 24) || C.fastCost(r) <= 2) mark(q, C.fastCost(r) <= 1 ? 2.5 : 1.4);
                if (C.fastCost(q) == 0) mark(r, 2.0);
            }
        }
    }
    int bestVi = -1; double bestS = (curBestCost <= 3) ? 4.2 : 2.6;
    std::vector<std::pair<double, int>> top;
    for (size_t vi = 0; vi < C.V1.size(); ++vi) if (hits[vi] >= 2 && sc[vi] >= bestS) top.push_back({sc[vi], (int)vi});
    if (top.empty()) return false;
    std::sort(top.begin(), top.end(), [](auto &a, auto &b) { return a.first > b.first; });
    int pick = (temp > 1e-6 && top.size() > 1) ? (int)(rng() % std::min((int)top.size(), 2)) : 0;
    bestVi = top[pick].second;
    const auto &e = C.V1[bestVi];
    return S.emit(e.op, e.ra, e.rb, S.allocSlot(0), 4.2);
}

// Target-directed 1-to-3 op Anchor Step: emit H = q * M (q in U/V1/V2, M in U) to shrink |T - H| into MITM range!
static bool emitAnchorStep(RegState &S, const SearchCtx &C, double temp, std::mt19937_64 &rng) {
    struct AC { Plan pl; u64 H; double sc; };
    std::vector<AC> cands;
    int nt = (int)S.T.size();
    for (int t = 0; t < nt; ++t) if (!S.done[t]) {
        u64 T = S.T[t];
        double curB = log2Fast(T);
        for (int i = 0; i < C.nU; ++i) curB = std::min(curB, log2Fast((T > C.Uvals[i] ? T - C.Uvals[i] : C.Uvals[i] - T) + 1));
        for (int mi = 0; mi < C.nU; ++mi) {
            u64 M = C.Uvals[mi]; if (M < (1ULL << 12) || M >= T) continue;
            u64 q0 = T / M;
            for (u64 q = q0; q <= q0 + 1; ++q) {
                if (q < 2 || (u128)q * M > LIMIT) continue;
                int cq = C.fastCost(q); if (cq > 2) continue;
                u64 H = q * M; if (C.mapU.get(H) >= 0) continue;
                u64 r = (T >= H) ? (T - H) : (H - T);
                double nb = log2Fast(r + 1);
                if (nb >= curB - 2.0) continue;
                // Reward huge bit-reduction per op + bonus if r is small enough for immediate Ch2 finish!
                double gain = (curB - nb) / (double)(cq + 1) + (nb <= 24.0 ? 8.0 : (nb <= 28.0 ? 4.0 : 0.0));
                // Bonus if H also shrinks other targets!
                for (int t2 = 0; t2 < nt; ++t2) if (t2 != t && !S.done[t2]) {
                    u64 d2 = (S.T[t2] > H) ? (S.T[t2] - H) : (H - S.T[t2]);
                    if (d2 <= (1ULL << 26)) gain += 3.5;
                }
                Plan pl; pl.tid = t;
                int qR = appendSynth(C, pl, q, cq, false, false);
                if (qR == -999) continue;
                pl.addStep('*', qR, C.Uregs[mi]);
                cands.push_back({pl, H, gain});
            }
        }
    }
    if (cands.empty()) return false;
    std::sort(cands.begin(), cands.end(), [](const AC &a, const AC &b) { return a.sc > b.sc; });
    int pick = (temp > 1e-6 && cands.size() > 1) ? (int)(rng() % std::min((int)cands.size(), 3)) : 0;
    return emitPlan(S, cands[pick].pl, cands[pick].H, true);
}

static int synthGuaranteed(RegState &S, const SearchCtx *C, u64 val, u64 avoidMask) {
    int ex = S.findReg(val); if (ex >= 0) return ex;
    if (S.prog.size() >= 3900) return -1;
    // Fast 1-op check directly on current S.R
    for (int i = 0; i < NR; ++i) if (S.R[i]) for (int j = 0; j < NR; ++j) if (S.R[j])
        for (char op : {'+', '-', '*', '/'}) { u64 o; if (applyOp(op, S.R[i], S.R[j], o) && o == val) { int d = S.allocSlot(avoidMask, o); return S.emit(op, i, j, d, 2.5) ? d : -1; } }
    // Fast 2-op check if SearchCtx matches live registers!
    if (C) {
        Plan pl;
        if (appendSynth(*C, pl, val, 2, true, false) != -999 && dryRunPlan(S, pl, val)) {
            if (emitPlan(S, pl, val)) { int r = S.findReg(val); if (r >= 0) return r; }
        }
    }
    int r1 = S.findReg(1);
    if (r1 < 0) {
        int r0 = -1; for (int r = 0; r < NR; ++r) if (S.R[r]) { r0 = r; break; }
        if (r0 < 0) return -1;
        r1 = S.allocSlot(avoidMask, 1); if (!S.emit('/', r0, r0, r1, 8.0)) return -1;
    }
    if (val == 1) return r1;
    int bestM = -1; double bestC = 1e18; u64 bestQ = 0, bestR = 0; bool subR = false;
    for (int r = 0; r < NR; ++r) {
        u64 m = S.R[r]; if (m < 2 || m >= val) continue;
        u64 q1 = val / m, r1v = val % m;
        auto sc = [&](u64 q, u64 rv) {
            double cq = (S.findReg(q) >= 0) ? 0.0 : ((C && C->fastCost(q) <= 2) ? (double)C->fastCost(q) : log2Fast(q + 1) * 0.45 + 1.0);
            double cr = (rv == 0) ? -2.0 : ((S.findReg(rv) >= 0) ? 0.5 : ((C && C->fastCost(rv) <= 2) ? (double)C->fastCost(rv) + 0.5 : log2Fast(rv + 1) * 0.45 + 1.5));
            return cq + cr;
        };
        if (double c1 = sc(q1, r1v); c1 < bestC) { bestC = c1; bestM = r; bestQ = q1; bestR = r1v; subR = false; }
        if (r1v > 0 && (u128)(q1 + 1) * m <= LIMIT) {
            u64 r2v = (q1 + 1) * m - val;
            if (double c2 = sc(q1 + 1, r2v); c2 < bestC) { bestC = c2; bestM = r; bestQ = q1 + 1; bestR = r2v; subR = true; }
        }
    }
    if (bestM < 0) {
        int r2 = S.allocSlot(avoidMask | (1ULL << r1), 2); if (!S.emit('+', r1, r1, r2, 4.0)) return -1;
        bestM = r2; bestQ = val / 2; bestR = val % 2; subR = false;
    }
    u64 mVal = S.R[bestM];
    int rq = synthGuaranteed(S, nullptr, bestQ, avoidMask | (1ULL << bestM)); if (rq < 0) return -1;
    int rm = S.findReg(mVal); if (rm < 0) return -1;
    u64 pExpect = S.R[rq] * S.R[rm];
    int rp = S.allocSlot(avoidMask, pExpect); if (!S.emit('*', rq, rm, rp, 1.5)) return -1;
    if (!bestR) return rp;
    u64 pVal = S.R[rp];
    int rr = synthGuaranteed(S, nullptr, bestR, avoidMask | (1ULL << rp)); if (rr < 0) return -1;
    rp = S.findReg(pVal); if (rp < 0) return -1;
    int dst = S.allocSlot(avoidMask, val);
    return S.emit(subR ? '-' : '+', rp, rr, dst, 2.5) ? dst : -1;
}

static void backwardDCE(const std::vector<u64> &starts, const std::vector<u64> &T, std::vector<Instr> &prog) {
    for (bool ch = true; ch;) {
        ch = false; int n = (int)prog.size(); u64 R[NR] = {};
        for (int i = 0; i < (int)starts.size() && i < NR; ++i) R[i] = starts[i];
        std::vector<u64> outV(n, 0);
        for (int k = 0; k < n; ++k) { applyOp(prog[k].op, R[prog[k].a], R[prog[k].b], outV[k]); R[prog[k].d] = outV[k]; }
        std::vector<bool> cov(T.size(), false);
        for (u64 s : starts) { auto it = std::lower_bound(T.begin(), T.end(), s); if (it != T.end() && *it == s) cov[it - T.begin()] = true; }
        bool live[NR] = {}; std::vector<bool> keep(n, false);
        for (int k = n - 1; k >= 0; --k) {
            bool need = live[prog[k].d]; int hit = -1;
            auto it = std::lower_bound(T.begin(), T.end(), outV[k]);
            if (it != T.end() && *it == outV[k] && !cov[it - T.begin()]) { need = true; hit = (int)(it - T.begin()); }
            if (need) { keep[k] = true; if (hit >= 0) cov[hit] = true; live[prog[k].d] = false; live[prog[k].a] = live[prog[k].b] = true; }
        }
        std::vector<Instr> nxt; nxt.reserve(n);
        for (int k = 0; k < n; ++k) if (keep[k]) nxt.push_back(prog[k]);
        if (nxt.size() < prog.size()) { prog.swap(nxt); ch = true; }
    }
}

static bool verifyProg(const std::vector<u64> &starts, const std::vector<u64> &T, const std::vector<Instr> &prog) {
    if (prog.size() > 4096) return false;
    u64 R[NR] = {}; std::unordered_set<u64> need(T.begin(), T.end());
    for (int i = 0; i < (int)starts.size() && i < NR; ++i) { R[i] = starts[i]; need.erase(R[i]); }
    for (const auto &ins : prog) {
        if (ins.a >= NR || ins.b >= NR || ins.d >= NR) return false;
        u64 o; if (!applyOp(ins.op, R[ins.a], R[ins.b], o)) return false;
        R[ins.d] = o; need.erase(o);
    }
    return need.empty();
}

static uint64_t progSig(const std::vector<u64> &starts, const std::vector<Instr> &prog, std::unordered_set<u64> &vs) {
    vs.clear(); u64 R[NR] = {};
    for (int i = 0; i < (int)starts.size() && i < NR; ++i) { R[i] = starts[i]; vs.insert(R[i]); }
    uint64_t h = 1469598103934665603ULL;
    for (const auto &ins : prog) { u64 o = 0; applyOp(ins.op, R[ins.a], R[ins.b], o); R[ins.d] = o; vs.insert(o); h ^= hash64(o); }
    return h;
}

struct Puzzle { std::string id; u64 limit; std::vector<u64> starts, targets; };
static std::vector<Puzzle> parseStdin() {
    std::vector<std::string> tok; std::string s; while (std::cin >> s) tok.push_back(s);
    std::vector<Puzzle> puzs; size_t i = 0, n = tok.size();
    while (i + 3 <= n) {
        Puzzle pz; pz.id = tok[i]; pz.limit = std::stoull(tok[i + 1]); int ns = std::stoi(tok[i + 2]); i += 3;
        for (int k = 0; k < ns && i < n; ++k) pz.starts.push_back(std::stoull(tok[i++]));
        if (i >= n) break;
        int nt = std::stoi(tok[i++]);
        for (int k = 0; k < nt && i < n; ++k) pz.targets.push_back(std::stoull(tok[i++]));
        if (i < n && !tok[i].empty() && std::all_of(tok[i].begin(), tok[i].end(), ::isdigit)) {
            size_t pl = std::stoull(tok[i]);
            if (i + 1 + 4 * pl <= n && (pl == 0 || (tok[i + 1].size() == 1 && std::strchr("+-*/", tok[i + 1][0])))) i += 1 + 4 * pl;
        }
        puzs.push_back(std::move(pz));
    }
    return puzs;
}

int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false); std::cin.tie(nullptr);
    USE_CPU = (std::getenv("VW_CPU") && std::atoi(std::getenv("VW_CPU")) != 0);
    double secs = (argc >= 2) ? std::atof(argv[1]) : 5.0;
    u64 seed = (argc >= 3) ? std::stoull(argv[2]) : 1ULL;
    int d1Base = 22, d2Base = 14, multiOut = 1;
    for (int a = 3; a < argc; ++a) {
        if (std::strcmp(argv[a], "--multi-out") == 0 && a + 1 < argc) multiOut = std::atoi(argv[++a]);
        else if (a == 3) d1Base = std::atoi(argv[a]);
        else if (a == 4) d2Base = std::atoi(argv[a]);
    }
    multiOut = std::max(1, std::min(multiOut, 16));
    auto puzs = parseStdin(); if (puzs.empty()) return 0;

    SearchCtx ctx;
    double perPuz = secs / (double)puzs.size();
    for (auto &pz : puzs) {
        LIMIT = pz.limit;
        std::vector<u64> T = pz.targets; std::sort(T.begin(), T.end()); T.erase(std::unique(T.begin(), T.end()), T.end());
        double tStart = nowSec(), tEnd = tStart + std::max(0.25, perPuz);
        std::mt19937_64 rng(seed ^ hash64((u64)T.size() * 1315423911ULL + LIMIT));

        StageAResult saFull = runStageA(T, false), saStrict = runStageA(T, true), saEmpty;
        saEmpty.bestEdge.assign(T.size(), HyperEdge{}); saEmpty.childCount.assign(T.size(), 0);

        struct Sol { std::vector<Instr> prog; std::unordered_set<u64> vals; uint64_t sig; };
        std::vector<Sol> pool; int chCnt[5] = {}, iters = 0;
        bool smallScale = (T.empty() ? 1 : T.back()) < (1ULL << 31);

        while (iters == 0 || (nowSec() < tEnd && iters < 240)) {
            int d1 = d1Base, d2 = d2Base, orderMode = iters % 3;
            double temp = (iters == 0) ? 0.0 : (0.30 + 0.15 * (iters % 6));
            const StageAResult *sa = (iters % 4 == 0) ? &saFull : ((iters % 4 == 1) ? &saStrict : ((iters % 4 == 2) ? &saFull : &saEmpty));
            if (iters > 0) {
                d1 = smallScale ? (int)(rng() % 14) : (4 + (int)(rng() % 21));
                d2 = smallScale ? (int)(rng() % 5) : (int)(rng() % 15);
            } else if (smallScale) { d1 = std::min(d1Base, 6); d2 = std::min(d2Base, 2); }

            RegState S; S.init(pz.starts, T, *sa);
            runStageB(S, *sa, d1, d2, temp, rng);
            int consecB = 0, guard = 0;
            while (S.remTargets > 0 && S.prog.size() < 3800 && ++guard < 260) {
                ctx.build(S);
                Plan pl;
                bool found = findBestTargetPlan(S, ctx, pl, orderMode, temp * 1.2, rng);
                // If best plan >= 4 ops, check if a shared 1-op super-hub unlocks >=2 targets simultaneously!
                if ((!found || pl.cost >= 4) && consecB == 0 && emitSharedSuperHub(S, ctx, found ? pl.cost : 99, temp, rng)) {
                    consecB++; continue;
                }
                if (found && pl.cost <= 6) {
                    if (emitPlan(S, pl, T[pl.tid])) { if (pl.ch >= 0 && pl.ch <= 3) chCnt[pl.ch]++; consecB = 0; continue; }
                }
                // Cross-scale Anchor Step (H = q*M into B) ONLY when no <=6 op plan exists!
                if (consecB < 1 && emitAnchorStep(S, ctx, temp, rng)) { consecB++; continue; }
                int pickT = -1; for (int t = 0; t < (int)T.size(); ++t) if (!S.done[t]) { pickT = t; break; }
                if (pickT < 0 || synthGuaranteed(S, &ctx, T[pickT], 0) < 0) break;
                chCnt[4]++; consecB = 0;
            }
            if (S.remTargets == 0) {
                backwardDCE(pz.starts, T, S.prog);
                if (verifyProg(pz.starts, T, S.prog)) {
                    Sol sol; sol.prog = std::move(S.prog); sol.sig = progSig(pz.starts, sol.prog, sol.vals);
                    bool dup = false;
                    for (auto &ex : pool) {
                        if (ex.sig == sol.sig) { dup = true; break; }
                        int inter = 0; for (u64 v : sol.vals) if (ex.vals.count(v)) inter++;
                        if ((double)inter / (double)(sol.vals.size() + ex.vals.size() - inter) > 0.90) {
                            if (sol.prog.size() < ex.prog.size()) ex = std::move(sol);
                            dup = true; break;
                        }
                    }
                    if (!dup) pool.push_back(std::move(sol));
                    std::sort(pool.begin(), pool.end(), [](const Sol &a, const Sol &b) { return a.prog.size() < b.prog.size(); });
                    if ((int)pool.size() > multiOut * 2) pool.resize(multiOut * 2);
                }
            }
            iters++;
        }
        int outN = std::min((int)pool.size(), multiOut);
        for (int k = 0; k < outN; ++k) {
            std::cout << pz.id << ' ' << pool[k].prog.size();
            for (const auto &ins : pool[k].prog) std::cout << ' ' << ins.op << ' ' << (int)ins.a << ' ' << (int)ins.b << ' ' << (int)ins.d;
            std::cout << '\n';
        }
        std::cerr << "[qd_lattice] " << pz.id << " iters=" << iters << " hyper=" << saFull.nHyper
                  << " best=" << (pool.empty() ? -1 : (int)pool[0].prog.size()) << " n_out=" << outN
                  << " ch=" << chCnt[0] << "/" << chCnt[1] << "/" << chCnt[2] << "/" << chCnt[3] << "/" << chCnt[4]
                  << " time=" << (nowSec() - tStart) << "s\n";
    }
    return 0;
}
