// H7 M2: backbone LNS with EXACT minimum cover re-synthesis (branch&bound, limit |B|-1 strict, |B| plateau).
// H7 backbone LNS (own): remove a BUNDLE of shared backbone values at once, then re-synthesise every
// broken user ("need") with one op over the remaining set plus a few NEW values chosen by greedy
// set cover (a new value y is worth adding when many needs u satisfy u = a∘y for some kept a).
// Single-value neighbourhoods (walk v1, H3) were provably dead on the frontier; this move changes
// the shared basis itself.
//
// stdin/stdout: same as walk.  args: seconds seed rule(0 mix,1 single,2 neighbour-BFS,3 target-overlap) kmax
// stderr: "id start best iters acc rule"
#include "core.h"

static int RULE = 0, KMAX = 12, PLATEAU = 20; static long NODECAP = 20000; static int POSORD = 1;
static long STAT_DEAD, STAT_CYC, STAT_OKS, STAT_BUNDLES, STAT_INFEAS, STAT_CAP, STAT_FOUND, STAT_STRICT;
#include <functional>
static HMap HW;
static long HIST[11];
struct NewV { u64 v; char op; int a, b; };

struct Ctx {
    int N, W;
    std::vector<std::vector<int>> usersOf;
    std::vector<int> ord, pos;
    std::vector<uint64_t> desc;  // N*W bits
    std::vector<int> tcl;        // #targets depending (transitively)
    inline bool isDesc(int u, int x) const { return desc[(size_t)u * W + (x >> 6)] >> (x & 63) & 1; }
};

static bool buildCtx(const State &S, Ctx &C) {
    int N = C.N = (int)S.V.size(); C.W = (N + 63) / 64;
    C.usersOf.assign(N, {});
    for (int i = 0; i < N; i++) if (S.V[i].alive && !S.V[i].start) {
        C.usersOf[S.V[i].a].push_back(i); if (S.V[i].b != S.V[i].a) C.usersOf[S.V[i].b].push_back(i);
    }
    if (!topo(S, C.ord)) return false;
    C.pos.assign(N, -1); for (size_t k = 0; k < C.ord.size(); k++) C.pos[C.ord[k]] = (int)k;
    C.desc.assign((size_t)N * C.W, 0); C.tcl.assign(N, 0);
    for (int k = (int)C.ord.size() - 1; k >= 0; k--) {
        int x = C.ord[k]; uint64_t *dx = &C.desc[(size_t)x * C.W];
        for (int u : C.usersOf[x]) {
            uint64_t *du = &C.desc[(size_t)u * C.W];
            for (int w = 0; w < C.W; w++) dx[w] |= du[w];
            dx[u >> 6] |= 1ULL << (u & 63);
        }
        int c = 0; for (int i = 0; i < N; i++) if (S.V[i].target && (dx[i >> 6] >> (i & 63) & 1)) c++;
        C.tcl[x] = c;
    }
    return true;
}

static void pickBundle(const State &S, const Ctx &C, int rule, std::vector<int> &B) {
    B.clear();
    std::vector<int> bb;
    for (int i = 0; i < C.N; i++) if (S.V[i].alive && !S.V[i].start && !S.V[i].target && C.tcl[i] >= 2) bb.push_back(i);
    if (bb.empty()) return;
    int seed = bb[rng() % bb.size()];
    int k = 1 + (int)(rng() % KMAX);
    std::vector<char> in(C.N, 0); B.push_back(seed); in[seed] = 1;
    auto ok = [&](int x) { return x >= 0 && !in[x] && S.V[x].alive && !S.V[x].start && !S.V[x].target; };
    if (rule == 1) return;
    if (rule == 2) {
        for (size_t h = 0; h < B.size() && (int)B.size() < k; h++) {
            int v = B[h]; std::vector<int> nb;
            if (!S.V[v].start) { nb.push_back(S.V[v].a); nb.push_back(S.V[v].b); }
            for (int u : C.usersOf[v]) nb.push_back(u);
            std::shuffle(nb.begin(), nb.end(), rng);
            for (int x : nb) if ((int)B.size() < k && ok(x)) { in[x] = 1; B.push_back(x); }
        }
        return;
    }
    // rule 3: backbone values sharing a dependent target with the seed
    std::vector<int> tg; for (int i = 0; i < C.N; i++) if (S.V[i].target && C.isDesc(seed, i)) tg.push_back(i);
    std::shuffle(bb.begin(), bb.end(), rng);
    for (int x : bb) {
        if ((int)B.size() >= k) break;
        if (!ok(x)) continue;
        for (int t : tg) if (C.isDesc(x, t)) { in[x] = 1; B.push_back(x); break; }
    }
}

// One LNS move. Returns true if S was modified into a valid acyclic state.
static bool lnsMove(State &S, int rule) {
    Ctx C; if (!buildCtx(S, C)) return false;
    std::vector<int> B; pickBundle(S, C, rule, B);
    if (B.empty()) return false;
    int N = C.N;
    std::vector<char> rem(N, 0); for (int x : B) rem[x] = 1;
    std::vector<int> needs;
    for (int i = 0; i < N; i++) if (S.V[i].alive && !S.V[i].start && !rem[i] && (rem[S.V[i].a] || rem[S.V[i].b])) needs.push_back(i);
    HW.reset(N + 64);
    std::vector<int> A;  // ids: <N kept state values, >=N added value (id-N)
    for (int i = 0; i < N; i++) if (S.V[i].alive && !rem[i]) { HW.put(S.V[i].v, i); A.push_back(i); }
    std::vector<NewV> added; std::vector<std::vector<char>> addOk;  // addOk[k][q]: added k usable by need q
    auto val = [&](int x) { return x < N ? S.V[x].v : added[x - N].v; };
    auto allowedQ = [&](size_t q, int x) { int u = needs[q]; return x < N ? (x != u && !C.isDesc(u, x) && (!POSORD || C.pos[x] < C.pos[u])) : (bool)addOk[x - N][q]; };
    struct Der { char op; int a, b; };
    std::vector<Der> der(needs.size()); std::vector<char> sat(needs.size(), 0);
    Inv iv[6];
    for (size_t q = 0; q < needs.size(); q++) {
        u64 t = S.V[needs[q]].v; int cnt = 0;
        for (int a : A) { if (!allowedQ(q, a)) continue; int m = invs(t, val(a), iv);
            for (int r = 0; r < m; r++) { int b = HW.get(iv[r].y); if (b < 0 || !allowedQ(q, b)) continue;
                if (rng() % (++cnt) == 0) { der[q] = iv[r].xFirst ? Der{iv[r].op, a, b} : Der{iv[r].op, b, a}; sat[q] = 1; } } }
    }
    // ---- M2: exact minimum cover over candidate pool (new values 1-op from kept A, no chains) ----
    std::vector<size_t> uns; for (size_t q = 0; q < needs.size(); q++) if (!sat[q]) uns.push_back(q);
    int U = (int)uns.size();
    if (U > 128) return false;
    STAT_BUNDLES++;
    if (U > 0) {
        struct Cand { NewV y; u64 m0, m1; std::vector<std::pair<int, Inv>> how; };  // how[j]: for uns j, (a, inv)
        std::unordered_map<u64, std::vector<std::pair<int, std::pair<int, Inv>>>> cand;  // y -> (j, (a,inv))
        for (int j = 0; j < U; j++) { size_t q = uns[j]; u64 t = S.V[needs[q]].v;
            for (int a : A) { if (!allowedQ(q, a)) continue; int m = invs(t, val(a), iv);
                for (int r = 0; r < m; r++) if (HW.get(iv[r].y) < 0) cand[iv[r].y].push_back({j, {a, iv[r]}}); } }
        std::vector<Cand> C2;
        for (auto &kv : cand) {
            u64 y = kv.first; auto &lst = kv.second;
            // each derivation of y from kept values -> candidate with its own cover set
            int nd = 0;
            for (int p : A) { if (nd >= 4) break; int m = invs(y, val(p), iv);
                for (int r = 0; r < m && nd < 4; r++) { int q2 = HW.get(iv[r].y); if (q2 < 0) continue;
                    Cand c; c.y = iv[r].xFirst ? NewV{y, iv[r].op, p, q2} : NewV{y, iv[r].op, q2, p};
                    c.m0 = c.m1 = 0; c.how.assign(U, {-1, Inv{}});
                    for (auto &e : lst) { int j = e.first; size_t q = uns[j];
                        if (c.how[j].first >= 0) continue;
                        if (allowedQ(q, p) && allowedQ(q, q2)) { c.how[j] = e.second; if (j < 64) c.m0 |= 1ULL << j; else c.m1 |= 1ULL << (j - 64); } }
                    if (c.m0 | c.m1) { C2.push_back(std::move(c)); nd++; } } }
        }
        if (C2.empty()) return false;
        std::vector<int> byNeed[128];
        for (int i = 0; i < (int)C2.size(); i++) for (int j = 0; j < U; j++) if (C2[i].how[j].first >= 0) byNeed[j].push_back(i);
        for (int j = 0; j < U; j++) { if (byNeed[j].empty()) { STAT_INFEAS++; return false; }
            std::shuffle(byNeed[j].begin(), byNeed[j].end(), rng);
            std::stable_sort(byNeed[j].begin(), byNeed[j].end(), [&](int x, int y) {
                return __builtin_popcountll(C2[x].m0) + __builtin_popcountll(C2[x].m1) > __builtin_popcountll(C2[y].m0) + __builtin_popcountll(C2[y].m1); }); }
        int limit = (int)B.size() - (PLATEAU && rng() % 100 < PLATEAU ? 0 : 1);  // strict gain unless plateau move
        if (limit < 1) return false;
        std::vector<int> cur, bestSel; long nodes = 0; int maxCov = 0;
        for (auto &c : C2) maxCov = std::max(maxCov, __builtin_popcountll(c.m0) + __builtin_popcountll(c.m1));
        State Tout;
        auto build = [&](const std::vector<int> &sel, State &T) -> bool {
            std::vector<NewV> add; std::vector<Der> d2 = der; std::vector<char> s2 = sat;
            std::unordered_map<u64, int> loc;
            for (int i : sel) { auto &c = C2[i]; int id;
                auto it = loc.find(c.y.v);
                if (it == loc.end()) { id = N + (int)add.size(); add.push_back(c.y); loc[c.y.v] = id; } else id = it->second;
                for (int j = 0; j < U; j++) if (!s2[uns[j]] && c.how[j].first >= 0) { size_t q = uns[j];
                    int a = c.how[j].first; Inv w = c.how[j].second;
                    d2[q] = w.xFirst ? Der{w.op, a, id} : Der{w.op, id, a}; s2[q] = 1; } }
            T = S;
            for (int x : B) T.V[x].alive = false;
            for (auto &y : add) T.V.push_back({y.v, y.op, y.a, y.b, false, (bool)TSET.count(y.v), true});
            for (size_t q = 0; q < needs.size(); q++) { Val &x = T.V[needs[q]]; x.op = d2[q].op; x.a = d2[q].a; x.b = d2[q].b; }
            for (auto &x : T.V) if (x.alive && !x.start && (!T.V[x.a].alive || !T.V[x.b].alive)) { STAT_DEAD++; return false; }
            std::vector<int> o; if (!topo(T, o)) { STAT_CYC++; return false; }
            dce(T); compact(T); return true;
        };
        std::function<bool(u64, u64)> rec = [&](u64 r0, u64 r1) -> bool {
            if (!(r0 | r1)) { if (build(cur, Tout)) { bestSel = cur; return true; } return false; }
            if (++nodes > NODECAP) return false;
            int left = __builtin_popcountll(r0) + __builtin_popcountll(r1);
            if ((int)cur.size() + (left + maxCov - 1) / maxCov > limit) return false;
            int bj = -1, bc = 1 << 30;
            for (int j = 0; j < U; j++) { bool un = j < 64 ? (r0 >> j & 1) : (r1 >> (j - 64) & 1); if (!un) continue;
                if ((int)byNeed[j].size() < bc) { bc = (int)byNeed[j].size(); bj = j; } }
            for (int i : byNeed[bj]) { cur.push_back(i); if (rec(r0 & ~C2[i].m0, r1 & ~C2[i].m1)) return true; cur.pop_back(); }
            return false;
        };
        u64 a0 = U >= 64 ? ~0ULL : ((1ULL << U) - 1), a1 = U > 64 ? (U >= 128 ? ~0ULL : ((1ULL << (U - 64)) - 1)) : 0;
        if (!rec(a0, a1)) { if (nodes > NODECAP) STAT_CAP++; return false; }
        STAT_FOUND++; if ((int)bestSel.size() < (int)B.size()) STAT_STRICT++;
        if (Tout.cost() < S.cost()) STAT_OKS++;
        S.V.swap(Tout.V); return true;
    }
    State T;
    if (![&]() { T = S; for (int x : B) T.V[x].alive = false;
        for (size_t q = 0; q < needs.size(); q++) { Val &x = T.V[needs[q]]; x.op = der[q].op; x.a = der[q].a; x.b = der[q].b; }
        std::vector<int> o; if (!topo(T, o)) { STAT_CYC++; return false; } dce(T); compact(T); return true; }()) return false;
    S.V.swap(T.V);
    return true;
}

int main(int argc, char **argv) {
    double secs = argc > 1 ? atof(argv[1]) : 10; u64 seed = argc > 2 ? strtoull(argv[2], 0, 10) : 1;
    RULE = argc > 3 ? atoi(argv[3]) : 0; KMAX = argc > 4 ? atoi(argv[4]) : 12; PLATEAU = argc > 5 ? atoi(argv[5]) : 20; POSORD = argc > 6 ? atoi(argv[6]) : 1;
    rng.seed(seed);
    std::string l1, l2;
    while (std::getline(std::cin, l1) && std::getline(std::cin, l2)) {
        std::istringstream s1(l1), s2(l2);
        std::string id; s1 >> id >> LIMIT;
        int ns; s1 >> ns; STARTS.assign(ns, 0); for (auto &x : STARTS) s1 >> x;
        int nt; s1 >> nt; TARGETS.assign(nt, 0); for (auto &x : TARGETS) s1 >> x;
        TSET.clear(); for (u64 t : TARGETS) TSET.insert(t);
        int n; s2 >> n; std::vector<std::array<int, 4>> prog(n); std::vector<char> ops(n);
        for (int i = 0; i < n; i++) { std::string op; s2 >> op >> prog[i][1] >> prog[i][2] >> prog[i][3]; ops[i] = op[0]; }
        State S; bool ok = fromProgram(prog, ops, S);
        std::vector<std::array<int, 4>> bestProg = prog; std::vector<char> bestOps = ops;
        long it = 0, acc = 0; int best = n;
        if (ok) {
            dce(S); compact(S);
            int cur = S.cost();
            {   std::vector<std::array<int, 4>> p2; std::vector<char> o2;
                if (cur < best && schedule(S, p2, o2, 50)) { best = cur; bestProg = p2; bestOps = o2; } }
            State bestS = S;
            auto t0 = std::chrono::steady_clock::now();
            while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs) {
                it++;
                int rule = RULE ? RULE : 1 + (int)(rng() % 3);
                State backup = S;
                if (!lnsMove(S, rule)) { S.V.swap(backup.V); continue; }
                int nc = S.cost(); HIST[std::max(-5, std::min(5, nc - cur)) + 5]++;
                int slack = (rng() % 100 < 2) ? 1 : 0;
                if (nc > cur + slack) { S.V.swap(backup.V); continue; }
                acc++; cur = nc;
                if (cur < best) {
                    std::vector<std::array<int, 4>> p2; std::vector<char> o2;
                    if (schedule(S, p2, o2, 50)) { best = cur; bestProg = p2; bestOps = o2; bestS = S; }
                    else { S.V.swap(backup.V); cur = S.cost(); }
                } else if (cur > best + 3) { S = bestS; cur = best; }
            }
        }
        fprintf(stderr, "%s start %d best %d iters %ld acc %ld rule %d hist", id.c_str(), n, best, it, acc, RULE); for (int h = 0; h < 11; h++) { fprintf(stderr, " %ld", HIST[h]); HIST[h] = 0; } fprintf(stderr, " exact bund %ld infeas %ld cap %ld found %ld strict %ld dead %ld cyc %ld okstrict %ld\n", STAT_BUNDLES, STAT_INFEAS, STAT_CAP, STAT_FOUND, STAT_STRICT, STAT_DEAD, STAT_CYC, STAT_OKS); STAT_BUNDLES = STAT_INFEAS = STAT_CAP = STAT_FOUND = STAT_STRICT = STAT_DEAD = STAT_CYC = STAT_OKS = 0;
        printf("%s %zu", id.c_str(), bestProg.size());
        for (size_t i = 0; i < bestProg.size(); i++) printf(" %c %d %d %d", bestOps[i], bestProg[i][1], bestProg[i][2], bestProg[i][3]);
        printf("\n"); fflush(stdout);
    }
}
