// H7 backbone LNS (own): remove a BUNDLE of shared backbone values at once, then re-synthesise every
// broken user ("need") with one op over the remaining set plus a few NEW values chosen by greedy
// set cover (a new value y is worth adding when many needs u satisfy u = a∘y for some kept a).
// Single-value neighbourhoods (walk v1, H3) were provably dead on the frontier; this move changes
// the shared basis itself.
//
// stdin/stdout: same as walk.  args: seconds seed rule(0 mix,1 single,2 neighbour-BFS,3 target-overlap) kmax
// stderr: "id start best iters acc rule"
#include "core.h"

static int RULE = 0, KMAX = 12;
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
    auto allowedQ = [&](size_t q, int x) { int u = needs[q]; return x < N ? (x != u && !C.isDesc(u, x)) : (bool)addOk[x - N][q]; };
    struct Der { char op; int a, b; };
    std::vector<Der> der(needs.size()); std::vector<char> sat(needs.size(), 0);
    Inv iv[6];
    for (size_t q = 0; q < needs.size(); q++) {
        u64 t = S.V[needs[q]].v; int cnt = 0;
        for (int a : A) { if (!allowedQ(q, a)) continue; int m = invs(t, val(a), iv);
            for (int r = 0; r < m; r++) { int b = HW.get(iv[r].y); if (b < 0 || !allowedQ(q, b)) continue;
                if (rng() % (++cnt) == 0) { der[q] = iv[r].xFirst ? Der{iv[r].op, a, b} : Der{iv[r].op, b, a}; sat[q] = 1; } } }
    }
    int budget = (int)B.size() + 1;
    while (true) {
        std::vector<size_t> uns; for (size_t q = 0; q < needs.size(); q++) if (!sat[q]) uns.push_back(q);
        if (uns.empty()) break;
        if ((int)added.size() >= budget) return false;
        std::unordered_map<u64, std::vector<std::pair<size_t, std::pair<int, Inv>>>> cand;
        for (size_t q : uns) { u64 t = S.V[needs[q]].v;
            for (int a : A) { if (!allowedQ(q, a)) continue; int m = invs(t, val(a), iv);
                for (int r = 0; r < m; r++) if (HW.get(iv[r].y) < 0) cand[iv[r].y].push_back({q, {a, iv[r]}}); } }
        std::vector<std::pair<int, u64>> order;
        for (auto &kv : cand) { std::vector<size_t> qs; for (auto &e : kv.second) qs.push_back(e.first);
            std::sort(qs.begin(), qs.end()); qs.erase(std::unique(qs.begin(), qs.end()), qs.end());
            order.push_back({(int)qs.size() * 1024 + (int)(rng() % 1024), kv.first}); }
        std::sort(order.rbegin(), order.rend());
        bool done = false;
        for (size_t oi = 0; oi < order.size() && oi < 400 && !done; oi++) {
            u64 y = order[oi].second; auto &lst = cand[y];
            int bestCov = 0; NewV bestY{}; std::vector<size_t> bestQs;
            for (int p : A) { int m = invs(y, val(p), iv);
                for (int r = 0; r < m; r++) { int q2 = HW.get(iv[r].y); if (q2 < 0) continue;
                    std::vector<size_t> qs; std::vector<char> seen(needs.size(), 0);
                    for (auto &e : lst) { size_t q = e.first; if (seen[q]) continue;
                        if (allowedQ(q, p) && allowedQ(q, q2)) { seen[q] = 1; qs.push_back(q); } }
                    if ((int)qs.size() > bestCov) { bestCov = (int)qs.size(); bestQs = qs;
                        bestY = iv[r].xFirst ? NewV{y, iv[r].op, p, q2} : NewV{y, iv[r].op, q2, p}; } } }
            if (bestCov == 0) continue;
            int k = (int)added.size(); added.push_back(bestY);
            std::vector<char> ok(needs.size()); for (size_t q = 0; q < needs.size(); q++) ok[q] = allowedQ(q, bestY.a) && allowedQ(q, bestY.b);
            addOk.push_back(ok); HW.put(y, N + k); A.push_back(N + k);
            for (size_t q : bestQs) for (auto &e : lst) if (e.first == q) {
                int a = e.second.first; Inv w = e.second.second;
                der[q] = w.xFirst ? Der{w.op, a, N + k} : Der{w.op, N + k, a}; sat[q] = 1; break; }
            done = true;
        }
        if (!done) return false;
    }
    State T = S;
    for (int x : B) T.V[x].alive = false;
    auto mapId = [&](int x) { return x < N ? x : N + (x - N); };  // added appended in order -> same ids
    for (auto &y : added) T.V.push_back({y.v, y.op, mapId(y.a), mapId(y.b), false, (bool)TSET.count(y.v), true});
    for (size_t q = 0; q < needs.size(); q++) {
        auto &d = der[q]; Val &x = T.V[needs[q]];
        x.op = d.op; x.a = mapId(d.a); x.b = mapId(d.b);
    }
    // revive removed values that are targets? (excluded from bundle) ; dce + cycle check
    for (auto &x : T.V) if (x.alive && !x.start && (!T.V[x.a].alive || !T.V[x.b].alive)) return false;
    dce(T);
    std::vector<int> o; if (!topo(T, o)) return false;
    compact(T);
    S.V.swap(T.V);
    return true;
}

int main(int argc, char **argv) {
    double secs = argc > 1 ? atof(argv[1]) : 10; u64 seed = argc > 2 ? strtoull(argv[2], 0, 10) : 1;
    RULE = argc > 3 ? atoi(argv[3]) : 0; KMAX = argc > 4 ? atoi(argv[4]) : 12;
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
        fprintf(stderr, "%s start %d best %d iters %ld acc %ld rule %d hist", id.c_str(), n, best, it, acc, RULE); for (int h = 0; h < 11; h++) { fprintf(stderr, " %ld", HIST[h]); HIST[h] = 0; } fprintf(stderr, "\n");
        printf("%s %zu", id.c_str(), bestProg.size());
        for (size_t i = 0; i < bestProg.size(); i++) printf(" %c %d %d %d", bestOps[i], bestProg[i][1], bestProg[i][2], bestProg[i][3]);
        printf("\n"); fflush(stdout);
    }
}
