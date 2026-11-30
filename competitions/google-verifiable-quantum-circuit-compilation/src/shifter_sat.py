"""H1c: 조건부 시프터 최소 CSWAP 수를 SAT 로 (CSWAP 마다 제어 = 경우 s 의 임의 함수, 무료).
문제 P(w): 위치 0..w-1. 경우 s=0..w-1: 길이 L=w-s 의 데이터 블록 [0,L) (서로 다른 비트) → [s, w). 나머지는 0 (구분 없음).
K 개의 CSWAP (쌍 i<j, 경우별 발화 자유) 로 모든 경우를 만족하는 최소 K.
Usage: uv run python src/shifter_sat.py --w 8 [--kmin 9 --kmax 13] [--out sol.json]"""
import argparse, itertools, json, time
from pysat.formula import IDPool, CNF
from pysat.solvers import Cadical153


INV = False


def build(w, K, cases=None):
    pool = IDPool(); cnf = CNF()
    pairs = list(itertools.combinations(range(w), 2))
    sel = {(t, p): pool.id(("sel", t, p)) for t in range(K) for p in range(len(pairs))}
    for t in range(K):
        lits = [sel[(t, p)] for p in range(len(pairs))]
        cnf.append(lits)
        for a, b in itertools.combinations(lits, 2): cnf.append([-a, -b])
    if cases is None: cases = list(range(0, w))
    for s in cases:
        L = w - s
        if INV:  # invsqrt instance: cells 0..w-1, b = w - s (1..w), L = b-1, target [w-b, w-1), top cell free
            L = w - s - 1
            if L <= 0: continue
        V = range(L + 1)  # 0 = zero, 1..L data
        c = {}
        for t in range(K + 1):
            for i in range(w):
                ls = []
                for d in V:
                    c[(t, i, d)] = pool.id(("c", s, t, i, d)); ls.append(c[(t, i, d)])
                cnf.append(ls)
                for a, b in itertools.combinations(ls, 2): cnf.append([-a, -b])
        for i in range(w):
            d0 = i + 1 if i < L else 0
            cnf.append([c[(0, i, d0)]])
            if INV:
                dK = i - s + 1 if (s <= i < w - 1) else 0
                if i == w - 1: continue  # top cell: unconstrained (leading-one slot)
            else:
                dK = i - s + 1 if i >= s else 0
            cnf.append([c[(K, i, dK)]])
        for t in range(K):
            f = pool.id(("fire", t, s))
            act = {}
            for p, (i, j) in enumerate(pairs):
                a = pool.id(("act", t, s, p)); act[p] = a
                cnf.append([-a, sel[(t, p)]]); cnf.append([-a, f]); cnf.append([a, -sel[(t, p)], -f])
                for d in V:
                    cnf.append([-a, -c[(t + 1, i, d)], c[(t, j, d)]]); cnf.append([-a, c[(t + 1, i, d)], -c[(t, j, d)]])
                    cnf.append([-a, -c[(t + 1, j, d)], c[(t, i, d)]]); cnf.append([-a, c[(t + 1, j, d)], -c[(t, i, d)]])
            for i in range(w):
                touch = [act[p] for p, (x, y) in enumerate(pairs) if i in (x, y)]
                for d in V:
                    cnf.append([c[(t + 1, i, d)], -c[(t, i, d)]] + touch)
                    cnf.append([-c[(t + 1, i, d)], c[(t, i, d)]] + touch)
    return cnf, pool, pairs


def solve(w, K, timeout=None):
    cnf, pool, pairs = build(w, K)
    with Cadical153(bootstrap_with=cnf.clauses) as S:
        ok = S.solve()
        if not ok: return None
        m = set(l for l in S.get_model() if l > 0)
    seq = []
    for t in range(K):
        p = [p for p in range(len(pairs)) if pool.id(("sel", t, p)) in m][0]
        fires = [s for s in range(w) if pool.id(("fire", t, s)) in m]  # s = w - b
        seq.append((pairs[p], fires))
    return seq


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--w", type=int, required=True); ap.add_argument("--kmin", type=int, default=1); ap.add_argument("--kmax", type=int, default=60)
    ap.add_argument("--out"); ap.add_argument("--inv", action="store_true")
    a = ap.parse_args(); INV = a.inv
    for K in range(a.kmin, a.kmax + 1):
        t0 = time.time(); seq = solve(a.w, K)
        print(f"w={a.w} K={K}: {'SAT' if seq else 'UNSAT'} ({time.time() - t0:.1f}s)", flush=True)
        if seq:
            for (pr, fires) in seq: print("   ", pr, "fires s in", fires)
            if a.out: json.dump(dict(w=a.w, K=K, seq=[[list(pr), f] for pr, f in seq]), open(a.out, "w"))
            break
