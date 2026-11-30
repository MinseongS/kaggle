"""H1c: 정규화 시프터 탐색 v2. 항목 열 (순서 유지), case b 마다 발화 부분집합을 자유롭게 고름 (제어 = b 의 임의 함수, 무료).
항목: ('R',a,c) 구간 반전 (CSWAP 쌍들), ('S',p,q) CSWAP 하나, ('F',p,q) 무료 교환 (CX+HMR+CZ):
  F 는 그 시점에 해당 case 의 p,q 중 하나 이상이 상수 (0 또는 선행 1) 일 때만 허용 (발화하지 않아도 조건 필요).
기호: 데이터 x_0..x_{b-2} = 1..b-1, 선행 1 = -1, 0 = 0. 목표: 데이터 n-b..n-2, 선행 1 은 n-1.
비용 = 어떤 case 에서든 0 이 아닌 값을 옮기는 (항목, CSWAP 쌍) 의 수. 실패 case 는 벌점 100.
Usage: uv run python src/shifter_search2.py [--minutes 60] [--seed 0]"""
import argparse, math, random, time
import numpy as np

N = 22


def cases(n):
    I, T = [], []
    for b in range(1, n + 1):
        a = np.zeros(n, np.int64); a[:b - 1] = np.arange(1, b)  # leading one = constant (free via indicator CX)
        t = np.zeros(n, np.int64); t[n - b:n - 1] = np.arange(1, b)
        I.append(a); T.append(t)
    return I, T


def pairs(it):
    if it[0] in ("S", "F"):
        return [(it[1], it[2])]
    a, c = it[1], it[2]
    return [(a + i, c - 1 - i) for i in range((c - a) // 2)]


def perm_of(it, n):
    p = np.arange(n)
    for (x, y) in pairs(it):
        p[x], p[y] = p[y], p[x]
    return p


def evaluate(items, n, I, T, maxK=12):
    K = len([it for it in items if it[0] != "U"])
    if K > maxK:
        return None, n
    perms = [perm_of(it, n) for it in items]
    M = 1 << K
    masks = np.arange(M)
    fails = 0; per_case = []
    for b in range(n):
        arr = np.tile(I[b], (M, 1))
        okF = np.ones(M, bool)
        acts = []  # per item: bool (M, npairs) active
        kb = -1
        for k, it in enumerate(items):
            if it[0] == "U":
                arr = arr[:, perms[k]]; acts.append(None); continue
            kb += 1
            fire = ((masks >> kb) & 1).astype(bool)
            if it[0] == "F":
                p, q = it[1], it[2]
                okF &= (arr[:, p] <= 0) | (arr[:, q] <= 0)
                acts.append(None)
            else:
                pr = pairs(it)
                act = np.zeros((M, len(pr)), bool)
                for j, (x, y) in enumerate(pr):
                    act[:, j] = fire & ((arr[:, x] != 0) | (arr[:, y] != 0))
                acts.append(act)
            arr[fire] = arr[fire][:, perms[k]]
        good = okF & (arr == T[b][None]).all(1)
        idx = np.nonzero(good)[0]
        if len(idx) == 0:
            fails += 1; per_case.append(None); continue
        # active sets for good masks (cap)
        opts = []
        for m in idx[:64]:
            s = frozenset((k, j) for k in range(len(acts)) if acts[k] is not None for j in np.nonzero(acts[k][m])[0])
            opts.append(s)
        opts = sorted(set(opts), key=len)[:16]
        per_case.append(opts)
    if fails:
        return None, fails
    choice = [0] * n
    def ucost(ch):
        u = set()
        for b in range(n): u |= per_case[b][ch[b]]
        return len(u)
    best = ucost(choice)
    for _ in range(3):
        imp = False
        for b in range(n):
            for o in range(1, len(per_case[b])):
                ch = choice[:]; ch[b] = o; v = ucost(ch)
                if v < best: best, choice, imp = v, ch, True
        if not imp: break
    return best, 0


ALEX = [("R", 0, 12), ("S", 12, 21), ("R", 0, 20), ("R", 0, 21), ("R", 1, 22), ("S", 0, 4), ("R", 6, 21), ("R", 16, 21)]


def score(items, n, I, T):
    c, f = evaluate(items, n, I, T)
    return (c if c is not None else 1000) + 100 * f, c


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--minutes", type=float, default=60); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--T0", type=float, default=2.0); ap.add_argument("--maxK", type=int, default=12); ap.add_argument("--n", type=int, default=22)
    a = ap.parse_args(); rng = random.Random(a.seed); n = a.n
    I, T = cases(n)
    items = list(ALEX) + [("F", 13, 20), ("F", 20, 21), ("F", 5, 21), ("F", 15, 21)] if n == 22 else [("R", 0, n - 1), ("R", 0, n // 2), ("R", n // 2, n - 1)]
    cur, c = score(items, n, I, T)
    print("start", items, "score", cur, "cost", c, flush=True)
    best = (cur, list(items))
    t0 = time.time(); it = 0
    while time.time() - t0 < a.minutes * 60:
        it += 1
        frac = (time.time() - t0) / (a.minutes * 60)
        Tm = a.T0 * (1 - frac) + 0.05
        w = list(items); r = rng.random(); k = rng.randrange(len(w))
        kind = w[k][0]
        if r < 0.45:
            x, y = w[k][1], w[k][2]
            if kind in ("R", "U"):
                if rng.random() < 0.5: x = min(max(0, x + rng.choice([-1, 1])), y - 2)
                else: y = max(min(n, y + rng.choice([-1, 1])), x + 2)
            else:
                if rng.random() < 0.5: x = min(max(0, x + rng.choice([-1, 1])), n - 1)
                else: y = min(max(0, y + rng.choice([-1, 1])), n - 1)
                if x == y: continue
                x, y = min(x, y), max(x, y)
            w[k] = (kind, x, y)
        elif r < 0.6 and len(w) > 1:
            j = rng.randrange(len(w)); w[k], w[j] = w[j], w[k]
        elif r < 0.8 and len(w) < a.maxK:
            x, y = sorted(rng.sample(range(n), 2)); kk = rng.choice(["F", "F", "S", "R", "U"])
            if kk in ("R", "U"): y = min(n, y + 1)
            w.insert(rng.randrange(len(w) + 1), (kk, x, y))
        elif len(w) > 3:
            w.pop(k)
        if len([q for q in w if q[0] != "U"]) > a.maxK:
            continue
        v, c = score(w, n, I, T)
        if v <= cur or rng.random() < math.exp(-(v - cur) / Tm):
            items, cur = w, v
            if cur < best[0]:
                best = (cur, list(items)); print(f"  it {it} {time.time()-t0:.0f}s best {cur} (cost {c}) {items}", flush=True)
    print("BEST", best, flush=True)


if __name__ == "__main__":
    main()
