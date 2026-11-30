"""H1c: 정규화 barrel shifter 탐색. n 비트 레지스터, case b=1..n (bitlen), x 를 x<<(n-b) 로.
설계 = 조건부 구간 반전 W_k=[a,c) 의 열. 제어는 b 의 임의 함수 (온도계 XOR, Toffoli 0).
case 마다 반전 부분집합 (순서 유지) 중 목표에 닿는 것을 고르고, 실제로 0 이 아닌 값을 옮기는 교환 (CSWAP) 만 센다.
비용 = 서로 다른 (k, 교환쌍) 중 어떤 case 에서든 활성인 것의 수.
Usage: uv run python src/shifter_search.py [--n 22] [--minutes 30] [--seed 0]"""
import argparse, itertools, math, random, time
import numpy as np


def case_arrays(n):
    init, tgt = [], []
    for b in range(1, n + 1):
        a = np.zeros(n, np.int64); a[:b - 1] = np.arange(1, b)  # leading one is erased/set by free CX
        t = np.zeros(n, np.int64); t[n - b:n - 1] = np.arange(1, b)
        init.append(a); tgt.append(t)
    return init, tgt


def pairs_of(w):
    if len(w) == 3:  # ('S', p, q) single swap
        return [(w[1], w[2])]
    a, c = w
    return [(a + i, c - 1 - i) for i in range((c - a) // 2)]


def evaluate(wins, n, init, tgt, return_detail=False):
    K = len(wins)
    perms = []
    for w in wins:
        p = np.arange(n)
        for (x, y) in pairs_of(w):
            p[x], p[y] = p[y], p[x]
        perms.append(p)
    # per case: valid subsets with their active swap sets
    case_opts = []
    for b in range(n):
        opts = []
        for mask in range(1 << K):
            arr = init[b].copy(); act = []
            for k in range(K):
                if (mask >> k) & 1:
                    for (p, q) in pairs_of(wins[k]):
                        if arr[p] or arr[q]:
                            act.append((k, p, q))
                    arr = arr[perms[k]]
            if np.array_equal(arr, tgt[b]):
                opts.append(frozenset(act))
        if not opts:
            return None
        # keep only minimal (by size) few options to bound work
        opts = sorted(set(opts), key=len)[:24]
        case_opts.append(opts)
    # choose one option per case minimizing union size (greedy + coordinate descent)
    choice = [0] * n
    def union(ch):
        u = set()
        for b in range(n): u |= case_opts[b][ch[b]]
        return u
    best = len(union(choice))
    for _ in range(3):
        improved = False
        for b in range(n):
            for o in range(len(case_opts[b])):
                if o == choice[b]: continue
                ch = choice[:]; ch[b] = o
                v = len(union(ch))
                if v < best:
                    best, choice, improved = v, ch, True
        if not improved: break
    if return_detail:
        return best, choice, case_opts
    return best


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=22); ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--K", type=int, default=8); ap.add_argument("--T0", type=float, default=3.0)
    ap.add_argument("--init", default="alex")
    a = ap.parse_args(); rng = random.Random(a.seed); n = a.n
    init, tgt = case_arrays(n)
    if a.init == "alex" and n == 22:
        wins = [(0, 12), ('S', 12, 21), (0, 20), (0, 21), (1, 22), ('S', 0, 4), (6, 21), (16, 21)]
    else:
        wins = [tuple(sorted(rng.sample(range(n + 1), 2))) for _ in range(a.K)]
        wins = [w if w[1] - w[0] >= 2 else (w[0], min(n, w[0] + 2)) for w in wins]
    cur = evaluate(wins, n, init, tgt)
    print("start", wins, "cost", cur, flush=True)
    INF = 10 ** 6
    cv = cur if cur is not None else INF
    best = (cv, list(wins))
    t0 = time.time(); it = 0
    while time.time() - t0 < a.minutes * 60:
        it += 1
        T = a.T0 * (1 - (time.time() - t0) / (a.minutes * 60)) + 0.05
        w2 = list(wins); r = rng.random()
        k = rng.randrange(len(w2))
        if r < 0.5 and len(w2[k]) == 3:
            _, x, y = w2[k]
            if rng.random() < 0.5: x = min(max(0, x + rng.choice([-1, 1])), n - 1)
            else: y = min(max(0, y + rng.choice([-1, 1])), n - 1)
            if x != y: w2[k] = ('S', min(x, y), max(x, y))
        elif r < 0.5:
            x, y = w2[k]
            if rng.random() < 0.5: x = min(max(0, x + rng.choice([-2, -1, 1, 2])), y - 2)
            else: y = max(min(n, y + rng.choice([-2, -1, 1, 2])), x + 2)
            w2[k] = (x, y)
        elif r < 0.7 and len(w2) > 1:
            j = rng.randrange(len(w2)); w2[k], w2[j] = w2[j], w2[k]
        elif r < 0.85 and len(w2) < 10:
            x, y = sorted(rng.sample(range(n + 1), 2))
            if rng.random() < 0.3 and y < n: w2.insert(rng.randrange(len(w2) + 1), ('S', x, y))
            elif y - x >= 2: w2.insert(rng.randrange(len(w2) + 1), (x, y))
        elif len(w2) > 3:
            w2.pop(k)
        v = evaluate(w2, n, init, tgt)
        vv = v if v is not None else INF
        if vv <= cv or (vv < INF and rng.random() < math.exp(-(vv - cv) / T)):
            wins, cv = w2, vv
            if cv < best[0]:
                best = (cv, list(wins)); print(f"  it {it} {time.time()-t0:.0f}s new best {cv} {wins}", flush=True)
    print("BEST", best)


if __name__ == "__main__":
    main()
