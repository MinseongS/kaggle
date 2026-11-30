"""H6 난이도 측정: 저장된 함수 기저 V (n 개, 256점) 위에서 목표 h 를 h = v + sum_{k<=r} L_k * R_k (L,R,v in span V) 로 쓰는
최소 r 을 찾는다. 왼쪽 인자 L_k 를 고르면 (R_k, v) 는 선형 → [V | L_1*V | ... | L_r*V] x = h 를 GF(2) 로 푼다.
모드: random (L 무작위, 성공률) / climb (L 의 기저 계수 비트를 뒤집으며 '축소 후 잔차 무게' 최소화).
V = 1, 주소 8비트, 공개 lookup 의 출력 36개 (목표 제외) — 공개 SLP 후반 상황을 흉내.
Usage: uv run python src/slp_rank_probe.py --lut outputs/research/h6/lut_pr.npz --r 4 --mode climb --iters 3000"""
import argparse, time
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--lut", required=True); ap.add_argument("--r", type=int, default=4)
ap.add_argument("--mode", default="random"); ap.add_argument("--iters", type=int, default=2000); ap.add_argument("--targets", type=int, default=5)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--nv", type=int, default=0, help="기저에 쓸 다른 출력 수 (0=전부)")
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
d = np.load(a.lut); T = (d['T'] % 2).astype(np.uint8); outs = [int(q) for q in d['outs']]
cols = [j for j, q in enumerate(outs) if q not in (0, 1, 2, 3, 21)]
TT = T[:, cols].T  # 37 x 256
A = np.array([np.ones(256, dtype=np.uint8)] + [((np.arange(256) >> i) & 1).astype(np.uint8) for i in range(8)])


def solve(M, h):
    """M: (m, 256) rows = candidate functions; return True if h in rowspace."""
    X = np.concatenate([M, h[None, :]], 0).copy()
    r = 0; m = M.shape[0]
    # eliminate on columns (points); track whether h row becomes zero using pivots from M rows only
    rows = X[:m]; hv = X[m].copy()
    piv_rows = []
    for c in range(256):
        p = np.flatnonzero(rows[r:, c]) if r < m else []
        if len(p) == 0:
            continue
        p = p[0] + r
        rows[[r, p]] = rows[[p, r]]
        nz = np.flatnonzero(rows[:, c]); nz = nz[nz != r]
        rows[nz] ^= rows[r]
        if hv[c]: hv ^= rows[r]
        r += 1
        if r == m: break
    return int(hv.sum()), r


def resid(V, Ls, h):
    blocks = [V] + [(L[None, :] & V) for L in Ls]
    M = np.concatenate(blocks, 0)
    return solve(M, h)


results = []
for ti in range(a.targets):
    f = ti
    others = [i for i in range(len(cols)) if i != f]
    if a.nv: others = list(rng.choice(others, a.nv, replace=False))
    V = np.concatenate([A, TT[others]], 0)
    n = V.shape[0]
    h = TT[f]
    t0 = time.time()
    if a.mode == "random":
        ok = 0; best = 999
        for it in range(a.iters):
            coef = rng.integers(0, 2, (a.r, n), dtype=np.uint8)
            Ls = (coef @ V) % 2
            w, rk = resid(V, Ls, h)
            best = min(best, w); ok += (w == 0)
        results.append((f, n, ok, best))
        print(f"target {f}: n={n} r={a.r} random L: success {ok}/{a.iters}, best residual {best}, rank~{rk} ({time.time() - t0:.1f}s)", flush=True)
    else:
        coef = rng.integers(0, 2, (a.r, n), dtype=np.uint8)
        Ls = (coef @ V) % 2
        w, rk = resid(V, Ls, h); best = w; it = 0
        while it < a.iters and best > 0:
            it += 1
            k = rng.integers(a.r); j = rng.integers(n)
            coef[k, j] ^= 1
            Ls[k] = (coef[k] @ V) % 2
            w2, rk2 = resid(V, Ls, h)
            if w2 <= best:
                best = w2
            else:
                coef[k, j] ^= 1; Ls[k] = (coef[k] @ V) % 2
        results.append((f, n, int(best == 0), best))
        print(f"target {f}: n={n} r={a.r} climb: final residual {best} after {it} iters ({time.time() - t0:.1f}s)", flush=True)
print("summary:", results)
