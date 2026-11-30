"""H5: GF(2^n) 곱셈 텐서의 쌍선형 분해 (rank) 를 flip-graph 랜덤워크로 낮춘다 (Kauers–Moosbauer 식).

텐서: z = x*y in GF(2)[t]/(modulus).  분해: x*y = sum_r (a_r . x)(b_r . y) c_r  (a,b,c 는 n-비트 마스크).
flip (모드 0 예): a_i == a_j 이면 (a,b_i,c_i),(a,b_j,c_j) -> (a, b_i^b_j, c_i), (a, b_j, c_j^c_i).
감소: 두 항이 두 모드에서 같으면 나머지 모드를 합쳐 한 항으로. 0 인 인자가 생기면 항 제거.
정체 시 plus 전이 (한 항을 둘로 쪼갬, rank +1).
Usage: uv run python src/gf_flipgraph.py --n 12 --target 41 --seed 1 --minutes 60 [--start naive|crt42]
"""
import argparse, json, random, time
from pathlib import Path
import kickmix as km

OUT = Path(__file__).resolve().parents[1] / "outputs/research/h5"


def tensor_of(n, modulus=None):
    f = km.GF2Field(n)
    return f, [[f.mul(1 << i, 1 << j) for j in range(n)] for i in range(n)]


def check(D, T, n):
    for i in range(n):
        for j in range(n):
            v = 0
            for a, b, c in D:
                if (a >> i) & 1 and (b >> j) & 1: v ^= c
            if v != T[i][j]: return False
    return True


def naive(T, n):
    return [(1 << i, 1 << j, T[i][j]) for i in range(n) for j in range(n) if T[i][j]]


def reduce_all(D):
    """merge terms equal in two modes; drop zero terms. repeat until stable."""
    changed = True
    while changed:
        changed = False
        D = [t for t in D if t[0] and t[1] and t[2]]
        for m1, m2, m3 in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            seen = {}
            for idx, t in enumerate(D):
                k = (t[m1], t[m2])
                if k in seen:
                    j = seen[k]; u = list(D[j]); u[m3] ^= t[m3]; D[j] = tuple(u); D[idx] = (0, 0, 0)
                    changed = True
                else:
                    seen[k] = idx
            if changed: break
    return D


def walk(D, T, n, target, seconds, rng, plateau=200000, log=print):
    D = reduce_all(list(D)); best = list(D); t0 = time.time(); steps = 0; since = 0
    mask = (1 << n) - 1
    while time.time() - t0 < seconds:
        steps += 1; since += 1
        m = rng.randrange(3)
        # find a pair sharing factor in mode m
        groups = {}
        for idx, t in enumerate(D): groups.setdefault(t[m], []).append(idx)
        cands = [g for g in groups.values() if len(g) > 1]
        if not cands or since > plateau:
            # plus transition: split a random term along a random mode
            i = rng.randrange(len(D)); a, b, c = D[i]; mm = rng.randrange(3)
            r = rng.randrange(1, mask + 1)
            t1 = [a, b, c]; t2 = [a, b, c]; t1[mm] = r; t2[mm] = (D[i][mm] ^ r)
            D[i] = tuple(t1); D.append(tuple(t2)); since = 0
            D = reduce_all(D)
            continue
        # do many flips using this grouping (cheap)
        for _ in range(50):
            g = rng.choice(cands)
            i, j = rng.sample(g, 2)
            if D[i][m] != D[j][m]: break
            o1, o2 = [x for x in range(3) if x != m]
            if rng.random() < 0.5: o1, o2 = o2, o1
            ti, tj = list(D[i]), list(D[j])
            ti[o1] ^= tj[o1]; tj[o2] ^= ti[o2]
            D[i], D[j] = tuple(ti), tuple(tj)
            if not ti[o1] or not tj[o2]:
                break
        n0 = len(D); D = reduce_all(D)
        if len(D) < n0: since = 0
        if len(D) < len(best):
            assert check(D, T, n), "decomposition broken"
            best = list(D); log(f"  rank {len(best)} at step {steps} ({time.time()-t0:.0f}s)")
            if len(best) <= target: break
    return best, steps


def gf_inv_columns(cols, n):
    """columns (list of n ints, column k = image of basis k) -> inverse map columns."""
    # solve M * v = e_i via Gaussian elimination on augmented rows
    rows = [(sum(((cols[k] >> i) & 1) << k for k in range(n)), 1 << i) for i in range(n)]  # row i of M
    piv = []
    for col in range(n):
        r = next(k for k in range(col, n) if (rows[k][0] >> col) & 1)
        rows[col], rows[r] = rows[r], rows[col]
        for k in range(n):
            if k != col and (rows[k][0] >> col) & 1:
                rows[k] = (rows[k][0] ^ rows[col][0], rows[k][1] ^ rows[col][1])
    # now rows[i] = (e_i, row i of M^-1)
    inv_rows = [rows[i][1] for i in range(n)]
    return [sum(((inv_rows[i] >> k) & 1) << i for i in range(n)) for k in range(n)]


def crt_decomp(n, k, d, sub_terms):
    """GF(2^n) = GF(2^k)^d 로 보고, 부분체 GF(2^k) 의 2d-2 점 + 무한점에서 평가 (각 점마다 sub_terms 분해).
    반환: (a,b,c) 리스트 (field.py tensor() 와 같은 원리를 독자 구현)."""
    f, T = tensor_of(n); sub = km.GF2Field(k)
    power = (2**n - 1) // (2**k - 1); gen = f.pow(f.primitive_element, power)

    def evalpoly(v, p):
        q = 0
        for i in reversed(range(k + 1)): q = f.mul(q, p) ^ ((v >> i) & 1)
        return q
    embroot = next(f.pow(gen, i) for i in range(1, 2**k) if evalpoly(sub.modulus, f.pow(gen, i)) == 0)
    embed = [f.pow(embroot, i) for i in range(k)]
    theta = f.primitive_element
    cols = [f.mul(embed[i], f.pow(theta, j)) for j in range(d) for i in range(k)]
    inv = gf_inv_columns(cols, n)  # inv[extbit] = coordinates (k*d bits) of basis element extbit
    masks = []
    for point in list(range(2 * d - 2)) + [None]:
        outcols = []
        for extbit in range(n):
            coord = inv[extbit]
            if point is None: value = (coord >> (k * (d - 1))) & ((1 << k) - 1)
            else:
                value = 0
                for j in reversed(range(d)): value = sub.mul(value, point) ^ ((coord >> (k * j)) & ((1 << k) - 1))
            outcols.append(value)
        for lm in sub_terms:
            la, lb = (lm, lm) if isinstance(lm, int) else (lm[0], lm[1])
            masks.append((sum((bin(v & la).count("1") % 2) << i for i, v in enumerate(outcols)),
                          sum((bin(v & lb).count("1") % 2) << i for i, v in enumerate(outcols))))
    # solve output vectors c_r from symmetric equations
    R = len(masks); A = []; rhs = []
    for i in range(n):
        for j in range(n):
            A.append(sum((((m[0] >> i) & 1) & ((m[1] >> j) & 1)) << r for r, m in enumerate(masks))); rhs.append(T[i][j])
    # GF(2) solve A c = rhs where c_r are n-bit vectors (solve per output bit)
    piv = {}
    for row, rv in zip(A, rhs):
        while row:
            p = (row & -row).bit_length() - 1
            if p in piv: row ^= piv[p][0]; rv ^= piv[p][1]
            else: piv[p] = (row, rv); break
        if row == 0: assert rv == 0
    out = [0] * R
    for p, (row, rv) in sorted(piv.items(), reverse=True):
        for j in range(R):
            if j != p and (row >> j) & 1: rv ^= out[j]
        out[p] = rv
    D = [(m[0], m[1], c) for m, c in zip(masks, out) if c]
    assert check(D, T, n), "crt decomposition invalid"
    return D


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12); ap.add_argument("--target", type=int, default=41)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--plateau", type=int, default=20000); ap.add_argument("--start")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    f, T = tensor_of(a.n)
    if a.start == "crt":
        D = crt_decomp(12, 3, 4, [1, 7, 4, 5, 6, 3])
    elif a.start:
        D = [tuple(t) for t in json.load(open(a.start))["D"]]
    else:
        D = naive(T, a.n)
    assert check(D, T, a.n)
    tag = f"n{a.n}_s{a.seed}"
    logf = open(OUT / f"{tag}.log", "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(f"[{tag}] start rank {len(D)} modulus {f.modulus:#x}")
    best, steps = walk(D, T, a.n, a.target, a.minutes * 60, rng, a.plateau, log)
    log(f"[{tag}] best rank {len(best)} steps {steps}")
    (OUT / f"{tag}_best.json").write_text(json.dumps({"n": a.n, "rank": len(best), "D": best}))
