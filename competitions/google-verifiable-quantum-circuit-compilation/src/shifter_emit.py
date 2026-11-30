"""H1c: 추상 시프터 망 (쌍, 발화 b 집합) 을 공개 invsqrt 의 줄 [L0,L1) 대신 넣은 회로를 만든다.
각 CSWAP: 제어 q48 := (직전 상태 qubit 들의 XOR, 관심 경우에서 발화 패턴과 일치; p,q,48 제외) → CSWAP q48 p q → 같은 XOR 로 q48 해제.
끝: 공개 회로 줄 L1 상태와 다른 qubit 마다 차이를 다른 qubit 들의 XOR (+X) 로 보정. 회로 파일 시뮬레이션만 (유효 x ≤ MAXX).
Usage: uv run python src/shifter_emit.py <kmx> net.json out.kmb [--L0 92 --L1 452]"""
import argparse, json, sys
import numpy as np, kickmix as km
ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("net"); ap.add_argument("out")
ap.add_argument("--L0", type=int, default=92); ap.add_argument("--L1", type=int, default=452); ap.add_argument("--ctrl", type=int, default=48)
a = ap.parse_args()
MAXX = 3 * (2**10 - 2) ** 2
lines = [l.rstrip("\n") for l in open(a.kmx)]
head = [l for l in lines if l.startswith(("REGISTER", "APPEND"))]
full = km.Circuit("\n".join(lines)); nq = full.num_qubits
body = [l for l in lines if l and not l.startswith(("REGISTER", "APPEND", "INFO"))]
rng = np.random.default_rng(7); xs = []; bs = []
for b in range(1, 23):
    lo, hi = 1 << (b - 1), min((1 << b) - 1, MAXX)
    v = np.unique(np.concatenate([rng.integers(lo, hi + 1, 40), [lo, hi]])); xs += list(v); bs += [b] * len(v)
xs = np.array(xs, dtype=np.uint64); bs = np.array(bs); S = len(xs)


def mksim():
    s = km.Simulator(batch_size=S, debug_print=False, counting_operations=False, seed=1); s.clear_for_shot()
    s.write_across_shots(km.array([km.q(q) for q in range(22)]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
    s.do(km.Circuit("\n".join(body[:a.L0]))); return s


ref = mksim(); ref.do(km.Circuit("\n".join(body[a.L0:a.L1])))
REF = ref.read_across_shots(km.array([km.q(j) for j in range(nq)])).astype(np.uint8)
ALLQ = km.array([km.q(j) for j in range(nq)])


def solve_comb(A, rows, cols, v):
    """find subset of rows (qubit idx list) + const with XOR == v on columns cols. Returns (list, const) or None."""
    M = np.concatenate([A[rows][:, cols], np.ones((1, cols.sum() if cols.dtype == bool else len(cols)), dtype=np.uint8)], 0)
    n = M.shape[0]
    X = np.concatenate([M, np.eye(n, dtype=np.uint8)], 1)
    vv = np.concatenate([v, np.zeros(n, dtype=np.uint8)])
    m = M.shape[1]; r = 0; piv = []
    for c in range(m):
        p = np.flatnonzero(X[r:, c])
        if len(p) == 0: continue
        p = p[0] + r; X[[r, p]] = X[[p, r]]; nz = np.flatnonzero(X[:, c]); nz = nz[nz != r]; X[nz] ^= X[r]; piv.append(c); r += 1
        if r == n: break
    w = vv.copy()
    for i, c in enumerate(piv):
        if w[c]: w ^= X[i]
    if w[:m].any(): return None
    sel = np.flatnonzero(w[m:])
    qs = [rows[i] for i in sel if i < len(rows)]; const = (n - 1) in sel
    return qs, const


net = json.load(open(a.net))['net']
sim = mksim(); out = []
arrs = {}
for b in range(1, 23):
    arr = [0] * 22
    for k in range(b - 1): arr[k] = ('d', k)
    arr[b - 1] = 'L'; arrs[b] = arr
C = a.ctrl
for t, ((p, q), fs) in enumerate(net):
    A = sim.read_across_shots(ALLQ).astype(np.uint8)
    care = [b for b in range(1, 23) if arrs[b][p] != arrs[b][q]]
    colm = np.isin(bs, care)
    v = np.array([1 if b in fs else 0 for b in bs[colm]], dtype=np.uint8)
    rows = [j for j in range(nq) if j not in (p, q, C)]
    sol = solve_comb(A, rows, colm, v)
    if sol is None:
        print(f"step {t} pair {(p, q)}: control not realizable"); sys.exit(1)
    qs, const = sol
    seg = [f"CX q{j} q{C}" for j in qs] + ([f"X q{C}"] if const else [])
    seg += [f"CSWAP q{C} q{p} q{q}"] + seg[::-1]
    sim.do(km.Circuit("\n".join(seg))); out += seg
    for b in fs: arrs[b][p], arrs[b][q] = arrs[b][q], arrs[b][p]
# fix differences vs reference state
A = sim.read_across_shots(ALLQ).astype(np.uint8)
diff = [j for j in range(nq) if not np.array_equal(A[j], REF[j])]
print("qubits differing from reference after network:", diff)
allcols = np.ones(S, dtype=bool)
for j in diff:
    A = sim.read_across_shots(ALLQ).astype(np.uint8)
    v = A[j] ^ REF[j]
    sol = solve_comb(A, [i for i in range(nq) if i != j], allcols, v)
    if sol is None:
        print(f"cannot fix q{j}"); sys.exit(1)
    qs, const = sol
    seg = [f"CX q{i} q{j}" for i in qs] + ([f"X q{j}"] if const else [])
    sim.do(km.Circuit("\n".join(seg))); out += seg
A = sim.read_across_shots(ALLQ).astype(np.uint8)
print("matches reference:", np.array_equal(A, REF), "CSWAP", sum(1 for l in out if l.startswith("CSWAP")))
newbody = body[:a.L0] + out + body[a.L1:]
c = km.Circuit("\n".join(head + newbody))
c.to_file(a.out, format="kmb")
print("wrote", a.out, "static toffoli", c.operation_statistics().num_toffoli_like, "qubits", c.num_qubits)
