"""H1: 랭크-40 구간 [L0,L1] 동안 건드리지 않는 qubit 중, 값이 다른 qubit 들의 (아핀 + 2차곱) 함수로 표현되는 것을 찾는다.
그런 qubit 은 L0 에서 HMR + Clifford 위상보정으로 해제 (Toffoli 0), L1 에서 CCX 몇 개로 재계산할 수 있다.
Usage: uv run python src/inv_free_search.py <file.kmx> L0 L1 [L0 L1 ...] [--shots 8192]"""
import argparse, itertools, re
import numpy as np, kickmix as km

ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("bounds", type=int, nargs="+")
ap.add_argument("--shots", type=int, default=8192)
a = ap.parse_args()
lines = [l.rstrip("\n") for l in open(a.kmx)]
full = km.Circuit("\n".join(lines)); regs = full.register_data; nq = full.num_qubits
body = [l for l in lines if l and not l.startswith(("REGISTER", "APPEND", "INFO"))]
depth = np.zeros(len(body) + 1, int); d = 0
for i, l in enumerate(body):
    op = l.split()[0]
    if op == "PUSH_CONDITION": d += 1
    if op == "POP_CONDITION": d -= 1
    depth[i + 1] = d


def adjust(L, direction):
    while depth[L] != 0: L += direction
    return L


pairs = [(adjust(a.bounds[i], -1), adjust(a.bounds[i + 1], +1)) for i in range(0, len(a.bounds), 2)]
cuts = sorted(set(itertools.chain.from_iterable(pairs)))
S = a.shots; rng = np.random.default_rng(5)
MAXX = 3 * (2**10 - 2) ** 2
xs = np.concatenate([np.arange(1, 257), rng.integers(1, MAXX + 1, S - 512), np.arange(MAXX - 255, MAXX + 1)]).astype(np.uint64)
sim = km.Simulator(batch_size=S, debug_print=False, counting_operations=False, seed=3); sim.clear_for_shot()
xq = [int(str(e)[1:]) for e in regs["x"]]
sim.write_across_shots(km.array([km.q(q) for q in xq]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
ALL = km.array([km.q(i) for i in range(nq)])
snap = {}; pos = 0
for c in cuts:
    sim.do(km.Circuit("\n".join(body[pos:c]))); pos = c
    snap[c] = sim.read_across_shots(ALL).astype(np.uint8)
qre = re.compile(r"\bq(\d+)")


def toint(v):
    return int.from_bytes(np.packbits(v).tobytes(), "big")


def representable(target, cols):
    """target 이 cols 의 GF(2) 선형결합인가 (전부 S-비트 int). 성공 시 사용한 col 인덱스 반환."""
    piv = {}  # lead bit -> (vec, mask of col indices)
    for j, c in enumerate(cols):
        v, m = c, 1 << j
        while v:
            h = v.bit_length() - 1
            if h in piv: v ^= piv[h][0]; m ^= piv[h][1]
            else: piv[h] = (v, m); break
    v, m = target, 0
    while v:
        h = v.bit_length() - 1
        if h not in piv: return None
        v ^= piv[h][0]; m ^= piv[h][1]
    return [j for j in range(len(cols)) if m >> j & 1]


for L0, L1 in pairs:
    touched = set()
    for l in body[L0:L1]:
        touched.update(int(t) for t in qre.findall(l))
    untouched = [q for q in range(nq) if q not in touched]
    A0, A1 = snap[L0], snap[L1]
    print(f"== [{L0},{L1}] untouched {untouched}")
    for q in untouched:
        if not A0[q].any():
            print(f"  q{q}: zero (free!)"); continue
        res = []
        for A in (A0, A1):
            others = [p for p in range(nq) if p != q and A[p].any() and not A[p].all()]
            lin = [toint(np.ones(S, np.uint8))] + [toint(A[p]) for p in others]
            names = ["1"] + [f"q{p}" for p in others]
            r = representable(toint(A[q]), lin)
            if r is not None:
                res.append("lin:" + "+".join(names[j] for j in r)); continue
            quad, qn = [], []
            for i, j in itertools.combinations(others, 2):
                quad.append(toint(A[i] & A[j])); qn.append(f"q{i}*q{j}")
            r = representable(toint(A[q]), lin + quad)
            if r is not None and len(r) < 60:
                allnames = names + qn
                res.append(f"quad({sum(1 for j in r if j >= len(lin))} prods):" + "+".join(allnames[j] for j in r))
            else:
                res.append(None)
        if all(x is not None for x in res):
            print(f"  q{q}: L0 {res[0][:160]}\n        L1 {res[1][:160]}")
        else:
            print(f"  q{q}: not deg<=2 ({'L0 ok' if res[0] else 'L0 no'}, {'L1 ok' if res[1] else 'L1 no'})")
