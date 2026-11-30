"""H1 (C 감소형): 의미 기반 스캔. depth-0 의 CCX a b t 마다 시뮬레이션으로
  t_after 가 (1, 다른 61 qubit 값) 의 GF(2) 선형결합인가 를 검사한다.
  그렇다면 t_before = a*b + L(others) 이므로 CCX 를 'CX L->t ; HMR t ; CZ a b if m ; CX L->t' 로 바꿔 Toffoli 1 을 아낀다.
  (L 이 t 자신을 포함하지 않도록 others 에서 t 제외.) 조건 블록 안 CCX 는 블록 단위로 따로 검사 (--cond).
Usage: uv run python src/inv_ccx_erase_scan.py <file.kmx> [--shots 8192]"""
import argparse, json
import numpy as np, kickmix as km

ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("--shots", type=int, default=8192)
ap.add_argument("--out", default=None)
a = ap.parse_args()
lines = [l.rstrip("\n") for l in open(a.kmx)]
full = km.Circuit("\n".join(lines)); regs = full.register_data; nq = full.num_qubits
body = [l for l in lines if l and not l.startswith(("REGISTER", "APPEND", "INFO"))]
units, cur, depth, starts, st = [], [], 0, [], 0
for i, l in enumerate(body):
    cur.append(l); op = l.split()[0]
    if op == "PUSH_CONDITION": depth += 1
    if op == "POP_CONDITION": depth -= 1
    if depth == 0:
        units.append(cur); starts.append(st); st = i + 1; cur = []
S = a.shots; rng = np.random.default_rng(11); MAXX = 3 * (2**10 - 2) ** 2
xs = np.concatenate([np.arange(1, 513), rng.integers(1, MAXX + 1, S - 1024), np.arange(MAXX - 511, MAXX + 1)]).astype(np.uint64)
sim = km.Simulator(batch_size=S, debug_print=False, counting_operations=False, seed=17); sim.clear_for_shot()
xq = [int(str(e)[1:]) for e in regs["x"]]
sim.write_across_shots(km.array([km.q(q) for q in xq]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
ALL = km.array([km.q(i) for i in range(nq)])


def toint(v): return int.from_bytes(np.packbits(v.astype(np.uint8)).tobytes(), "big")


def span_solve(target, cols):
    piv = {}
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
    return m


ONE = toint(np.ones(S, np.uint8))
hits = []
A = sim.read_across_shots(ALL).astype(np.uint8)
for ui, u in enumerate(units):
    single = len(u) == 1 and u[0].startswith("CCX ") and " if " not in u[0]
    if single:
        _, qa, qb, qt = u[0].split(); t = int(qt[1:])
    sim.do(km.Circuit("\n".join(u)))
    B = sim.read_across_shots(ALL).astype(np.uint8)
    if single:
        others = [q for q in range(nq) if q != t]
        cols = [ONE] + [toint(B[q]) for q in others]
        m_after = span_solve(toint(B[t]), cols)
        if m_after is not None:
            m_before = span_solve(toint(A[t]), cols)
            L = [("1" if j == 0 else f"q{others[j-1]}") for j in range(len(cols)) if (m_after >> j) & 1]
            hits.append(dict(line=starts[ui], gate=u[0], L=L, before_linear=m_before is not None))
    A = B
print("depth-0 CCX erase candidates:", len(hits), " (nontrivial:", sum(not h["before_linear"] for h in hits), ")")
for h in hits[:40]: print(h)
if a.out: json.dump(hits, open(a.out, "w"))
