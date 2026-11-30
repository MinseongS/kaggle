"""H1b 타이밍: pass1 끝 ~ pass2 시작 사이에서 (a) pass1 원천 qubit 이 처음 바뀌는 줄, (b) pass2 원천 qubit 이 처음 0 이 아닌 값을 갖는 줄.
Usage: uv run python src/inv_fold_timing.py <file.kmx>"""
import sys
import numpy as np, kickmix as km
path = sys.argv[1]
lines = [l.rstrip("\n") for l in open(path)]
full = km.Circuit("\n".join(lines)); regs = full.register_data; nq = full.num_qubits
body = [l for l in lines if l and not l.startswith(("REGISTER", "APPEND", "INFO"))]
units, cur, depth, starts, st = [], [], 0, [], 0
for i, l in enumerate(body):
    cur.append(l); op = l.split()[0]
    if op == "PUSH_CONDITION": depth += 1
    if op == "POP_CONDITION": depth -= 1
    if depth == 0:
        units.append(cur); starts.append(st); st = i + 1; cur = []
zl = [i for i, l in enumerate(body) if l.startswith("Z_POW q28")]
p1_end, p2_start, p2_end = zl[15], zl[16], zl[-1]
src1 = sorted({int(l.split()[1][1:]) for l in body[zl[0] - 400: p1_end + 2] if l.startswith("CX ") and l.split()[2] == "q28"} - {21, 23})
src2 = sorted({int(l.split()[1][1:]) for l in body[p2_start - 60: p2_end + 2] if l.startswith("CX ") and l.split()[2] == "q28"})
print("pass1 sources", src1, "\npass2 sources", src2)
S = 1024; MAXX = 3 * (2**10 - 2) ** 2; rng = np.random.default_rng(3)
xs = rng.integers(1, MAXX + 1, S).astype(np.uint64)
sim = km.Simulator(batch_size=S, debug_print=False, counting_operations=False, seed=4); sim.clear_for_shot()
xq = [int(str(e)[1:]) for e in regs["x"]]
sim.write_across_shots(km.array([km.q(q) for q in xq]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
ALL = km.array([km.q(i) for i in range(nq)])
first_change = {}; first_nonzero = {}; ref = None
for ui, u in enumerate(units):
    s0 = starts[ui]
    if s0 > p1_end + 3 and ref is None:
        ref = sim.read_across_shots(ALL).astype(np.uint8)
        z0 = {q: not ref[q].any() for q in src2}
    sim.do(km.Circuit("\n".join(u)))
    if ref is not None and s0 < p2_start:
        A = sim.read_across_shots(ALL).astype(np.uint8)
        for q in src1:
            if q not in first_change and not (A[q] == ref[q]).all():
                first_change[q] = (s0, u[0][:40])
        for q in src2:
            if q not in first_nonzero and A[q].any() and not (A[q] == ref[q]).all():
                first_nonzero[q] = (s0, u[0][:40])
    if s0 >= p2_start:
        break
print(f"pass1 ends line {p1_end}, pass2 starts {p2_start}")
print("pass1 sources first modified:", sorted(first_change.items(), key=lambda kv: kv[1][0]))
print("pass2 sources first written after pass1:", sorted(first_nonzero.items(), key=lambda kv: kv[1][0]))
print("pass2 sources zero at pass1 end:", [q for q in src2 if z0.get(q)])
