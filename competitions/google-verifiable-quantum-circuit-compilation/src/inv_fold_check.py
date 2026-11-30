"""H1 (pass 접기) 전제 확인: pass1 의 낮은 무게 회전 (<= 2^-10 반회전) 에 실린 비트가, pass2 시작 직전 상태에서
(1, 62 qubit) 의 GF(2) 선형결합으로 남아 있는가. 회로 시뮬레이션만.
Usage: uv run python src/inv_fold_check.py <file.kmx> [--shots 4096]"""
import argparse
from fractions import Fraction
import numpy as np, kickmix as km
ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("--shots", type=int, default=4096)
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
zl = [i for i, l in enumerate(body) if l.startswith("Z_POW q28")]
p2_first = zl[16]
# pass2 mux of first rotation starts ~ 10 lines before; snapshot well before: at the last HMR of pass1 + small
p1_last = zl[15]
S = a.shots; MAXX = 3 * (2**10 - 2) ** 2; rng = np.random.default_rng(3)
xs = np.concatenate([np.arange(1, 257), rng.integers(1, MAXX + 1, S - 512), np.arange(MAXX - 255, MAXX + 1)]).astype(np.uint64)
sim = km.Simulator(batch_size=S, debug_print=False, counting_operations=False, seed=4); sim.clear_for_shot()
xq = [int(str(e)[1:]) for e in regs["x"]]
sim.write_across_shots(km.array([km.q(q) for q in xq]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
ALL = km.array([km.q(i) for i in range(nq)])
def toint(v): return int.from_bytes(np.packbits(v.astype(np.uint8)).tobytes(), "big")
def rank_of(vecs):
    piv = {}; r = 0
    for v in vecs:
        while v:
            h = v.bit_length() - 1
            if h in piv: v ^= piv[h]
            else: piv[h] = v; r += 1; break
    return r, piv
def in_span(v, piv):
    while v:
        h = v.bit_length() - 1
        if h not in piv: return False
        v ^= piv[h]
    return True
low_bits = []; snaps = {}
check_lines = sorted(set([p1_last + 2, p2_first - 40, p2_first - 1]))
for ui, u in enumerate(units):
    s0 = starts[ui]
    for cl in check_lines:
        if cl not in snaps and s0 >= cl:
            snaps[cl] = sim.read_across_shots(ALL).astype(np.uint8)
    if len(u) == 1 and u[0].startswith("Z_POW q28") and s0 <= p1_last:
        ang = Fraction(u[0].split()[2])
        if float(ang) <= 2.0 ** -10 * 1.01:
            low_bits.append((float(ang), sim.read_across_shots(km.array([km.q(28)])).astype(np.uint8)[0]))
    sim.do(km.Circuit("\n".join(u)))
    if s0 > p2_first:
        break
print("pass1 low-weight rotations:", [f"2^{np.log2(w):.0f}" for w, _ in low_bits])
ONE = toint(np.ones(S, np.uint8))
for cl, A in snaps.items():
    r, piv = rank_of([ONE] + [toint(A[q]) for q in range(nq)])
    res = [in_span(toint(b), piv) for _, b in low_bits]
    print(f"state at line {cl}: rank {r}; low bits in span: {sum(res)}/{len(res)} {res}")
ks = sorted(snaps)
A0, A1 = snaps[ks[0]], snaps[ks[-1]]
same = [q for q in range(nq) if (A0[q] == A1[q]).all() and A0[q].any() and not A0[q].all()]
print("qubits unchanged (and non-constant) from pass1 end to pass2 start:", same)
srcs = sorted({int(l.split()[1][1:]) for l in body[zl[0] - 400: zl[15] + 2] if l.startswith("CX ") and l.split()[2] == "q28"})
print("pass1 CX->q28 source qubits:", srcs)
r1, piv1 = rank_of([ONE] + [toint(A1[q]) for q in range(nq)])
print("old pass1-source qubit values recoverable linearly at pass2 start:")
for q in srcs:
    print(f"  q{q}: {in_span(toint(A0[q]), piv1)}  (frac ones {A0[q].mean():.3f})")
# quadratic test: allow products of pairs among unchanged qubits? report how many new-state qubits differ from old
diff = [q for q in range(nq) if not (A0[q] == A1[q]).all()]
print("qubits changed between:", diff)
