"""H1 설계 수준: invsqrt 페이즈 두 pass 의 실린 값 측정. 샷마다 각 Z_POW q28 직전에 q28 값을 읽어
pass1 값 P1 = sum bit*angle (반회전), pass2 값 P2 를 재구성하고, 겹치는 무게 (2^-10..2^-17) 를 접었을 때 범위를 본다.
회로 파일 시뮬레이션만 한다.  Usage: uv run python src/inv_phase_bits.py <file.kmx> [--shots 4096]"""
import argparse
from fractions import Fraction
import numpy as np, kickmix as km
ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("--shots", type=int, default=4096); ap.add_argument("--rq", default="q28")
a = ap.parse_args()
lines = [l.rstrip("\n") for l in open(a.kmx)]
full = km.Circuit("\n".join(lines)); regs = full.register_data; nq = full.num_qubits
body = [l for l in lines if l and not l.startswith(("REGISTER", "APPEND", "INFO"))]
units, cur, depth = [], [], 0
for l in body:
    cur.append(l); op = l.split()[0]
    if op == "PUSH_CONDITION": depth += 1
    if op == "POP_CONDITION": depth -= 1
    if depth == 0:
        units.append(cur); cur = []
S = a.shots; MAXX = 3 * (2**10 - 2) ** 2; rng = np.random.default_rng(3)
xs = np.concatenate([np.arange(1, 257), rng.integers(1, MAXX + 1, S - 512), np.arange(MAXX - 255, MAXX + 1)]).astype(np.uint64)
sim = km.Simulator(batch_size=S, debug_print=False, counting_operations=False, seed=4); sim.clear_for_shot()
xq = [int(str(e)[1:]) for e in regs["x"]]
sim.write_across_shots(km.array([km.q(q) for q in xq]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
rq = int(a.rq[1:])
recs = []  # (angle Fraction, bits array)
for u in units:
    if len(u) == 1 and u[0].startswith(f"Z_POW {a.rq} ") and " if " not in u[0]:
        bit = sim.read_across_shots(km.array([km.q(rq)])).astype(np.int64)[0]
        recs.append((Fraction(u[0].split()[2]), bit))
    sim.do(km.Circuit("\n".join(u)))
print("rotations on", a.rq, len(recs))
# split passes by order: angles decrease within a pass; new pass when angle jumps up
passes = [[recs[0]]]
for r in recs[1:]:
    if r[0] * 16 < passes[-1][-1][0]:
        passes.append([r])
    else:
        passes[-1].append(r)
for pi, p in enumerate(passes):
    w = [float(r[0]) for r in p]
    print(f"pass {pi}: {len(p)} rotations, angle range 2^{np.log2(max(w)):.2f} .. 2^{np.log2(min(w)):.2f} half-turns")
    val = sum(r[1] * float(r[0]) for r in p)
    print(f"   value (half-turns): min {val.min():.3e} max {val.max():.3e}; top bit set frac {p[0][1].mean():.3f}")
if len(passes) == 2:
    p1, p2 = passes
    lo1 = [r for r in p1 if float(r[0]) <= float(max(r2[0] for r2 in p2))]
    v_lo1 = sum(r[1] * float(r[0]) for r in lo1)
    v2 = sum(r[1] * float(r[0]) for r in p2)
    top2 = float(max(r[0] for r in p2))
    s = v2 + v_lo1
    print(f"overlap: pass1 has {len(lo1)} rotations at weights <= pass2 top 2^{np.log2(top2):.1f}")
    print(f"pass2 + pass1-overlap value: max {s.max():.3e} = {s.max()/top2:.3f} x pass2 top weight (needs <2x to fit one extra bit)")
    # exact identity check: total phase should equal pass1+pass2 (mod 2 half-turns) up to rounding of angles
    tot = sum(r[1] * float(r[0]) for r in recs)
    target = (1.0 / np.sqrt(xs.astype(np.float64))) * 2.0  # half-turns
    d = np.mod(tot - target + 1, 2) - 1
    print(f"phase check (rotations only, excluding fixed-angle gates): max |sum - target| = {np.abs(d).max():.3e} half-turns")
