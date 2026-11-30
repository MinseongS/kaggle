"""H15 부속: dqi 회로의 깊이-0 Toffoli 류 (CCX/CSWAP/CCZ) 중 표본 샷 전부에서 '효과가 없는' 것 찾기.
CCX a b t: a&b 가 모든 샷에서 0, CSWAP c x y: c=0 이거나 x==y 가 모든 샷, CCZ a b c: a&b&c 가 모든 샷 0.
verifier 의 sample_shots 입력 (seed 지정 가능). 회로 파일 시뮬레이션만.
Usage: uv run python src/dqi_dead_ctrl.py <dqi.kmx> [--shots 4096] [--seed 0] [--out dead.npz]"""
import argparse, sys, time, numpy as np, kickmix as km
sys.path.insert(0, "data/verifiers")
from dqi.verify_submission_dqi import ProblemSpecDQI, optimal_dqi_weights, FieldTables, sample_shots, to_bits
ap = argparse.ArgumentParser(); ap.add_argument('kmx'); ap.add_argument('--shots', type=int, default=4096); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out'); ap.add_argument('--count', help='npz (lines) — 이 줄들의 활성 샷 수를 센다')
a = ap.parse_args(); S = a.shots
decl = []; fh = open(a.kmx)
for l in fh:
    if l.startswith(("REGISTER", "APPEND")): decl.append(l.rstrip("\n"))
    else: first = l; break
hdr = km.Circuit("\n".join(decl)); spec = ProblemSpecDQI.benchmark_instance(); regs = hdr.register_data
syn_q = [e for i in range(spec.n) for e in regs[f"S{i}"]]; mb_b = [e for i in range(spec.m) for e in regs[f"E{i}"]]
sim = km.Simulator(batch_size=S, debug_print=False, counting_operations=False, seed=1 + a.seed); sim.clear_for_shot(); sim.use_same_registers_as(hdr)
wp = optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
syn, mb, ph = sample_shots(spec, FieldTables(km.GF2Field(spec.degree)), np.random.default_rng(a.seed), S, wp)
sim.write_across_shots(km.array(syn_q), to_bits(syn, spec.degree)); sim.write_across_shots(km.array(mb_b), to_bits(mb, spec.degree))
cur = []; depth = 0; ln = 0; ntof = 0; dead = []; t0 = time.time()
cl = set(int(x) for x in np.load(a.count)['lines']) if a.count else set(); counts = {}
def it():
    yield first
    for l in fh: yield l
for l in it():
    if l.startswith(("REGISTER", "APPEND", "INFO")): continue
    ln += 1
    t = l.split()
    op = t[0]
    if depth == 0 and op in ('CCX', 'CSWAP', 'CCZ') and len(t) == 4:
        if cur: sim.do(km.Circuit("".join(cur))); cur = []
        qs = [int(x[1:]) for x in t[1:4]]
        V = np.asarray(sim.read_across_shots(km.array([km.q(q) for q in qs]))).astype(bool)
        ntof += 1
        if op == 'CCX': eff = (V[0] & V[1]).any()
        elif op == 'CSWAP': eff = (V[0] & (V[1] ^ V[2])).any()
        else: eff = (V[0] & V[1] & V[2]).any()
        if not eff: dead.append((ln, l.strip()))
        if ln in cl:
            act = (V[0] & V[1]) if op == 'CCX' else ((V[0] & (V[1] ^ V[2])) if op == 'CSWAP' else (V[0] & V[1] & V[2]))
            counts[ln] = int(act.sum())
    cur.append(l)
    if op == "PUSH_CONDITION": depth += 1
    elif op == "POP_CONDITION": depth -= 1
    if depth == 0 and len(cur) >= 100000: sim.do(km.Circuit("".join(cur))); cur = []
print(f'done {time.time()-t0:.0f}s depth-0 toffoli-like {ntof}, no-effect in all {S} shots: {len(dead)}')
from collections import Counter
print(Counter(d[1].split()[0] for d in dead))
for d in dead[:30]: print(d)
if a.out: np.savez(a.out, lines=np.array([d[0] for d in dead]), ops=np.array([d[1] for d in dead]), count_lines=np.array(list(counts.keys())), count_vals=np.array(list(counts.values())))
