"""H15: dqi 회로의 본문 줄 구간 [L0, L1) 에서 연산 단위 합집합 점유 (샷 합집합으로 값이 0 이 아닌 qubit).
앞부분은 큰 덩어리로 시뮬레이션하고 (조건 깊이 0 경계에서만 자름), 구간 안은 연산마다 (조건 블록은 블록 단위) 읽는다.
입력은 verifier 의 sample_shots (seed 고정). 회로 파일 시뮬레이션만.
Usage: uv run python src/dqi_window_occ.py <dqi.kmx> L0 L1 [--shots 256] [--seed 0] [--out w.npz]
출력: 구간 안 각 단위 끝의 본문 줄 번호, 점유 수, 점유 비트맵 (단위 x Q)."""
import argparse, sys, time
from pathlib import Path
import numpy as np, kickmix as km
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data/verifiers"))
from dqi.verify_submission_dqi import ProblemSpecDQI, optimal_dqi_weights, FieldTables, sample_shots, to_bits

ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("L0", type=int); ap.add_argument("L1", type=int)
ap.add_argument("--shots", type=int, default=256); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out"); ap.add_argument("--snap", default=""); ap.add_argument("--every", type=int, default=1)
a = ap.parse_args()
decl = []
fh = open(a.kmx)
for l in fh:
    if l.startswith(("REGISTER", "APPEND")): decl.append(l.rstrip("\n"))
    else: first = l; break
hdr = km.Circuit("\n".join(decl)); NQ = int(__import__("os").environ.get("NQ", "889"))
spec = ProblemSpecDQI.benchmark_instance(); regs = hdr.register_data
syn_q = [e for i in range(spec.n) for e in regs[f"S{i}"]]; mb_b = [e for i in range(spec.m) for e in regs[f"E{i}"]]
sim = km.Simulator(batch_size=a.shots, debug_print=False, counting_operations=False, seed=1)
sim.clear_for_shot(); sim.use_same_registers_as(hdr)
wp = optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
syn, mb, ph = sample_shots(spec, FieldTables(km.GF2Field(spec.degree)), np.random.default_rng(a.seed), a.shots, wp)
sim.write_across_shots(km.array(syn_q), to_bits(syn, spec.degree)); sim.write_across_shots(km.array(mb_b), to_bits(mb, spec.degree))
ALL = km.array([km.q(q) for q in range(NQ)])
import os; CH = int(os.environ.get("CH", "200000"))
t0 = time.time(); cur = []; depth = 0; ln = 0
rec_line, rec_occ, rec_shotmax = [], [], []
snaps = set(int(x) for x in a.snap.split(',') if x); snapd = {}
def lines_iter():
    yield first
    for l in fh: yield l
for l in lines_iter():
    if l.startswith(("REGISTER", "APPEND", "INFO")): continue
    ln += 1
    cur.append(l)
    op = l.split(" ", 1)[0].rstrip()
    if op == "PUSH_CONDITION": depth += 1
    elif op == "POP_CONDITION": depth -= 1
    if depth != 0: continue
    if ln < a.L0:
        if len(cur) >= CH: sim.do(km.Circuit("".join(cur))); cur = []
        continue
    if a.every > 1 and len(cur) < a.every and ln < a.L1: continue
    sim.do(km.Circuit("".join(cur))); cur = []
    M = np.asarray(sim.read_across_shots(ALL)); v = M.any(axis=1)
    rec_line.append(ln); rec_occ.append(v); rec_shotmax.append(int(M.sum(0).max()))
    if snaps and ln >= min(snaps):
        snapd[ln] = np.packbits(M.astype(bool), axis=1); snaps.discard(min(snaps))
    if ln >= a.L1: break
occ = np.array(rec_occ); cnt = occ.sum(1)
print(f"done {time.time() - t0:.0f}s units {len(rec_line)} max {cnt.max()} n(max) {(cnt == cnt.max()).sum()}")
sm = np.array(rec_shotmax); print('per-shot max occupancy', sm.max(), 'n(per-shot max == union max)', (sm == cnt.max()).sum())
if a.out: np.savez_compressed(a.out, line=np.array(rec_line), occ=occ, shotmax=sm, snap_lines=np.array(list(snapd.keys())), snaps=np.array(list(snapd.values())) if snapd else np.zeros(0))
