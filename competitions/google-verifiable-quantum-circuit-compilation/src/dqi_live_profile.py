"""H10: dqi 회로 전체의 단계별 스크래치 (q840..q891) 사용량 프로필: 체크포인트마다 어느 샷에서든 0 이 아닌 스크래치 수.
단계는 INFO_TAG @enter/@exit 의 최상위 이름. 회로 파일 시뮬레이션만 (입력은 verifier 의 sample_shots 로).
Usage: uv run python src/dqi_live_profile.py <dqi.kmx> [--step 20000] [--shots 64] [--out prof.npz]"""
import argparse, sys, time
from pathlib import Path
import numpy as np, kickmix as km
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data/verifiers"))
from dqi.verify_submission_dqi import ProblemSpecDQI, optimal_dqi_weights, FieldTables, sample_shots, to_bits
ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("--step", type=int, default=20000); ap.add_argument("--shots", type=int, default=64)
ap.add_argument("--out")
a = ap.parse_args()
decl = []
with open(a.kmx) as fh:
    for l in fh:
        if l.startswith(("REGISTER", "APPEND")): decl.append(l.rstrip("\n"))
        else: break
hdr = km.Circuit("\n".join(decl))
spec = ProblemSpecDQI.benchmark_instance(); regs = hdr.register_data
syn_q = [e for i in range(spec.n) for e in regs[f"S{i}"]]; mb_b = [e for i in range(spec.m) for e in regs[f"E{i}"]]
sim = km.Simulator(batch_size=a.shots, debug_print=False, counting_operations=False, seed=1)
sim.clear_for_shot(); sim.use_same_registers_as(hdr)
wp = optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
syn, mb, ph = sample_shots(spec, FieldTables(km.GF2Field(spec.degree)), np.random.default_rng(0), a.shots, wp)
sim.write_across_shots(km.array(syn_q), to_bits(syn, spec.degree)); sim.write_across_shots(km.array(mb_b), to_bits(mb, spec.degree))
SCR = km.array([km.q(q) for q in range(int(__import__("os").environ.get("Q0", "840")), int(__import__("os").environ.get("Q1", "892")))])
t0 = time.time(); cur = []; depth = 0; stack = []; ln = 0
rec_line, rec_live, rec_stage = [], [], []
stage_of = lambda: stack[0] if stack else "(none)"
with open(a.kmx) as fh:
    for l in fh:
        if l.startswith(("REGISTER", "APPEND")): continue
        if l.startswith("INFO_TAG"):
            tag = l.split('"')[1]
            # flush at stage boundary
            if cur and depth == 0:
                sim.do(km.Circuit("".join(cur))); cur = []
                rec_line.append(ln); rec_live.append(int(sim.read_across_shots(SCR).any(axis=1).sum())); rec_stage.append(stage_of())
            if tag.startswith("@enter:"): stack.append(tag[7:])
            elif tag.startswith("@exit:") and stack: stack.pop()
            continue
        ln += 1; cur.append(l)
        op = l.split(" ", 1)[0].rstrip()
        if op == "PUSH_CONDITION": depth += 1
        elif op == "POP_CONDITION": depth -= 1
        if depth == 0 and len(cur) >= a.step:
            sim.do(km.Circuit("".join(cur))); cur = []
            rec_line.append(ln); rec_live.append(int(sim.read_across_shots(SCR).any(axis=1).sum())); rec_stage.append(stage_of())
if cur: sim.do(km.Circuit("".join(cur)))
print(f"done {time.time() - t0:.0f}s, checkpoints {len(rec_line)}")
rl = np.array(rec_live); rs = np.array(rec_stage)
for s in dict.fromkeys(rec_stage):
    m = rs == s
    print(f"{s:16s} checkpoints {m.sum():5d} scratch live max {rl[m].max():3d} mean {rl[m].mean():5.1f} min {rl[m].min():3d}")
if a.out: np.savez(a.out, line=np.array(rec_line), live=rl, stage=rs)
