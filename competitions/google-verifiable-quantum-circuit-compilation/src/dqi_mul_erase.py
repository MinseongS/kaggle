"""H5 부속: dqi 회로의 42-CCX 곱셈 묶음마다, 묶음이 대상 qubit 을 0 으로 만드는지 (= 역계산 곱셈, z ^= x*y 로 z 를 지움) 를
시뮬레이션으로 판정한다. 지움 곱셈은 HMR + 고전 조건부 CZ 위상 (Toffoli 0) 으로 바꿀 수 있는 후보다.
회로 파일을 데이터로 시뮬레이션만 한다.
Usage: uv run python src/dqi_mul_erase.py <dqi.kmx> <out.json> [--shots 128]"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np, kickmix as km

ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("out"); ap.add_argument("--shots", type=int, default=128)
a = ap.parse_args()
# pass 1: find 42-runs (start, end) in body-line indices (file line numbers, 0-based)
runs = []; cur = 0; start = None; qset = set(); QRE = re.compile(r"\bq(\d+)")
with open(a.kmx) as f:
    for i, l in enumerate(f):
        if l.startswith(("REGISTER", "APPEND", "INFO")): continue
        op = l.split(" ", 1)[0]
        if (op == "CCX" or op == "CX") and " if " not in l:
            if op == "CCX":
                if start is None: start = i; qset = set()
                cur += 1
            if start is not None: qset.update(int(q) for q in QRE.findall(l))
            continue
        if cur == 42: runs.append((start, i, sorted(qset)))
        cur = 0; start = None
print("runs", len(runs), flush=True)
decl = []
with open(a.kmx) as f:
    for l in f:
        if l.startswith(("REGISTER", "APPEND")): decl.append(l.rstrip("\n"))
        else: break
hdr = km.Circuit("\n".join(decl))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data/verifiers"))
from dqi.verify_submission_dqi import ProblemSpecDQI, optimal_dqi_weights, FieldTables, sample_shots, to_bits  # noqa
spec = ProblemSpecDQI.benchmark_instance(); regs = hdr.register_data
syn_q = [e for i in range(spec.n) for e in regs[f"S{i}"]]
mb_b = [e for i in range(spec.m) for e in regs[f"E{i}"]]
sim = km.Simulator(batch_size=a.shots, debug_print=False, counting_operations=False, seed=1)
sim.clear_for_shot(); sim.use_same_registers_as(hdr)
wp = optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
syn, mb, ph = sample_shots(spec, FieldTables(km.GF2Field(spec.degree)), np.random.default_rng(0), a.shots, wp)
sim.write_across_shots(km.array(syn_q), to_bits(syn, spec.degree))
sim.write_across_shots(km.array(mb_b), to_bits(mb, spec.degree))
qre = re.compile(r"\bq(\d+)")
cuts = {}
for s_, e_, qs_ in runs:
    cuts.setdefault(s_, []).append(("s", s_, qs_)); cuts.setdefault(e_, []).append(("e", s_, qs_))
results = []; snap = {}; buf = []
with open(a.kmx) as f:
    for i, l in enumerate(f):
        if i in cuts:
            if buf: sim.do(km.Circuit("\n".join(buf))); buf = []
            for kind, s_, qs_ in cuts[i]:
                v = sim.read_across_shots(km.array([km.q(q) for q in qs_])).any(axis=1)
                if kind == "s": snap[s_] = v
                else:
                    b = snap.pop(s_)
                    results.append(dict(start=s_, end=i, nq=len(qs_), nz_before=int(b.sum()), nz_after=int(v.sum()),
                                        erased=[qs_[k] for k in range(len(qs_)) if b[k] and not v[k]],
                                        created=[qs_[k] for k in range(len(qs_)) if v[k] and not b[k]]))
        if l.startswith(("REGISTER", "APPEND", "INFO")): continue
        buf.append(l.rstrip("\n"))
        if len(buf) >= 200000:
            sim.do(km.Circuit("\n".join(buf))); buf = []
        if i % 5_000_000 == 0: print("line", i, "results", len(results), flush=True)
print("done", len(results))
Path(a.out).write_text(json.dumps(results))
