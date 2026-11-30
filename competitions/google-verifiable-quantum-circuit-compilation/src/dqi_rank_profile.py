"""dqi 회로 정보 폭: 경계마다 892 qubit 값의 GF(2) 랭크 (상수 포함) 를 샘플 shot 위에서 계산.
고전 비트 E 는 제외 (보수적: E 의 아핀함수인 qubit 도 랭크로 셈). 랭크 < live/전체 이면 CX 재부호화로 비울 여지.
Usage: uv run python src/dqi_rank_profile.py <dqi.kmx> <out.npz> [--shots 2048] [--every 200000]"""
import argparse, sys
from pathlib import Path
import numpy as np, kickmix as km

ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("out")
ap.add_argument("--shots", type=int, default=2048); ap.add_argument("--every", type=int, default=200000)
a = ap.parse_args()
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
NQ = 892
ALL = km.array([km.q(i) for i in range(NQ)])
ONE = int.from_bytes(np.packbits(np.ones(a.shots, np.uint8)).tobytes(), "big")


def rank_of(A):
    piv = {}
    rows = [ONE] + [int.from_bytes(r.tobytes(), "big") for r in np.packbits(A.astype(np.uint8), axis=1)]
    for v in rows:
        while v:
            h = v.bit_length() - 1
            if h in piv: v ^= piv[h]
            else: piv[h] = v; break
    return len(piv) - 1


lines_at, ranks, lives = [], [], []
buf, depth = [], 0
with open(a.kmx) as f:
    for i, l in enumerate(f):
        if l.startswith(("REGISTER", "APPEND", "INFO")): continue
        buf.append(l.rstrip("\n")); op = l.split(" ", 1)[0]
        if op == "PUSH_CONDITION": depth += 1
        elif op == "POP_CONDITION": depth -= 1
        if depth == 0 and len(buf) >= a.every:
            sim.do(km.Circuit("\n".join(buf))); buf = []
            A = sim.read_across_shots(ALL)
            lines_at.append(i); ranks.append(rank_of(A)); lives.append(int(A.any(1).sum()))
            print(i, "rank", ranks[-1], "live", lives[-1], flush=True)
np.savez(a.out, lines=np.array(lines_at), ranks=np.array(ranks), lives=np.array(lives))
print("max rank", max(ranks), "max live", max(lives))
