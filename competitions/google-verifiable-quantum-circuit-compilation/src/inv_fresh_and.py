"""H1 (C 감소형): 정방향 구간의 Toffoli 를 '대상이 모든 샷에서 0 인 AND (측정 기반 해제 = Toffoli 0)' 과
'누적형 (대상이 0 이 아님 → 역계산에 Toffoli 필요)' 으로 분류하고, 조건 블록 안은 조건 확률로 가중한다.
역계산 실제 비용과 비교해 '역계산 하한' 대비 여유를 본다. 회로 파일 시뮬레이션만 한다.
Usage: uv run python src/inv_fresh_and.py <file.kmx> <forward_end_line> [--shots 4096]"""
import argparse, re
import numpy as np, kickmix as km
ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("fend", type=int); ap.add_argument("--fstart", type=int, default=0); ap.add_argument("--shots", type=int, default=4096)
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
S = a.shots; MAXX = 3 * (2**10 - 2) ** 2
rng = np.random.default_rng(5)
xs = np.concatenate([np.arange(1, 257), rng.integers(1, MAXX + 1, S - 512), np.arange(MAXX - 255, MAXX + 1)]).astype(np.uint64)
sim = km.Simulator(batch_size=S, debug_print=False, counting_operations=False, seed=9); sim.clear_for_shot()
xq = [int(str(e)[1:]) for e in regs["x"]]
sim.write_across_shots(km.array([km.q(q) for q in xq]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
ALL = km.array([km.q(i) for i in range(nq)])
TOF = ("CCX", "CCZ", "CSWAP")
cnt = dict(fresh=0.0, accum=0.0, ccz=0.0, cswap=0.0, cond_unknown=0.0)
bins = {}
for ui, u in enumerate(units):
    if starts[ui] >= a.fend:
        break
    if starts[ui] < a.fstart:
        sim.do(km.Circuit("\n".join(u))); continue
    if len(u) == 1 and u[0].split()[0] in TOF and " if " not in u[0]:
        A = sim.read_across_shots(ALL).astype(np.uint8)
        op = u[0].split()[0]; qs = [int(x[1:]) for x in u[0].split()[1:4]]
        if op == "CCX":
            k = "fresh" if not A[qs[2]].any() else "accum"
        elif op == "CCZ":
            k = "ccz"
        else:
            k = "cswap"
        cnt[k] += 1
        b = starts[ui] // 2000; bins.setdefault(b, dict(fresh=0, accum=0, ccz=0, cswap=0, cond=0.0)); bins[b][k] += 1
    else:
        nt = sum(1 for l in u if l.split()[0] in TOF)
        if nt and u[0].startswith("PUSH_CONDITION"):
            cb = re.search(r"if (b\d+)", u[0]).group(1)
            try:
                pv = float(sim.read_across_shots(km.array([km.b(int(cb[1:]))])).astype(float).mean())
            except Exception:
                pv = float("nan")
            # condition bit is set before the block; read after executing? read before:
            cnt["cond_unknown"] += nt * (pv if pv == pv else 0.5)
            b = starts[ui] // 2000; bins.setdefault(b, dict(fresh=0, accum=0, ccz=0, cswap=0, cond=0.0)); bins[b]["cond"] += nt * (pv if pv == pv else 0.5)
        elif nt:
            cnt["cond_unknown"] += nt
    sim.do(km.Circuit("\n".join(u)))
print({k: round(v, 1) for k, v in cnt.items()})
for b in sorted(bins): print(f"  lines {b*2000:6d}-{b*2000+1999:6d}", bins[b])
