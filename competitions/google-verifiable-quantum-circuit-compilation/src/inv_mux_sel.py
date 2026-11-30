"""H1d: invsqrt 페이즈 mux 의 선택자 의미. 각 비상수 Z_POW 직전 구간의 Toffoli 류 연산 제어 qubit 들과
선택자 후보 qubit 값을 샷별로 읽어 one-hot 여부, 실제 선택된 데이터 비트를 본다. 회로 파일 시뮬레이션만.
Usage: uv run python src/inv_mux_sel.py <file.kmx> [--shots 4096]"""
import argparse, collections
import numpy as np, kickmix as km
ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("--shots", type=int, default=4096)
ap.add_argument("--sel", default="q18,q20,q21,q23,q27")
a = ap.parse_args()
lines = [l.rstrip("\n") for l in open(a.kmx)]
full = km.Circuit("\n".join(lines)); regs = full.register_data
body = [l for l in lines if l and not l.startswith(("REGISTER", "APPEND", "INFO"))]
S = a.shots; MAXX = 3 * (2**10 - 2) ** 2; rng = np.random.default_rng(3)
xs = np.concatenate([np.arange(1, 257), rng.integers(1, MAXX + 1, S - 512), np.arange(MAXX - 255, MAXX + 1)]).astype(np.uint64)
sim = km.Simulator(batch_size=S, debug_print=False, counting_operations=False, seed=4); sim.clear_for_shot()
xq = [int(str(e)[1:]) for e in regs["x"]]
sim.write_across_shots(km.array([km.q(q) for q in xq]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
sel = [int(s[1:]) for s in a.sel.split(",")]
zp = [i for i, l in enumerate(body) if l.startswith("Z_POW") and " if " not in l and float(l.split()[2]) < 0.6]
# run in chunks up to each rotation (top-level lines; phase region has no PUSH_CONDITION inside? check)
pos = 0
prev = None
def rd(qs): return sim.read_across_shots(km.array([km.q(q) for q in qs])).astype(np.int64)
for z in zp:
    # segment from prev rotation to this rotation
    st = prev + 1 if (prev is not None and z - prev < 400) else max(0, z - 30)
    sim.do(km.Circuit("\n".join(body[pos:st]))); pos = st
    seg = body[st:z]
    tof = [l for l in seg if l.split()[0] in ("CCX", "CCZ", "CSWAP")]
    v = rd(sel)
    patt = collections.Counter(map(tuple, v.T))
    sim.do(km.Circuit("\n".join(body[pos:z]))); pos = z
    ang = float(body[z].split()[2])
    rq = int(body[z].split()[1][1:])
    print(f"{z} ang {ang:.2e} rot {body[z].split()[1]} tof {len(tof)}: {[t for t in tof]} sel{a.sel} patt {dict(patt.most_common(6))}")
    prev = z
