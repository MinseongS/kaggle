"""H1d: 페이즈 pass 시작 시점의 qubit 스냅샷과, 각 회전 직전 회전 qubit 값을 샷별로 기록해
'선택자 패턴(클래스) c 마다 회전 비트 = 어느 시작 qubit (또는 상수) 인가' 표를 만든다. 회로 파일 시뮬레이션만.
Usage: uv run python src/inv_mux_table.py <file.kmx> --start L1 --end L2 [--shots 8192] [--sel q18,...]"""
import argparse, collections, pickle
import numpy as np, kickmix as km
ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("--shots", type=int, default=8192)
ap.add_argument("--start", type=int, required=True); ap.add_argument("--end", type=int, required=True)
ap.add_argument("--sel", default="q18,q20,q21,q23,q27"); ap.add_argument("--out")
a = ap.parse_args()
lines = [l.rstrip("\n") for l in open(a.kmx)]
full = km.Circuit("\n".join(lines)); regs = full.register_data; nq = full.num_qubits
body = [l for l in lines if l and not l.startswith(("REGISTER", "APPEND", "INFO"))]
S = a.shots; MAXX = 3 * (2**10 - 2) ** 2; rng = np.random.default_rng(7)
xs = np.concatenate([np.arange(1, 1025), rng.integers(1, MAXX + 1, S - 2048), np.arange(MAXX - 1023, MAXX + 1)]).astype(np.uint64)
sim = km.Simulator(batch_size=S, debug_print=False, counting_operations=False, seed=4); sim.clear_for_shot()
xq = [int(str(e)[1:]) for e in regs["x"]]
sim.write_across_shots(km.array([km.q(q) for q in xq]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
def rd(qs): return sim.read_across_shots(km.array([km.q(q) for q in qs])).astype(np.int64)
sim.do(km.Circuit("\n".join(body[:a.start])))
snap = rd(range(nq))  # nq x S
sel = [int(s[1:]) for s in a.sel.split(",")]
cls = np.zeros(S, dtype=np.int64)
for i, q in enumerate(sel): cls |= snap[q] << i
pos = a.start; recs = []
for z in range(a.start, a.end):
    l = body[z]
    if l.startswith("Z_POW") and " if " not in l and float(l.split()[2]) < 0.6:
        sim.do(km.Circuit("\n".join(body[pos:z]))); pos = z
        rq = int(l.split()[1][1:])
        recs.append((z, float(l.split()[2]), rd([rq])[0]))
print("classes:", collections.Counter(cls.tolist()).most_common())
res = []
for z, ang, bit in recs:
    row = {}
    for c in sorted(set(cls.tolist())):
        m = cls == c; b = bit[m]
        if b.min() == b.max(): row[c] = f"c{b[0]}"; continue
        hit = [q for q in range(nq) if np.array_equal(snap[q][m], b)]
        hitn = [q for q in range(nq) if np.array_equal(1 - snap[q][m], b)]
        row[c] = ("q%d" % hit[0]) if hit else (("~q%d" % hitn[0]) if hitn else "?")
    res.append((z, ang, row))
    print(f"{z} {np.log2(ang):6.1f} " + " ".join(f"{c}:{v}" for c, v in row.items()))
if a.out: pickle.dump(dict(snap=snap, cls=cls, recs=recs, xs=xs), open(a.out, "wb"))
