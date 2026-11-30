"""H6: invsqrt lookup 블록을 함수 공간 SLP 로 추출하고 선형 중복 AND 를 찾는다. 회로 파일 시뮬레이션만.
각 CCX k 의 곱 p_k = c1·c2 (주소 key 의 256 점 함수). 검사:
  (1) 증분: p_k ∈ span(1, 주소 8비트, p_1..p_{k-1}) 이면 그 AND 는 선형으로 대체 가능 (단 저장 제약은 별도 확인)
  (2) 전체 랭크: span(1, a, p_1..p_K) 의 차원 vs K+9
  (3) 출력 37 개가 span(1, a, p) 안에 있는지 (추출 검증)
Usage: uv run python src/inv_lut_slp.py <kmx> L0 L1 --lut lut.npz [--out slp.npz]"""
import argparse, sys
import numpy as np, kickmix as km
sys.path.insert(0, 'src')
from inv_lut_flip import keys_of
ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("L0", type=int); ap.add_argument("L1", type=int)
ap.add_argument("--lut", required=True); ap.add_argument("--out")
a = ap.parse_args()
lines = [l.rstrip("\n") for l in open(a.kmx)]
full = km.Circuit("\n".join(lines)); regs = full.register_data; nq = full.num_qubits
body = [l for l in lines if l and not l.startswith(("REGISTER", "APPEND", "INFO"))]
MAXX = 3 * (2**10 - 2) ** 2; rng = np.random.default_rng(1); S = 8192
xs = rng.integers(1, MAXX + 1, S).astype(np.uint64); key = keys_of(xs)
sim = km.Simulator(batch_size=S, debug_print=False, counting_operations=False, seed=4); sim.clear_for_shot()
xq = [int(str(e)[1:]) for e in regs["x"]]
sim.write_across_shots(km.array([km.q(q) for q in xq]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
sim.do(km.Circuit("\n".join(body[:a.L0])))


def tt(v):
    lo = np.full(256, 2); hi = np.full(256, -1); np.minimum.at(lo, key, v); np.maximum.at(hi, key, v)
    return lo.astype(np.uint8) if (lo == hi).all() else None


class Span:
    def __init__(self):
        self.rows = []; self.piv = []
    def reduce(self, v):
        v = v.copy()
        for r, c in zip(self.rows, self.piv):
            if v[c]: v ^= r
        return v
    def add(self, v):
        w = self.reduce(v)
        nz = np.flatnonzero(w)
        if len(nz) == 0: return False
        self.rows.append(w); self.piv.append(int(nz[0])); return True


sp = Span()
sp.add(np.ones(256, dtype=np.uint8))
for i in range(8): sp.add(((np.arange(256) >> i) & 1).astype(np.uint8))
pos = a.L0; prods = []; redund = []; nonkey = 0
ccx = [i for i in range(a.L0, a.L1) if body[i].startswith("CCX") and " if " not in body[i]]
for n, i in enumerate(ccx):
    sim.do(km.Circuit("\n".join(body[pos:i]))); pos = i
    c1, c2, t = [int(x[1:]) for x in body[i].split()[1:4]]
    v = sim.read_across_shots(km.array([km.q(c1), km.q(c2)])).astype(np.int64)
    p = tt(v[0] & v[1])
    if p is None:
        nonkey += 1; continue
    prods.append(p)
    if not sp.add(p): redund.append((n, i, body[i]))
print(f"CCX {len(ccx)}, non-key products {nonkey}, key products {len(prods)}, span dim {len(sp.rows)} (= 9 + independent products)")
print(f"incrementally redundant ANDs (product already in span of earlier products + address + 1): {len(redund)}")
for r in redund[:20]: print("   ", r)
lut = np.load(a.lut); T = lut['T'] % 2; outs = [int(q) for q in lut['outs']]
bad = 0
for j, q in enumerate(outs):
    if q in (0, 1, 2, 3, 21): continue
    if sp.reduce(T[:, j].astype(np.uint8)).any(): bad += 1
print("outputs not in span(1,a,products):", bad)
if a.out: np.savez(a.out, P=np.array(prods))
