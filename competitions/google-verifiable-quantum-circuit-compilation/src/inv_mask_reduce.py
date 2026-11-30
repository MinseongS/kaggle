"""H1e: pass1 커널 마스크 기저를 '측정한 위상 피해' 로 GF(2) 축소한다 (v_i <- v_i ^ v_j 가 피해를 줄이면 교체).
피해 = 주소 몇 개의 표본 x 에서 max |Δphase| / tol (pass2 끝 위상, 반회전 모호성 해소). 회로 파일 시뮬레이션만.
축소 후 피해가 작은 순으로 = 계수 LSB 방향. Usage: uv run python src/inv_mask_reduce.py <kmx> <kernel.npz> --addrs 10,100,200 --out red.npz"""
import argparse, sys
import numpy as np, kickmix as km
sys.path.insert(0, 'data/verifiers'); sys.path.insert(0, 'src')
from invsqrt import verify_submission_invsqrt as V
from inv_lut_flip import keys_of
ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("kernel"); ap.add_argument("--addrs", default="10,100,200")
ap.add_argument("--l1", type=int, default=8480); ap.add_argument("--lp", type=int, default=16820); ap.add_argument("--per", type=int, default=96)
ap.add_argument("--sweeps", type=int, default=6); ap.add_argument("--out")
a = ap.parse_args()
kz = np.load(a.kernel); K = kz['K'].astype(np.uint8); outs = [int(q) for q in kz['outs']]
lines = [l.rstrip("\n") for l in open(a.kmx)]
full = km.Circuit("\n".join(lines)); regs = full.register_data
body = [l for l in lines if l and not l.startswith(("REGISTER", "APPEND", "INFO"))]
MAXX = 3 * (2**10 - 2) ** 2
allx = np.arange(1, MAXX + 1, dtype=np.uint64); key = keys_of(allx)
xs = []
for ad in [int(v) for v in a.addrs.split(",")]:
    xa = allx[key == ad]
    xs.append(xa[np.unique(np.linspace(0, len(xa) - 1, a.per).astype(int))])
xs = np.concatenate(xs); S = len(xs)
xq = [int(str(e)[1:]) for e in regs["x"]]
spec = V.ProblemSpecInvSqrt.for_n_p(10); target, tol = V.reference_values(spec, xs)
pre = km.Circuit("\n".join(body[:a.l1])); post = km.Circuit("\n".join(body[a.l1:a.lp]))
cache = {}


def phase(mask):
    k = mask.tobytes()
    if k in cache: return cache[k]
    sim = km.Simulator(batch_size=S, debug_print=False, counting_operations=False, seed=4); sim.clear_for_shot()
    sim.write_across_shots(km.array([km.q(q) for q in xq]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
    sim.do(pre)
    qs = [outs[i] for i in np.flatnonzero(mask)]
    if qs:
        cur = sim.read_across_shots(km.array([km.q(q) for q in qs])).astype(bool)
        sim.write_across_shots(km.array([km.q(q) for q in qs]), ~cur)
    sim.do(post)
    p = np.array([V.half_turns_to_units(sim.read_shot_phase(i)) for i in range(S)], dtype=np.uint64)
    cache[k] = p
    return p


base = phase(np.zeros(len(outs), dtype=np.uint8))


def dmg(mask):
    p = phase(mask)
    d = (p - base).view(np.int64).astype(np.float64); d2 = (p - base + np.uint64(1 << 63)).view(np.int64).astype(np.float64)
    dd = np.minimum(np.abs(d), np.abs(d2))
    return float((dd / tol.astype(np.float64)).max())


B = [K[i].copy() for i in range(K.shape[0])]
D = [dmg(v) for v in B]
for sw in range(a.sweeps):
    changed = 0
    order = np.argsort(D)[::-1]
    for i in order:
        for j in range(len(B)):
            if i == j: continue
            v = B[i] ^ B[j]
            dv = dmg(v)
            if dv < D[i] * 0.999:
                B[i] = v; D[i] = dv; changed += 1
    print(f"sweep {sw}: changed {changed}; damages sorted: {[f'{d:.3g}' for d in sorted(D)]}", flush=True)
    if not changed: break
idx = np.argsort(D)
if a.out: np.savez(a.out, E=np.array([B[i] for i in idx]), dmg=np.array([D[i] for i in idx]), outs=np.array(outs), tags=np.array([f"r{n}" for n in range(len(idx))]))
