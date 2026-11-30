"""H1e: invsqrt 계수 테이블 lookup 블록의 사양 추출. 줄 L 시점의 각 qubit 이 '정규화 주소' 의 함수인지
(같은 주소 → 같은 값) 판정하고, 주소 = (bitlen 홀짝, 선행 1 다음 k 비트) 후보를 시험한다. 회로 파일 시뮬레이션만.
Usage: uv run python src/inv_lookup_spec.py <file.kmx> --lines 600,7700 [--k 7]"""
import argparse, collections
import numpy as np, kickmix as km
ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("--lines", required=True); ap.add_argument("--k", type=int, default=7)
ap.add_argument("--shots", type=int, default=16384)
a = ap.parse_args()
lines = [l.rstrip("\n") for l in open(a.kmx)]
full = km.Circuit("\n".join(lines)); regs = full.register_data; nq = full.num_qubits
body = [l for l in lines if l and not l.startswith(("REGISTER", "APPEND", "INFO"))]
S = a.shots; MAXX = 3 * (2**10 - 2) ** 2; rng = np.random.default_rng(1)
xs = np.concatenate([np.arange(1, 4097), rng.integers(1, MAXX + 1, S - 8192), np.arange(MAXX - 4095, MAXX + 1)]).astype(np.uint64)
sim = km.Simulator(batch_size=S, debug_print=False, counting_operations=False, seed=4); sim.clear_for_shot()
xq = [int(str(e)[1:]) for e in regs["x"]]
sim.write_across_shots(km.array([km.q(q) for q in xq]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
xi = xs.astype(np.int64)
bl = np.floor(np.log2(xi)).astype(np.int64) + 1          # bit length
r = 22 - bl
m = xi << r                                               # 22-bit normalized, top bit set
def key_of(k, par=True):
    mant = (m >> (21 - k)) & ((1 << k) - 1)
    return (((r & 1) << k) | mant) if par else mant
pos = 0
for L in [int(v) for v in a.lines.split(",")]:
    sim.do(km.Circuit("\n".join(body[pos:L]))); pos = L
    A = sim.read_across_shots(km.array([km.q(i) for i in range(nq)])).astype(np.int64)
    print(f"== line {L}: nonzero qubits {int(A.any(1).sum())}")
    for k in range(4, 10):
        for par in (True, False):
            key = key_of(k, par)
            fn = []
            for q in range(nq):
                if not A[q].any() or A[q].all(): continue
                # consistent function of key?
                v = A[q]
                mx = np.zeros(key.max() + 1, dtype=np.int64) - 1
                ok = True
                lo = np.full(key.max() + 1, 2); hi = np.full(key.max() + 1, -1)
                np.minimum.at(lo, key, v); np.maximum.at(hi, key, v)
                if (lo[hi >= 0] == hi[hi >= 0]).all(): fn.append(q)
            print(f"  k={k} parity={par}: qubits that are functions of key: {len(fn)} {fn}")
