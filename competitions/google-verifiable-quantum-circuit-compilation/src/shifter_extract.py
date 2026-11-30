"""H1c: 공개 invsqrt 정규화 시프터 [L0,L1) 의 CSWAP 열을 (쌍, 발화 경우 집합) 으로 추출하고 추상 모형에서 재생 검증.
경우 b = bitlen (1..22). 데이터 비트 k (x 의 k 번째 비트, k < b-1) 의 최종 위치가 k + 22 - b 인지 확인 (위치 = x qubit 번호).
CX 로 인한 데이터 이동은 없다고 가정하고 검증한다 (재생이 맞으면 가정 성립). 회로 파일 시뮬레이션만.
Usage: uv run python src/shifter_extract.py <kmx> L0 L1 --out net.json"""
import argparse, json
import numpy as np, kickmix as km
ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("L0", type=int); ap.add_argument("L1", type=int); ap.add_argument("--out")
a = ap.parse_args()
lines = [l.rstrip("\n") for l in open(a.kmx)]
full = km.Circuit("\n".join(lines)); nq = full.num_qubits
body = [l for l in lines if l and not l.startswith(("REGISTER", "APPEND", "INFO"))]
xs = np.array([(1 << (b - 1)) for b in range(1, 23)], dtype=np.uint64)  # one shot per bitlen
S = len(xs)
sim = km.Simulator(batch_size=S, debug_print=False, counting_operations=False, seed=1); sim.clear_for_shot()
sim.write_across_shots(km.array([km.q(q) for q in range(22)]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
sim.do(km.Circuit("\n".join(body[:a.L0])))
pos = a.L0; net = []
for i in range(a.L0, a.L1):
    if body[i].startswith("CSWAP"):
        sim.do(km.Circuit("\n".join(body[pos:i]))); pos = i
        c, p, q = [int(x[1:]) for x in body[i].split()[1:4]]
        v = sim.read_across_shots(km.array([km.q(c)])).astype(int)[0]
        net.append(((p, q), [b for b in range(1, 23) if v[b - 1]]))
# abstract replay: cells 0..21 hold ('d',k) / ('L',) / 0
ok = True
for b in range(1, 23):
    arr = [0] * 22
    for k in range(b - 1): arr[k] = ('d', k)
    arr[b - 1] = ('L',)
    for (p, q), fs in net:
        if b in fs: arr[p], arr[q] = arr[q], arr[p]
    for k in range(b - 1):
        if arr[k + 22 - b] != ('d', k): ok = False
    if arr[21] != ('L',) and b > 0:
        pass
print("CSWAP", len(net), "abstract replay matches shift:", ok)
lead_moves = sum(1 for (p, q), fs in net)  # informational
if a.out: json.dump(dict(net=[[list(pq), fs] for pq, fs in net]), open(a.out, "w"))
