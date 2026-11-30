"""H2/H1: invsqrt 회로의 연산 단위 정보 폭 (GF(2) 랭크) 프로파일.
각 depth-0 연산(조건 블록은 통째) 직후, 스크래치 비트 중 (상수, x 의 아핀함수) 로 설명되지 않는 독립 비트 수 =
rank([1; x; scratch]) - rank([1; x]) 를 샘플 x 위에서 계산한다. CX/X 는 비용 0 이므로 이 랭크의 최대값 + 22 가
(같은 Toffoli 수로) 필요한 qubit 수의 하한 겸 선형 재부호화 시 달성 가능한 값의 후보다.
Usage: uv run python src/inv_oprank.py <file.kmx> <out.npz> [--shots 2048] [--lo L --hi H (본문 줄 범위만 연산단위, 밖은 큰 조각)]"""
import argparse
import numpy as np, kickmix as km

ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("out")
ap.add_argument("--shots", type=int, default=2048); ap.add_argument("--lo", type=int, default=0); ap.add_argument("--hi", type=int, default=10**9)
ap.add_argument("--coarse", type=int, default=400); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
lines = [l.rstrip("\n") for l in open(a.kmx)]
full = km.Circuit("\n".join(lines)); regs = full.register_data; nq = full.num_qubits
body = [l for l in lines if l and not l.startswith(("REGISTER", "APPEND", "INFO"))]
units, cur, depth, starts, st = [], [], 0, [], 0
for i, l in enumerate(body):
    cur.append(l); op = l.split()[0]
    if op == "PUSH_CONDITION": depth += 1
    if op == "POP_CONDITION": depth -= 1
    fine = a.lo <= i < a.hi
    if depth == 0 and (fine or len(cur) >= a.coarse):
        units.append(cur); starts.append(st); st = i + 1; cur = []
if cur: units.append(cur); starts.append(st)
rng = np.random.default_rng(a.seed)
MAXX = 3 * (2**10 - 2) ** 2
S = a.shots
xs = np.concatenate([np.arange(1, 129), rng.integers(1, MAXX + 1, S - 256), np.arange(MAXX - 127, MAXX + 1)]).astype(np.uint64)
sim = km.Simulator(batch_size=S, debug_print=False, counting_operations=False, seed=1 + a.seed)
sim.clear_for_shot()
xq = [int(str(e)[1:]) for e in regs["x"]]
xr = km.array([km.q(q) for q in xq])
sim.write_across_shots(xr, ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
scr = [q for q in range(nq) if q not in set(xq)]
SC = km.array([km.q(q) for q in scr])


def toint(arr):
    pk = np.packbits(arr.astype(np.uint8), axis=1); return [int.from_bytes(r.tobytes(), "big") for r in pk]


def reduce_basis(rows):
    piv = {}
    for v in rows:
        while v:
            h = v.bit_length() - 1
            if h in piv: v ^= piv[h]
            else: piv[h] = v; break
    return piv


base = reduce_basis(toint(np.ones((1, S))) + toint(((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1)))


def srank(bits):
    piv = dict(base); r = 0
    for v in toint(bits):
        while v:
            h = v.bit_length() - 1
            if h in piv: v ^= piv[h]
            else: piv[h] = v; r += 1; break
    return r


ranks, live = [], []
for u in units:
    sim.do(km.Circuit("\n".join(u)))
    b = sim.read_across_shots(SC)
    ranks.append(srank(b)); live.append(int(b.any(1).sum()))
ranks = np.array(ranks); live = np.array(live)
np.savez(a.out, ranks=ranks, live=live, starts=np.array(starts), sizes=np.array([len(u) for u in units]))
print("units", len(units), "max rank", ranks.max(), "count rank==max", int((ranks == ranks.max()).sum()))
for r in range(ranks.max(), ranks.max() - 3, -1):
    idx = np.flatnonzero(ranks >= r)
    print(f"rank>={r}: {len(idx)} units, body lines {[int(starts[i]) for i in idx[:12]]}{'...' if len(idx) > 12 else ''}")
