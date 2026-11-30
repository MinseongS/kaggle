"""H2: invsqrt 회로를 depth-0 조각으로 나눠 시뮬레이션하며 조각 경계마다 전체 qubit 상태를 스냅샷한다.
회로 파일을 데이터로 시뮬레이션만 한다 (공개 노트북 코드는 실행하지 않음).
출력 npz: bits (n_bound, nq, shots) packbits, xs, 조각별 정적 Toffoli/HMR/회전/라인 범위.
Usage: uv run python src/inv_ledger.py <file.kmx> <out.npz> [--chunk 60] [--shots 4096]"""
import argparse, re
import numpy as np, kickmix as km

ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("out")
ap.add_argument("--chunk", type=int, default=60); ap.add_argument("--shots", type=int, default=4096)
a = ap.parse_args()
lines = [l.rstrip("\n") for l in open(a.kmx)]
full = km.Circuit("\n".join(lines))
regs = full.register_data; nq = full.num_qubits
body = [l for l in lines if l and not l.startswith(("REGISTER", "APPEND", "INFO"))]
chunks, cur, depth, ranges, start = [], [], 0, [], 0
for i, l in enumerate(body):
    cur.append(l); op = l.split()[0]
    if op == "PUSH_CONDITION": depth += 1
    if op == "POP_CONDITION": depth -= 1
    if depth == 0 and len(cur) >= a.chunk:
        chunks.append(cur); ranges.append((start, i + 1)); start = i + 1; cur = []
if cur: chunks.append(cur); ranges.append((start, len(body)))
TOF = {"CCX", "CCZ", "CSWAP"}
stat = np.array([[sum(l.split()[0] in TOF for l in ch), sum(l.startswith("HMR") for l in ch),
                  sum(l.startswith("Z_POW") for l in ch), sum(l.startswith("R ") for l in ch)] for ch in chunks])
rng = np.random.default_rng(0)
MAXX = 3 * (2**10 - 2) ** 2
xs = np.concatenate([np.arange(1, 257), 4 ** np.arange(1, 11), 2 * 4 ** np.arange(0, 10),
                     rng.integers(1, MAXX + 1, a.shots - 256 - 20 - 256), np.arange(MAXX - 255, MAXX + 1)]).astype(np.uint64)
assert len(xs) == a.shots
sim = km.Simulator(batch_size=a.shots, debug_print=False, counting_operations=False, seed=1)
sim.clear_for_shot()
xr = km.array(list(regs["x"]))
sim.write_across_shots(xr, ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
ALL = km.array([km.q(i) for i in range(nq)])
snaps = [np.packbits(sim.read_across_shots(ALL), axis=1)]
for ch in chunks:
    sim.do(km.Circuit("\n".join(ch)))
    snaps.append(np.packbits(sim.read_across_shots(ALL), axis=1))
xq = [int(str(e)[1:]) for e in regs["x"]]
np.savez_compressed(a.out, bits=np.stack(snaps), xs=xs, stat=stat, ranges=np.array(ranges), xq=np.array(xq), shots=a.shots)
print("chunks", len(chunks), "nq", nq, "saved", a.out)
