"""H1e: lookup 블록 [L0, L1) 의 입출력 사양. 블록이 건드리는 qubit, 블록 전후 값이 바뀐 qubit, 주소 (bitlen 홀짝 + 가수 7비트)
별 출력 테이블을 뽑아 npz 로 저장한다. 회로 파일 시뮬레이션만.
Usage: uv run python src/inv_lookup_block.py <file.kmx> L0 L1 --out table.npz"""
import argparse, re
import numpy as np, kickmix as km
ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("L0", type=int); ap.add_argument("L1", type=int); ap.add_argument("--out")
a = ap.parse_args()
lines = [l.rstrip("\n") for l in open(a.kmx)]
full = km.Circuit("\n".join(lines)); regs = full.register_data; nq = full.num_qubits
body = [l for l in lines if l and not l.startswith(("REGISTER", "APPEND", "INFO"))]
blk = body[a.L0:a.L1]
qre = re.compile(r"\bq(\d+)\b")
touched = sorted(set(int(m) for l in blk for m in qre.findall(l)))
ops = {}
for l in blk: ops[l.split()[0]] = ops.get(l.split()[0], 0) + 1
print("ops", ops)
print("depth check: PUSH/POP balanced", ops.get("PUSH_CONDITION", 0) == ops.get("POP_CONDITION", 0))
# all x: one representative per (parity, mantissa7) plus many randoms to check functional dependence
MAXX = 3 * (2**10 - 2) ** 2; rng = np.random.default_rng(2)
S = 32768
xs = np.concatenate([np.arange(1, 2049), rng.integers(1, MAXX + 1, S - 4096), np.arange(MAXX - 2047, MAXX + 1)]).astype(np.uint64)
sim = km.Simulator(batch_size=S, debug_print=False, counting_operations=True, seed=4); sim.clear_for_shot()
xq = [int(str(e)[1:]) for e in regs["x"]]
sim.write_across_shots(km.array([km.q(q) for q in xq]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
ALL = km.array([km.q(i) for i in range(nq)])
sim.do(km.Circuit("\n".join(body[:a.L0])))
t0 = sim.operation_statistics().num_toffoli_like
A0 = sim.read_across_shots(ALL).astype(np.int64)
sim.do(km.Circuit("\n".join(blk)))
A1 = sim.read_across_shots(ALL).astype(np.int64)
print("avg toffoli in block", (sim.operation_statistics().num_toffoli_like - t0) / S)
chg = [q for q in range(nq) if not np.array_equal(A0[q], A1[q])]
print("touched", len(touched), "changed", len(chg), chg)
print("touched but restored:", [q for q in touched if q not in chg])
xi = xs.astype(np.int64); bl = np.floor(np.log2(xi)).astype(np.int64) + 1; r = 22 - bl; m = xi << r
key = ((r & 1) << 7) | ((m >> 14) & 127)
# inputs: qubits nonzero before block that are read in block
ins = [q for q in touched if A0[q].any()]
print("inputs (nonzero before, touched):", ins)
for q in ins:
    lo = np.full(256, 2); hi = np.full(256, -1); np.minimum.at(lo, key, A0[q]); np.maximum.at(hi, key, A0[q])
    print(f"  q{q} function of key: {(lo == hi).all()}  restored: {q not in chg}")
outs = [q for q in chg]
T = np.zeros((256, len(outs)), dtype=np.int64); okall = True
for j, q in enumerate(outs):
    lo = np.full(256, 2); hi = np.full(256, -1); np.minimum.at(lo, key, A1[q]); np.maximum.at(hi, key, A1[q])
    ok = (lo == hi).all(); okall &= ok
    if not ok: print(f"  out q{q} NOT a function of key (inputs changed in place?)")
    T[:, j] = lo
    if not ok:
        d = A1[q] ^ A0[q]; lo2 = np.full(256, 2); hi2 = np.full(256, -1); np.minimum.at(lo2, key, d); np.maximum.at(hi2, key, d)
        # is it a function of (key, some other input)? report which input qubits explain it
        expl = []
        for p in ins:
            k2 = key * 2 + A0[p]; lo3 = np.full(512, 2); hi3 = np.full(512, -1); np.minimum.at(lo3, k2, A1[q]); np.maximum.at(hi3, k2, A1[q])
            if (lo3[hi3 >= 0] == hi3[hi3 >= 0]).all(): expl.append(p)
        print(f"     out q{q}: xor-delta fn of key {(lo2 == hi2).all()}; fn of (key, q_p) for p in {expl}; equals some input? {[p for p in ins if np.array_equal(A1[q], A0[p])]}")
print("all outputs functions of key:", okall, "missing keys", int((np.bincount(key, minlength=256) == 0).sum()))
if a.out: np.savez(a.out, T=T, outs=np.array(outs), ins=np.array(ins), touched=np.array(touched))
