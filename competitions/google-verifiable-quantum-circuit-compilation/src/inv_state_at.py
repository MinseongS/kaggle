"""H11: 평탄화된 연산 번호 (inv_op_occupancy 와 같은 순서) 들에서 전체 qubit 값을 스냅샷 (전 정의역 또는 표본).
Usage: uv run python src/inv_state_at.py <kmx> <out.npz> <op1,op2,...> [--xs xs.npy] [--shots N] [--seed s]
출력: snaps (n_op, nq, S) bool packbits(axis=2), xs"""
import argparse, numpy as np, kickmix as km
ap = argparse.ArgumentParser(); ap.add_argument('kmx'); ap.add_argument('out'); ap.add_argument('ops')
ap.add_argument('--xs'); ap.add_argument('--shots', type=int, default=4096); ap.add_argument('--seed', type=int, default=1)
a = ap.parse_args()
ops_s = open(a.ops[1:]).read().strip() if a.ops.startswith('@') else a.ops
want = sorted(int(v) for v in ops_s.split(','))
lines = [l.rstrip('\n') for l in open(a.kmx)]
full = km.Circuit('\n'.join(lines)); regs = full.register_data; nq = full.num_qubits
body = [l for l in lines if l and not l.startswith(('REGISTER', 'APPEND', 'INFO'))]
ops = []; stack = []
for l in body:
    t = l.split()
    if t[0] == 'PUSH_CONDITION': stack.append(l.split(' ', 1)[1]); continue
    if t[0] == 'POP_CONDITION': stack.pop(); continue
    ops.append('\n'.join(['PUSH_CONDITION ' + c for c in stack] + [l] + ['POP_CONDITION'] * len(stack)))
MAXX = 3 * (2**10 - 2) ** 2
if a.xs: xs = np.load(a.xs).astype(np.uint64)
else: xs = np.random.default_rng(a.seed).integers(1, MAXX + 1, size=a.shots).astype(np.uint64)
S = len(xs)
sim = km.Simulator(batch_size=S, debug_print=False, seed=a.seed); sim.clear_for_shot()
xq = [int(str(e)[1:]) for e in regs['x']]
sim.write_across_shots(km.array([km.q(q) for q in xq]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
allq = km.array([km.q(q) for q in range(nq)])
snaps = []; k = 0
for w in want:
    # 연산 w 직후 상태 (w 포함)
    if w + 1 > k:
        sim.do(km.Circuit('\n'.join(ops[k:w + 1]))); k = w + 1
    snaps.append(np.packbits(np.asarray(sim.read_across_shots(allq)).astype(bool), axis=1))
np.savez_compressed(a.out, snaps=np.array(snaps), ops=np.array(want), xs=xs)
print('saved', len(want), 'snapshots, S', S)
