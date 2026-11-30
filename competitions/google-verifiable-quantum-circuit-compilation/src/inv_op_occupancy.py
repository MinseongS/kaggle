"""H11: invsqrt 회로의 '연산 단위' 점유 프로파일. 조건 블록 (PUSH_CONDITION if b .. POP) 을 연산마다 쪼갠
단일 연산 블록으로 바꿔 (블록 조건 비트를 블록 안에서 덮어쓰지 않는 경우만 — 검사함) 각 연산 직후 값이 0 이 아닌
qubit 집합 (샷 합집합) 을 기록한다. 회로 파일 시뮬레이션만.
Usage: uv run python src/inv_op_occupancy.py <kmx> <out.npz> [--shots 4096] [--seed 1] [--xs file.npy]"""
import argparse, re, numpy as np, kickmix as km
ap = argparse.ArgumentParser(); ap.add_argument('kmx'); ap.add_argument('out')
ap.add_argument('--shots', type=int, default=4096); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--xs')
a = ap.parse_args()
lines = [l.rstrip('\n') for l in open(a.kmx)]
full = km.Circuit('\n'.join(lines)); regs = full.register_data; nq = full.num_qubits
body = [l for l in lines if l and not l.startswith(('REGISTER', 'APPEND', 'INFO'))]
# 평탄화: 각 연산을 (조건 스택) 과 함께
ops = []; stack = []
for i, l in enumerate(body):
    t = l.split()
    if t[0] == 'PUSH_CONDITION':
        stack.append(l.split(' ', 1)[1]); continue
    if t[0] == 'POP_CONDITION':
        stack.pop(); continue
    # 조건 비트 덮어쓰기 검사
    for c in stack:
        cb = c.split()[-1]
        if re.search(r'\b%s\b' % cb, l) and t[0] in ('HMR', 'M', 'MR', 'BIT_INVERT', 'BIT_STORE0', 'BIT_STORE1') and l.split()[1 if t[0].startswith('BIT') else 2] == cb:
            raise SystemExit(f'condition bit {cb} written inside block at body line {i}: {l}')
    ops.append((i, list(stack), l))
S = a.shots
MAXX = 3 * (2**10 - 2) ** 2
if a.xs: xs = np.load(a.xs).astype(np.uint64); S = len(xs)
else:
    rng = np.random.default_rng(a.seed); xs = rng.integers(1, MAXX + 1, size=S).astype(np.uint64)
sim = km.Simulator(batch_size=S, debug_print=False, seed=a.seed); sim.clear_for_shot()
xq = [int(str(e)[1:]) for e in regs['x']]
sim.write_across_shots(km.array([km.q(q) for q in xq]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
allq = km.array([km.q(q) for q in range(nq)])
occ = np.zeros((len(ops), nq), bool)
decl = '\n'.join(l for l in lines if l.startswith(('REGISTER', 'APPEND')))
for k, (i, st, l) in enumerate(ops):
    txt = '\n'.join(['PUSH_CONDITION ' + c for c in st] + [l] + ['POP_CONDITION'] * len(st))
    sim.do(km.Circuit(txt))
    occ[k] = np.asarray(sim.read_across_shots(allq)).any(1)
np.savez_compressed(a.out, occ=occ, line=np.array([o[0] for o in ops]), depth=np.array([len(o[1]) for o in ops]))
c = occ.sum(1); print('ops', len(ops), 'nq', nq, 'max occ', c.max(), 'n(occ==nq)', int((c == nq).sum()), 'n(occ>=nq-1)', int((c >= nq - 1).sum()))
