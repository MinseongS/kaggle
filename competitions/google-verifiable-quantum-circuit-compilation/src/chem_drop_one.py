"""H13 1단계: 공개 chem loader 의 'CCX 하나 빼기 + 선형 보정 (CX)' 국소 탐색.

verifier 의 실제 검사 (scoreinfra/circuits.py recover_words_from_circuits): 회로 k 는 유효 주소 a < NADDR 에서
  정방향: z = batch_{k-1}(a) -> batch_k(a),  역방향: z = batch_k(a) -> batch_{k-1}(a)
이고 작업 qubit 0, 위상 0 이어야 한다. CCX i 를 지운 회로를 두 방향 모두 시뮬레이션해서, 보정 삽입점 P
(첫 HMR = 지움 구간 시작) 에서 z 의 차이 E 가 그 시점 비-z qubit 함수들 (+상수) 의 선형결합 Φ 로
두 방향 동시에 맞춰지고 비-z qubit 값이 원래와 같으면 (지움 단계의 CZ 보정이 그대로 유효) 후보.
후보는 CX 보정을 넣어 회로를 만들고 두 방향 + 작업 qubit + 위상을 다시 확인한다.
Usage: uv run python src/chem_drop_one.py <dfthcsos_dir> <k> <batches_dir> [--out cand.kmb] [--naddr 1220]
batches_dir: outputs/research/h12/batch_k{k}.npy (seq_probe.py 출력)
"""
import argparse, os, tempfile
import numpy as np
import kickmix as km

ap = argparse.ArgumentParser()
ap.add_argument('d'); ap.add_argument('k', type=int); ap.add_argument('bd')
ap.add_argument('--out'); ap.add_argument('--naddr', type=int, default=1220); ap.add_argument('--shots', type=int, default=4)
a = ap.parse_args()
NA = a.naddr; k = a.k
c0 = km.Circuit.from_file(f'{a.d}/angle_k_{k}.kmb')
tk = os.path.join(tempfile.gettempdir(), f'_d1_{os.getpid()}.kmx'); c0.to_file(tk, format='kmx')
lines = [l.rstrip('\n') for l in open(tk)]
decl = [l for l in lines if l.startswith(('REGISTER', 'APPEND'))]
body = [l for l in lines if l and not l.startswith(('REGISTER', 'APPEND', 'INFO'))]
regs = c0.register_data; qid = lambda e: int(str(e)[1:])
sel = [qid(e) for e in regs['selection']]; words = [[qid(e) for e in regs[f'word_{j}']] for j in range(5)]
zq = [q for w in words for q in w]; zset = set(zq)
NQ = 128
B_prev = np.load(f'{a.bd}/batch_k{k-1}.npy')[:NA] if k > 0 else np.zeros((NA, 5), np.int64)
B_cur = np.load(f'{a.bd}/batch_k{k}.npy')[:NA]
P = next(i for i, l in enumerate(body) if l.startswith('HMR'))
REP = a.shots
addr = np.tile(np.arange(NA, dtype=np.int64), REP)

def zbits(batch):
    t = np.tile(batch, (REP, 1))
    return np.array([(t[:, j // 8] >> (j % 8)) & 1 for j in range(40)], bool)

def run(bl, zinit, upto=None):
    sim = km.Simulator(batch_size=len(addr), debug_print=False, seed=11, counting_operations=True); sim.clear_for_shot()
    sim.write_across_shots(km.array([km.q(q) for q in sel]), ((addr[None, :] >> np.arange(len(sel))[:, None]) & 1).astype(bool))
    sim.write_across_shots(km.array([km.q(q) for q in zq]), zbits(zinit))
    body_ = bl if upto is None else bl[:upto]
    sim.do(km.Circuit('\n'.join(decl + body_)))
    V = np.asarray(sim.read_across_shots(km.array([km.q(q) for q in range(NQ)]))).astype(np.uint8)
    ph = np.asarray(sim.read_phase_flipped_across_shots()) if upto is None else None
    st = sim.operation_statistics().num_toffoli_like / len(addr)
    return V, ph, st

# 원래 회로 스냅샷 (P 시점), 두 방향
Vf0, _, _ = run(body, B_prev, P)
Vr0, _, _ = run(body, B_cur, P)
nonz = [q for q in range(NQ) if q not in zset]
# 보정에 쓸 수 있는 함수: P 시점 비-z qubit (두 방향 값 쌍) + 상수
avail = [q for q in nonz if Vf0[q].any() or Vr0[q].any()]
Mf = np.vstack([Vf0[avail], np.ones((1, Vf0.shape[1]), np.uint8)])
Mr = np.vstack([Vr0[avail], np.ones((1, Vr0.shape[1]), np.uint8)])
Mstack = np.hstack([Mf[:, :NA], Mr[:, :NA]])  # 샷 반복 중 첫 회만 (결정적이어야 함)

def solve(Mrows, target):
    """target (길이 L) 가 Mrows (n x L) 행의 GF(2) 선형결합인지; 계수 반환 또는 None."""
    n = Mrows.shape[0]
    A = np.concatenate([Mrows.T, target[:, None]], axis=1).astype(np.uint8)  # L x (n+1)
    r = 0; piv = []
    for c in range(n):
        p = np.nonzero(A[r:, c])[0]
        if len(p) == 0: continue
        p = p[0] + r; A[[r, p]] = A[[p, r]]
        nz = np.nonzero(A[:, c])[0]; nz = nz[nz != r]; A[nz] ^= A[r]; piv.append(c); r += 1
        if r == A.shape[0]: break
    if A[r:, n].any(): return None
    x = np.zeros(n, np.uint8)
    for i, c in enumerate(piv): x[c] = A[i, n]
    return x

ccx_idx = [i for i in range(P) if body[i].startswith('CCX')]
print(f'k={k} CCX before P: {len(ccx_idx)}  avail fix funcs {len(avail)}', flush=True)
found = []; n_same = 0; n_solve_fail = 0; rank_fail = []
for i in ccx_idx:
    bl = body[:i] + body[i + 1:]
    Vf, _, _ = run(bl, B_prev, P - 1)
    Vr, _, _ = run(bl, B_cur, P - 1)
    if (Vf[nonz] != Vf0[nonz]).any() or (Vr[nonz] != Vr0[nonz]).any():
        continue
    n_same += 1
    Ef = Vf[zq] ^ Vf0[zq]; Er = Vr[zq] ^ Vr0[zq]
    ok = True; fixes = []
    for j in range(40):
        tgt = np.concatenate([Ef[j, :NA], Er[j, :NA]])
        if not tgt.any(): continue
        x = solve(Mstack, tgt)
        if x is None: ok = False; n_solve_fail += 1; break
        fixes.append((j, x))
    if not ok: continue
    # 회로 만들기: P-1 위치 (CCX 하나 빠짐) 에 CX 보정
    fx = []
    for j, x in fixes:
        for t, q in enumerate(avail):
            if x[t]: fx.append(f'CX q{q} q{zq[j]}')
        if x[-1]: fx.append(f'X q{zq[j]}')
    nb = bl[:P - 1] + fx + bl[P - 1:]
    Vf, phf, stf = run(nb, B_prev); Vr, phr, _ = run(nb, B_cur)
    work = [q for q in range(NQ) if q not in zset and q not in sel]
    zf = sum(Vf[zq[j]].astype(np.int64) << (j % 8) for j in range(40)) if False else None
    def words_of(V):
        return np.stack([sum(V[zq[j * 8 + b]].astype(np.int64) << b for b in range(8)) for j in range(5)], 1)
    good = (np.array_equal(words_of(Vf), np.tile(B_cur, (REP, 1))) and np.array_equal(words_of(Vr), np.tile(B_prev, (REP, 1)))
            and not Vf[work].any() and not Vr[work].any() and not phf.any() and not phr.any())
    print(f'  candidate drop line {i}: {body[i]}  fixes {len(fx)} CX  -> full check {good}  toffoli {stf:.2f}', flush=True)
    if good:
        found.append(i)
        if a.out and len(found) == 1:
            km.Circuit('\n'.join(decl + nb)).to_file(a.out, format='kmb')
print(f'k={k} done: {len(found)} droppable CCX (non-z unchanged {n_same}, linear-fix fail {n_solve_fail})', flush=True)
