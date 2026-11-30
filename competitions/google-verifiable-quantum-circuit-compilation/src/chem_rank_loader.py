"""H12: chem ANGLE_k loader 를 '상위 7비트 u 의 단항식 기저 + 하위 4비트 v 의 Möbius 계수 랭크' 구성으로 만든다.

f_k(a) (a < N_ADDR, 40 출력 비트) 를 a = 16u + v 로 나눠
    f_j(u, v) = g_{j,0}(u) XOR  XOR_{T != 0} v^T * g_{j,T}(u),   g_{j,T}(u) = XOR_{w subset T} f_j(u, w)
로 쓴다. u 의 유효값 {0..U-1} 은 비트 부분집합에 닫혀 있으므로 단항식 {x^S : S in 0..U-1} 이 그 위 함수의 기저다
(무게 >= 2 단항식 = 이전 단항식 x 변수 1 AND). T 마다 {g_{j,T}}_j 의 GF(2) 랭크 r_T 만큼 곱 v^T * h 가 필요하다.
총 AND = (U - 1 - 7) + (v 단항식 수) + sum_T r_T. 출력 조합은 CX (출력 체이닝), 기저 지움은 HMR + CZ (Toffoli 0).

표는 기존 (검증 통과) 회로가 유효 주소에서 싣는 값을 쓴다 (`outputs/h11/chem_probe.py` 의 words npy).
Usage: uv run python src/chem_rank_loader.py <template.kmb> <words.npy> <out.kmb> [--naddr 1220] [--lo 4]
"""
import argparse
import numpy as np
import kickmix as km

ap = argparse.ArgumentParser()
ap.add_argument('template'); ap.add_argument('words'); ap.add_argument('out')
ap.add_argument('--naddr', type=int, default=1220); ap.add_argument('--lo', type=int, default=4)
a = ap.parse_args()

tmpl = km.Circuit.from_file(a.template); regs = tmpl.register_data; NQ = tmpl.num_qubits
qid = lambda e: int(str(e)[1:])
sel = [qid(e) for e in regs['selection']]
J = len([k for k in regs if k.startswith('word_')])
words = [[qid(e) for e in regs[f'word_{j}']] for j in range(J)]
brot = len(words[0])
outq = [q for w in words for q in w]                     # 출력 비트 j = word j//brot, bit j%brot
M = len(outq)
pub = set(sel) | set(outq)
free = [q for q in range(128) if q not in pub]   # verifier 상한 128
nsel = len(sel); LO = a.lo; HI = nsel - LO
W = np.load(a.words)                                     # (2^nsel, J) 정수 단어
F = np.array([[(int(W[x, j // brot]) >> (j % brot)) & 1 for j in range(M)] for x in range(1 << nsel)], np.uint8)
U = (a.naddr + (1 << LO) - 1) >> LO                      # 유효 u 개수 (마지막 블록은 일부 don't-care: 템플릿 값 사용)
vq = sel[:LO]; uq = sel[LO:]

def rref(rows):
    """rows: list of np.uint8 vectors. 반환: 기저 인덱스 목록과, 각 row 를 기저 조합으로 쓰는 계수."""
    basis = []; piv = []; comb = []   # basis 는 축약된 벡터, comb 는 원래 row 인덱스 조합
    coef = []
    for i, r in enumerate(rows):
        v = r.copy(); c = np.zeros(len(rows), np.uint8); c[i] = 1
        for (p, bv, bc) in zip(piv, basis, comb):
            if v[p]: v ^= bv; c ^= bc
        if v.any():
            p = int(np.nonzero(v)[0][0])
            # 기존 기저에서 p 열 제거 (완전 축약)
            for k in range(len(basis)):
                if basis[k][p]: basis[k] ^= v; comb[k] ^= c
            basis.append(v); piv.append(p); comb.append(c)
    return basis, piv, comb

# u 기저: S in 0..U-1, 값 m_S(u) = [S subset u]
Ssets = list(range(U))
def moebius_coef(h):
    """함수 h (길이 U) 를 단항식 기저 계수로: c_S = XOR_{u subset S} h(u)."""
    c = np.zeros(U, np.uint8)
    for S in range(U):
        acc = 0; sub = S
        while True:
            acc ^= int(h[sub]);
            if sub == 0: break
            sub = (sub - 1) & S
        c[S] = acc
    return c

lines = []; ntof = 0
def CCX(c1, c2, t):
    global ntof; lines.append(f'CCX q{c1} q{c2} q{t}'); ntof += 1
def CX(c, t): lines.append(f'CX q{c} q{t}')

# 1) u 단항식 (무게 >= 2) 계산
fi = iter(free); mono = {0: None}
for i in range(HI): mono[1 << i] = uq[i]
order_u = []
for S in range(1, U):
    if S & (S - 1) == 0: continue
    hb = S.bit_length() - 1; Sp = S & ~(1 << hb)
    q = next(fi); CCX(mono[Sp], uq[hb], q); mono[S] = q; order_u.append((S, mono[Sp], uq[hb], q))

# 2) Möbius 계수 g_{j,T}
G = {}
for T in range(1 << LO):
    g = np.zeros((M, U), np.uint8)
    for w in range(1 << LO):
        if w & ~T: continue
        idx = np.arange(U) * (1 << LO) + w
        g ^= F[idx].T
    G[T] = g

# 3) v 단항식: 필요한 T (랭크 > 0, |T| >= 2)
vmono = {1 << i: vq[i] for i in range(LO)}
order_v = []
def get_v(T):
    if T in vmono: return vmono[T]
    hb = T.bit_length() - 1; Tp = T & ~(1 << hb)
    c1 = get_v(Tp); q = next(fi); CCX(c1, vq[hb], q); vmono[T] = q; order_v.append((T, c1, vq[hb], q)); return q
plan = {}
for T in range(1, 1 << LO):
    rows = [G[T][j] for j in range(M)]
    basis, piv, comb = rref(rows)
    if not basis: continue
    # 각 출력 j 의 g_{j,T} 를 기저 조합으로: rows[j] = XOR_k coef[j,k] basis[k]
    coefj = np.zeros((M, len(basis)), np.uint8)
    for j in range(M):
        v = rows[j].copy()
        for k, (p, bv) in enumerate(zip(piv, basis)):
            if v[p]: v ^= bv; coefj[j, k] = 1
        assert not v.any()
    plan[T] = (basis, coefj)
    get_v(T)

def load_h_into(h):
    """h (길이 U, 함수값) 를 u 기저 큐비트 하나에 만든다. (pivot, undo-ops) 반환."""
    c = moebius_coef(h)
    sup = [S for S in range(U) if c[S]]
    assert sup, 'zero function'
    nonconst = [S for S in sup if S != 0]
    assert nonconst, 'constant function needs no product'
    # pivot: 단항식 (작업 큐비트) 우선
    pv = max(nonconst, key=lambda S: (S & (S - 1) != 0, S))
    ops = []
    for S in nonconst:
        if S != pv: ops.append(f'CX q{mono[S]} q{mono[pv]}')
    if 0 in sup: ops.append(f'X q{mono[pv]}')
    return mono[pv], ops

# 4) 곱 v^T * h 를 출력 집합에 더한다 (출력 체이닝)
for T, (basis, coefj) in plan.items():
    vt = vmono[T]
    for k, h in enumerate(basis):
        targets = [outq[j] for j in range(M) if coefj[j, k]]
        if not targets: continue
        if h.all():                       # h = 1: 곱은 v^T 자체 → CX 만
            for t2 in targets: CX(vt, t2)
            continue
        pq, ops = load_h_into(h)
        lines.extend(ops)
        o = targets[0]
        for t2 in targets[1:]: CX(o, t2)
        CCX(vt, pq, o)
        for t2 in targets[1:]: CX(o, t2)
        lines.extend(reversed(ops))   # CX/X 는 자기 역원 → 역순으로 되돌림

# 5) g_{j,0} (v=0 항) 를 출력에 CX 로
for j in range(M):
    c = moebius_coef(G[0][j])
    for S in range(U):
        if not c[S]: continue
        if S == 0: lines.append(f'X q{outq[j]}')
        else: CX(mono[S], outq[j])

# 6) 지움: v 단항식, u 단항식 (역순), HMR + CZ
for (T, c1, c2, q) in reversed(order_v):
    lines.append(f'HMR q{q} b0'); lines.append(f'CZ q{c1} q{c2} if b0')
for (S, c1, c2, q) in reversed(order_u):
    lines.append(f'HMR q{q} b0'); lines.append(f'CZ q{c1} q{c2} if b0')

decl = []
for name in ['selection'] + [f'word_{j}' for j in range(J)]:
    pass
# 템플릿 레지스터 선언 재사용
import tempfile, os; tk = os.path.join(tempfile.gettempdir(), f'_tmpl_decl_{os.getpid()}.kmx')
tmpl.to_file(tk, format='kmx')
decl = [l.rstrip('\n') for l in open(tk) if l.startswith(('REGISTER', 'APPEND'))]
# 큐비트 수를 템플릿과 같게 (최대 id 사용 보장 불필요: num_qubits 는 사용된 최대 id+1)
txt = '\n'.join(decl + lines) + '\n'
c = km.Circuit(txt)
c.to_file(a.out, format='kmb' if a.out.endswith('.kmb') else 'kmx')
used_work = len(order_u) + len(order_v)
print(f'U={U} u-monomials={len(order_u)} v-monomials={len(order_v)} products={ntof - len(order_u) - len(order_v)} '
      f'total Toffoli={ntof} work used={used_work}/{len(free)} qubits={c.num_qubits}')
