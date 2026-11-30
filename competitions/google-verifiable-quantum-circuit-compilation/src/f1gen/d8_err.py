"""F1 M1 설계 D8 (짧은 root + 잔차 분할 + 나눗셈) 전 정의역 비트정확 오차 모형.

x -> e (선행 0 쌍 수), R = x << 2e in [2^20, 2^22),  y_true = 2^11/sqrt(R) in (1,2],  위상 = y * 2^(e-11).
root 폭 b: Q = isqrt(R >> 2(11-b)) in [2^(b-1), 2^b),  P = Q 2^(11-b),  h = R - P^2 in [0, 2^(12-b)(2Q+1)).
y = N/d,  d = 2Q+1 (b+1 비트),  N = 2^b (2 + 1/Q) g(h/P^2),  g(e) = (1+e)^(-1/2).
N = 2^(b+1) + U,  U(v,h) 는 h 를 (h_hi: 상위 m 비트, h_lo) 로 나눠 칸마다 minimax 1차: U ~ S(v,h_hi) + D(v,h_hi) h_lo.
 모드 'cell'  : S, D 를 칸마다 정확히 맞춘 뒤 양자화 (표 주소 v+h_hi).
 모드 'poly'  : S = S0(v)+S1(v)j+S2(v)j^2, D = D0(v)+D1(v)j  (j = h_hi), v 표 5개 + 작은 곱 (v 주소 b-1 비트).
양자화: U 절대 2^-fu (S 도 fu), D 는 fd 비트 (h_lo 단위 곱 후 fu 로 절단), 나눗셈 몫 K 비트 (floor), 위상 2^-L 절단(반올림).
"""
import argparse, math
import numpy as np

MAXX = 3 * (2**10 - 2) ** 2


def domain():
    x = np.arange(1, MAXX + 1, dtype=np.int64)
    bl = np.zeros_like(x)
    for i in range(23):
        bl += (x >> i) > 0
    e = (22 - bl) // 2
    R = x << (2 * e)
    return x, e, R


def run(b, m, mode='cell', fu=None, fd=None, K=28, L=37, rnd=True):
    x, e, R = domain()
    if b <= 11:
        s = 2 * (11 - b)
        Rb = R >> s
    else:
        Rb = R << (2 * (b - 11))
    Q = np.floor(np.sqrt(Rb.astype(np.float64))).astype(np.int64)
    Q = np.where(Q * Q > Rb, Q - 1, Q); Q = np.where((Q + 1) ** 2 <= Rb, Q + 1, Q)
    # h 는 정수 잔차 (b<=11: R 단위, b>11: Rb 단위), eps = h / P^2
    if b <= 11:
        P = Q << (11 - b); h = R - P * P; P2 = (P * P).astype(np.float64)
    else:
        h = Rb - Q * Q; P2 = (Q * Q).astype(np.float64)
    hb = int(np.ceil(np.log2(h.max() + 1)))
    lo_bits = hb - m
    hhi = h >> lo_bits; hlo = h & ((1 << lo_bits) - 1)
    d = 2 * Q + 1
    pscale = 2.0**(11 - b) if b <= 11 else 1.0
    Nf = lambda Qv, hv: 2.0**b * (2 + 1.0 / Qv) * (1 + hv / (Qv.astype(np.float64) * pscale) ** 2) ** -0.5
    Uf = lambda Qv, hv: Nf(Qv, hv) - 2.0**(b + 1)
    if fu is None: fu = 27 - b + 3
    v = Q - 2**(b - 1)
    nv = 2**(b - 1); nj = 2**m
    # 칸별 minimax 1차 (Chebyshev 2점 근사): 칸 = (v, j), h_lo in [0, 2^lo_bits)
    vv = np.arange(nv); Qc = vv + 2**(b - 1)
    W = 2**lo_bits
    S = np.zeros((nv, nj)); D = np.zeros((nv, nj))
    for j in range(nj):
        h0 = j * W
        a0, a1 = h0 + W * (0.5 - 0.5 * math.cos(math.pi / 4)), h0 + W * (0.5 + 0.5 * math.cos(math.pi / 4))
        u0, u1 = Uf(Qc, np.full(nv, a0)), Uf(Qc, np.full(nv, a1))
        Dj = (u1 - u0) / (a1 - a0)
        Sj = u0 - Dj * (a0 - h0)
        # minimax 보정: 볼록 함수 -> 끝점/중점 오차 균형 (Chebyshev 노드 근사로 충분)
        S[:, j] = Sj; D[:, j] = Dj
    if mode == 'poly' and nj > 1:
        jj = np.arange(nj, dtype=np.float64)
        Sp = np.zeros_like(S); Dp = np.zeros_like(D)
        for i in range(nv):
            Sp[i] = np.polyval(np.polyfit(jj, S[i], min(2, nj - 1)), jj)
            Dp[i] = np.polyval(np.polyfit(jj, D[i], 1), jj)
        S, D = Sp, Dp
    q = lambda a, f: np.round(a * 2.0**f) / 2.0**f
    Sq = q(S, fu)
    if fd is None: fd = fu + lo_bits  # D 를 h_lo 정수 단위로: D*h_lo 가 fu 해상도
    Dq = q(D, fd)
    U = Sq[v, hhi] + np.floor(Dq[v, hhi] * hlo * 2.0**fu) / 2.0**fu
    N = 2.0**(b + 1) + U
    y = np.floor(N / d * 2.0**K) / 2.0**K
    ph = y * 2.0**(e - 11)
    ph = np.floor(ph * 2.0**L + (0.5 if rnd else 0)) / 2.0**L
    t = 1.0 / np.sqrt(x.astype(np.float64))
    err = np.abs(ph - t) / (2.0**-24 * t)
    # 이상화 근사 오차만 (양자화 없음)
    Ui = S[v, hhi] + D[v, hhi] * hlo
    yi = (2.0**(b + 1) + Ui) / d
    erri = np.abs(yi * 2.0**(e - 11) - t) / (2.0**-24 * t)
    Ubits = math.ceil(math.log2(max(abs(U.min()), U.max()) + 1e-30)) + fu + 1
    Dmax = np.abs(Dq).max()
    Dbits = math.ceil(math.log2(Dmax)) + fd + 1 if Dmax > 0 else 0
    return dict(b=b, m=m, mode=mode, hbits=hb, lo=lo_bits, fu=fu, fd=fd, K=K, L=L,
                err=float(err.max()), err_x=int(x[np.argmax(err)]), ideal=float(erri.max()),
                U_bits=Ubits, D_bits=Dbits, div_width=b + 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--b', type=int, nargs='+', default=[13, 12, 11, 10])
    ap.add_argument('--m', type=int, nargs='+', default=None)
    ap.add_argument('--mode', default='cell')
    ap.add_argument('--fu', type=int, default=None); ap.add_argument('--fd', type=int, default=None)
    ap.add_argument('--K', type=int, default=28); ap.add_argument('--L', type=int, default=37)
    a = ap.parse_args()
    for b in a.b:
        for m in (a.m if a.m else [13 - b]):
            print(run(b, m, a.mode, a.fu, a.fd, a.K, a.L))
