"""F1 M1 설계 D3 (subsegment-affine consuming) 의 전 정의역 비트정확 오차 모형.

m = x << r (22비트, 선행 1), p = r&1, h = r//2, seg = m 비트 20..14 (7), t_hi = 다음 k 비트, t_lo = 나머지 14-k 비트.
세그먼트 (p,seg) 마다 2차 적합 c0,c1,c2 (τ = t/2^14 ∈[0,1)).  부분구간 (t_hi) 에서 minimax 직선:
  d  = D0 + D1*τ0,   D0 = c1 + c2 w,  D1 = 2 c2           (τ0 = t_hi 2^-k, w = 2^-k)
  v0 = C0 + τ0*(c1 + c2 τ0),  C0 = c0 - c2 w^2/8 + 반올림 상수
계수는 fc 비트로 반올림, τ0 곱은 정확, v0 는 fv 비트로 절단, d 는 fd 비트로 절단 후 LSB=1 (홀수, 제자리 곱 가역).
Y = v0 + d*u (u = t_lo 2^-14, 정확).  위상 = 2^h * Y * 2^-11 의 2^-L 이상 비트만 회전 (절단, 반올림 상수는 C0 에 포함).
출력: max err/tol, 회전 수 (2^-4..2^-L 중 비-Clifford/T 위치).
"""
import argparse, numpy as np

MAXX = 3 * (2**10 - 2) ** 2


def fit(deg=2):
    coef = np.zeros((2, 128, deg + 1))
    for p in (0, 1):
        for s in range(128):
            a0 = 2**21 + s * 2**14; a1 = a0 + 2**14
            kk = np.arange(deg + 1)
            nodes = 0.5 * (a0 + a1) + 0.5 * (a1 - a0) * np.cos((2 * kk + 1) * np.pi / (2 * deg + 2))
            f = 2.0**11 / np.sqrt(nodes) * (np.sqrt(2) if p else 1.0)
            coef[p, s] = np.polyfit((nodes - a0) / 2**14, f, deg)[::-1]
    return coef


def run(k=4, fc=30, fv=28, fd=22, L=37, chunk=1 << 21, rnd=True):
    coef = fit()
    w = 2.0**-k
    q = lambda v, f: np.round(v * 2.0**f) / 2.0**f
    c0, c1, c2 = coef[..., 0], coef[..., 1], coef[..., 2]
    D0 = q(c1 + c2 * w, fc); D1 = q(2 * c2, fc)
    C1 = q(c1, fc); C2 = q(c2, fc)
    worst = 0.0; wx = 0; maxY = 0
    for s0 in range(1, MAXX + 1, chunk):
        x = np.arange(s0, min(s0 + chunk, MAXX + 1), dtype=np.int64)
        bl = np.zeros_like(x)
        for b in range(23):
            bl += (x >> b) > 0
        r = 22 - bl; m = x << r; p = r & 1; h = r >> 1
        seg = (m >> 14) & 127; t = m & (2**14 - 1)
        thi = t >> (14 - k); tlo = t & (2**(14 - k) - 1)
        tau0 = thi * w; u = tlo * 2.0**-14
        h_bias = 2.0**(-(L - 11)) / 2 if rnd else 0.0  # 위상 절단 반올림: 2^-L 절반을 Y 단위로 (h=0 기준)
        C0 = q(c0 - c2 * w * w / 8, fc)
        v0 = C0[p, seg] + tau0 * (C1[p, seg] + C2[p, seg] * tau0)
        v0 = np.floor(v0 * 2.0**fv) / 2.0**fv
        d = D0[p, seg] + D1[p, seg] * tau0
        d = np.floor(d * 2.0**fd) / 2.0**fd
        d = d + np.where((np.round(d * 2.0**fd).astype(np.int64) & 1) == 0, 2.0**-fd, 0.0)
        Y = v0 + d * u  # float64: v0 ~1 with 28 frac bits, d*u up to fd+14 frac bits -> 정밀도 경계 확인
        phase = Y * 2.0**(h - 11)
        # rotations on bits of weight >= 2^-L; add half-LSB rounding (h 별 상수는 v0 테이블에 넣을 수 있음: h 는 r 의 함수지만
        # 표 주소엔 p 만 있음 -> 회로에서는 denorm 후 상수 1 비트 반올림 덧셈으로 구현 가정)
        ph = np.floor(phase * 2.0**L + (0.5 if rnd else 0.0)) / 2.0**L
        target = 1.0 / np.sqrt(x.astype(np.float64))
        e = np.abs(ph - target) / (2.0**-24 * target)
        i = int(np.argmax(e))
        if e[i] > worst:
            worst, wx = float(e[i]), int(x[i])
    nrot = sum(1 for j in range(4, L + 1))
    return worst, wx, nrot


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=4); ap.add_argument('--fc', type=int, default=30)
    ap.add_argument('--fv', type=int, default=28); ap.add_argument('--fd', type=int, default=22)
    ap.add_argument('--L', type=int, default=37)
    a = ap.parse_args()
    w, wx, nr = run(a.k, a.fc, a.fv, a.fd, a.L)
    print(f'k={a.k} fc={a.fc} fv={a.fv} fd={a.fd} L={a.L}: max err/tol {w:.4f} at x={wx}, rotations {nr}')
