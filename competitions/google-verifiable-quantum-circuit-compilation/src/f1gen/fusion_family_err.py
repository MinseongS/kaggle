"""F1 M1: root 폭 b 에 따른 fusion 계열의 근사 오차 하한 (이상화: 나눗셈·표 양자화 없음).
norm = x << 2e (선행 쌍 정규화, [2^20,2^22)), Q = isqrt(norm << 2(b-11)), h = norm<<2(b-11) - Q^2 in [0, 2Q].
1/sqrt(N) = (1/Q) * g(h/Q^2),  g(e) = (1+e)^-1/2.  Q 마다 h 에 대해 차수 k 다항식 minimax (Chebyshev 근사) -> 최대 상대오차.
상대오차를 tol (2^-24) 단위로 출력. (h 에 대해 1차 = 공개 Q46 의 C(v)·q 보정, 2차 = 곱 하나 추가)
"""
import numpy as np

def worst(b, k):
    # 상대오차는 Q 와 h/Q^2 범위에만 의존: e in [0, 2/Q], 연속 근사로 계산 (정수 h 격자 무시: 최악 근사)
    Qs = np.arange(2**(b - 1), 2**b)
    emax = (2 * Qs + 1) / Qs.astype(float)**2
    w = 0.0
    for Q, em in zip(Qs[::max(1, len(Qs) // 512)], emax[::max(1, len(Qs) // 512)]):
        e = np.linspace(0, em, 400)
        g = (1 + e) ** -0.5
        nodes = 0.5 * em * (1 - np.cos((2 * np.arange(k + 1) + 1) * np.pi / (2 * k + 2)))
        c = np.polyfit(nodes, (1 + nodes) ** -0.5, k)
        err = np.abs(np.polyval(c, e) - g) / g
        w = max(w, err.max())
    return w / 2**-24

if __name__ == '__main__':
    for b in range(10, 16):
        print(b, ' '.join(f'k={k}: {worst(b, k):8.4f}' for k in (1, 2)))
