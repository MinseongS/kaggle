"""pi-gauge 고정: 격자 단어 → 같은 벡터 (전역 부호 제외) 를 주는 다른 격자 단어로, 열마다 bit7^bit6 (g) 를 목표 패턴에 맞춘다.
변환 (θ→θ+π 와 부모 쪽 부호 전파) 은 단어를 w+128 / 256-w / 128-w 로 바꾸므로 격자와 LSB (코딩) 를 보존한다.
목표 g: 공개 해와 같게 (helper 패턴 또는 0; loader_v2.gauge_flags 가 검사)."""
import numpy as np
from chem_quant_eval import reconstruct_u_vectors


def gword(w):
    return ((w >> 7) ^ (w >> 6)) & 1


def regauge(words, edges, gtarget):
    """words (K,75) int, gtarget (K,75) {0,1}. 같은 벡터의 단어로 바꿔 g 를 맞춘다."""
    u = reconstruct_u_vectors(words / 128.0, edges).copy()
    K = len(u); out = np.zeros_like(words)
    for t in range(len(edges) - 1, -1, -1):
        p, q = edges[t]
        a = np.hypot(u[:, p], u[:, q])
        th = np.arctan2(u[:, q], u[:, p]) / np.pi
        w = np.rint(np.mod(th, 2.0) * 128).astype(np.int64) % 256
        deg = a < 1e-12
        w = np.where(deg, words[:, t], w)
        flip = gword(w) != gtarget[:, t]
        w = np.where(flip, (w + 128) % 256, w)
        a = np.where(flip, -a, a)
        out[:, t] = w
        u[:, p] = a; u[:, q] = 0.0
    return out


def check_same(w1, w2, edges):
    u1 = reconstruct_u_vectors(w1 / 128.0, edges); u2 = reconstruct_u_vectors(w2 / 128.0, edges)
    s = np.sign((u1 * u2).sum(1))[:, None]
    return np.abs(u1 - s * u2).max()
