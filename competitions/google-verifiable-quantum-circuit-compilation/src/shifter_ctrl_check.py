"""H1c: 추상 시프터 망의 각 CSWAP 제어가 '구현 가능' 한지: 관심 경우 (두 피연산자 값이 다른 경우: 데이터 vs 0, L vs 0 등)
에서의 발화 패턴이 정적 b-함수 기저 (줄 92 시점 온도계 등 16개 + 상수) 의 GF(2) span 안에 (관심 경우로 제한해서) 있는지.
Usage: uv run python src/shifter_ctrl_check.py net.json"""
import json, sys
import numpy as np
G = ["1111111111111111111110", "1111111111111100000000", "1111111111111000000000", "1111111111110000000000", "1111111111100000000000",
     "1111111111000000000000", "1111111110000000000000", "1111111100000000000000", "1111111000000000000000", "1111110000000000000000",
     "1111100000000000000000", "1111000000000000000000", "1110000000000000000000", "1100000000000000000000", "0000001111111100000000",
     "1000000000000000000000", "1" * 22]
B = np.array([[int(c) for c in g] for g in G], dtype=np.uint8)  # rows over b=1..22


def rk(M):
    M = M.copy() % 2; r = 0
    for c in range(M.shape[1]):
        if r == M.shape[0]: break
        p = np.flatnonzero(M[r:, c])
        if len(p) == 0: continue
        p = p[0] + r; M[[r, p]] = M[[p, r]]; nz = np.flatnonzero(M[:, c]); nz = nz[nz != r]; M[nz] ^= M[r]; r += 1
    return r


def load_state(kmx="outputs/research/h6/pr.kmx", L=92, per=24):
    import kickmix as km
    lines = [l.rstrip("\n") for l in open(kmx)]
    full = km.Circuit("\n".join(lines)); nq = full.num_qubits
    body = [l for l in lines if l and not l.startswith(("REGISTER", "APPEND", "INFO"))]
    rng = np.random.default_rng(0); xs = []; bs = []
    for b in range(1, 23):
        lo, hi = 1 << (b - 1), (1 << b) - 1
        v = rng.integers(lo, hi + 1, per); xs += list(v); bs += [b] * per
    xs = np.array(xs, dtype=np.uint64); bs = np.array(bs)
    sim = km.Simulator(batch_size=len(xs), debug_print=False, counting_operations=False, seed=1); sim.clear_for_shot()
    sim.write_across_shots(km.array([km.q(q) for q in range(22)]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
    sim.do(km.Circuit("\n".join(body[:L])))
    A = sim.read_across_shots(km.array([km.q(i) for i in range(nq)])).astype(np.uint8)
    return np.concatenate([A, np.ones((1, A.shape[1]), dtype=np.uint8)], 0), bs


STATE = None


def check(net, W=22, verbose=False):
    global STATE
    if STATE is None: STATE = load_state()
    A, bs = STATE
    arrs = {}
    for b in range(1, W + 1):
        a = [0] * W
        for k in range(b - 1): a[k] = ('d', k)
        a[b - 1] = 'L'
        arrs[b] = a
    bad = 0
    for t, (pq, fs) in enumerate(net):
        p, q = pq
        care = [b for b in range(1, W + 1) if arrs[b][p] != arrs[b][q]]
        if care:
            colm = np.isin(bs, care)
            Bc = A[:, colm]; v = np.array([1 if b in fs else 0 for b in bs[colm]], dtype=np.uint8)
            ok = rk(np.concatenate([Bc, v[None]], 0)) == rk(Bc)
            if not ok:
                bad += 1
                if verbose: print(f"step {t} pair {pq}: care {care} fire {[b for b in care if b in fs]} NOT in span")
        for b in fs:
            arrs[b][p], arrs[b][q] = arrs[b][q], arrs[b][p]
    return bad


if __name__ == "__main__":
    net = json.load(open(sys.argv[1]))["net"]
    print("steps", len(net), "unimplementable controls:", check(net, verbose=True))
