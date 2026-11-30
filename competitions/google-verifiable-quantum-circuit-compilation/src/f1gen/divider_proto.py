"""F1 보정 실험 (I-16): 우리 emitter 의 '위상 즉시 적용 비복원 나눗셈' 비용 실측.
레지스터: d (n 비트, 홀수, 최상위 1), r (n+1 비트 2의 보수, 초기값 = N0), feed (K 비트, 몫 자리마다 1비트 소비).
자리 j: s = r 부호 -> z_pow(s) (위상) -> r <- 2r + f_j (재배선: s 는 history 로 빠짐) -> s ? r+=d : r-=d.
역방향: 모두 되돌림 (Bennett). 정확성: 작은 n 에서 고전 모형과 비교. 비용: Toffoli / 자리, Q.
adder: 'gidney' = kickmix iadd (n-1 ancilla), 'cuccaro' = 1 ancilla MAJ/UMA (2n Toffoli).
"""
import sys
from fractions import Fraction
import numpy as np
import kickmix as km


def cuccaro_add(b, a, t, anc):
    """t += a (len(a) == len(t)-1 이하 zero-extend), anc 1 qubit clean. MAJ/UMA ripple."""
    n = len(t)
    a = list(a) + [None] * (n - len(a))
    # 확장 비트가 None 이면 상수 0: 단순화를 위해 a 를 n-1 비트로 두고 최상위 carry 를 t[n-1] 로 흘림
    m = n - 1  # a 의 유효 길이 (zero-extend 1 bit)
    assert all(q is not None for q in a[:m])
    c = anc
    seq = []
    prev = c
    for i in range(m):
        # MAJ(prev, t[i], a[i]): carry -> a[i]
        b.cx(a[i], t[i]); b.cx(a[i], prev); b.ccx(prev, t[i], a[i])
        seq.append(prev); prev = a[i]
    b.cx(prev, t[m])  # 최상위 비트에 carry 반영 (t[m] += carry, 그 위 없음: mod 2^n)
    for i in reversed(range(m)):
        p = seq[i]
        # UMA(p, t[i], a[i])
        b.ccx(p, t[i], a[i]); b.cx(a[i], p); b.cx(p, t[i])


def build(n, K, adder='gidney', inverse=True, phase=True):
    b = km.CircuitBuilder()
    d = b.create_quantum_register(n, name='d')
    r = b.create_quantum_register(n + 1, name='r')
    feed = b.create_quantum_register(K, name='f')
    anc = b.alloc_qubits(1)[0] if adder == 'cuccaro' else None
    regs = list(r)
    hist = []

    def step(regs, j, fwd):
        if fwd:
            s = regs[n]
            if phase:
                b.z_pow(s, Fraction(2) ** -(j + 3))
            new = [feed[j]] + regs[:n]
            # s=0 -> subtract d: flip new, add d, flip
            for q in new:
                b.cx(s, q); b.x(q)
            if adder == 'gidney':
                b.iadd(d, target=km.array(new))
            else:
                cuccaro_add(b, d, new, anc)
            for q in new:
                b.cx(s, q); b.x(q)
            return new, s
        raise NotImplementedError

    states = []
    for j in range(K):
        states.append(regs)
        regs, s = step(regs, j, True)
        hist.append(s)
    if inverse:
        for j in reversed(range(K)):
            prev = states[j]
            s = prev[n]
            new = [feed[j]] + prev[:n]
            for q in new:
                b.cx(s, q); b.x(q)
            if adder == 'gidney':
                b.isub(d, target=km.array(new))
            else:
                # 역 cuccaro: 빼기 = flip-add-flip
                for q in new: b.x(q)
                cuccaro_add(b, d, new, anc)
                for q in new: b.x(q)
            for q in new:
                b.cx(s, q); b.x(q)
            if phase:
                b.z_pow(s, -Fraction(2) ** -(j + 3))
    if anc is not None:
        b.free(anc)
    return b.finish_circuit(), regs


def model(N0, F, d, n, K):
    r = N0; digits = []
    for j in range(K):
        s = 1 if r < 0 else 0
        digits.append(s)
        r = 2 * r + F[j]
        r = r + d if s else r - d
    return r, digits


def test(n=6, K=8, adder='gidney', shots=512, seed=0):
    rng = np.random.default_rng(seed)
    c, out = build(n, K, adder, inverse=False, phase=False)
    sim = km.Simulator(batch_size=shots, seed=seed)
    sim.use_same_registers_as(c)
    cases = []
    for s in range(shots):
        dv = int(rng.integers(2**(n - 1), 2**n)) | 1
        N0 = int(rng.integers(-dv, dv))
        F = [int(v) for v in rng.integers(0, 2, K)]
        sim.write_within_shot('d', s, dv)
        sim.write_within_shot('r', s, N0 & (2**(n + 1) - 1))
        sim.write_within_shot('f', s, sum(f << i for i, f in enumerate(F)))
        cases.append((dv, N0, F))
    sim.do(c)
    bad = 0
    for s, (dv, N0, F) in enumerate(cases):
        rr, dig = model(N0, F, dv, n, K)
        # 최종 r 은 out 큐빗들 (재배선) 에 있음: 직접 읽기
        bits = sim.read_across_shots(km.array(out))[:, s]
        val = sum(int(bv) << i for i, bv in enumerate(bits))
        if val != (rr & (2**(n + 1) - 1)):
            bad += 1
    return bad


if __name__ == '__main__':
    for ad in ('gidney', 'cuccaro'):
        print(ad, 'model mismatches (n=6,K=8):', test(adder=ad))
    for ad in ('gidney', 'cuccaro'):
        for n in (10, 13, 14):
            c, _ = build(n, 27, ad, inverse=True)
            st = c.operation_statistics()
            io = n + (n + 1) + 27
            print(f'{ad:8s} n={n} K=27 fwd+inv: Toffoli {st.num_toffoli_like}  per digit {st.num_toffoli_like/27:.1f}  Q {c.num_qubits} (io {io}, extra {c.num_qubits-io})')
