"""F1 M1: kickmix 빌더 부품 실측 (Toffoli 수, 피크 qubit). 무작위 입력 시뮬레이션으로 평균 Toffoli 도 잰다."""
import kickmix as km, numpy as np

def measure(build, regs, nshots=256, seed=1):
    b = km.CircuitBuilder()
    rs = {n: b.create_quantum_register(w, name=n) for n, w in regs.items()}
    build(b, rs)
    c = b.finish_circuit()
    sim = km.Simulator(batch_size=nshots, counting_operations=True, seed=seed)
    sim.use_same_registers_as(c)
    rng = np.random.default_rng(seed)
    for n, w in regs.items():
        for s in range(nshots):
            sim.write_within_shot(n, s, int(rng.integers(0, 2**w)))
    sim.do(c)
    st = sim.operation_statistics()
    io = sum(regs.values())
    return dict(Q=c.num_qubits, extra=c.num_qubits - io, tof_static=c.operation_statistics().num_toffoli_like,
                tof_mean=st.num_toffoli_like / nshots)

if __name__ == '__main__':
    for n in (8, 14, 20, 27):
        print('iadd q', n, measure(lambda b, r: b.iadd(r['a'], target=r['t']), {'a': n, 't': n}))
        print('iadd ctl', n, measure(lambda b, r: b.iadd(r['a'], target=r['t'], control=r['c'][0]), {'a': n, 't': n, 'c': 1}))
        print('iadd const', n, measure(lambda b, r: b.iadd(0b1011011011011011011011011011 & (2**n-1), target=r['t']), {'t': n}))
    for aw, ow in ((7, 12), (8, 58), (8, 27), (6, 40)):
        tab = list(np.random.default_rng(0).integers(0, 2**ow, 2**aw).tolist())
        def bl(b, r, tab=tab):
            b.init_lookup(table=tab, address=r['a'], target=r['o'])
        def bld(b, r, tab=tab):
            b.init_lookup(table=tab, address=r['a'], target=r['o']); b.del_lookup(table=tab, address=r['a'], target=r['o'])
        print('lookup', aw, ow, measure(bl, {'a': aw, 'o': ow}), 'init+del', measure(bld, {'a': aw, 'o': ow}))
