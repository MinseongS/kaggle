"""H1e: lookup 출력 qubit 을 줄 L1 에서 주소별로 바꿨을 때 (XOR 마스크) 주소별 max err/tol.
위상은 pass2 끝 (줄 LP) 에서 읽고, 이후 HMR 보정의 반회전 부호 모호성은 target 에 가까운 쪽으로 푼다
(phase_at.py 로 LP 이후 위상 = 최종 위상 ± 1/2 turn 확인). 회로 파일 시뮬레이션만.
Usage: uv run python src/inv_lut_flip.py <kmx> --l1 7700 --lp 16820 --lut lut.npz [--per 48] [--mode single|none] [--workers 10]"""
import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, 'data/verifiers')

MAXX = 3 * (2**10 - 2) ** 2


def keys_of(xs):
    xi = xs.astype(np.int64); bl = np.floor(np.log2(xi)).astype(np.int64) + 1; r = 22 - bl; m = xi << r
    return (((r & 1) << 7) | ((m >> 14) & 127)).astype(np.int64)


def sample_x(per, seed=0):
    """주소마다 per 개: 작은 x 전부 우선 + 비트길이별 버킷 양 끝 + 무작위."""
    rng = np.random.default_rng(seed)
    cand = [np.arange(1, 8192, dtype=np.int64)]
    for b in range(1, 23):
        lo, hi = 1 << (b - 1), min((1 << b) - 1, MAXX)
        if lo > MAXX: break
        if b >= 8:
            k = np.arange(128, dtype=np.int64); step = 1 << (b - 8)
            starts = lo + k * step
            ends = np.minimum(starts + step - 1, MAXX)
            ok = starts <= MAXX
            cand += [starts[ok], ends[ok], np.minimum(starts[ok] + step // 2, MAXX)]
    cand.append(rng.integers(1, MAXX + 1, 400000))
    xs = np.unique(np.concatenate(cand))
    key = keys_of(xs.astype(np.uint64))
    out = []
    for a in range(256):
        xa = xs[key == a]
        if len(xa) > per:
            pick = np.concatenate([xa[:per // 3], xa[-(per // 6):], rng.choice(xa[per // 3:len(xa) - per // 6], per - per // 3 - per // 6, replace=False)])
        else:
            pick = xa
        out.append(pick)
    return np.concatenate(out).astype(np.uint64)


def run(args):
    kmx, l1, lp, xs, masks_q, mask_bits = args  # mask_bits: (nmask_q, 256) per address XOR
    import kickmix as km
    from invsqrt import verify_submission_invsqrt as V
    lines = [l.rstrip("\n") for l in open(kmx)]
    full = km.Circuit("\n".join(lines)); regs = full.register_data
    body = [l for l in lines if l and not l.startswith(("REGISTER", "APPEND", "INFO"))]
    S = len(xs)
    sim = km.Simulator(batch_size=S, debug_print=False, counting_operations=False, seed=4); sim.clear_for_shot()
    xq = [int(str(e)[1:]) for e in regs["x"]]
    sim.write_across_shots(km.array([km.q(q) for q in xq]), ((xs[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1) == 1)
    sim.do(km.Circuit("\n".join(body[:l1])))
    key = keys_of(xs)
    if len(masks_q):
        cur = sim.read_across_shots(km.array([km.q(q) for q in masks_q])).astype(bool)
        new = cur ^ (mask_bits[:, key] == 1)
        sim.write_across_shots(km.array([km.q(q) for q in masks_q]), new)
    sim.do(km.Circuit("\n".join(body[l1:lp])))
    theta = np.array([V.half_turns_to_units(sim.read_shot_phase(i)) for i in range(S)], dtype=np.uint64)
    target, tol = V.reference_values(V.ProblemSpecInvSqrt.for_n_p(10), xs)
    d = (theta - target).view(np.int64)
    d2 = (theta - target + np.uint64(1 << 63)).view(np.int64)
    err = np.minimum(np.abs(d.astype(np.float64)), np.abs(d2.astype(np.float64)))
    ratio = err / tol.astype(np.float64)
    worst = np.full(256, 0.0); np.maximum.at(worst, key, ratio)
    return worst


def ref(V, xs):
    import inspect
    # reference_values(spec, xs) in verifier; find spec object
    spec = None
    for nm in dir(V):
        o = getattr(V, nm)
        if hasattr(o, 'max_x') and hasattr(o, 'shots_per_x'):
            spec = o; break
    if spec is None:
        for nm in dir(V):
            o = getattr(V, nm)
            if callable(o) and nm.lower().startswith(('spec', 'default_spec', 'benchmark')):
                try:
                    s = o()
                    if hasattr(s, 'max_x'): spec = s; break
                except Exception:
                    pass
    return V.reference_values(spec, xs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("kmx"); ap.add_argument("--l1", type=int, default=7700); ap.add_argument("--lp", type=int, default=16820)
    ap.add_argument("--lut", required=True); ap.add_argument("--per", type=int, default=48); ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--mode", default="single"); ap.add_argument("--out"); ap.add_argument("--masks")
    a = ap.parse_args()
    d = np.load(a.lut); outs = [int(q) for q in d['outs'] if int(q) > 3 and int(q) != 21]
    xs = sample_x(a.per)
    print("shots", len(xs), "outputs", len(outs), flush=True)
    tasks = [(a.kmx, a.l1, a.lp, xs, [], np.zeros((0, 256), dtype=np.int64))]
    if a.mode == "single":
        for q in outs:
            tasks.append((a.kmx, a.l1, a.lp, xs, [q], np.ones((1, 256), dtype=np.int64)))
    if a.mode == "masks":
        mk = np.load(a.masks); E = mk['E']; mouts = [int(q) for q in mk['outs']]; tags = list(mk['tags'])
        for j in range(E.shape[0]):
            qs = [mouts[i] for i in np.flatnonzero(E[j])]
            tasks.append((a.kmx, a.l1, a.lp, xs, qs, np.ones((len(qs), 256), dtype=np.int64)))
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(run, tasks))
    base = res[0]
    print(f"baseline: max ratio {base.max():.4f}, addresses >0.9: {(base > 0.9).sum()}, median {np.median(base):.3f}")
    W = np.array(res[1:]) if len(res) > 1 else np.zeros((0, 256))
    for i, q in enumerate(outs if a.mode == "single" else []):
        ok = W[i] <= 0.95
        print(f"flip q{q}: addresses with ratio<=0.95: {ok.sum():3d}/256; median ratio {np.median(W[i]):.3g}")
    if a.mode == "masks":
        for j in range(W.shape[0]):
            print(f"mask {j:2d} {tags[j]:6s}: addresses ratio<=0.95: {(W[j] <= 0.95).sum():3d}/256; median {np.median(W[j]):.3g}; max {W[j].max():.3g}")
    if a.out: np.savez(a.out, base=base, W=W, outs=np.array(outs), xs=xs)
