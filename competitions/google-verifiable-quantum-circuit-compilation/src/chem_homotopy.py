"""H4: 공개 C44 격자에서 B 축소 (B143→B135) 호모토피. rho 홀수는 앞 8개, 짝수는 뒤 8개 벡터를 제거하면 남은 행의 주소가
16 의 배수만큼만 이동해 블록 코드가 유지된다 (재코딩 220/81000 단어). 제거할 벡터의 w 를 alpha 단계로 0 까지 줄이며
(w,W) 마스크 재적합 + 격자 LS (Babai 행 이동, 코드 이동, 단일 단어) 로 수리 → 행 제거 → LS.
Usage: uv run python src/chem_homotopy.py --tag H135 [--stages 0.75,0.5,0.25,0] [--sweeps 4] [--minutes 150]"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from chem_qat import PUB, OUT, N, project_words, load_inputs
from chem_cont_opt import setup, Metrics, GAP_FLOOR
from chem_lattice_ls import State, babai_sweep, code_sweep
torch.set_default_dtype(torch.float64)


def refit_masked(M, st, mask, tgt, iters=40, log=print):
    R, B, C = st.w.shape
    u = torch.tensor(st.U.reshape(R, B, N))
    w = torch.tensor(st.w.copy(), requires_grad=True); W = torch.tensor(st.W.copy(), requires_grad=True)
    mk = torch.tensor(mask[:, :, None].astype(np.float64))
    w.register_hook(lambda g: g * mk)
    opt = torch.optim.LBFGS([w, W], lr=1, max_iter=20, history_size=30, line_search_fn="strong_wolfe")
    tg = GAP_FLOOR + 3e-4
    for mu in (1e4, 1e5, 1e6, 1e7):
        for _ in range(iters // 4):
            def closure():
                opt.zero_grad(); m = M(u, w, W)
                loss = m["leff"] + mu * (torch.relu(m["e2"] - tgt) ** 2 + torch.relu(tg - m["gap"]) ** 2)
                loss.backward(); return loss
            opt.step(closure)
    return w.detach().numpy(), W.detach().numpy()


def ls_sweeps(st, M, mask, nsw, nu, tgt, codes, L, deadline, t0):
    for s in range(nsw):
        if time.time() > deadline:
            break
        ms, ts, ds = st.candidates(); sc = st.screen(ms, ts, ds, nu)
        order = np.argsort(sc); order = order[sc[order] < 0][:4000]
        acc = 0
        for i in order:
            if st.exact_move(ms[i], ts[i], ds[i], nu, apply=True) < 0:
                acc += 1
        acc += babai_sweep(st, nu, L, deadline)
        acc += code_sweep(st, nu, codes, L, deadline)
        st.set(st.q, st.w, st.W)
        m0 = st.metrics()
        tg = max(tgt, m0["e2"])
        w2, W2 = refit_masked(M, st, mask, tg)
        st.set(st.q, w2, W2); m1 = st.metrics()
        L(f"   sweep {s}: acc {acc} e2={m0['e2']:.6f}->{m1['e2']:.6f} leff={m1['leff']:.5f} gap={m1['gap']:.6f} nu={nu:.3g} {time.time()-t0:.0f}s")
        if m1["e2"] > tgt + 2e-5:
            nu *= 1.5
    return nu


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True)
    ap.add_argument("--stages", default="0.75,0.5,0.25,0"); ap.add_argument("--sweeps", type=int, default=4)
    ap.add_argument("--final_sweeps", type=int, default=40); ap.add_argument("--minutes", type=float, default=150)
    ap.add_argument("--tgt", type=float, default=0.0199); ap.add_argument("--nu", type=float, default=3e4)
    ap.add_argument("--drop", type=int, default=8); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    t0 = time.time(); deadline = t0 + a.minutes * 60
    log = open(OUT / f"{a.tag}.log", "w")
    def L(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    P = setup(PUB); M = Metrics(P); edges = np.load(PUB)["tree_edges"]
    d = np.load(PUB); inp = load_inputs(str(PUB)); w0 = np.asarray(inp.w).copy(); W0 = np.asarray(inp.W).copy()
    R, B, C = w0.shape
    q = d["angle_words"][N:].copy()
    _, codes = project_words(q.astype(float))
    drop = np.zeros((R, B), bool)
    for r in range(R):
        if r % 2: drop[r, :a.drop] = True
        else: drop[r, B - a.drop:] = True
    mask = ~drop
    st = State(P, q, w0, W0, edges, L); st.tgt = a.tgt; st.gfloor = GAP_FLOOR + 3e-4
    L(f"[{a.tag}] start {st.metrics()} dropped |w| frac {np.abs(w0[drop]).sum()/np.abs(w0).sum():.4f}")
    nu = a.nu
    for al in [float(x) for x in a.stages.split(",")]:
        w = st.w.copy(); w[drop] = al * w0[drop]
        st.set(st.q, w, st.W)
        m0 = st.metrics()
        w2, W2 = refit_masked(M, st, mask, max(a.tgt, m0["e2"]) if al > 0 else 0.03)
        st.set(st.q, w2, W2)
        L(f" stage alpha={al}: after scale e2={m0['e2']:.6f} leff={m0['leff']:.4f} | refit e2={st.metrics()['e2']:.6f} leff={st.metrics()['leff']:.4f}")
        nu = ls_sweeps(st, M, mask, a.sweeps, nu, a.tgt, codes, L, deadline, t0)
        np.savez(OUT / f"{a.tag}_a{al}.npz", q=st.q, w=st.w, W=st.W)
    # drop rows
    keep = ~drop.reshape(-1)
    q2 = st.q[keep]; w2 = st.w[mask].reshape(R, B - a.drop, C); W2 = st.W
    qq, codes2 = project_words(q2.astype(float))
    L(f" dropped rows: recoded words {(qq != q2).sum()}")
    st2 = State(P, qq, w2, W2, edges, L); st2.tgt = a.tgt; st2.gfloor = GAP_FLOOR + 3e-4
    L(f" B{B - a.drop} start {st2.metrics()}")
    mask2 = np.ones((R, B - a.drop), bool)
    best = None
    for s in range(a.final_sweeps):
        if time.time() > deadline:
            break
        nu = ls_sweeps(st2, M, mask2, 1, nu, a.tgt, codes2, L, deadline, t0)
        m1 = st2.metrics()
        np.savez(OUT / f"{a.tag}_last.npz", q=st2.q, w=st2.w, W=st2.W)
        if m1["e2"] <= a.tgt + 2e-5 and m1["gap"] >= GAP_FLOOR + 1e-4 and (best is None or m1["leff"] < best):
            best = m1["leff"]; np.savez(OUT / f"{a.tag}_best.npz", q=st2.q, w=st2.w, W=st2.W)
            L(f"  ** feasible leff {best:.5f}")
    L(f"[{a.tag}] DONE best={best} {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
