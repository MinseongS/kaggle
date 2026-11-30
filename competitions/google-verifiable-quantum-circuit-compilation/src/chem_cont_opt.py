"""H3: chem 형상 민감도 — 연속(비양자화) 최적화로 형상별 최소 lambda_eff 를 구한다.

변수: U (R,B,N) 단위벡터 (정규화로 파라미터화), w (R,B,C), W (R,C). one-body 는 h1' 고유벡터로
정확히 맞는다고 보고 (연속이면 e1=0) Lambda/gap 은 h1' 고유값으로 계산 (chem_shape_eval.refit 와 같은 식).
제약: e2 <= tgt_e (기본 0.017 = 양자화 여유 3 mHa), gap >= floor + 3e-4, Lambda > 49.

e2 가속: T (N^2 x N^2) 를 대칭 (pq) 부분공간 (N(N+1)/2) 으로 줄이고 고유분해 저랭크 근사.
시작 시 정확식과 비교해 차이를 출력한다.

형상: --dropC k (rho 마다 Lambda 기여가 가장 작은 c 를 k 개 제거), --dropB k (rho 마다 |w| 합이 가장 작은 b 를 k 개 제거).
Usage: uv run python src/chem_cont_opt.py <npz> --tag C43 --dropC 1 [--tgt 0.017] [--minutes 60]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).parent))
from chem_quant_eval import load_inputs, ROOT  # noqa: E402

torch.set_default_dtype(torch.float64)
GAP_FLOOR = 3.914898
OUT = ROOT / "outputs/research/h3"


def setup(npz):
    inp = load_inputs(str(npz))
    ref = inp.ref; N = ref["oei"].shape[0]
    tei = np.asarray(ref["tei"], dtype=np.float64); S = inp.S
    T = tei.copy(); di = np.arange(N)
    T[:, :, di, di] += 0.5 * S[:, :, None]; T[di, di, :, :] += 0.5 * S[None, :, :]
    T = T.reshape(N * N, N * N); T = 0.5 * (T + T.T); Tn2 = float((T * T).sum())
    iu, ju = np.triu_indices(N)
    wsym = np.where(iu == ju, 1.0, np.sqrt(2.0))
    # T restricted to symmetric subspace: Ts[a,b] = T[(i,j),(k,l)] averaged over symmetric combos, scaled
    idx = iu * N + ju; idx2 = ju * N + iu
    Tsym = 0.25 * (T[np.ix_(idx, idx)] + T[np.ix_(idx2, idx)] + T[np.ix_(idx, idx2)] + T[np.ix_(idx2, idx2)])
    Tsym = Tsym * wsym[:, None] * wsym[None, :]
    s, V = np.linalg.eigh(Tsym)
    keep = np.abs(s) > 1e-12 * np.abs(s).max()
    s, V = s[keep], V[:, keep]
    h1_thc = ref["oei"] - 0.5 * np.einsum("prrq->pq", tei)
    const_h1 = h1_thc - 0.5 * ref["electrons"] * S + inp.beta_1 * np.eye(N)
    gap_const = inp.energy_upper - ref["ecore"] + ref["electrons"] * inp.beta_1
    return dict(inp=inp, N=N, T=T, Tn2=Tn2, iu=iu, ju=ju, wsym=wsym, s=s, V=V,
                const_h1=const_h1, gap_const=gap_const)


class Metrics:
    def __init__(self, P):
        self.P = P; N = P["N"]
        self.iu = torch.tensor(P["iu"]); self.ju = torch.tensor(P["ju"])
        self.wsym = torch.tensor(P["wsym"]); self.s = torch.tensor(P["s"]); self.V = torch.tensor(P["V"])
        self.const_h1 = torch.tensor(P["const_h1"]); self.Tn2 = P["Tn2"]; self.gap_const = P["gap_const"]

    def __call__(self, Uraw, w, W):
        u = Uraw / Uraw.norm(dim=-1, keepdim=True)
        X = torch.einsum("rbp,rbq,rbc->rcpq", u, u, w)
        R, C, N, _ = X.shape
        Ys = X[:, :, self.iu, self.ju].reshape(R * C, -1) * self.wsym
        G = Ys @ Ys.T
        YV = Ys @ self.V
        e2sq = (G * G).sum() - 2 * ((YV * YV) * self.s).sum() + self.Tn2
        e2 = torch.sqrt(torch.clamp(e2sq, min=1e-30))
        h1p = self.const_h1 - torch.einsum("rc,rcpq->pq", W, X); h1p = 0.5 * (h1p + h1p.T)
        lam = torch.linalg.eigvalsh(h1p)
        lam_h1 = lam.abs().sum(); wB = W + w.sum(1)
        Lam = lam_h1 + 0.25 * ((w.abs().sum(1) + wB.abs()) ** 2).sum()
        gap = self.gap_const + (lam_h1 - lam.sum()) + 0.5 * (W ** 2).sum()
        leff = torch.sqrt(torch.clamp(gap * (2 * Lam - gap), min=1e-30))
        return dict(e2=e2, gap=gap, Lam=Lam, leff=leff)

    def exact_e2(self, Uraw, w):
        u = Uraw / Uraw.norm(dim=-1, keepdim=True)
        X = torch.einsum("rbp,rbq,rbc->rcpq", u, u, w)
        Y = X.reshape(-1, self.P["N"] ** 2); T = torch.tensor(self.P["T"])
        G = Y @ Y.T
        return float(torch.sqrt((G * G).sum() - 2 * ((Y @ T) * Y).sum() + self.Tn2))


def shrink(U, w, W, dropC, dropB, dropby="lam"):
    R, B, C = w.shape
    if dropC:
        wB = W + w.sum(1)
        contrib = (np.abs(w).sum(1) + np.abs(wB)) ** 2  # (R,C)
        if dropby == "frob":  # ||X_rc||_F^2 = sum_bb' w_b w_b' (u_b.u_b')^2
            Un = U / np.linalg.norm(U, axis=-1, keepdims=True)
            G2 = np.einsum("rbp,rdp->rbd", Un, Un) ** 2
            contrib = np.einsum("rbc,rbd,rdc->rc", w, G2, w)
        keep = np.argsort(-contrib, axis=1)[:, :C - dropC]; keep.sort(axis=1)
        w = np.stack([w[r][:, keep[r]] for r in range(R)])
        W = np.stack([W[r][keep[r]] for r in range(R)])
    if dropB:
        mag = np.abs(w).sum(2)  # (R,B)
        keep = np.argsort(-mag, axis=1)[:, :B - dropB]; keep.sort(axis=1)
        U = np.stack([U[r][keep[r]] for r in range(R)])
        w = np.stack([w[r][keep[r]] for r in range(R)])
    return U, w, W


def run(a):
    t0 = time.time()
    P = setup(a.npz); M = Metrics(P); inp = P["inp"]
    U0 = np.asarray(inp.params["U"], dtype=np.float64); w0 = np.asarray(inp.w); W0 = np.asarray(inp.W)
    U0, w0, W0 = shrink(U0, w0, W0, a.dropC, a.dropB, a.dropby)
    if a.init:
        z = np.load(a.init); U0, w0, W0 = z["U"], z["w"], z["W"]
    Uraw = torch.tensor(U0.copy(), requires_grad=True)
    w = torch.tensor(np.ascontiguousarray(w0), requires_grad=True)
    W = torch.tensor(np.ascontiguousarray(W0), requires_grad=True)
    log = open(OUT / f"{a.tag}.log", "w")

    def L(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    with torch.no_grad():
        m = M(Uraw, w, W)
        L(f"[{a.tag}] shape {tuple(w.shape)} rank(Tsym)={len(P['s'])} start e2={m['e2']:.6f} (exact {M.exact_e2(Uraw, w):.6f}) "
          f"gap={m['gap']:.6f} Lam={m['Lam']:.3f} leff={m['leff']:.4f} setup {time.time()-t0:.0f}s")
    tgt_e, tgt_g = a.tgt, GAP_FLOOR + 3e-4
    best = None
    deadline = t0 + a.minutes * 60
    params = [Uraw, w, W]

    def pen(m):
        return torch.relu(m["e2"] - tgt_e) ** 2 + torch.relu(tgt_g - m["gap"]) ** 2

    # phase A: Adam on penalty-heavy objective until feasible-ish (robust to bad starts)
    if a.dropC or a.dropB:
        opt = torch.optim.Adam(params, lr=a.lr)
        for it in range(a.adam):
            opt.zero_grad(); m = M(Uraw, w, W)
            loss = m["leff"] * 1e-2 + 1e4 * pen(m); loss.backward(); opt.step()
            if it % 100 == 0:
                L(f"  A{it}: e2={m['e2'].item():.5f} gap={m['gap'].item():.5f} Lam={m['Lam'].item():.3f} leff={m['leff'].item():.4f} {time.time()-t0:.0f}s")
            if m["e2"].item() < tgt_e + 2e-3 and m["gap"].item() > tgt_g - 1e-3:
                break
    # augmented Lagrangian on c_e = e2 - tgt_e <= 0, c_g = tgt_g - gap <= 0
    ye, yg, rho = a.ye, 10.0, a.rho

    def alm(m):
        ce = m["e2"] - tgt_e; cg = tgt_g - m["gap"]
        return (torch.relu(ye + rho * ce) ** 2 - ye ** 2 + torch.relu(yg + rho * cg) ** 2 - yg ** 2) / (2 * rho)
    for outer in range(a.outer):
        opt = torch.optim.LBFGS(params, lr=1, max_iter=20, history_size=30, line_search_fn="strong_wolfe")
        for it in range(a.steps):
            if time.time() > deadline:
                break
            snap = [p.detach().clone() for p in params]

            def closure():
                opt.zero_grad(); m = M(Uraw, w, W)
                loss = m["leff"] + alm(m); loss.backward(); return loss
            try:
                opt.step(closure)
            except Exception as e:  # eigvalsh failure etc.
                L(f"  outer={outer} it={it}: {type(e).__name__} -> restore")
                with torch.no_grad():
                    for p, s in zip(params, snap):
                        p.copy_(s + 1e-9 * torch.randn_like(s))
                opt = torch.optim.LBFGS(params, lr=1, max_iter=20, history_size=30, line_search_fn="strong_wolfe")
                continue
            with torch.no_grad():
                m = M(Uraw, w, W)
            if not all(torch.isfinite(v) for v in m.values()):
                with torch.no_grad():
                    for p, s in zip(params, snap):
                        p.copy_(s)
                L(f"  outer={outer} it={it}: non-finite, restored"); break
            feas = m["e2"].item() <= tgt_e + 2e-5 and m["gap"].item() >= tgt_g - 2e-5 and m["Lam"].item() > 49
            if feas and (best is None or m["leff"].item() < best[0]):
                best = (m["leff"].item(), {k: float(v) for k, v in m.items()}, [p.detach().numpy().copy() for p in params])
            if it % 10 == 0:
                L(f"  outer={outer} y=({ye:.1f},{yg:.1f}) it={it}: leff={m['leff'].item():.5f} Lam={m['Lam'].item():.3f} gap={m['gap'].item():.6f} "
                  f"e2={m['e2'].item():.6f} feas={feas} best={best[0] if best else None} {time.time()-t0:.0f}s")
        with torch.no_grad():
            m = M(Uraw, w, W)
        ye = max(0.0, ye + rho * (m["e2"].item() - tgt_e)); yg = max(0.0, yg + rho * (tgt_g - m["gap"].item()))
        L(f"  outer={outer} done: leff={m['leff'].item():.5f} e2={m['e2'].item():.6f} gap={m['gap'].item():.6f} -> y=({ye:.2f},{yg:.2f})")
        if time.time() > deadline:
            break
    np.savez(OUT / f"{a.tag}_last.npz", U=Uraw.detach().numpy(), w=w.detach().numpy(), W=W.detach().numpy(), ye=ye, yg=yg)
    res = dict(tag=a.tag, shape=list(w.shape), tgt=tgt_e, best_leff=best[0] if best else None,
               best_metrics=best[1] if best else None, minutes=(time.time() - t0) / 60)
    if best:
        Ub, wb, Wb = best[2]
        res["exact_e2"] = M.exact_e2(torch.tensor(Ub), torch.tensor(wb))
        np.savez(OUT / f"{a.tag}.npz", U=Ub / np.linalg.norm(Ub, axis=-1, keepdims=True), w=wb, W=Wb)
    (OUT / f"{a.tag}.json").write_text(json.dumps(res, indent=1))
    L(f"[{a.tag}] DONE {json.dumps(res)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("npz"); ap.add_argument("--tag", required=True)
    ap.add_argument("--dropC", type=int, default=0); ap.add_argument("--dropB", type=int, default=0)
    ap.add_argument("--tgt", type=float, default=0.017)
    ap.add_argument("--minutes", type=float, default=60); ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--adam", type=int, default=3000); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rho", type=float, default=1e4); ap.add_argument("--init"); ap.add_argument("--dropby", default="lam"); ap.add_argument("--ye", type=float, default=100.0); ap.add_argument("--outer", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    run(a)
