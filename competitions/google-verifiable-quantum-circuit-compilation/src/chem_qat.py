"""H4 1단계: chem 양자화 인지 학습 (QAT) — 공개와 같은 코딩 격자 (열 15–74 의 LSB 가 16행 블록마다 low 4 주소비트의 아핀 함수).

변수: 두-체 각도 theta (R*B, N-1) [단위 pi, 단어 = theta*128], w (R,B,C), W (R,C) 연속.
격자 투영 project(): 블록·열마다 32개 아핀 코드 중 반올림 오차 제곱합 최소 코드를 고르고, 그 패리티로 가장 가까운 단어.
모드:
  ste    : forward 는 투영된 격자 각도 (STE), loss = leff + ALM(e2<=tgt, gap>=floor)
  anneal : forward 는 연속 각도, + mu * sum dist(theta, 코딩 격자)^2, mu 를 키워 격자로 수렴
마지막에 투영 → (w,W) 재적합 → one-body 단어 (코딩 제약 하 ±2 탐색) → 공식 evaluate_words.
Usage: uv run python src/chem_qat.py <init.npz(U,w,W)> --tag q1 --mode ste [--minutes 60]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).parent))
from chem_quant_eval import load_inputs, evaluate_words, ROOT, reconstruct_u_vectors  # noqa: E402
from chem_cont_opt import setup, Metrics, GAP_FLOOR  # noqa: E402
from starter.task2_angles.trees import tree_angles  # noqa: E402

torch.set_default_dtype(torch.float64)
PUB = ROOT / "outputs/harvest/kernels/seshurajup__quantum-circuits-3-tasks-lb-23-9062/851a9940c9284dac/dfthcsos/submission.npz"
OUT = ROOT / "outputs/research/h4"
N = 76
CODED = np.arange(15, 75)
# 32 affine parity patterns over 16 addresses
_A = np.arange(16)
CODES = np.array([[(c & 1) ^ (bin(((c >> 1) & 15) & a).count("1") & 1) for a in _A] for c in range(32)], dtype=np.int64)


def project_words(x, row0=N, fixed=None):
    """x: (M, 75) float words (theta*128) for rows row0..row0+M-1. Returns int words (mod 256), codes dict.
    fixed: optional {(block, col): code} to force (e.g. shared with one-body rows)."""
    M = x.shape[0]
    rows = np.arange(row0, row0 + M)
    q = np.rint(x).astype(np.int64)  # uncoded columns
    out = q.copy()
    blocks = rows // 16; addr = rows % 16
    codes = {}
    for b in np.unique(blocks):
        sel = np.where(blocks == b)[0]
        a = addr[sel]
        P = CODES[:, a]  # (32, k)
        xs = x[sel][:, CODED]  # (k, 60)
        # nearest word with parity p: p + 2*round((x-p)/2)
        cand = P[:, :, None] + 2 * np.rint((xs[None] - P[:, :, None]) / 2.0)  # (32,k,60)
        err = ((xs[None] - cand) ** 2).sum(1)  # (32,60)
        best = err.argmin(0)
        for j, col in enumerate(CODED):
            c = fixed.get((b, col)) if fixed else None
            c = best[j] if c is None else c
            codes[(b, col)] = int(c)
            out[sel, col] = cand[c, :, j].astype(np.int64)
    return np.mod(out, 256), codes


def recon_torch(theta, edges):
    """theta (M, N-1) in units of pi -> vectors (M, N)."""
    M = theta.shape[0]
    cols = [torch.zeros(M) for _ in range(N)]
    cols[0] = torch.ones(M)
    th = np.pi * theta
    c, s = torch.cos(th), torch.sin(th)
    for t, (p, q) in enumerate(edges):
        a, b = cols[p], cols[q]
        cols[p] = c[:, t] * a - s[:, t] * b
        cols[q] = s[:, t] * a + c[:, t] * b
    return torch.stack(cols, 1)


def onebody_coded(inp, words, edges, codes, sweeps=3, log=print):
    """one-body rows 0..75: 연속 고유벡터 → 각도 → 코딩 투영 (블록 4 는 두-체와 공유 코드) → ±2 / 코드-유지 탐색."""
    from chem_quant_eval import h1_prime_of
    from chem_onebody import decode_row
    from scipy.optimize import linear_sum_assignment
    h1p = h1_prime_of(inp, words, edges, 8)
    lam, vec = np.linalg.eigh(h1p)
    x = tree_angles(vec.T, edges) * 128
    fixed = {k: v for k, v in codes.items() if k[0] == 4}
    w1, c1 = project_words(x, row0=0, fixed=fixed)
    V = np.array([decode_row(w, edges, 8) for w in w1])
    ov = np.abs(V @ vec); ri, ci = linear_sum_assignment(-ov)
    perm = np.empty(N, int); perm[ri] = ci
    L = lam[perm]
    E = np.einsum("j,jp,jq->pq", L, V, V) - h1p
    cur = np.sum(E * E)
    log(f"  onebody coded start e1={np.sqrt(cur):.6f}")
    for sw in range(sweeps):
        imp = 0
        for j in range(N):
            for t in range(N - 1):
                steps = (2, -2) if t >= 15 else (1, -1)
                best = None
                for d in steps:
                    w = w1[j].copy(); w[t] = (w[t] + d) % 256
                    vn = decode_row(w, edges, 8)
                    En = E + L[j] * (np.outer(vn, vn) - np.outer(V[j], V[j]))
                    val = np.sum(En * En)
                    if val < cur - 1e-15 and (best is None or val < best[0]):
                        best = (val, w, vn, En)
                if best:
                    cur, w1[j], V[j], E = best[0], best[1], best[2], best[3]; imp += 1
        log(f"  onebody sweep {sw}: e1={np.sqrt(cur):.6f} improved={imp}")
        if imp == 0:
            break
    return w1


def check_coded(words):
    bad = 0
    for b in range(len(words) // 16):
        blk = words[b * 16:(b + 1) * 16][:, CODED] & 1
        ok = ((CODES[:, :, None] == blk[None]).all(1)).any(0)
        bad += int((~ok).sum())
    return bad


def refit_wW(M, u, w, W, tgt_e, iters=60, log=print):
    w = w.detach().clone().requires_grad_(True); W = W.detach().clone().requires_grad_(True)
    opt = torch.optim.LBFGS([w, W], lr=1, max_iter=20, history_size=30, line_search_fn="strong_wolfe")
    tgt_g = GAP_FLOOR + 3e-4
    for mu in (1e4, 1e5, 1e6, 1e7):
        for _ in range(iters // 4):
            def closure():
                opt.zero_grad(); m = M(u, w, W)
                loss = m["leff"] + mu * (torch.relu(m["e2"] - tgt_e) ** 2 + torch.relu(tgt_g - m["gap"]) ** 2)
                loss.backward(); return loss
            opt.step(closure)
    with torch.no_grad():
        m = M(u, w, W)
    log(f"  refit: leff={m['leff'].item():.5f} e2={m['e2'].item():.6f} gap={m['gap'].item():.6f} Lam={m['Lam'].item():.3f}")
    return w.detach(), W.detach(), m


def run(a):
    t0 = time.time()
    P = setup(PUB); M = Metrics(P); inp = P["inp"]
    edges = np.load(PUB)["tree_edges"]
    z = np.load(a.init)
    if "angle_words" in z.files:
        wd = z["angle_words"]
        th0 = wd[N:].astype(np.float64) / 128.0
        w0 = np.asarray(load_inputs(a.init).w); W0 = np.asarray(load_inputs(a.init).W)
        if a.jitter:
            th0 = th0 + np.random.default_rng(0).normal(0, a.jitter / 128.0, th0.shape)
    elif "theta" in z.files:
        th0, w0, W0 = z["theta"], z["w"], z["W"]
    elif "q" in z.files:
        th0, w0, W0 = z["q"].astype(np.float64) / 128.0, z["w"], z["W"]
    else:
        U0, w0, W0 = z["U"], z["w"], z["W"]
        R, B, _ = U0.shape
        th0 = tree_angles(U0.reshape(-1, N), edges)
    R, B, C = w0.shape
    theta = torch.tensor(th0.copy(), requires_grad=True)
    w = torch.tensor(np.ascontiguousarray(w0), requires_grad=True)
    W = torch.tensor(np.ascontiguousarray(W0), requires_grad=True)
    log = open(OUT / f"{a.tag}.log", "w")

    def L(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()

    def lattice_eval(th, w, W, refit=True):
        q, codes = project_words(th.detach().numpy() * 128.0)
        u = recon_torch(torch.tensor(q / 128.0), edges).reshape(R, B, N)
        with torch.no_grad():
            m = M(u, w, W)
        res = dict(raw_e2=m["e2"].item(), raw_leff=m["leff"].item())
        if refit:
            w2, W2, m2 = refit_wW(M, u, w, W, a.tgt, iters=a.refit_iters, log=lambda s: None)
            res.update(e2=m2["e2"].item(), leff=m2["leff"].item(), gap=m2["gap"].item(), Lam=m2["Lam"].item())
            return res, q, codes, w2, W2
        return res, q, codes, w, W

    r0, *_ = lattice_eval(theta, w, W)
    L(f"[{a.tag}] mode={a.mode} shape {(R, B, C)} init lattice: {r0} ({time.time()-t0:.0f}s)")
    tgt_e, tgt_g = a.tgt, GAP_FLOOR + 3e-4
    ye, yg, rho = a.ye, 10.0, a.rho
    opt = torch.optim.Adam([{"params": [theta], "lr": a.lr_th}, {"params": [w, W], "lr": a.lr_w}])
    deadline = t0 + a.minutes * 60
    best = None
    it = 0
    mu = a.mu0
    if a.mode == "lanneal":
        params = [theta, w, W]
        outer = 0
        while time.time() < deadline:
            xq, _ = project_words(theta.detach().numpy() * 128.0)
            xt = torch.tensor(xq.astype(np.float64))
            lb = torch.optim.LBFGS(params, lr=1, max_iter=20, history_size=30, line_search_fn="strong_wolfe")
            for _ in range(a.inner):
                def closure():
                    lb.zero_grad()
                    u = recon_torch(theta, edges).reshape(R, B, N)
                    m = M(u, w, W)
                    d = theta * 128.0 - xt; d = d - 256.0 * torch.round(d / 256.0)
                    ce = m["e2"] - tgt_e; cg = tgt_g - m["gap"]
                    alm = (torch.relu(ye + rho * ce) ** 2 - ye ** 2 + torch.relu(yg + rho * cg) ** 2 - yg ** 2) / (2 * rho)
                    loss = m["leff"] + alm + mu * (d ** 2).sum()
                    loss.backward(); return loss
                try:
                    lb.step(closure)
                except Exception as e:
                    L(f"  lbfgs fail {type(e).__name__}"); break
            with torch.no_grad():
                u = recon_torch(theta, edges).reshape(R, B, N); m = M(u, w, W)
                d = theta * 128.0 - xt; d = d - 256.0 * torch.round(d / 256.0)
            ye = max(0.0, ye + rho * (m["e2"].item() - tgt_e)); yg = max(0.0, yg + rho * (tgt_g - m["gap"].item()))
            outer += 1
            msg = (f"  outer={outer} mu={mu:.3g} cont leff={m['leff'].item():.4f} e2={m['e2'].item():.5f} gap={m['gap'].item():.5f} "
                   f"rms_d={d.pow(2).mean().sqrt().item():.4f} y=({ye:.1f},{yg:.1f})")
            if outer % a.eval_every == 0 or mu > a.mu_stop:
                r, q, codes, w2, W2 = lattice_eval(theta, w, W)
                feas = r["e2"] <= a.tgt + 2e-5 and r["gap"] >= tgt_g - 2e-5
                if feas and (best is None or r["leff"] < best[0]):
                    best = (r["leff"], r, q.copy(), codes, w2.numpy().copy(), W2.numpy().copy())
                msg += f" | lattice raw e2={r['raw_e2']:.5f} raw leff={r['raw_leff']:.4f} refit leff={r['leff']:.4f} e2={r['e2']:.5f} feas={feas} best={best[0] if best else None}"
            L(msg + f" {time.time()-t0:.0f}s")
            mu *= a.mu_mult
            if mu > a.mu_stop * a.mu_mult:
                break
            it = outer
    if a.mode == "stesgd":
        mom = torch.zeros_like(theta)
        optw = torch.optim.Adam([w, W], lr=a.lr_w) if a.lr_w > 0 else None
        while time.time() < deadline:
            if theta.grad is not None: theta.grad = None
            if optw: optw.zero_grad()
            xq, _ = project_words(theta.detach().numpy() * 128.0)
            d = torch.tensor(xq / 128.0) - theta.detach(); d = d - 2.0 * torch.round(d / 2.0)
            thq = theta + d
            u = recon_torch(thq, edges).reshape(R, B, N)
            m = M(u, w, W)
            ce = m["e2"] - tgt_e; cg = tgt_g - m["gap"]
            alm = (torch.relu(ye + rho * ce) ** 2 - ye ** 2 + torch.relu(yg + rho * cg) ** 2 - yg ** 2) / (2 * rho)
            loss = m["leff"] + alm
            loss.backward()
            with torch.no_grad():
                g = theta.grad
                mom.mul_(0.9).add_(g)
                theta -= (a.step_frac / 128.0) * mom / (mom.abs().max() + 1e-30)
            if optw: optw.step()
            it += 1
            if it % a.dual_every == 0:
                ye = max(0.0, ye + rho * ce.item()); yg = max(0.0, yg + rho * cg.item())
            if it % a.eval_every == 0:
                feas = m["e2"].item() <= a.tgt + 2e-5 and m["gap"].item() >= tgt_g - 2e-5
                if feas and (best is None or m["leff"].item() < best[0]):
                    best = (m["leff"].item(), {k: float(v) for k, v in m.items()}, xq.copy(), _, w.detach().numpy().copy(), W.detach().numpy().copy())
                L(f"  it={it} lattice: leff={m['leff'].item():.5f} e2={m['e2'].item():.6f} gap={m['gap'].item():.6f} y=({ye:.1f},{yg:.1f}) feas={feas} best={best[0] if best else None} {time.time()-t0:.0f}s")
                np.savez(OUT / f"{a.tag}_q.npz", q=xq, w=w.detach().numpy(), W=W.detach().numpy())
    while a.mode not in ("lanneal", "stesgd") and time.time() < deadline:
        opt.zero_grad()
        if a.mode == "ste":
            xq, _ = project_words(theta.detach().numpy() * 128.0)
            thq = theta + (torch.tensor(xq / 128.0) - theta).detach()
            # wrap: xq mod 256 vs theta may differ by 2 (turns); keep consistent by unwrapping
            d = (thq - theta).detach(); d = d - 2.0 * torch.round(d / 2.0)
            thq = theta + d
            u = recon_torch(thq, edges).reshape(R, B, N)
            m = M(u, w, W); pen = 0.0
        else:
            u = recon_torch(theta, edges).reshape(R, B, N)
            m = M(u, w, W)
            xq, _ = project_words(theta.detach().numpy() * 128.0)
            d = (theta * 128.0 - torch.tensor(xq.astype(np.float64)))
            d = d - 256.0 * torch.round(d / 256.0)
            pen = mu * (d ** 2).mean()
        ce = m["e2"] - tgt_e; cg = tgt_g - m["gap"]
        alm = (torch.relu(ye + rho * ce) ** 2 - ye ** 2 + torch.relu(yg + rho * cg) ** 2 - yg ** 2) / (2 * rho)
        loss = m["leff"] + alm + pen
        loss.backward(); opt.step()
        it += 1
        if it % a.dual_every == 0:
            ye = max(0.0, ye + rho * ce.item()); yg = max(0.0, yg + rho * cg.item())
            if a.mode == "anneal":
                mu *= a.mu_mult
        if it % a.eval_every == 0:
            r, q, codes, w2, W2 = lattice_eval(theta, w, W)
            feas = r["e2"] <= a.tgt + 2e-5 and r["gap"] >= tgt_g - 2e-5
            if feas and (best is None or r["leff"] < best[0]):
                best = (r["leff"], r, q.copy(), codes, w2.numpy().copy(), W2.numpy().copy())
            L(f"  it={it} cur: leff={m['leff'].item():.4f} e2={m['e2'].item():.5f} gap={m['gap'].item():.5f} y=({ye:.1f},{yg:.1f}) mu={mu:.3g} | "
              f"lattice raw e2={r['raw_e2']:.5f} refit leff={r['leff']:.4f} e2={r['e2']:.5f} gap={r['gap']:.5f} feas={feas} "
              f"best={best[0] if best else None} {time.time()-t0:.0f}s")
    np.savez(OUT / f"{a.tag}_state.npz", theta=theta.detach().numpy(), w=w.detach().numpy(), W=W.detach().numpy())
    res = dict(tag=a.tag, mode=a.mode, init=str(a.init), iters=it, best=best[1] if best else None, minutes=(time.time() - t0) / 60)
    if best:
        q, codes, wb, Wb = best[2], best[3], best[4], best[5]
        words = np.zeros((N + R * B, N - 1), np.int64); words[N:] = q
        sub = dict(np.load(PUB)); sub["W"] = wb; sub["H2_I"] = Wb + wb.sum(1)
        u = reconstruct_u_vectors(q / 128.0, edges); sub["U"] = (u / np.linalg.norm(u, axis=1, keepdims=True)).reshape(R, B, N)
        inp2 = load_inputs(sub)
        words[:N] = onebody_coded(inp2, words, edges, codes, log=L)
        mo = evaluate_words(inp2, words, edges, 8)
        res["official"] = {k: float(v) for k, v in mo.items()}
        res["coding_violations"] = check_coded(words)
        sub["angle_words"] = words
        np.savez(OUT / f"{a.tag}_sub.npz", **sub)
    (OUT / f"{a.tag}.json").write_text(json.dumps(res, indent=1))
    L(f"[{a.tag}] DONE {json.dumps(res)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("init"); ap.add_argument("--tag", required=True); ap.add_argument("--mode", default="ste")
    ap.add_argument("--tgt", type=float, default=0.0197)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--lr_th", type=float, default=2e-4); ap.add_argument("--lr_w", type=float, default=1e-4)
    ap.add_argument("--rho", type=float, default=1e4); ap.add_argument("--ye", type=float, default=300.0)
    ap.add_argument("--mu0", type=float, default=1e-3); ap.add_argument("--mu_mult", type=float, default=1.3)
    ap.add_argument("--dual_every", type=int, default=50); ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--refit_iters", type=int, default=40); ap.add_argument("--jitter", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=3); ap.add_argument("--inner", type=int, default=2); ap.add_argument("--step_frac", type=float, default=0.05); ap.add_argument("--mu_stop", type=float, default=10.0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    run(a)
