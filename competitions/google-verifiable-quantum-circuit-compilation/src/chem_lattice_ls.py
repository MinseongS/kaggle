"""H4 1단계 (QAT 보정) — 코딩 격자 위 정확 증분 국소탐색.

상태: 두-체 단어 q (M=R*B, 75) [코딩 격자: 열 15–74 는 ±2 이동만 → LSB 코드 유지], w, W (연속).
e2^2 = ||E||^2 + const,  E = Ys^T Ys - Tsym (대칭부분공간 2926x2926).
벡터 (r,b) 하나를 u -> u' 로 바꾸면 Ys 의 r 블록 44행이 w_rb ⊗ delta 만큼 (delta = vec_sym(u'u'^T - uu^T)) 바뀌고
dG = a d^T + d a^T + k d d^T  (a = sum_c w_rbc y_rc, k = |w_rb|^2) → dE2 = 4 p.d + 2k d^T E d + ||dG||^2, p = E a.
h1' = const - sum beta_rb u u^T (beta_rb = sum_c W_rc w_rbc) → lam_h1 변화 = 1차 근사로 후보 선별, 채택 시 eigh 정확.
목적: leff + nu * relu(e2^2 - tgt^2) (nu 자동 증가) + gap 페널티. 스윕 사이에 (w,W) 를 ALM 으로 재적합.
Usage: uv run python src/chem_lattice_ls.py <state.npz(theta|angle_words, w, W)> --tag L1 [--minutes 60]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).parent))
from chem_qat import (PUB, OUT, N, project_words, recon_torch, refit_wW, onebody_coded, check_coded,  # noqa: E402
                      load_inputs, evaluate_words, reconstruct_u_vectors)
from chem_cont_opt import setup, Metrics, GAP_FLOOR  # noqa: E402

torch.set_default_dtype(torch.float64)


def recon_np(words, edges):
    """words (K,75) int -> unit vectors (K,76)."""
    return reconstruct_u_vectors(words / 128.0, edges)


class State:
    def __init__(self, P, q, w, W, edges, log):
        self.P, self.edges, self.log = P, edges, log
        self.iu, self.ju, self.wsym = P["iu"], P["ju"], P["wsym"]
        self.Tsym = (P["V"] * P["s"]) @ P["V"].T
        self.e2const = P["Tn2"] - float((self.Tsym ** 2).sum())
        self.const_h1 = P["const_h1"]; self.gap_const = P["gap_const"]
        self.set(q, w, W)

    def sym(self, U):  # U (K,76) -> (K,2926) vec_sym(u u^T)
        return U[:, self.iu] * U[:, self.ju] * self.wsym

    def set(self, q, w, W):
        self.q = q.copy(); self.w = np.asarray(w).copy(); self.W = np.asarray(W).copy()
        R, B, C = self.w.shape; self.R, self.B, self.C = R, B, C
        self.U = recon_np(self.q, self.edges)  # (M,76)
        S = self.sym(self.U).reshape(R, B, -1)
        self.Y = np.einsum("rbc,rbk->rck", self.w, S)  # (R,C,2926)
        Yf = self.Y.reshape(R * C, -1)
        self.E = Yf.T @ Yf - self.Tsym
        self.A = np.einsum("rbc,rck->rbk", self.w, self.Y).reshape(R * B, -1)  # a_rb
        self.Pm = self.A @ self.E  # p_rb = E a_rb (E symmetric)
        self.kap = (self.w ** 2).sum(2).reshape(-1)
        self.beta = np.einsum("rc,rbc->rb", self.W, self.w).reshape(-1)
        self.h1p = self.const_h1 - np.einsum("m,mp,mq->pq", self.beta, self.U, self.U)
        self.lamfix = 0.25 * ((np.abs(self.w).sum(1) + np.abs(self.W + self.w.sum(1))) ** 2).sum() + 0.0
        self.Wsq = 0.5 * (self.W ** 2).sum()
        self.E2 = float((self.E ** 2).sum())
        self._eig()

    def _eig(self):
        h = 0.5 * (self.h1p + self.h1p.T)
        lam, V = np.linalg.eigh(h)
        self.lam_h1 = float(np.abs(lam).sum()); self.trace = float(lam.sum())
        self.Ssign = (V * np.sign(lam)) @ V.T

    def metrics(self, E2=None, lam_h1=None):
        E2 = self.E2 if E2 is None else E2; lh = self.lam_h1 if lam_h1 is None else lam_h1
        e2 = np.sqrt(max(E2 + self.e2const, 1e-30))
        Lam = lh + self.lamfix
        gap = self.gap_const + (lh - self.trace) + self.Wsq
        leff = np.sqrt(max(gap * (2 * Lam - gap), 1e-30))
        return dict(e2=e2, gap=gap, Lam=Lam, leff=leff)

    def candidates(self, rows=None):
        """all single-word moves: returns (m, t, newword, u') arrays."""
        M = self.q.shape[0]
        rows = np.arange(M) if rows is None else rows
        ms, ts, ds = [], [], []
        for t in range(75):
            for d in ((1, -1) if t < 15 else (2, -2)):
                ms.append(rows); ts.append(np.full(len(rows), t)); ds.append(np.full(len(rows), d))
        return np.concatenate(ms), np.concatenate(ts), np.concatenate(ds)

    def screen(self, ms, ts, ds, nu, batch=40000):
        """approx score (first-order lam, e2 without d^T E d term) for many candidates."""
        out = np.empty(len(ms))
        for s in range(0, len(ms), batch):
            m, t, d = ms[s:s + batch], ts[s:s + batch], ds[s:s + batch]
            qn = self.q[m].copy(); qn[np.arange(len(m)), t] = (qn[np.arange(len(m)), t] + d) % 256
            Un = recon_np(qn, self.edges); Uo = self.U[m]
            dl = self.sym(Un) - self.sym(Uo)
            a = self.A[m]; p = self.Pm[m]; k = self.kap[m]
            ad = (a * dl).sum(1); dd = (dl * dl).sum(1); aa = (a * a).sum(1)
            dE2 = 4 * (p * dl).sum(1) + 2 * (aa * dd + ad ** 2) + 4 * k * ad * dd + k ** 2 * dd ** 2
            dlam = -self.beta[m] * (np.einsum("kp,pq,kq->k", Un, self.Ssign, Un) - np.einsum("kp,pq,kq->k", Uo, self.Ssign, Uo))
            out[s:s + batch] = self.objective_delta(dE2, dlam, nu)
        return out

    def objective_delta(self, dE2, dlam, nu):
        m0 = self.metrics()
        E2n = self.E2 + dE2; lh = self.lam_h1 + dlam
        e2n = np.sqrt(np.maximum(E2n + self.e2const, 1e-30))
        Lam = lh + self.lamfix; gap = self.gap_const + (lh - self.trace) + self.Wsq
        leff = np.sqrt(np.maximum(gap * (2 * Lam - gap), 1e-30))
        f = lambda e2, g, le: le + nu * np.maximum(e2 - self.tgt, 0) ** 2 + 1e4 * np.maximum(self.gfloor - g, 0) ** 2
        return f(e2n, gap, leff) - f(m0["e2"], m0["gap"], m0["leff"])

    def exact_move(self, m, t, d, nu, apply=False, force=False, thr=0.0):
        qn = self.q[m].copy(); qn[t] = (qn[t] + d) % 256
        un = recon_np(qn[None], self.edges)[0]; uo = self.U[m]
        dl = self.sym(un[None])[0] - self.sym(uo[None])[0]
        a = self.A[m]; p = self.Pm[m]; k = self.kap[m]
        Ed = self.E @ dl
        ad = a @ dl; dd = dl @ dl
        dE2 = 4 * p @ dl + 2 * k * dl @ Ed + 2 * (a @ a * dd + ad ** 2) + 4 * k * ad * dd + k ** 2 * dd ** 2
        bm = self.beta[m]
        h1n = self.h1p - bm * (np.outer(un, un) - np.outer(uo, uo))
        lam = np.linalg.eigvalsh(0.5 * (h1n + h1n.T)); lh = float(np.abs(lam).sum())
        delta = self.objective_delta(np.array([dE2]), np.array([lh - self.lam_h1]), nu)[0]
        if apply and (delta < thr or force):
            r, b = divmod(m, self.B)
            # update E, A, Pm, Y
            dE = np.outer(a, dl); dE = dE + dE.T + k * np.outer(dl, dl)
            Ad = self.A @ dl; Aa = self.A @ a
            self.Pm += np.outer(Ad, a) + np.outer(Aa + k * Ad, dl)
            self.E += dE
            wr = self.w[r]  # (B,C)
            kb = wr @ wr[b]  # (B,)
            Enew_d = self.E @ dl
            rows = r * self.B + np.arange(self.B)
            self.Pm[rows] += np.outer(kb, Enew_d)
            self.A[rows] += np.outer(kb, dl)
            self.Y[r] += np.outer(wr[b], dl)
            self.E2 += dE2
            self.q[m] = qn; self.U[m] = un; self.h1p = h1n; self._eig()
        return delta


def exact_row(st, m, qn, nu, apply=False):
    """행 m 의 단어 전체를 qn 으로 바꾸는 이동의 정확 목적 변화 (apply 이고 개선이면 적용)."""
    un = recon_np(qn[None], st.edges)[0]; uo = st.U[m]
    dl = st.sym(un[None])[0] - st.sym(uo[None])[0]
    a = st.A[m].copy(); p = st.Pm[m]; k = st.kap[m]
    Ed = st.E @ dl; ad = a @ dl; dd = dl @ dl
    dE2 = 4 * p @ dl + 2 * k * dl @ Ed + 2 * (a @ a * dd + ad ** 2) + 4 * k * ad * dd + k ** 2 * dd ** 2
    bm = st.beta[m]
    h1n = st.h1p - bm * (np.outer(un, un) - np.outer(uo, uo))
    lh = float(np.abs(np.linalg.eigvalsh(0.5 * (h1n + h1n.T))).sum())
    delta = st.objective_delta(np.array([dE2]), np.array([lh - st.lam_h1]), nu)[0]
    if apply and delta < 0:
        r, b = divmod(m, st.B)
        dE = np.outer(a, dl); dE = dE + dE.T + k * np.outer(dl, dl)
        Ad = st.A @ dl; Aa = st.A @ a
        st.Pm += np.outer(Ad, a) + np.outer(Aa + k * Ad, dl)
        st.E += dE
        wr = st.w[r]; kb = wr @ wr[b]
        Enew_d = st.E @ dl
        rows = r * st.B + np.arange(st.B)
        st.Pm[rows] += np.outer(kb, Enew_d); st.A[rows] += np.outer(kb, dl); st.Y[r] += np.outer(wr[b], dl)
        st.E2 += dE2; st.q[m] = qn; st.U[m] = un; st.h1p = h1n; st._eig()
    return delta


def babai_sweep(st, nu, L, deadline, rows=None, reg=1e-9, trust=3.0):
    """행마다: 국소 2차 모형 (각도 공간, H = c*(2|a|^2 J^TJ + 2 (J^T a)(J^T a)^T)) 의 연속 최소점 주변을
    코딩 격자 위 Babai nearest-plane 으로 반올림 → 정확 평가 → 개선이면 적용."""
    from chem_qat import CODED
    m0 = st.metrics(); e2 = m0["e2"]
    ce = max(nu * max(e2 - st.tgt, 0.0) / e2, 1e-3 * nu * 1e-3)  # d obj / d E2
    step = np.ones(75); step[CODED] = 2.0
    hh = 1e-6
    M = st.q.shape[0]
    rows = np.random.permutation(M) if rows is None else rows
    acc = 0; tot = 0.0
    for m in rows:
        if time.time() > deadline:
            break
        x0 = st.q[m].astype(np.float64)
        th = np.tile(x0 / 128.0, (75, 1)); th[np.arange(75), np.arange(75)] += hh
        up = reconstruct_u_vectors(th, st.edges); u = st.U[m]
        du = (up - u[None]) / (hh * 128.0)  # per word unit (75,76)
        Js = (du[:, st.iu] * u[None, st.ju] + u[None, st.iu] * du[:, st.ju]) * st.wsym  # (75, 2926)
        a = st.A[m]; p = st.Pm[m]
        g = ce * 4 * (Js @ p)
        Ja = Js @ a
        H = ce * (2 * (a @ a) * (Js @ Js.T) + 2 * np.outer(Ja, Ja))
        H += (reg + 1e-6 * np.trace(H) / 75) * np.eye(75)
        try:
            dx = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            continue
        nrm = np.abs(dx / step).max()
        if nrm > trust:
            dx *= trust / nrm
        xs = x0 + dx
        Rc = np.linalg.cholesky(H).T  # H = Rc^T Rc, Rc upper
        z = np.empty(75); par = np.mod(x0, 2.0)
        for i in range(74, -1, -1):
            c = xs[i] - (Rc[i, i + 1:] @ (z[i + 1:] - xs[i + 1:])) / Rc[i, i]
            if step[i] == 1:
                z[i] = np.rint(c)
            else:
                z[i] = par[i] + 2 * np.rint((c - par[i]) / 2)
        qn = np.mod(z.astype(np.int64), 256)
        if np.array_equal(qn, st.q[m]):
            continue
        d = exact_row(st, m, qn, nu, apply=True)
        if d < 0:
            acc += 1; tot += d
    m1 = st.metrics()
    L(f"  babai sweep: rows {len(rows)} acc {acc} gain {tot:.5f} | e2={m1['e2']:.6f} leff={m1['leff']:.5f} gap={m1['gap']:.6f}")
    return acc


def code_sweep(st, nu, codes, L, deadline, maxn=400):
    """블록·코딩열마다 다른 아핀 코드로 바꾸는 이동: 패리티가 바뀌는 행을 각각 ±1 (더 나은 쪽) 로 옮긴다."""
    from chem_qat import CODES, CODED
    M = st.q.shape[0]
    rows_all = np.arange(M)
    ms = np.repeat(rows_all, 2 * len(CODED)); ts = np.tile(np.repeat(CODED, 2), M); ds = np.tile(np.tile([1, -1], len(CODED)), M)
    sc = st.screen(ms, ts, ds, nu).reshape(M, len(CODED), 2)
    best_d = np.where(sc[:, :, 0] <= sc[:, :, 1], 1, -1); best_v = sc.min(2)
    gro = (rows_all + N) // 16; addr = (rows_all + N) % 16
    props = []
    for bk in np.unique(gro):
        if bk == 4:
            continue
        sel = np.where(gro == bk)[0]
        for j, col in enumerate(CODED):
            c = codes[(bk, col)]
            diff = CODES[:, addr[sel]] != CODES[c, addr[sel]]  # (32,k)
            cost = (diff * best_v[sel, j][None]).sum(1); cost[c] = np.inf
            c2 = int(cost.argmin())
            if cost[c2] < 0:
                props.append((cost[c2], bk, col, j, c2, sel[diff[c2]]))
    props.sort(key=lambda x: x[0])
    acc = 0; tried = 0
    for (pc, bk, col, j, c2, rws) in props[:maxn]:
        if time.time() > deadline:
            break
        tried += 1
        tot = 0.0; done = []
        for r in rws:
            d = int(best_d[r, j])
            tot += st.exact_move(r, col, d, nu, apply=True, force=True); done.append((r, d))
        if tot < 0:
            codes[(bk, col)] = c2; acc += 1
        else:
            for r, d in reversed(done):
                st.exact_move(r, col, -d, nu, apply=True, force=True)
    m0 = st.metrics()
    L(f"  code sweep: props {len(props)} tried {tried} acc {acc} | e2={m0['e2']:.6f} leff={m0['leff']:.5f} gap={m0['gap']:.6f}")
    return acc


def refit_state(st, M, R, B, tgt, log, iters=40):
    u = torch.tensor(st.U.reshape(R, B, N))
    w2, W2, m = refit_wW(M, u, torch.tensor(st.w), torch.tensor(st.W), tgt, iters=iters, log=log)
    return w2.numpy(), W2.numpy(), m


def run(a):
    t0 = time.time()
    P = setup(PUB); M = Metrics(P)
    edges = np.load(PUB)["tree_edges"]
    z = np.load(a.init)
    if "q" in z.files:
        q = z["q"].copy(); w0, W0 = z["w"], z["W"]; _, codes = project_words(q.astype(float))
    elif "U" in z.files and "angle_words" not in z.files:
        from starter.task2_angles.trees import tree_angles
        U0 = z["U"]; q, codes = project_words(tree_angles(U0.reshape(-1, N), np.load(PUB)["tree_edges"]) * 128.0); w0, W0 = z["w"], z["W"]
    elif "theta" in z.files:
        q, codes = project_words(z["theta"] * 128.0); w0, W0 = z["w"], z["W"]
    elif "angle_words" in z.files:
        q = z["angle_words"][N:].copy(); inp = load_inputs(a.init); w0, W0 = inp.w, inp.W
        if a.jitter:
            rng = np.random.default_rng(a.seed)
            m = rng.random(q.shape) < a.jitter
            step = np.where(np.arange(75) < 15, 1, 2)[None] * rng.choice([-1, 1], q.shape)
            q = np.where(m, (q + step) % 256, q)
        _, codes = project_words(q.astype(float))
    log = open(OUT / f"{a.tag}.log", "w")

    def L(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    R, B, C = np.asarray(w0).shape
    st = State(P, q, w0, W0, edges, L); st.tgt = a.tgt; st.gfloor = GAP_FLOOR + 3e-4
    # cross-check with torch Metrics
    with torch.no_grad():
        mt = M(torch.tensor(st.U.reshape(R, B, N)), torch.tensor(st.w), torch.tensor(st.W))
    L(f"[{a.tag}] start {st.metrics()} | torch e2={mt['e2'].item():.6f} leff={mt['leff'].item():.5f} ({time.time()-t0:.0f}s)")
    nu = a.nu if a.init_nu is None else a.init_nu
    rng_sa = np.random.default_rng(a.seed + 7)
    deadline = t0 + a.minutes * 60
    best = None
    sweep = 0
    while time.time() < deadline:
        sweep += 1
        ms, ts, ds = st.candidates()
        sc = st.screen(ms, ts, ds, nu)
        T = a.sa * (a.sa_decay ** (sweep - 1)) if a.sa > 0 else 0.0
        if T > 0:
            thr = T * rng_sa.exponential(1.0, len(sc))
            order = np.where(sc < thr)[0]; rng_sa.shuffle(order); order = order[: a.topk]
        else:
            thr = np.zeros(len(sc))
            order = np.argsort(sc)
            order = order[sc[order] < 0][: a.topk]
        acc = 0; tried = 0; touched = set()
        for i in order:
            if time.time() > deadline:
                break
            tried += 1
            dlt = st.exact_move(ms[i], ts[i], ds[i], nu, apply=True, thr=thr[i])
            if dlt < thr[i]:
                acc += 1
        if a.babai:
            acc += babai_sweep(st, nu, L, deadline)
        if a.codes and acc < a.code_when:
            acc += code_sweep(st, nu, codes, L, deadline)
        m0 = st.metrics()
        L(f"  sweep {sweep}: cand<0 {len(order)} tried {tried} acc {acc} | e2={m0['e2']:.6f} leff={m0['leff']:.5f} gap={m0['gap']:.6f} nu={nu:.3g} {time.time()-t0:.0f}s")
        if sweep % a.refit_every == 0 or acc == 0:
            # exact recompute + (w,W) refit
            st.set(st.q, st.w, st.W)
            w2, W2, mm = refit_state(st, M, R, B, max(a.tgt, float(m0['e2'])), L)
            st.set(st.q, w2, W2)
            m0 = st.metrics()
            feas = m0["e2"] <= a.tgt + 2e-5 and m0["gap"] >= GAP_FLOOR + 1e-4
            if feas and (best is None or m0["leff"] < best[0]):
                best = (m0["leff"], dict(m0), st.q.copy(), st.w.copy(), st.W.copy())
                np.savez(OUT / f"{a.tag}_best.npz", q=st.q, w=st.w, W=st.W)
            np.savez(OUT / f"{a.tag}_last.npz", q=st.q, w=st.w, W=st.W)
            L(f"  refit -> e2={m0['e2']:.6f} leff={m0['leff']:.5f} gap={m0['gap']:.6f} feas={feas} best={best[0] if best else None}")
            if m0["e2"] > a.tgt + 2e-5:
                nu *= a.nu_mult
            if acc == 0 and m0["e2"] <= a.tgt + 2e-5:
                nu *= 1.0  # converged at this nu
    res = dict(tag=a.tag, init=str(a.init), sweeps=sweep, best=best[1] if best else None, minutes=(time.time() - t0) / 60)
    np.savez(OUT / f"{a.tag}_last.npz", q=st.q, w=st.w, W=st.W)
    if best:
        q, wb, Wb = best[2], best[3], best[4]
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
    (OUT / f"{a.tag}.json").write_text(json.dumps(res, indent=1, default=float))
    L(f"[{a.tag}] DONE {json.dumps(res, default=float)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("init"); ap.add_argument("--tag", required=True)
    ap.add_argument("--tgt", type=float, default=0.0199)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--nu", type=float, default=3e4); ap.add_argument("--nu_mult", type=float, default=2.0)
    ap.add_argument("--topk", type=int, default=3000); ap.add_argument("--refit_every", type=int, default=3)
    ap.add_argument("--jitter", type=float, default=0.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--codes", type=int, default=1); ap.add_argument("--babai", type=int, default=0); ap.add_argument("--sa", type=float, default=0.0); ap.add_argument("--sa_decay", type=float, default=0.9); ap.add_argument("--code_when", type=int, default=100); ap.add_argument("--init_nu", type=float, default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    run(a)
