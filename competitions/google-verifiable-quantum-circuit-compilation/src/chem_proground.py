"""H4 1단계 (QAT 보정) 대안: 점진 반올림 (progressive rounding) — 연속해에서 출발해 각도를 조금씩 코딩 격자에 고정하고,
남은 연속 각도 + w, W 를 ALM (e2 <= tgt, gap >= floor) 으로 재최적화해 보상한다. 코드 (블록·열 LSB 아핀 코드) 는 처음 투영에서 고정.
고정 순서: 매 단계 남은 각도 중 현재 격자 거리가 가장 작은 frac 비율.
Usage: uv run python src/chem_proground.py <cont.npz(U,w,W)> --tag P1 [--stages 20] [--iters 6]"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from chem_qat import PUB, OUT, N, project_words, recon_torch  # noqa: E402
from chem_cont_opt import setup, Metrics, GAP_FLOOR  # noqa: E402
from starter.task2_angles.trees import tree_angles  # noqa: E402
torch.set_default_dtype(torch.float64)

ap = argparse.ArgumentParser(); ap.add_argument("init"); ap.add_argument("--tag", required=True)
ap.add_argument("--stages", type=int, default=20); ap.add_argument("--iters", type=int, default=6)
ap.add_argument("--tgt", type=float, default=0.0199); ap.add_argument("--rho", type=float, default=1e4)
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--schedule", default="lin"); ap.add_argument("--order", default="near")
a = ap.parse_args(); torch.set_num_threads(a.threads)
t0 = time.time()
log = open(OUT / f"{a.tag}.log", "w")
def L(s):
    print(s, flush=True); log.write(s + "\n"); log.flush()
P = setup(PUB); M = Metrics(P); edges = np.load(PUB)["tree_edges"]
z = np.load(a.init)
if "theta" in z.files:
    th0 = z["theta"]
else:
    th0 = tree_angles(z["U"].reshape(-1, N), edges)
w0, W0 = z["w"], z["W"]
R, B, C = w0.shape
_, codes = project_words(th0 * 128.0)
theta = torch.tensor(th0.copy(), requires_grad=True)
w = torch.tensor(np.ascontiguousarray(w0), requires_grad=True); W = torch.tensor(np.ascontiguousarray(W0), requires_grad=True)
fixed = np.zeros(th0.shape, bool); fixval = np.zeros(th0.shape)
tg = GAP_FLOOR + 3e-4; ye, yg, rho = 300.0, 10.0, a.rho
total = fixed.size


def eff_theta():
    fm = torch.tensor(fixed); fv = torch.tensor(fixval)
    return torch.where(fm, fv, theta)


def reopt(n_outer):
    global ye, yg
    for _ in range(n_outer):
        opt = torch.optim.LBFGS([theta, w, W], lr=1, max_iter=20, history_size=30, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            u = recon_torch(eff_theta(), edges).reshape(R, B, N); m = M(u, w, W)
            ce = m["e2"] - a.tgt; cg = tg - m["gap"]
            loss = m["leff"] + (torch.relu(ye + rho * ce) ** 2 - ye ** 2 + torch.relu(yg + rho * cg) ** 2 - yg ** 2) / (2 * rho)
            loss.backward()
            if theta.grad is not None:
                theta.grad[torch.tensor(fixed)] = 0.0
            return loss
        try:
            opt.step(closure)
        except Exception as e:
            L(f"   lbfgs {type(e).__name__}")
        with torch.no_grad():
            u = recon_torch(eff_theta(), edges).reshape(R, B, N); m = M(u, w, W)
        ye = max(0.0, ye + rho * (m["e2"].item() - a.tgt)); yg = max(0.0, yg + rho * (tg - m["gap"].item()))
    return {k: float(v) for k, v in m.items()}


m = reopt(2)
L(f"[{a.tag}] start cont {m} ({time.time()-t0:.0f}s)")
for st in range(1, a.stages + 1):
    target_frac = st / a.stages if a.schedule == "lin" else 1 - (1 - st / a.stages) ** 2
    nfix = int(round(target_frac * total)) - int(fixed.sum())
    x = eff_theta().detach().numpy() * 128.0
    q, _ = project_words(x, fixed=codes)
    d = x - q; d = np.abs(d - 256.0 * np.rint(d / 256.0))
    if a.order == "far":
        d[fixed] = -np.inf
        idx = np.argsort(-d, axis=None)[:nfix]
    else:
        d[fixed] = np.inf
        idx = np.argsort(d, axis=None)[:nfix]
    ii = np.unravel_index(idx, d.shape)
    fixed[ii] = True; fixval[ii] = q[ii] / 128.0
    with torch.no_grad():
        u = recon_torch(eff_theta(), edges).reshape(R, B, N); mb = M(u, w, W)
    m = reopt(a.iters)
    L(f" stage {st}: fixed {fixed.mean():.3f} (max dist this stage {d.flat[idx[-1]]:.3f} words) after-fix e2={mb['e2'].item():.6f} leff={mb['leff'].item():.4f} | reopt e2={m['e2']:.6f} leff={m['leff']:.5f} gap={m['gap']:.6f} y=({ye:.0f},{yg:.0f}) {time.time()-t0:.0f}s")
    np.savez(OUT / f"{a.tag}_state.npz", theta=eff_theta().detach().numpy(), w=w.detach().numpy(), W=W.detach().numpy(), fixed=fixed)
qf = np.rint(fixval * 128.0).astype(np.int64) % 256
np.savez(OUT / f"{a.tag}_last.npz", q=qf, w=w.detach().numpy(), W=W.detach().numpy())
L(f"[{a.tag}] DONE final lattice e2={m['e2']:.6f} leff={m['leff']:.5f} gap={m['gap']:.6f} ({time.time()-t0:.0f}s)")
