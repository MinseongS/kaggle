"""격자 상태 (q, w, W) → (w,W) ALM 재적합 (e2 <= tgt, gap >= floor) → one-body 코딩 단어 → 공식 evaluate_words.
Usage: uv run python src/chem_finalize.py <state.npz(q,w,W)> <out_sub.npz> [--tgt 0.0199] [--minutes 20]"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from chem_qat import PUB, N, project_words, onebody_coded, check_coded, load_inputs, evaluate_words, reconstruct_u_vectors
from chem_cont_opt import setup, Metrics, GAP_FLOOR
torch.set_default_dtype(torch.float64)

ap = argparse.ArgumentParser(); ap.add_argument("state"); ap.add_argument("out")
ap.add_argument("--tgt", type=float, default=0.0199); ap.add_argument("--minutes", type=float, default=20)
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--rho", type=float, default=1e4); ap.add_argument("--outers", type=int, default=40)
a = ap.parse_args(); torch.set_num_threads(a.threads)
t0 = time.time()
P = setup(PUB); M = Metrics(P); edges = np.load(PUB)["tree_edges"]
z = np.load(a.state); q = z["q"]; _, codes = project_words(q.astype(float))
R, B, C = z["w"].shape
u = torch.tensor(reconstruct_u_vectors(q / 128.0, edges).reshape(R, B, N))
w = torch.tensor(z["w"].copy(), requires_grad=True); W = torch.tensor(z["W"].copy(), requires_grad=True)
tg = GAP_FLOOR + 3e-4; ye, yg, rho = 300.0, 10.0, a.rho
best = None
for outer in range(a.outers):
    opt = torch.optim.LBFGS([w, W], lr=1, max_iter=25, history_size=30, line_search_fn="strong_wolfe")
    for _ in range(4):
        def closure():
            opt.zero_grad(); m = M(u, w, W)
            ce = m["e2"] - a.tgt; cg = tg - m["gap"]
            loss = m["leff"] + (torch.relu(ye + rho * ce) ** 2 - ye ** 2 + torch.relu(yg + rho * cg) ** 2 - yg ** 2) / (2 * rho)
            loss.backward(); return loss
        opt.step(closure)
    with torch.no_grad():
        m = M(u, w, W)
    e2, gap, le = m["e2"].item(), m["gap"].item(), m["leff"].item()
    ye = max(0.0, ye + rho * (e2 - a.tgt)); yg = max(0.0, yg + rho * (tg - gap))
    feas = e2 <= a.tgt + 1e-6 and gap >= GAP_FLOOR + 5e-5
    if feas and (best is None or le < best[0]):
        best = (le, w.detach().numpy().copy(), W.detach().numpy().copy())
    print(f"outer {outer}: leff={le:.5f} e2={e2:.6f} gap={gap:.6f} y=({ye:.1f},{yg:.1f}) feas={feas} best={best[0] if best else None} {time.time()-t0:.0f}s", flush=True)
    if time.time() - t0 > a.minutes * 60:
        break
res = dict(state=a.state, best_leff=best[0] if best else None)
if best:
    wb, Wb = best[1], best[2]
    words = np.zeros((N + R * B, N - 1), np.int64); words[N:] = q
    sub = dict(np.load(PUB)); sub["W"] = wb; sub["H2_I"] = Wb + wb.sum(1)
    uu = reconstruct_u_vectors(q / 128.0, edges); sub["U"] = (uu / np.linalg.norm(uu, axis=1, keepdims=True)).reshape(R, B, N)
    inp2 = load_inputs(sub)
    words[:N] = onebody_coded(inp2, words, edges, codes, sweeps=4)
    mo = evaluate_words(inp2, words, edges, 8)
    res["official"] = {k: float(v) for k, v in mo.items()}; res["coding_violations"] = check_coded(words)
    sub["angle_words"] = words; np.savez(a.out, **sub)
print(json.dumps(res))
