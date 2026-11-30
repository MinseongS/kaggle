"""H7: length-gated member weights on the F1 stack lab (6 public OOFs).

Hypothesis: member reliability depends on text length (short <=60 words acc 0.447 vs 150+ 0.674, e012),
so per-length-bin log-mix weights (+ per-bin temperature) fit on train folds beat one global weight
vector by m2 >= +0.008 on held-out folds (nested prompt GroupKFold, many seeds).

Variants
  eq      : equal log-mean (base6)
  glob    : one weight vector (6) fit on outer-train folds
  bin     : per-length-bin weight vectors (3x6)
  bin_t   : per-bin weights + per-bin temperature
Objective: class-balanced NLL on outer-train rows. Output: outputs/h7/results.csv + summary.

uv run python src/h7_lengate.py --seeds 0 1 ... 19
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from cvlib import OUT, bacc, load_train, m_cut_score, per_class_recall
from stacklab import WEAK6, load_public

BINS = [0, 60, 150, 10**9]


def mix(logs: np.ndarray, w: np.ndarray, t: float = 1.0) -> np.ndarray:
    # logs: (M, N, C); w: (M,)
    lp = np.tensordot(w, logs, axes=1) / w.sum() / t
    e = np.exp(lp - lp.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def bal_nll(p: np.ndarray, y: np.ndarray) -> float:
    cw = 1.0 / np.bincount(y, minlength=p.shape[1])[y]
    return float(-(cw * np.log(p[np.arange(len(y)), y] + 1e-12)).sum() / cw.sum())


def fit(logs, y, temp: bool):
    m = logs.shape[0]

    def unpack(x):
        w = np.exp(x[:m])
        t = np.exp(x[m]) if temp else 1.0
        return w, t

    def obj(x):
        w, t = unpack(x)
        return bal_nll(mix(logs, w, t), y) + 1e-3 * float((x[:m] ** 2).sum())

    x0 = np.zeros(m + (1 if temp else 0))
    r = minimize(obj, x0, method="L-BFGS-B")
    return unpack(r.x)


def run_seed(tr, logs, lbin, seed):
    y = tr.y.values
    g = tr.prompt_id.values
    rng = np.random.RandomState(seed)
    ug = np.unique(g)
    perm = dict(zip(ug, rng.permutation(len(ug))))
    gg = np.array([perm[v] for v in g])
    n, c = len(y), logs.shape[2]
    out = {k: np.zeros((n, c)) for k in ["eq", "glob", "bin", "bin_t"]}
    m = logs.shape[0]
    for trn, val in GroupKFold(5).split(np.zeros(n), y, gg):
        out["eq"][val] = mix(logs[:, val], np.ones(m))
        w, _ = fit(logs[:, trn], y[trn], False)
        out["glob"][val] = mix(logs[:, val], w)
        for b in range(len(BINS) - 1):
            tb = trn[lbin[trn] == b]
            vb = val[lbin[val] == b]
            if len(vb) == 0:
                continue
            w, _ = fit(logs[:, tb], y[tb], False)
            out["bin"][vb] = mix(logs[:, vb], w)
            w, t = fit(logs[:, tb], y[tb], True)
            out["bin_t"][vb] = mix(logs[:, vb], w, t)
    rows = []
    for k, p in out.items():
        rec = per_class_recall(y, p)
        rows.append({"seed": seed, "variant": k, "bacc": bacc(y, p),
                     "m2": m_cut_score(tr, p, 2, draws=30), "weak6": float(rec[WEAK6].mean()),
                     "short_acc": float((p.argmax(1) == y)[lbin == 0].mean())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=list(range(20)))
    a = ap.parse_args()
    tr = load_train()
    pub = load_public(tr)
    logs = np.stack([np.log(v + 1e-9) for v in pub.values()])
    wc = tr.text.str.split().str.len().values
    lbin = np.digitize(wc, BINS[1:-1], right=True)
    print("bin sizes", np.bincount(lbin), flush=True)
    od = OUT / "h7"
    od.mkdir(exist_ok=True)
    rows = []
    for s in a.seeds:
        t0 = time.time()
        rows += run_seed(tr, logs, lbin, s)
        df = pd.DataFrame(rows)
        df.to_csv(od / "results.csv", index=False)
        print(f"seed {s} done {time.time()-t0:.0f}s", flush=True)
        print(df[df.seed == s].round(4).to_string(index=False), flush=True)
    mean = df.groupby("variant")[["bacc", "m2", "weak6", "short_acc"]].mean()
    print("\nseed mean\n", mean.round(4).to_string())
    d = mean - mean.loc["glob"]
    print("\ndelta vs glob\n", d.round(4).to_string())
    for v in ["bin", "bin_t"]:
        dm = d.loc[v, "m2"]
        print(f"{v}: {'ACCEPT' if dm >= 0.008 else ('REJECT' if dm < 0.003 else 'BORDER')} (d_m2 {dm:+.4f})")
    print("FINISHED")


if __name__ == "__main__":
    main()
