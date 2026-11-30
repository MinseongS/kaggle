"""H1: re-weight weak-5 label pool rows by train-likeness (F2 fidelity) -> does weak-5 recall / bacc rise?

One change vs e008 (TF-IDF char1-5 + word1-2, LinearSVC C=0.3, pool 6000/label match_weight sample, pool_w 0.5):
the sample weight of pool rows whose label is in WEAK5.

Per fold (prompt GroupKFold, cvlib), the fidelity scorer is fit on the TRAIN FOLD ONLY (no leakage):
  a   : e008 baseline (uniform pool_w)
  cell: weak5 rows weight = pool_w * clip(fid_cell / fid_label, 0.25, 2)   (fid = shrunk self-hit rate per label x source)
  row : weak5 rows weight = pool_w * clip(ptrue_row / mean ptrue_label, 0.1, 3)
  kg  : like `cell` but only kimi-k3 + gemini-3.7-flash (F2 rho >= 0.5 labels)
Acceptance (HYPOTHESES H1): bacc +0.015 and weak-5 mean recall +0.04 vs a (seed mean). < +0.005 -> reject.

nohup uv run python src/h1_curate.py --seeds 0 1 2 --jobs 4 > outputs/jobs/<ts>-H1.log 2>&1 &
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import hstack, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from cvlib import K, L2I, OUT, bacc, folds, load_pool, load_train, m_cut_score, per_class_recall

WEAK5 = ["kimi-k3", "gemini-3.7-flash", "glm-5.3", "glm-5.3-flash", "claude-fable-5"]
KG = ["kimi-k3", "gemini-3.7-flash"]
VARIANTS = ["a", "cell", "row", "kg"]


def soft(d, temp=0.1):
    e = np.exp((d - d.max(1, keepdims=True)) / temp)
    return e / e.sum(1, keepdims=True)


def weights(variant, pool, hit, ptrue, pool_w, shrink=50.0):
    w = np.full(len(pool), pool_w)
    if variant == "a":
        return w
    labs = KG if variant == "kg" else WEAK5
    for lab in labs:
        m = (pool.model == lab).values
        if variant == "row":
            r = ptrue[m] / max(ptrue[m].mean(), 1e-9)
            w[m] = pool_w * np.clip(r, 0.1, 3.0)
            continue
        lab_mean = hit[m].mean()
        src = pool.source_dataset.values[m]
        h = pd.Series(hit[m]).groupby(src).agg(["sum", "count"])
        fid = (h["sum"] + shrink * lab_mean) / (h["count"] + shrink)
        r = pd.Series(src).map(fid / max(lab_mean, 1e-9)).values
        w[m] = pool_w * np.clip(r, 0.25, 2.0)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_label", type=int, default=6000)
    ap.add_argument("--pool_w", type=float, default=0.5)
    ap.add_argument("--C", type=float, default=0.3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    od = OUT / "h1"
    od.mkdir(exist_ok=True)
    tr = load_train()
    y = tr.y.values
    rows = []
    t0 = time.time()
    for seed in a.seeds:
        pool = load_pool(a.per_label, seed=seed, weighted=True)
        print(f"seed {seed}: pool {len(pool)} rows", flush=True)
        oof = {v: np.zeros((len(tr), K)) for v in VARIANTS}
        for f, (ti, vi) in enumerate(folds(tr)):
            vs = [
                TfidfVectorizer(analyzer="char", ngram_range=(1, 5), sublinear_tf=True, lowercase=False,
                                min_df=3, max_features=400_000, dtype=np.float32),
                TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, lowercase=False,
                                min_df=2, max_features=200_000, token_pattern=r"(?u)\b\w+\b|[^\w\s]",
                                dtype=np.float32),
            ]
            texts = tr.text.iloc[ti].tolist() + pool.text.tolist()
            Xall = hstack([v.fit_transform(texts) for v in vs]).tocsr()
            Xt, Xp = Xall[: len(ti)], Xall[len(ti):]
            Xv = hstack([v.transform(tr.text.iloc[vi]) for v in vs]).tocsr()
            yt, yp = y[ti], pool.y.values
            sc = LinearSVC(C=a.C, class_weight="balanced").fit(Xt, yt)
            dp = sc.decision_function(Xp)
            hit = (dp.argmax(1) == yp).astype(float)
            ptrue = soft(dp)[np.arange(len(yp)), yp]
            Xa = vstack([Xt, Xp]).tocsr()
            ya = np.concatenate([yt, yp])

            def job(v):
                wa = np.concatenate([np.ones(len(ti)), weights(v, pool, hit, ptrue, a.pool_w)])
                clf = LinearSVC(C=a.C, class_weight="balanced").fit(Xa, ya, sample_weight=wa)
                return v, soft(clf.decision_function(Xv))

            for v, p in Parallel(n_jobs=a.jobs, prefer="threads")(delayed(job)(v) for v in VARIANTS):
                oof[v][vi] = p
            print(f"seed {seed} fold {f} done {time.time() - t0:.0f}s", flush=True)
        for v in VARIANTS:
            np.save(od / f"oof_{v}_s{seed}.npy", oof[v])
            r = per_class_recall(y, oof[v])
            rows.append({"seed": seed, "variant": v, "bacc": bacc(y, oof[v]), "m2": m_cut_score(tr, oof[v], 2),
                         "weak5": r[WEAK5].mean(), **{k: r[k] for k in WEAK5}})
        df = pd.DataFrame(rows)
        df.to_csv(od / "results.csv", index=False)
        print(df[df.seed == seed].round(4).to_string(index=False), flush=True)

    df = pd.DataFrame(rows)
    mean = df.drop(columns="seed").groupby("variant").mean()
    delta = mean - mean.loc["a"]
    print("\nseed mean\n" + mean.round(4).to_string())
    print("\ndelta vs a\n" + delta.round(4).to_string())
    for v in VARIANTS[1:]:
        ok = delta.loc[v, "bacc"] >= 0.015 and delta.loc[v, "weak5"] >= 0.04
        rej = delta.loc[v, "bacc"] < 0.005
        print(f"{v}: {'ADOPT' if ok else ('REJECT' if rej else 'BORDER')}")
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
