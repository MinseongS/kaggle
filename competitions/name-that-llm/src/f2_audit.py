"""F2: fold-wise source audit vs leave-one-source-out (LOSO) recall effect, weak-5 labels.

Per fold (prompt GroupKFold, cvlib):
  * vectorise train fold + pool sample once (TF-IDF char1-5 + word1-2, same as m_tfidf/e008)
  * fidelity: LinearSVC on the train fold ONLY -> score pool rows -> per (label, source) self-hit
    rate and mean margin (no leakage: the held-out fold is never used)
  * LOSO: for every (weak label, source) cell with >= MIN rows in the pool sample, refit
    train fold + pool minus that cell -> OOF on held-out fold
Output: outputs/f2/cells.csv with per cell: n, fidelity, d_recall(label), d_bacc, plus Spearman per label.

Acceptance (HYPOTHESES F2): Spearman(fidelity, -d_recall_when_removed) >= 0.5 in >= 3 labels with >= 10 sources;
< 0.2 -> reject (use LOSO directly).

nohup uv run python src/f2_audit.py --per_label 3000 > outputs/jobs/<ts>-F2.log 2>&1 &
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import hstack, vstack
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from cvlib import K, L2I, LABELS, OUT, bacc, folds, load_pool, load_train, per_class_recall

WEAK5 = ["kimi-k3", "gemini-3.7-flash", "glm-5.3", "glm-5.3-flash", "claude-fable-5"]


def soft(d, temp=0.1):
    e = np.exp((d - d.max(1, keepdims=True)) / temp)
    return e / e.sum(1, keepdims=True)


def fit_pred(Xa, ya, wa, Xb, C):
    clf = LinearSVC(C=C, class_weight="balanced").fit(Xa, ya, sample_weight=wa)
    return clf.decision_function(Xb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_label", type=int, default=3000)
    ap.add_argument("--min_rows", type=int, default=100)
    ap.add_argument("--pool_w", type=float, default=0.5)
    ap.add_argument("--C", type=float, default=0.3)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    od = OUT / "f2"
    od.mkdir(exist_ok=True)

    tr = load_train()
    pool = load_pool(a.per_label, seed=0, weighted=False)
    cnt = pool[pool.model.isin(WEAK5)].groupby(["model", "source_dataset"]).size()
    cells = [c for c, n in cnt.items() if n >= a.min_rows]
    print(f"pool {len(pool)} rows, {len(cells)} LOSO cells", flush=True)
    cell_mask = {c: ((pool.model == c[0]) & (pool.source_dataset == c[1])).values for c in cells}

    oof = {"base": np.zeros((len(tr), K))}
    oof.update({c: np.zeros((len(tr), K)) for c in cells})
    fid = {c: [] for c in cells}
    t0 = time.time()
    for f, (ti, vi) in enumerate(folds(tr)):
        texts = tr.text.iloc[ti].tolist() + pool.text.tolist()
        vs = [
            TfidfVectorizer(analyzer="char", ngram_range=(1, 5), sublinear_tf=True, lowercase=False,
                            min_df=3, max_features=400_000, dtype=np.float32),
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, lowercase=False,
                            min_df=2, max_features=200_000, token_pattern=r"(?u)\b\w+\b|[^\w\s]",
                            dtype=np.float32),
        ]
        Xall = hstack([v.fit_transform(texts) for v in vs]).tocsr()
        Xt, Xp = Xall[: len(ti)], Xall[len(ti):]
        Xv = hstack([v.transform(tr.text.iloc[vi]) for v in vs]).tocsr()
        yt, yp = tr.y.values[ti], pool.y.values

        # fidelity from train-fold-only scorer
        dp = fit_pred(Xt, yt, np.ones(len(ti)), Xp, a.C)
        hit = dp.argmax(1) == yp
        pp = soft(dp)
        ptrue = pp[np.arange(len(yp)), yp]
        for c in cells:
            m = cell_mask[c]
            fid[c].append((hit[m].mean(), ptrue[m].mean()))

        # base + LOSO refits
        def job(c):
            keep = np.ones(len(pool), bool) if c == "base" else ~cell_mask[c]
            Xa = vstack([Xt, Xp[keep]]).tocsr()
            ya = np.concatenate([yt, yp[keep]])
            wa = np.concatenate([np.ones(len(ti)), np.full(keep.sum(), a.pool_w)])
            return c, soft(fit_pred(Xa, ya, wa, Xv, a.C))

        res = Parallel(n_jobs=a.jobs, prefer="threads")(delayed(job)(c) for c in ["base"] + cells)
        for c, p in res:
            oof[c][vi] = p
        print(f"fold {f} done {time.time() - t0:.0f}s", flush=True)

    y = tr.y.values
    r0 = per_class_recall(y, oof["base"])
    b0 = bacc(y, oof["base"])
    np.save(od / "oof_base.npy", oof["base"])
    rows = []
    for c in cells:
        r = per_class_recall(y, oof[c])
        h, pt = np.mean(fid[c], 0)
        rows.append({"label": c[0], "source": c[1], "n": int(cell_mask[c].sum()), "fid_hit": round(h, 4),
                     "fid_ptrue": round(pt, 4), "d_recall_removed": round(r[c[0]] - r0[c[0]], 4),
                     "d_bacc_removed": round(bacc(y, oof[c]) - b0, 4)})
    df = pd.DataFrame(rows).sort_values(["label", "fid_hit"])
    df.to_csv(od / "cells.csv", index=False)
    print(f"base bacc {b0:.4f}; weak5 recall\n{r0[WEAK5].to_string()}")
    print(df.to_string(index=False))
    print("\nSpearman(fid_hit, -d_recall_removed) per label  [removing a good source should hurt]")
    for lab, g in df.groupby("label"):
        if len(g) >= 4:
            rho = spearmanr(g.fid_hit, -g.d_recall_removed).statistic
            print(f"  {lab:18s} n_src={len(g):2d} rho={rho:+.3f}")
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
