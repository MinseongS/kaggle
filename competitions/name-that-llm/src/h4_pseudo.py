"""H4: test-time adaptation by pseudo-labels on the held-out fold (simulated hidden test).

e008 setup fixed (TF-IDF char1-5 + word1-2, LinearSVC C=0.3, pool 6000/label match_weight, pool_w 0.5).
Per prompt-GroupKFold fold, the held-out fold plays the hidden test:
  q0      : e008 baseline prediction
  qXX     : add the top XX% most confident held-out rows with their predicted label (weight pw), refit, re-predict
  qXXs    : same, but labels/confidence taken after partial sinkhorn (0.3) -> balanced pseudo-label mass
  q50w3   : q50 with pseudo weight 3 (a fold has ~540 rows vs ~4000 hidden rows -> scale the share up)
Acceptance (HYPOTHESES H4): q30 or q50 bacc >= +0.015 vs q0 (seed mean) and weak-6 recall not down. < +0.005 -> reject.

nohup uv run python src/h4_pseudo.py --seeds 0 1 2 --jobs 4 > outputs/jobs/<ts>-H4.log 2>&1 &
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

from cvlib import K, OUT, bacc, folds, load_pool, load_train, m_cut_score, per_class_recall, sinkhorn

WEAK6 = ["kimi-k3", "gemini-3.7-flash", "glm-5.3", "glm-5.3-flash", "claude-fable-5", "gpt-5.6-sol"]
# name: (fraction, use_sinkhorn, pseudo weight)
VARIANTS = {"q30": (0.3, False, 1.0), "q50": (0.5, False, 1.0), "q30s": (0.3, True, 1.0),
            "q50s": (0.5, True, 1.0), "q50w3": (0.5, False, 3.0)}


def soft(d, temp=0.1):
    e = np.exp((d - d.max(1, keepdims=True)) / temp)
    return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_label", type=int, default=6000)
    ap.add_argument("--pool_w", type=float, default=0.5)
    ap.add_argument("--C", type=float, default=0.3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    od = OUT / "h4"
    od.mkdir(exist_ok=True)
    tr = load_train()
    y = tr.y.values
    names = ["q0", *VARIANTS]
    rows = []
    t0 = time.time()
    for seed in a.seeds:
        pool = load_pool(a.per_label, seed=seed, weighted=True)
        print(f"seed {seed}: pool {len(pool)} rows", flush=True)
        oof = {v: np.zeros((len(tr), K)) for v in names}
        pacc = {v: [] for v in VARIANTS}
        for f, (ti, vi) in enumerate(folds(tr)):
            vs = [
                TfidfVectorizer(analyzer="char", ngram_range=(1, 5), sublinear_tf=True, lowercase=False,
                                min_df=3, max_features=400_000, dtype=np.float32),
                TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, lowercase=False,
                                min_df=2, max_features=200_000, token_pattern=r"(?u)\b\w+\b|[^\w\s]",
                                dtype=np.float32),
            ]
            texts = tr.text.iloc[ti].tolist() + pool.text.tolist()
            Xa = hstack([v.fit_transform(texts) for v in vs]).tocsr()
            Xv = hstack([v.transform(tr.text.iloc[vi]) for v in vs]).tocsr()
            ya = np.concatenate([y[ti], pool.y.values])
            wa = np.concatenate([np.ones(len(ti)), np.full(len(pool), a.pool_w)])
            base = soft(LinearSVC(C=a.C, class_weight="balanced").fit(Xa, ya, sample_weight=wa).decision_function(Xv))
            oof["q0"][vi] = base

            def job(v):
                frac, use_sk, pw = VARIANTS[v]
                p = sinkhorn(base, 0.3) if use_sk else base
                lab, conf = p.argmax(1), p.max(1)
                sel = np.argsort(-conf)[: int(round(frac * len(vi)))]
                X2 = vstack([Xa, Xv[sel]]).tocsr()
                y2 = np.concatenate([ya, lab[sel]])
                w2 = np.concatenate([wa, np.full(len(sel), pw)])
                clf = LinearSVC(C=a.C, class_weight="balanced").fit(X2, y2, sample_weight=w2)
                return v, soft(clf.decision_function(Xv)), float((lab[sel] == y[vi][sel]).mean())

            for v, p, acc in Parallel(n_jobs=a.jobs, prefer="threads")(delayed(job)(v) for v in VARIANTS):
                oof[v][vi] = p
                pacc[v].append(acc)
            print(f"seed {seed} fold {f} done {time.time() - t0:.0f}s", flush=True)
        for v in names:
            np.save(od / f"oof_{v}_s{seed}.npy", oof[v])
            r = per_class_recall(y, oof[v])
            rows.append({"seed": seed, "variant": v, "bacc": bacc(y, oof[v]), "m2": m_cut_score(tr, oof[v], 2),
                         "weak6": r[WEAK6].mean(), "pseudo_acc": np.mean(pacc[v]) if v in pacc else np.nan,
                         **{k: r[k] for k in WEAK6}})
        df = pd.DataFrame(rows)
        df.to_csv(od / "results.csv", index=False)
        print(df[df.seed == seed].round(4).to_string(index=False), flush=True)

    df = pd.DataFrame(rows)
    mean = df.drop(columns="seed").groupby("variant").mean()
    delta = mean - mean.loc["q0"]
    print("\nseed mean\n" + mean.round(4).to_string())
    print("\ndelta vs q0\n" + delta.round(4).to_string())
    for v in VARIANTS:
        ok = delta.loc[v, "bacc"] >= 0.015 and delta.loc[v, "weak6"] >= 0
        rej = delta.loc[v, "bacc"] < 0.005
        print(f"{v}: {'ADOPT' if ok else ('REJECT' if rej else 'BORDER')}")
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
