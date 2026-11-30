"""H2 follow-up: group-conditional re-ranking with likelihood features.

For each confusion group G, a multinomial LR is trained (GroupKFold, prompt groups) on rows whose
true label is in G, with features = [log base probs of G members (renormalised in G)] (+ lik feats).
At inference it redistributes the base mass p(G) inside G. The control arm uses only base log
probs, so (lik - control) isolates the likelihood contribution from mere recalibration.

uv run python src/likcond.py
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cvlib import LABELS, OUT, folds, load_train, per_class_recall
from stacklab import load_public, logmix, score

GROUPS = [
    ["claude-fable-5", "glm-5.3", "glm-5.3-flash"],
    ["gemini-3.7-flash", "gemini-3.8-flash"],
    ["gpt-5.6-sol", "gpt-5.6-luna", "gpt-5.6-terra"],
]
WEAK = ["claude-fable-5", "glm-5.3", "glm-5.3-flash", "gemini-3.7-flash", "gpt-5.6-sol"]


def lik_X(tr):
    tags = ["glm9", "glmedge", "phi4", "q17"]
    F = {t: np.load(OUT / "lik" / f"{t}.npy") for t in tags}
    X = np.hstack([F[t] for t in tags] + [F[t][:, :1] - F["q17"][:, :1] for t in tags if t != "q17"])
    return X


def rerank(tr, base, X, C, blend):
    y = tr.y.values
    out = base.copy()
    for G in GROUPS:
        gi = np.array([LABELS.index(g) for g in G])
        pg = base[:, gi]
        mass = pg.sum(1, keepdims=True)
        lpg = np.log(pg / mass + 1e-9)
        Z = lpg if X is None else np.hstack([lpg, X])
        cond = np.zeros_like(pg)
        for tri, vai in folds(tr):
            m = np.isin(y[tri], gi)
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
            clf.fit(Z[tri][m], y[tri][m])
            order = [list(clf.classes_).index(g) for g in gi]
            cond[vai] = clf.predict_proba(Z[vai])[:, order]
        # geometric blend of base conditional and re-ranked conditional
        lc = (1 - blend) * lpg + blend * np.log(cond + 1e-9)
        c = np.exp(lc - lc.max(1, keepdims=True))
        c /= c.sum(1, keepdims=True)
        out[:, gi] = c * mass
    return out


def main():
    tr = load_train()
    y = tr.y.values
    base = logmix(list(load_public(tr).values()), [1.0] * 6)
    s0 = score(tr, base)
    r0 = per_class_recall(y, base)
    print("base6", s0)
    X = lik_X(tr)
    rows = []
    for C in [0.03, 0.1, 0.3]:
        for blend in [0.5, 1.0]:
            for arm, feats in [("control", None), ("lik", X)]:
                p = rerank(tr, base, feats, C, blend)
                s = score(tr, p)
                r = per_class_recall(y, p)
                rows.append((C, blend, arm, s["bacc"], s["m2"], s["weak6"], round(float((r[WEAK] - r0[WEAK]).mean()), 4)))
                print(f"C={C} blend={blend} {arm:7s} {s}  d_bacc {s['bacc'] - s0['bacc']:+.4f} "
                      f"d_m2 {s['m2'] - s0['m2']:+.4f} weak5 recall d {rows[-1][-1]:+.4f}", flush=True)
    import pandas as pd
    pd.DataFrame(rows, columns=["C", "blend", "arm", "bacc", "m2", "weak6", "d_weak5"]).to_csv(OUT / "lik" / "cond.csv", index=False)


if __name__ == "__main__":
    main()
