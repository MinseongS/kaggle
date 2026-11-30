"""H2 evaluation: pair win rates per feature, LR OOF on likelihood features, stack lab contribution.

Acceptance (HYPOTHESES H2): >=2 pairs with win rate >= 0.65 AND (stack lab bacc +0.010 or pair recall +0.05).
Reject: all pairs <= 0.58.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cvlib import LABELS, OUT, bacc, folds, load_train, per_class_recall
from likfeat import FN
from stacklab import load_public, logmix, score

PAIRS = [("claude-fable-5", "glm-5.3"), ("claude-fable-5", "glm-5.3-flash"), ("glm-5.3", "glm-5.3-flash"),
         ("gemini-3.7-flash", "gemini-3.8-flash"), ("gpt-5.6-sol", "gpt-5.6-terra"),
         ("gpt-5.6-sol", "gpt-5.6-luna"), ("kimi-k3", "gpt-5.5"), ("claude-opus-4-8", "claude-sonnet-5")]


def main():
    tr = load_train()
    y = tr.y.values
    tags = sorted(p.stem for p in (OUT / "lik").glob("*.npy"))
    feats = {t: np.load(OUT / "lik" / f"{t}.npy") for t in tags}
    print("scorers:", tags)

    # 1) same-prompt pair win rate: max over features of |rate - 0.5| + 0.5
    rows = []
    for t, F in feats.items():
        df = pd.DataFrame(F, columns=FN).assign(model=tr.model.values, pid=tr.prompt_id.values)
        for a, b in PAIRS:
            xa = df[df.model == a].set_index("pid")
            xb = df[df.model == b].set_index("pid")
            j = xa.index.intersection(xb.index)
            best = max(((abs((xa.loc[j, c] > xb.loc[j, c]).mean() - 0.5) + 0.5, c) for c in FN))
            rows.append({"scorer": t, "pair": f"{a}|{b}", "win": round(best[0], 3), "feat": best[1], "n": len(j)})
    # cross-scorer difference features (e.g. lp under glm minus lp under qwen)
    if len(feats) >= 2:
        base = feats.get("q17")
        for t, F in feats.items():
            if t == "q17" or base is None:
                continue
            d = F[:, 0] - base[:, 0]
            df = pd.DataFrame({"d": d, "model": tr.model.values, "pid": tr.prompt_id.values})
            for a, b in PAIRS:
                xa = df[df.model == a].set_index("pid").d
                xb = df[df.model == b].set_index("pid").d
                j = xa.index.intersection(xb.index)
                r = (xa[j] > xb[j]).mean()
                rows.append({"scorer": f"{t}-q17", "pair": f"{a}|{b}", "win": round(abs(r - 0.5) + 0.5, 3),
                             "feat": "lp_diff", "n": len(j)})
    pw = pd.DataFrame(rows)
    piv = pw.pivot_table(index="pair", columns="scorer", values="win")
    print("\npair win rate (best single feature; 0.65 = accept line, <=0.58 = reject line)\n", piv.to_string())
    pw.to_csv(OUT / "lik" / "pairs.csv", index=False)
    # NOTE: best-of-11 features is optimistic; ~+0.03 selection bias at n=150

    # 2) LR OOF on all likelihood features (+ cross-scorer diffs)
    X = np.hstack([feats[t] for t in tags])
    if "q17" in feats:
        X = np.hstack([X] + [feats[t][:, :1] - feats["q17"][:, :1] for t in tags if t != "q17"])
    oof = np.zeros((len(tr), len(LABELS)))
    for tri, vai in folds(tr):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))
        clf.fit(X[tri], y[tri])
        oof[vai] = clf.predict_proba(X[vai])
    np.save(OUT / "oof_lik_all.npy", oof)
    print("\nlik LR alone bacc", round(bacc(y, oof), 4))

    # 3) stack lab
    pub = load_public(tr)
    mem = list(pub.values())
    b0 = logmix(mem, [1.0] * len(mem))
    s0 = score(tr, b0)
    print("base6", s0)
    r0 = per_class_recall(y, b0)
    for w in [0.25, 0.5, 1.0]:
        p = logmix(mem + [oof], [1.0] * len(mem) + [w])
        s = score(tr, p)
        r = per_class_recall(y, p)
        weak = ["claude-fable-5", "glm-5.3", "glm-5.3-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
        print(f"base6+lik@{w}", s, "d_bacc", round(s["bacc"] - s0["bacc"], 4), "d_m2", round(s["m2"] - s0["m2"], 4),
              "pair-label recall d", round(float((r[weak] - r0[weak]).mean()), 4))


if __name__ == "__main__":
    main()
