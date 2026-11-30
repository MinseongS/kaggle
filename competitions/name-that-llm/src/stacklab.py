"""F1 stack lab: proxy of the public LoRA stack built from public OOFs.

Base = log-mean of 6 public train OOFs (Anto Pil 4: Qwen3-14B/8B, Llama-8B LoRA + TF-IDF SVM,
Emmanuel 2: Mistral-7B, OLMo-2-7B LoRA). A candidate OOF (aligned to train order) is added
to the log-mean with weight w; we report bacc, m2 (30 draws), bottom-6 recall, and lb_gap_sd.

uv run python src/stacklab.py                                  # base only + leave-one-out
uv run python src/stacklab.py --cand outputs/oof_x.npy --w 0.5 1 2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cvlib import LABELS, OUT, bacc, lb_gap_sd, load_train, m_cut_score, per_class_recall

LAB = OUT / "probe-20261107"
PUBLIC = {
    "q14": LAB / "oofA/oof_qwen3_14b_lora.csv",
    "q8": LAB / "oofA/oof_qwen3_8b_lora.csv",
    "llama8": LAB / "oofA/oof_llama3_8b_lora.csv",
    "svm": LAB / "oofA/oof_tfidf_svm.csv",
    "mistral7": LAB / "oofE/oof_mistral7b.csv",
    "olmo7": LAB / "oofE/oof_olmo2_7b.csv",
}
WEAK6 = ["glm-5.3", "glm-5.3-flash", "claude-fable-5", "gemini-3.7-flash", "kimi-k3", "gpt-5.6-sol"]


def load_public(tr: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {}
    for k, p in PUBLIC.items():
        d = pd.read_csv(p).set_index("id")
        d = d.reindex(tr.id)
        assert d[LABELS].notna().all().all(), f"{k}: missing ids"
        v = d[LABELS].values.astype(float)
        out[k] = v / v.sum(1, keepdims=True)
    return out


def logmix(members: list[np.ndarray], w: list[float]) -> np.ndarray:
    lp = sum(wi * np.log(m + 1e-9) for wi, m in zip(w, members)) / sum(w)
    e = np.exp(lp - lp.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def score(tr: pd.DataFrame, p: np.ndarray) -> dict:
    y = tr.y.values
    rec = per_class_recall(y, p)
    return {"bacc": round(bacc(y, p), 4), "m2": round(m_cut_score(tr, p, 2, draws=30), 4),
            "weak6": round(float(rec[WEAK6].mean()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", nargs="*", default=[], help="npy OOF(s) in train order")
    ap.add_argument("--w", nargs="*", type=float, default=[1.0], help="candidate weight(s), base members have 1 each")
    ap.add_argument("--loo", action="store_true", help="leave-one-out of public members")
    ap.add_argument("--out", default=None, help="csv to append rows")
    a = ap.parse_args()

    tr = load_train()
    y = tr.y.values
    pub = load_public(tr)
    mem = list(pub.values())
    base = logmix(mem, [1.0] * len(mem))
    rows = [{"name": "base6", **score(tr, base), "d_m2": 0.0, "gap_sd": 0.0}]
    if a.loo:
        for k in pub:
            rest = [v for kk, v in pub.items() if kk != k]
            p = logmix(rest, [1.0] * len(rest))
            s = score(tr, p)
            rows.append({"name": f"base6-{k}", **s, "d_m2": round(s["m2"] - rows[0]["m2"], 4),
                         "gap_sd": round(lb_gap_sd(p, base, y), 4)})
    for c in a.cand:
        q = np.load(c)
        q = q / q.sum(1, keepdims=True)
        s0 = score(tr, q)
        rows.append({"name": f"{Path(c).stem} alone", **s0, "d_m2": None, "gap_sd": None})
        for w in a.w:
            p = logmix(mem + [q], [1.0] * len(mem) + [w])
            s = score(tr, p)
            rows.append({"name": f"base6+{Path(c).stem}@{w}", **s, "d_m2": round(s["m2"] - rows[0]["m2"], 4),
                         "gap_sd": round(lb_gap_sd(p, base, y), 4)})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print("\nbase6 per-class recall:\n", per_class_recall(y, base).sort_values().to_string())
    if a.out:
        df.to_csv(a.out, mode="a", header=not Path(a.out).exists(), index=False)


if __name__ == "__main__":
    main()
