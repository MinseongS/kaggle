"""Champion v2 Multi-Paradigm Survival Benchmark + Shift Stress Suite.

Feature Set: build_features_v2 (p=97 clean clinical oncology + compact ECOG/VS;
  drops 263 noisy sparse codes and fragile ECG/QS registry artifacts).
Model Zoo (7 diverse estimators across 5 orthogonal survival paradigms):
  1. cox_z     : Exact Breslow L2 Cox PH (z-score)
  2. cox_rg    : Exact Breslow L2 Cox PH (fold-internal RankGauss)
  3. pair_z    : Direct Smooth Pairwise Harrell's C-index Ranker (z-score)
  4. pair_rg   : Direct Smooth Pairwise Harrell's C-index Ranker (RankGauss)
  5. xgb_cox   : Depth-2 Regularized XGBoost survival:cox
  6. xgb_aft   : Depth-2 Regularized XGBoost survival:aft (log-normal)
  7. et_mart   : Bagged ExtraTrees on fold-internal Nelson-Aalen martingale residuals
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from novartis.cv import make_survival_folds
from novartis.features import build_features_v2
from novartis.metrics import harrell_cindex, rank_within_studytype
from novartis.models import (
    ExtraTreesMartingale,
    PairwiseCIndexRanker,
    PenalizedCoxPH,
    PenalizedCoxRG,
    XGBAFTModel,
    XGBCoxModel,
)
from novartis.train_baseline import evaluate_model_family, mask_cols_by_prefix


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    data_dir = root / "data"
    out_dir = root / "outputs" / "champion"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_csv(data_dir / "train.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    t0 = time.time()
    X99 = build_features_v2(data_dir, "train", max_day=99.0)
    X56 = build_features_v2(data_dir, "train", max_day=56.0)
    X_nolong = mask_cols_by_prefix(X99, ("ecog_", "vs_"))
    X_test = build_features_v2(data_dir, "test", max_day=99.0).reindex(columns=X99.columns)
    print(f"[features_v2] X99={X99.shape}, X56={X56.shape}, X_test={X_test.shape} in {time.time() - t0:.2f}s")

    folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)

    specs = [
        ("cox_z",   lambda seed: PenalizedCoxPH(l2_alpha=1.0)),
        ("cox_rg",  lambda seed: PenalizedCoxRG(l2_alpha=1.0)),
        ("pair_z",  lambda seed: PairwiseCIndexRanker(l2_alpha=0.5, rank_gauss=False)),
        ("pair_rg", lambda seed: PairwiseCIndexRanker(l2_alpha=1.0, rank_gauss=True)),
        ("xgb_cox", lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft", lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        ("et_mart", lambda seed: ExtraTreesMartingale(seed=seed)),
    ]

    results = {}
    for name, fn in specs:
        res = evaluate_model_family(name, fn, X99, X56, X_nolong, X_test, T, E, folds)
        results[name] = res
        print(
            f"[{name:8s}] CV_reg={res['cv_reg_mean']:.5f}±{res['cv_reg_std']:.4f} | "
            f"CV_d56={res['cv_day56_mean']:.5f} | CV_nolong={res['cv_no_qsecg_mean']:.5f} | "
            f"OOF={res['oof_reg_cindex']:.5f} ({res['elapsed_sec']}s)"
        )

    names = list(results.keys())
    blend_reg = np.mean([results[k]["oof_reg"] for k in names], axis=0)
    blend_d56 = np.mean([results[k]["oof_d56"] for k in names], axis=0)
    blend_nolong = np.mean([results[k]["oof_msk"] for k in names], axis=0)

    b_fold_reg, b_fold_d56, b_fold_nolong = [], [], []
    for rep, _fold, _, va_idx in folds:
        b_fold_reg.append(harrell_cindex(T[va_idx], E[va_idx], blend_reg[rep, va_idx]))
        b_fold_d56.append(harrell_cindex(T[va_idx], E[va_idx], blend_d56[rep, va_idx]))
        b_fold_nolong.append(harrell_cindex(T[va_idx], E[va_idx], blend_nolong[rep, va_idx]))

    b_reg = float(np.mean(b_fold_reg))
    b_d56 = float(np.mean(b_fold_d56))
    b_nolong = float(np.mean(b_fold_nolong))
    # ECG/QS are completely excluded from v2 -> CV_no_qsecg == CV_reg identically!
    b_no_qsecg = b_reg
    b_comp = 0.50 * b_reg + 0.30 * b_d56 + 0.20 * b_no_qsecg
    b_oof = harrell_cindex(T, E, blend_reg.mean(axis=0))

    print(
        f"[CHAMP v2] CV_reg={b_reg:.5f}±{float(np.std(b_fold_reg)):.4f} | "
        f"CV_d56={b_d56:.5f} | CV_no_qsecg={b_no_qsecg:.5f} | CV_nolong={b_nolong:.5f} | "
        f"Comp={b_comp:.5f} | OOF={b_oof:.5f}"
    )

    oof_mat = np.column_stack([results[k]["oof_reg"].mean(axis=0) for k in names])
    corr = np.corrcoef(oof_mat, rowvar=False)
    print("[diversity] OOF rank correlation:", names)
    print(np.round(corr, 3))

    test_raw = np.mean([results[k]["test_rank"] for k in names], axis=0)
    test_pred = rank_within_studytype(test_raw, te_df["STUDYTYPE"].to_numpy())
    sub = pd.DataFrame({"USUBJID": te_df["USUBJID"], "prediction": test_pred})
    sub_path = out_dir / "champion_v2_sub.csv"
    sub.to_csv(sub_path, index=False)

    summary = {
        "version": "champion_v2",
        "n_train": int(len(tr_df)),
        "n_features": int(X99.shape[1]),
        "cv_scheme": "5-fold x 3-repeat StratifiedKFold(PROGRESS, PROGRESSDAY quartile)",
        "models": {
            k: {m: v for m, v in res.items() if not isinstance(v, np.ndarray)}
            for k, res in results.items()
        },
        "champion": {
            "cv_reg_mean": b_reg,
            "cv_reg_std": float(np.std(b_fold_reg)),
            "cv_day56_mean": b_d56,
            "cv_no_qsecg_mean": b_no_qsecg,
            "cv_no_long_mean": b_nolong,
            "cv_composite": b_comp,
            "oof_reg_cindex": b_oof,
            "oof_day56_cindex": harrell_cindex(T, E, blend_d56.mean(axis=0)),
            "oof_no_long_cindex": harrell_cindex(T, E, blend_nolong.mean(axis=0)),
        },
        "oof_corr": {names[i]: {names[j]: round(float(corr[i, j]), 4) for j in range(len(names))} for i in range(len(names))},
        "submission_path": str(sub_path),
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[saved] {out_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
