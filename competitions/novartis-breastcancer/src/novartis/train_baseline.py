"""Day-1 Multi-Model Survival Baseline + Distribution-Shift Stress Suite.

Evaluates 4 orthogonal survival paradigms on fixed 15-fold (5x3) CV:
  1. PenalizedCoxPH (exact Breslow L2 Cox)
  2. XGBCoxModel (depth-2 regularized XGBoost survival:cox)
  3. CatBoostCoxModel (depth-3 oblivious-tree Cox)
  4. LGBMartingaleModel (Huber LightGBM on fold-internal Nelson-Aalen martingale residuals)

Shift Stress Tests (all evaluated using models trained ONLY on standard Day<=99 train folds):
  - CV_reg       : standard Day<=99 validation folds (registry distribution)
  - CV_day56     : validation folds truncated at Day<=56 (temporal / visit-schedule shift)
  - CV_no_qsecg  : validation folds with ECG/QS1/QS2 masked to NaN (trial missingness shift)
  - CV_composite : 0.50 * CV_reg + 0.30 * CV_day56 + 0.20 * CV_no_qsecg
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from novartis.cv import make_survival_folds
from novartis.features import build_features
from novartis.metrics import harrell_cindex, rank_within_studytype
from novartis.models import (
    CatBoostCoxModel,
    LGBMartingaleModel,
    PenalizedCoxPH,
    XGBCoxModel,
)


def _rank01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 1:
        return np.full_like(x, 0.5)
    return (rankdata(x, method="average") - 0.5) / len(x)


def mask_cols_by_prefix(df: pd.DataFrame, prefixes: tuple[str, ...]) -> pd.DataFrame:
    out = df.copy()
    cols = [c for c in out.columns if c.startswith(prefixes)]
    out[cols] = np.nan
    return out


def evaluate_model_family(
    name: str,
    model_fn,
    X99: pd.DataFrame,
    X56: pd.DataFrame,
    X_mask: pd.DataFrame,
    X_test: pd.DataFrame,
    T: np.ndarray,
    E: np.ndarray,
    folds: list[tuple[int, int, np.ndarray, np.ndarray]],
) -> dict:
    n = len(T)
    n_repeats = max(rep for rep, _, _, _ in folds) + 1
    oof_reg = np.zeros((n_repeats, n), dtype=np.float64)
    oof_d56 = np.zeros((n_repeats, n), dtype=np.float64)
    oof_msk = np.zeros((n_repeats, n), dtype=np.float64)
    test_preds = np.zeros((len(folds), len(X_test)), dtype=np.float64)

    fold_reg, fold_d56, fold_msk = [], [], []
    t0 = time.time()

    X99_np = X99.to_numpy(dtype=np.float64)
    X56_np = X56.to_numpy(dtype=np.float64)
    Xmk_np = X_mask.to_numpy(dtype=np.float64)
    Xte_np = X_test.to_numpy(dtype=np.float64)

    for fi, (rep, _fold, tr_idx, va_idx) in enumerate(folds):
        model = model_fn(seed=42 + fi)
        model.fit(X99_np[tr_idx], T[tr_idx], E[tr_idx])

        p_reg = model.predict(X99_np[va_idx])
        p_d56 = model.predict(X56_np[va_idx])
        p_msk = model.predict(Xmk_np[va_idx])

        fold_reg.append(harrell_cindex(T[va_idx], E[va_idx], p_reg))
        fold_d56.append(harrell_cindex(T[va_idx], E[va_idx], p_d56))
        fold_msk.append(harrell_cindex(T[va_idx], E[va_idx], p_msk))

        oof_reg[rep, va_idx] = _rank01(p_reg)
        oof_d56[rep, va_idx] = _rank01(p_d56)
        oof_msk[rep, va_idx] = _rank01(p_msk)
        test_preds[fi] = _rank01(model.predict(Xte_np))

    elapsed = time.time() - t0
    oof_reg_mean = oof_reg.mean(axis=0)
    oof_d56_mean = oof_d56.mean(axis=0)
    oof_msk_mean = oof_msk.mean(axis=0)

    cv_reg = float(np.mean(fold_reg))
    cv_d56 = float(np.mean(fold_d56))
    cv_msk = float(np.mean(fold_msk))
    cv_comp = 0.50 * cv_reg + 0.30 * cv_d56 + 0.20 * cv_msk

    return {
        "name": name,
        "cv_reg_mean": cv_reg,
        "cv_reg_std": float(np.std(fold_reg)),
        "cv_day56_mean": cv_d56,
        "cv_no_qsecg_mean": cv_msk,
        "cv_composite": cv_comp,
        "oof_reg_cindex": harrell_cindex(T, E, oof_reg_mean),
        "oof_day56_cindex": harrell_cindex(T, E, oof_d56_mean),
        "oof_no_qsecg_cindex": harrell_cindex(T, E, oof_msk_mean),
        "elapsed_sec": round(elapsed, 2),
        "oof_reg": oof_reg,
        "oof_d56": oof_d56,
        "oof_msk": oof_msk,
        "test_rank": test_preds.mean(axis=0),
    }


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    data_dir = root / "data"
    out_dir = root / "outputs" / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_csv(data_dir / "train.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    t0 = time.time()
    X99 = build_features(data_dir, "train", max_day=99.0)
    X56 = build_features(data_dir, "train", max_day=56.0)
    X_mask = mask_cols_by_prefix(X99, ("ecg_", "qs1_", "qs2_"))
    X_test = build_features(data_dir, "test", max_day=99.0)
    print(f"[features] built X99={X99.shape}, X56={X56.shape}, X_test={X_test.shape} in {time.time() - t0:.2f}s")

    folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)

    specs = [
        ("cox_l2", lambda seed: PenalizedCoxPH(l2_alpha=0.25)),
        ("xgb_cox", lambda seed: XGBCoxModel(seed=seed)),
        ("cat_cox", lambda seed: CatBoostCoxModel(seed=seed)),
        ("lgb_mart", lambda seed: LGBMartingaleModel(seed=seed)),
    ]

    results = {}
    for name, fn in specs:
        res = evaluate_model_family(name, fn, X99, X56, X_mask, X_test, T, E, folds)
        results[name] = res
        print(
            f"[{name:9s}] CV_reg={res['cv_reg_mean']:.5f}±{res['cv_reg_std']:.4f} | "
            f"CV_d56={res['cv_day56_mean']:.5f} | CV_msk={res['cv_no_qsecg_mean']:.5f} | "
            f"Comp={res['cv_composite']:.5f} | OOF={res['oof_reg_cindex']:.5f} ({res['elapsed_sec']}s)"
        )

    # Equal-weight rank blend across all 4 orthogonal families
    names = list(results.keys())
    blend_reg = np.mean([results[k]["oof_reg"] for k in names], axis=0)
    blend_d56 = np.mean([results[k]["oof_d56"] for k in names], axis=0)
    blend_msk = np.mean([results[k]["oof_msk"] for k in names], axis=0)

    b_fold_reg, b_fold_d56, b_fold_msk = [], [], []
    for rep, _fold, _, va_idx in folds:
        b_fold_reg.append(harrell_cindex(T[va_idx], E[va_idx], blend_reg[rep, va_idx]))
        b_fold_d56.append(harrell_cindex(T[va_idx], E[va_idx], blend_d56[rep, va_idx]))
        b_fold_msk.append(harrell_cindex(T[va_idx], E[va_idx], blend_msk[rep, va_idx]))

    b_reg = float(np.mean(b_fold_reg))
    b_d56 = float(np.mean(b_fold_d56))
    b_msk = float(np.mean(b_fold_msk))
    b_comp = 0.50 * b_reg + 0.30 * b_d56 + 0.20 * b_msk
    b_oof = harrell_cindex(T, E, blend_reg.mean(axis=0))
    print(
        f"[blend_eq ] CV_reg={b_reg:.5f}±{float(np.std(b_fold_reg)):.4f} | "
        f"CV_d56={b_d56:.5f} | CV_msk={b_msk:.5f} | "
        f"Comp={b_comp:.5f} | OOF={b_oof:.5f}"
    )

    # Pairwise rank correlation across OOF predictions (diversity check)
    oof_mat = np.column_stack([results[k]["oof_reg"].mean(axis=0) for k in names])
    corr = np.corrcoef(oof_mat, rowvar=False)
    print("[diversity] OOF rank correlation matrix:", names)
    print(np.round(corr, 4))

    # Build verified submission on placeholder test.csv with within-STUDYTYPE rank normalization
    test_raw = np.mean([results[k]["test_rank"] for k in names], axis=0)
    test_pred = rank_within_studytype(test_raw, te_df["STUDYTYPE"].to_numpy())
    sub = pd.DataFrame({"USUBJID": te_df["USUBJID"], "prediction": test_pred})
    sub_path = out_dir / "baseline_sub.csv"
    sub.to_csv(sub_path, index=False)

    summary = {
        "n_train": int(len(tr_df)),
        "n_features": int(X99.shape[1]),
        "cv_scheme": "5-fold x 3-repeat StratifiedKFold(PROGRESS, PROGRESSDAY quartile)",
        "models": {
            k: {m: v for m, v in res.items() if not isinstance(v, np.ndarray)}
            for k, res in results.items()
        },
        "blend_eq": {
            "cv_reg_mean": b_reg,
            "cv_reg_std": float(np.std(b_fold_reg)),
            "cv_day56_mean": b_d56,
            "cv_no_qsecg_mean": b_msk,
            "cv_composite": b_comp,
            "oof_reg_cindex": b_oof,
            "oof_day56_cindex": harrell_cindex(T, E, blend_d56.mean(axis=0)),
            "oof_no_qsecg_cindex": harrell_cindex(T, E, blend_msk.mean(axis=0)),
        },
        "oof_corr": {names[i]: {names[j]: round(float(corr[i, j]), 4) for j in range(len(names))} for i in range(len(names))},
        "submission_path": str(sub_path),
    }
    (out_dir / "baseline_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[saved] {sub_path} (rows={len(sub)}, finite={np.isfinite(sub['prediction']).all()})")
    print(f"[saved] {out_dir / 'baseline_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
