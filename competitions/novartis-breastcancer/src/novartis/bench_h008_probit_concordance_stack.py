"""H008 2x2 Factorial & Decomposition A/B Benchmark:
Zero-Transduction Nested-OOF Empirical Probit Calibration + Subbagging +
Regularized Bounded-Simplex Pairwise Concordance Stacking + Damped v3_tree (velocity_prior_days=30.0).

Spec ID: s20270102-h008-probit-concordance-stack

Arms (2x2 Factorial + 2 Zero-Cost Decompositions):
  1) control_h006_r1        : Exact H006_r1_split_route Champion (v3 linear 4 + v2 tree 3, equal-weight val-rank blend)
  2) diag_A_v3tree_eq       : Factor A only (v3 linear 4 + damped v3_tree [p=101] tree 3, equal-weight val-rank blend)
  3) diag_B_stack_v2tree    : Factor B only (v3 linear 4 + v2 tree 3, nested 5-fold probit calibration + subbag + simplex stack)
  4) candidate_h008         : Joint Factor A + Factor B (v3 linear 4 + damped v3_tree tree 3, nested probit + subbag + simplex stack)
  5) diag_probit_eq_v3tree  : Zero-cost decomposition (candidate_h008 calibrated+subbagged Z_hat with equal weights 1/7)
  6) diag_ecdf_stack_v3tree : Zero-cost decomposition (uniform ECDF calibration + subbag + simplex stack on v3 + damped v3_tree)

Modes:
  --mode verify : Simplex concordance analytic gradient vs central finite-diff (<1e-7) & constraints,
                  EmpiricalProbitCalibrator invariants, v2(97)/v3(112)/v3_tree(101) schema/sentinel/ECG-QS checks,
                  Fold-0 full-stack single-row perturbation zero-leak/zero-transduction test (max_diff == 0.0),
                  and empty-subtable (8 header-only CSVs) inference check.
  --mode smoke  : Repeat-0 (5-fold) smoke gate across all 4 factorial arms + 2 decompositions.
  --mode full   : Full 15-fold (5x3) benchmark + weight stability + outputs/h008_ensemble_calibration/{metrics.json,h008_sub.csv}.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from novartis.cv import make_survival_folds
from novartis.features import build_features_v2, build_features_v3, build_features_v3_tree
from novartis.metrics import harrell_cindex, rank_within_studytype
from novartis.models import (
    ConditionalFoldPreprocessor,
    EmpiricalProbitCalibrator,
    ExtraTreesMartingale,
    NestedProbitConcordanceStacker,
    ObservedRankGaussPreprocessor,
    PairwiseCIndexRanker,
    PenalizedCoxPH,
    XGBAFTModel,
    XGBCoxModel,
    fit_nested_calibrated_model_fold,
    fit_simplex_concordance_weights,
    simplex_concordance_objective,
)
from novartis.train_baseline import evaluate_model_family, mask_cols_by_prefix

SPEC_ID = "s20270102-h008-probit-concordance-stack"
HYPOTHESIS_ID = "H008"
FAMILY_ID = "ensemble_and_calibration"

CONTROL_H006_R1_REP0_COMP_REF = 0.650798
CONTROL_H006_R1_FULL_COMP_REF = 0.6501477770942342

STACK_TAU = 1.5
STACK_L2_REG = 0.25
STACK_W_MIN = 0.02
STACK_W_MAX = 0.45
STACK_INNER_SPLITS = 5
STACK_CLIP_U = (0.01, 0.99)
VELOCITY_PRIOR_DAYS = 30.0


def _specs_linear_v3() -> list[tuple[str, str, str, Callable[[int], Any]]]:
    return [
        ("cox_z",   "v3", "cond_no_hinge", lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
        ("cox_rg",  "v3", "obs_rg",        lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
        ("pair_z",  "v3", "cond_no_hinge", lambda seed: PairwiseCIndexRanker(l2_alpha=0.5, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
        ("pair_rg", "v3", "obs_rg",        lambda seed: PairwiseCIndexRanker(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
    ]


def _specs_trees(view_key: str) -> list[tuple[str, str, str, Callable[[int], Any]]]:
    return [
        ("xgb_cox", view_key, "native",        lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft", view_key, "native",        lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        ("et_mart", view_key, "cond_no_hinge", lambda seed: ExtraTreesMartingale(seed=seed, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
    ]


def _specs_v2tree() -> list[tuple[str, str, str, Callable[[int], Any]]]:
    return _specs_linear_v3() + _specs_trees("v2")


def _specs_v3tree() -> list[tuple[str, str, str, Callable[[int], Any]]]:
    return _specs_linear_v3() + _specs_trees("v3_tree")


def _build_views(
    data_dir: Path,
    velocity_prior_days: float = VELOCITY_PRIOR_DAYS,
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    X99_v2 = build_features_v2(data_dir, "train", max_day=99.0)
    X56_v2 = build_features_v2(data_dir, "train", max_day=56.0)
    Xnl_v2 = mask_cols_by_prefix(X99_v2, ("ecog_", "vs_"))
    Xte_v2 = build_features_v2(data_dir, "test", max_day=99.0).reindex(columns=X99_v2.columns)

    X99_v3 = build_features_v3(data_dir, "train", max_day=99.0)
    X56_v3 = build_features_v3(data_dir, "train", max_day=56.0)
    Xnl_v3 = mask_cols_by_prefix(X99_v3, ("ecog_", "vs_"))
    Xte_v3 = build_features_v3(data_dir, "test", max_day=99.0).reindex(columns=X99_v3.columns)

    X99_v3t = build_features_v3_tree(data_dir, "train", max_day=99.0, velocity_prior_days=velocity_prior_days)
    X56_v3t = build_features_v3_tree(data_dir, "train", max_day=56.0, velocity_prior_days=velocity_prior_days)
    Xnl_v3t = mask_cols_by_prefix(X99_v3t, ("ecog_", "vs_"))
    Xte_v3t = build_features_v3_tree(
        data_dir, "test", max_day=99.0, velocity_prior_days=velocity_prior_days
    ).reindex(columns=X99_v3t.columns)

    return {
        "v2": (X99_v2, X56_v2, Xnl_v2, Xte_v2),
        "v3": (X99_v3, X56_v3, Xnl_v3, Xte_v3),
        "v3_tree": (X99_v3t, X56_v3t, Xnl_v3t, Xte_v3t),
    }


def _views_to_numpy(
    views: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]],
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    return {
        vk: (
            X99.to_numpy(dtype=np.float64),
            X56.to_numpy(dtype=np.float64),
            Xnl.to_numpy(dtype=np.float64),
            Xte.to_numpy(dtype=np.float64),
        )
        for vk, (X99, X56, Xnl, Xte) in views.items()
    }


def _run_rank_blend_arm(
    arm_name: str,
    specs: list[tuple[str, str, str, Callable[[int], Any]]],
    views: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    T: np.ndarray,
    E: np.ndarray,
    folds: list[tuple[int, int, np.ndarray, np.ndarray]],
    eval_cache: dict[tuple[str, str, str], dict],
) -> dict:
    """Exact Champion H006_r1 equal-weight validation-fold rank blend pipeline."""
    t0 = time.time()
    results: dict[str, dict] = {}
    routing: dict[str, dict[str, str | int]] = {}
    n_cache_hits = 0

    for model_name, view_key, prep_tag, model_fn in specs:
        cache_key = (model_name, view_key, prep_tag)
        X99, X56, X_nolong, X_test = views[view_key]
        if cache_key in eval_cache:
            res = eval_cache[cache_key]
            n_cache_hits += 1
        else:
            res = evaluate_model_family(model_name, model_fn, X99, X56, X_nolong, X_test, T, E, folds)
            eval_cache[cache_key] = res
        results[model_name] = res
        routing[model_name] = {
            "view": view_key,
            "prep": prep_tag,
            "n_features": int(X99.shape[1]),
        }

    names = list(results.keys())
    blend_reg = np.mean([results[k]["oof_reg"] for k in names], axis=0)
    blend_d56 = np.mean([results[k]["oof_d56"] for k in names], axis=0)
    blend_nolong = np.mean([results[k]["oof_msk"] for k in names], axis=0)

    b_fold_reg, b_fold_d56, b_fold_nolong, b_fold_comp = [], [], [], []
    for rep, _fold, _, va_idx in folds:
        r_reg = harrell_cindex(T[va_idx], E[va_idx], blend_reg[rep, va_idx])
        r_d56 = harrell_cindex(T[va_idx], E[va_idx], blend_d56[rep, va_idx])
        r_nl = harrell_cindex(T[va_idx], E[va_idx], blend_nolong[rep, va_idx])
        b_fold_reg.append(r_reg)
        b_fold_d56.append(r_d56)
        b_fold_nolong.append(r_nl)
        b_fold_comp.append(0.50 * r_reg + 0.30 * r_d56 + 0.20 * r_reg)

    b_reg = float(np.mean(b_fold_reg))
    b_d56 = float(np.mean(b_fold_d56))
    b_nolong = float(np.mean(b_fold_nolong))
    b_no_qsecg = b_reg
    b_comp = 0.50 * b_reg + 0.30 * b_d56 + 0.20 * b_no_qsecg

    used_reps = sorted({rep for rep, _, _, _ in folds})
    oof_reg_mean = blend_reg[used_reps].mean(axis=0)
    oof_d56_mean = blend_d56[used_reps].mean(axis=0)
    oof_nl_mean = blend_nolong[used_reps].mean(axis=0)

    b_oof = harrell_cindex(T, E, oof_reg_mean)
    b_oof_d56 = harrell_cindex(T, E, oof_d56_mean)
    b_oof_nl = harrell_cindex(T, E, oof_nl_mean)

    test_raw = np.mean([results[k]["test_rank"] for k in names], axis=0)
    elapsed = time.time() - t0

    used_views = sorted({v for _, v, _, _ in specs})
    n_features_by_view = {v: int(views[v][0].shape[1]) for v in used_views}
    n_features_label = "/".join(f"{v}:{n_features_by_view[v]}" for v in used_views)

    return {
        "arm_name": arm_name,
        "views_used": used_views,
        "n_features_by_view": n_features_by_view,
        "n_features_label": n_features_label,
        "cache_hits": n_cache_hits,
        "elapsed_sec": round(elapsed, 2),
        "models": {
            k: {
                "name": k,
                "view": routing[k]["view"],
                "prep": routing[k]["prep"],
                "n_features": routing[k]["n_features"],
                "cv_reg_mean": res["cv_reg_mean"],
                "cv_reg_std": res["cv_reg_std"],
                "cv_day56_mean": res["cv_day56_mean"],
                "cv_no_qsecg_mean": res["cv_reg_mean"],
                "cv_no_long_mean": res["cv_no_qsecg_mean"],
                "cv_composite": 0.50 * res["cv_reg_mean"] + 0.30 * res["cv_day56_mean"] + 0.20 * res["cv_reg_mean"],
                "oof_reg_cindex": res["oof_reg_cindex"],
                "elapsed_sec": res["elapsed_sec"],
            }
            for k, res in results.items()
        },
        "blend": {
            "cv_reg_mean": b_reg,
            "cv_reg_std": float(np.std(b_fold_reg)),
            "cv_day56_mean": b_d56,
            "cv_no_qsecg_mean": b_no_qsecg,
            "cv_no_long_mean": b_nolong,
            "cv_composite": b_comp,
            "oof_reg_cindex": b_oof,
            "oof_day56_cindex": b_oof_d56,
            "oof_no_long_cindex": b_oof_nl,
        },
        "fold_reg": np.asarray(b_fold_reg, dtype=np.float64),
        "fold_d56": np.asarray(b_fold_d56, dtype=np.float64),
        "fold_nolong": np.asarray(b_fold_nolong, dtype=np.float64),
        "fold_comp": np.asarray(b_fold_comp, dtype=np.float64),
        "test_raw": test_raw,
        "weights_per_fold": None,
        "weights_summary": None,
        "all_finite": bool(
            np.isfinite(oof_reg_mean).all()
            and np.isfinite(oof_d56_mean).all()
            and np.isfinite(oof_nl_mean).all()
            and np.isfinite(test_raw).all()
        ),
    }


def _get_or_fit_nested_fold_preds(
    model_name: str,
    view_key: str,
    prep_tag: str,
    model_fn: Callable[[int], Any],
    views_np: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    T: np.ndarray,
    E: np.ndarray,
    rep: int,
    fold: int,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    nested_cache: dict[tuple[str, str, str, int, int], dict[str, np.ndarray]],
) -> tuple[dict[str, np.ndarray], bool]:
    """Fit or reuse nested calibrated+subbagged predictions for a single (model, view, prep, rep, fold)."""
    key = (model_name, view_key, prep_tag, int(rep), int(fold))
    if key in nested_cache:
        return nested_cache[key], True

    X99_np, X56_np, Xnl_np, Xte_np = views_np[view_key]
    art = fit_nested_calibrated_model_fold(
        model_fn=model_fn,
        X_tr=X99_np[tr_idx],
        T_tr=T[tr_idx],
        E_tr=E[tr_idx],
        rep=rep,
        fold=fold,
        inner_splits=STACK_INNER_SPLITS,
        clip_u=STACK_CLIP_U,
    )
    entry = {
        "z_oof_probit": art.z_oof_probit,
        "z_oof_ecdf": art.z_oof_ecdf,
        "va_reg_probit": art.predict_calibrated(X99_np[va_idx], mode="probit"),
        "va_d56_probit": art.predict_calibrated(X56_np[va_idx], mode="probit"),
        "va_nl_probit": art.predict_calibrated(Xnl_np[va_idx], mode="probit"),
        "test_probit": art.predict_calibrated(Xte_np, mode="probit"),
        "va_reg_ecdf": art.predict_calibrated(X99_np[va_idx], mode="ecdf"),
        "va_d56_ecdf": art.predict_calibrated(X56_np[va_idx], mode="ecdf"),
        "va_nl_ecdf": art.predict_calibrated(Xnl_np[va_idx], mode="ecdf"),
        "test_ecdf": art.predict_calibrated(Xte_np, mode="ecdf"),
    }
    nested_cache[key] = entry
    return entry, False


def _run_nested_stack_arm(
    arm_name: str,
    specs: list[tuple[str, str, str, Callable[[int], Any]]],
    views: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    views_np: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    T: np.ndarray,
    E: np.ndarray,
    folds: list[tuple[int, int, np.ndarray, np.ndarray]],
    nested_cache: dict[tuple[str, str, str, int, int], dict[str, np.ndarray]],
    cal_mode: str = "probit",
    equal_weights: bool = False,
) -> dict:
    """Evaluate nested-OOF calibrated + subbagged stack (probit or ecdf, simplex or equal weights)."""
    assert cal_mode in ("probit", "ecdf")
    t0 = time.time()
    n = len(T)
    m_count = len(specs)
    n_repeats = max(rep for rep, _, _, _ in folds) + 1
    n_test = views_np[specs[0][1]][3].shape[0]

    oof_reg = np.zeros((n_repeats, n), dtype=np.float64)
    oof_d56 = np.zeros((n_repeats, n), dtype=np.float64)
    oof_nl = np.zeros((n_repeats, n), dtype=np.float64)
    test_fold_preds = np.zeros((len(folds), n_test), dtype=np.float64)

    # Also track per-model calibrated+subbagged OOFs and fold metrics
    per_m_oof_reg = {m_name: np.zeros((n_repeats, n), dtype=np.float64) for m_name, _, _, _ in specs}
    per_m_fold_reg: dict[str, list[float]] = {m_name: [] for m_name, _, _, _ in specs}
    per_m_fold_d56: dict[str, list[float]] = {m_name: [] for m_name, _, _, _ in specs}
    per_m_fold_nl: dict[str, list[float]] = {m_name: [] for m_name, _, _, _ in specs}

    b_fold_reg, b_fold_d56, b_fold_nl, b_fold_comp = [], [], [], []
    weights_list: list[np.ndarray] = []
    n_cache_hits = 0

    oof_k = f"z_oof_{cal_mode}"
    va_reg_k = f"va_reg_{cal_mode}"
    va_d56_k = f"va_d56_{cal_mode}"
    va_nl_k = f"va_nl_{cal_mode}"
    test_k = f"test_{cal_mode}"

    for fi, (rep, fold, tr_idx, va_idx) in enumerate(folds):
        z_oof_cols: list[np.ndarray] = []
        z_reg_cols: list[np.ndarray] = []
        z_d56_cols: list[np.ndarray] = []
        z_nl_cols: list[np.ndarray] = []
        z_test_cols: list[np.ndarray] = []

        for model_name, view_key, prep_tag, model_fn in specs:
            entry, hit = _get_or_fit_nested_fold_preds(
                model_name=model_name,
                view_key=view_key,
                prep_tag=prep_tag,
                model_fn=model_fn,
                views_np=views_np,
                T=T,
                E=E,
                rep=rep,
                fold=fold,
                tr_idx=tr_idx,
                va_idx=va_idx,
                nested_cache=nested_cache,
            )
            if hit:
                n_cache_hits += 1

            z_oof_cols.append(entry[oof_k])
            zm_reg = entry[va_reg_k]
            zm_d56 = entry[va_d56_k]
            zm_nl = entry[va_nl_k]
            z_reg_cols.append(zm_reg)
            z_d56_cols.append(zm_d56)
            z_nl_cols.append(zm_nl)
            z_test_cols.append(entry[test_k])

            per_m_oof_reg[model_name][rep, va_idx] = zm_reg
            per_m_fold_reg[model_name].append(harrell_cindex(T[va_idx], E[va_idx], zm_reg))
            per_m_fold_d56[model_name].append(harrell_cindex(T[va_idx], E[va_idx], zm_d56))
            per_m_fold_nl[model_name].append(harrell_cindex(T[va_idx], E[va_idx], zm_nl))

        if equal_weights:
            w_fold = np.full(m_count, 1.0 / m_count, dtype=np.float64)
        else:
            Z_oof_mat = np.column_stack(z_oof_cols)
            w_fold = fit_simplex_concordance_weights(
                Z_oof_mat,
                T[tr_idx],
                E[tr_idx],
                tau=STACK_TAU,
                l2_reg=STACK_L2_REG,
                w_min=STACK_W_MIN,
                w_max=STACK_W_MAX,
            )
        weights_list.append(w_fold)

        s_reg = np.column_stack(z_reg_cols) @ w_fold
        s_d56 = np.column_stack(z_d56_cols) @ w_fold
        s_nl = np.column_stack(z_nl_cols) @ w_fold
        s_test = np.column_stack(z_test_cols) @ w_fold

        oof_reg[rep, va_idx] = s_reg
        oof_d56[rep, va_idx] = s_d56
        oof_nl[rep, va_idx] = s_nl
        test_fold_preds[fi] = s_test

        r_reg = harrell_cindex(T[va_idx], E[va_idx], s_reg)
        r_d56 = harrell_cindex(T[va_idx], E[va_idx], s_d56)
        r_nl = harrell_cindex(T[va_idx], E[va_idx], s_nl)
        b_fold_reg.append(r_reg)
        b_fold_d56.append(r_d56)
        b_fold_nl.append(r_nl)
        b_fold_comp.append(0.50 * r_reg + 0.30 * r_d56 + 0.20 * r_reg)

    b_reg = float(np.mean(b_fold_reg))
    b_d56 = float(np.mean(b_fold_d56))
    b_nl = float(np.mean(b_fold_nl))
    b_no_qsecg = b_reg
    b_comp = 0.50 * b_reg + 0.30 * b_d56 + 0.20 * b_no_qsecg

    used_reps = sorted({rep for rep, _, _, _ in folds})
    oof_reg_mean = oof_reg[used_reps].mean(axis=0)
    oof_d56_mean = oof_d56[used_reps].mean(axis=0)
    oof_nl_mean = oof_nl[used_reps].mean(axis=0)

    b_oof = harrell_cindex(T, E, oof_reg_mean)
    b_oof_d56 = harrell_cindex(T, E, oof_d56_mean)
    b_oof_nl = harrell_cindex(T, E, oof_nl_mean)

    test_raw = test_fold_preds.mean(axis=0)
    elapsed = time.time() - t0

    W_mat = np.vstack(weights_list)  # shape: (n_folds, M)
    model_names = [m for m, _, _, _ in specs]
    w_mean = W_mat.mean(axis=0)
    w_std = W_mat.std(axis=0, ddof=0)
    linear_idx = [i for i, m in enumerate(model_names) if m in ("cox_z", "cox_rg", "pair_z", "pair_rg")]
    tree_idx = [i for i, m in enumerate(model_names) if m in ("xgb_cox", "xgb_aft", "et_mart")]
    linear_block_per_fold = W_mat[:, linear_idx].sum(axis=1)
    tree_block_per_fold = W_mat[:, tree_idx].sum(axis=1)

    weights_summary = {
        "per_model": {
            model_names[i]: {
                "mean": float(w_mean[i]),
                "std": float(w_std[i]),
                "min": float(W_mat[:, i].min()),
                "max": float(W_mat[:, i].max()),
            }
            for i in range(m_count)
        },
        "max_weight_std": float(np.max(w_std)),
        "linear_block_sum_mean": float(linear_block_per_fold.mean()),
        "linear_block_sum_std": float(linear_block_per_fold.std(ddof=0)),
        "tree_block_sum_mean": float(tree_block_per_fold.mean()),
        "tree_block_sum_std": float(tree_block_per_fold.std(ddof=0)),
    }

    used_views = sorted({v for _, v, _, _ in specs})
    n_features_by_view = {v: int(views[v][0].shape[1]) for v in used_views}
    n_features_label = "/".join(f"{v}:{n_features_by_view[v]}" for v in used_views)

    models_summary: dict[str, dict] = {}
    for model_name, view_key, prep_tag, _ in specs:
        mr = float(np.mean(per_m_fold_reg[model_name]))
        md = float(np.mean(per_m_fold_d56[model_name]))
        mn = float(np.mean(per_m_fold_nl[model_name]))
        moof = harrell_cindex(T, E, per_m_oof_reg[model_name][used_reps].mean(axis=0))
        models_summary[model_name] = {
            "name": model_name,
            "view": view_key,
            "prep": prep_tag,
            "n_features": int(views[view_key][0].shape[1]),
            "cv_reg_mean": mr,
            "cv_reg_std": float(np.std(per_m_fold_reg[model_name])),
            "cv_day56_mean": md,
            "cv_no_qsecg_mean": mr,
            "cv_no_long_mean": mn,
            "cv_composite": 0.50 * mr + 0.30 * md + 0.20 * mr,
            "oof_reg_cindex": moof,
        }

    return {
        "arm_name": arm_name,
        "cal_mode": cal_mode,
        "equal_weights": equal_weights,
        "views_used": used_views,
        "n_features_by_view": n_features_by_view,
        "n_features_label": n_features_label,
        "cache_hits": n_cache_hits,
        "elapsed_sec": round(elapsed, 2),
        "models": models_summary,
        "blend": {
            "cv_reg_mean": b_reg,
            "cv_reg_std": float(np.std(b_fold_reg)),
            "cv_day56_mean": b_d56,
            "cv_no_qsecg_mean": b_no_qsecg,
            "cv_no_long_mean": b_nl,
            "cv_composite": b_comp,
            "oof_reg_cindex": b_oof,
            "oof_day56_cindex": b_oof_d56,
            "oof_no_long_cindex": b_oof_nl,
        },
        "fold_reg": np.asarray(b_fold_reg, dtype=np.float64),
        "fold_d56": np.asarray(b_fold_d56, dtype=np.float64),
        "fold_nolong": np.asarray(b_fold_nl, dtype=np.float64),
        "fold_comp": np.asarray(b_fold_comp, dtype=np.float64),
        "test_raw": test_raw,
        "weights_per_fold": W_mat,
        "weights_summary": weights_summary,
        "all_finite": bool(
            np.isfinite(oof_reg_mean).all()
            and np.isfinite(oof_d56_mean).all()
            and np.isfinite(oof_nl_mean).all()
            and np.isfinite(test_raw).all()
            and np.isfinite(W_mat).all()
        ),
    }


def _paired_delta(arm: dict, ref: dict) -> dict:
    d_comp = arm["fold_comp"] - ref["fold_comp"]
    d_reg = arm["fold_reg"] - ref["fold_reg"]
    d_d56 = arm["fold_d56"] - ref["fold_d56"]
    d_nl = arm["fold_nolong"] - ref["fold_nolong"]
    n_f = len(d_comp)
    mean_c = float(np.mean(d_comp))
    se_c = float(np.std(d_comp, ddof=1) / np.sqrt(n_f)) if n_f > 1 else 0.0
    t_stat = float(mean_c / se_c) if se_c > 1e-12 else 0.0
    return {
        "mean": mean_c,
        "se": se_c,
        "t_stat": t_stat,
        "fold_wins": int(np.sum(d_comp > 0.0)),
        "fold_ties": int(np.sum(d_comp == 0.0)),
        "fold_losses": int(np.sum(d_comp < 0.0)),
        "n_folds": n_f,
        "dReg": float(np.mean(d_reg)),
        "dD56": float(np.mean(d_d56)),
        "dNL": float(np.mean(d_nl)),
        "dOOF_reg": float(arm["blend"]["oof_reg_cindex"] - ref["blend"]["oof_reg_cindex"]),
    }


def _format_weights_line(ws: dict) -> str:
    parts = [f"{m}={v['mean']:.3f}±{v['std']:.3f}" for m, v in ws["per_model"].items()]
    return (
        " | ".join(parts)
        + f" || Lin={ws['linear_block_sum_mean']:.3f}±{ws['linear_block_sum_std']:.3f}, "
        + f"Tree={ws['tree_block_sum_mean']:.3f}±{ws['tree_block_sum_std']:.3f}, "
        + f"max_std={ws['max_weight_std']:.4f}"
    )


def cmd_verify(data_dir: Path) -> int:
    print(f"=== H008 VERIFY ({SPEC_ID}) ===")
    tr_df = pd.read_csv(data_dir / "train.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    # (a) Simplex concordance objective: analytic gradient vs central finite difference + simplex constraints
    rng = np.random.default_rng(2027)
    n_syn, m_syn = 160, 7
    Z_syn = rng.normal(0.0, 1.0, size=(n_syn, m_syn))
    T_syn = rng.uniform(100.0, 1200.0, size=n_syn)
    E_syn = rng.integers(0, 2, size=n_syn)
    loss_and_grad, _w0, n_pairs_syn = simplex_concordance_objective(
        Z_syn, T_syn, E_syn, tau=STACK_TAU, l2_reg=STACK_L2_REG
    )
    assert n_pairs_syn > 0, "Synthetic survival dataset had zero comparable pairs"
    w_test = np.array([0.22, 0.18, 0.16, 0.15, 0.11, 0.10, 0.08], dtype=np.float64)
    _val, grad_ana = loss_and_grad(w_test)
    eps = 1e-6
    grad_fd = np.zeros_like(w_test)
    for j in range(m_syn):
        e_j = np.zeros(m_syn, dtype=np.float64)
        e_j[j] = eps
        f_p, _ = loss_and_grad(w_test + e_j)
        f_m, _ = loss_and_grad(w_test - e_j)
        grad_fd[j] = (f_p - f_m) / (2.0 * eps)
    max_grad_err = float(np.max(np.abs(grad_ana - grad_fd)))
    assert max_grad_err < 1e-7, f"Gradient finite-diff mismatch: max_abs_err={max_grad_err:.3e}"

    w_opt = fit_simplex_concordance_weights(
        Z_syn, T_syn, E_syn,
        tau=STACK_TAU, l2_reg=STACK_L2_REG, w_min=STACK_W_MIN, w_max=STACK_W_MAX,
    )
    assert np.isfinite(w_opt).all(), "Non-finite simplex weights"
    assert np.all(w_opt >= STACK_W_MIN - 1e-12), f"Weight below w_min: min={w_opt.min()}"
    assert np.all(w_opt <= STACK_W_MAX + 1e-12), f"Weight above w_max: max={w_opt.max()}"
    assert abs(float(np.sum(w_opt)) - 1.0) < 1e-12, f"Weights do not sum to 1: sum={np.sum(w_opt)}"
    print(
        f"[PASS] (a) Simplex concordance analytic gradient (max_abs_err={max_grad_err:.2e} < 1e-7) "
        f"& box-simplex constraints (sum={w_opt.sum():.12f}, range=[{w_opt.min():.4f}, {w_opt.max():.4f}])"
    )

    # (b) EmpiricalProbitCalibrator invariants
    y_oof = rng.normal(0.5, 2.3, size=917)
    cal = EmpiricalProbitCalibrator(clip_u=STACK_CLIP_U).fit(y_oof)
    z_oof = cal.transform(y_oof)
    assert abs(float(np.mean(z_oof))) < 1e-12, f"Probit OOF mean not 0: {np.mean(z_oof)}"
    assert abs(float(np.std(z_oof)) - 1.0) < 1e-12, f"Probit OOF std not 1: {np.std(z_oof)}"
    grid = np.linspace(-20.0, 20.0, 500)
    z_grid = cal.transform(grid)
    assert np.all(np.diff(z_grid) >= -1e-15), "EmpiricalProbitCalibrator is not monotone non-decreasing"
    extremes = np.array([-1e9, -1e4, 0.0, 1e4, 1e9, np.nan, np.inf, -np.inf], dtype=np.float64)
    z_ext = cal.transform(extremes)
    e_ext = cal.transform_ecdf(extremes)
    assert np.isfinite(z_ext).all() and np.isfinite(e_ext).all(), "Non-finite calibrator output on extreme/NaN inputs"
    # Constant input safeguard
    cal_const = EmpiricalProbitCalibrator(clip_u=STACK_CLIP_U).fit(np.ones(50, dtype=np.float64))
    assert np.all(cal_const.transform(extremes) == 0.0), "Constant calibrator must return zeros"
    print(
        f"[PASS] (b) EmpiricalProbitCalibrator invariants: mean={np.mean(z_oof):.2e}, "
        f"std={np.std(z_oof):.12f}, monotone=True, extreme/NaN finite=True"
    )

    # (c) Feature views v2(97), v3(112), v3_tree(101) schema, ECG/QS invariance, sentinels, damping
    views = _build_views(data_dir, velocity_prior_days=VELOCITY_PRIOR_DAYS)
    X99_v2, X56_v2, _Xnl_v2, Xte_v2 = views["v2"]
    X99_v3, X56_v3, _Xnl_v3, Xte_v3 = views["v3"]
    X99_v3t, X56_v3t, _Xnl_v3t, Xte_v3t = views["v3_tree"]
    X99_v3t_undamped = build_features_v3_tree(data_dir, "train", max_day=99.0, velocity_prior_days=0.0)

    expected_p = {"v2": 97, "v3": 112, "v3_tree": 101}
    for vk, (x99, x56, _xnl, xte) in views.items():
        assert x99.shape[1] == expected_p[vk], f"{vk} width mismatch: {x99.shape[1]} != {expected_p[vk]}"
        assert list(x99.columns) == list(x56.columns) == list(xte.columns), f"{vk} schema mismatch"
        assert all(dt == np.float32 for dt in x99.dtypes), f"{vk} dtypes not all float32"
        qsecg = [c for c in x99.columns if c.startswith(("ecg_", "qs1_", "qs2_"))]
        assert len(qsecg) == 0, f"Unexpected ECG/QS cols in {vk}: {qsecg}"
        assert x99.equals(mask_cols_by_prefix(x99, ("ecg_", "qs1_", "qs2_"))), f"{vk} not bit-invariant under ECG/QS mask"
        for tag, df in (("X99", x99), ("X56", x56), ("Xte", xte)):
            arr = df.to_numpy(dtype=np.float64)
            assert not np.isinf(arr).any(), f"±inf found in {vk} {tag}"

    assert X99_v2.index.equals(X99_v3.index) and X99_v2.index.equals(X99_v3t.index), "Train index mismatch"
    assert Xte_v2.index.equals(Xte_v3.index) and Xte_v2.index.equals(Xte_v3t.index), "Test index mismatch"
    assert list(X99_v3t.columns) == list(X99_v3t_undamped.columns), "v3_tree damped vs undamped schema mismatch"

    # Check [97, 98, 99] sentinels removed in v3 and v3_tree code columns
    cleaned_code_cols = (
        "HISTGRAD", "STAGEINIT", "STAGEBSL", "RECSTATUS1", "RECSTATUS2", "RECSTATUS3",
        "pmed_set_max", "pmed_bresp_worst", "prad_set_max", "psur_residis_pos",
    )
    for vk, df in (("v3", X99_v3), ("v3_tree", X99_v3t)):
        for c in cleaned_code_cols:
            vals = df[c].dropna().to_numpy()
            assert not np.isin(vals, [97.0, 98.0, 99.0]).any(), f"Sentinel 97/98/99 found in {vk}.{c}"
    for c in ("ETHNIC", "AEACNRIB"):
        vals = X99_v3t[c].dropna().to_numpy()
        assert not np.isin(vals, [97.0, 98.0, 99.0]).any(), f"Sentinel 97/98/99 found in v3_tree.{c}"

    # Verify Empirical-Bayes velocity damping shrinks magnitude vs undamped on non-null rows
    r_damp = X99_v3t["vs_wt_rate30"].to_numpy(dtype=np.float64)
    r_und = X99_v3t_undamped["vs_wt_rate30"].to_numpy(dtype=np.float64)
    ok_r = np.isfinite(r_damp) & np.isfinite(r_und)
    assert ok_r.any(), "No valid vs_wt_rate30 entries found"
    assert np.all(np.abs(r_damp[ok_r]) <= np.abs(r_und[ok_r]) + 1e-7), "Damped velocity exceeded undamped magnitude"
    print(
        f"[PASS] (c) Views verified: v2={X99_v2.shape}, v3={X99_v3.shape}, v3_tree={X99_v3t.shape} "
        f"(float32, 0 ECG/QS, 0 sentinels, 0 ±inf, velocity std {np.nanstd(r_und):.4f} -> {np.nanstd(r_damp):.4f})"
    )

    # (d) Fold-0 single-row perturbation zero-leak / zero-transduction test on full candidate_h008 stack
    folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)
    rep0, fold0, tr_idx, va_idx = folds[0]
    views_np = _views_to_numpy(views)
    views_tr0 = {
        "v3": views_np["v3"][0][tr_idx],
        "v3_tree": views_np["v3_tree"][0][tr_idx],
    }
    views_va0 = {
        "v3": views_np["v3"][0][va_idx],
        "v3_tree": views_np["v3_tree"][0][va_idx],
    }
    views_va0_pert = {}
    for vk, arr in views_va0.items():
        xp = arr.copy()
        xp[0, :] = rng.normal(loc=1e4, scale=1e3, size=xp.shape[1])
        xp[0, ::3] = np.nan
        views_va0_pert[vk] = xp

    stacker = NestedProbitConcordanceStacker(
        specs=_specs_v3tree(),
        tau=STACK_TAU,
        l2_reg=STACK_L2_REG,
        w_min=STACK_W_MIN,
        w_max=STACK_W_MAX,
        inner_splits=STACK_INNER_SPLITS,
        clip_u=STACK_CLIP_U,
    ).fit(views_tr0, T[tr_idx], E[tr_idx], rep=rep0, fold=fold0)

    p_orig = stacker.predict(views_va0, mode="probit", single_thread=True)
    p_pert = stacker.predict(views_va0_pert, mode="probit", single_thread=True)
    assert np.isfinite(p_orig).all() and np.isfinite(p_pert).all(), "Non-finite Fold-0 stack predictions"
    max_diff = float(np.max(np.abs(p_orig[1:] - p_pert[1:])))
    assert max_diff == 0.0, f"Transduction leak detected in candidate_h008 stack: max_diff={max_diff}"
    print(f"[PASS] (d) Fold-0 full candidate_h008 stack zero-transduction verified (max_diff={max_diff:.1f})")

    # (e) Empty-subtable (all 8 header-only CSVs) inference check
    subtables = ("ECOG.csv", "VS.csv", "ECG.csv", "QS1.csv", "QS2.csv", "PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        shutil.copy(data_dir / "test.csv", tmp_path / "test.csv")
        sub_out = tmp_path / "test"
        sub_out.mkdir(parents=True, exist_ok=True)
        for st in subtables:
            header = (data_dir / "train" / st).read_text().splitlines()[0]
            (sub_out / st).write_text(header + "\n")

        X_e_v2 = build_features_v2(tmp_path, "test", max_day=99.0).reindex(columns=X99_v2.columns)
        X_e_v3 = build_features_v3(tmp_path, "test", max_day=99.0).reindex(columns=X99_v3.columns)
        X_e_v3t = build_features_v3_tree(
            tmp_path, "test", max_day=99.0, velocity_prior_days=VELOCITY_PRIOR_DAYS
        ).reindex(columns=X99_v3t.columns)
        assert list(X_e_v2.columns) == list(X99_v2.columns)
        assert list(X_e_v3.columns) == list(X99_v3.columns)
        assert list(X_e_v3t.columns) == list(X99_v3t.columns)
        for tag, df in (("v2", X_e_v2), ("v3", X_e_v3), ("v3_tree", X_e_v3t)):
            assert not np.isinf(df.to_numpy(dtype=np.float64)).any(), f"±inf in empty-subtable {tag}"

        raw_empty = stacker.predict(
            {
                "v3": X_e_v3.to_numpy(dtype=np.float64),
                "v3_tree": X_e_v3t.to_numpy(dtype=np.float64),
            },
            mode="probit",
        )
        assert np.isfinite(raw_empty).all(), "Non-finite raw predictions on empty subtables"
        final_empty = rank_within_studytype(raw_empty, te_df["STUDYTYPE"].to_numpy())
        assert np.isfinite(final_empty).all(), "Non-finite rank_within_studytype predictions on empty subtables"
        assert (final_empty >= 0.0).all() and (final_empty <= 1.0).all(), "Empty-subtable predictions outside [0, 1]"
    print(
        f"[PASS] (e) Empty-subtable (8 header-only CSVs) inference finite & in [0, 1] "
        f"(rows={len(final_empty)}, range=[{final_empty.min():.5f}, {final_empty.max():.5f}])"
    )
    print("VERIFY_PASS=True")
    return 0


def _run_suite(
    views: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    T: np.ndarray,
    E: np.ndarray,
    folds: list[tuple[int, int, np.ndarray, np.ndarray]],
) -> tuple[dict[str, dict], int, int]:
    views_np = _views_to_numpy(views)
    eval_cache: dict[tuple[str, str, str], dict] = {}
    nested_cache: dict[tuple[str, str, str, int, int], dict[str, np.ndarray]] = {}

    arms: dict[str, dict] = {}
    # 1. control_h006_r1 (exact Champion H006_r1_split_route)
    arms["control_h006_r1"] = _run_rank_blend_arm(
        "control_h006_r1", _specs_v2tree(), views, T, E, folds, eval_cache
    )
    # 2. diag_A_v3tree_eq (Factor A only: damped v3_tree on trees, equal-weight rank blend)
    arms["diag_A_v3tree_eq"] = _run_rank_blend_arm(
        "diag_A_v3tree_eq", _specs_v3tree(), views, T, E, folds, eval_cache
    )
    # 3. diag_B_stack_v2tree (Factor B only: nested probit + subbag + simplex stack on v3 + v2)
    arms["diag_B_stack_v2tree"] = _run_nested_stack_arm(
        "diag_B_stack_v2tree", _specs_v2tree(), views, views_np, T, E, folds,
        nested_cache=nested_cache, cal_mode="probit", equal_weights=False,
    )
    # 4. candidate_h008 (Joint Factor A + B)
    arms["candidate_h008"] = _run_nested_stack_arm(
        "candidate_h008", _specs_v3tree(), views, views_np, T, E, folds,
        nested_cache=nested_cache, cal_mode="probit", equal_weights=False,
    )
    # 5. diag_probit_eq_v3tree (Zero-cost decomposition: probit + subbag with equal weights 1/7)
    arms["diag_probit_eq_v3tree"] = _run_nested_stack_arm(
        "diag_probit_eq_v3tree", _specs_v3tree(), views, views_np, T, E, folds,
        nested_cache=nested_cache, cal_mode="probit", equal_weights=True,
    )
    # 6. diag_ecdf_stack_v3tree (Zero-cost decomposition: uniform ECDF + subbag + simplex stack)
    arms["diag_ecdf_stack_v3tree"] = _run_nested_stack_arm(
        "diag_ecdf_stack_v3tree", _specs_v3tree(), views, views_np, T, E, folds,
        nested_cache=nested_cache, cal_mode="ecdf", equal_weights=False,
    )
    return arms, len(eval_cache), len(nested_cache)


def cmd_smoke(data_dir: Path) -> int:
    print(f"=== H008 SMOKE (rep == 0, 5-fold, {SPEC_ID}) ===")
    t0 = time.time()
    tr_df = pd.read_csv(data_dir / "train.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    views = _build_views(data_dir, velocity_prior_days=VELOCITY_PRIOR_DAYS)
    all_folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)
    folds_rep0 = [f for f in all_folds if f[0] == 0]

    arms, n_eval_unique, n_nested_unique = _run_suite(views, T, E, folds_rep0)
    elapsed = time.time() - t0

    ctrl = arms["control_h006_r1"]
    diag_b = arms["diag_B_stack_v2tree"]
    cand = arms["candidate_h008"]

    repro_err = abs(ctrl["blend"]["cv_composite"] - CONTROL_H006_R1_REP0_COMP_REF)
    delta_cand = _paired_delta(cand, ctrl)
    delta_b = _paired_delta(diag_b, ctrl)

    for name, res in arms.items():
        b = res["blend"]
        delta_str = ""
        if name != "control_h006_r1":
            d = _paired_delta(res, ctrl)
            delta_str = (
                f" | dComp={d['mean']:+.5f}±{d['se']:.5f} (wins={d['fold_wins']}/5, "
                f"dReg={d['dReg']:+.5f}, dD56={d['dD56']:+.5f}, dNL={d['dNL']:+.5f})"
            )
        print(
            f"[{name:22s}] CV_reg={b['cv_reg_mean']:.5f} | CV_d56={b['cv_day56_mean']:.5f} | "
            f"CV_no_qsecg={b['cv_no_qsecg_mean']:.5f} | CV_nolong={b['cv_no_long_mean']:.5f} | "
            f"Comp={b['cv_composite']:.5f} | OOF={b['oof_reg_cindex']:.5f} ({res['elapsed_sec']}s){delta_str}"
        )

    print(f"[weights diag_B_stack_v2tree] {_format_weights_line(diag_b['weights_summary'])}")
    print(f"[weights candidate_h008     ] {_format_weights_line(cand['weights_summary'])}")
    print(
        f"[smoke timing] elapsed={elapsed:.2f}s "
        f"(unique_eval={n_eval_unique}, unique_nested_folds={n_nested_unique})"
    )

    cond_repro = repro_err < 1e-5
    cond_finite = all(r["all_finite"] for r in arms.values())
    cond_time = elapsed <= 90.0
    cond_dcomp = delta_cand["mean"] >= 0.00025
    cond_shifts = (
        delta_cand["dReg"] >= 0.0
        and delta_cand["dD56"] >= -0.00015
        and delta_cand["dNL"] >= 0.0
    )
    cond_factor_b = diag_b["blend"]["cv_composite"] > ctrl["blend"]["cv_composite"]

    smoke_pass = cond_repro and cond_finite and cond_time and cond_dcomp and cond_shifts and cond_factor_b
    print(
        f"[smoke checks] repro={cond_repro} (err={repro_err:.2e}) | finite={cond_finite} | "
        f"time={cond_time} ({elapsed:.1f}s<=90s) | dComp>=+0.00025:{cond_dcomp} ({delta_cand['mean']:+.5f}) | "
        f"shifts={cond_shifts} (dReg={delta_cand['dReg']:+.5f}, dD56={delta_cand['dD56']:+.5f}, dNL={delta_cand['dNL']:+.5f}) | "
        f"factorB>ctrl:{cond_factor_b} ({delta_b['mean']:+.5f})"
    )
    print(f"SMOKE_PASS={smoke_pass}")
    return 0 if smoke_pass else 1


def cmd_full(data_dir: Path, root: Path) -> int:
    print(f"=== H008 FULL 15-FOLD 2x2 FACTORIAL & DECOMPOSITION BENCHMARK ({SPEC_ID}) ===")
    t0 = time.time()
    out_dir = root / "outputs" / "h008_ensemble_calibration"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_csv(data_dir / "train.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    views = _build_views(data_dir, velocity_prior_days=VELOCITY_PRIOR_DAYS)
    print(
        f"[features] v2={views['v2'][0].shape}, v3={views['v3'][0].shape}, "
        f"v3_tree(prior={VELOCITY_PRIOR_DAYS}d)={views['v3_tree'][0].shape}"
    )
    folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)

    arms, n_eval_unique, n_nested_unique = _run_suite(views, T, E, folds)

    ctrl = arms["control_h006_r1"]
    diag_a = arms["diag_A_v3tree_eq"]
    diag_b = arms["diag_B_stack_v2tree"]
    cand = arms["candidate_h008"]
    diag_eq = arms["diag_probit_eq_v3tree"]
    diag_ecdf = arms["diag_ecdf_stack_v3tree"]

    repro_err = abs(ctrl["blend"]["cv_composite"] - CONTROL_H006_R1_FULL_COMP_REF)
    print(
        f"[repro check] control_h006_r1 CV_composite={ctrl['blend']['cv_composite']:.10f} "
        f"vs ref={CONTROL_H006_R1_FULL_COMP_REF:.10f} (err={repro_err:.2e})"
    )
    assert repro_err < 1e-5, f"control_h006_r1 repro error exceeded 1e-5: err={repro_err}"

    summary_arms: dict[str, dict] = {}
    print("\n=== 15-FOLD ARM SUMMARY ===")
    for name, res in arms.items():
        b = res["blend"]
        delta = _paired_delta(res, ctrl) if name != "control_h006_r1" else None
        delta_str = ""
        if delta is not None:
            delta_str = (
                f" | dComp={delta['mean']:+.5f}±{delta['se']:.5f} (t={delta['t_stat']:+.2f}, "
                f"wins={delta['fold_wins']}/15, dReg={delta['dReg']:+.5f}, "
                f"dD56={delta['dD56']:+.5f}, dNL={delta['dNL']:+.5f}, dOOF={delta['dOOF_reg']:+.5f})"
            )
        print(
            f"[{name:22s}] ({res['n_features_label']:18s}) "
            f"CV_reg={b['cv_reg_mean']:.5f}±{b['cv_reg_std']:.4f} | "
            f"CV_d56={b['cv_day56_mean']:.5f} | CV_no_qsecg={b['cv_no_qsecg_mean']:.5f} | "
            f"CV_nolong={b['cv_no_long_mean']:.5f} | Comp={b['cv_composite']:.5f} | "
            f"OOF={b['oof_reg_cindex']:.5f} (d56={b['oof_day56_cindex']:.5f}, nl={b['oof_no_long_cindex']:.5f}) "
            f"({res['elapsed_sec']}s, hits={res['cache_hits']}){delta_str}"
        )
        summary_arms[name] = {
            "views_used": res["views_used"],
            "n_features_by_view": res["n_features_by_view"],
            "cache_hits": res["cache_hits"],
            "elapsed_sec": res["elapsed_sec"],
            "blend": b,
            "models": res["models"],
            "weights_summary": res["weights_summary"],
            "paired_vs_control_h006_r1": delta,
        }

    # 2x2 factorial & decomposition summary
    comp_ctrl = ctrl["blend"]["cv_composite"]
    comp_a = diag_a["blend"]["cv_composite"]
    comp_b = diag_b["blend"]["cv_composite"]
    comp_cand = cand["blend"]["cv_composite"]
    comp_eq = diag_eq["blend"]["cv_composite"]
    comp_ecdf = diag_ecdf["blend"]["cv_composite"]

    paired_cand_vs_diag_a = _paired_delta(cand, diag_a)
    paired_cand_vs_diag_b = _paired_delta(cand, diag_b)
    paired_cand_vs_probit_eq = _paired_delta(cand, diag_eq)
    paired_cand_vs_ecdf = _paired_delta(cand, diag_ecdf)

    factorial_2x2 = {
        "effect_A_v3tree_only": float(comp_a - comp_ctrl),
        "effect_B_stack_v2tree_only": float(comp_b - comp_ctrl),
        "effect_AB_candidate_h008": float(comp_cand - comp_ctrl),
        "interaction_synergy": float((comp_cand - comp_ctrl) - ((comp_a - comp_ctrl) + (comp_b - comp_ctrl))),
        "decomp_probit_subbag_eq_vs_diag_A": float(comp_eq - comp_a),
        "decomp_simplex_weights_vs_probit_eq": float(comp_cand - comp_eq),
        "decomp_probit_tails_vs_ecdf_stack": float(comp_cand - comp_ecdf),
    }

    print("\n=== 2x2 FACTORIAL & DECOMPOSITION SUMMARY ===")
    for k, v in factorial_2x2.items():
        print(f"  {k:38s} = {v:+.5f}")
    print(
        f"  cand vs diag_A_v3tree_eq      : dComp={paired_cand_vs_diag_a['mean']:+.5f}±{paired_cand_vs_diag_a['se']:.5f} "
        f"(t={paired_cand_vs_diag_a['t_stat']:+.2f}, wins={paired_cand_vs_diag_a['fold_wins']}/15)"
    )
    print(
        f"  cand vs diag_probit_eq_v3tree : dComp={paired_cand_vs_probit_eq['mean']:+.5f}±{paired_cand_vs_probit_eq['se']:.5f} "
        f"(t={paired_cand_vs_probit_eq['t_stat']:+.2f}, wins={paired_cand_vs_probit_eq['fold_wins']}/15)"
    )
    print(
        f"  cand vs diag_ecdf_stack_v3tree: dComp={paired_cand_vs_ecdf['mean']:+.5f}±{paired_cand_vs_ecdf['se']:.5f} "
        f"(t={paired_cand_vs_ecdf['t_stat']:+.2f}, wins={paired_cand_vs_ecdf['fold_wins']}/15)"
    )

    print("\n=== LEARNED SIMPLEX WEIGHTS (15-FOLD MEAN ± STD) ===")
    for name in ("diag_B_stack_v2tree", "candidate_h008", "diag_ecdf_stack_v3tree"):
        print(f"  [{name:22s}] {_format_weights_line(arms[name]['weights_summary'])}")

    print("\n=== CALIBRATED+SUBBAGGED SINGLE MODELS (candidate_h008, 15-FOLD) ===")
    for mname, mres in cand["models"].items():
        cm = ctrl["models"][mname]["cv_composite"]
        print(
            f"  {mname:8s} ({mres['view']:7s},{mres['prep']:13s}): "
            f"CV_reg={mres['cv_reg_mean']:.5f} | CV_d56={mres['cv_day56_mean']:.5f} | "
            f"CV_nolong={mres['cv_no_long_mean']:.5f} | Comp={mres['cv_composite']:.5f} "
            f"(vs ctrl_single {mres['cv_composite'] - cm:+.5f}) | OOF={mres['oof_reg_cindex']:.5f}"
        )

    # Generate candidate_h008 test submission with single final rank_within_studytype
    test_pred = rank_within_studytype(cand["test_raw"], te_df["STUDYTYPE"].to_numpy())
    assert np.isfinite(test_pred).all(), "Non-finite candidate_h008 test predictions"
    assert (test_pred >= 0.0).all() and (test_pred <= 1.0).all(), "candidate_h008 test predictions outside [0, 1]"
    sub_path = out_dir / "h008_sub.csv"
    pd.DataFrame({"USUBJID": te_df["USUBJID"], "prediction": test_pred}).to_csv(sub_path, index=False)

    total_elapsed = round(time.time() - t0, 2)
    summary = {
        "spec_id": SPEC_ID,
        "hypothesis_id": HYPOTHESIS_ID,
        "family_id": FAMILY_ID,
        "n_train": int(len(tr_df)),
        "cv_scheme": "5-fold x 3-repeat StratifiedKFold(PROGRESS, PROGRESSDAY quartile)",
        "stack_params": {
            "tau": STACK_TAU,
            "l2_reg": STACK_L2_REG,
            "w_min": STACK_W_MIN,
            "w_max": STACK_W_MAX,
            "inner_splits": STACK_INNER_SPLITS,
            "clip_u": list(STACK_CLIP_U),
            "velocity_prior_days": VELOCITY_PRIOR_DAYS,
        },
        "control_h006_r1_repro_err": repro_err,
        "unique_eval_models": n_eval_unique,
        "unique_nested_fold_models": n_nested_unique,
        "total_elapsed_sec": total_elapsed,
        "arms": summary_arms,
        "factorial_2x2": factorial_2x2,
        "paired_cand_vs_diag_A": paired_cand_vs_diag_a,
        "paired_cand_vs_diag_B": paired_cand_vs_diag_b,
        "paired_cand_vs_probit_eq": paired_cand_vs_probit_eq,
        "paired_cand_vs_ecdf": paired_cand_vs_ecdf,
        "submission_path": str(sub_path),
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[total elapsed] {total_elapsed:.2f}s")
    print(f"[saved] {metrics_path}")
    print(
        f"[saved] {sub_path} (rows={len(te_df)}, finite={np.isfinite(test_pred).all()}, "
        f"min={test_pred.min():.6f}, max={test_pred.max():.6f})"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="H008 Zero-Transduction Nested Probit Calibration + Simplex Concordance Stacking Benchmark"
    )
    parser.add_argument("--mode", choices=("verify", "smoke", "full"), required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    data_dir = root / "data"
    if args.mode == "verify":
        return cmd_verify(data_dir)
    if args.mode == "smoke":
        return cmd_smoke(data_dir)
    return cmd_full(data_dir, root)


if __name__ == "__main__":
    raise SystemExit(main())
