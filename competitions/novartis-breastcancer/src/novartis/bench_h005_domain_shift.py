"""H005 2x2 Factorial & Block-Decomposition Benchmark:
Multi-Window (Day 99/56/28) & Longitudinal Modality-Dropout Marginalized Survival Learning
+ Sentinel-Cleaned Continuous Tree View (v3_tree, p=101) in Fixed 7-Model Rank Blend (4:3).

Spec ID: s20261231-h005-multiview-shift

Arms (4 core 2x2 factorial + 2 zero-cost cached block-decomposition diagnostics):
  1) control_h006_r1     : linear/pairwise 4 (v3, single)      + tree/bag 3 (v2, single)
  2) diag_v3_tree_only   : linear/pairwise 4 (v3, single)      + tree/bag 3 (v3_tree, single)
  3) diag_mv_shift_v2    : linear/pairwise 4 (v3, mv6)         + tree/bag 3 (v2, mv6)
  4) candidate_h005      : linear/pairwise 4 (v3, mv6)         + tree/bag 3 (v3_tree, mv6)
  5) diag_linear_mv_only : linear/pairwise 4 (v3, mv6)         + tree/bag 3 (v3_tree, single)
  6) diag_tree_mv_only   : linear/pairwise 4 (v3, single)      + tree/bag 3 (v3_tree, mv6)

Modes:
  --mode verify : Single-view reduction parity (<1e-11), multi-view analytic gradient finite-diff
                  (<1e-7), stratified cyclic view assignment invariants, max_day=28.0 schema/sentinel
                  checks, Fold-0 batch/single-row invariance (<1e-11), and empty-subtable resilience.
  --mode smoke  : Repeat-0 (5-fold) fast smoke gate for control_h006_r1, diag_v3_tree_only, candidate_h005.
  --mode full   : Full 15-fold (5x3) 2x2 factorial + block decomposition across all 6 arms (20 unique
                  model fits via cache), 7x7 OOF Spearman correlation, metrics.json, and h005_sub.csv.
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
from scipy.stats import spearmanr

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from novartis.cv import make_survival_folds
from novartis.features import build_features_v2, build_features_v3, build_features_v3_tree
from novartis.metrics import harrell_cindex, rank_within_studytype
from novartis.models import (
    ConditionalFoldPreprocessor,
    ExtraTreesMartingale,
    MultiViewExtraTreesMartingale,
    MultiViewPairwiseRanker,
    MultiViewPenalizedCoxPH,
    ObservedRankGaussPreprocessor,
    PairwiseCIndexRanker,
    PenalizedCoxPH,
    StratifiedViewTreeEnsemble,
    XGBAFTModel,
    XGBCoxModel,
    comparable_pairs_from_survival,
    make_stratified_view_assignment,
)
from novartis.train_baseline import _rank01, mask_cols_by_prefix

SPEC_ID = "s20261231-h005-multiview-shift"
VIEW_WEIGHTS: tuple[float, ...] = (0.55, 0.25, 0.06, 0.05, 0.05, 0.04)
CONTROL_H006_R1_FULL_COMP_REF = 0.65015

ModelSpec = tuple[str, str, str, str, Callable[[int], Any]]


def _specs_linear_v3_single() -> list[ModelSpec]:
    return [
        (
            "cox_z",
            "v3",
            "cond_no_hinge",
            "single",
            lambda seed: PenalizedCoxPH(
                l2_alpha=1.0,
                preprocessor=ConditionalFoldPreprocessor(add_hinges=False),
            ),
        ),
        (
            "cox_rg",
            "v3",
            "obs_rg",
            "single",
            lambda seed: PenalizedCoxPH(
                l2_alpha=1.0,
                preprocessor=ObservedRankGaussPreprocessor(),
            ),
        ),
        (
            "pair_z",
            "v3",
            "cond_no_hinge",
            "single",
            lambda seed: PairwiseCIndexRanker(
                l2_alpha=0.5,
                preprocessor=ConditionalFoldPreprocessor(add_hinges=False),
            ),
        ),
        (
            "pair_rg",
            "v3",
            "obs_rg",
            "single",
            lambda seed: PairwiseCIndexRanker(
                l2_alpha=1.0,
                preprocessor=ObservedRankGaussPreprocessor(),
            ),
        ),
    ]


def _specs_linear_v3_mv6() -> list[ModelSpec]:
    return [
        (
            "cox_z",
            "v3",
            "cond_no_hinge",
            "mv6",
            lambda seed: MultiViewPenalizedCoxPH(
                l2_alpha=1.0,
                view_weights=VIEW_WEIGHTS,
                preprocessor=ConditionalFoldPreprocessor(add_hinges=False),
            ),
        ),
        (
            "cox_rg",
            "v3",
            "obs_rg",
            "mv6",
            lambda seed: MultiViewPenalizedCoxPH(
                l2_alpha=1.0,
                view_weights=VIEW_WEIGHTS,
                preprocessor=ObservedRankGaussPreprocessor(),
            ),
        ),
        (
            "pair_z",
            "v3",
            "cond_no_hinge",
            "mv6",
            lambda seed: MultiViewPairwiseRanker(
                l2_alpha=0.5,
                view_weights=VIEW_WEIGHTS,
                preprocessor=ConditionalFoldPreprocessor(add_hinges=False),
            ),
        ),
        (
            "pair_rg",
            "v3",
            "obs_rg",
            "mv6",
            lambda seed: MultiViewPairwiseRanker(
                l2_alpha=1.0,
                view_weights=VIEW_WEIGHTS,
                preprocessor=ObservedRankGaussPreprocessor(),
            ),
        ),
    ]


def _specs_tree_single(view_key: str) -> list[ModelSpec]:
    return [
        ("xgb_cox", view_key, "native", "single", lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft", view_key, "native", "single", lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        (
            "et_mart",
            view_key,
            "cond_no_hinge",
            "single",
            lambda seed: ExtraTreesMartingale(
                seed=seed,
                preprocessor=ConditionalFoldPreprocessor(add_hinges=False),
            ),
        ),
    ]


def _specs_tree_mv6(view_key: str) -> list[ModelSpec]:
    return [
        (
            "xgb_cox",
            view_key,
            "native",
            "mv6",
            lambda seed: StratifiedViewTreeEnsemble(
                base_factory=lambda s: XGBCoxModel(seed=s),
                view_weights=VIEW_WEIGHTS,
                n_rotations=5,
                seed=seed,
            ),
        ),
        (
            "xgb_aft",
            view_key,
            "native",
            "mv6",
            lambda seed: StratifiedViewTreeEnsemble(
                base_factory=lambda s: XGBAFTModel(seed=s, dist="normal"),
                view_weights=VIEW_WEIGHTS,
                n_rotations=5,
                seed=seed,
            ),
        ),
        (
            "et_mart",
            view_key,
            "cond_no_hinge",
            "mv6",
            lambda seed: MultiViewExtraTreesMartingale(
                seed=seed,
                view_weights=VIEW_WEIGHTS,
                n_rotations=5,
                n_estimators_per_rot=100,
                preprocessor=ConditionalFoldPreprocessor(add_hinges=False),
            ),
        ),
    ]


def _specs_control_h006_r1() -> list[ModelSpec]:
    return _specs_linear_v3_single() + _specs_tree_single("v2")


def _specs_diag_v3_tree_only() -> list[ModelSpec]:
    return _specs_linear_v3_single() + _specs_tree_single("v3_tree")


def _specs_diag_mv_shift_v2() -> list[ModelSpec]:
    return _specs_linear_v3_mv6() + _specs_tree_mv6("v2")


def _specs_candidate_h005() -> list[ModelSpec]:
    return _specs_linear_v3_mv6() + _specs_tree_mv6("v3_tree")


def _specs_diag_linear_mv_only() -> list[ModelSpec]:
    return _specs_linear_v3_mv6() + _specs_tree_single("v3_tree")


def _specs_diag_tree_mv_only() -> list[ModelSpec]:
    return _specs_linear_v3_single() + _specs_tree_mv6("v3_tree")


def _build_all_views(data_dir: Path) -> dict[str, dict[str, Any]]:
    builders = {
        "v2": build_features_v2,
        "v3": build_features_v3,
        "v3_tree": build_features_v3_tree,
    }
    views: dict[str, dict[str, Any]] = {}
    for key, fn in builders.items():
        X99 = fn(data_dir, "train", max_day=99.0)
        cols = X99.columns
        X56 = fn(data_dir, "train", max_day=56.0).reindex(columns=cols)
        X28 = fn(data_dir, "train", max_day=28.0).reindex(columns=cols)
        X99_no_ecog = mask_cols_by_prefix(X99, ("ecog_",))
        X99_no_vs = mask_cols_by_prefix(X99, ("vs_",))
        X99_nolong = mask_cols_by_prefix(X99, ("ecog_", "vs_"))
        X_test = fn(data_dir, "test", max_day=99.0).reindex(columns=cols)

        train_dfs = [X99, X56, X28, X99_no_ecog, X99_no_vs, X99_nolong]
        train_nps = [df.to_numpy(dtype=np.float64) for df in train_dfs]
        views[key] = {
            "columns": list(cols),
            "n_features": int(X99.shape[1]),
            "train_dfs": train_dfs,
            "train_nps": train_nps,
            "X99": X99,
            "X56": X56,
            "X28": X28,
            "X_nolong": X99_nolong,
            "X_test": X_test,
            "X99_np": train_nps[0],
            "X56_np": train_nps[1],
            "X_nolong_np": train_nps[5],
            "X_test_np": X_test.to_numpy(dtype=np.float64),
        }
    return views


def _evaluate_spec(
    model_name: str,
    model_fn: Callable[[int], Any],
    train_mode: str,
    view_bundle: dict[str, Any],
    T: np.ndarray,
    E: np.ndarray,
    folds: list[tuple[int, int, np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    n = len(T)
    n_repeats = max(rep for rep, _, _, _ in folds) + 1
    oof_reg = np.zeros((n_repeats, n), dtype=np.float64)
    oof_d56 = np.zeros((n_repeats, n), dtype=np.float64)
    oof_nl = np.zeros((n_repeats, n), dtype=np.float64)
    Xte_np = view_bundle["X_test_np"]
    test_preds = np.zeros((len(folds), len(Xte_np)), dtype=np.float64)

    X99_np = view_bundle["X99_np"]
    X56_np = view_bundle["X56_np"]
    Xnl_np = view_bundle["X_nolong_np"]
    train_views_np = view_bundle["train_nps"]

    fold_reg, fold_d56, fold_nl = [], [], []
    t0 = time.time()

    for fi, (rep, _fold, tr_idx, va_idx) in enumerate(folds):
        model = model_fn(seed=42 + fi)
        if train_mode == "single":
            model.fit(X99_np[tr_idx], T[tr_idx], E[tr_idx])
        elif train_mode == "mv6":
            model.fit_views([V[tr_idx] for V in train_views_np], T[tr_idx], E[tr_idx])
        else:
            raise ValueError(f"Unknown train_mode: {train_mode}")

        p_reg = model.predict(X99_np[va_idx])
        p_d56 = model.predict(X56_np[va_idx])
        p_nl = model.predict(Xnl_np[va_idx])
        p_te = model.predict(Xte_np)

        fold_reg.append(harrell_cindex(T[va_idx], E[va_idx], p_reg))
        fold_d56.append(harrell_cindex(T[va_idx], E[va_idx], p_d56))
        fold_nl.append(harrell_cindex(T[va_idx], E[va_idx], p_nl))

        oof_reg[rep, va_idx] = _rank01(p_reg)
        oof_d56[rep, va_idx] = _rank01(p_d56)
        oof_nl[rep, va_idx] = _rank01(p_nl)
        test_preds[fi] = _rank01(p_te)

    elapsed = time.time() - t0
    used_reps = sorted({rep for rep, _, _, _ in folds})
    oof_reg_mean = oof_reg[used_reps].mean(axis=0)
    oof_d56_mean = oof_d56[used_reps].mean(axis=0)
    oof_nl_mean = oof_nl[used_reps].mean(axis=0)

    cv_reg = float(np.mean(fold_reg))
    cv_d56 = float(np.mean(fold_d56))
    cv_nl = float(np.mean(fold_nl))
    # ECG/QS are completely excluded from v2, v3, and v3_tree -> CV_no_qsecg == CV_reg identically
    cv_no_qsecg = cv_reg
    cv_comp = 0.50 * cv_reg + 0.30 * cv_d56 + 0.20 * cv_no_qsecg

    return {
        "name": model_name,
        "train_mode": train_mode,
        "cv_reg_mean": cv_reg,
        "cv_reg_std": float(np.std(fold_reg)),
        "cv_day56_mean": cv_d56,
        "cv_no_qsecg_mean": cv_no_qsecg,
        "cv_no_long_mean": cv_nl,
        "cv_composite": cv_comp,
        "oof_reg_cindex": harrell_cindex(T, E, oof_reg_mean),
        "oof_day56_cindex": harrell_cindex(T, E, oof_d56_mean),
        "oof_no_long_cindex": harrell_cindex(T, E, oof_nl_mean),
        "elapsed_sec": round(elapsed, 2),
        "oof_reg": oof_reg,
        "oof_d56": oof_d56,
        "oof_nl": oof_nl,
        "test_rank": test_preds.mean(axis=0),
    }


def _run_arm(
    arm_name: str,
    specs: list[ModelSpec],
    views: dict[str, dict[str, Any]],
    T: np.ndarray,
    E: np.ndarray,
    folds: list[tuple[int, int, np.ndarray, np.ndarray]],
    cache: dict[tuple[str, str, str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    if cache is None:
        cache = {}

    results: dict[str, dict[str, Any]] = {}
    routing: dict[str, dict[str, Any]] = {}
    n_cache_hits = 0

    for model_name, view_key, prep_tag, train_mode, model_fn in specs:
        cache_key = (model_name, view_key, prep_tag, train_mode)
        view_bundle = views[view_key]
        if cache_key in cache:
            res = cache[cache_key]
            n_cache_hits += 1
        else:
            res = _evaluate_spec(model_name, model_fn, train_mode, view_bundle, T, E, folds)
            cache[cache_key] = res
        results[model_name] = res
        routing[model_name] = {
            "view": view_key,
            "prep": prep_tag,
            "train_mode": train_mode,
            "n_features": int(view_bundle["n_features"]),
        }

    names = list(results.keys())
    blend_reg = np.mean([results[k]["oof_reg"] for k in names], axis=0)
    blend_d56 = np.mean([results[k]["oof_d56"] for k in names], axis=0)
    blend_nl = np.mean([results[k]["oof_nl"] for k in names], axis=0)

    b_fold_reg, b_fold_d56, b_fold_nl, b_fold_comp = [], [], [], []
    for rep, _fold, _, va_idx in folds:
        r_reg = harrell_cindex(T[va_idx], E[va_idx], blend_reg[rep, va_idx])
        r_d56 = harrell_cindex(T[va_idx], E[va_idx], blend_d56[rep, va_idx])
        r_nl = harrell_cindex(T[va_idx], E[va_idx], blend_nl[rep, va_idx])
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
    oof_reg_mean = blend_reg[used_reps].mean(axis=0)
    oof_d56_mean = blend_d56[used_reps].mean(axis=0)
    oof_nl_mean = blend_nl[used_reps].mean(axis=0)

    b_oof = harrell_cindex(T, E, oof_reg_mean)
    b_oof_d56 = harrell_cindex(T, E, oof_d56_mean)
    b_oof_nl = harrell_cindex(T, E, oof_nl_mean)

    test_raw = np.mean([results[k]["test_rank"] for k in names], axis=0)
    elapsed = time.time() - t0

    used_views = sorted({v for _, v, _, _, _ in specs})
    used_modes = sorted({tm for _, _, _, tm, _ in specs})
    n_features_by_view = {v: int(views[v]["n_features"]) for v in used_views}
    n_features_label = "/".join(f"{v}:{n_features_by_view[v]}" for v in used_views)

    return {
        "arm_name": arm_name,
        "n_models": len(names),
        "views_used": used_views,
        "train_modes_used": used_modes,
        "n_features_by_view": n_features_by_view,
        "n_features_label": n_features_label,
        "cache_hits": n_cache_hits,
        "elapsed_sec": round(elapsed, 2),
        "models": {
            k: {
                "name": k,
                "view": routing[k]["view"],
                "prep": routing[k]["prep"],
                "train_mode": routing[k]["train_mode"],
                "n_features": routing[k]["n_features"],
                "cv_reg_mean": res["cv_reg_mean"],
                "cv_reg_std": res["cv_reg_std"],
                "cv_day56_mean": res["cv_day56_mean"],
                "cv_no_qsecg_mean": res["cv_no_qsecg_mean"],
                "cv_no_long_mean": res["cv_no_long_mean"],
                "cv_composite": res["cv_composite"],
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
        "all_finite": bool(
            np.isfinite(oof_reg_mean).all()
            and np.isfinite(oof_d56_mean).all()
            and np.isfinite(oof_nl_mean).all()
            and np.isfinite(test_raw).all()
        ),
    }


def _paired_delta(arm: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
    d_comp = arm["fold_comp"] - ref["fold_comp"]
    d_reg = arm["fold_reg"] - ref["fold_reg"]
    d_d56 = arm["fold_d56"] - ref["fold_d56"]
    d_nl = arm["fold_nolong"] - ref["fold_nolong"]
    n_f = len(d_comp)
    mean_comp = float(np.mean(d_comp))
    se = float(np.std(d_comp, ddof=1) / np.sqrt(n_f)) if n_f > 1 else 0.0
    t_stat = float(mean_comp / se) if se > 1e-12 else 0.0
    return {
        "dComp": mean_comp,
        "dComp_se": se,
        "t_stat": t_stat,
        "fold_wins": int(np.sum(d_comp > 0.0)),
        "fold_ties": int(np.sum(d_comp == 0.0)),
        "fold_losses": int(np.sum(d_comp < 0.0)),
        "dReg": float(np.mean(d_reg)),
        "dD56": float(np.mean(d_d56)),
        "dNL": float(np.mean(d_nl)),
    }


def cmd_verify(data_dir: Path) -> int:
    print(f"=== H005 VERIFY ({SPEC_ID}) ===")

    tr_df = pd.read_csv(data_dir / "train.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)
    folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)
    _, _, tr_idx, va_idx = folds[0]

    views = _build_all_views(data_dir)

    # 1. Single-view reduction parity (M=1, view_weights=(1.0,)) on Fold-0
    X_v3_tr = views["v3"]["X99_np"][tr_idx]
    X_v3_va = views["v3"]["X99_np"][va_idx]
    T_tr, E_tr = T[tr_idx], E[tr_idx]

    cox_ref = PenalizedCoxPH(l2_alpha=1.0, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))
    cox_ref.fit(X_v3_tr, T_tr, E_tr)
    cox_mv1 = MultiViewPenalizedCoxPH(
        l2_alpha=1.0, view_weights=(1.0,), preprocessor=ConditionalFoldPreprocessor(add_hinges=False)
    )
    cox_mv1.fit_views([X_v3_tr], T_tr, E_tr)
    diff_cox_z = float(np.max(np.abs(cox_ref.predict(X_v3_va) - cox_mv1.predict(X_v3_va))))
    assert diff_cox_z < 1e-11, f"Single-view Cox(z) mismatch: {diff_cox_z}"

    cox_rg_ref = PenalizedCoxPH(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())
    cox_rg_ref.fit(X_v3_tr, T_tr, E_tr)
    cox_rg_mv1 = MultiViewPenalizedCoxPH(
        l2_alpha=1.0, view_weights=(1.0,), preprocessor=ObservedRankGaussPreprocessor()
    )
    cox_rg_mv1.fit_views([X_v3_tr], T_tr, E_tr)
    diff_cox_rg = float(np.max(np.abs(cox_rg_ref.predict(X_v3_va) - cox_rg_mv1.predict(X_v3_va))))
    assert diff_cox_rg < 1e-11, f"Single-view Cox(rg) mismatch: {diff_cox_rg}"

    pair_ref = PairwiseCIndexRanker(l2_alpha=0.5, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))
    pair_ref.fit(X_v3_tr, T_tr, E_tr)
    pair_mv1 = MultiViewPairwiseRanker(
        l2_alpha=0.5, view_weights=(1.0,), preprocessor=ConditionalFoldPreprocessor(add_hinges=False)
    )
    pair_mv1.fit_views([X_v3_tr], T_tr, E_tr)
    diff_pair_z = float(np.max(np.abs(pair_ref.predict(X_v3_va) - pair_mv1.predict(X_v3_va))))
    assert diff_pair_z < 1e-11, f"Single-view Pairwise(z) mismatch: {diff_pair_z}"

    pair_rg_ref = PairwiseCIndexRanker(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())
    pair_rg_ref.fit(X_v3_tr, T_tr, E_tr)
    pair_rg_mv1 = MultiViewPairwiseRanker(
        l2_alpha=1.0, view_weights=(1.0,), preprocessor=ObservedRankGaussPreprocessor()
    )
    pair_rg_mv1.fit_views([X_v3_tr], T_tr, E_tr)
    diff_pair_rg = float(np.max(np.abs(pair_rg_ref.predict(X_v3_va) - pair_rg_mv1.predict(X_v3_va))))
    assert diff_pair_rg < 1e-11, f"Single-view Pairwise(rg) mismatch: {diff_pair_rg}"

    print(
        f"[PASS] Single-view reduction parity (<1e-11): "
        f"cox_z={diff_cox_z:.2e}, cox_rg={diff_cox_rg:.2e}, "
        f"pair_z={diff_pair_z:.2e}, pair_rg={diff_pair_rg:.2e}"
    )

    # 2. Multi-view analytic gradient central finite-difference check (n=90, 6 views)
    rng = np.random.default_rng(2026)
    n_syn, p_syn, M_syn = 90, 12, 6
    T_syn = rng.integers(100, 140, size=n_syn).astype(np.float64)  # include ties to test Breslow blocks
    E_syn = rng.binomial(1, 0.55, size=n_syn).astype(np.float64)
    E_syn[int(np.argmin(T_syn))] = 1.0
    Z_syn = rng.normal(0.0, 1.0, size=(M_syn, n_syn, p_syn))
    pi_syn = np.asarray(VIEW_WEIGHTS, dtype=np.float64)
    pi_syn = pi_syn / float(pi_syn.sum())
    w_test = rng.normal(0.0, 0.15, size=p_syn)
    eps = 1e-6

    # (a) MultiViewPenalizedCoxPH internal loss & gradient
    order = np.argsort(-T_syn, kind="mergesort")
    T_s = T_syn[order]
    E_s = E_syn[order]
    Z_s = Z_syn[:, order, :]
    is_block_end = np.empty(n_syn, dtype=bool)
    is_block_end[:-1] = T_s[:-1] != T_s[1:]
    is_block_end[-1] = True
    block_ends = np.where(is_block_end)[0]
    block_starts = np.concatenate(([0], block_ends[:-1] + 1))
    sample_block = np.empty(n_syn, dtype=np.int64)
    events_per_block = np.zeros(len(block_ends), dtype=np.float64)
    for b, (s, e) in enumerate(zip(block_starts, block_ends)):
        sample_block[s : e + 1] = b
        events_per_block[b] = E_s[s : e + 1].sum()

    cox_fn = MultiViewPenalizedCoxPH._build_loss_and_grad(
        Z_s=Z_s,
        E_s=E_s,
        block_ends=block_ends,
        sample_block=sample_block,
        events_per_block=events_per_block,
        n_events=float(E_s.sum()),
        pi=pi_syn,
        alpha=1.0,
    )
    _, grad_cox = cox_fn(w_test)
    num_grad_cox = np.zeros(p_syn, dtype=np.float64)
    for j in range(p_syn):
        ej = np.zeros(p_syn, dtype=np.float64)
        ej[j] = eps
        lp, _ = cox_fn(w_test + ej)
        lm, _ = cox_fn(w_test - ej)
        num_grad_cox[j] = (lp - lm) / (2.0 * eps)
    err_cox = float(np.max(np.abs(grad_cox - num_grad_cox)))
    assert err_cox < 1e-7, f"MultiViewPenalizedCoxPH finite-diff grad error too large: {err_cox}"

    # (b) MultiViewPairwiseRanker internal loss & gradient
    src_syn, dst_syn = comparable_pairs_from_survival(T_syn, E_syn)
    pair_fn = MultiViewPairwiseRanker._build_loss_and_grad(
        Z_views=Z_syn,
        src=src_syn,
        dst=dst_syn,
        n_samples=n_syn,
        pi=pi_syn,
        alpha=0.5,
    )
    _, grad_pair = pair_fn(w_test)
    num_grad_pair = np.zeros(p_syn, dtype=np.float64)
    for j in range(p_syn):
        ej = np.zeros(p_syn, dtype=np.float64)
        ej[j] = eps
        lp, _ = pair_fn(w_test + ej)
        lm, _ = pair_fn(w_test - ej)
        num_grad_pair[j] = (lp - lm) / (2.0 * eps)
    err_pair = float(np.max(np.abs(grad_pair - num_grad_pair)))
    assert err_pair < 1e-7, f"MultiViewPairwiseRanker finite-diff grad error too large: {err_pair}"

    print(
        f"[PASS] Multi-view analytic grad finite-diff (n={n_syn}, M={M_syn}, eps={eps}): "
        f"cox_max_err={err_cox:.2e}, pair_max_err={err_pair:.2e}"
    )

    # 3. Stratified cyclic view assignment invariants (n=917, B=5, pi=VIEW_WEIGHTS)
    n_inv, B_inv = 917, 5
    vidx = make_stratified_view_assignment(n_inv, VIEW_WEIGHTS, n_rotations=B_inv, seed=42)
    assert vidx.shape == (B_inv, n_inv) and vidx.dtype == np.int64, f"Unexpected shape/dtype: {vidx.shape}, {vidx.dtype}"
    c_m0 = np.sum(vidx == 0, axis=0)
    c_m1 = np.sum(vidx == 1, axis=0)
    c_stress = np.sum(vidx >= 2, axis=0)
    assert bool(np.all(c_m0 >= 2)), f"Some sample has count(m==0) < 2: min={c_m0.min()}"
    assert bool(np.all(c_m1 >= 1)), f"Some sample has count(m==1) < 1: min={c_m1.min()}"
    assert bool(np.all(c_stress == 1)), f"Some sample has count(m>=2) != 1: min={c_stress.min()}, max={c_stress.max()}"
    pi_arr = np.asarray(VIEW_WEIGHTS, dtype=np.float64)
    pi_arr = pi_arr / float(pi_arr.sum())
    max_prop_err = 0.0
    for b in range(B_inv):
        counts = np.bincount(vidx[b], minlength=len(VIEW_WEIGHTS))
        err_b = float(np.max(np.abs(counts / float(n_inv) - pi_arr)))
        max_prop_err = max(max_prop_err, err_b)
        assert err_b <= (1.0 / float(n_inv) + 1e-9), f"Rotation {b} proportion err {err_b} > 1/n"
    print(
        f"[PASS] Stratified cyclic view assignment invariants (n={n_inv}, B={B_inv}): "
        f"m0 in [{c_m0.min()},{c_m0.max()}], m1 in [{c_m1.min()},{c_m1.max()}], "
        f"stress==1 (100%), max_rot_freq_err={max_prop_err:.6f} <= {1.0/n_inv:.6f}"
    )

    # 4. max_day=28.0 views (v3, v3_tree, v2): schema parity, zero inf, zero v3_tree sentinels >= 97, zero ECG/QS
    sentinel_check_cols = (
        "HISTGRAD", "ETHNIC", "MENOSTAT", "AGEGROUP", "STAGEINIT", "STAGEBSL",
        "META", "LOC", "RECSTATUS1", "RECSTATUS2", "RECSTATUS3", "AEACNRIB",
        "pmed_bresp_worst", "pmed_set_max", "prad_set_max", "psur_residis_pos",
    )
    for vk in ("v2", "v3", "v3_tree"):
        vb = views[vk]
        cols_ref = list(vb["X99"].columns)
        for nm, df in (
            ("X99", vb["X99"]),
            ("X56", vb["X56"]),
            ("X28", vb["X28"]),
            ("X_nolong", vb["X_nolong"]),
            ("X_test", vb["X_test"]),
        ):
            assert list(df.columns) == cols_ref, f"{vk} {nm} column schema mismatch"
            assert not np.isinf(df.to_numpy(dtype=np.float64)).any(), f"Infinite value in {vk} {nm}"
        qsecg = [c for c in cols_ref if c.startswith(("ecg_", "qs1_", "qs2_"))]
        assert len(qsecg) == 0, f"Unexpected ECG/QS columns in {vk}: {qsecg}"

    for nm in ("X99", "X56", "X28", "X_test"):
        df_t = views["v3_tree"][nm]
        for col in sentinel_check_cols:
            if col in df_t.columns:
                vals = df_t[col].dropna().to_numpy()
                assert not (vals >= 97.0).any(), f"Sentinel >= 97 found in v3_tree[{nm}][{col}]"

    print(
        f"[PASS] Multi-window views (Day 99/56/28) schema/inf/sentinel/ECG-QS verified: "
        f"v2={views['v2']['n_features']}, v3={views['v3']['n_features']}, v3_tree={views['v3_tree']['n_features']}"
    )

    # 5. Fold-0 batch/single-row invariance (<1e-11) & empty-subtable resilience for 4 representative mv6 models
    v3_tr_views = [V[tr_idx] for V in views["v3"]["train_nps"]]
    v3t_tr_views = [V[tr_idx] for V in views["v3_tree"]["train_nps"]]
    X_v3t_va = views["v3_tree"]["X99_np"][va_idx]

    rep_models = [
        (
            "mv_cox_rg",
            "v3",
            MultiViewPenalizedCoxPH(
                l2_alpha=1.0, view_weights=VIEW_WEIGHTS, preprocessor=ObservedRankGaussPreprocessor()
            ),
            v3_tr_views,
            X_v3_va,
        ),
        (
            "mv_pair_rg",
            "v3",
            MultiViewPairwiseRanker(
                l2_alpha=1.0, view_weights=VIEW_WEIGHTS, preprocessor=ObservedRankGaussPreprocessor()
            ),
            v3_tr_views,
            X_v3_va,
        ),
        (
            "mv_xgb_aft",
            "v3_tree",
            StratifiedViewTreeEnsemble(
                base_factory=lambda s: XGBAFTModel(seed=s, dist="normal"),
                view_weights=VIEW_WEIGHTS,
                n_rotations=5,
                seed=42,
            ),
            v3t_tr_views,
            X_v3t_va,
        ),
        (
            "mv_et_mart",
            "v3_tree",
            MultiViewExtraTreesMartingale(
                seed=42,
                view_weights=VIEW_WEIGHTS,
                n_rotations=5,
                n_estimators_per_rot=100,
                preprocessor=ConditionalFoldPreprocessor(add_hinges=False),
            ),
            v3t_tr_views,
            X_v3t_va,
        ),
    ]

    fitted_reps: list[tuple[str, str, Any]] = []
    for mname, vk, mdl, tr_vs, X_va in rep_models:
        mdl.fit_views(tr_vs, T_tr, E_tr)
        p_full = mdl.predict(X_va)
        p_single = np.array([mdl.predict(X_va[i : i + 1])[0] for i in range(10)], dtype=np.float64)
        assert np.isfinite(p_full).all() and np.isfinite(p_single).all(), f"Non-finite pred in {mname}"
        max_diff = float(np.max(np.abs(p_full[:10] - p_single)))
        assert max_diff < 1e-11, f"Batch/single-row invariance failed for {mname}: {max_diff}"
        c0 = harrell_cindex(T[va_idx], E[va_idx], p_full)
        print(f"  [PASS] {mname:10s} ({vk:7s}) Fold-0 C={c0:.5f}, batch_vs_single_max_diff={max_diff:.2e}")
        fitted_reps.append((mname, vk, mdl))

    subtables = ("ECOG.csv", "VS.csv", "ECG.csv", "QS1.csv", "QS2.csv", "PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        shutil.copy(data_dir / "test.csv", tmp_path / "test.csv")
        sub_out = tmp_path / "test"
        sub_out.mkdir(parents=True, exist_ok=True)
        for st in subtables:
            header = (data_dir / "train" / st).read_text().splitlines()[0]
            (sub_out / st).write_text(header + "\n")

        empty_feats = {
            "v3": build_features_v3(tmp_path, "test", max_day=99.0).reindex(columns=views["v3"]["columns"]),
            "v3_tree": build_features_v3_tree(tmp_path, "test", max_day=99.0).reindex(
                columns=views["v3_tree"]["columns"]
            ),
        }
        st_arr = te_df["STUDYTYPE"].to_numpy()
        for mname, vk, mdl in fitted_reps:
            X_emp = empty_feats[vk].to_numpy(dtype=np.float64)
            assert not np.isinf(X_emp).any(), f"Infinite value in empty-subtable {vk}"
            p_emp = mdl.predict(X_emp)
            assert np.isfinite(p_emp).all(), f"Non-finite empty-subtable pred in {mname}"
            r_emp = rank_within_studytype(p_emp, st_arr)
            assert np.isfinite(r_emp).all() and (r_emp >= 0.0).all() and (r_emp <= 1.0).all()

    print("[PASS] Empty-subtable resilience verified for all 4 representative mv6 models (finite, in [0, 1])")
    print("VERIFY_PASS")
    return 0


def cmd_smoke(data_dir: Path) -> int:
    print(f"=== H005 SMOKE (Repeat-0, 5-fold, {SPEC_ID}) ===")
    t0 = time.time()
    tr_df = pd.read_csv(data_dir / "train.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    views = _build_all_views(data_dir)
    all_folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)
    folds_rep0 = [f for f in all_folds if f[0] == 0]

    cache: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    ctrl = _run_arm("control_h006_r1", _specs_control_h006_r1(), views, T, E, folds_rep0, cache=cache)
    diag_a = _run_arm("diag_v3_tree_only", _specs_diag_v3_tree_only(), views, T, E, folds_rep0, cache=cache)
    cand = _run_arm("candidate_h005", _specs_candidate_h005(), views, T, E, folds_rep0, cache=cache)

    elapsed = time.time() - t0
    for arm in (ctrl, diag_a, cand):
        b = arm["blend"]
        delta_str = ""
        if arm["arm_name"] != "control_h006_r1":
            d = _paired_delta(arm, ctrl)
            delta_str = (
                f" | dComp_5f={d['dComp']:+.5f} (wins={d['fold_wins']}/5, "
                f"dReg_5f={d['dReg']:+.5f}, dD56_5f={d['dD56']:+.5f}, dNL_5f={d['dNL']:+.5f})"
            )
        print(
            f"[{arm['arm_name']:18s}] CV_reg={b['cv_reg_mean']:.5f} | CV_d56={b['cv_day56_mean']:.5f} | "
            f"CV_no_qsecg={b['cv_no_qsecg_mean']:.5f} | CV_nolong={b['cv_no_long_mean']:.5f} | "
            f"Comp={b['cv_composite']:.5f} | OOF={b['oof_reg_cindex']:.5f} "
            f"({arm['elapsed_sec']}s, hits={arm['cache_hits']}){delta_str}"
        )

    print("  Per-model Repeat-0 breakdown (candidate_h005 vs control_h006_r1):")
    for mname in cand["models"]:
        mc = ctrl["models"][mname]
        mn = cand["models"][mname]
        print(
            f"    {mname:8s}: ctrl({mc['view']:7s},{mc['train_mode']:6s}) "
            f"Comp={mc['cv_composite']:.5f} NL={mc['cv_no_long_mean']:.5f} -> "
            f"cand({mn['view']:7s},{mn['train_mode']:6s}) "
            f"Comp={mn['cv_composite']:.5f} ({mn['cv_composite']-mc['cv_composite']:+.5f}) "
            f"NL={mn['cv_no_long_mean']:.5f} ({mn['cv_no_long_mean']-mc['cv_no_long_mean']:+.5f}) "
            f"[{mn['elapsed_sec']}s]"
        )

    d_cand = _paired_delta(cand, ctrl)
    cond_finite = bool(ctrl["all_finite"] and diag_a["all_finite"] and cand["all_finite"])
    cond_comp = d_cand["dComp"] >= -0.00015
    cond_nl = d_cand["dNL"] > 0.0
    cond_d56 = d_cand["dD56"] >= -0.00020
    smoke_pass = cond_finite and cond_comp and cond_nl and cond_d56

    print(
        f"[smoke checks      ] finite:{cond_finite} | "
        f"dComp_5f>=-0.00015:{cond_comp}({d_cand['dComp']:+.5f}) | "
        f"dNL_5f>0:{cond_nl}({d_cand['dNL']:+.5f}) | "
        f"dD56_5f>=-0.00020:{cond_d56}({d_cand['dD56']:+.5f}) | "
        f"elapsed={elapsed:.2f}s (unique_models={len(cache)})"
    )
    if smoke_pass:
        print("SMOKE_PASS")
    else:
        print("SMOKE_FAIL")
    return 0 if smoke_pass else 1


def cmd_full(data_dir: Path, root: Path) -> int:
    print(f"=== H005 FULL 15-FOLD 2x2 FACTORIAL + BLOCK DECOMPOSITION ({SPEC_ID}) ===")
    t0 = time.time()
    out_dir = root / "outputs" / "h005_domain_shift"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_csv(data_dir / "train.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    views = _build_all_views(data_dir)
    print(
        f"[features] v2={views['v2']['n_features']}, v3={views['v3']['n_features']}, "
        f"v3_tree={views['v3_tree']['n_features']} | view_weights={VIEW_WEIGHTS}"
    )
    folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)

    arm_configs = [
        ("control_h006_r1", _specs_control_h006_r1()),
        ("diag_v3_tree_only", _specs_diag_v3_tree_only()),
        ("diag_mv_shift_v2", _specs_diag_mv_shift_v2()),
        ("candidate_h005", _specs_candidate_h005()),
        ("diag_linear_mv_only", _specs_diag_linear_mv_only()),
        ("diag_tree_mv_only", _specs_diag_tree_mv_only()),
    ]

    cache: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    arms: dict[str, dict[str, Any]] = {}
    for arm_name, specs in arm_configs:
        arms[arm_name] = _run_arm(arm_name, specs, views, T, E, folds, cache=cache)

    ctrl = arms["control_h006_r1"]
    diag_a = arms["diag_v3_tree_only"]
    diag_b = arms["diag_mv_shift_v2"]
    cand = arms["candidate_h005"]
    diag_lin = arms["diag_linear_mv_only"]
    diag_tree = arms["diag_tree_mv_only"]

    repro_err = abs(ctrl["blend"]["cv_composite"] - CONTROL_H006_R1_FULL_COMP_REF)
    print(
        f"[repro check] control_h006_r1 CV_composite={ctrl['blend']['cv_composite']:.6f} "
        f"(ref≈{CONTROL_H006_R1_FULL_COMP_REF:.5f}, diff={repro_err:.2e})"
    )

    summary_arms: dict[str, Any] = {}
    for name, res in arms.items():
        b = res["blend"]
        delta = _paired_delta(res, ctrl) if name != "control_h006_r1" else None
        delta_str = ""
        if delta is not None:
            delta_str = (
                f" | dComp={delta['dComp']:+.5f}±{delta['dComp_se']:.5f} "
                f"(t={delta['t_stat']:+.2f}, wins={delta['fold_wins']}/15, "
                f"dReg={delta['dReg']:+.5f}, dD56={delta['dD56']:+.5f}, dNL={delta['dNL']:+.5f})"
            )
        print(
            f"[{name:20s}] ({res['n_models']}m, {res['n_features_label']:18s}) "
            f"CV_reg={b['cv_reg_mean']:.5f}±{b['cv_reg_std']:.4f} | "
            f"CV_d56={b['cv_day56_mean']:.5f} | CV_no_qsecg={b['cv_no_qsecg_mean']:.5f} | "
            f"CV_nolong={b['cv_no_long_mean']:.5f} | Comp={b['cv_composite']:.5f} | "
            f"OOF={b['oof_reg_cindex']:.5f} ({res['elapsed_sec']}s, hits={res['cache_hits']}){delta_str}"
        )
        summary_arms[name] = {
            "n_models": res["n_models"],
            "views_used": res["views_used"],
            "train_modes_used": res["train_modes_used"],
            "n_features_by_view": res["n_features_by_view"],
            "cache_hits": res["cache_hits"],
            "elapsed_sec": res["elapsed_sec"],
            "blend": b,
            "models": res["models"],
            "paired_vs_control_h006_r1": delta,
        }

    # 2x2 factorial & block decomposition summary
    comp_ctrl = ctrl["blend"]["cv_composite"]
    comp_a = diag_a["blend"]["cv_composite"]
    comp_b = diag_b["blend"]["cv_composite"]
    comp_cand = cand["blend"]["cv_composite"]
    comp_lin = diag_lin["blend"]["cv_composite"]
    comp_tree = diag_tree["blend"]["cv_composite"]
    factorial_2x2 = {
        "effect_v3_tree_only": float(comp_a - comp_ctrl),
        "effect_mv_shift_v2": float(comp_b - comp_ctrl),
        "effect_joint_candidate_h005": float(comp_cand - comp_ctrl),
        "interaction_synergy": float((comp_cand - comp_ctrl) - ((comp_a - comp_ctrl) + (comp_b - comp_ctrl))),
        "block_linear_mv_over_v3_tree": float(comp_lin - comp_a),
        "block_tree_mv_over_v3_tree": float(comp_tree - comp_a),
        "block_joint_mv_over_v3_tree": float(comp_cand - comp_a),
        "block_mv_interaction": float((comp_cand - comp_a) - ((comp_lin - comp_a) + (comp_tree - comp_a))),
    }
    print("\n=== 2x2 FACTORIAL & BLOCK DECOMPOSITION SUMMARY ===")
    for k, v in factorial_2x2.items():
        print(f"  {k:32s} = {v:+.5f}")

    # All 20 unique cached models breakdown
    print(f"\n=== UNIQUE BASE MODELS (15-FOLD, count={len(cache)}) ===")
    unique_models_summary: dict[str, Any] = {}
    for (m, v, p, tm), r in cache.items():
        lbl = f"{m}[{v},{tm}]"
        print(
            f"  {lbl:24s} ({p:13s}): CV_reg={r['cv_reg_mean']:.5f}±{r['cv_reg_std']:.4f} | "
            f"CV_d56={r['cv_day56_mean']:.5f} | CV_no_qsecg={r['cv_no_qsecg_mean']:.5f} | "
            f"CV_nolong={r['cv_no_long_mean']:.5f} | Comp={r['cv_composite']:.5f} | "
            f"OOF={r['oof_reg_cindex']:.5f} ({r['elapsed_sec']}s)"
        )
        unique_models_summary[lbl] = {
            "model": m,
            "view": v,
            "prep": p,
            "train_mode": tm,
            "cv_reg_mean": r["cv_reg_mean"],
            "cv_reg_std": r["cv_reg_std"],
            "cv_day56_mean": r["cv_day56_mean"],
            "cv_no_qsecg_mean": r["cv_no_qsecg_mean"],
            "cv_no_long_mean": r["cv_no_long_mean"],
            "cv_composite": r["cv_composite"],
            "oof_reg_cindex": r["oof_reg_cindex"],
            "oof_day56_cindex": r["oof_day56_cindex"],
            "oof_no_long_cindex": r["oof_no_long_cindex"],
            "elapsed_sec": r["elapsed_sec"],
        }

    # 7x7 OOF Spearman correlation matrix across candidate_h005 models
    cand_specs = _specs_candidate_h005()
    cand_labels = [f"{m}[{v},{tm}]" for m, v, _, tm, _ in cand_specs]
    cand_oofs = [cache[(m, v, p, tm)]["oof_reg"].mean(axis=0) for m, v, p, tm, _ in cand_specs]
    n_c = len(cand_labels)
    corr_mat = np.eye(n_c, dtype=np.float64)
    for i in range(n_c):
        for j in range(i + 1, n_c):
            rho = float(spearmanr(cand_oofs[i], cand_oofs[j]).statistic)
            corr_mat[i, j] = rho
            corr_mat[j, i] = rho

    corr_dict = {
        cand_labels[i]: {cand_labels[j]: round(float(corr_mat[i, j]), 4) for j in range(n_c)}
        for i in range(n_c)
    }
    print("\n=== 7x7 OOF SPEARMAN CORRELATION MATRIX (candidate_h005) ===")
    print("                        " + " ".join(f"{lbl[:11]:>11s}" for lbl in cand_labels))
    for i, lbl in enumerate(cand_labels):
        vals = " ".join(f"{corr_mat[i, j]:11.4f}" for j in range(n_c))
        print(f"{lbl:24s}{vals}")

    # Generate test submission CSV with independent within-STUDYTYPE [0, 1] rank normalization
    test_pred = rank_within_studytype(cand["test_raw"], te_df["STUDYTYPE"].to_numpy())
    assert np.isfinite(test_pred).all(), "Non-finite candidate_h005 test predictions"
    assert (test_pred >= 0.0).all() and (test_pred <= 1.0).all(), "candidate_h005 test predictions out of [0, 1]"
    sub_path = out_dir / "h005_sub.csv"
    pd.DataFrame({"USUBJID": te_df["USUBJID"], "prediction": test_pred}).to_csv(sub_path, index=False)

    summary = {
        "spec_id": SPEC_ID,
        "hypothesis_id": "H005",
        "family_id": "domain_shift_invariance",
        "view_weights": list(VIEW_WEIGHTS),
        "n_train": int(len(tr_df)),
        "cv_scheme": "5-fold x 3-repeat StratifiedKFold(PROGRESS, PROGRESSDAY quartile)",
        "control_h006_r1_repro_diff": repro_err,
        "unique_model_evals": len(cache),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "arms": summary_arms,
        "factorial_2x2": factorial_2x2,
        "unique_models": unique_models_summary,
        "oof_spearman_corr_7x7": corr_dict,
        "submission_path": str(sub_path),
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[saved] {metrics_path}")
    print(
        f"[saved] {sub_path} (rows={len(te_df)}, finite={np.isfinite(test_pred).all()}, "
        f"min={test_pred.min():.6f}, max={test_pred.max():.6f})"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="H005 Multi-View Domain-Shift Invariance Benchmark")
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
