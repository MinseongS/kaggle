"""H007-r1 6-Paradigm Orthogonal Survival Expansion 2x2 Factorial A/B Benchmark:
Non-Proportional Piecewise-Exponential Neural Hazard (PWE-MLP, v3) +
Jackknife KM Pseudo-Risk Survival Forest (PseudoRiskSurvivalForest, v2)
with CatBoost removed and XGBoost equal-weight (1/8) restored.

Spec ID: s20261230-h007-r1-pwe-rsf

Modes:
  - verify : (a) Exact LOO KM jackknife verification (toy + fold-0, max_err < 1e-12 & C-index > 0.70),
             (b) BaggedPWENeuralHazard analytic vs finite-difference gradient check (err < 1e-6),
             (c) Fold-0 non-collapse (std > 1e-3) & calibrated sign sanity (C_tr > 0.65, C_va > 0.58)
                 for mlp_pwe & rsf_pseudo,
             (d) Zero-transduction perturbation check (max_diff == 0.0) across all 8 H007_r1_pwe_rsf models,
             (e) Empty-subtable (8 header-only CSVs) dual-view 8-model equal-weighted inference finite & [0, 1].
  - smoke  : Repeat-0 (5-fold) fast smoke gate comparing all 5 arms (2x2 factorial + control_v2).
  - full   : Full 15-fold (5x3) CV across all 5 arms with shared model memoization (14 unique models)
             + 2x2 factorial ablation + 9x9 OOF rank correlation.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from novartis.cv import make_survival_folds
from novartis.features import build_features_v2, build_features_v3
from novartis.metrics import harrell_cindex, rank_within_studytype
from novartis.models import (
    BaggedPWENeuralHazard,
    ConditionalFoldPreprocessor,
    ExtraTreesMartingale,
    ObservedRankGaussPreprocessor,
    PairwiseCIndexRanker,
    PenalizedCoxPH,
    PenalizedCoxRG,
    PseudoRiskSurvivalForest,
    XGBAFTModel,
    XGBCoxModel,
    jackknife_km_pseudo_risk,
)
from novartis.train_baseline import evaluate_model_family, mask_cols_by_prefix

SPEC_ID = "s20261230-h007-r1-pwe-rsf"
CONTROL_V2_REP0_COMP_REF = 0.648308961221
CONTROL_V2_FULL_COMP_REF = 0.6486153976072776
CONTROL_H006_R1_FULL_COMP_REF = 0.65015


def _specs_control_v2():
    w = 1.0 / 7.0
    return [
        ("cox_z",   "v2", "default", w, lambda seed: PenalizedCoxPH(l2_alpha=1.0)),
        ("cox_rg",  "v2", "default", w, lambda seed: PenalizedCoxRG(l2_alpha=1.0)),
        ("pair_z",  "v2", "default", w, lambda seed: PairwiseCIndexRanker(l2_alpha=0.5, rank_gauss=False)),
        ("pair_rg", "v2", "default", w, lambda seed: PairwiseCIndexRanker(l2_alpha=1.0, rank_gauss=True)),
        ("xgb_cox", "v2", "native",  w, lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft", "v2", "native",  w, lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        ("et_mart", "v2", "default", w, lambda seed: ExtraTreesMartingale(seed=seed)),
    ]


def _specs_control_h006_r1():
    w = 1.0 / 7.0
    return [
        ("cox_z",   "v3", "cond_no_hinge", w, lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
        ("cox_rg",  "v3", "obs_rg",        w, lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
        ("pair_z",  "v3", "cond_no_hinge", w, lambda seed: PairwiseCIndexRanker(l2_alpha=0.5, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
        ("pair_rg", "v3", "obs_rg",        w, lambda seed: PairwiseCIndexRanker(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
        ("xgb_cox", "v2", "native",        w, lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft", "v2", "native",        w, lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        ("et_mart", "v2", "cond_no_hinge", w, lambda seed: ExtraTreesMartingale(seed=seed, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
    ]


def _specs_diag_add_mlp_pwe():
    w = 1.0 / 8.0
    return [
        ("cox_z",   "v3", "cond_no_hinge", w, lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
        ("cox_rg",  "v3", "obs_rg",        w, lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
        ("pair_z",  "v3", "cond_no_hinge", w, lambda seed: PairwiseCIndexRanker(l2_alpha=0.5, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
        ("pair_rg", "v3", "obs_rg",        w, lambda seed: PairwiseCIndexRanker(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
        ("mlp_pwe", "v3", "obs_rg",        w, lambda seed: BaggedPWENeuralHazard(seed=seed)),
        ("xgb_cox", "v2", "native",        w, lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft", "v2", "native",        w, lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        ("et_mart", "v2", "cond_no_hinge", w, lambda seed: ExtraTreesMartingale(seed=seed, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
    ]


def _specs_diag_swap_rsf_pseudo():
    w = 1.0 / 7.0
    return [
        ("cox_z",      "v3", "cond_no_hinge", w, lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
        ("cox_rg",     "v3", "obs_rg",        w, lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
        ("pair_z",     "v3", "cond_no_hinge", w, lambda seed: PairwiseCIndexRanker(l2_alpha=0.5, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
        ("pair_rg",    "v3", "obs_rg",        w, lambda seed: PairwiseCIndexRanker(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
        ("xgb_cox",    "v2", "native",        w, lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft",    "v2", "native",        w, lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        ("rsf_pseudo", "v2", "cond_no_hinge", w, lambda seed: PseudoRiskSurvivalForest(seed=seed)),
    ]


def _specs_h007_r1_pwe_rsf():
    w = 0.125
    return [
        ("cox_z",      "v3", "cond_no_hinge", w, lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
        ("cox_rg",     "v3", "obs_rg",        w, lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
        ("pair_z",     "v3", "cond_no_hinge", w, lambda seed: PairwiseCIndexRanker(l2_alpha=0.5, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
        ("pair_rg",    "v3", "obs_rg",        w, lambda seed: PairwiseCIndexRanker(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
        ("mlp_pwe",    "v3", "obs_rg",        w, lambda seed: BaggedPWENeuralHazard(seed=seed)),
        ("xgb_cox",    "v2", "native",        w, lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft",    "v2", "native",        w, lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        ("rsf_pseudo", "v2", "cond_no_hinge", w, lambda seed: PseudoRiskSurvivalForest(seed=seed)),
    ]


def _build_views(data_dir: Path) -> dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    X99_v2 = build_features_v2(data_dir, "train", max_day=99.0)
    X56_v2 = build_features_v2(data_dir, "train", max_day=56.0)
    Xnl_v2 = mask_cols_by_prefix(X99_v2, ("ecog_", "vs_"))
    Xte_v2 = build_features_v2(data_dir, "test", max_day=99.0).reindex(columns=X99_v2.columns)

    X99_v3 = build_features_v3(data_dir, "train", max_day=99.0)
    X56_v3 = build_features_v3(data_dir, "train", max_day=56.0)
    Xnl_v3 = mask_cols_by_prefix(X99_v3, ("ecog_", "vs_"))
    Xte_v3 = build_features_v3(data_dir, "test", max_day=99.0).reindex(columns=X99_v3.columns)

    return {
        "v2": (X99_v2, X56_v2, Xnl_v2, Xte_v2),
        "v3": (X99_v3, X56_v3, Xnl_v3, Xte_v3),
    }


def _run_arm(
    arm_name: str,
    specs: list[tuple[str, str, str, float, object]],
    views: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    T: np.ndarray,
    E: np.ndarray,
    folds: list[tuple[int, int, np.ndarray, np.ndarray]],
    cache: dict[tuple[str, str, str], dict] | None = None,
) -> dict:
    t0 = time.time()
    if cache is None:
        cache = {}

    results: dict[str, dict] = {}
    routing: dict[str, dict[str, str | int | float]] = {}
    weights_list: list[float] = []
    n_cache_hits = 0

    for model_name, view_key, prep_tag, weight, model_fn in specs:
        cache_key = (model_name, view_key, prep_tag)
        X99, X56, X_nolong, X_test = views[view_key]
        if cache_key in cache:
            res = cache[cache_key]
            n_cache_hits += 1
        else:
            res = evaluate_model_family(model_name, model_fn, X99, X56, X_nolong, X_test, T, E, folds)
            cache[cache_key] = res
        results[model_name] = res
        weights_list.append(float(weight))
        routing[model_name] = {
            "view": view_key,
            "prep": prep_tag,
            "weight": float(weight),
            "n_features": int(X99.shape[1]),
        }

    weights = np.asarray(weights_list, dtype=np.float64)
    assert abs(float(weights.sum()) - 1.0) < 1e-12, f"Arm {arm_name} weights sum to {weights.sum()} != 1.0"

    names = list(results.keys())
    equal_weights = bool(np.allclose(weights, weights[0], atol=1e-12, rtol=0.0))
    if equal_weights:
        blend_reg = np.mean([results[k]["oof_reg"] for k in names], axis=0)
        blend_d56 = np.mean([results[k]["oof_d56"] for k in names], axis=0)
        blend_nolong = np.mean([results[k]["oof_msk"] for k in names], axis=0)
    else:
        blend_reg = np.average([results[k]["oof_reg"] for k in names], axis=0, weights=weights)
        blend_d56 = np.average([results[k]["oof_d56"] for k in names], axis=0, weights=weights)
        blend_nolong = np.average([results[k]["oof_msk"] for k in names], axis=0, weights=weights)

    b_fold_reg, b_fold_d56, b_fold_nolong, b_fold_comp = [], [], [], []
    for rep, _fold, _, va_idx in folds:
        r_reg = harrell_cindex(T[va_idx], E[va_idx], blend_reg[rep, va_idx])
        r_d56 = harrell_cindex(T[va_idx], E[va_idx], blend_d56[rep, va_idx])
        r_nl = harrell_cindex(T[va_idx], E[va_idx], blend_nolong[rep, va_idx])
        b_fold_reg.append(r_reg)
        b_fold_d56.append(r_d56)
        b_fold_nolong.append(r_nl)
        # ECG/QS are completely excluded from both v2 and v3 -> CV_no_qsecg == CV_reg identically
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

    if equal_weights:
        test_raw = np.mean([results[k]["test_rank"] for k in names], axis=0)
    else:
        test_raw = np.average([results[k]["test_rank"] for k in names], axis=0, weights=weights)
    elapsed = time.time() - t0

    used_views = sorted({v for _, v, _, _, _ in specs})
    n_features_by_view = {v: int(views[v][0].shape[1]) for v in used_views}
    n_features_label = (
        str(n_features_by_view[used_views[0]])
        if len(used_views) == 1
        else "/".join(f"{v}:{n_features_by_view[v]}" for v in used_views)
    )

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
                "weight": routing[k]["weight"],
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
        "all_finite": bool(
            np.isfinite(oof_reg_mean).all()
            and np.isfinite(oof_d56_mean).all()
            and np.isfinite(oof_nl_mean).all()
            and np.isfinite(test_raw).all()
        ),
    }


def _paired_delta(arm: dict, ref: dict) -> dict:
    d_comp = arm["fold_comp"] - ref["fold_comp"]
    d_reg = arm["fold_reg"] - ref["fold_reg"]
    d_d56 = arm["fold_d56"] - ref["fold_d56"]
    d_nl = arm["fold_nolong"] - ref["fold_nolong"]
    n_f = len(d_comp)
    se = float(np.std(d_comp, ddof=1) / np.sqrt(n_f)) if n_f > 1 else 0.0
    mean_c = float(np.mean(d_comp))
    return {
        "delta_composite_mean": mean_c,
        "delta_composite_se": se,
        "delta_composite_t": float(mean_c / se) if se > 0.0 else 0.0,
        "fold_wins_15": int(np.sum(d_comp > 0.0)),
        "fold_ties_15": int(np.sum(d_comp == 0.0)),
        "fold_losses_15": int(np.sum(d_comp < 0.0)),
        "delta_reg_mean": float(np.mean(d_reg)),
        "delta_day56_mean": float(np.mean(d_d56)),
        "delta_nolong_mean": float(np.mean(d_nl)),
    }


def _explicit_loo_km_pseudo_risk(
    T: np.ndarray,
    E: np.ndarray,
    n_quantiles: int = 17,
    q_min: float = 0.05,
    q_max: float = 0.85,
) -> np.ndarray:
    """Explicit O(n^2) leave-one-out Kaplan-Meier reference for exact verification."""
    T = np.asarray(T, dtype=np.float64)
    E = (np.asarray(E) == 1).astype(np.int8)
    n = len(T)
    t_ev = T[E == 1]
    taus = np.unique(np.quantile(t_ev, np.linspace(q_min, q_max, n_quantiles)))

    def km_at_taus(t_arr: np.ndarray, e_arr: np.ndarray) -> np.ndarray:
        u = np.unique(t_arr[e_arr == 1])
        if len(u) == 0:
            return np.ones(len(taus), dtype=np.float64)
        surv = 1.0
        s_u = np.empty(len(u), dtype=np.float64)
        for j, t_u in enumerate(u):
            y = float(np.sum(t_arr >= t_u))
            d = float(np.sum((t_arr == t_u) & (e_arr == 1)))
            surv *= (y - d) / y
            s_u[j] = surv
        out = np.ones(len(taus), dtype=np.float64)
        for m, tau in enumerate(taus):
            idx = int(np.searchsorted(u, tau, side="right")) - 1
            if idx >= 0:
                out[m] = s_u[idx]
        return out

    s_full = km_at_taus(T, E)
    psi = np.empty(n, dtype=np.float64)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        s_loo = km_at_taus(T[mask], E[mask])
        theta_i = float(n) * s_full - float(n - 1) * s_loo
        psi[i] = 1.0 - float(np.mean(theta_i))
    return psi


def cmd_verify(data_dir: Path) -> int:
    print(f"=== H007-r1 VERIFY ({SPEC_ID}) ===")
    tr_df = pd.read_csv(data_dir / "train.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    X99_v2 = build_features_v2(data_dir, "train", max_day=99.0)
    X99_v3 = build_features_v3(data_dir, "train", max_day=99.0)
    cols_v2 = list(X99_v2.columns)
    cols_v3 = list(X99_v3.columns)
    assert X99_v2.shape[1] == 97, f"Expected v2 p=97, got {X99_v2.shape[1]}"
    assert X99_v3.shape[1] == 112, f"Expected v3 p=112, got {X99_v3.shape[1]}"

    folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)
    _, _, tr_idx, va_idx = folds[0]
    arrs_tr = {
        "v2": X99_v2.to_numpy(dtype=np.float64)[tr_idx],
        "v3": X99_v3.to_numpy(dtype=np.float64)[tr_idx],
    }
    arrs_va = {
        "v2": X99_v2.to_numpy(dtype=np.float64)[va_idx],
        "v3": X99_v3.to_numpy(dtype=np.float64)[va_idx],
    }

    # (a) Exact LOO KM jackknife verification (toy + fold-0) & C-index sanity
    T_toy = np.array([100.0, 150.0, 200.0, 300.0], dtype=np.float64)
    E_toy = np.array([1, 0, 1, 0], dtype=np.int64)
    psi_toy_vec = jackknife_km_pseudo_risk(T_toy, E_toy, clip_range=(-1e9, 1e9))
    psi_toy_ref = _explicit_loo_km_pseudo_risk(T_toy, E_toy)
    err_toy = float(np.max(np.abs(psi_toy_vec - psi_toy_ref)))
    assert err_toy < 1e-12, f"Toy LOO KM mismatch: max_abs_err={err_toy}"

    psi_f0_vec = jackknife_km_pseudo_risk(T[tr_idx], E[tr_idx], clip_range=(-1e9, 1e9))
    psi_f0_ref = _explicit_loo_km_pseudo_risk(T[tr_idx], E[tr_idx])
    err_f0 = float(np.max(np.abs(psi_f0_vec - psi_f0_ref)))
    assert err_f0 < 1e-12, f"Fold-0 LOO KM mismatch: max_abs_err={err_f0}"

    psi_f0_clip = jackknife_km_pseudo_risk(T[tr_idx], E[tr_idx])
    c_psi = harrell_cindex(T[tr_idx], E[tr_idx], psi_f0_clip)
    assert c_psi > 0.70, f"Fold-0 jackknife KM pseudo-risk C-index too low: {c_psi}"
    print(f"[PASS] (a) Jackknife KM LOO exact match: err_toy={err_toy:.2e}, err_f0={err_f0:.2e}, C(psi)={c_psi:.5f}")

    # (b) BaggedPWENeuralHazard analytic vs finite-difference gradient check (5 random directions)
    pwe_chk = BaggedPWENeuralHazard(seed=42)
    Xs_chk = pwe_chk.prep_.fit_transform(arrs_tr["v3"])
    T_tr = T[tr_idx]
    E_tr = (E[tr_idx] == 1).astype(np.int8)
    n_tr, d_tr = Xs_chk.shape
    t_min = float(np.min(T_tr)) - 1.0
    t_ev = T_tr[E_tr == 1]
    q_cuts = np.linspace(0.0, 1.0, pwe_chk.n_intervals + 1)[1:-1]
    cuts = np.unique(np.quantile(t_ev, q_cuts))
    edges = np.concatenate([[t_min], cuts, [np.inf]])
    K = len(edges) - 1
    D_exp = np.zeros((n_tr, K), dtype=np.float64)
    Y_ev = np.zeros((n_tr, K), dtype=np.float64)
    for k in range(K):
        lo, hi = edges[k], edges[k + 1]
        D_exp[:, k] = np.maximum(0.0, np.minimum(T_tr, hi) - lo) / 100.0
        Y_ev[:, k] = ((E_tr == 1) & (T_tr > lo) & (T_tr <= hi)).astype(np.float64)
    n_ev = max(float(np.sum(Y_ev)), 1.0)
    H = pwe_chk.hidden_dim
    d_sub = max(min(16, d_tr), int(round(pwe_chk.subspace_frac * d_tr)))
    rng_g = np.random.default_rng(777)
    sub_idx = np.sort(rng_g.choice(d_tr, size=d_sub, replace=False))
    X_sub = Xs_chk[:, sub_idx]
    loss_and_grad = pwe_chk._make_loss_and_grad(X_sub, D_exp, Y_ev, n_ev, d_sub, H, K)

    n_params = d_sub * H + H + H + H * K + K
    theta_test = rng_g.normal(0.0, 0.25, size=n_params)
    _, grad_an = loss_and_grad(theta_test)
    eps = 1e-6
    max_grad_err = 0.0
    for _ in range(5):
        v = rng_g.normal(0.0, 1.0, size=n_params)
        v /= np.linalg.norm(v)
        f_plus, _ = loss_and_grad(theta_test + eps * v)
        f_minus, _ = loss_and_grad(theta_test - eps * v)
        fd_dir = (f_plus - f_minus) / (2.0 * eps)
        an_dir = float(np.dot(grad_an, v))
        max_grad_err = max(max_grad_err, abs(fd_dir - an_dir))
    assert max_grad_err < 1e-6, f"PWE-MLP analytic gradient check failed: max_err={max_grad_err}"
    print(f"[PASS] (b) BaggedPWENeuralHazard analytic gradient check (5 dirs, eps=1e-6): max_err={max_grad_err:.2e}")

    # (c) & (d) Fit all 8 H007_r1_pwe_rsf routed models on fold-0:
    # Check non-collapse + calibrated sign sanity (C_tr > 0.65, C_va > 0.58) on mlp_pwe & rsf_pseudo,
    # and zero-transduction (max_diff == 0.0) on all 8 models
    rng_p = np.random.default_rng(123)
    arrs_va_pert = {}
    for vk in ("v2", "v3"):
        Xp = arrs_va[vk].copy()
        Xp[0, :] = rng_p.normal(loc=1e4, scale=1e3, size=Xp.shape[1])
        Xp[0, ::3] = np.nan
        arrs_va_pert[vk] = Xp

    new_models_checked: dict[str, tuple[float, float, float]] = {}
    fitted_models: list[tuple[str, str, float, object]] = []
    for name, view_key, _prep_tag, weight, fn in _specs_h007_r1_pwe_rsf():
        X_tr = arrs_tr[view_key]
        X_va = arrs_va[view_key]
        X_va_pert = arrs_va_pert[view_key]

        mdl = fn(seed=42)
        mdl.fit(X_tr, T[tr_idx], E[tr_idx])

        # Temporarily force single-threaded prediction on tree ensembles for exact 0.0 ULP reproducibility
        saved_jobs: list[tuple[object, int]] = []
        for attr in ("mdl_", "rf_", "et_"):
            sub_est = getattr(mdl, attr, None)
            if sub_est is not None and hasattr(sub_est, "n_jobs"):
                saved_jobs.append((sub_est, sub_est.n_jobs))
                sub_est.n_jobs = 1

        p_tr = mdl.predict(X_tr)
        p_orig = mdl.predict(X_va)
        p_pert = mdl.predict(X_va_pert)

        for sub_est, orig_j in saved_jobs:
            sub_est.n_jobs = orig_j

        assert (
            np.isfinite(p_tr).all() and np.isfinite(p_orig).all() and np.isfinite(p_pert).all()
        ), f"Non-finite pred in {name}"
        max_diff = float(np.max(np.abs(p_orig[1:] - p_pert[1:])))
        assert max_diff == 0.0, f"Transduction leak detected in {name} ({view_key}): max_diff={max_diff}"

        if name in ("mlp_pwe", "rsf_pseudo"):
            std_va = float(np.std(p_orig))
            c_tr = harrell_cindex(T[tr_idx], E[tr_idx], p_tr)
            c_va = harrell_cindex(T[va_idx], E[va_idx], p_orig)
            assert std_va > 1e-3, f"Model {name} collapsed on fold-0: std={std_va}"
            assert c_tr > 0.65, f"Model {name} fold-0 train C-index sign failure: C_tr={c_tr}"
            assert c_va > 0.58, f"Model {name} fold-0 val C-index sign/quality failure: C_va={c_va}"
            new_models_checked[name] = (std_va, c_tr, c_va)

        fitted_models.append((name, view_key, weight, mdl))

    print(
        "[PASS] (c) New 2 models fold-0 sanity: "
        + " | ".join(
            f"{k}: std={v[0]:.4f}, C_tr={v[1]:.5f}, C_va={v[2]:.5f}" for k, v in new_models_checked.items()
        )
    )
    print("[PASS] (d) Zero-transduction verified across all 8 H007_r1_pwe_rsf models (max_diff == 0.0)")

    # (e) Empty-subtable edge-case test (all 8 subtables header-only CSVs) for dual-view 8-model equal-weighted inference
    subtables = ("ECOG.csv", "VS.csv", "ECG.csv", "QS1.csv", "QS2.csv", "PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        shutil.copy(data_dir / "test.csv", tmp_path / "test.csv")
        sub_out = tmp_path / "test"
        sub_out.mkdir(parents=True, exist_ok=True)
        for st in subtables:
            header = (data_dir / "train" / st).read_text().splitlines()[0]
            (sub_out / st).write_text(header + "\n")

        X_empty_v2 = build_features_v2(tmp_path, "test", max_day=99.0).reindex(columns=cols_v2)
        X_empty_v3 = build_features_v3(tmp_path, "test", max_day=99.0).reindex(columns=cols_v3)
        assert list(X_empty_v2.columns) == cols_v2, "Empty-subtable v2 schema mismatch!"
        assert list(X_empty_v3.columns) == cols_v3, "Empty-subtable v3 schema mismatch!"
        empty_arrs = {
            "v2": X_empty_v2.to_numpy(dtype=np.float64),
            "v3": X_empty_v3.to_numpy(dtype=np.float64),
        }
        assert not np.isinf(empty_arrs["v2"]).any(), "Infinite values in empty-subtable v2!"
        assert not np.isinf(empty_arrs["v3"]).any(), "Infinite values in empty-subtable v3!"

        rank_preds = []
        weights = []
        for name, view_key, weight, mdl in fitted_models:
            p = mdl.predict(empty_arrs[view_key])
            assert np.isfinite(p).all(), f"Non-finite prediction on empty subtables for {name} ({view_key})"
            r = (rankdata(p, method="average") - 0.5) / len(p)
            rank_preds.append(r)
            weights.append(weight)
        blend_empty = np.average(rank_preds, axis=0, weights=weights)
        final_empty = rank_within_studytype(blend_empty, te_df["STUDYTYPE"].to_numpy())
        assert np.isfinite(final_empty).all(), "Non-finite final empty-subtable predictions"
        assert (final_empty >= 0.0).all() and (final_empty <= 1.0).all(), "Empty-subtable predictions outside [0, 1]"
    print("[PASS] (e) Empty-subtable dual-view (v2+v3) 8-model equal-weighted inference finite and within [0, 1]")
    print("VERIFY_PASS=True")
    return 0


def cmd_smoke(data_dir: Path) -> int:
    print(f"=== H007-r1 SMOKE (rep == 0, 5-fold, {SPEC_ID}) ===")
    t0 = time.time()
    tr_df = pd.read_csv(data_dir / "train.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    views = _build_views(data_dir)
    all_folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)
    folds_rep0 = [f for f in all_folds if f[0] == 0]

    arm_configs = [
        ("control_v2",           _specs_control_v2()),
        ("control_h006_r1",      _specs_control_h006_r1()),
        ("diag_add_mlp_pwe",     _specs_diag_add_mlp_pwe()),
        ("diag_swap_rsf_pseudo", _specs_diag_swap_rsf_pseudo()),
        ("H007_r1_pwe_rsf",      _specs_h007_r1_pwe_rsf()),
    ]
    cache: dict[tuple[str, str, str], dict] = {}
    arms: dict[str, dict] = {}
    for arm_name, specs in arm_configs:
        arms[arm_name] = _run_arm(arm_name, specs, views, T, E, folds_rep0, cache=cache)

    ctrl_v2 = arms["control_v2"]
    ctrl_r1 = arms["control_h006_r1"]
    treat = arms["H007_r1_pwe_rsf"]

    elapsed = time.time() - t0
    repro_err = abs(ctrl_v2["blend"]["cv_composite"] - CONTROL_V2_REP0_COMP_REF)

    mlp_reg = treat["models"]["mlp_pwe"]["cv_reg_mean"]
    rsf_reg = treat["models"]["rsf_pseudo"]["cv_reg_mean"]
    et_reg = ctrl_r1["models"]["et_mart"]["cv_reg_mean"]

    for arm_name, arm in arms.items():
        b = arm["blend"]
        print(
            f"[{arm_name:20s}] CV_reg={b['cv_reg_mean']:.5f} | CV_d56={b['cv_day56_mean']:.5f} | "
            f"CV_no_qsecg={b['cv_no_qsecg_mean']:.5f} | CV_nolong={b['cv_no_long_mean']:.5f} | "
            f"Comp={b['cv_composite']:.5f} | OOF={b['oof_reg_cindex']:.5f}"
        )

    for label, m in (
        ("mlp_pwe", treat["models"]["mlp_pwe"]),
        ("rsf_pseudo", treat["models"]["rsf_pseudo"]),
        ("et_mart", ctrl_r1["models"]["et_mart"]),
    ):
        print(
            f"    [base:{label:10s}] ({m['view']},{m['prep']:13s}) CV_reg={m['cv_reg_mean']:.5f} | "
            f"CV_d56={m['cv_day56_mean']:.5f} | CV_nolong={m['cv_no_long_mean']:.5f} | "
            f"Comp={m['cv_composite']:.5f} | OOF={m['oof_reg_cindex']:.5f} ({m['elapsed_sec']}s)"
        )

    delta_vs_r1 = treat["blend"]["cv_composite"] - ctrl_r1["blend"]["cv_composite"]
    delta_vs_v2 = treat["blend"]["cv_composite"] - ctrl_v2["blend"]["cv_composite"]
    print(
        f"[smoke delta        ] vs control_h006_r1={delta_vs_r1:+.5f} | vs control_v2={delta_vs_v2:+.5f} | "
        f"repro_err={repro_err:.2e} | elapsed={elapsed:.2f}s (unique_models={len(cache)})"
    )

    cond_time = elapsed <= 45.0
    cond_finite = all(a["all_finite"] for a in arms.values())
    cond_repro = repro_err < 1e-6
    cond_mlp = mlp_reg >= 0.6400
    cond_rsf = (rsf_reg >= 0.6360) and (rsf_reg > et_reg)
    cond_beat_r1 = treat["blend"]["cv_composite"] > ctrl_r1["blend"]["cv_composite"]

    smoke_pass = (
        cond_time
        and cond_finite
        and cond_repro
        and cond_mlp
        and cond_rsf
        and cond_beat_r1
    )
    print(
        f"[smoke checks       ] time={cond_time} finite={cond_finite} repro={cond_repro} "
        f"mlp={cond_mlp}({mlp_reg:.5f}) rsf={cond_rsf}({rsf_reg:.5f}>et:{et_reg:.5f}) "
        f"beat_r1={cond_beat_r1}({delta_vs_r1:+.5f})"
    )
    print(f"SMOKE_PASS={smoke_pass}")
    return 0 if smoke_pass else 1


def cmd_full(data_dir: Path, root: Path) -> int:
    print(f"=== H007-r1 FULL 15-FOLD 2x2 FACTORIAL BENCHMARK ({SPEC_ID}) ===")
    t0 = time.time()
    out_dir = root / "outputs" / "h007_deep_survival_rsf"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_csv(data_dir / "train.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    views = _build_views(data_dir)
    print(f"[features] v2={views['v2'][0].shape}, v3={views['v3'][0].shape}")
    folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)

    arm_configs = [
        ("control_v2",           _specs_control_v2()),
        ("control_h006_r1",      _specs_control_h006_r1()),
        ("diag_add_mlp_pwe",     _specs_diag_add_mlp_pwe()),
        ("diag_swap_rsf_pseudo", _specs_diag_swap_rsf_pseudo()),
        ("H007_r1_pwe_rsf",      _specs_h007_r1_pwe_rsf()),
    ]

    cache: dict[tuple[str, str, str], dict] = {}
    arms: dict[str, dict] = {}
    for arm_name, specs in arm_configs:
        arms[arm_name] = _run_arm(arm_name, specs, views, T, E, folds, cache=cache)

    assert len(cache) == 14, f"Expected 14 unique cached model evals, got {len(cache)}"

    ctrl_v2 = arms["control_v2"]
    ctrl_r1 = arms["control_h006_r1"]
    diag_pwe = arms["diag_add_mlp_pwe"]
    diag_rsf = arms["diag_swap_rsf_pseudo"]
    treat = arms["H007_r1_pwe_rsf"]

    repro_v2_err = abs(ctrl_v2["blend"]["cv_composite"] - CONTROL_V2_FULL_COMP_REF)
    repro_r1_err = abs(ctrl_r1["blend"]["cv_composite"] - CONTROL_H006_R1_FULL_COMP_REF)
    print(
        f"[repro check] control_v2={ctrl_v2['blend']['cv_composite']:.10f} (err={repro_v2_err:.2e}) | "
        f"control_h006_r1={ctrl_r1['blend']['cv_composite']:.10f} (err_vs_0.65015={repro_r1_err:.2e})"
    )
    assert repro_v2_err < 1e-6, f"control_v2 repro mismatch: {repro_v2_err}"
    assert repro_r1_err < 5e-5, f"control_h006_r1 repro mismatch: {repro_r1_err}"

    summary_arms: dict[str, dict] = {}
    for name, res in arms.items():
        b = res["blend"]
        delta_r1 = _paired_delta(res, ctrl_r1) if name != "control_h006_r1" else None
        delta_v2 = _paired_delta(res, ctrl_v2) if name != "control_v2" else None

        delta_str = ""
        if delta_r1 is not None:
            delta_str = (
                f" | vs_r1: dComp={delta_r1['delta_composite_mean']:+.5f}±{delta_r1['delta_composite_se']:.5f} "
                f"(t={delta_r1['delta_composite_t']:+.2f}, wins={delta_r1['fold_wins_15']}/15, "
                f"dReg={delta_r1['delta_reg_mean']:+.5f}, dD56={delta_r1['delta_day56_mean']:+.5f}, "
                f"dNL={delta_r1['delta_nolong_mean']:+.5f})"
            )
        print(
            f"[{name:20s}] p={res['n_features_label']:12s} | CV_reg={b['cv_reg_mean']:.5f}±{b['cv_reg_std']:.4f} | "
            f"CV_d56={b['cv_day56_mean']:.5f} | CV_no_qsecg={b['cv_no_qsecg_mean']:.5f} | "
            f"CV_nolong={b['cv_no_long_mean']:.5f} | Comp={b['cv_composite']:.5f} | "
            f"OOF={b['oof_reg_cindex']:.5f} ({res['elapsed_sec']}s, hits={res['cache_hits']}){delta_str}"
        )

        summary_arms[name] = {
            "views_used": res["views_used"],
            "n_features_by_view": res["n_features_by_view"],
            "cache_hits": res["cache_hits"],
            "elapsed_sec": res["elapsed_sec"],
            "blend": b,
            "models": res["models"],
            "paired_vs_control_h006_r1": delta_r1,
            "paired_vs_control_v2": delta_v2,
        }

    # 2x2 factorial ablation summary
    comp_r1 = ctrl_r1["blend"]["cv_composite"]
    comp_pwe = diag_pwe["blend"]["cv_composite"]
    comp_rsf = diag_rsf["blend"]["cv_composite"]
    comp_joint = treat["blend"]["cv_composite"]
    effect_add_mlp_pwe = float(comp_pwe - comp_r1)
    effect_swap_rsf_pseudo = float(comp_rsf - comp_r1)
    effect_joint_h007_r1 = float(comp_joint - comp_r1)
    interaction_synergy = float(effect_joint_h007_r1 - (effect_add_mlp_pwe + effect_swap_rsf_pseudo))
    beats_both_single_factor_arms = bool(comp_joint > max(comp_pwe, comp_rsf))

    factorial_2x2 = {
        "effect_add_mlp_pwe": effect_add_mlp_pwe,
        "effect_swap_rsf_pseudo": effect_swap_rsf_pseudo,
        "effect_joint_h007_r1": effect_joint_h007_r1,
        "interaction_synergy": interaction_synergy,
        "beats_both_single_factor_arms": beats_both_single_factor_arms,
    }
    print("\n=== 2x2 FACTORIAL ABLATION SUMMARY ===")
    print(
        f"  effect_add_mlp_pwe     = {effect_add_mlp_pwe:+.5f} (Comp={comp_pwe:.5f})\n"
        f"  effect_swap_rsf_pseudo = {effect_swap_rsf_pseudo:+.5f} (Comp={comp_rsf:.5f})\n"
        f"  effect_joint_h007_r1   = {effect_joint_h007_r1:+.5f} (Comp={comp_joint:.5f})\n"
        f"  interaction_synergy    = {interaction_synergy:+.5f}\n"
        f"  beats_both_single_arms = {beats_both_single_factor_arms}"
    )

    # Print individual metrics for all 9 unique active base models + 9x9 OOF rank correlation matrix
    base_keys = [
        ("cox_z",      "v3", "cond_no_hinge"),
        ("cox_rg",     "v3", "obs_rg"),
        ("pair_z",     "v3", "cond_no_hinge"),
        ("pair_rg",    "v3", "obs_rg"),
        ("mlp_pwe",    "v3", "obs_rg"),
        ("xgb_cox",    "v2", "native"),
        ("xgb_aft",    "v2", "native"),
        ("et_mart",    "v2", "cond_no_hinge"),
        ("rsf_pseudo", "v2", "cond_no_hinge"),
    ]
    base_labels = [f"{m}[{v}]" for m, v, _ in base_keys]
    print("\n=== 9 UNIQUE ACTIVE BASE MODELS (15-FOLD) ===")
    base_summary: dict[str, dict] = {}
    oof_rank_cols = []
    for (m, v, p), lbl in zip(base_keys, base_labels):
        r = cache[(m, v, p)]
        comp_m = 0.50 * r["cv_reg_mean"] + 0.30 * r["cv_day56_mean"] + 0.20 * r["cv_reg_mean"]
        print(
            f"  {lbl:16s} ({p:13s}): CV_reg={r['cv_reg_mean']:.5f}±{r['cv_reg_std']:.4f} | "
            f"CV_d56={r['cv_day56_mean']:.5f} | CV_no_qsecg={r['cv_reg_mean']:.5f} | "
            f"CV_nolong={r['cv_no_qsecg_mean']:.5f} | Comp={comp_m:.5f} | "
            f"OOF={r['oof_reg_cindex']:.5f} ({r['elapsed_sec']}s)"
        )
        base_summary[lbl] = {
            "model": m,
            "view": v,
            "prep": p,
            "cv_reg_mean": r["cv_reg_mean"],
            "cv_reg_std": r["cv_reg_std"],
            "cv_day56_mean": r["cv_day56_mean"],
            "cv_no_qsecg_mean": r["cv_reg_mean"],
            "cv_no_long_mean": r["cv_no_qsecg_mean"],
            "cv_composite": comp_m,
            "oof_reg_cindex": r["oof_reg_cindex"],
            "elapsed_sec": r["elapsed_sec"],
        }
        oof_rank_cols.append(rankdata(r["oof_reg"].mean(axis=0), method="average"))

    oof_mat = np.column_stack(oof_rank_cols)
    corr = np.corrcoef(oof_mat, rowvar=False)
    corr_dict = {
        base_labels[i]: {base_labels[j]: round(float(corr[i, j]), 4) for j in range(len(base_labels))}
        for i in range(len(base_labels))
    }
    print("\n=== 9x9 OOF RANK CORRELATION MATRIX ===")
    header_row = "                " + " ".join(f"{lbl[:10]:>10s}" for lbl in base_labels)
    print(header_row)
    for i, lbl in enumerate(base_labels):
        vals = " ".join(f"{corr[i, j]:10.4f}" for j in range(len(base_labels)))
        print(f"{lbl:16s}{vals}")

    # Save H007_r1_pwe_rsf submission CSV with within-STUDYTYPE rank normalization
    test_pred = rank_within_studytype(treat["test_raw"], te_df["STUDYTYPE"].to_numpy())
    assert np.isfinite(test_pred).all(), "Non-finite H007_r1_pwe_rsf test predictions"
    assert (test_pred >= 0.0).all() and (test_pred <= 1.0).all(), "H007_r1_pwe_rsf test predictions out of [0, 1]"
    sub_path = out_dir / "h007_r1_pwe_rsf_sub.csv"
    pd.DataFrame({"USUBJID": te_df["USUBJID"], "prediction": test_pred}).to_csv(sub_path, index=False)

    summary = {
        "spec_id": SPEC_ID,
        "hypothesis_id": "H007",
        "family_id": "deep_survival_and_rsf",
        "n_train": int(len(tr_df)),
        "cv_scheme": "5-fold x 3-repeat StratifiedKFold(PROGRESS, PROGRESSDAY quartile)",
        "control_v2_repro_err": repro_v2_err,
        "control_h006_r1_repro_err": repro_r1_err,
        "unique_model_evals": len(cache),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "arms": summary_arms,
        "factorial_2x2": factorial_2x2,
        "base_models_9": base_summary,
        "oof_rank_corr_9x9": corr_dict,
        "submission_path": str(sub_path),
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[saved] {metrics_path}")
    print(f"[saved] {sub_path} (rows={len(te_df)}, finite={np.isfinite(test_pred).all()})")
    return 0


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in ("verify", "smoke", "full"):
        print("Usage: python src/novartis/bench_h007_deep_survival_rsf.py [verify|smoke|full]")
        return 2
    root = Path(__file__).resolve().parents[2]
    data_dir = root / "data"
    mode = sys.argv[1]
    if mode == "verify":
        return cmd_verify(data_dir)
    if mode == "smoke":
        return cmd_smoke(data_dir)
    return cmd_full(data_dir, root)


if __name__ == "__main__":
    raise SystemExit(main())
