"""H009 2x2 Factorial Ablation & A/B Benchmark:
Sentinel-Cleaned Continuous Tree View (v3_tree, p=101) +
Right-Censored Pairwise C-Index Analytic Newton GBDT (PairwiseCIndexGBDT)
in a Symmetric 50:50 8-Model Rank Blend.

Spec ID: s20261231-h009-pairwise-gbdt

Arms:
  1) control_h006_r1        : 7-model Champion (linear/pairwise 4 -> v3 [p=112]; tree/bag 3 -> v2 [p=97])
  2) diag_v3_tree_only      : Factor A only, 7-model (linear/pairwise 4 -> v3; tree/bag 3 -> v3_tree [p=101])
  3) diag_add_pair_gbdt_v2  : Factor B only, 8-model (linear/pairwise 4 -> v3; tree/bag 4 -> v2 [p=97])
  4) candidate_h009         : Joint 50:50 8-model (linear/pairwise 4 -> v3; tree/bag 4 -> v3_tree [p=101])

Modes:
  --mode verify : Analytic gradient/Hessian finite-diff + MM upper bound check, v3_tree schema/sentinel/
                  empty-subtable parity checks, and PairwiseCIndexGBDT batch-invariance (zero-leak) check.
  --mode smoke  : Repeat-0 (5-fold) fast smoke gate comparing control_h006_r1 vs candidate_h009.
  --mode full   : Full 15-fold (5x3) 2x2 factorial A/B across all 4 arms + 8x8 Spearman correlation +
                  submission CSV (outputs/h009_pairwise_gbdt/h009_sub.csv).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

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
    ObservedRankGaussPreprocessor,
    PairwiseCIndexGBDT,
    PairwiseCIndexRanker,
    PenalizedCoxPH,
    XGBAFTModel,
    XGBCoxModel,
    censored_pairwise_cindex_grad_hess,
    censored_pairwise_cindex_loss,
    comparable_pairs_from_survival,
)
from novartis.train_baseline import evaluate_model_family, mask_cols_by_prefix

SPEC_ID = "s20261231-h009-pairwise-gbdt"
CONTROL_H006_R1_FULL_COMP_REF = 0.65015


def _specs_linear_v3():
    return [
        ("cox_z",   "v3", "cond_no_hinge", lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
        ("cox_rg",  "v3", "obs_rg",        lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
        ("pair_z",  "v3", "cond_no_hinge", lambda seed: PairwiseCIndexRanker(l2_alpha=0.5, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
        ("pair_rg", "v3", "obs_rg",        lambda seed: PairwiseCIndexRanker(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
    ]


def _specs_control_h006_r1():
    return _specs_linear_v3() + [
        ("xgb_cox", "v2", "native",        lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft", "v2", "native",        lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        ("et_mart", "v2", "cond_no_hinge", lambda seed: ExtraTreesMartingale(seed=seed, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
    ]


def _specs_diag_v3_tree_only():
    return _specs_linear_v3() + [
        ("xgb_cox", "v3_tree", "native",        lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft", "v3_tree", "native",        lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        ("et_mart", "v3_tree", "cond_no_hinge", lambda seed: ExtraTreesMartingale(seed=seed, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
    ]


def _specs_diag_add_pair_gbdt_v2():
    return _specs_linear_v3() + [
        ("xgb_cox",   "v2", "native",        lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft",   "v2", "native",        lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        ("pair_gbdt", "v2", "native",        lambda seed: PairwiseCIndexGBDT(seed=seed)),
        ("et_mart",   "v2", "cond_no_hinge", lambda seed: ExtraTreesMartingale(seed=seed, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
    ]


def _specs_candidate_h009():
    return _specs_linear_v3() + [
        ("xgb_cox",   "v3_tree", "native",        lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft",   "v3_tree", "native",        lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        ("pair_gbdt", "v3_tree", "native",        lambda seed: PairwiseCIndexGBDT(seed=seed)),
        ("et_mart",   "v3_tree", "cond_no_hinge", lambda seed: ExtraTreesMartingale(seed=seed, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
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

    X99_v3t = build_features_v3_tree(data_dir, "train", max_day=99.0)
    X56_v3t = build_features_v3_tree(data_dir, "train", max_day=56.0)
    Xnl_v3t = mask_cols_by_prefix(X99_v3t, ("ecog_", "vs_"))
    Xte_v3t = build_features_v3_tree(data_dir, "test", max_day=99.0).reindex(columns=X99_v3t.columns)

    return {
        "v2": (X99_v2, X56_v2, Xnl_v2, Xte_v2),
        "v3": (X99_v3, X56_v3, Xnl_v3, Xte_v3),
        "v3_tree": (X99_v3t, X56_v3t, Xnl_v3t, Xte_v3t),
    }


def _run_arm(
    arm_name: str,
    specs: list[tuple[str, str, str, object]],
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
    routing: dict[str, dict[str, str | int]] = {}
    n_cache_hits = 0

    for model_name, view_key, prep_tag, model_fn in specs:
        cache_key = (model_name, view_key, prep_tag)
        X99, X56, X_nolong, X_test = views[view_key]
        if cache_key in cache:
            res = cache[cache_key]
            n_cache_hits += 1
        else:
            res = evaluate_model_family(model_name, model_fn, X99, X56, X_nolong, X_test, T, E, folds)
            cache[cache_key] = res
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
        # ECG/QS are completely excluded from v2, v3, and v3_tree -> CV_no_qsecg == CV_reg identically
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
        "n_models": len(names),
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
    print(f"=== H009 VERIFY ({SPEC_ID}) ===")

    # 1. Analytic gradient/Hessian finite-difference & MM upper bound verification (n=120)
    rng = np.random.default_rng(2026)
    n_syn = 120
    T_syn = rng.uniform(100.0, 1000.0, size=n_syn)
    E_syn = rng.binomial(1, 0.55, size=n_syn)
    # Ensure earliest sample is an event so every sample participates in >= 1 comparable pair
    E_syn[int(np.argmin(T_syn))] = 1
    src, dst = comparable_pairs_from_survival(T_syn, E_syn)
    assert len(src) > 0, "Synthetic survival data has no comparable pairs"

    # (a) Finite-difference check at non-zero random eta
    eta_rand = rng.normal(0.0, 0.7, size=n_syn)
    grad_r, hess_r = censored_pairwise_cindex_grad_hess(eta_rand, src, dst, n_syn)
    assert abs(float(grad_r.sum())) < 1e-10, f"grad.sum() != 0: {grad_r.sum()}"

    eps = 1e-6
    num_grad = np.zeros(n_syn, dtype=np.float64)
    for k in range(n_syn):
        e_k = np.zeros(n_syn, dtype=np.float64)
        e_k[k] = eps
        lp = censored_pairwise_cindex_loss(eta_rand + e_k, src, dst, n_syn)
        lm = censored_pairwise_cindex_loss(eta_rand - e_k, src, dst, n_syn)
        num_grad[k] = (lp - lm) / (2.0 * eps)
    max_abs_grad_err = float(np.max(np.abs(grad_r - num_grad)))
    assert max_abs_grad_err < 1e-7, f"Finite-diff gradient error too large: {max_abs_grad_err}"

    # (b) Exact Hessian mean == 1.0 at eta = 0 and global MM upper bound for 20 random perturbations
    eta_zero = np.zeros(n_syn, dtype=np.float64)
    grad_0, hess_0 = censored_pairwise_cindex_grad_hess(eta_zero, src, dst, n_syn)
    assert abs(float(grad_0.sum())) < 1e-10, f"grad_0.sum() != 0: {grad_0.sum()}"
    hess0_mean_err = abs(float(hess_0.mean()) - 1.0)
    assert hess0_mean_err < 1e-9, f"At eta=0, hess.mean()={hess_0.mean()} (err={hess0_mean_err})"

    L0 = censored_pairwise_cindex_loss(eta_zero, src, dst, n_syn)
    max_mm_slack_zero = -np.inf
    for _ in range(20):
        delta = rng.normal(0.0, 0.8, size=n_syn)
        lhs = censored_pairwise_cindex_loss(eta_zero + delta, src, dst, n_syn)
        rhs = L0 + float(np.dot(grad_0, delta)) + 0.5 * float(np.dot(delta * delta, hess_0))
        diff_mm = lhs - rhs
        max_mm_slack_zero = max(max_mm_slack_zero, diff_mm)
        assert lhs <= rhs + 1e-10, f"MM upper bound violated at eta=0: lhs={lhs} > rhs={rhs}"

    # Also verify MM upper bound at non-zero eta_rand for 20 GBDT-step perturbations & exact Loewner bound
    Lr = censored_pairwise_cindex_loss(eta_rand, src, dst, n_syn)
    alpha_syn = float(n_syn) / float(len(src))
    p_r = 1.0 / (1.0 + np.exp(np.clip(eta_rand[src] - eta_rand[dst], -30.0, 30.0)))
    curv_r = alpha_syn * p_r * (1.0 - p_r)
    max_mm_slack_rand = -np.inf
    for _ in range(20):
        delta = rng.normal(0.0, 0.15, size=n_syn)
        # Exact Loewner bound: delta^T H(eta) delta <= delta^T diag(h) delta
        quad_exact = float(np.sum(curv_r * (delta[src] - delta[dst]) ** 2))
        quad_diag = float(np.dot(delta * delta, hess_r))
        assert quad_exact <= quad_diag + 1e-12, f"Loewner Hessian bound violated: {quad_exact} > {quad_diag}"
        lhs = censored_pairwise_cindex_loss(eta_rand + delta, src, dst, n_syn)
        rhs = Lr + float(np.dot(grad_r, delta)) + 0.5 * quad_diag
        max_mm_slack_rand = max(max_mm_slack_rand, lhs - rhs)
        assert lhs <= rhs + 1e-10, f"MM upper bound violated at eta_rand: lhs={lhs} > rhs={rhs}"

    print(
        f"[PASS] Analytic grad/hess verified (n={n_syn}, |P|={len(src)}): "
        f"max_abs_grad_err={max_abs_grad_err:.2e}, |grad.sum|={abs(float(grad_r.sum())):.2e}, "
        f"|hess0.mean-1|={hess0_mean_err:.2e}, max(L-UB)_0={max_mm_slack_zero:.2e}, "
        f"max(L-UB)_rand={max_mm_slack_rand:.2e}"
    )

    # 2. build_features_v3_tree schema, sentinel cleaning, ECG/QS exclusion, and empty-subtable resilience
    tr_df = pd.read_csv(data_dir / "train.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    X99_v3t = build_features_v3_tree(data_dir, "train", max_day=99.0)
    X56_v3t = build_features_v3_tree(data_dir, "train", max_day=56.0)
    Xte_v3t = build_features_v3_tree(data_dir, "test", max_day=99.0)

    assert X99_v3t.shape[1] == 101, f"Expected v3_tree p=101, got {X99_v3t.shape[1]}"
    assert list(X99_v3t.columns) == list(X56_v3t.columns), "v3_tree X99 vs X56 column mismatch"
    assert list(X99_v3t.columns) == list(Xte_v3t.columns), "v3_tree X99 vs X_test column mismatch"
    assert all(dt == np.float32 for dt in X99_v3t.dtypes), "v3_tree must be float32"

    qsecg_cols = [c for c in X99_v3t.columns if c.startswith(("ecg_", "qs1_", "qs2_"))]
    assert len(qsecg_cols) == 0, f"Unexpected ECG/QS columns in v3_tree: {qsecg_cols}"
    assert X99_v3t.equals(mask_cols_by_prefix(X99_v3t, ("ecg_", "qs1_", "qs2_"))), "ECG/QS mask altered v3_tree"

    required_new = ("relapsed_dfi_log", "pmed_lines_rate", "vs_shock_mean", "vs_wt_rate30")
    for col in required_new:
        assert col in X99_v3t.columns, f"Missing required v3_tree column: {col}"
    # Verify raw ETHNIC & AEACNRIB retained (cleaned)
    assert "ETHNIC" in X99_v3t.columns and "AEACNRIB" in X99_v3t.columns, "ETHNIC/AEACNRIB must be retained in v3_tree"

    # Zero sentinels >= 97 in cleaned code columns
    sentinel_check_cols = (
        "HISTGRAD", "ETHNIC", "MENOSTAT", "AGEGROUP", "STAGEINIT", "STAGEBSL",
        "META", "LOC", "RECSTATUS1", "RECSTATUS2", "RECSTATUS3", "AEACNRIB",
        "pmed_bresp_worst", "pmed_set_max", "prad_set_max", "psur_residis_pos",
    )
    for col in sentinel_check_cols:
        if col in X99_v3t.columns:
            vals_tr = X99_v3t[col].dropna().to_numpy()
            vals_te = Xte_v3t[col].dropna().to_numpy()
            assert not (vals_tr >= 97.0).any(), f"Sentinel >= 97 found in train v3_tree[{col}]"
            assert not (vals_te >= 97.0).any(), f"Sentinel >= 97 found in test v3_tree[{col}]"

    for nm, df in (("X99_v3t", X99_v3t), ("X56_v3t", X56_v3t), ("Xte_v3t", Xte_v3t)):
        assert not np.isinf(df.to_numpy(dtype=np.float64)).any(), f"Infinite value in {nm}"

    print(
        f"[PASS] build_features_v3_tree verified: train={X99_v3t.shape}, test={Xte_v3t.shape}, "
        f"ecg/qs cols=0, zero sentinels >= 97 across {len(sentinel_check_cols)} code cols"
    )

    # 3. Fold-0 PairwiseCIndexGBDT batch-invariance (zero-leak) & empty-subtable resilience
    folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)
    _, _, tr_idx, va_idx = folds[0]
    X_tr = X99_v3t.to_numpy(dtype=np.float64)[tr_idx]
    X_va = X99_v3t.to_numpy(dtype=np.float64)[va_idx]

    mdl = PairwiseCIndexGBDT(seed=42)
    mdl.fit(X_tr, T[tr_idx], E[tr_idx])

    p_full = mdl.predict(X_va)
    p_sub10 = mdl.predict(X_va[:10])
    p_single = np.array([mdl.predict(X_va[i : i + 1])[0] for i in range(10)], dtype=np.float64)
    assert np.isfinite(p_full).all() and np.isfinite(p_sub10).all(), "Non-finite PairwiseCIndexGBDT predictions"
    max_diff_10 = float(np.max(np.abs(p_full[:10] - p_sub10)))
    max_diff_1 = float(np.max(np.abs(p_full[:10] - p_single)))
    assert max_diff_10 < 1e-12, f"Batch-leak detected (10-row vs full): max_abs_diff={max_diff_10}"
    assert max_diff_1 < 1e-12, f"Single-row leak detected: max_abs_diff={max_diff_1}"
    fold0_c = harrell_cindex(T[va_idx], E[va_idx], p_full)
    print(
        f"[PASS] PairwiseCIndexGBDT Fold-0 verified: cindex={fold0_c:.5f}, "
        f"max_diff(10 vs full)={max_diff_10:.2e}, max_diff(1 vs full)={max_diff_1:.2e}"
    )

    # Empty subtables resilience test
    subtables = ("ECOG.csv", "VS.csv", "ECG.csv", "QS1.csv", "QS2.csv", "PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv")
    cols_v3t = list(X99_v3t.columns)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        shutil.copy(data_dir / "test.csv", tmp_path / "test.csv")
        sub_out = tmp_path / "test"
        sub_out.mkdir(parents=True, exist_ok=True)
        for st in subtables:
            header = (data_dir / "train" / st).read_text().splitlines()[0]
            (sub_out / st).write_text(header + "\n")

        X_empty = build_features_v3_tree(tmp_path, "test", max_day=99.0).reindex(columns=cols_v3t)
        assert list(X_empty.columns) == cols_v3t, "Empty-subtable v3_tree schema mismatch"
        assert not np.isinf(X_empty.to_numpy(dtype=np.float64)).any(), "Infinite values in empty-subtable v3_tree"
        p_empty = mdl.predict(X_empty.to_numpy(dtype=np.float64))
        assert np.isfinite(p_empty).all(), "Non-finite PairwiseCIndexGBDT pred on empty subtables"
        r_empty = rank_within_studytype(p_empty, te_df["STUDYTYPE"].to_numpy())
        assert np.isfinite(r_empty).all() and (r_empty >= 0.0).all() and (r_empty <= 1.0).all()
    print("[PASS] Empty-subtable resilience verified for v3_tree + PairwiseCIndexGBDT (finite, in [0, 1])")
    print("VERIFY_PASS")
    return 0


def cmd_smoke(data_dir: Path) -> int:
    print(f"=== H009 SMOKE (Repeat-0, 5-fold, {SPEC_ID}) ===")
    t0 = time.time()
    tr_df = pd.read_csv(data_dir / "train.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    views = _build_views(data_dir)
    all_folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)
    folds_rep0 = [f for f in all_folds if f[0] == 0]

    cache: dict[tuple[str, str, str], dict] = {}
    ctrl = _run_arm("control_h006_r1", _specs_control_h006_r1(), views, T, E, folds_rep0, cache=cache)
    cand = _run_arm("candidate_h009", _specs_candidate_h009(), views, T, E, folds_rep0, cache=cache)

    elapsed = time.time() - t0
    pair_gbdt_m = cand["models"]["pair_gbdt"]
    pair_gbdt_comp = float(pair_gbdt_m["cv_composite"])

    oof_pair_gbdt = cache[("pair_gbdt", "v3_tree", "native")]["oof_reg"][0]
    oof_pair_rg = cache[("pair_rg", "v3", "obs_rg")]["oof_reg"][0]
    spearman_corr = float(spearmanr(oof_pair_gbdt, oof_pair_rg).statistic)

    d_comp_5f = float(cand["blend"]["cv_composite"] - ctrl["blend"]["cv_composite"])

    for arm in (ctrl, cand):
        b = arm["blend"]
        print(
            f"[{arm['arm_name']:16s}] CV_reg={b['cv_reg_mean']:.5f} | CV_d56={b['cv_day56_mean']:.5f} | "
            f"CV_no_qsecg={b['cv_no_qsecg_mean']:.5f} | CV_nolong={b['cv_no_long_mean']:.5f} | "
            f"Comp={b['cv_composite']:.5f} | OOF={b['oof_reg_cindex']:.5f}"
        )

    print(
        f"[pair_gbdt v3_tree  ] CV_reg={pair_gbdt_m['cv_reg_mean']:.5f} | "
        f"CV_d56={pair_gbdt_m['cv_day56_mean']:.5f} | CV_no_qsecg={pair_gbdt_m['cv_no_qsecg_mean']:.5f} | "
        f"CV_nolong={pair_gbdt_m['cv_no_long_mean']:.5f} | Comp={pair_gbdt_comp:.5f} | "
        f"OOF={pair_gbdt_m['oof_reg_cindex']:.5f} ({pair_gbdt_m['elapsed_sec']}s)"
    )
    for mname in ("xgb_cox", "xgb_aft", "et_mart"):
        m_c = ctrl["models"][mname]
        m_n = cand["models"][mname]
        print(
            f"    [tree delta {mname:7s}] v2 Comp={m_c['cv_composite']:.5f} -> "
            f"v3_tree Comp={m_n['cv_composite']:.5f} ({m_n['cv_composite'] - m_c['cv_composite']:+.5f})"
        )
    print(
        f"[smoke summary      ] spearman(pair_gbdt[v3_tree], pair_rg[v3])={spearman_corr:.4f} | "
        f"dComp_5f={d_comp_5f:+.5f} | elapsed={elapsed:.2f}s (unique_models={len(cache)})"
    )

    cond_gbdt_comp = pair_gbdt_comp >= 0.6380
    cond_corr = spearman_corr < 0.92
    cond_blend = cand["blend"]["cv_composite"] >= (ctrl["blend"]["cv_composite"] - 0.00020)
    cond_finite = bool(ctrl["all_finite"] and cand["all_finite"])
    smoke_pass = cond_gbdt_comp and cond_corr and cond_blend and cond_finite

    print(
        f"[smoke checks       ] pair_gbdt>=0.6380:{cond_gbdt_comp}({pair_gbdt_comp:.5f}) | "
        f"spearman<0.92:{cond_corr}({spearman_corr:.4f}) | "
        f"cand>=ctrl-0.00020:{cond_blend}({d_comp_5f:+.5f}) | finite:{cond_finite}"
    )
    if smoke_pass:
        print("SMOKE_PASS")
    else:
        print("SMOKE_FAIL")
    return 0 if smoke_pass else 1


def cmd_full(data_dir: Path, root: Path) -> int:
    print(f"=== H009 FULL 15-FOLD 2x2 FACTORIAL BENCHMARK ({SPEC_ID}) ===")
    t0 = time.time()
    out_dir = root / "outputs" / "h009_pairwise_gbdt"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_csv(data_dir / "train.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    views = _build_views(data_dir)
    print(
        f"[features] v2={views['v2'][0].shape}, v3={views['v3'][0].shape}, "
        f"v3_tree={views['v3_tree'][0].shape}"
    )
    folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)

    arm_configs = [
        ("control_h006_r1",       _specs_control_h006_r1()),
        ("diag_v3_tree_only",     _specs_diag_v3_tree_only()),
        ("diag_add_pair_gbdt_v2", _specs_diag_add_pair_gbdt_v2()),
        ("candidate_h009",        _specs_candidate_h009()),
    ]

    cache: dict[tuple[str, str, str], dict] = {}
    arms: dict[str, dict] = {}
    for arm_name, specs in arm_configs:
        arms[arm_name] = _run_arm(arm_name, specs, views, T, E, folds, cache=cache)

    ctrl = arms["control_h006_r1"]
    diag_a = arms["diag_v3_tree_only"]
    diag_b = arms["diag_add_pair_gbdt_v2"]
    cand = arms["candidate_h009"]

    repro_err = abs(ctrl["blend"]["cv_composite"] - CONTROL_H006_R1_FULL_COMP_REF)
    print(
        f"[repro check] control_h006_r1 CV_composite={ctrl['blend']['cv_composite']:.6f} "
        f"(ref≈{CONTROL_H006_R1_FULL_COMP_REF:.5f}, diff={repro_err:.2e})"
    )

    summary_arms: dict[str, dict] = {}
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
            f"[{name:22s}] ({res['n_models']}m, {res['n_features_label']:18s}) "
            f"CV_reg={b['cv_reg_mean']:.5f}±{b['cv_reg_std']:.4f} | "
            f"CV_d56={b['cv_day56_mean']:.5f} | CV_no_qsecg={b['cv_no_qsecg_mean']:.5f} | "
            f"CV_nolong={b['cv_no_long_mean']:.5f} | Comp={b['cv_composite']:.5f} | "
            f"OOF={b['oof_reg_cindex']:.5f} ({res['elapsed_sec']}s, hits={res['cache_hits']}){delta_str}"
        )
        summary_arms[name] = {
            "n_models": res["n_models"],
            "views_used": res["views_used"],
            "n_features_by_view": res["n_features_by_view"],
            "cache_hits": res["cache_hits"],
            "elapsed_sec": res["elapsed_sec"],
            "blend": b,
            "models": res["models"],
            "paired_vs_control_h006_r1": delta,
        }

    # 2x2 factorial summary
    comp_ctrl = ctrl["blend"]["cv_composite"]
    comp_a = diag_a["blend"]["cv_composite"]
    comp_b = diag_b["blend"]["cv_composite"]
    comp_cand = cand["blend"]["cv_composite"]
    factorial_2x2 = {
        "effect_v3_tree_only": float(comp_a - comp_ctrl),
        "effect_add_pair_gbdt_v2": float(comp_b - comp_ctrl),
        "effect_joint_candidate_h009": float(comp_cand - comp_ctrl),
        "interaction_synergy": float((comp_cand - comp_ctrl) - ((comp_a - comp_ctrl) + (comp_b - comp_ctrl))),
    }
    print("\n=== 2x2 FACTORIAL ABLATION SUMMARY ===")
    for k, v in factorial_2x2.items():
        print(f"  {k:30s} = {v:+.5f}")

    # All 12 unique cached models breakdown
    print("\n=== UNIQUE BASE MODELS (15-FOLD) ===")
    unique_models_summary: dict[str, dict] = {}
    for (m, v, p), r in cache.items():
        lbl = f"{m}[{v}]"
        comp_m = 0.50 * r["cv_reg_mean"] + 0.30 * r["cv_day56_mean"] + 0.20 * r["cv_reg_mean"]
        print(
            f"  {lbl:20s} ({p:13s}): CV_reg={r['cv_reg_mean']:.5f}±{r['cv_reg_std']:.4f} | "
            f"CV_d56={r['cv_day56_mean']:.5f} | CV_no_qsecg={r['cv_reg_mean']:.5f} | "
            f"CV_nolong={r['cv_no_qsecg_mean']:.5f} | Comp={comp_m:.5f} | "
            f"OOF={r['oof_reg_cindex']:.5f} ({r['elapsed_sec']}s)"
        )
        unique_models_summary[lbl] = {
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

    # 8x8 OOF Spearman correlation matrix across candidate_h009 models
    cand_specs = _specs_candidate_h009()
    cand_labels = [f"{m}[{v}]" for m, v, _, _ in cand_specs]
    cand_oofs = [cache[(m, v, p)]["oof_reg"].mean(axis=0) for m, v, p, _ in cand_specs]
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
    print("\n=== 8x8 OOF SPEARMAN CORRELATION MATRIX (candidate_h009) ===")
    print("                    " + " ".join(f"{lbl[:11]:>11s}" for lbl in cand_labels))
    for i, lbl in enumerate(cand_labels):
        vals = " ".join(f"{corr_mat[i, j]:11.4f}" for j in range(n_c))
        print(f"{lbl:20s}{vals}")

    # Generate test submission CSV with independent within-STUDYTYPE [0, 1] rank normalization
    test_pred = rank_within_studytype(cand["test_raw"], te_df["STUDYTYPE"].to_numpy())
    assert np.isfinite(test_pred).all(), "Non-finite candidate_h009 test predictions"
    assert (test_pred >= 0.0).all() and (test_pred <= 1.0).all(), "candidate_h009 test predictions out of [0, 1]"
    sub_path = out_dir / "h009_sub.csv"
    pd.DataFrame({"USUBJID": te_df["USUBJID"], "prediction": test_pred}).to_csv(sub_path, index=False)

    summary = {
        "spec_id": SPEC_ID,
        "hypothesis_id": "H009",
        "family_id": "pairwise_concordance_gbdt",
        "n_train": int(len(tr_df)),
        "cv_scheme": "5-fold x 3-repeat StratifiedKFold(PROGRESS, PROGRESSDAY quartile)",
        "control_h006_r1_repro_diff": repro_err,
        "unique_model_evals": len(cache),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "arms": summary_arms,
        "factorial_2x2": factorial_2x2,
        "unique_models": unique_models_summary,
        "oof_spearman_corr_8x8": corr_dict,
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
    parser = argparse.ArgumentParser(description="H009 Pairwise C-Index GBDT + v3_tree Benchmark")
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
