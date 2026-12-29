"""H006 Fixed-Budget A/B & Ablation Benchmark:
Observed-Only Zero-Center & RankGauss Preprocessors + CDISC Sentinel Cleaning + Features v3.

Modes:
  - verify : Schema parity, finiteness, preprocessor invariants, zero-leak/zero-transduction,
             and empty-subtable edge-case inference check.
  - smoke  : Repeat-0 (5-fold) fast smoke gate comparing control_v2 vs H006_treatment.
  - full   : Full 15-fold (5x3) A/B + ablation across 4 arms:
               1) control_v2
               2) diag_A_prep_only
               3) diag_B_v3_no_hinge
               4) H006_treatment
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

from novartis.cv import make_survival_folds
from novartis.features import build_features_v2, build_features_v3
from novartis.metrics import harrell_cindex, rank_within_studytype
from novartis.models import (
    ConditionalFoldPreprocessor,
    ExtraTreesMartingale,
    ObservedRankGaussPreprocessor,
    PairwiseCIndexRanker,
    PenalizedCoxPH,
    PenalizedCoxRG,
    XGBAFTModel,
    XGBCoxModel,
)
from novartis.train_baseline import evaluate_model_family, mask_cols_by_prefix

# Pre-edit exact repeat-0 control_v2 CV_composite reference for strict backward-compatibility check
CONTROL_V2_REP0_COMP_REF = 0.648308961221
CONTROL_V2_FULL_COMP_REF = 0.6486153976072776


def _specs_control_v2():
    return [
        ("cox_z",   lambda seed: PenalizedCoxPH(l2_alpha=1.0)),
        ("cox_rg",  lambda seed: PenalizedCoxRG(l2_alpha=1.0)),
        ("pair_z",  lambda seed: PairwiseCIndexRanker(l2_alpha=0.5, rank_gauss=False)),
        ("pair_rg", lambda seed: PairwiseCIndexRanker(l2_alpha=1.0, rank_gauss=True)),
        ("xgb_cox", lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft", lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        ("et_mart", lambda seed: ExtraTreesMartingale(seed=seed)),
    ]


def _specs_cond_no_hinge():
    return [
        ("cox_z",   lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
        ("cox_rg",  lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
        ("pair_z",  lambda seed: PairwiseCIndexRanker(l2_alpha=0.5, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
        ("pair_rg", lambda seed: PairwiseCIndexRanker(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
        ("xgb_cox", lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft", lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        ("et_mart", lambda seed: ExtraTreesMartingale(seed=seed, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
    ]


def _specs_h006_treatment():
    return [
        ("cox_z",   lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ConditionalFoldPreprocessor(add_hinges=True, hinge_scale=0.5))),
        ("cox_rg",  lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
        ("pair_z",  lambda seed: PairwiseCIndexRanker(l2_alpha=0.5, preprocessor=ConditionalFoldPreprocessor(add_hinges=True, hinge_scale=0.5))),
        ("pair_rg", lambda seed: PairwiseCIndexRanker(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
        ("xgb_cox", lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft", lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        ("et_mart", lambda seed: ExtraTreesMartingale(seed=seed, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
    ]


def _run_arm(
    arm_name: str,
    specs: list,
    X99: pd.DataFrame,
    X56: pd.DataFrame,
    X_nolong: pd.DataFrame,
    X_test: pd.DataFrame,
    T: np.ndarray,
    E: np.ndarray,
    folds: list[tuple[int, int, np.ndarray, np.ndarray]],
) -> dict:
    t0 = time.time()
    results = {}
    for name, fn in specs:
        res = evaluate_model_family(name, fn, X99, X56, X_nolong, X_test, T, E, folds)
        results[name] = res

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
        # ECG/QS are completely excluded from both v2 and v3 -> CV_no_qsecg == CV_reg identically
        b_fold_comp.append(0.50 * r_reg + 0.30 * r_d56 + 0.20 * r_reg)

    b_reg = float(np.mean(b_fold_reg))
    b_d56 = float(np.mean(b_fold_d56))
    b_nolong = float(np.mean(b_fold_nolong))
    b_no_qsecg = b_reg
    b_comp = 0.50 * b_reg + 0.30 * b_d56 + 0.20 * b_no_qsecg

    # Pooled OOF over the evaluated repeats
    used_reps = sorted({rep for rep, _, _, _ in folds})
    oof_reg_mean = blend_reg[used_reps].mean(axis=0)
    oof_d56_mean = blend_d56[used_reps].mean(axis=0)
    oof_nl_mean = blend_nolong[used_reps].mean(axis=0)

    b_oof = harrell_cindex(T, E, oof_reg_mean)
    b_oof_d56 = harrell_cindex(T, E, oof_d56_mean)
    b_oof_nl = harrell_cindex(T, E, oof_nl_mean)

    test_raw = np.mean([results[k]["test_rank"] for k in names], axis=0)
    elapsed = time.time() - t0

    return {
        "arm_name": arm_name,
        "n_features": int(X99.shape[1]),
        "elapsed_sec": round(elapsed, 2),
        "models": {
            k: {
                "name": k,
                "cv_reg_mean": res["cv_reg_mean"],
                "cv_reg_std": res["cv_reg_std"],
                "cv_day56_mean": res["cv_day56_mean"],
                "cv_no_long_mean": res["cv_no_qsecg_mean"],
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


def _paired_delta(arm: dict, ctrl: dict) -> dict:
    d_comp = arm["fold_comp"] - ctrl["fold_comp"]
    d_reg = arm["fold_reg"] - ctrl["fold_reg"]
    d_d56 = arm["fold_d56"] - ctrl["fold_d56"]
    d_nl = arm["fold_nolong"] - ctrl["fold_nolong"]
    n_f = len(d_comp)
    se = float(np.std(d_comp, ddof=1) / np.sqrt(n_f)) if n_f > 1 else 0.0
    return {
        "delta_composite_mean": float(np.mean(d_comp)),
        "delta_composite_se": se,
        "fold_wins_15": int(np.sum(d_comp > 0.0)),
        "fold_ties_15": int(np.sum(d_comp == 0.0)),
        "fold_losses_15": int(np.sum(d_comp < 0.0)),
        "delta_reg_mean": float(np.mean(d_reg)),
        "delta_day56_mean": float(np.mean(d_d56)),
        "delta_nolong_mean": float(np.mean(d_nl)),
    }


def cmd_verify(data_dir: Path) -> int:
    print("=== H006 VERIFY ===")
    tr_df = pd.read_csv(data_dir / "train.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    X99 = build_features_v3(data_dir, "train", max_day=99.0)
    X56 = build_features_v3(data_dir, "train", max_day=56.0)
    X_test = build_features_v3(data_dir, "test", max_day=99.0)

    # 1. Schema parity
    assert list(X99.columns) == list(X56.columns), "X99 vs X56 column mismatch"
    assert list(X99.columns) == list(X_test.columns), "X99 vs X_test column mismatch"
    cols = list(X99.columns)
    print(f"[PASS] Schema parity: X99={X99.shape}, X56={X56.shape}, X_test={X_test.shape}")

    # Verify excluded & required columns
    forbidden = [c for c in cols if c.startswith(("ecg_", "qs1_", "qs2_")) or c in ("ETHNIC", "AEACNRIB", "aeacnrib_code", "ecog_is_missing", "vs_is_missing")]
    assert not forbidden, f"Forbidden columns present: {forbidden}"
    required_v3 = [
        "ETHNIC_known", "ethnic_c1", "histgrad_known", "aeacnrib_mod", "aeacnrib_c1", "aeacnrib_c2",
        "relapsed_met", "relapsed_dfi_log", "relapse_within_2y", "relapse_gt_5y",
        "pmed_tfi_lt6m", "pmed_tfi_gt2y", "pmed_meta_prog", "pmed_bresp_pd", "pmed_lines_rate",
        "prior_has_any", "liver_pretreated", "luminal_bone_only",
        "ecog_ge1_last", "vs_shock_mean", "vs_wt_rate30",
    ]
    missing_req = [c for c in required_v3 if c not in cols]
    assert not missing_req, f"Missing required v3 columns: {missing_req}"

    # Verify no CDISC sentinels [97, 98, 99] remain in cleaned code columns
    for c in ("HISTGRAD", "STAGEINIT", "STAGEBSL", "RECSTATUS1", "RECSTATUS2", "RECSTATUS3",
              "pmed_set_max", "pmed_bresp_worst", "prad_set_max", "psur_residis_pos"):
        vals = X99[c].dropna().to_numpy()
        assert not np.isin(vals, [97.0, 98.0, 99.0]).any(), f"Sentinel 97/98/99 found in {c}"

    # Verify ecog_ge1_last preserves NaN when ecog_last is NaN
    ecog_na = X99["ecog_last"].isna()
    assert X99.loc[ecog_na, "ecog_ge1_last"].isna().all(), "ecog_ge1_last must be NaN when ecog_last is NaN"
    # Verify relapsed_dfi_log is NaN when relapsed_met == 0
    assert X99.loc[X99["relapsed_met"] < 0.5, "relapsed_dfi_log"].isna().all(), "relapsed_dfi_log must be NaN for non-relapsed"
    print("[PASS] Feature hygiene, sentinel cleaning, and NaN preservation checks")

    # 2. Zero non-finite (+inf / -inf) in raw matrices
    for nm, df in (("X99", X99), ("X56", X56), ("X_test", X_test)):
        arr = df.to_numpy(dtype=np.float64)
        assert not np.isinf(arr).any(), f"Infinite values found in {nm}"
    print("[PASS] Zero ±inf values in X99, X56, X_test")

    # 3. Preprocessor invariants & zero-leak / zero-transduction proof
    folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)
    _, _, tr_idx, va_idx = folds[0]
    X_tr = X99.to_numpy(dtype=np.float64)[tr_idx]
    X_va = X99.to_numpy(dtype=np.float64)[va_idx]

    # Check ConditionalFoldPreprocessor invariants (with hinges)
    cp = ConditionalFoldPreprocessor(add_hinges=True, hinge_scale=0.5)
    Z_tr = cp.fit_transform(X_tr)
    Z_va = cp.transform(X_va)
    assert np.isfinite(Z_tr).all() and np.isfinite(Z_va).all(), "Non-finite output from ConditionalFoldPreprocessor"
    # Verify missing entries map to exact 0.0 in both linear and hinge columns
    Xk_tr = X_tr[:, cp.keep_idx_]
    Xk_va = X_va[:, cp.keep_idx_]
    for k in range(len(cp.keep_idx_)):
        na_tr = np.isnan(Xk_tr[:, k])
        na_va = np.isnan(Xk_va[:, k])
        if na_tr.any():
            assert np.all(Z_tr[na_tr, k] == 0.0), f"Train missing not 0.0 at col {k}"
        if na_va.any():
            assert np.all(Z_va[na_va, k] == 0.0), f"Val missing not 0.0 at col {k}"
    n_lin = len(cp.keep_idx_)
    for hi, (k, _, _) in enumerate(cp.hinge_specs_):
        na_tr = np.isnan(Xk_tr[:, k])
        na_va = np.isnan(Xk_va[:, k])
        if na_tr.any():
            assert np.all(Z_tr[na_tr, n_lin + hi] == 0.0), f"Train hinge missing not 0.0 at hinge {hi}"
        if na_va.any():
            assert np.all(Z_va[na_va, n_lin + hi] == 0.0), f"Val hinge missing not 0.0 at hinge {hi}"
    print(f"[PASS] ConditionalFoldPreprocessor invariants (kept={n_lin}, hinges={len(cp.hinge_specs_)})")

    # Check ObservedRankGaussPreprocessor invariants
    rg = ObservedRankGaussPreprocessor()
    G_tr = rg.fit_transform(X_tr)
    G_va = rg.transform(X_va)
    assert np.isfinite(G_tr).all() and np.isfinite(G_va).all(), "Non-finite output from ObservedRankGaussPreprocessor"
    Xk_rg_tr = X_tr[:, rg.keep_idx_]
    Xk_rg_va = X_va[:, rg.keep_idx_]
    for k in range(len(rg.keep_idx_)):
        na_tr = np.isnan(Xk_rg_tr[:, k])
        na_va = np.isnan(Xk_rg_va[:, k])
        if na_tr.any():
            assert np.all(G_tr[na_tr, k] == 0.0), f"RG train missing not 0.0 at col {k}"
        if na_va.any():
            assert np.all(G_va[na_va, k] == 0.0), f"RG val missing not 0.0 at col {k}"
    print(f"[PASS] ObservedRankGaussPreprocessor invariants (kept={len(rg.keep_idx_)})")

    # Perturbation test (zero transduction / zero cross-row leakage) across preprocessors & all 7 H006 models
    X_va_pert = X_va.copy()
    rng = np.random.default_rng(123)
    X_va_pert[0, :] = rng.normal(loc=1e4, scale=1e3, size=X_va.shape[1])
    X_va_pert[0, ::3] = np.nan

    assert float(np.max(np.abs(cp.transform(X_va)[1:] - cp.transform(X_va_pert)[1:]))) == 0.0
    assert float(np.max(np.abs(rg.transform(X_va)[1:] - rg.transform(X_va_pert)[1:]))) == 0.0

    fitted_models = []
    for name, fn in _specs_h006_treatment():
        mdl = fn(seed=42)
        mdl.fit(X_tr, T[tr_idx], E[tr_idx])
        # Use single-threaded predict for ExtraTrees to eliminate 1-ULP thread reduction nondeterminism
        orig_n_jobs = None
        if hasattr(mdl, "mdl_") and hasattr(mdl.mdl_, "n_jobs"):
            orig_n_jobs = mdl.mdl_.n_jobs
            mdl.mdl_.n_jobs = 1
        p_orig = mdl.predict(X_va)
        p_pert = mdl.predict(X_va_pert)
        if orig_n_jobs is not None:
            mdl.mdl_.n_jobs = orig_n_jobs
        assert np.isfinite(p_orig).all() and np.isfinite(p_pert).all(), f"Non-finite pred in {name}"
        max_diff = float(np.max(np.abs(p_orig[1:] - p_pert[1:])))
        assert max_diff == 0.0, f"Transduction leak detected in {name}: max_diff={max_diff}"
        fitted_models.append((name, mdl))
    print("[PASS] Zero-leak / zero-transduction verified across preprocessors and all 7 H006 models (max_diff == 0.0)")

    # 4. Empty-subtable edge-case test (all subtables header-only empty CSVs)
    subtables = ("ECOG.csv", "VS.csv", "ECG.csv", "QS1.csv", "QS2.csv", "PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        shutil.copy(data_dir / "test.csv", tmp_path / "test.csv")
        sub_out = tmp_path / "test"
        sub_out.mkdir(parents=True, exist_ok=True)
        for st in subtables:
            header = (data_dir / "train" / st).read_text().splitlines()[0]
            (sub_out / st).write_text(header + "\n")

        X_empty = build_features_v3(tmp_path, "test", max_day=99.0)
        assert list(X_empty.columns) == cols, "Empty-subtable schema mismatch!"
        arr_empty = X_empty.to_numpy(dtype=np.float64)
        assert not np.isinf(arr_empty).any(), "Infinite values in empty-subtable features!"

        rank_preds = []
        for name, mdl in fitted_models:
            p = mdl.predict(arr_empty)
            assert np.isfinite(p).all(), f"Non-finite prediction on empty subtables for {name}"
            r = (pd.Series(p).rank(method="average").to_numpy() - 0.5) / len(p)
            rank_preds.append(r)
        blend_empty = np.mean(rank_preds, axis=0)
        final_empty = rank_within_studytype(blend_empty, te_df["STUDYTYPE"].to_numpy())
        assert np.isfinite(final_empty).all(), "Non-finite final empty-subtable predictions"
        assert (final_empty >= 0.0).all() and (final_empty <= 1.0).all(), "Empty-subtable predictions outside [0,1]"
    print("[PASS] Empty-subtable edge-case inference finite and within [0, 1]")
    print("VERIFY_PASS=True")
    return 0


def cmd_smoke(data_dir: Path) -> int:
    print("=== H006 SMOKE (rep == 0, 5-fold) ===")
    t0 = time.time()
    tr_df = pd.read_csv(data_dir / "train.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    X99_v2 = build_features_v2(data_dir, "train", max_day=99.0)
    X56_v2 = build_features_v2(data_dir, "train", max_day=56.0)
    Xnl_v2 = mask_cols_by_prefix(X99_v2, ("ecog_", "vs_"))
    Xte_v2 = build_features_v2(data_dir, "test", max_day=99.0).reindex(columns=X99_v2.columns)

    X99_v3 = build_features_v3(data_dir, "train", max_day=99.0)
    X56_v3 = build_features_v3(data_dir, "train", max_day=56.0)
    Xnl_v3 = mask_cols_by_prefix(X99_v3, ("ecog_", "vs_"))
    Xte_v3 = build_features_v3(data_dir, "test", max_day=99.0).reindex(columns=X99_v3.columns)

    all_folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)
    folds_rep0 = [f for f in all_folds if f[0] == 0]

    ctrl = _run_arm("control_v2", _specs_control_v2(), X99_v2, X56_v2, Xnl_v2, Xte_v2, T, E, folds_rep0)
    treat = _run_arm("H006_treatment", _specs_h006_treatment(), X99_v3, X56_v3, Xnl_v3, Xte_v3, T, E, folds_rep0)

    # Also measure ObservedRankGauss pair_rg on v2 directly for diagnostic clarity
    pair_rg_v2_obs = evaluate_model_family(
        "pair_rg_obs_v2",
        lambda seed: PairwiseCIndexRanker(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor()),
        X99_v2, X56_v2, Xnl_v2, Xte_v2, T, E, folds_rep0,
    )

    elapsed = time.time() - t0
    repro_err = abs(ctrl["blend"]["cv_composite"] - CONTROL_V2_REP0_COMP_REF)
    pair_rg_ctrl = ctrl["models"]["pair_rg"]["cv_reg_mean"]
    pair_rg_treat = treat["models"]["pair_rg"]["cv_reg_mean"]
    pair_rg_v2_gain = pair_rg_v2_obs["cv_reg_mean"] - pair_rg_ctrl
    pair_rg_treat_gain = pair_rg_treat - pair_rg_ctrl
    comp_delta = treat["blend"]["cv_composite"] - ctrl["blend"]["cv_composite"]

    print(
        f"[control_v2    ] CV_reg={ctrl['blend']['cv_reg_mean']:.5f} | "
        f"CV_d56={ctrl['blend']['cv_day56_mean']:.5f} | CV_nolong={ctrl['blend']['cv_no_long_mean']:.5f} | "
        f"Comp={ctrl['blend']['cv_composite']:.5f} (repro_err={repro_err:.2e})"
    )
    print(
        f"[H006_treatment] CV_reg={treat['blend']['cv_reg_mean']:.5f} | "
        f"CV_d56={treat['blend']['cv_day56_mean']:.5f} | CV_nolong={treat['blend']['cv_no_long_mean']:.5f} | "
        f"Comp={treat['blend']['cv_composite']:.5f} (delta={comp_delta:+.5f})"
    )
    print(
        f"[pair_rg 5-fold] ctrl={pair_rg_ctrl:.5f} | obs_rg_v2={pair_rg_v2_obs['cv_reg_mean']:.5f} "
        f"({pair_rg_v2_gain:+.5f}) | H006_treat={pair_rg_treat:.5f} ({pair_rg_treat_gain:+.5f})"
    )
    print(f"[smoke timing  ] elapsed={elapsed:.2f}s")

    cond_time = elapsed <= 30.0
    cond_finite = ctrl["all_finite"] and treat["all_finite"]
    cond_repro = repro_err < 1e-6
    cond_pair_rg = (pair_rg_v2_gain >= 0.0010) and (pair_rg_treat_gain >= 0.0010)
    cond_comp = comp_delta >= -0.0010
    smoke_pass = cond_time and cond_finite and cond_repro and cond_pair_rg and cond_comp

    print(
        f"[smoke checks  ] time={cond_time} finite={cond_finite} repro={cond_repro} "
        f"pair_rg_gain={cond_pair_rg} comp_ok={cond_comp}"
    )
    print(f"SMOKE_PASS={smoke_pass}")
    return 0 if smoke_pass else 1


def cmd_full(data_dir: Path, root: Path) -> int:
    print("=== H006 FULL 15-FOLD A/B & ABLATION BENCHMARK ===")
    t0 = time.time()
    out_dir = root / "outputs" / "h006_clinical_imputation"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_csv(data_dir / "train.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    X99_v2 = build_features_v2(data_dir, "train", max_day=99.0)
    X56_v2 = build_features_v2(data_dir, "train", max_day=56.0)
    Xnl_v2 = mask_cols_by_prefix(X99_v2, ("ecog_", "vs_"))
    Xte_v2 = build_features_v2(data_dir, "test", max_day=99.0).reindex(columns=X99_v2.columns)

    X99_v3 = build_features_v3(data_dir, "train", max_day=99.0)
    X56_v3 = build_features_v3(data_dir, "train", max_day=56.0)
    Xnl_v3 = mask_cols_by_prefix(X99_v3, ("ecog_", "vs_"))
    Xte_v3 = build_features_v3(data_dir, "test", max_day=99.0).reindex(columns=X99_v3.columns)

    print(f"[features] v2={X99_v2.shape}, v3={X99_v3.shape}")
    folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)

    arm_configs = [
        ("control_v2", _specs_control_v2(), X99_v2, X56_v2, Xnl_v2, Xte_v2),
        ("diag_A_prep_only", _specs_cond_no_hinge(), X99_v2, X56_v2, Xnl_v2, Xte_v2),
        ("diag_B_v3_no_hinge", _specs_cond_no_hinge(), X99_v3, X56_v3, Xnl_v3, Xte_v3),
        ("H006_treatment", _specs_h006_treatment(), X99_v3, X56_v3, Xnl_v3, Xte_v3),
    ]

    arms: dict[str, dict] = {}
    for name, specs, x99, x56, xnl, xte in arm_configs:
        res = _run_arm(name, specs, x99, x56, xnl, xte, T, E, folds)
        arms[name] = res

    ctrl = arms["control_v2"]
    repro_err = abs(ctrl["blend"]["cv_composite"] - CONTROL_V2_FULL_COMP_REF)
    print(f"[repro check] control_v2 CV_composite={ctrl['blend']['cv_composite']:.8f} vs ref={CONTROL_V2_FULL_COMP_REF:.8f} (err={repro_err:.2e})")
    assert repro_err < 1e-5, f"control_v2 failed to reproduce Champion v2 within 1e-5: err={repro_err}"

    summary_arms: dict[str, dict] = {}
    for name, res in arms.items():
        b = res["blend"]
        delta = _paired_delta(res, ctrl) if name != "control_v2" else None
        delta_str = ""
        if delta is not None:
            delta_str = (
                f" | dComp={delta['delta_composite_mean']:+.5f}±{delta['delta_composite_se']:.5f} "
                f"(wins={delta['fold_wins_15']}/15, dReg={delta['delta_reg_mean']:+.5f}, "
                f"dD56={delta['delta_day56_mean']:+.5f}, dNL={delta['delta_nolong_mean']:+.5f})"
            )
        print(
            f"[{name:18s}] p={res['n_features']:3d} | CV_reg={b['cv_reg_mean']:.5f}±{b['cv_reg_std']:.4f} | "
            f"CV_d56={b['cv_day56_mean']:.5f} | CV_no_qsecg={b['cv_no_qsecg_mean']:.5f} | "
            f"CV_nolong={b['cv_no_long_mean']:.5f} | Comp={b['cv_composite']:.5f} | "
            f"OOF={b['oof_reg_cindex']:.5f} ({res['elapsed_sec']}s){delta_str}"
        )
        for mname, mres in res["models"].items():
            cm = ctrl["models"][mname]["cv_reg_mean"]
            print(
                f"    - {mname:8s}: CV_reg={mres['cv_reg_mean']:.5f} ({mres['cv_reg_mean'] - cm:+.5f}) | "
                f"CV_d56={mres['cv_day56_mean']:.5f} | CV_nolong={mres['cv_no_long_mean']:.5f} | "
                f"OOF={mres['oof_reg_cindex']:.5f}"
            )

        summary_arms[name] = {
            "n_features": res["n_features"],
            "elapsed_sec": res["elapsed_sec"],
            "blend": b,
            "models": res["models"],
            "paired_vs_control_v2": delta,
        }

    # Save H006_treatment submission
    treat = arms["H006_treatment"]
    test_pred = rank_within_studytype(treat["test_raw"], te_df["STUDYTYPE"].to_numpy())
    assert np.isfinite(test_pred).all(), "Non-finite H006 test predictions"
    assert (test_pred >= 0.0).all() and (test_pred <= 1.0).all(), "H006 test predictions out of [0, 1]"
    sub_path = out_dir / "h006_sub.csv"
    pd.DataFrame({"USUBJID": te_df["USUBJID"], "prediction": test_pred}).to_csv(sub_path, index=False)

    summary = {
        "spec_id": "s20261229-h006-cond-prep-v3",
        "hypothesis_id": "H006",
        "n_train": int(len(tr_df)),
        "cv_scheme": "5-fold x 3-repeat StratifiedKFold(PROGRESS, PROGRESSDAY quartile)",
        "control_v2_repro_err": repro_err,
        "total_elapsed_sec": round(time.time() - t0, 2),
        "arms": summary_arms,
        "submission_path": str(sub_path),
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[saved] {metrics_path}")
    print(f"[saved] {sub_path} (rows={len(te_df)}, finite={np.isfinite(test_pred).all()})")
    return 0


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in ("verify", "smoke", "full"):
        print("Usage: python src/novartis/bench_h006_clinical_imputation.py [verify|smoke|full]")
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
