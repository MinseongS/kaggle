"""H006 Refine-1 Fixed-Budget 2x2 Factorial A/B Benchmark:
No-Hinge Observed-Only Conditional Preprocessing + Dual-Representation Split Routing
(Linear/Pairwise -> v3_clean [p=112], Tree/Bagging -> v2 [p=97]).

Spec ID: s20261229-h006-r1-split-route

Modes:
  - verify : Schema parity & index alignment (v2 p=97, v3 p=112), luminal_bone_only removal,
             zero ECG/QS bit-exact invariance, no-hinge preprocessor invariants, zero-leak /
             zero-transduction across all 7 routed models, and empty-subtable edge-case check.
  - smoke  : Repeat-0 (5-fold) fast smoke gate comparing control_v2 vs H006_r1_split_route.
  - full   : Full 15-fold (5x3) 2x2 factorial A/B across 4 arms with model memoization:
               1) control_v2           (all v2, Champion v2 baseline)
               2) diag_A_v2_cond_prep  (all v2 + no-hinge conditional preprocessing)
               3) diag_B_v3_clean_all  (all v3 [p=112] + no-hinge conditional preprocessing)
               4) H006_r1_split_route  (linear/pairwise -> v3 [p=112], tree/bagging -> v2 [p=97])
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

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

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

# Exact Champion v2 CV_composite references for strict backward-compatibility check
CONTROL_V2_REP0_COMP_REF = 0.648308961221
CONTROL_V2_FULL_COMP_REF = 0.6486153976072776
SPEC_ID = "s20261229-h006-r1-split-route"


def _specs_control_v2():
    return [
        ("cox_z",   "v2", "default", lambda seed: PenalizedCoxPH(l2_alpha=1.0)),
        ("cox_rg",  "v2", "default", lambda seed: PenalizedCoxRG(l2_alpha=1.0)),
        ("pair_z",  "v2", "default", lambda seed: PairwiseCIndexRanker(l2_alpha=0.5, rank_gauss=False)),
        ("pair_rg", "v2", "default", lambda seed: PairwiseCIndexRanker(l2_alpha=1.0, rank_gauss=True)),
        ("xgb_cox", "v2", "native",  lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft", "v2", "native",  lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        ("et_mart", "v2", "default", lambda seed: ExtraTreesMartingale(seed=seed)),
    ]


def _specs_cond_no_hinge(view_key: str):
    return [
        ("cox_z",   view_key, "cond_no_hinge", lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
        ("cox_rg",  view_key, "obs_rg",        lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
        ("pair_z",  view_key, "cond_no_hinge", lambda seed: PairwiseCIndexRanker(l2_alpha=0.5, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
        ("pair_rg", view_key, "obs_rg",        lambda seed: PairwiseCIndexRanker(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
        ("xgb_cox", view_key, "native",        lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft", view_key, "native",        lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        ("et_mart", view_key, "cond_no_hinge", lambda seed: ExtraTreesMartingale(seed=seed, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
    ]


def _specs_h006_r1_split_route():
    return [
        # Linear & pairwise rankers routed to v3_clean (p=112)
        ("cox_z",   "v3", "cond_no_hinge", lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
        ("cox_rg",  "v3", "obs_rg",        lambda seed: PenalizedCoxPH(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
        ("pair_z",  "v3", "cond_no_hinge", lambda seed: PairwiseCIndexRanker(l2_alpha=0.5, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
        ("pair_rg", "v3", "obs_rg",        lambda seed: PairwiseCIndexRanker(l2_alpha=1.0, preprocessor=ObservedRankGaussPreprocessor())),
        # Tree & bagging models routed to v2 (p=97)
        ("xgb_cox", "v2", "native",        lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft", "v2", "native",        lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        ("et_mart", "v2", "cond_no_hinge", lambda seed: ExtraTreesMartingale(seed=seed, preprocessor=ConditionalFoldPreprocessor(add_hinges=False))),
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

    test_raw = np.mean([results[k]["test_rank"] for k in names], axis=0)
    elapsed = time.time() - t0

    used_views = sorted({v for _, v, _, _ in specs})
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
    print(f"=== H006-R1 VERIFY ({SPEC_ID}) ===")
    tr_df = pd.read_csv(data_dir / "train.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    X99_v2 = build_features_v2(data_dir, "train", max_day=99.0)
    X56_v2 = build_features_v2(data_dir, "train", max_day=56.0)
    Xte_v2 = build_features_v2(data_dir, "test", max_day=99.0)

    X99_v3 = build_features_v3(data_dir, "train", max_day=99.0)
    X56_v3 = build_features_v3(data_dir, "train", max_day=56.0)
    Xte_v3 = build_features_v3(data_dir, "test", max_day=99.0)

    # 1. Schema parity & row index alignment across v2 (p=97) and v3 (p=112)
    assert X99_v2.shape[1] == 97, f"Expected v2 p=97, got {X99_v2.shape[1]}"
    assert X99_v3.shape[1] == 112, f"Expected v3 p=112, got {X99_v3.shape[1]}"
    assert list(X99_v2.columns) == list(X56_v2.columns), "v2 X99 vs X56 column mismatch"
    assert list(X99_v2.columns) == list(Xte_v2.columns), "v2 X99 vs X_test column mismatch"
    assert list(X99_v3.columns) == list(X56_v3.columns), "v3 X99 vs X56 column mismatch"
    assert list(X99_v3.columns) == list(Xte_v3.columns), "v3 X99 vs X_test column mismatch"
    assert X99_v2.index.equals(X99_v3.index), "Train index mismatch between v2 and v3"
    assert X56_v2.index.equals(X56_v3.index), "Day56 index mismatch between v2 and v3"
    assert Xte_v2.index.equals(Xte_v3.index), "Test index mismatch between v2 and v3"
    cols_v2 = list(X99_v2.columns)
    cols_v3 = list(X99_v3.columns)
    print(f"[PASS] Schema parity & index alignment: v2={X99_v2.shape}, v3={X99_v3.shape}, test_v2={Xte_v2.shape}, test_v3={Xte_v3.shape}")

    # 2. Verify forbidden & required columns + bit-exact ECG/QS exclusion on both v2 and v3
    for tag, df in (("v2", X99_v2), ("v3", X99_v3)):
        qsecg_cols = [c for c in df.columns if c.startswith(("ecg_", "qs1_", "qs2_"))]
        assert len(qsecg_cols) == 0, f"Unexpected ECG/QS columns in {tag}: {qsecg_cols}"
        masked = mask_cols_by_prefix(df, ("ecg_", "qs1_", "qs2_"))
        assert df.equals(masked), f"mask_cols_by_prefix(('ecg_','qs1_','qs2_')) modified {tag}!"

    forbidden_v3 = [
        c for c in cols_v3
        if c.startswith(("ecg_", "qs1_", "qs2_"))
        or c in (
            "ETHNIC",
            "AEACNRIB",
            "aeacnrib_code",
            "ecog_is_missing",
            "vs_is_missing",
            "luminal_bone_only",
        )
    ]
    assert not forbidden_v3, f"Forbidden columns present in v3: {forbidden_v3}"
    required_v3 = [
        "ETHNIC_known", "ethnic_c1", "histgrad_known", "aeacnrib_mod", "aeacnrib_c1", "aeacnrib_c2",
        "relapsed_met", "relapsed_dfi_log", "relapse_within_2y", "relapse_gt_5y",
        "pmed_tfi_lt6m", "pmed_tfi_gt2y", "pmed_meta_prog", "pmed_bresp_pd", "pmed_lines_rate",
        "prior_has_any", "liver_pretreated",
        "ecog_ge1_last", "vs_shock_mean", "vs_wt_rate30",
    ]
    missing_req = [c for c in required_v3 if c not in cols_v3]
    assert not missing_req, f"Missing required v3 columns: {missing_req}"

    # Verify no CDISC sentinels [97, 98, 99] remain in cleaned v3 code columns
    for c in ("HISTGRAD", "STAGEINIT", "STAGEBSL", "RECSTATUS1", "RECSTATUS2", "RECSTATUS3",
              "pmed_set_max", "pmed_bresp_worst", "prad_set_max", "psur_residis_pos"):
        vals = X99_v3[c].dropna().to_numpy()
        assert not np.isin(vals, [97.0, 98.0, 99.0]).any(), f"Sentinel 97/98/99 found in v3 {c}"

    ecog_na = X99_v3["ecog_last"].isna()
    assert X99_v3.loc[ecog_na, "ecog_ge1_last"].isna().all(), "ecog_ge1_last must be NaN when ecog_last is NaN"
    assert X99_v3.loc[X99_v3["relapsed_met"] < 0.5, "relapsed_dfi_log"].isna().all(), "relapsed_dfi_log must be NaN for non-relapsed"
    print("[PASS] Feature hygiene: luminal_bone_only removed, ECG/QS bit-exact invariance on v2 & v3, CDISC sentinels cleaned")

    # Zero ±inf in all matrices
    for nm, df in (("X99_v2", X99_v2), ("X56_v2", X56_v2), ("Xte_v2", Xte_v2),
                   ("X99_v3", X99_v3), ("X56_v3", X56_v3), ("Xte_v3", Xte_v3)):
        arr = df.to_numpy(dtype=np.float64)
        assert not np.isinf(arr).any(), f"Infinite values found in {nm}"
    print("[PASS] Zero ±inf values across all v2 and v3 matrices")

    # 3. Preprocessor invariants (add_hinges=False & ObservedRankGaussPreprocessor)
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

    for vk in ("v2", "v3"):
        X_tr = arrs_tr[vk]
        X_va = arrs_va[vk]
        cp = ConditionalFoldPreprocessor(add_hinges=False)
        Z_tr = cp.fit_transform(X_tr)
        Z_va = cp.transform(X_va)
        assert cp.hinge_specs_ == [], f"Expected empty hinge_specs_ on {vk}, got {cp.hinge_specs_}"
        assert Z_tr.shape[1] == len(cp.keep_idx_), f"Unexpected Z_tr width on {vk}"
        assert np.isfinite(Z_tr).all() and np.isfinite(Z_va).all(), f"Non-finite ConditionalFoldPreprocessor output on {vk}"
        Xk_tr = X_tr[:, cp.keep_idx_]
        Xk_va = X_va[:, cp.keep_idx_]
        for k in range(len(cp.keep_idx_)):
            na_tr = np.isnan(Xk_tr[:, k])
            na_va = np.isnan(Xk_va[:, k])
            if na_tr.any():
                assert np.all(Z_tr[na_tr, k] == 0.0), f"{vk} train missing not 0.0 at col {k}"
            if na_va.any():
                assert np.all(Z_va[na_va, k] == 0.0), f"{vk} val missing not 0.0 at col {k}"

        rg = ObservedRankGaussPreprocessor()
        G_tr = rg.fit_transform(X_tr)
        G_va = rg.transform(X_va)
        assert np.isfinite(G_tr).all() and np.isfinite(G_va).all(), f"Non-finite ObservedRankGaussPreprocessor output on {vk}"
        Xk_rg_tr = X_tr[:, rg.keep_idx_]
        Xk_rg_va = X_va[:, rg.keep_idx_]
        for k in range(len(rg.keep_idx_)):
            na_tr = np.isnan(Xk_rg_tr[:, k])
            na_va = np.isnan(Xk_rg_va[:, k])
            if na_tr.any():
                assert np.all(G_tr[na_tr, k] == 0.0), f"{vk} RG train missing not 0.0 at col {k}"
            if na_va.any():
                assert np.all(G_va[na_va, k] == 0.0), f"{vk} RG val missing not 0.0 at col {k}"
    print("[PASS] ConditionalFoldPreprocessor(add_hinges=False) [hinge_specs_==[]] & ObservedRankGaussPreprocessor exact 0.0 missingness invariants on v2 & v3")

    # 4. Zero-leak / zero-transduction perturbation test across all 7 H006_r1_split_route models
    rng = np.random.default_rng(123)
    arrs_va_pert = {}
    for vk in ("v2", "v3"):
        Xp = arrs_va[vk].copy()
        Xp[0, :] = rng.normal(loc=1e4, scale=1e3, size=Xp.shape[1])
        Xp[0, ::3] = np.nan
        arrs_va_pert[vk] = Xp

    fitted_models: list[tuple[str, str, object]] = []
    for name, view_key, _prep_tag, fn in _specs_h006_r1_split_route():
        X_tr = arrs_tr[view_key]
        X_va = arrs_va[view_key]
        X_va_pert = arrs_va_pert[view_key]

        mdl = fn(seed=42)
        mdl.fit(X_tr, T[tr_idx], E[tr_idx])

        # Single-threaded predict for ExtraTrees to eliminate 1-ULP thread reduction nondeterminism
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
        assert max_diff == 0.0, f"Transduction leak detected in {name} ({view_key}): max_diff={max_diff}"
        fitted_models.append((name, view_key, mdl))
    print("[PASS] Zero-leak / zero-transduction verified across all 7 H006_r1_split_route routed models (max_diff == 0.0)")

    # 5. Empty-subtable edge-case test (all 8 subtables header-only empty CSVs) on BOTH v2 and v3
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
        assert not np.isinf(empty_arrs["v2"]).any(), "Infinite values in empty-subtable v2 features!"
        assert not np.isinf(empty_arrs["v3"]).any(), "Infinite values in empty-subtable v3 features!"

        rank_preds = []
        for name, view_key, mdl in fitted_models:
            p = mdl.predict(empty_arrs[view_key])
            assert np.isfinite(p).all(), f"Non-finite prediction on empty subtables for {name} ({view_key})"
            r = (pd.Series(p).rank(method="average").to_numpy() - 0.5) / len(p)
            rank_preds.append(r)
        blend_empty = np.mean(rank_preds, axis=0)
        final_empty = rank_within_studytype(blend_empty, te_df["STUDYTYPE"].to_numpy())
        assert np.isfinite(final_empty).all(), "Non-finite final empty-subtable predictions"
        assert (final_empty >= 0.0).all() and (final_empty <= 1.0).all(), "Empty-subtable predictions outside [0,1]"
    print("[PASS] Empty-subtable edge-case dual-view (v2 + v3) routed inference finite and within [0, 1]")
    print("VERIFY_PASS=True")
    return 0


def cmd_smoke(data_dir: Path) -> int:
    print(f"=== H006-R1 SMOKE (rep == 0, 5-fold, {SPEC_ID}) ===")
    t0 = time.time()
    tr_df = pd.read_csv(data_dir / "train.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    views = _build_views(data_dir)
    all_folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)
    folds_rep0 = [f for f in all_folds if f[0] == 0]

    cache: dict[tuple[str, str, str], dict] = {}
    ctrl = _run_arm("control_v2", _specs_control_v2(), views, T, E, folds_rep0, cache=cache)
    treat = _run_arm("H006_r1_split_route", _specs_h006_r1_split_route(), views, T, E, folds_rep0, cache=cache)

    elapsed = time.time() - t0
    repro_err = abs(ctrl["blend"]["cv_composite"] - CONTROL_V2_REP0_COMP_REF)
    pair_rg_ctrl = ctrl["models"]["pair_rg"]["cv_reg_mean"]
    pair_rg_treat = treat["models"]["pair_rg"]["cv_reg_mean"]
    pair_rg_gain = pair_rg_treat - pair_rg_ctrl
    comp_delta = treat["blend"]["cv_composite"] - ctrl["blend"]["cv_composite"]

    tree_names = ("xgb_cox", "xgb_aft", "et_mart")
    tree_deltas = {
        m: treat["models"][m]["cv_reg_mean"] - ctrl["models"][m]["cv_reg_mean"]
        for m in tree_names
    }
    cond_trees = all(d >= -1e-6 for d in tree_deltas.values())

    print(
        f"[control_v2         ] CV_reg={ctrl['blend']['cv_reg_mean']:.5f} | "
        f"CV_d56={ctrl['blend']['cv_day56_mean']:.5f} | CV_no_qsecg={ctrl['blend']['cv_no_qsecg_mean']:.5f} | "
        f"CV_nolong={ctrl['blend']['cv_no_long_mean']:.5f} | "
        f"Comp={ctrl['blend']['cv_composite']:.5f} (repro_err={repro_err:.2e})"
    )
    print(
        f"[H006_r1_split_route] CV_reg={treat['blend']['cv_reg_mean']:.5f} | "
        f"CV_d56={treat['blend']['cv_day56_mean']:.5f} | CV_no_qsecg={treat['blend']['cv_no_qsecg_mean']:.5f} | "
        f"CV_nolong={treat['blend']['cv_no_long_mean']:.5f} | "
        f"Comp={treat['blend']['cv_composite']:.5f} (delta={comp_delta:+.5f})"
    )
    print(
        f"[pair_rg 5-fold     ] ctrl={pair_rg_ctrl:.5f} | split_route={pair_rg_treat:.5f} ({pair_rg_gain:+.5f})"
    )
    print(
        "[trees 5-fold CV_reg] "
        + " | ".join(f"{m}: {tree_deltas[m]:+.6f}" for m in tree_names)
    )
    print(f"[smoke timing       ] elapsed={elapsed:.2f}s (cache_hits={treat['cache_hits']})")

    cond_time = elapsed <= 30.0
    cond_finite = ctrl["all_finite"] and treat["all_finite"]
    cond_repro = repro_err < 1e-6
    cond_pair_rg = pair_rg_gain >= 0.0050
    cond_comp = comp_delta >= 0.0005
    smoke_pass = cond_time and cond_finite and cond_repro and cond_pair_rg and cond_trees and cond_comp

    print(
        f"[smoke checks       ] time={cond_time} finite={cond_finite} repro={cond_repro} "
        f"pair_rg_gain={cond_pair_rg} trees_no_deg={cond_trees} comp_gain={cond_comp}"
    )
    print(f"SMOKE_PASS={smoke_pass}")
    return 0 if smoke_pass else 1


def cmd_full(data_dir: Path, root: Path) -> int:
    print(f"=== H006-R1 FULL 15-FOLD 2x2 FACTORIAL BENCHMARK ({SPEC_ID}) ===")
    t0 = time.time()
    out_dir = root / "outputs" / "h006_clinical_imputation"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_csv(data_dir / "train.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    views = _build_views(data_dir)
    print(f"[features] v2={views['v2'][0].shape}, v3={views['v3'][0].shape}")
    folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)

    arm_configs = [
        ("control_v2",          _specs_control_v2()),
        ("diag_A_v2_cond_prep", _specs_cond_no_hinge("v2")),
        ("diag_B_v3_clean_all", _specs_cond_no_hinge("v3")),
        ("H006_r1_split_route", _specs_h006_r1_split_route()),
    ]

    cache: dict[tuple[str, str, str], dict] = {}
    arms: dict[str, dict] = {}
    for arm_name, specs in arm_configs:
        arms[arm_name] = _run_arm(arm_name, specs, views, T, E, folds, cache=cache)

    ctrl = arms["control_v2"]
    diag_a = arms["diag_A_v2_cond_prep"]
    diag_b = arms["diag_B_v3_clean_all"]
    split = arms["H006_r1_split_route"]

    repro_err = abs(ctrl["blend"]["cv_composite"] - CONTROL_V2_FULL_COMP_REF)
    print(
        f"[repro check] control_v2 CV_composite={ctrl['blend']['cv_composite']:.10f} "
        f"vs ref={CONTROL_V2_FULL_COMP_REF:.10f} (err={repro_err:.2e})"
    )
    assert repro_err < 1e-6, f"control_v2 failed to reproduce Champion v2 within 1e-6: err={repro_err}"

    paired_vs_diag_A = _paired_delta(split, diag_a)
    paired_vs_diag_B = _paired_delta(split, diag_b)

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
            f"[{name:20s}] p={res['n_features_label']:12s} | CV_reg={b['cv_reg_mean']:.5f}±{b['cv_reg_std']:.4f} | "
            f"CV_d56={b['cv_day56_mean']:.5f} | CV_no_qsecg={b['cv_no_qsecg_mean']:.5f} | "
            f"CV_nolong={b['cv_no_long_mean']:.5f} | Comp={b['cv_composite']:.5f} | "
            f"OOF={b['oof_reg_cindex']:.5f} ({res['elapsed_sec']}s, hits={res['cache_hits']}){delta_str}"
        )
        for mname, mres in res["models"].items():
            cm = ctrl["models"][mname]["cv_reg_mean"]
            print(
                f"    - {mname:8s} ({mres['view']},{mres['prep']:13s}): "
                f"CV_reg={mres['cv_reg_mean']:.5f} ({mres['cv_reg_mean'] - cm:+.5f}) | "
                f"CV_d56={mres['cv_day56_mean']:.5f} | CV_nolong={mres['cv_no_long_mean']:.5f} | "
                f"OOF={mres['oof_reg_cindex']:.5f}"
            )

        arm_entry = {
            "views_used": res["views_used"],
            "n_features_by_view": res["n_features_by_view"],
            "cache_hits": res["cache_hits"],
            "elapsed_sec": res["elapsed_sec"],
            "blend": b,
            "models": res["models"],
            "paired_vs_control_v2": delta,
        }
        if name == "H006_r1_split_route":
            arm_entry["paired_vs_diag_A"] = paired_vs_diag_A
            arm_entry["paired_vs_diag_B"] = paired_vs_diag_B
        summary_arms[name] = arm_entry

    print(
        f"[split vs diag_A_v2_cond_prep] dComp={paired_vs_diag_A['delta_composite_mean']:+.5f}"
        f"±{paired_vs_diag_A['delta_composite_se']:.5f} (wins={paired_vs_diag_A['fold_wins_15']}/15, "
        f"dReg={paired_vs_diag_A['delta_reg_mean']:+.5f}, dD56={paired_vs_diag_A['delta_day56_mean']:+.5f}, "
        f"dNL={paired_vs_diag_A['delta_nolong_mean']:+.5f})"
    )
    print(
        f"[split vs diag_B_v3_clean_all] dComp={paired_vs_diag_B['delta_composite_mean']:+.5f}"
        f"±{paired_vs_diag_B['delta_composite_se']:.5f} (wins={paired_vs_diag_B['fold_wins_15']}/15, "
        f"dReg={paired_vs_diag_B['delta_reg_mean']:+.5f}, dD56={paired_vs_diag_B['delta_day56_mean']:+.5f}, "
        f"dNL={paired_vs_diag_B['delta_nolong_mean']:+.5f})"
    )

    # Save H006_r1_split_route test submission with within-STUDYTYPE rank normalization
    test_pred = rank_within_studytype(split["test_raw"], te_df["STUDYTYPE"].to_numpy())
    assert np.isfinite(test_pred).all(), "Non-finite H006_r1_split_route test predictions"
    assert (test_pred >= 0.0).all() and (test_pred <= 1.0).all(), "H006_r1_split_route test predictions out of [0, 1]"
    sub_path = out_dir / "h006_r1_sub.csv"
    pd.DataFrame({"USUBJID": te_df["USUBJID"], "prediction": test_pred}).to_csv(sub_path, index=False)

    summary = {
        "spec_id": SPEC_ID,
        "hypothesis_id": "H006",
        "n_train": int(len(tr_df)),
        "cv_scheme": "5-fold x 3-repeat StratifiedKFold(PROGRESS, PROGRESSDAY quartile)",
        "control_v2_repro_err": repro_err,
        "unique_model_evals": len(cache),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "arms": summary_arms,
        "paired_vs_diag_A": paired_vs_diag_A,
        "paired_vs_diag_B": paired_vs_diag_B,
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
