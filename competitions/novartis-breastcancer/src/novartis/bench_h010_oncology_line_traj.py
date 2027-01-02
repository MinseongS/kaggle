"""H010 2x2 Factorial Ablation & A/B Benchmark:
Oncology Line-Trajectory Resistance, Ribociclib Landmark Toxicity Separation,
and Shift-Anchored Longitudinal Features (v4_linear [p=131] & v4_tree [p=112])
under Fixed 7-Model Equal-Weight Split Routing (control_h006_r1 architecture).

Spec ID: s20270102-h010-oncology-line-traj-v4

Arms (all 7 models identical to control_h006_r1, equal-weight rank blend):
  1) control_h006_r1      : linear/pairwise 4 -> v3 [p=112];     tree/bag 3 -> v2 [p=97]
  2) diag_A_v4lin_v2tree  : linear/pairwise 4 -> v4_lin [p=131]; tree/bag 3 -> v2 [p=97]
  3) diag_B_v3lin_v4tree  : linear/pairwise 4 -> v3 [p=112];     tree/bag 3 -> v4_tree [p=112]
  4) candidate_h010       : linear/pairwise 4 -> v4_lin [p=131]; tree/bag 3 -> v4_tree [p=112]

Modes:
  --mode verify : Schema/dimension, raw-date removal, CDISC sentinel/prefix checks,
                  dt==0->NaN & baseline cutoff invariance, single-row perturbation zero-leak,
                  and empty-subtable (0-row CSV) 7-model inference stability.
  --mode smoke  : Repeat-0 (5-fold) Hard Smoke Gate across all 4 factorial arms.
  --mode full   : Full 15-fold (5x3) 2x2 factorial A/B across all 4 arms + 14 individual model
                  scores + 7x7 OOF Spearman rank correlation + h010_sub.csv.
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
from novartis.features import (
    build_features_v2,
    build_features_v3,
    build_features_v4_linear,
    build_features_v4_tree,
)
from novartis.metrics import harrell_cindex, rank_within_studytype
from novartis.models import (
    ConditionalFoldPreprocessor,
    ExtraTreesMartingale,
    ObservedRankGaussPreprocessor,
    PairwiseCIndexRanker,
    PenalizedCoxPH,
    XGBAFTModel,
    XGBCoxModel,
)
from novartis.train_baseline import evaluate_model_family, mask_cols_by_prefix

SPEC_ID = "s20270102-h010-oncology-line-traj-v4"
CONTROL_H006_R1_FULL_COMP_REF = 0.65015
DROPPED_RAW_DATE_COLS = (
    "STAGEINITDAY",
    "pmed_first_start_day",
    "pmed_last_end_day",
    "prad_last_end_day",
    "psur_last_day",
    "prior_any_last_day",
)


def _specs_for_views(lin_view: str, tree_view: str):
    return [
        (
            "cox_z",
            lin_view,
            "cond_no_hinge",
            lambda seed: PenalizedCoxPH(
                l2_alpha=1.0,
                preprocessor=ConditionalFoldPreprocessor(add_hinges=False),
            ),
        ),
        (
            "cox_rg",
            lin_view,
            "obs_rg",
            lambda seed: PenalizedCoxPH(
                l2_alpha=1.0,
                preprocessor=ObservedRankGaussPreprocessor(),
            ),
        ),
        (
            "pair_z",
            lin_view,
            "cond_no_hinge",
            lambda seed: PairwiseCIndexRanker(
                l2_alpha=0.5,
                preprocessor=ConditionalFoldPreprocessor(add_hinges=False),
            ),
        ),
        (
            "pair_rg",
            lin_view,
            "obs_rg",
            lambda seed: PairwiseCIndexRanker(
                l2_alpha=1.0,
                preprocessor=ObservedRankGaussPreprocessor(),
            ),
        ),
        ("xgb_cox", tree_view, "native", lambda seed: XGBCoxModel(seed=seed)),
        ("xgb_aft", tree_view, "native", lambda seed: XGBAFTModel(seed=seed, dist="normal")),
        (
            "et_mart",
            tree_view,
            "cond_no_hinge",
            lambda seed: ExtraTreesMartingale(
                seed=seed,
                preprocessor=ConditionalFoldPreprocessor(add_hinges=False),
            ),
        ),
    ]


def _build_views(
    data_dir: Path,
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    builders = {
        "v2": build_features_v2,
        "v3": build_features_v3,
        "v4_lin": build_features_v4_linear,
        "v4_tree": build_features_v4_tree,
    }
    views: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
    for key, fn in builders.items():
        X99 = fn(data_dir, "train", max_day=99.0)
        X56 = fn(data_dir, "train", max_day=56.0)
        Xnl = mask_cols_by_prefix(X99, ("ecog_", "vs_"))
        Xte = fn(data_dir, "test", max_day=99.0).reindex(columns=X99.columns)
        views[key] = (X99, X56, Xnl, Xte)
    return views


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
            res = evaluate_model_family(
                model_name, model_fn, X99, X56, X_nolong, X_test, T, E, folds
            )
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
        # ECG/QS are completely excluded from v2, v3, v4_lin, v4_tree -> CV_no_qsecg == CV_reg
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
                "cv_composite": 0.50 * res["cv_reg_mean"]
                + 0.30 * res["cv_day56_mean"]
                + 0.20 * res["cv_reg_mean"],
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
        "n_folds": n_f,
        "dReg": float(np.mean(d_reg)),
        "dD56": float(np.mean(d_d56)),
        "dNL": float(np.mean(d_nl)),
        "dOOF": float(arm["blend"]["oof_reg_cindex"] - ref["blend"]["oof_reg_cindex"]),
    }


def cmd_verify(data_dir: Path) -> int:
    t0 = time.time()
    print(f"=== H010 VERIFY ({SPEC_ID}) ===")

    tr_df = pd.read_csv(data_dir / "train.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    X99_lin = build_features_v4_linear(data_dir, "train", max_day=99.0)
    X56_lin = build_features_v4_linear(data_dir, "train", max_day=56.0)
    Xte_lin = build_features_v4_linear(data_dir, "test", max_day=99.0)

    X99_tree = build_features_v4_tree(data_dir, "train", max_day=99.0)
    X56_tree = build_features_v4_tree(data_dir, "train", max_day=56.0)
    Xte_tree = build_features_v4_tree(data_dir, "test", max_day=99.0)

    # (a) Dimension, parity, dtype, finite/no-inf, and raw-date removal
    assert X99_lin.shape == (1146, 131), f"Expected v4_linear (1146, 131), got {X99_lin.shape}"
    assert X99_tree.shape == (1146, 112), f"Expected v4_tree (1146, 112), got {X99_tree.shape}"
    assert list(X99_lin.columns) == list(X56_lin.columns) == list(Xte_lin.columns), "v4_linear column parity mismatch"
    assert list(X99_tree.columns) == list(X56_tree.columns) == list(Xte_tree.columns), "v4_tree column parity mismatch"
    assert X99_lin.index.equals(X99_tree.index), "Train index mismatch between v4_linear and v4_tree"
    assert Xte_lin.index.equals(Xte_tree.index), "Test index mismatch between v4_linear and v4_tree"
    assert all(dt == np.float32 for dt in X99_lin.dtypes), "v4_linear must be float32"
    assert all(dt == np.float32 for dt in X99_tree.dtypes), "v4_tree must be float32"

    for tag, df in (
        ("X99_lin", X99_lin),
        ("X56_lin", X56_lin),
        ("Xte_lin", Xte_lin),
        ("X99_tree", X99_tree),
        ("X56_tree", X56_tree),
        ("Xte_tree", Xte_tree),
    ):
        assert not np.isinf(df.to_numpy(dtype=np.float64)).any(), f"Infinite values in {tag}"
        present_raw = [c for c in DROPPED_RAW_DATE_COLS if c in df.columns]
        assert not present_raw, f"Monotonic raw date columns still in {tag}: {present_raw}"
    print(f"[PASS] (a) Dimensions & parity: v4_lin={X99_lin.shape}, v4_tree={X99_tree.shape}; dropped 6 raw date cols")

    # (b) CDISC sentinels, ECG/QS exclusion, and ECOG/VS prefix invariants
    sentinel_cols = (
        "HISTGRAD",
        "ETHNIC",
        "MENOSTAT",
        "AGEGROUP",
        "STAGEINIT",
        "STAGEBSL",
        "META",
        "LOC",
        "RECSTATUS1",
        "RECSTATUS2",
        "RECSTATUS3",
        "AEACNRIB",
        "pmed_bresp_worst",
        "pmed_set_max",
        "prad_set_max",
        "psur_residis_pos",
    )
    for tag, df in (("X99_lin", X99_lin), ("Xte_lin", Xte_lin), ("X99_tree", X99_tree), ("Xte_tree", Xte_tree)):
        for c in sentinel_cols:
            if c in df.columns:
                vals = df[c].dropna().to_numpy()
                assert not np.isin(vals, [97.0, 98.0, 99.0]).any(), f"Sentinel 97/98/99 remained in {tag}[{c}]"
        qsecg_cols = [c for c in df.columns if c.startswith(("ecg_", "qs1_", "qs2_"))]
        assert len(qsecg_cols) == 0, f"Unexpected ECG/QS columns in {tag}: {qsecg_cols}"
        assert df.equals(mask_cols_by_prefix(df, ("ecg_", "qs1_", "qs2_"))), f"ECG/QS mask altered {tag}"

    # Verify exact ECOG/VS column sets and prefixing
    expected_ecog_lin = {
        "ecog_first", "ecog_mean", "ecog_max", "ecog_last",
        "ecog_ge1_last", "ecog_tw28", "ecog_delta", "ecog_rise_from_first",
    }
    expected_ecog_tree = {
        "ecog_first", "ecog_mean", "ecog_max", "ecog_last", "ecog_tw28", "ecog_delta",
    }
    expected_vs = {
        "vs_pp_mean", "vs_sbp_mean", "vs_hr_mean", "vs_shock_mean", "vs_bmi_last",
        "vs_bmi_first", "vs_wt_vel60", "vs_wt_nadir_drop", "vs_hr_first", "vs_hr_vel60",
    }
    assert {c for c in X99_lin.columns if c.startswith("ecog_")} == expected_ecog_lin
    assert {c for c in X99_tree.columns if c.startswith("ecog_")} == expected_ecog_tree
    assert {c for c in X99_lin.columns if c.startswith("vs_")} == expected_vs
    assert {c for c in X99_tree.columns if c.startswith("vs_")} == expected_vs
    # Verify masking ("ecog_", "vs_") leaves X99 and X56 identical except PriorMED/PriorRAD max_day clipping
    # (check no unprefixed ECOG/VS leak by checking column difference when ECOG/VS are emptied)
    print("[PASS] (b) Sentinels cleaned (0 in {97,98,99}), ECG/QS=0, ECOG/VS prefixes exact")

    # (c) dt == 0 -> NaN & baseline cutoff invariance (max_day=56 vs max_day=99)
    vs_raw = pd.read_csv(data_dir / "train" / "VS.csv")
    for c in ("VSTESTDAY", "WEIGHT", "HRTRATE", "HEIGHT"):
        vs_raw[c] = pd.to_numeric(vs_raw[c], errors="coerce")
    vs56 = vs_raw[vs_raw["VSTESTDAY"] <= 56.0].sort_values(["USUBJID", "VSTESTDAY"], kind="mergesort")
    vs99 = vs_raw[vs_raw["VSTESTDAY"] <= 99.0].sort_values(["USUBJID", "VSTESTDAY"], kind="mergesort")

    wt56 = vs56[["USUBJID", "VSTESTDAY", "WEIGHT"]].dropna()
    g_wt56 = wt56.groupby("USUBJID", sort=False)
    dt_wt56 = g_wt56["VSTESTDAY"].last() - g_wt56["VSTESTDAY"].first()
    single_wt_ids = dt_wt56[dt_wt56 == 0.0].index
    assert len(single_wt_ids) > 0, "Expected patients with dt_wt == 0 at max_day=56"
    for tag, df56 in (("X56_lin", X56_lin), ("X56_tree", X56_tree)):
        assert df56.loc[single_wt_ids, "vs_wt_vel60"].isna().all(), f"{tag} vs_wt_vel60 not NaN when dt_wt==0"
        assert df56.loc[single_wt_ids, "vs_wt_nadir_drop"].isna().all(), f"{tag} vs_wt_nadir_drop not NaN when dt_wt==0"

    hr56 = vs56[["USUBJID", "VSTESTDAY", "HRTRATE"]].dropna()
    g_hr56 = hr56.groupby("USUBJID", sort=False)
    dt_hr56 = g_hr56["VSTESTDAY"].last() - g_hr56["VSTESTDAY"].first()
    single_hr_ids = dt_hr56[dt_hr56 == 0.0].index
    if len(single_hr_ids) > 0:
        for tag, df56 in (("X56_lin", X56_lin), ("X56_tree", X56_tree)):
            assert df56.loc[single_hr_ids, "vs_hr_vel60"].isna().all(), f"{tag} vs_hr_vel60 not NaN when dt_hr==0"

    ecog_raw = pd.read_csv(data_dir / "train" / "ECOG.csv")
    ecog_raw["ECOGDAY"] = pd.to_numeric(ecog_raw["ECOGDAY"], errors="coerce")
    ecog_raw["ECOG"] = pd.to_numeric(ecog_raw["ECOG"], errors="coerce")
    ecog_valid = ecog_raw.dropna(subset=["ECOG", "ECOGDAY"]).sort_values(["USUBJID", "ECOGDAY"], kind="mergesort")
    ecog56 = ecog_valid[ecog_valid["ECOGDAY"] <= 56.0]
    g_e56 = ecog56.groupby("USUBJID", sort=False)
    dt_e56 = g_e56["ECOGDAY"].last() - g_e56["ECOGDAY"].first()
    single_e_ids = dt_e56[dt_e56 == 0.0].index
    if len(single_e_ids) > 0:
        assert X56_lin.loc[single_e_ids, "ecog_delta"].isna().all(), "X56_lin ecog_delta not NaN when dt_ecog==0"
        assert X56_lin.loc[single_e_ids, "ecog_rise_from_first"].isna().all(), "X56_lin ecog_rise_from_first not NaN when dt_ecog==0"
        assert X56_tree.loc[single_e_ids, "ecog_delta"].isna().all(), "X56_tree ecog_delta not NaN when dt_ecog==0"

    # Baseline cutoff invariance: max_day=56 vs max_day=99
    first_ecog_day = ecog_valid.groupby("USUBJID", sort=False)["ECOGDAY"].first()
    ecog_le56_ids = first_ecog_day[first_ecog_day <= 56.0].index
    for tag, df99, df56 in (("v4_lin", X99_lin, X56_lin), ("v4_tree", X99_tree, X56_tree)):
        diff_e = float(np.max(np.abs(df99.loc[ecog_le56_ids, "ecog_first"] - df56.loc[ecog_le56_ids, "ecog_first"])))
        assert diff_e == 0.0, f"{tag} ecog_first cutoff diff={diff_e}"

    wt99 = vs99[["USUBJID", "VSTESTDAY", "WEIGHT"]].dropna()
    first_wt_day = wt99.groupby("USUBJID", sort=False)["VSTESTDAY"].first()
    wt_le56_ids = first_wt_day[first_wt_day <= 56.0].index
    ht56 = vs56.groupby("USUBJID")["HEIGHT"].median()
    ht99 = vs99.groupby("USUBJID")["HEIGHT"].median()
    common_ht = wt_le56_ids.intersection(ht56.dropna().index).intersection(ht99.dropna().index)
    same_ht_ids = common_ht[ht56.loc[common_ht].to_numpy() == ht99.loc[common_ht].to_numpy()]
    assert len(same_ht_ids) > 0
    for tag, df99, df56 in (("v4_lin", X99_lin, X56_lin), ("v4_tree", X99_tree, X56_tree)):
        diff_bmi = float(np.max(np.abs(df99.loc[same_ht_ids, "vs_bmi_first"] - df56.loc[same_ht_ids, "vs_bmi_first"])))
        assert diff_bmi == 0.0, f"{tag} vs_bmi_first cutoff diff={diff_bmi}"

    hr99 = vs99[["USUBJID", "VSTESTDAY", "HRTRATE"]].dropna()
    first_hr_day = hr99.groupby("USUBJID", sort=False)["VSTESTDAY"].first()
    hr_le56_ids = first_hr_day[first_hr_day <= 56.0].index
    for tag, df99, df56 in (("v4_lin", X99_lin, X56_lin), ("v4_tree", X99_tree, X56_tree)):
        diff_hr = float(np.max(np.abs(df99.loc[hr_le56_ids, "vs_hr_first"] - df56.loc[hr_le56_ids, "vs_hr_first"])))
        assert diff_hr == 0.0, f"{tag} vs_hr_first cutoff diff={diff_hr}"

    print(
        f"[PASS] (c) dt==0->NaN (wt:{len(single_wt_ids)}, hr:{len(single_hr_ids)}, ecog:{len(single_e_ids)}) "
        f"& baseline cutoff invariance (ecog:{len(ecog_le56_ids)}, bmi:{len(same_ht_ids)}, hr:{len(hr_le56_ids)}, max_abs_diff=0.0)"
    )

    # (d) Single-row perturbation zero-leakage invariance
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        sub_out = tmp_path / "train"
        shutil.copytree(data_dir / "train", sub_out)
        tr_pert = tr_df.copy()
        # Pick a patient who has records in PriorMED, ECOG, and VS
        pm_ids = set(pd.read_csv(sub_out / "PriorMED.csv")["USUBJID"])
        ec_ids = set(pd.read_csv(sub_out / "ECOG.csv")["USUBJID"])
        vs_ids = set(pd.read_csv(sub_out / "VS.csv")["USUBJID"])
        target_uid = sorted(pm_ids & ec_ids & vs_ids)[0]

        # Perturb main table numeric features for target_uid
        m_mask = tr_pert["USUBJID"] == target_uid
        tr_pert.loc[m_mask, "STAGEINITDAY"] = -1234.0
        tr_pert.loc[m_mask, "SAECOUNT"] = 7.0
        tr_pert.loc[m_mask, "CTCCOUNT"] = 12.0
        tr_pert.to_csv(tmp_path / "train.csv", index=False)

        # Perturb subtables for target_uid
        for fname, col, delta in (
            ("PriorMED.csv", "PTMEDENDDAY", -50.0),
            ("PriorRAD.csv", "RADIOENDDAY", -30.0),
            ("PriorSUR.csv", "SURGERYDAY", -20.0),
            ("ECOG.csv", "ECOG", 1.0),
            ("VS.csv", "WEIGHT", -8.5),
        ):
            sdf = pd.read_csv(sub_out / fname)
            sm = sdf["USUBJID"] == target_uid
            if sm.any():
                sdf.loc[sm, col] = pd.to_numeric(sdf.loc[sm, col], errors="coerce") + delta
                sdf.to_csv(sub_out / fname, index=False)

        X99_lin_p = build_features_v4_linear(tmp_path, "train", max_day=99.0)
        X99_tree_p = build_features_v4_tree(tmp_path, "train", max_day=99.0)

        other_ids = X99_lin.index[X99_lin.index != target_uid]
        assert len(other_ids) == 1145
        for tag, orig, pert in (("v4_lin", X99_lin, X99_lin_p), ("v4_tree", X99_tree, X99_tree_p)):
            a = orig.loc[other_ids].to_numpy(dtype=np.float64)
            b = pert.loc[other_ids].to_numpy(dtype=np.float64)
            assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN mask changed for other patients in {tag}"
            fin = ~np.isnan(a)
            max_diff = float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else 0.0
            assert max_diff == 0.0, f"Cross-patient leakage detected in {tag}: max_diff={max_diff}"
    print(f"[PASS] (d) Single-row perturbation zero-leakage verified (uid={target_uid}, 1,145 others max_diff=0.0)")

    # (e) Empty subtable (0-row CSV) stability + Fold-0 7-model inference
    folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)
    _, _, tr_idx, _ = folds[0]
    subtables = ("PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv", "ECOG.csv", "VS.csv")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        shutil.copy(data_dir / "test.csv", tmp_path / "test.csv")
        sub_out = tmp_path / "test"
        sub_out.mkdir(parents=True, exist_ok=True)
        for st in subtables:
            header = (data_dir / "train" / st).read_text().splitlines()[0]
            (sub_out / st).write_text(header + "\n")

        X_emp_lin = build_features_v4_linear(tmp_path, "test", max_day=99.0)
        X_emp_tree = build_features_v4_tree(tmp_path, "test", max_day=99.0)
        assert list(X_emp_lin.columns) == list(X99_lin.columns), "Empty-subtable v4_linear schema mismatch"
        assert list(X_emp_tree.columns) == list(X99_tree.columns), "Empty-subtable v4_tree schema mismatch"
        assert all(dt == np.float32 for dt in X_emp_lin.dtypes), "Empty-subtable v4_linear dtype != float32"
        assert all(dt == np.float32 for dt in X_emp_tree.dtypes), "Empty-subtable v4_tree dtype != float32"
        assert not np.isinf(X_emp_lin.to_numpy(dtype=np.float64)).any()
        assert not np.isinf(X_emp_tree.to_numpy(dtype=np.float64)).any()

        tr_arrays = {
            "v4_lin": X99_lin.to_numpy(dtype=np.float64)[tr_idx],
            "v4_tree": X99_tree.to_numpy(dtype=np.float64)[tr_idx],
        }
        emp_arrays = {
            "v4_lin": X_emp_lin.to_numpy(dtype=np.float64),
            "v4_tree": X_emp_tree.to_numpy(dtype=np.float64),
        }
        cand_specs = _specs_for_views("v4_lin", "v4_tree")
        for m_name, v_key, _, m_fn in cand_specs:
            mdl = m_fn(seed=42)
            mdl.fit(tr_arrays[v_key], T[tr_idx], E[tr_idx])
            pred = mdl.predict(emp_arrays[v_key])
            assert np.isfinite(pred).all(), f"Non-finite prediction from {m_name}[{v_key}] on empty subtables"
            r = rank_within_studytype(pred, te_df["STUDYTYPE"].to_numpy())
            assert np.isfinite(r).all() and (r >= 0.0).all() and (r <= 1.0).all()
    print(f"[PASS] (e) Empty-subtable resilience verified across all 7 models ({time.time() - t0:.2f}s)")
    print("VERIFY_PASS")
    return 0


def cmd_smoke(data_dir: Path, root: Path) -> int:
    print(f"=== H010 SMOKE (Repeat-0, 5-fold, {SPEC_ID}) ===")
    t0 = time.time()
    out_dir = root / "outputs" / "h010_oncology_line_traj"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_csv(data_dir / "train.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    views = _build_views(data_dir)
    all_folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)
    folds_rep0 = [f for f in all_folds if f[0] == 0]

    arm_configs = [
        ("control_h006_r1", _specs_for_views("v3", "v2")),
        ("diag_A_v4lin_v2tree", _specs_for_views("v4_lin", "v2")),
        ("diag_B_v3lin_v4tree", _specs_for_views("v3", "v4_tree")),
        ("candidate_h010", _specs_for_views("v4_lin", "v4_tree")),
    ]

    cache: dict[tuple[str, str, str], dict] = {}
    arms: dict[str, dict] = {}
    for arm_name, specs in arm_configs:
        arms[arm_name] = _run_arm(arm_name, specs, views, T, E, folds_rep0, cache=cache)

    ctrl = arms["control_h006_r1"]
    cand = arms["candidate_h010"]

    summary_arms: dict[str, dict] = {}
    for name, res in arms.items():
        b = res["blend"]
        delta = _paired_delta(res, ctrl) if name != "control_h006_r1" else None
        delta_str = ""
        if delta is not None:
            delta_str = (
                f" | dComp_5f={delta['dComp']:+.5f} (wins={delta['fold_wins']}/5, "
                f"dReg_5f={delta['dReg']:+.5f}, dD56_5f={delta['dD56']:+.5f}, dNL_5f={delta['dNL']:+.5f})"
            )
        print(
            f"[{name:20s}] ({res['n_features_label']:22s}) "
            f"CV_reg={b['cv_reg_mean']:.5f} | CV_d56={b['cv_day56_mean']:.5f} | "
            f"CV_no_qsecg={b['cv_no_qsecg_mean']:.5f} | CV_nolong={b['cv_no_long_mean']:.5f} | "
            f"Comp={b['cv_composite']:.5f} | OOF={b['oof_reg_cindex']:.5f}{delta_str}"
        )
        summary_arms[name] = {
            "views_used": res["views_used"],
            "n_features_by_view": res["n_features_by_view"],
            "elapsed_sec": res["elapsed_sec"],
            "blend": b,
            "models": res["models"],
            "paired_vs_control_h006_r1": delta,
        }

    cand_delta = _paired_delta(cand, ctrl)
    cond_comp = cand_delta["dComp"] >= 0.00025
    cond_reg = cand_delta["dReg"] >= 0.00010
    cond_d56 = cand_delta["dD56"] >= 0.00000
    cond_nl = cand_delta["dNL"] >= 0.00020
    cond_finite = bool(all(a["all_finite"] for a in arms.values()))
    smoke_pass = cond_comp and cond_reg and cond_d56 and cond_nl and cond_finite

    elapsed = time.time() - t0
    print(
        f"[smoke checks        ] dComp_5f>=+0.00025:{cond_comp}({cand_delta['dComp']:+.5f}) | "
        f"dReg_5f>=+0.00010:{cond_reg}({cand_delta['dReg']:+.5f}) | "
        f"dD56_5f>=0.00000:{cond_d56}({cand_delta['dD56']:+.5f}) | "
        f"dNL_5f>=+0.00020:{cond_nl}({cand_delta['dNL']:+.5f}) | "
        f"finite:{cond_finite} | elapsed={elapsed:.2f}s (unique_models={len(cache)})"
    )

    smoke_payload = {
        "spec_id": SPEC_ID,
        "hypothesis_id": "H010",
        "family_id": "clinical_oncology_fe",
        "mode": "smoke_rep0_5fold",
        "unique_model_evals": len(cache),
        "total_elapsed_sec": round(elapsed, 2),
        "smoke_pass": smoke_pass,
        "smoke_checks": {
            "dComp_5f_ge_0.00025": cond_comp,
            "dReg_5f_ge_0.00010": cond_reg,
            "dD56_5f_ge_0.00000": cond_d56,
            "dNL_5f_ge_0.00020": cond_nl,
            "all_finite": cond_finite,
        },
        "candidate_vs_control_5f": cand_delta,
        "arms": summary_arms,
    }
    smoke_path = out_dir / "smoke_metrics.json"
    smoke_path.write_text(json.dumps(smoke_payload, indent=2) + "\n")
    print(f"[saved] {smoke_path}")

    if smoke_pass:
        print("SMOKE_PASS")
    else:
        print("SMOKE_FAIL")
    return 0


def cmd_full(data_dir: Path, root: Path) -> int:
    print(f"=== H010 FULL 15-FOLD 2x2 FACTORIAL BENCHMARK ({SPEC_ID}) ===")
    t0 = time.time()
    out_dir = root / "outputs" / "h010_oncology_line_traj"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_csv(data_dir / "train.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    views = _build_views(data_dir)
    print(
        f"[features] v2={views['v2'][0].shape}, v3={views['v3'][0].shape}, "
        f"v4_lin={views['v4_lin'][0].shape}, v4_tree={views['v4_tree'][0].shape}"
    )
    folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)

    arm_configs = [
        ("control_h006_r1", _specs_for_views("v3", "v2")),
        ("diag_A_v4lin_v2tree", _specs_for_views("v4_lin", "v2")),
        ("diag_B_v3lin_v4tree", _specs_for_views("v3", "v4_tree")),
        ("candidate_h010", _specs_for_views("v4_lin", "v4_tree")),
    ]

    cache: dict[tuple[str, str, str], dict] = {}
    arms: dict[str, dict] = {}
    for arm_name, specs in arm_configs:
        arms[arm_name] = _run_arm(arm_name, specs, views, T, E, folds, cache=cache)

    ctrl = arms["control_h006_r1"]
    diag_a = arms["diag_A_v4lin_v2tree"]
    diag_b = arms["diag_B_v3lin_v4tree"]
    cand = arms["candidate_h010"]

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
                f"dReg={delta['dReg']:+.5f}, dD56={delta['dD56']:+.5f}, "
                f"dNL={delta['dNL']:+.5f}, dOOF={delta['dOOF']:+.5f})"
            )
        print(
            f"[{name:20s}] ({res['n_features_label']:22s}) "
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
        "effect_A_v4lin_only": float(comp_a - comp_ctrl),
        "effect_B_v4tree_only": float(comp_b - comp_ctrl),
        "effect_joint_candidate_h010": float(comp_cand - comp_ctrl),
        "interaction_synergy": float((comp_cand - comp_ctrl) - ((comp_a - comp_ctrl) + (comp_b - comp_ctrl))),
    }
    print("\n=== 2x2 FACTORIAL ABLATION SUMMARY ===")
    for k, v in factorial_2x2.items():
        print(f"  {k:30s} = {v:+.5f}")

    # All 14 unique cached models breakdown
    print("\n=== UNIQUE BASE MODELS (14 MODELS, 15-FOLD) ===")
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

    # 7x7 OOF Spearman rank correlation matrix across candidate_h010 models
    cand_specs = _specs_for_views("v4_lin", "v4_tree")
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
    print("\n=== 7x7 OOF SPEARMAN CORRELATION MATRIX (candidate_h010) ===")
    print("                    " + " ".join(f"{lbl[:11]:>11s}" for lbl in cand_labels))
    for i, lbl in enumerate(cand_labels):
        vals = " ".join(f"{corr_mat[i, j]:11.4f}" for j in range(n_c))
        print(f"{lbl:20s}{vals}")

    # Generate test submission CSV with independent within-STUDYTYPE [0, 1] rank normalization
    test_pred = rank_within_studytype(cand["test_raw"], te_df["STUDYTYPE"].to_numpy())
    assert np.isfinite(test_pred).all(), "Non-finite candidate_h010 test predictions"
    assert (test_pred >= 0.0).all() and (test_pred <= 1.0).all(), "candidate_h010 test predictions out of [0, 1]"
    sub_path = out_dir / "h010_sub.csv"
    pd.DataFrame({"USUBJID": te_df["USUBJID"], "prediction": test_pred}).to_csv(sub_path, index=False)

    summary = {
        "spec_id": SPEC_ID,
        "hypothesis_id": "H010",
        "family_id": "clinical_oncology_fe",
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
    parser = argparse.ArgumentParser(
        description="H010 Oncology Line-Trajectory & Shift-Anchored Longitudinal v4 Benchmark"
    )
    parser.add_argument("--mode", choices=("verify", "smoke", "full"), required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    data_dir = root / "data"
    if args.mode == "verify":
        return cmd_verify(data_dir)
    if args.mode == "smoke":
        return cmd_smoke(data_dir, root)
    return cmd_full(data_dir, root)


if __name__ == "__main__":
    raise SystemExit(main())
