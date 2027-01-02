"""Domain-invariant clinical & longitudinal feature engineering for Novartis Breast Cancer.

Design principles:
  1. Zero-shot transfer to STUDYTYPE=1 (Clinical Trials): avoid fragile visit-count/missingness
     artifacts by default; extract physiological levels, trajectories, and clinical history.
  2. Supports `max_day` cutoff (default 99; set 56 for distribution-shift stress tests!).
  3. Clean missing-code handling (e.g., HISTGRAD == 99 -> NaN; ETHNIC 97/98 -> special).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def _agg_longitudinal_var(
    df: pd.DataFrame,
    day_col: str,
    val_col: str,
    prefix: str,
    all_ids: pd.Index,
    include_slope: bool = True,
) -> pd.DataFrame:
    sub = df[["USUBJID", day_col, val_col]].dropna(subset=[val_col]).copy()
    sub = sub.sort_values(["USUBJID", day_col])
    cols = [f"{prefix}_{s}" for s in ("first", "last", "mean", "max", "min", "delta")]
    if include_slope:
        cols.append(f"{prefix}_slope30")
    if sub.empty:
        return pd.DataFrame(np.nan, index=all_ids, columns=cols)

    g = sub.groupby("USUBJID", sort=False)
    first_v = g[val_col].first()
    last_v = g[val_col].last()
    first_d = g[day_col].first()
    last_d = g[day_col].last()
    mean_v = g[val_col].mean()
    max_v = g[val_col].max()
    min_v = g[val_col].min()

    out = pd.DataFrame(index=all_ids)
    out[f"{prefix}_first"] = first_v.reindex(all_ids)
    out[f"{prefix}_last"] = last_v.reindex(all_ids)
    out[f"{prefix}_mean"] = mean_v.reindex(all_ids)
    out[f"{prefix}_max"] = max_v.reindex(all_ids)
    out[f"{prefix}_min"] = min_v.reindex(all_ids)
    out[f"{prefix}_delta"] = (last_v - first_v).reindex(all_ids)
    if include_slope:
        dt = (last_d - first_d).replace(0, np.nan)
        out[f"{prefix}_slope30"] = ((last_v - first_v) / dt * 30.0).reindex(all_ids)
    return out


def build_features(
    data_dir: str | Path,
    split: str = "train",
    max_day: float = 99.0,
    include_sparse_codes: bool = True,
) -> pd.DataFrame:
    """Build patient-level feature matrix indexed by USUBJID for `split` ('train' or 'test')."""
    data_dir = Path(data_dir)
    main = pd.read_csv(data_dir / f"{split}.csv").set_index("USUBJID")
    sub_dir = data_dir / split
    ids = main.index

    # 1. Core clinical & baseline table (drop targets and constant STUDYTYPE)
    drop_cols = [c for c in ("PROGRESS", "PROGRESSDAY", "STUDYTYPE") if c in main.columns]
    X = main.drop(columns=drop_cols).copy()

    # Clean known special missing codes
    if "HISTGRAD" in X.columns:
        X["HISTGRAD"] = X["HISTGRAD"].replace(99.0, np.nan)
    if "ETHNIC" in X.columns:
        X["ETHNIC_is_known"] = (~X["ETHNIC"].isin([97, 98])).astype(np.float32)

    # Disease-free interval / time since initial diagnosis (STAGEINITDAY <= 0)
    if "STAGEINITDAY" in X.columns:
        dfi = (-X["STAGEINITDAY"]).clip(lower=0.0)
        X["dfi_days"] = dfi
        X["dfi_log1p"] = np.log1p(dfi)
        X["de_novo_meta"] = ((X["STAGEINIT"] == 8.0) | (dfi <= 90.0)).astype(np.float32)

    # Metastatic burden & receptor profile
    meta_cols = [f"METALOC{i}" for i in range(1, 7) if f"METALOC{i}" in X.columns]
    if meta_cols:
        X["meta_site_count"] = X[meta_cols].fillna(0).sum(axis=1)
        X["multi_meta"] = (X["meta_site_count"] >= 2).astype(np.float32)
    rec_cols = [f"RECSTATUS{i}" for i in range(1, 4) if f"RECSTATUS{i}" in X.columns]
    if rec_cols:
        X["rec_pos_count"] = X[rec_cols].fillna(0).sum(axis=1)

    # Therapy & safety intensity
    th_cols = [f"THERAPY{i}" for i in range(1, 6) if f"THERAPY{i}" in X.columns]
    if th_cols:
        X["therapy_count"] = X[th_cols].fillna(0).sum(axis=1)
    if "SAECOUNT" in X.columns and "CTCCOUNT" in X.columns:
        X["tox_total"] = X["SAECOUNT"].fillna(0) + X["CTCCOUNT"].fillna(0)
        X["has_sae"] = (X["SAECOUNT"].fillna(0) > 0).astype(np.float32)
        X["has_ctc"] = (X["CTCCOUNT"].fillna(0) > 0).astype(np.float32)
    if "AEACNRIB" in X.columns:
        X["aeacnrib_mod"] = X["AEACNRIB"].notna().astype(np.float32)
        X["aeacnrib_code"] = X["AEACNRIB"].fillna(0.0)

    # Sparse medical/conmed/AE code group counts
    code_prefixes = ("MHHLG", "MHSOC", "CMATC", "SAEHLG", "SAESOC", "CTCHLG", "CTCSOC")
    for pfx in code_prefixes:
        cols = [c for c in X.columns if c.startswith(pfx)]
        if cols:
            X[f"{pfx}_sum"] = X[cols].fillna(0).sum(axis=1)
            X[f"{pfx}_nnz"] = (X[cols].fillna(0) > 0).sum(axis=1)
    if not include_sparse_codes:
        sparse_cols = [c for c in X.columns if any(c.startswith(p + "_") for p in code_prefixes)]
        X = X.drop(columns=sparse_cols)

    parts = [X]

    # 2. ECOG (strongest longitudinal clinical prognostic factor!)
    ecog = pd.read_csv(sub_dir / "ECOG.csv")
    ecog = ecog[ecog["ECOGDAY"] <= max_day].copy()
    f_ecog = _agg_longitudinal_var(ecog, "ECOGDAY", "ECOG", "ecog", ids, include_slope=True)
    if not f_ecog.empty:
        f_ecog["ecog_worsened"] = (f_ecog["ecog_delta"] > 0).astype(np.float32)
        f_ecog["ecog_improved"] = (f_ecog["ecog_delta"] < 0).astype(np.float32)
        f_ecog["ecog_ge1_last"] = (f_ecog["ecog_last"] >= 1).astype(np.float32)
        f_ecog["ecog_ge2_max"] = (f_ecog["ecog_max"] >= 2).astype(np.float32)
        # Early (<=14d) vs Late (>=45d) ECOG contrast
        early = ecog[ecog["ECOGDAY"] <= 14].groupby("USUBJID")["ECOG"].mean().reindex(ids)
        late = ecog[ecog["ECOGDAY"] >= 45].groupby("USUBJID")["ECOG"].mean().reindex(ids)
        f_ecog["ecog_early_mean"] = early
        f_ecog["ecog_late_mean"] = late
        f_ecog["ecog_late_minus_early"] = late - early
        parts.append(f_ecog)

    # 3. Vital Signs (VS): Weight loss / BMI / HR / BP trajectory
    vs = pd.read_csv(sub_dir / "VS.csv")
    vs = vs[vs["VSTESTDAY"] <= max_day].copy()
    for col, nm in [("WEIGHT", "wt"), ("HRTRATE", "hr"), ("SYSBP", "sbp"), ("DIABP", "dbp")]:
        if col in vs.columns:
            parts.append(_agg_longitudinal_var(vs, "VSTESTDAY", col, f"vs_{nm}", ids, include_slope=True))
    # BMI & Relative weight change (cachexia signal!)
    wt_f = vs[["USUBJID", "VSTESTDAY", "WEIGHT"]].dropna().sort_values(["USUBJID", "VSTESTDAY"])
    ht_m = vs.groupby("USUBJID")["HEIGHT"].median().reindex(ids)
    vs_extra = pd.DataFrame(index=ids)
    vs_extra["vs_height_med"] = ht_m
    if not wt_f.empty:
        w0 = wt_f.groupby("USUBJID")["WEIGHT"].first().reindex(ids)
        w1 = wt_f.groupby("USUBJID")["WEIGHT"].last().reindex(ids)
        vs_extra["vs_wt_pct_chg"] = (w1 - w0) / w0.replace(0, np.nan)
        vs_extra["vs_wt_loss_5pct"] = (vs_extra["vs_wt_pct_chg"] <= -0.05).astype(np.float32)
        vs_extra["vs_bmi_first"] = w0 / ((ht_m / 100.0) ** 2).replace(0, np.nan)
        vs_extra["vs_bmi_last"] = w1 / ((ht_m / 100.0) ** 2).replace(0, np.nan)
    if "SYSBP" in vs.columns and "DIABP" in vs.columns:
        vs["PP"] = vs["SYSBP"] - vs["DIABP"]
        vs_extra["vs_pp_mean"] = vs.groupby("USUBJID")["PP"].mean().reindex(ids)
    parts.append(vs_extra)

    # 4. ECG: QTcF prolongation (ribociclib cardiotoxicity) & HR
    ecg = pd.read_csv(sub_dir / "ECG.csv")
    ecg = ecg[ecg["ECGDAY"] <= max_day].copy()
    for col, nm in [("QTCFTIME", "qtcf"), ("EGHEARTRAT", "eghr"), ("QTINTERV", "qt")]:
        if col in ecg.columns:
            parts.append(_agg_longitudinal_var(ecg, "ECGDAY", col, f"ecg_{nm}", ids, include_slope=False))

    # 5. Quality of Life Questionnaires (QS1, QS2)
    qs1 = pd.read_csv(sub_dir / "QS1.csv")
    qs1 = qs1[qs1["QSDAY"] <= max_day].copy()
    for col in ("SCORE1", "SCORE2", "SCORE3"):
        if col in qs1.columns:
            parts.append(_agg_longitudinal_var(qs1, "QSDAY", col, f"qs1_{col.lower()}", ids, include_slope=False))
    qs2 = pd.read_csv(sub_dir / "QS2.csv")
    qs2 = qs2[qs2["QSDAY"] <= max_day].copy()
    for col in ("SCORE4", "SCORE5"):
        if col in qs2.columns:
            parts.append(_agg_longitudinal_var(qs2, "QSDAY", col, f"qs2_{col.lower()}", ids, include_slope=False))

    # 6. Prior therapies (PriorMED, PriorRAD, PriorSUR) — static pre-baseline history (no max_day leak!)
    pmed = pd.read_csv(sub_dir / "PriorMED.csv")
    pmed_f = pd.DataFrame(index=ids)
    pmed_f["pmed_n"] = pmed.groupby("USUBJID").size().reindex(ids).fillna(0.0)
    pmed_f["pmed_n_uniq_drug"] = pmed.groupby("USUBJID")["PTMEDNAM"].nunique().reindex(ids).fillna(0.0)
    pmed_f["pmed_last_end_day"] = pmed.groupby("USUBJID")["PTMEDENDDAY"].max().reindex(ids)
    pmed_f["pmed_first_start_day"] = pmed.groupby("USUBJID")["PTMEDSTARTDAY"].min().reindex(ids)
    pmed_f["pmed_dur_max"] = (pmed["PTMEDENDDAY"] - pmed["PTMEDSTARTDAY"]).groupby(pmed["USUBJID"]).max().reindex(ids)
    pmed_f["pmed_reas_prog"] = (pmed["PTMEDREAS"] == 1.0).groupby(pmed["USUBJID"]).sum().reindex(ids).fillna(0.0)
    pmed_f["pmed_set_max"] = pmed.groupby("USUBJID")["PTMEDSET"].max().reindex(ids)
    parts.append(pmed_f)

    prad = pd.read_csv(sub_dir / "PriorRAD.csv")
    prad_f = pd.DataFrame(index=ids)
    prad_f["prad_n"] = prad.groupby("USUBJID").size().reindex(ids).fillna(0.0)
    prad_f["prad_last_end_day"] = prad.groupby("USUBJID")["RADIOENDDAY"].max().reindex(ids)
    prad_f["prad_set_max"] = prad.groupby("USUBJID")["RADIOSET"].max().reindex(ids)
    parts.append(prad_f)

    psur = pd.read_csv(sub_dir / "PriorSUR.csv")
    psur_f = pd.DataFrame(index=ids)
    psur_f["psur_n"] = psur.groupby("USUBJID").size().reindex(ids).fillna(0.0)
    psur_f["psur_last_day"] = psur.groupby("USUBJID")["SURGERYDAY"].max().reindex(ids)
    psur_f["psur_residis_max"] = psur.groupby("USUBJID")["SURGERYRESIDIS"].max().reindex(ids)
    parts.append(psur_f)

    out = pd.concat(parts, axis=1)
    # Replace inf with nan
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def build_features_v2(
    data_dir: str | Path,
    split: str = "train",
    max_day: float = 99.0,
) -> pd.DataFrame:
    """Champion v2 domain-invariant clinical & compact longitudinal features (p=97).

    Eliminates 263 noisy raw sparse MedDRA/ATC codes and fragile ECG/QS visit artifacts,
    cleans known missing codes (HISTGRAD=99, ETHNIC=97/98, SURGERYRESIDIS=98/99),
    engineers oncology timeline / DFI / relapse-velocity / metastatic-pattern features,
    and keeps only high-SNR compact ECOG (4) + Vital Signs (5) summaries.
    """
    data_dir = Path(data_dir)
    main = pd.read_csv(data_dir / f"{split}.csv").set_index("USUBJID")
    sub_dir = data_dir / split
    ids = main.index

    code_pfx = ("MHHLG", "MHSOC", "CMATC", "SAEHLG", "SAESOC", "CTCHLG", "CTCSOC")
    drop_raw = {"PROGRESS", "PROGRESSDAY", "STUDYTYPE", "THERAPY5"}
    keep_raw = [
        c for c in main.columns
        if c not in drop_raw and not any(c.startswith(p) for p in code_pfx)
    ]
    X = main[keep_raw].copy()

    if "HISTGRAD" in X.columns:
        X["HISTGRAD"] = X["HISTGRAD"].replace(99.0, np.nan)
    if "ETHNIC" in X.columns:
        X["ETHNIC_known"] = (~X["ETHNIC"].isin([97, 98])).astype(np.float32)
        X["ETHNIC"] = X["ETHNIC"].replace([97, 98], np.nan)

    dfi = (-X["STAGEINITDAY"]).clip(lower=0.0)
    X["dfi_log1p"] = np.log1p(dfi)
    X["de_novo_meta"] = ((X["STAGEINIT"] == 8.0) | (dfi <= 90.0)).astype(np.float32)
    X["stage_jump"] = X["STAGEBSL"] - X["STAGEINIT"]
    X["relapsed_early"] = ((X["STAGEINIT"] < 8.0) & (X["STAGEBSL"] == 8.0)).astype(np.float32)

    meta_cols = [f"METALOC{i}" for i in range(1, 7) if f"METALOC{i}" in X.columns]
    X["meta_site_count"] = X[meta_cols].fillna(0).sum(axis=1)
    X["bone_only"] = ((X["METALOC2"] == 1) & (X["meta_site_count"] == 1)).astype(np.float32)
    X["liver_plus_multi"] = ((X["METALOC4"] == 1) & (X["meta_site_count"] >= 2)).astype(np.float32)
    X["pr_neg"] = (X["RECSTATUS2"] == 0.0).astype(np.float32)
    X["tox_total"] = X["SAECOUNT"].fillna(0) + X["CTCCOUNT"].fillna(0)
    X["aeacnrib_mod"] = X["AEACNRIB"].notna().astype(np.float32)
    X["aeacnrib_code"] = X["AEACNRIB"].fillna(0.0)

    for pfx in code_pfx:
        cols = [c for c in main.columns if c.startswith(pfx)]
        X[f"{pfx}_nnz"] = (main[cols].fillna(0) > 0).sum(axis=1) if cols else 0.0

    parts = [X]

    pmed = pd.read_csv(sub_dir / "PriorMED.csv")
    if not pmed.empty:
        pmed = pmed[pmed["PTMEDSTARTDAY"].isna() | (pmed["PTMEDSTARTDAY"] <= max_day)].copy()
        pmed["end_clip"] = pmed["PTMEDENDDAY"].clip(upper=max_day)
    else:
        for c in pmed.columns:
            if c != "USUBJID":
                pmed[c] = pd.Series(dtype=np.float64)
        pmed["end_clip"] = pd.Series(dtype=np.float64)
    pm = pd.DataFrame(index=ids)
    pm["pmed_n"] = pmed.groupby("USUBJID").size().reindex(ids).fillna(0.0)
    pm["pmed_n_uniq"] = pmed.groupby("USUBJID")["PTMEDNAM"].nunique().reindex(ids).fillna(0.0)
    pm["pmed_has_any"] = (pm["pmed_n"] > 0).astype(np.float32)
    p_start = pmed.groupby("USUBJID")["PTMEDSTARTDAY"].min().reindex(ids)
    p_end = pmed.groupby("USUBJID")["end_clip"].max().reindex(ids)
    pm["pmed_first_start_day"] = p_start
    pm["pmed_last_end_day"] = p_end
    pm["pmed_first_start_log"] = np.log1p((-p_start).clip(lower=0.0))
    pm["pmed_last_end_log"] = np.log1p((-p_end).clip(lower=0.0))
    dur = (pmed["end_clip"] - pmed["PTMEDSTARTDAY"]).clip(lower=0.0)
    pm["pmed_dur_max_log"] = np.log1p(dur.groupby(pmed["USUBJID"]).max().reindex(ids))
    pm["pmed_dur_sum_log"] = np.log1p(dur.groupby(pmed["USUBJID"]).sum().reindex(ids))
    pm["pmed_reas_prog"] = (pmed["PTMEDREAS"] == 1.0).groupby(pmed["USUBJID"]).sum().reindex(ids).fillna(0.0)
    pm["pmed_set_max"] = pmed.groupby("USUBJID")["PTMEDSET"].max().reindex(ids)
    pm["pmed_has_meta_set"] = (pmed["PTMEDSET"] == 3.0).groupby(pmed["USUBJID"]).sum().reindex(ids).fillna(0.0).gt(0).astype(np.float32)
    pm["pmed_has_neo_set"] = (pmed["PTMEDSET"] == 2.0).groupby(pmed["USUBJID"]).sum().reindex(ids).fillna(0.0).gt(0).astype(np.float32)
    pm["pmed_bresp_worst"] = pmed.groupby("USUBJID")["PTMEDBRESP"].max().reindex(ids)
    for dcode in (1, 2, 3, 4, 5):
        pm[f"pmed_drug_{dcode}"] = (pmed["PTMEDNAM"] == dcode).groupby(pmed["USUBJID"]).sum().reindex(ids).fillna(0.0).gt(0).astype(np.float32)
    pm["pmed_tfi_ratio"] = (-p_end).clip(lower=0.0) / (dfi + 30.0)
    pm["pmed_relapse_lt1y"] = ((p_end > -365.0) & p_end.notna()).astype(np.float32)
    parts.append(pm)

    prad = pd.read_csv(sub_dir / "PriorRAD.csv")
    if not prad.empty:
        prad["end_clip"] = prad["RADIOENDDAY"].clip(upper=max_day)
    else:
        for c in prad.columns:
            if c != "USUBJID":
                prad[c] = pd.Series(dtype=np.float64)
        prad["end_clip"] = pd.Series(dtype=np.float64)
    pr = pd.DataFrame(index=ids)
    pr["prad_n"] = prad.groupby("USUBJID").size().reindex(ids).fillna(0.0)
    pr["prad_has_any"] = (pr["prad_n"] > 0).astype(np.float32)
    r_end = prad.groupby("USUBJID")["end_clip"].max().reindex(ids)
    r_start = prad.groupby("USUBJID")["RADIOSTARTDAY"].min().reindex(ids)
    pr["prad_last_end_day"] = r_end
    pr["prad_last_end_log"] = np.log1p((-r_end).clip(lower=0.0))
    pr["prad_first_start_log"] = np.log1p((-r_start).clip(lower=0.0))
    pr["prad_set_max"] = prad.groupby("USUBJID")["RADIOSET"].max().reindex(ids)
    pr["prad_palliative"] = (prad["RADIOSET"] == 3.0).groupby(prad["USUBJID"]).sum().reindex(ids).fillna(0.0).gt(0).astype(np.float32)
    for loc in (1, 2, 4, 6):
        pr[f"prad_loc_{loc}"] = (prad["RADIOLOC"] == loc).groupby(prad["USUBJID"]).sum().reindex(ids).fillna(0.0).gt(0).astype(np.float32)
    parts.append(pr)

    psur = pd.read_csv(sub_dir / "PriorSUR.csv")
    if not psur.empty:
        psur["residis_clean"] = psur["SURGERYRESIDIS"].replace([98.0, 99.0], np.nan)
    else:
        for c in psur.columns:
            if c != "USUBJID":
                psur[c] = pd.Series(dtype=np.float64)
        psur["residis_clean"] = pd.Series(dtype=np.float64)
    ps = pd.DataFrame(index=ids)
    ps["psur_n"] = psur.groupby("USUBJID").size().reindex(ids).fillna(0.0)
    ps["psur_has_any"] = (ps["psur_n"] > 0).astype(np.float32)
    s_last = psur.groupby("USUBJID")["SURGERYDAY"].max().reindex(ids)
    ps["psur_last_day"] = s_last
    ps["psur_last_log"] = np.log1p((-s_last).clip(lower=0.0))
    ps["psur_residis_pos"] = psur.groupby("USUBJID")["residis_clean"].max().reindex(ids)
    parts.append(ps)

    tl = pd.DataFrame(index=ids)
    any_last = pd.concat([p_end, r_end, s_last], axis=1).max(axis=1)
    any_first = pd.concat([p_start, r_start, s_last], axis=1).min(axis=1)
    tl["prior_any_last_day"] = any_last
    tl["prior_any_last_log"] = np.log1p((-any_last).clip(lower=0.0))
    tl["prior_any_first_log"] = np.log1p((-any_first).clip(lower=0.0))
    tl["prior_modalities"] = (pm["pmed_has_any"] + pr["prad_has_any"] + ps["psur_has_any"]).astype(np.float32)
    tl["prior_gap_from_init_log"] = np.log1p((any_last - X["STAGEINITDAY"]).clip(lower=0.0))
    parts.append(tl)

    ecog = pd.read_csv(sub_dir / "ECOG.csv")
    ecog = ecog[ecog["ECOGDAY"] <= max_day].sort_values(["USUBJID", "ECOGDAY"])
    fe = pd.DataFrame(index=ids)
    if not ecog.empty:
        g = ecog.groupby("USUBJID", sort=False)["ECOG"]
        fe["ecog_mean"] = g.mean().reindex(ids)
        fe["ecog_max"] = g.max().reindex(ids)
        fe["ecog_last"] = g.last().reindex(ids)
        fe["ecog_delta"] = (g.last() - g.first()).reindex(ids)
    else:
        for c in ("ecog_mean", "ecog_max", "ecog_last", "ecog_delta"):
            fe[c] = np.nan
    parts.append(fe)

    vs = pd.read_csv(sub_dir / "VS.csv")
    vs = vs[vs["VSTESTDAY"] <= max_day].sort_values(["USUBJID", "VSTESTDAY"])
    fv = pd.DataFrame(index=ids)
    if not vs.empty:
        vs["PP"] = vs["SYSBP"] - vs["DIABP"]
        fv["vs_pp_mean"] = vs.groupby("USUBJID")["PP"].mean().reindex(ids)
        fv["vs_sbp_mean"] = vs.groupby("USUBJID")["SYSBP"].mean().reindex(ids)
        fv["vs_hr_mean"] = vs.groupby("USUBJID")["HRTRATE"].mean().reindex(ids)
        wt = vs[["USUBJID", "VSTESTDAY", "WEIGHT"]].dropna()
        ht = vs.groupby("USUBJID")["HEIGHT"].median().reindex(ids)
        if not wt.empty:
            w0 = wt.groupby("USUBJID")["WEIGHT"].first().reindex(ids)
            w1 = wt.groupby("USUBJID")["WEIGHT"].last().reindex(ids)
            fv["vs_wt_pct_chg"] = (w1 - w0) / w0.replace(0, np.nan)
            fv["vs_bmi_last"] = w1 / ((ht / 100.0) ** 2).replace(0, np.nan)
        else:
            fv["vs_wt_pct_chg"] = np.nan
            fv["vs_bmi_last"] = np.nan
    else:
        for c in ("vs_pp_mean", "vs_sbp_mean", "vs_hr_mean", "vs_wt_pct_chg", "vs_bmi_last"):
            fv[c] = np.nan
    parts.append(fv)

    out = pd.concat(parts, axis=1).replace([np.inf, -np.inf], np.nan)
    return out.astype(np.float32)


# Deterministic schema constants derived from train.csv (freq >= 25 after CDISC sentinel cleaning)
_V3_SENTINELS = (97.0, 98.0, 99.0)
_V3_MAIN_CODE_COLS = (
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
)
_V3_ETHNIC_CODES = (1,)
_V3_AEACNRIB_CODES = (1, 2)


def _clean_cdisc_sentinels(df: pd.DataFrame, cols: tuple[str, ...]) -> None:
    """In-place replacement of CDISC unknown sentinel codes (97, 98, 99) with NaN on code columns."""
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").replace(list(_V3_SENTINELS), np.nan)


def build_features_v3(
    data_dir: str | Path,
    split: str = "train",
    max_day: float = 99.0,
) -> pd.DataFrame:
    """H006 domain-invariant clinical feature set v3.

    Refines v2 by:
      (a) Cleaning CDISC unknown sentinels [97, 98, 99] -> NaN across code/ordinal columns
          before aggregation (never touching dates/counts/continuous columns).
      (b) Removing linear ordering assumption on nominal multi-category variables (ETHNIC,
          AEACNRIB) via deterministic train-fixed one-hot indicators (freq >= 25) while
          retaining ETHNIC_known, aeacnrib_mod, histgrad_known and dropping raw integer codes.
      (c) Conditional de-novo vs relapsed DFI decomposition (NaN for de-novo patients so
          observed-only preprocessors map them cleanly to neutral 0.0).
      (d) PriorMED resistance & bucketed TFI indicators + intensity rate.
      (e) Metastatic phenotype interactions and time-normalized longitudinal velocity
          (all ECOG/VS features strictly prefixed with `ecog_`/`vs_`; ECG/QS excluded).
    """
    data_dir = Path(data_dir)
    main = pd.read_csv(data_dir / f"{split}.csv").set_index("USUBJID")
    sub_dir = data_dir / split
    ids = main.index

    code_pfx = ("MHHLG", "MHSOC", "CMATC", "SAEHLG", "SAESOC", "CTCHLG", "CTCSOC")
    drop_raw = {"PROGRESS", "PROGRESSDAY", "STUDYTYPE", "THERAPY5"}
    keep_raw = [
        c for c in main.columns
        if c not in drop_raw and not any(c.startswith(p) for p in code_pfx)
    ]
    X = main[keep_raw].copy()

    # (a) CDISC sentinel cleaning on code/categorical/ordinal columns in main
    _clean_cdisc_sentinels(X, _V3_MAIN_CODE_COLS)

    # (b) Nominal multi-category one-hot indicators + known flags; drop raw nominal integer codes
    if "ETHNIC" in X.columns:
        X["ETHNIC_known"] = X["ETHNIC"].notna().astype(np.float32)
        for k in _V3_ETHNIC_CODES:
            X[f"ethnic_c{k}"] = (X["ETHNIC"] == float(k)).astype(np.float32)
    else:
        X["ETHNIC_known"] = np.float32(0.0)
        for k in _V3_ETHNIC_CODES:
            X[f"ethnic_c{k}"] = np.float32(0.0)

    if "HISTGRAD" in X.columns:
        X["histgrad_known"] = X["HISTGRAD"].notna().astype(np.float32)
    else:
        X["histgrad_known"] = np.float32(0.0)

    if "AEACNRIB" in X.columns:
        X["aeacnrib_mod"] = X["AEACNRIB"].notna().astype(np.float32)
        for k in _V3_AEACNRIB_CODES:
            X[f"aeacnrib_c{k}"] = (X["AEACNRIB"] == float(k)).astype(np.float32)
    else:
        X["aeacnrib_mod"] = np.float32(0.0)
        for k in _V3_AEACNRIB_CODES:
            X[f"aeacnrib_c{k}"] = np.float32(0.0)

    X = X.drop(columns=[c for c in ("ETHNIC", "AEACNRIB", "aeacnrib_code") if c in X.columns])

    # (c) de-novo vs relapsed conditional DFI decomposition
    dfi = (-pd.to_numeric(X["STAGEINITDAY"], errors="coerce")).clip(lower=0.0)
    X["dfi_log1p"] = np.log1p(dfi)
    X["de_novo_meta"] = ((X["STAGEINIT"] == 8.0) | (dfi <= 90.0)).astype(np.float32)
    X["stage_jump"] = X["STAGEBSL"] - X["STAGEINIT"]
    X["relapsed_early"] = ((X["STAGEINIT"] < 8.0) & (X["STAGEBSL"] == 8.0)).astype(np.float32)
    relapsed_met = ((X["STAGEINIT"] < 8.0) & (dfi > 90.0)).astype(np.float32)
    X["relapsed_met"] = relapsed_met
    X["relapsed_dfi_log"] = np.where(relapsed_met > 0.5, np.log1p(dfi), np.nan)
    X["relapse_within_2y"] = ((relapsed_met > 0.5) & (dfi <= 730.0)).astype(np.float32)
    X["relapse_gt_5y"] = ((relapsed_met > 0.5) & (dfi > 1825.0)).astype(np.float32)

    meta_cols = [f"METALOC{i}" for i in range(1, 7) if f"METALOC{i}" in X.columns]
    X["meta_site_count"] = X[meta_cols].fillna(0).sum(axis=1)
    X["bone_only"] = ((X["METALOC2"] == 1) & (X["meta_site_count"] == 1)).astype(np.float32)
    X["liver_plus_multi"] = ((X["METALOC4"] == 1) & (X["meta_site_count"] >= 2)).astype(np.float32)
    X["pr_neg"] = (X["RECSTATUS2"] == 0.0).astype(np.float32)
    X["tox_total"] = X["SAECOUNT"].fillna(0) + X["CTCCOUNT"].fillna(0)

    for pfx in code_pfx:
        cols = [c for c in main.columns if c.startswith(pfx)]
        X[f"{pfx}_nnz"] = (main[cols].fillna(0) > 0).sum(axis=1) if cols else 0.0

    parts = [X]

    # (d) PriorMED (<= max_day filter + CDISC sentinel cleaning before aggregation)
    pmed = pd.read_csv(sub_dir / "PriorMED.csv")
    if not pmed.empty:
        pmed["PTMEDSTARTDAY"] = pd.to_numeric(pmed["PTMEDSTARTDAY"], errors="coerce")
        pmed["PTMEDENDDAY"] = pd.to_numeric(pmed["PTMEDENDDAY"], errors="coerce")
        pmed = pmed[pmed["PTMEDSTARTDAY"].isna() | (pmed["PTMEDSTARTDAY"] <= max_day)].copy()
        _clean_cdisc_sentinels(pmed, ("PTMEDBRESP", "PTMEDSET", "PTMEDREAS"))
        pmed["end_clip"] = pmed["PTMEDENDDAY"].clip(upper=max_day)
    else:
        for c in ("PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDBRESP", "PTMEDSET", "PTMEDREAS", "PTMEDNAM"):
            if c in pmed.columns:
                pmed[c] = pd.Series(dtype=np.float64)
        pmed["end_clip"] = pd.Series(dtype=np.float64)

    pm = pd.DataFrame(index=ids)
    pm["pmed_n"] = pmed.groupby("USUBJID").size().reindex(ids).fillna(0.0).astype(np.float64)
    pm["pmed_n_uniq"] = pmed.groupby("USUBJID")["PTMEDNAM"].nunique().reindex(ids).fillna(0.0).astype(np.float64)
    pm["pmed_has_any"] = (pm["pmed_n"] > 0).astype(np.float32)
    p_start = pmed.groupby("USUBJID")["PTMEDSTARTDAY"].min().reindex(ids).astype(np.float64)
    p_end = pmed.groupby("USUBJID")["end_clip"].max().reindex(ids).astype(np.float64)
    pm["pmed_first_start_day"] = p_start
    pm["pmed_last_end_day"] = p_end
    pm["pmed_first_start_log"] = np.log1p((-p_start).clip(lower=0.0))
    pm["pmed_last_end_log"] = np.log1p((-p_end).clip(lower=0.0))
    dur = (pmed["end_clip"] - pmed["PTMEDSTARTDAY"]).clip(lower=0.0)
    pm["pmed_dur_max_log"] = np.log1p(dur.groupby(pmed["USUBJID"]).max().reindex(ids).astype(np.float64))
    pm["pmed_dur_sum_log"] = np.log1p(dur.groupby(pmed["USUBJID"]).sum().reindex(ids).astype(np.float64))
    pm["pmed_reas_prog"] = (pmed["PTMEDREAS"] == 1.0).groupby(pmed["USUBJID"]).sum().reindex(ids).fillna(0.0).astype(np.float64)
    pm["pmed_set_max"] = pmed.groupby("USUBJID")["PTMEDSET"].max().reindex(ids).astype(np.float64)
    pm["pmed_has_meta_set"] = (pmed["PTMEDSET"] == 3.0).groupby(pmed["USUBJID"]).sum().reindex(ids).fillna(0.0).gt(0).astype(np.float32)
    pm["pmed_has_neo_set"] = (pmed["PTMEDSET"] == 2.0).groupby(pmed["USUBJID"]).sum().reindex(ids).fillna(0.0).gt(0).astype(np.float32)
    pm["pmed_bresp_worst"] = pmed.groupby("USUBJID")["PTMEDBRESP"].max().reindex(ids).astype(np.float64)
    for dcode in (1, 2, 3, 4, 5):
        pm[f"pmed_drug_{dcode}"] = (pmed["PTMEDNAM"] == dcode).groupby(pmed["USUBJID"]).sum().reindex(ids).fillna(0.0).gt(0).astype(np.float32)
    pm["pmed_tfi_ratio"] = (-p_end).clip(lower=0.0) / (dfi + 30.0)
    pm["pmed_relapse_lt1y"] = ((p_end > -365.0) & p_end.notna()).astype(np.float32)
    pm["pmed_tfi_lt6m"] = ((p_end >= -180.0) & p_end.notna()).astype(np.float32)
    pm["pmed_tfi_gt2y"] = ((p_end < -730.0) & p_end.notna()).astype(np.float32)
    pm["pmed_meta_prog"] = (
        ((pmed["PTMEDSET"] == 3.0) & (pmed["PTMEDREAS"] == 1.0))
        .groupby(pmed["USUBJID"]).sum().reindex(ids).fillna(0.0).gt(0).astype(np.float32)
    )
    pm["pmed_bresp_pd"] = (
        (pmed["PTMEDBRESP"] == 4.0)
        .groupby(pmed["USUBJID"]).sum().reindex(ids).fillna(0.0).gt(0).astype(np.float32)
    )
    pm["pmed_lines_rate"] = np.where(
        pm["pmed_has_any"] > 0.5,
        np.log1p(pm["pmed_n"] / ((dfi / 365.25) + 0.5)),
        np.nan,
    )
    parts.append(pm)

    # PriorRAD (CDISC sentinel cleaning before aggregation)
    prad = pd.read_csv(sub_dir / "PriorRAD.csv")
    if not prad.empty:
        prad["RADIOSTARTDAY"] = pd.to_numeric(prad["RADIOSTARTDAY"], errors="coerce")
        prad["RADIOENDDAY"] = pd.to_numeric(prad["RADIOENDDAY"], errors="coerce")
        _clean_cdisc_sentinels(prad, ("RADIOSET", "RADIOLOC"))
        prad["end_clip"] = prad["RADIOENDDAY"].clip(upper=max_day)
    else:
        for c in ("RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"):
            if c in prad.columns:
                prad[c] = pd.Series(dtype=np.float64)
        prad["end_clip"] = pd.Series(dtype=np.float64)
    pr = pd.DataFrame(index=ids)
    pr["prad_n"] = prad.groupby("USUBJID").size().reindex(ids).fillna(0.0).astype(np.float64)
    pr["prad_has_any"] = (pr["prad_n"] > 0).astype(np.float32)
    r_end = prad.groupby("USUBJID")["end_clip"].max().reindex(ids).astype(np.float64)
    r_start = prad.groupby("USUBJID")["RADIOSTARTDAY"].min().reindex(ids).astype(np.float64)
    pr["prad_last_end_day"] = r_end
    pr["prad_last_end_log"] = np.log1p((-r_end).clip(lower=0.0))
    pr["prad_first_start_log"] = np.log1p((-r_start).clip(lower=0.0))
    pr["prad_set_max"] = prad.groupby("USUBJID")["RADIOSET"].max().reindex(ids).astype(np.float64)
    pr["prad_palliative"] = (prad["RADIOSET"] == 3.0).groupby(prad["USUBJID"]).sum().reindex(ids).fillna(0.0).gt(0).astype(np.float32)
    for loc in (1, 2, 4, 6):
        pr[f"prad_loc_{loc}"] = (prad["RADIOLOC"] == loc).groupby(prad["USUBJID"]).sum().reindex(ids).fillna(0.0).gt(0).astype(np.float32)
    parts.append(pr)

    # PriorSUR (CDISC sentinel cleaning [97, 98, 99] -> NaN before aggregation)
    psur = pd.read_csv(sub_dir / "PriorSUR.csv")
    if not psur.empty:
        psur["SURGERYDAY"] = pd.to_numeric(psur["SURGERYDAY"], errors="coerce")
        _clean_cdisc_sentinels(psur, ("SURGERYRESIDIS",))
    else:
        for c in ("SURGERYDAY", "SURGERYRESIDIS"):
            if c in psur.columns:
                psur[c] = pd.Series(dtype=np.float64)
    ps = pd.DataFrame(index=ids)
    ps["psur_n"] = psur.groupby("USUBJID").size().reindex(ids).fillna(0.0).astype(np.float64)
    ps["psur_has_any"] = (ps["psur_n"] > 0).astype(np.float32)
    s_last = psur.groupby("USUBJID")["SURGERYDAY"].max().reindex(ids).astype(np.float64)
    ps["psur_last_day"] = s_last
    ps["psur_last_log"] = np.log1p((-s_last).clip(lower=0.0))
    ps["psur_residis_pos"] = psur.groupby("USUBJID")["SURGERYRESIDIS"].max().reindex(ids).astype(np.float64)
    parts.append(ps)

    # (e) Prior timeline + metastatic phenotype interactions
    tl = pd.DataFrame(index=ids)
    any_last = pd.concat([p_end, r_end, s_last], axis=1).max(axis=1)
    any_first = pd.concat([p_start, r_start, s_last], axis=1).min(axis=1)
    tl["prior_any_last_day"] = any_last
    tl["prior_any_last_log"] = np.log1p((-any_last).clip(lower=0.0))
    tl["prior_any_first_log"] = np.log1p((-any_first).clip(lower=0.0))
    tl["prior_modalities"] = (pm["pmed_has_any"] + pr["prad_has_any"] + ps["psur_has_any"]).astype(np.float32)
    tl["prior_gap_from_init_log"] = np.log1p((any_last - pd.to_numeric(X["STAGEINITDAY"], errors="coerce")).clip(lower=0.0))
    tl["prior_has_any"] = (tl["prior_modalities"] > 0).astype(np.float32)
    tl["liver_pretreated"] = ((X["METALOC4"] == 1.0) & (pm["pmed_has_any"] > 0.5)).astype(np.float32)
    parts.append(tl)

    # ECOG (all derived columns strictly prefixed with `ecog_`; NaN preserved when unobserved)
    ecog = pd.read_csv(sub_dir / "ECOG.csv")
    if not ecog.empty:
        ecog["ECOGDAY"] = pd.to_numeric(ecog["ECOGDAY"], errors="coerce")
        ecog["ECOG"] = pd.to_numeric(ecog["ECOG"], errors="coerce")
        ecog = ecog[ecog["ECOGDAY"] <= max_day].sort_values(["USUBJID", "ECOGDAY"])
    fe = pd.DataFrame(index=ids)
    if not ecog.empty:
        g = ecog.groupby("USUBJID", sort=False)["ECOG"]
        fe["ecog_mean"] = g.mean().reindex(ids).astype(np.float64)
        fe["ecog_max"] = g.max().reindex(ids).astype(np.float64)
        fe["ecog_last"] = g.last().reindex(ids).astype(np.float64)
        fe["ecog_delta"] = (g.last() - g.first()).reindex(ids).astype(np.float64)
        fe["ecog_ge1_last"] = np.where(
            fe["ecog_last"].notna(), (fe["ecog_last"] >= 1.0).astype(np.float32), np.nan
        )
    else:
        for c in ("ecog_mean", "ecog_max", "ecog_last", "ecog_delta", "ecog_ge1_last"):
            fe[c] = np.nan
    parts.append(fe)

    # VS (all derived columns strictly prefixed with `vs_`; time-normalized weight velocity & shock index)
    vs = pd.read_csv(sub_dir / "VS.csv")
    if not vs.empty:
        for c in ("VSTESTDAY", "SYSBP", "DIABP", "HRTRATE", "WEIGHT", "HEIGHT"):
            if c in vs.columns:
                vs[c] = pd.to_numeric(vs[c], errors="coerce")
        vs = vs[vs["VSTESTDAY"] <= max_day].sort_values(["USUBJID", "VSTESTDAY"])
    fv = pd.DataFrame(index=ids)
    if not vs.empty:
        vs["PP"] = vs["SYSBP"] - vs["DIABP"]
        fv["vs_pp_mean"] = vs.groupby("USUBJID")["PP"].mean().reindex(ids).astype(np.float64)
        fv["vs_sbp_mean"] = vs.groupby("USUBJID")["SYSBP"].mean().reindex(ids).astype(np.float64)
        fv["vs_hr_mean"] = vs.groupby("USUBJID")["HRTRATE"].mean().reindex(ids).astype(np.float64)
        shock = vs["HRTRATE"] / vs["SYSBP"].replace(0, np.nan)
        fv["vs_shock_mean"] = shock.groupby(vs["USUBJID"]).mean().reindex(ids).astype(np.float64)

        wt = vs[["USUBJID", "VSTESTDAY", "WEIGHT"]].dropna()
        ht = vs.groupby("USUBJID")["HEIGHT"].median().reindex(ids).astype(np.float64)
        if not wt.empty:
            g_wt = wt.groupby("USUBJID", sort=False)
            w0 = g_wt["WEIGHT"].first().reindex(ids).astype(np.float64)
            w1 = g_wt["WEIGHT"].last().reindex(ids).astype(np.float64)
            t0 = g_wt["VSTESTDAY"].first().reindex(ids).astype(np.float64)
            t1 = g_wt["VSTESTDAY"].last().reindex(ids).astype(np.float64)
            fv["vs_wt_pct_chg"] = (w1 - w0) / w0.replace(0, np.nan)
            fv["vs_bmi_last"] = w1 / ((ht / 100.0) ** 2).replace(0, np.nan)

            has_wt = w0.notna() & w1.notna() & t0.notna() & t1.notna()
            dt = t1 - t0
            rate = np.full(len(ids), np.nan, dtype=np.float64)
            valid_multi = (has_wt & (dt > 0) & (w0 > 0)).to_numpy()
            valid_single = (has_wt & (dt == 0)).to_numpy()
            rate[valid_multi] = (
                ((w1.to_numpy()[valid_multi] - w0.to_numpy()[valid_multi]) / w0.to_numpy()[valid_multi])
                / np.maximum(dt.to_numpy()[valid_multi], 14.0)
                * 30.0
            )
            rate[valid_single] = 0.0
            fv["vs_wt_rate30"] = rate
        else:
            fv["vs_wt_pct_chg"] = np.nan
            fv["vs_bmi_last"] = np.nan
            fv["vs_wt_rate30"] = np.nan
    else:
        for c in (
            "vs_pp_mean",
            "vs_sbp_mean",
            "vs_hr_mean",
            "vs_shock_mean",
            "vs_wt_pct_chg",
            "vs_bmi_last",
            "vs_wt_rate30",
        ):
            fv[c] = np.nan
    parts.append(fv)

    out = pd.concat(parts, axis=1).replace([np.inf, -np.inf], np.nan)
    return out.astype(np.float32)


def build_features_v3_tree(
    data_dir: str | Path,
    split: str = "train",
    max_day: float = 99.0,
    velocity_prior_days: float = 30.0,
) -> pd.DataFrame:
    """H009/H008 sentinel-cleaned continuous tree-only feature view (p=101, float32).

    Preserves the compact 97-column skeleton of build_features_v2 (avoiding binary dummy
    dilution under tree colsample_bytree=0.35), cleans CDISC unknown sentinels [97, 98, 99]
    to NaN before derived features and prior-therapy aggregations, retains cleaned raw
    ETHNIC/AEACNRIB for native tree NaN branching, and appends exactly 4 continuous ratios:
      - relapsed_dfi_log
      - pmed_lines_rate
      - vs_shock_mean
      - vs_wt_rate30 (Empirical-Bayes damped by velocity_prior_days when > 0)
    Excludes all ECG/QS columns identically (CV_no_qsecg == CV_reg).
    """
    data_dir = Path(data_dir)
    main = pd.read_csv(data_dir / f"{split}.csv").set_index("USUBJID")
    sub_dir = data_dir / split
    ids = main.index

    code_pfx = ("MHHLG", "MHSOC", "CMATC", "SAEHLG", "SAESOC", "CTCHLG", "CTCSOC")
    drop_raw = {"PROGRESS", "PROGRESSDAY", "STUDYTYPE", "THERAPY5"}
    keep_raw = [
        c for c in main.columns
        if c not in drop_raw and not any(c.startswith(p) for p in code_pfx)
    ]
    X = main[keep_raw].copy()

    # Clean CDISC unknown sentinels [97, 98, 99] -> NaN BEFORE derived features;
    # keep ETHNIC & AEACNRIB as cleaned NaN-bearing columns for native tree missingness routing.
    _clean_cdisc_sentinels(X, _V3_MAIN_CODE_COLS)

    if "ETHNIC" in X.columns:
        X["ETHNIC_known"] = X["ETHNIC"].notna().astype(np.float32)
    else:
        X["ETHNIC_known"] = np.float32(0.0)

    dfi = (-pd.to_numeric(X["STAGEINITDAY"], errors="coerce")).clip(lower=0.0)
    X["dfi_log1p"] = np.log1p(dfi)
    X["de_novo_meta"] = ((X["STAGEINIT"] == 8.0) | (dfi <= 90.0)).astype(np.float32)
    X["stage_jump"] = X["STAGEBSL"] - X["STAGEINIT"]
    X["relapsed_early"] = ((X["STAGEINIT"] < 8.0) & (X["STAGEBSL"] == 8.0)).astype(np.float32)

    meta_cols = [f"METALOC{i}" for i in range(1, 7) if f"METALOC{i}" in X.columns]
    X["meta_site_count"] = X[meta_cols].fillna(0).sum(axis=1)
    X["bone_only"] = ((X["METALOC2"] == 1) & (X["meta_site_count"] == 1)).astype(np.float32)
    X["liver_plus_multi"] = ((X["METALOC4"] == 1) & (X["meta_site_count"] >= 2)).astype(np.float32)
    X["pr_neg"] = (X["RECSTATUS2"] == 0.0).astype(np.float32)
    X["tox_total"] = X["SAECOUNT"].fillna(0) + X["CTCCOUNT"].fillna(0)
    if "AEACNRIB" in X.columns:
        X["aeacnrib_mod"] = X["AEACNRIB"].notna().astype(np.float32)
        X["aeacnrib_code"] = X["AEACNRIB"].fillna(0.0)
    else:
        X["aeacnrib_mod"] = np.float32(0.0)
        X["aeacnrib_code"] = np.float32(0.0)

    for pfx in code_pfx:
        cols = [c for c in main.columns if c.startswith(pfx)]
        X[f"{pfx}_nnz"] = (main[cols].fillna(0) > 0).sum(axis=1) if cols else 0.0

    # Continuous conditional relapsed DFI (+1 col)
    relapsed_met = (X["STAGEINIT"] < 8.0) & (dfi > 90.0)
    X["relapsed_dfi_log"] = np.where(relapsed_met, np.log1p(dfi), np.nan)

    parts = [X]

    # PriorMED: max_day filter + CDISC sentinel cleaning BEFORE aggregation + pmed_lines_rate (+1 col)
    pmed = pd.read_csv(sub_dir / "PriorMED.csv")
    if not pmed.empty:
        pmed["PTMEDSTARTDAY"] = pd.to_numeric(pmed["PTMEDSTARTDAY"], errors="coerce")
        pmed["PTMEDENDDAY"] = pd.to_numeric(pmed["PTMEDENDDAY"], errors="coerce")
        pmed = pmed[pmed["PTMEDSTARTDAY"].isna() | (pmed["PTMEDSTARTDAY"] <= max_day)].copy()
        _clean_cdisc_sentinels(pmed, ("PTMEDBRESP", "PTMEDSET", "PTMEDREAS"))
        pmed["end_clip"] = pmed["PTMEDENDDAY"].clip(upper=max_day)
    else:
        for c in ("PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDBRESP", "PTMEDSET", "PTMEDREAS", "PTMEDNAM"):
            if c in pmed.columns:
                pmed[c] = pd.Series(dtype=np.float64)
        pmed["end_clip"] = pd.Series(dtype=np.float64)

    pm = pd.DataFrame(index=ids)
    pm["pmed_n"] = pmed.groupby("USUBJID").size().reindex(ids).fillna(0.0).astype(np.float64)
    pm["pmed_n_uniq"] = pmed.groupby("USUBJID")["PTMEDNAM"].nunique().reindex(ids).fillna(0.0).astype(np.float64)
    pm["pmed_has_any"] = (pm["pmed_n"] > 0).astype(np.float32)
    p_start = pmed.groupby("USUBJID")["PTMEDSTARTDAY"].min().reindex(ids).astype(np.float64)
    p_end = pmed.groupby("USUBJID")["end_clip"].max().reindex(ids).astype(np.float64)
    pm["pmed_first_start_day"] = p_start
    pm["pmed_last_end_day"] = p_end
    pm["pmed_first_start_log"] = np.log1p((-p_start).clip(lower=0.0))
    pm["pmed_last_end_log"] = np.log1p((-p_end).clip(lower=0.0))
    dur = (pmed["end_clip"] - pmed["PTMEDSTARTDAY"]).clip(lower=0.0)
    pm["pmed_dur_max_log"] = np.log1p(dur.groupby(pmed["USUBJID"]).max().reindex(ids).astype(np.float64))
    pm["pmed_dur_sum_log"] = np.log1p(dur.groupby(pmed["USUBJID"]).sum().reindex(ids).astype(np.float64))
    pm["pmed_reas_prog"] = (pmed["PTMEDREAS"] == 1.0).groupby(pmed["USUBJID"]).sum().reindex(ids).fillna(0.0).astype(np.float64)
    pm["pmed_set_max"] = pmed.groupby("USUBJID")["PTMEDSET"].max().reindex(ids).astype(np.float64)
    pm["pmed_has_meta_set"] = (pmed["PTMEDSET"] == 3.0).groupby(pmed["USUBJID"]).sum().reindex(ids).fillna(0.0).gt(0).astype(np.float32)
    pm["pmed_has_neo_set"] = (pmed["PTMEDSET"] == 2.0).groupby(pmed["USUBJID"]).sum().reindex(ids).fillna(0.0).gt(0).astype(np.float32)
    pm["pmed_bresp_worst"] = pmed.groupby("USUBJID")["PTMEDBRESP"].max().reindex(ids).astype(np.float64)
    for dcode in (1, 2, 3, 4, 5):
        pm[f"pmed_drug_{dcode}"] = (pmed["PTMEDNAM"] == dcode).groupby(pmed["USUBJID"]).sum().reindex(ids).fillna(0.0).gt(0).astype(np.float32)
    pm["pmed_tfi_ratio"] = (-p_end).clip(lower=0.0) / (dfi + 30.0)
    pm["pmed_relapse_lt1y"] = ((p_end > -365.0) & p_end.notna()).astype(np.float32)
    pm["pmed_lines_rate"] = np.where(
        pm["pmed_has_any"] > 0.5,
        np.log1p(pm["pmed_n"] / ((dfi / 365.25) + 0.5)),
        np.nan,
    )
    parts.append(pm)

    # PriorRAD: CDISC sentinel cleaning BEFORE aggregation
    prad = pd.read_csv(sub_dir / "PriorRAD.csv")
    if not prad.empty:
        prad["RADIOSTARTDAY"] = pd.to_numeric(prad["RADIOSTARTDAY"], errors="coerce")
        prad["RADIOENDDAY"] = pd.to_numeric(prad["RADIOENDDAY"], errors="coerce")
        _clean_cdisc_sentinels(prad, ("RADIOSET", "RADIOLOC"))
        prad["end_clip"] = prad["RADIOENDDAY"].clip(upper=max_day)
    else:
        for c in ("RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"):
            if c in prad.columns:
                prad[c] = pd.Series(dtype=np.float64)
        prad["end_clip"] = pd.Series(dtype=np.float64)
    pr = pd.DataFrame(index=ids)
    pr["prad_n"] = prad.groupby("USUBJID").size().reindex(ids).fillna(0.0).astype(np.float64)
    pr["prad_has_any"] = (pr["prad_n"] > 0).astype(np.float32)
    r_end = prad.groupby("USUBJID")["end_clip"].max().reindex(ids).astype(np.float64)
    r_start = prad.groupby("USUBJID")["RADIOSTARTDAY"].min().reindex(ids).astype(np.float64)
    pr["prad_last_end_day"] = r_end
    pr["prad_last_end_log"] = np.log1p((-r_end).clip(lower=0.0))
    pr["prad_first_start_log"] = np.log1p((-r_start).clip(lower=0.0))
    pr["prad_set_max"] = prad.groupby("USUBJID")["RADIOSET"].max().reindex(ids).astype(np.float64)
    pr["prad_palliative"] = (prad["RADIOSET"] == 3.0).groupby(prad["USUBJID"]).sum().reindex(ids).fillna(0.0).gt(0).astype(np.float32)
    for loc in (1, 2, 4, 6):
        pr[f"prad_loc_{loc}"] = (prad["RADIOLOC"] == loc).groupby(prad["USUBJID"]).sum().reindex(ids).fillna(0.0).gt(0).astype(np.float32)
    parts.append(pr)

    # PriorSUR: CDISC sentinel cleaning [97, 98, 99] -> NaN BEFORE aggregation
    psur = pd.read_csv(sub_dir / "PriorSUR.csv")
    if not psur.empty:
        psur["SURGERYDAY"] = pd.to_numeric(psur["SURGERYDAY"], errors="coerce")
        _clean_cdisc_sentinels(psur, ("SURGERYRESIDIS",))
    else:
        for c in ("SURGERYDAY", "SURGERYRESIDIS"):
            if c in psur.columns:
                psur[c] = pd.Series(dtype=np.float64)
    ps = pd.DataFrame(index=ids)
    ps["psur_n"] = psur.groupby("USUBJID").size().reindex(ids).fillna(0.0).astype(np.float64)
    ps["psur_has_any"] = (ps["psur_n"] > 0).astype(np.float32)
    s_last = psur.groupby("USUBJID")["SURGERYDAY"].max().reindex(ids).astype(np.float64)
    ps["psur_last_day"] = s_last
    ps["psur_last_log"] = np.log1p((-s_last).clip(lower=0.0))
    ps["psur_residis_pos"] = psur.groupby("USUBJID")["SURGERYRESIDIS"].max().reindex(ids).astype(np.float64)
    parts.append(ps)

    # Timeline (5 cols, identical to v2)
    tl = pd.DataFrame(index=ids)
    any_last = pd.concat([p_end, r_end, s_last], axis=1).max(axis=1)
    any_first = pd.concat([p_start, r_start, s_last], axis=1).min(axis=1)
    tl["prior_any_last_day"] = any_last
    tl["prior_any_last_log"] = np.log1p((-any_last).clip(lower=0.0))
    tl["prior_any_first_log"] = np.log1p((-any_first).clip(lower=0.0))
    tl["prior_modalities"] = (pm["pmed_has_any"] + pr["prad_has_any"] + ps["psur_has_any"]).astype(np.float32)
    tl["prior_gap_from_init_log"] = np.log1p((any_last - pd.to_numeric(X["STAGEINITDAY"], errors="coerce")).clip(lower=0.0))
    parts.append(tl)

    # ECOG (4 cols, identical to v2, strictly prefixed with `ecog_`)
    ecog = pd.read_csv(sub_dir / "ECOG.csv")
    if not ecog.empty:
        ecog["ECOGDAY"] = pd.to_numeric(ecog["ECOGDAY"], errors="coerce")
        ecog["ECOG"] = pd.to_numeric(ecog["ECOG"], errors="coerce")
        ecog = ecog[ecog["ECOGDAY"] <= max_day].sort_values(["USUBJID", "ECOGDAY"])
    fe = pd.DataFrame(index=ids)
    if not ecog.empty:
        g = ecog.groupby("USUBJID", sort=False)["ECOG"]
        fe["ecog_mean"] = g.mean().reindex(ids).astype(np.float64)
        fe["ecog_max"] = g.max().reindex(ids).astype(np.float64)
        fe["ecog_last"] = g.last().reindex(ids).astype(np.float64)
        fe["ecog_delta"] = (g.last() - g.first()).reindex(ids).astype(np.float64)
    else:
        for c in ("ecog_mean", "ecog_max", "ecog_last", "ecog_delta"):
            fe[c] = np.nan
    parts.append(fe)

    # VS (7 cols: v2 5 cols + vs_shock_mean + vs_wt_rate30, strictly prefixed with `vs_`)
    vs = pd.read_csv(sub_dir / "VS.csv")
    if not vs.empty:
        for c in ("VSTESTDAY", "SYSBP", "DIABP", "HRTRATE", "WEIGHT", "HEIGHT"):
            if c in vs.columns:
                vs[c] = pd.to_numeric(vs[c], errors="coerce")
        vs = vs[vs["VSTESTDAY"] <= max_day].sort_values(["USUBJID", "VSTESTDAY"])
    fv = pd.DataFrame(index=ids)
    if not vs.empty:
        vs["PP"] = vs["SYSBP"] - vs["DIABP"]
        fv["vs_pp_mean"] = vs.groupby("USUBJID")["PP"].mean().reindex(ids).astype(np.float64)
        fv["vs_sbp_mean"] = vs.groupby("USUBJID")["SYSBP"].mean().reindex(ids).astype(np.float64)
        fv["vs_hr_mean"] = vs.groupby("USUBJID")["HRTRATE"].mean().reindex(ids).astype(np.float64)
        shock = vs["HRTRATE"] / vs["SYSBP"].replace(0, np.nan)
        fv["vs_shock_mean"] = shock.groupby(vs["USUBJID"]).mean().reindex(ids).astype(np.float64)

        wt = vs[["USUBJID", "VSTESTDAY", "WEIGHT"]].dropna()
        ht = vs.groupby("USUBJID")["HEIGHT"].median().reindex(ids).astype(np.float64)
        if not wt.empty:
            g_wt = wt.groupby("USUBJID", sort=False)
            w0 = g_wt["WEIGHT"].first().reindex(ids).astype(np.float64)
            w1 = g_wt["WEIGHT"].last().reindex(ids).astype(np.float64)
            t0 = g_wt["VSTESTDAY"].first().reindex(ids).astype(np.float64)
            t1 = g_wt["VSTESTDAY"].last().reindex(ids).astype(np.float64)
            fv["vs_wt_pct_chg"] = (w1 - w0) / w0.replace(0, np.nan)
            fv["vs_bmi_last"] = w1 / ((ht / 100.0) ** 2).replace(0, np.nan)

            has_wt = w0.notna() & w1.notna() & t0.notna() & t1.notna()
            dt = t1 - t0
            rate = np.full(len(ids), np.nan, dtype=np.float64)
            valid_multi = (has_wt & (dt > 0) & (w0 > 0)).to_numpy()
            valid_single = (has_wt & (dt == 0)).to_numpy()
            w0_arr = w0.to_numpy()
            w1_arr = w1.to_numpy()
            dt_arr = dt.to_numpy()
            if float(velocity_prior_days) > 0.0:
                rate[valid_multi] = (
                    ((w1_arr[valid_multi] - w0_arr[valid_multi]) / w0_arr[valid_multi])
                    * (30.0 / (dt_arr[valid_multi] + float(velocity_prior_days)))
                )
            else:
                rate[valid_multi] = (
                    ((w1_arr[valid_multi] - w0_arr[valid_multi]) / w0_arr[valid_multi])
                    / np.maximum(dt_arr[valid_multi], 14.0)
                    * 30.0
                )
            rate[valid_single] = 0.0
            fv["vs_wt_rate30"] = rate
        else:
            fv["vs_wt_pct_chg"] = np.nan
            fv["vs_bmi_last"] = np.nan
            fv["vs_wt_rate30"] = np.nan
    else:
        for c in (
            "vs_pp_mean",
            "vs_sbp_mean",
            "vs_hr_mean",
            "vs_shock_mean",
            "vs_wt_pct_chg",
            "vs_bmi_last",
            "vs_wt_rate30",
        ):
            fv[c] = np.nan
    parts.append(fv)

    out = pd.concat(parts, axis=1).replace([np.inf, -np.inf], np.nan)
    return out.astype(np.float32)
