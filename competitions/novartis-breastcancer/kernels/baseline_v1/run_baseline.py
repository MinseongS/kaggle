"""Self-contained Kaggle Code Competition submission script (Baseline v1).

4-model orthogonal survival ensemble (L2-Cox + XGB-Cox + CatBoost-Cox + LGB-Martingale)
trained on deterministic 5-fold x 3-repeat Stratified Survival CV, with within-STUDYTYPE
rank normalization for Domain-Stratified Harrell's C-index.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor


def find_data_dir() -> Path:
    candidates = [
        Path("/kaggle/input/novartis-breastcancer"),
        Path("/kaggle/input/competitions/novartis-breastcancer"),
        Path("data"),
    ]
    for p in candidates:
        if (p / "train.csv").exists() and (p / "test.csv").exists():
            return p
    # Fallback recursive search under /kaggle/input
    kroot = Path("/kaggle/input")
    if kroot.exists():
        for tc in kroot.rglob("train.csv"):
            if (tc.parent / "test.csv").exists():
                return tc.parent
    raise FileNotFoundError("Could not locate train.csv and test.csv")


def harrell_cindex(T: np.ndarray, E: np.ndarray, risk: np.ndarray) -> float:
    T = np.asarray(T, dtype=np.float64)
    E = np.asarray(E, dtype=np.int8)
    r = np.asarray(risk, dtype=np.float64)
    ev = np.where(E == 1)[0]
    if len(ev) == 0:
        return 0.5
    Ti = T[ev, None]
    Tj = T[None, :]
    Ej = E[None, :]
    comp = (Tj > Ti) | ((Tj == Ti) & (Ej == 0))
    n_comp = int(comp.sum())
    if n_comp == 0:
        return 0.5
    ri = r[ev, None]
    rj = r[None, :]
    return float((((ri > rj) & comp).sum() + 0.5 * ((ri == rj) & comp).sum()) / n_comp)


def rank_within_studytype(risk: np.ndarray, studytype: np.ndarray) -> np.ndarray:
    r = np.asarray(risk, dtype=np.float64)
    st = np.asarray(studytype)
    out = np.zeros_like(r, dtype=np.float64)
    for d in np.unique(st):
        mask = st == d
        n = int(mask.sum())
        if n == 1:
            out[mask] = 0.5
        else:
            out[mask] = (rankdata(r[mask], method="average") - 0.5) / n
    return out


def nelson_aalen_martingale(T: np.ndarray, E: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    ut = np.unique(T)
    d = np.array([E[T == t].sum() for t in ut], dtype=np.float64)
    nrisk = np.array([(T >= t).sum() for t in ut], dtype=np.float64)
    H = np.cumsum(d / np.maximum(nrisk, 1.0))
    return E - H[np.searchsorted(ut, T)]


def make_survival_folds(df: pd.DataFrame, n_splits: int = 5, n_repeats: int = 3, base_seed: int = 42):
    E = df["PROGRESS"].astype(int).values
    T = df["PROGRESSDAY"].astype(float).values
    strat = np.zeros(len(df), dtype=int)
    for ev in (0, 1):
        mask = E == ev
        q = pd.qcut(T[mask], q=4, labels=False, duplicates="drop")
        strat[mask] = ev * 4 + np.asarray(q, dtype=int)
    splits = []
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=base_seed + rep * 100)
        for fold, (tr_i, va_i) in enumerate(skf.split(np.zeros(len(df)), strat)):
            splits.append((rep, fold, tr_i, va_i))
    return splits


def _agg_longitudinal_var(
    df: pd.DataFrame, day_col: str, val_col: str, prefix: str, all_ids: pd.Index, include_slope: bool = True
) -> pd.DataFrame:
    cols = [f"{prefix}_{s}" for s in ("first", "last", "mean", "max", "min", "delta")]
    if include_slope:
        cols.append(f"{prefix}_slope30")
    if df.empty or val_col not in df.columns or day_col not in df.columns:
        return pd.DataFrame(np.nan, index=all_ids, columns=cols)
    sub = df[["USUBJID", day_col, val_col]].dropna(subset=[val_col]).copy()
    sub = sub.sort_values(["USUBJID", day_col])
    if sub.empty:
        return pd.DataFrame(np.nan, index=all_ids, columns=cols)
    g = sub.groupby("USUBJID", sort=False)
    first_v, last_v = g[val_col].first(), g[val_col].last()
    first_d, last_d = g[day_col].first(), g[day_col].last()
    out = pd.DataFrame(index=all_ids)
    out[f"{prefix}_first"] = first_v.reindex(all_ids)
    out[f"{prefix}_last"] = last_v.reindex(all_ids)
    out[f"{prefix}_mean"] = g[val_col].mean().reindex(all_ids)
    out[f"{prefix}_max"] = g[val_col].max().reindex(all_ids)
    out[f"{prefix}_min"] = g[val_col].min().reindex(all_ids)
    out[f"{prefix}_delta"] = (last_v - first_v).reindex(all_ids)
    if include_slope:
        dt = (last_d - first_d).replace(0, np.nan)
        out[f"{prefix}_slope30"] = ((last_v - first_v) / dt * 30.0).reindex(all_ids)
    return out


def build_features(data_dir: Path, split: str = "train", max_day: float = 99.0) -> pd.DataFrame:
    main = pd.read_csv(data_dir / f"{split}.csv").set_index("USUBJID")
    sub_dir = data_dir / split
    ids = main.index

    drop_cols = [c for c in ("PROGRESS", "PROGRESSDAY", "STUDYTYPE") if c in main.columns]
    X = main.drop(columns=drop_cols).copy()

    if "HISTGRAD" in X.columns:
        X["HISTGRAD"] = X["HISTGRAD"].replace(99.0, np.nan)
    if "ETHNIC" in X.columns:
        X["ETHNIC_is_known"] = (~X["ETHNIC"].isin([97, 98])).astype(np.float32)

    if "STAGEINITDAY" in X.columns:
        dfi = (-X["STAGEINITDAY"]).clip(lower=0.0)
        X["dfi_days"] = dfi
        X["dfi_log1p"] = np.log1p(dfi)
        X["de_novo_meta"] = ((X["STAGEINIT"] == 8.0) | (dfi <= 90.0)).astype(np.float32)

    meta_cols = [f"METALOC{i}" for i in range(1, 7) if f"METALOC{i}" in X.columns]
    if meta_cols:
        X["meta_site_count"] = X[meta_cols].fillna(0).sum(axis=1)
        X["multi_meta"] = (X["meta_site_count"] >= 2).astype(np.float32)
    rec_cols = [f"RECSTATUS{i}" for i in range(1, 4) if f"RECSTATUS{i}" in X.columns]
    if rec_cols:
        X["rec_pos_count"] = X[rec_cols].fillna(0).sum(axis=1)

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

    for pfx in ("MHHLG", "MHSOC", "CMATC", "SAEHLG", "SAESOC", "CTCHLG", "CTCSOC"):
        cols = [c for c in X.columns if c.startswith(pfx)]
        if cols:
            X[f"{pfx}_sum"] = X[cols].fillna(0).sum(axis=1)
            X[f"{pfx}_nnz"] = (X[cols].fillna(0) > 0).sum(axis=1)

    parts = [X]

    # ECOG
    ecog = pd.read_csv(sub_dir / "ECOG.csv")
    ecog = ecog[ecog["ECOGDAY"] <= max_day].copy()
    f_ecog = _agg_longitudinal_var(ecog, "ECOGDAY", "ECOG", "ecog", ids, include_slope=True)
    f_ecog["ecog_worsened"] = (f_ecog["ecog_delta"] > 0).astype(np.float32)
    f_ecog["ecog_improved"] = (f_ecog["ecog_delta"] < 0).astype(np.float32)
    f_ecog["ecog_ge1_last"] = (f_ecog["ecog_last"] >= 1).astype(np.float32)
    f_ecog["ecog_ge2_max"] = (f_ecog["ecog_max"] >= 2).astype(np.float32)
    early = ecog[ecog["ECOGDAY"] <= 14].groupby("USUBJID")["ECOG"].mean().reindex(ids)
    late = ecog[ecog["ECOGDAY"] >= 45].groupby("USUBJID")["ECOG"].mean().reindex(ids)
    f_ecog["ecog_early_mean"] = early
    f_ecog["ecog_late_mean"] = late
    f_ecog["ecog_late_minus_early"] = late - early
    parts.append(f_ecog)

    # VS
    vs = pd.read_csv(sub_dir / "VS.csv")
    vs = vs[vs["VSTESTDAY"] <= max_day].copy()
    for col, nm in [("WEIGHT", "wt"), ("HRTRATE", "hr"), ("SYSBP", "sbp"), ("DIABP", "dbp")]:
        parts.append(_agg_longitudinal_var(vs, "VSTESTDAY", col, f"vs_{nm}", ids, include_slope=True))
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
    else:
        for c in ("vs_wt_pct_chg", "vs_wt_loss_5pct", "vs_bmi_first", "vs_bmi_last"):
            vs_extra[c] = np.nan
    vs["PP"] = vs["SYSBP"] - vs["DIABP"]
    vs_extra["vs_pp_mean"] = vs.groupby("USUBJID")["PP"].mean().reindex(ids)
    parts.append(vs_extra)

    # ECG
    ecg = pd.read_csv(sub_dir / "ECG.csv")
    ecg = ecg[ecg["ECGDAY"] <= max_day].copy()
    for col, nm in [("QTCFTIME", "qtcf"), ("EGHEARTRAT", "eghr"), ("QTINTERV", "qt")]:
        parts.append(_agg_longitudinal_var(ecg, "ECGDAY", col, f"ecg_{nm}", ids, include_slope=False))

    # QS1 / QS2
    qs1 = pd.read_csv(sub_dir / "QS1.csv")
    qs1 = qs1[qs1["QSDAY"] <= max_day].copy()
    for col in ("SCORE1", "SCORE2", "SCORE3"):
        parts.append(_agg_longitudinal_var(qs1, "QSDAY", col, f"qs1_{col.lower()}", ids, include_slope=False))
    qs2 = pd.read_csv(sub_dir / "QS2.csv")
    qs2 = qs2[qs2["QSDAY"] <= max_day].copy()
    for col in ("SCORE4", "SCORE5"):
        parts.append(_agg_longitudinal_var(qs2, "QSDAY", col, f"qs2_{col.lower()}", ids, include_slope=False))

    # Prior therapies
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
    out = out.replace([np.inf, -np.inf], np.nan)
    return out.astype(np.float32)


class FoldPreprocessor:
    def __init__(self, clip_q: tuple[float, float] = (0.005, 0.995), min_non_null: int = 10) -> None:
        self.clip_q = clip_q
        self.min_non_null = min_non_null

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        non_null = np.sum(~np.isnan(X), axis=0)
        valid = non_null >= self.min_non_null
        medians = np.zeros(X.shape[1], dtype=np.float64)
        for j in np.where(valid)[0]:
            medians[j] = float(np.nanmedian(X[:, j]))
        X_imp = np.where(np.isnan(X[:, valid]), medians[valid][None, :], X[:, valid])
        lo = np.quantile(X_imp, self.clip_q[0], axis=0)
        hi = np.quantile(X_imp, self.clip_q[1], axis=0)
        X_clip = np.clip(X_imp, lo[None, :], hi[None, :])
        std = X_clip.std(axis=0)
        nz = std > 1e-8
        idx_valid = np.where(valid)[0]
        self.keep_idx_ = idx_valid[nz]
        self.medians_ = medians[self.keep_idx_]
        self.lo_ = lo[nz]
        self.hi_ = hi[nz]
        X_final = X_clip[:, nz]
        self.mean_ = X_final.mean(axis=0)
        self.std_ = std[nz]
        return (X_final - self.mean_[None, :]) / self.std_[None, :]

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)[:, self.keep_idx_]
        X_imp = np.where(np.isnan(X), self.medians_[None, :], X)
        X_clip = np.clip(X_imp, self.lo_[None, :], self.hi_[None, :])
        return (X_clip - self.mean_[None, :]) / self.std_[None, :]


class PenalizedCoxPH:
    def __init__(self, l2_alpha: float = 0.25, max_iter: int = 300) -> None:
        self.l2_alpha = float(l2_alpha)
        self.max_iter = int(max_iter)
        self.prep_ = FoldPreprocessor()

    def fit(self, X: np.ndarray, T: np.ndarray, E: np.ndarray) -> "PenalizedCoxPH":
        Xs = self.prep_.fit_transform(X)
        order = np.argsort(-T, kind="mergesort")
        Xs, T_s, E_s = Xs[order], T[order], E[order].astype(np.float64)
        n = len(T_s)
        n_events = float(E_s.sum())
        is_end = np.empty(n, dtype=bool)
        is_end[:-1] = T_s[:-1] != T_s[1:]
        is_end[-1] = True
        b_ends = np.where(is_end)[0]
        b_starts = np.concatenate(([0], b_ends[:-1] + 1))
        sample_block = np.empty(n, dtype=np.int64)
        ev_block = np.zeros(len(b_ends), dtype=np.float64)
        for b, (s, e) in enumerate(zip(b_starts, b_ends)):
            sample_block[s : e + 1] = b
            ev_block[b] = E_s[s : e + 1].sum()
        alpha = self.l2_alpha

        def nll_and_grad(w: np.ndarray):
            eta = np.clip(Xs @ w, -30.0, 30.0)
            eta_s = eta - np.max(eta)
            exp_e = np.exp(eta_s)
            s0 = np.cumsum(exp_e)[b_ends]
            loss = (-np.sum(E_s * eta_s) + np.sum(ev_block * np.log(np.maximum(s0, 1e-300)))) / n_events + 0.5 * alpha * float(np.dot(w, w))
            rev = np.cumsum((ev_block / np.maximum(s0, 1e-300))[::-1])[::-1]
            d_eta = (-E_s + exp_e * rev[sample_block]) / n_events
            return float(loss), Xs.T @ d_eta + alpha * w

        res = minimize(nll_and_grad, np.zeros(Xs.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter": self.max_iter, "ftol": 1e-10})
        self.coef_ = res.x
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.prep_.transform(X) @ self.coef_


def _rank01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 1:
        return np.full_like(x, 0.5)
    return (rankdata(x, method="average") - 0.5) / len(x)


def main() -> None:
    t0 = time.time()
    data_dir = find_data_dir()
    print(f"[info] data_dir = {data_dir}")

    tr_df = pd.read_csv(data_dir / "train.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    X_tr = build_features(data_dir, "train", max_day=99.0)
    X_te = build_features(data_dir, "test", max_day=99.0).reindex(columns=X_tr.columns)
    print(f"[info] train={X_tr.shape}, test={X_te.shape}, test STUDYTYPE counts={te_df['STUDYTYPE'].value_counts().to_dict()}")

    X_tr_np = X_tr.to_numpy(dtype=np.float64)
    X_te_np = X_te.to_numpy(dtype=np.float64)
    folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)
    y_cox = np.where(E == 1, T, -T)

    def make_models(seed: int) -> dict[str, Any]:
        return {
            "cox_l2": PenalizedCoxPH(l2_alpha=0.25),
            "xgb_cox": xgb.XGBRegressor(
                objective="survival:cox", eval_metric="cox-nloglik", tree_method="hist",
                max_depth=2, min_child_weight=20.0, learning_rate=0.03, n_estimators=220,
                subsample=0.75, colsample_bytree=0.35, reg_alpha=1.0, reg_lambda=10.0,
                random_state=seed, n_jobs=4,
            ),
            "cat_cox": CatBoostRegressor(
                loss_function="Cox", iterations=320, depth=3, learning_rate=0.03,
                l2_leaf_reg=15.0, subsample=0.75, rsm=0.35, random_strength=2.0,
                random_seed=seed, verbose=0, allow_writing_files=False, thread_count=4,
            ),
            "lgb_mart": lgb.LGBMRegressor(
                objective="huber", max_depth=2, num_leaves=4, min_child_samples=35,
                learning_rate=0.03, n_estimators=200, subsample=0.75, subsample_freq=1,
                colsample_bytree=0.35, reg_alpha=1.0, reg_lambda=15.0,
                random_state=seed, n_jobs=4, verbose=-1,
            ),
        }

    names = ["cox_l2", "xgb_cox", "cat_cox", "lgb_mart"]
    oof = {k: np.zeros((3, len(T)), dtype=np.float64) for k in names}
    test_ranks = {k: np.zeros((len(folds), len(te_df)), dtype=np.float64) for k in names}
    fold_scores = {k: [] for k in names}
    te_st = te_df["STUDYTYPE"].to_numpy()

    for fi, (rep, _fold, tr_idx, va_idx) in enumerate(folds):
        models = make_models(seed=42 + fi)
        m_tr = nelson_aalen_martingale(T[tr_idx], E[tr_idx])
        for k, mdl in models.items():
            if k == "cox_l2":
                mdl.fit(X_tr_np[tr_idx], T[tr_idx], E[tr_idx])
                p_va = mdl.predict(X_tr_np[va_idx])
                p_te = mdl.predict(X_te_np)
            elif k == "xgb_cox":
                mdl.fit(X_tr_np[tr_idx], y_cox[tr_idx], verbose=False)
                p_va = mdl.predict(X_tr_np[va_idx], output_margin=True)
                p_te = mdl.predict(X_te_np, output_margin=True)
            elif k == "cat_cox":
                mdl.fit(X_tr_np[tr_idx].astype(np.float32), y_cox[tr_idx])
                p_va = np.asarray(mdl.predict(X_tr_np[va_idx].astype(np.float32)), dtype=np.float64)
                p_te = np.asarray(mdl.predict(X_te_np.astype(np.float32)), dtype=np.float64)
            else:
                mdl.fit(X_tr_np[tr_idx].astype(np.float32), m_tr)
                p_va = np.asarray(mdl.predict(X_tr_np[va_idx].astype(np.float32)), dtype=np.float64)
                p_te = np.asarray(mdl.predict(X_te_np.astype(np.float32)), dtype=np.float64)

            fold_scores[k].append(harrell_cindex(T[va_idx], E[va_idx], p_va))
            oof[k][rep, va_idx] = _rank01(p_va)
            # Rank within STUDYTYPE per fold before averaging across folds
            test_ranks[k][fi] = rank_within_studytype(p_te, te_st)

    for k in names:
        print(f"[{k:9s}] 15-fold CV={np.mean(fold_scores[k]):.5f}±{np.std(fold_scores[k]):.4f} | OOF={harrell_cindex(T, E, oof[k].mean(axis=0)):.5f}")

    blend_oof = np.mean([oof[k] for k in names], axis=0)
    b_folds = [harrell_cindex(T[va_idx], E[va_idx], blend_oof[rep, va_idx]) for rep, _, _, va_idx in folds]
    print(f"[blend_eq ] 15-fold CV={np.mean(b_folds):.5f}±{np.std(b_folds):.4f} | OOF={harrell_cindex(T, E, blend_oof.mean(axis=0)):.5f}")

    test_blend = np.mean([test_ranks[k].mean(axis=0) for k in names], axis=0)
    final_pred = rank_within_studytype(test_blend, te_st)

    sub = pd.DataFrame({"USUBJID": te_df["USUBJID"], "prediction": final_pred})
    assert len(sub) == len(te_df), "Row count mismatch"
    assert np.isfinite(sub["prediction"]).all(), "Non-finite predictions"
    assert (sub["prediction"] >= 0.0).all() and (sub["prediction"] <= 1.0).all(), "Predictions out of [0,1]"

    out_path = Path("/kaggle/working/submission.csv") if Path("/kaggle/working").exists() else Path("submission.csv")
    sub.to_csv(out_path, index=False)
    print(f"[done] wrote {out_path} ({len(sub)} rows) in {time.time() - t0:.1f}s")
    print(sub.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
