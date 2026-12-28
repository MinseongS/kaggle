"""Self-contained Kaggle Code Competition submission script — Champion v2.

Features: v2 domain-invariant oncology & compact ECOG/VS (p=97; excludes 263 noisy sparse
  codes and fragile ECG/QS registry artifacts; cleans HISTGRAD=99, ETHNIC=97/98, SURGERYRESIDIS=98/99).
Ensemble: 7 diverse survival estimators across 5 orthogonal paradigms
  (PenalizedCoxPH z + RankGauss, PairwiseCIndexRanker z + RankGauss, XGBCox, XGBAFT, ExtraTreesMartingale)
  on deterministic 15-fold (5x3) CV with within-STUDYTYPE rank normalization.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb


def find_data_dir() -> Path:
    for p in (
        Path("/kaggle/input/novartis-breastcancer"),
        Path("/kaggle/input/competitions/novartis-breastcancer"),
        Path("data"),
    ):
        if (p / "train.csv").exists() and (p / "test.csv").exists():
            return p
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
    comp = (T[None, :] > T[ev, None]) | ((T[None, :] == T[ev, None]) & (E[None, :] == 0))
    n_comp = int(comp.sum())
    if n_comp == 0:
        return 0.5
    ri, rj = r[ev, None], r[None, :]
    return float((((ri > rj) & comp).sum() + 0.5 * ((ri == rj) & comp).sum()) / n_comp)


def rank_within_studytype(risk: np.ndarray, studytype: np.ndarray) -> np.ndarray:
    r = np.asarray(risk, dtype=np.float64)
    st = np.asarray(studytype)
    out = np.zeros_like(r, dtype=np.float64)
    for d in np.unique(st):
        mask = st == d
        n = int(mask.sum())
        out[mask] = 0.5 if n == 1 else (rankdata(r[mask], method="average") - 0.5) / n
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


def build_features_v2(data_dir: Path, split: str = "train", max_day: float = 99.0) -> pd.DataFrame:
    main = pd.read_csv(data_dir / f"{split}.csv").set_index("USUBJID")
    sub_dir = data_dir / split
    ids = main.index

    code_pfx = ("MHHLG", "MHSOC", "CMATC", "SAEHLG", "SAESOC", "CTCHLG", "CTCSOC")
    drop_raw = {"PROGRESS", "PROGRESSDAY", "STUDYTYPE", "THERAPY5"}
    keep_raw = [c for c in main.columns if c not in drop_raw and not any(c.startswith(p) for p in code_pfx)]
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
    prad["end_clip"] = prad["RADIOENDDAY"].clip(upper=max_day) if not prad.empty else pd.Series(dtype=np.float64)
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
    psur["residis_clean"] = psur["SURGERYRESIDIS"].replace([98.0, 99.0], np.nan) if not psur.empty else pd.Series(dtype=np.float64)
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

    return pd.concat(parts, axis=1).replace([np.inf, -np.inf], np.nan).astype(np.float32)


class FoldPreprocessor:
    def __init__(self, clip_q: tuple[float, float] = (0.005, 0.995), min_non_null: int = 10) -> None:
        self.clip_q = clip_q
        self.min_non_null = min_non_null

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        valid = np.sum(~np.isnan(X), axis=0) >= self.min_non_null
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


class RankGaussPreprocessor(FoldPreprocessor):
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        Xs = super().fit_transform(X)
        n, p = Xs.shape
        self.sorted_cols_ = [np.sort(Xs[:, j]) for j in range(p)]
        out = np.empty_like(Xs)
        for j in range(p):
            r = (rankdata(Xs[:, j], method="average") - 0.5) / n
            out[:, j] = norm.ppf(np.clip(r, 1e-4, 1.0 - 1e-4))
        return out

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xs = super().transform(X)
        n = len(self.sorted_cols_[0])
        out = np.empty_like(Xs)
        for j, sc in enumerate(self.sorted_cols_):
            pos_l = np.searchsorted(sc, Xs[:, j], side="left")
            pos_r = np.searchsorted(sc, Xs[:, j], side="right")
            r = (0.5 * (pos_l + pos_r) + 0.5) / (n + 1.0)
            out[:, j] = norm.ppf(np.clip(r, 1e-4, 1.0 - 1e-4))
        return out


class PenalizedCoxPH:
    def __init__(self, l2_alpha: float = 1.0, max_iter: int = 300, rank_gauss: bool = False) -> None:
        self.l2_alpha = float(l2_alpha)
        self.max_iter = int(max_iter)
        self.prep_ = RankGaussPreprocessor() if rank_gauss else FoldPreprocessor()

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

        def fg(w: np.ndarray):
            eta = np.clip(Xs @ w, -30.0, 30.0)
            eta_s = eta - np.max(eta)
            exp_e = np.exp(eta_s)
            s0 = np.cumsum(exp_e)[b_ends]
            loss = (-np.sum(E_s * eta_s) + np.sum(ev_block * np.log(np.maximum(s0, 1e-300)))) / n_events + 0.5 * alpha * float(np.dot(w, w))
            rev = np.cumsum((ev_block / np.maximum(s0, 1e-300))[::-1])[::-1]
            d_eta = (-E_s + exp_e * rev[sample_block]) / n_events
            return float(loss), Xs.T @ d_eta + alpha * w

        self.coef_ = minimize(fg, np.zeros(Xs.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter": self.max_iter, "ftol": 1e-10}).x
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.prep_.transform(X) @ self.coef_


class PairwiseCIndexRanker:
    def __init__(self, l2_alpha: float = 0.5, max_iter: int = 250, rank_gauss: bool = False) -> None:
        self.l2_alpha = float(l2_alpha)
        self.max_iter = int(max_iter)
        self.prep_ = RankGaussPreprocessor() if rank_gauss else FoldPreprocessor()

    def fit(self, X: np.ndarray, T: np.ndarray, E: np.ndarray) -> "PairwiseCIndexRanker":
        Xs = self.prep_.fit_transform(X)
        T, E = np.asarray(T, dtype=np.float64), np.asarray(E, dtype=np.int8)
        ev = np.where(E == 1)[0]
        comp = (T[None, :] > T[ev, None]) | ((T[None, :] == T[ev, None]) & (E[None, :] == 0))
        ii, jj = np.where(comp)
        src, dst = ev[ii], jj
        n_pairs, alpha = float(len(src)), self.l2_alpha

        def fg(w: np.ndarray):
            eta = Xs @ w
            diff = np.clip(eta[src] - eta[dst], -30.0, 30.0)
            loss = float(np.logaddexp(0.0, -diff).mean()) + 0.5 * alpha * float(np.dot(w, w))
            sig = -1.0 / (1.0 + np.exp(diff)) / n_pairs
            d_eta = np.zeros(len(T), dtype=np.float64)
            np.add.at(d_eta, src, sig)
            np.add.at(d_eta, dst, -sig)
            return loss, Xs.T @ d_eta + alpha * w

        self.coef_ = minimize(fg, np.zeros(Xs.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter": self.max_iter, "ftol": 1e-10}).x
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.prep_.transform(X) @ self.coef_


class XGBAFTModel:
    def __init__(self, seed: int = 42, dist: str = "normal") -> None:
        self.seed = seed
        self.dist = dist

    def fit(self, X: np.ndarray, T: np.ndarray, E: np.ndarray) -> "XGBAFTModel":
        dtrain = xgb.DMatrix(np.asarray(X, dtype=np.float32))
        y_l = np.asarray(T, dtype=np.float32)
        y_u = np.where(E == 1, y_l, np.inf).astype(np.float32)
        dtrain.set_float_info("label_lower_bound", y_l)
        dtrain.set_float_info("label_upper_bound", y_u)
        self.bst_ = xgb.train(
            dict(
                objective="survival:aft", eval_metric="aft-nloglik",
                aft_loss_distribution=self.dist, aft_loss_distribution_scale=1.2,
                tree_method="hist", max_depth=2, min_child_weight=20.0,
                learning_rate=0.03, subsample=0.75, colsample_bytree=0.4,
                reg_alpha=1.0, reg_lambda=15.0, seed=self.seed, nthread=4,
            ),
            dtrain, num_boost_round=220, verbose_eval=False,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return -np.asarray(self.bst_.predict(xgb.DMatrix(np.asarray(X, dtype=np.float32))), dtype=np.float64)


class ExtraTreesMartingale:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.prep_ = FoldPreprocessor()

    def fit(self, X: np.ndarray, T: np.ndarray, E: np.ndarray) -> "ExtraTreesMartingale":
        self.mdl_ = ExtraTreesRegressor(
            n_estimators=400, max_depth=5, min_samples_leaf=15,
            max_features=0.35, random_state=self.seed, n_jobs=4,
        )
        self.mdl_.fit(self.prep_.fit_transform(X), nelson_aalen_martingale(T, E))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.mdl_.predict(self.prep_.transform(X)), dtype=np.float64)


def _rank01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.full_like(x, 0.5) if len(x) <= 1 else (rankdata(x, method="average") - 0.5) / len(x)


def main() -> None:
    t0 = time.time()
    data_dir = find_data_dir()
    print(f"[info] data_dir = {data_dir}")

    tr_df = pd.read_csv(data_dir / "train.csv")
    te_df = pd.read_csv(data_dir / "test.csv")
    T = tr_df["PROGRESSDAY"].to_numpy(dtype=np.float64)
    E = tr_df["PROGRESS"].to_numpy(dtype=np.int64)

    X_tr = build_features_v2(data_dir, "train", max_day=99.0)
    X_te = build_features_v2(data_dir, "test", max_day=99.0).reindex(columns=X_tr.columns)
    print(f"[info] train={X_tr.shape}, test={X_te.shape}, test STUDYTYPE={te_df['STUDYTYPE'].value_counts().to_dict()}")

    X_tr_np = X_tr.to_numpy(dtype=np.float64)
    X_te_np = X_te.to_numpy(dtype=np.float64)
    folds = make_survival_folds(tr_df, n_splits=5, n_repeats=3, base_seed=42)
    y_cox = np.where(E == 1, T, -T)
    te_st = te_df["STUDYTYPE"].to_numpy()

    names = ["cox_z", "cox_rg", "pair_z", "pair_rg", "xgb_cox", "xgb_aft", "et_mart"]
    oof = {k: np.zeros((3, len(T)), dtype=np.float64) for k in names}
    test_ranks = {k: np.zeros((len(folds), len(te_df)), dtype=np.float64) for k in names}
    fold_scores = {k: [] for k in names}

    for fi, (rep, _fold, tr_idx, va_idx) in enumerate(folds):
        seed = 42 + fi
        models = {
            "cox_z":   PenalizedCoxPH(l2_alpha=1.0, rank_gauss=False),
            "cox_rg":  PenalizedCoxPH(l2_alpha=1.0, rank_gauss=True),
            "pair_z":  PairwiseCIndexRanker(l2_alpha=0.5, rank_gauss=False),
            "pair_rg": PairwiseCIndexRanker(l2_alpha=1.0, rank_gauss=True),
            "xgb_cox": xgb.XGBRegressor(
                objective="survival:cox", eval_metric="cox-nloglik", tree_method="hist",
                max_depth=2, min_child_weight=20.0, learning_rate=0.03, n_estimators=220,
                subsample=0.75, colsample_bytree=0.35, reg_alpha=1.0, reg_lambda=10.0,
                random_state=seed, n_jobs=4,
            ),
            "xgb_aft": XGBAFTModel(seed=seed, dist="normal"),
            "et_mart": ExtraTreesMartingale(seed=seed),
        }
        for k, mdl in models.items():
            if k == "xgb_cox":
                mdl.fit(X_tr_np[tr_idx], y_cox[tr_idx], verbose=False)
                p_va = mdl.predict(X_tr_np[va_idx], output_margin=True)
                p_te = mdl.predict(X_te_np, output_margin=True)
            else:
                mdl.fit(X_tr_np[tr_idx], T[tr_idx], E[tr_idx])
                p_va = mdl.predict(X_tr_np[va_idx])
                p_te = mdl.predict(X_te_np)

            fold_scores[k].append(harrell_cindex(T[va_idx], E[va_idx], p_va))
            oof[k][rep, va_idx] = _rank01(p_va)
            test_ranks[k][fi] = rank_within_studytype(p_te, te_st)

    for k in names:
        print(f"[{k:8s}] 15-fold CV={np.mean(fold_scores[k]):.5f}±{np.std(fold_scores[k]):.4f} | OOF={harrell_cindex(T, E, oof[k].mean(axis=0)):.5f}")

    blend_oof = np.mean([oof[k] for k in names], axis=0)
    b_folds = [harrell_cindex(T[va_idx], E[va_idx], blend_oof[rep, va_idx]) for rep, _, _, va_idx in folds]
    print(f"[CHAMP v2] 15-fold CV={np.mean(b_folds):.5f}±{np.std(b_folds):.4f} | OOF={harrell_cindex(T, E, blend_oof.mean(axis=0)):.5f}")

    test_blend = np.mean([test_ranks[k].mean(axis=0) for k in names], axis=0)
    final_pred = rank_within_studytype(test_blend, te_st)

    sub = pd.DataFrame({"USUBJID": te_df["USUBJID"], "prediction": final_pred})
    assert len(sub) == len(te_df), "Row count mismatch"
    assert np.isfinite(sub["prediction"]).all(), "Non-finite predictions"
    assert (sub["prediction"] >= 0.0).all() and (sub["prediction"] <= 1.0).all(), "Out of [0,1]"

    out_path = Path("/kaggle/working/submission.csv") if Path("/kaggle/working").exists() else Path("submission.csv")
    sub.to_csv(out_path, index=False)
    print(f"[done] wrote {out_path} ({len(sub)} rows) in {time.time() - t0:.1f}s")
    print(sub.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
