"""Well-regularized survival model families for novartis-breastcancer (n=1146, shift-aware)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesRegressor
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor

from novartis.metrics import nelson_aalen_martingale


class FoldPreprocessor:
    """Leak-free fold-internal imputer + quantile winsorizer + standardizer for linear/neural models."""

    def __init__(self, clip_q: tuple[float, float] = (0.005, 0.995), min_non_null: int = 10) -> None:
        self.clip_q = clip_q
        self.min_non_null = min_non_null
        self.keep_idx_: np.ndarray | None = None
        self.medians_: np.ndarray | None = None
        self.lo_: np.ndarray | None = None
        self.hi_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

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
        assert self.keep_idx_ is not None
        X = np.asarray(X, dtype=np.float64)[:, self.keep_idx_]
        X_imp = np.where(np.isnan(X), self.medians_[None, :], X)
        X_clip = np.clip(X_imp, self.lo_[None, :], self.hi_[None, :])
        return (X_clip - self.mean_[None, :]) / self.std_[None, :]


class ConditionalFoldPreprocessor(FoldPreprocessor):
    """Observed-only zero-mean standardization (missing -> 0.0) with optional positive spline hinges."""

    def __init__(
        self,
        clip_q: tuple[float, float] = (0.005, 0.995),
        min_non_null: int = 10,
        binary_std_floor: float = 0.15,
        add_hinges: bool = False,
        hinge_min_unique: int = 12,
        hinge_min_obs: int = 50,
        hinge_scale: float = 0.5,
    ) -> None:
        super().__init__(clip_q=clip_q, min_non_null=min_non_null)
        self.binary_std_floor = float(binary_std_floor)
        self.add_hinges = bool(add_hinges)
        self.hinge_min_unique = int(hinge_min_unique)
        self.hinge_min_obs = int(hinge_min_obs)
        self.hinge_scale = float(hinge_scale)
        self.hinge_specs_: list[tuple[int, float, float]] = []

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        X = np.where(np.isfinite(X), X, np.nan)
        n, p = X.shape

        keep_idx: list[int] = []
        lo_list: list[float] = []
        hi_list: list[float] = []
        mean_list: list[float] = []
        std_list: list[float] = []
        z_cols: list[np.ndarray] = []
        hinge_specs: list[tuple[int, float, float]] = []
        h_cols: list[np.ndarray] = []

        for j in range(p):
            col = X[:, j]
            obs = ~np.isnan(col)
            n_obs = int(obs.sum())
            if n_obs < self.min_non_null:
                continue
            x_obs = col[obs]
            lo_j, hi_j = np.quantile(x_obs, self.clip_q)
            x_clip = np.clip(x_obs, lo_j, hi_j)
            std_raw = float(x_clip.std())
            if std_raw <= 1e-8:
                continue
            n_uniq = int(len(np.unique(x_clip)))
            mean_j = float(x_clip.mean())
            std_j = max(std_raw, self.binary_std_floor) if n_uniq <= 2 else std_raw

            kept_col_idx = len(keep_idx)
            keep_idx.append(j)
            lo_list.append(float(lo_j))
            hi_list.append(float(hi_j))
            mean_list.append(mean_j)
            std_list.append(std_j)

            z_obs = (x_clip - mean_j) / std_j
            z_col = np.zeros(n, dtype=np.float64)
            z_col[obs] = z_obs
            z_cols.append(z_col)

            if self.add_hinges and n_uniq >= self.hinge_min_unique and n_obs >= self.hinge_min_obs:
                h_raw = np.maximum(0.0, z_obs)
                h_std = float(h_raw.std())
                if h_std > 1e-6:
                    h_mean = float(h_raw.mean())
                    hinge_specs.append((kept_col_idx, h_mean, h_std))
                    h_col = np.zeros(n, dtype=np.float64)
                    h_col[obs] = self.hinge_scale * (h_raw - h_mean) / h_std
                    h_cols.append(h_col)

        self.keep_idx_ = np.asarray(keep_idx, dtype=np.int64)
        self.lo_ = np.asarray(lo_list, dtype=np.float64)
        self.hi_ = np.asarray(hi_list, dtype=np.float64)
        self.mean_ = np.asarray(mean_list, dtype=np.float64)
        self.std_ = np.asarray(std_list, dtype=np.float64)
        self.hinge_specs_ = hinge_specs

        if not z_cols:
            return np.zeros((n, 0), dtype=np.float64)
        Z = np.column_stack(z_cols)
        if h_cols:
            return np.hstack([Z, np.column_stack(h_cols)])
        return Z

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.keep_idx_ is not None
        assert self.lo_ is not None and self.hi_ is not None
        assert self.mean_ is not None and self.std_ is not None
        X = np.asarray(X, dtype=np.float64)
        X = np.where(np.isfinite(X), X, np.nan)
        n = X.shape[0]
        if len(self.keep_idx_) == 0:
            return np.zeros((n, 0), dtype=np.float64)

        Xk = X[:, self.keep_idx_]
        obs_mat = ~np.isnan(Xk)
        Z = np.zeros((n, len(self.keep_idx_)), dtype=np.float64)
        for k in range(len(self.keep_idx_)):
            obs = obs_mat[:, k]
            if np.any(obs):
                Z[obs, k] = (np.clip(Xk[obs, k], self.lo_[k], self.hi_[k]) - self.mean_[k]) / self.std_[k]

        if self.hinge_specs_:
            H = np.zeros((n, len(self.hinge_specs_)), dtype=np.float64)
            for hi, (k, h_mean, h_std) in enumerate(self.hinge_specs_):
                obs = obs_mat[:, k]
                if np.any(obs):
                    H[obs, hi] = self.hinge_scale * (np.maximum(0.0, Z[obs, k]) - h_mean) / h_std
            return np.hstack([Z, H])
        return Z


class ObservedRankGaussPreprocessor(FoldPreprocessor):
    """Observed-only RankGauss transform avoiding missing-value tie collapse (missing -> 0.0)."""

    def __init__(
        self,
        clip_q: tuple[float, float] = (0.005, 0.995),
        min_non_null: int = 10,
        binary_std_floor: float = 0.15,
    ) -> None:
        super().__init__(clip_q=clip_q, min_non_null=min_non_null)
        self.binary_std_floor = float(binary_std_floor)
        self.is_binary_: np.ndarray | None = None
        self.sorted_obs_: list[np.ndarray | None] = []
        self.g_mean_: np.ndarray | None = None
        self.g_std_: np.ndarray | None = None

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        X = np.where(np.isfinite(X), X, np.nan)
        n, p = X.shape

        keep_idx: list[int] = []
        lo_list: list[float] = []
        hi_list: list[float] = []
        is_binary: list[bool] = []
        mean_list: list[float] = []
        std_list: list[float] = []
        sorted_obs: list[np.ndarray | None] = []
        g_mean_list: list[float] = []
        g_std_list: list[float] = []
        cols_out: list[np.ndarray] = []

        for j in range(p):
            col = X[:, j]
            obs = ~np.isnan(col)
            n_obs = int(obs.sum())
            if n_obs < self.min_non_null:
                continue
            x_obs = col[obs]
            lo_j, hi_j = np.quantile(x_obs, self.clip_q)
            x_clip = np.clip(x_obs, lo_j, hi_j)
            std_raw = float(x_clip.std())
            if std_raw <= 1e-8:
                continue
            n_uniq = int(len(np.unique(x_clip)))
            col_out = np.zeros(n, dtype=np.float64)

            if n_uniq <= 2:
                mean_j = float(x_clip.mean())
                std_j = max(std_raw, self.binary_std_floor)
                col_out[obs] = (x_clip - mean_j) / std_j
                is_binary.append(True)
                mean_list.append(mean_j)
                std_list.append(std_j)
                sorted_obs.append(None)
                g_mean_list.append(0.0)
                g_std_list.append(1.0)
            else:
                r = (rankdata(x_clip, method="average") - 0.5) / n_obs
                g = norm.ppf(np.clip(r, 1e-3, 1.0 - 1e-3))
                g_mean = float(g.mean())
                g_std = max(float(g.std()), 1e-6)
                col_out[obs] = (g - g_mean) / g_std
                is_binary.append(False)
                mean_list.append(float(x_clip.mean()))
                std_list.append(std_raw)
                sorted_obs.append(np.sort(x_clip))
                g_mean_list.append(g_mean)
                g_std_list.append(g_std)

            keep_idx.append(j)
            lo_list.append(float(lo_j))
            hi_list.append(float(hi_j))
            cols_out.append(col_out)

        self.keep_idx_ = np.asarray(keep_idx, dtype=np.int64)
        self.lo_ = np.asarray(lo_list, dtype=np.float64)
        self.hi_ = np.asarray(hi_list, dtype=np.float64)
        self.is_binary_ = np.asarray(is_binary, dtype=bool)
        self.mean_ = np.asarray(mean_list, dtype=np.float64)
        self.std_ = np.asarray(std_list, dtype=np.float64)
        self.sorted_obs_ = sorted_obs
        self.g_mean_ = np.asarray(g_mean_list, dtype=np.float64)
        self.g_std_ = np.asarray(g_std_list, dtype=np.float64)

        if not cols_out:
            return np.zeros((n, 0), dtype=np.float64)
        return np.column_stack(cols_out)

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.keep_idx_ is not None
        assert self.lo_ is not None and self.hi_ is not None
        assert self.is_binary_ is not None
        assert self.mean_ is not None and self.std_ is not None
        assert self.g_mean_ is not None and self.g_std_ is not None
        X = np.asarray(X, dtype=np.float64)
        X = np.where(np.isfinite(X), X, np.nan)
        n = X.shape[0]
        if len(self.keep_idx_) == 0:
            return np.zeros((n, 0), dtype=np.float64)

        Xk = X[:, self.keep_idx_]
        out = np.zeros((n, len(self.keep_idx_)), dtype=np.float64)
        for k in range(len(self.keep_idx_)):
            obs = ~np.isnan(Xk[:, k])
            if not np.any(obs):
                continue
            x_c = np.clip(Xk[obs, k], self.lo_[k], self.hi_[k])
            if self.is_binary_[k]:
                out[obs, k] = (x_c - self.mean_[k]) / self.std_[k]
            else:
                sc = self.sorted_obs_[k]
                assert sc is not None
                n_obs = len(sc)
                pos_l = np.searchsorted(sc, x_c, side="left")
                pos_r = np.searchsorted(sc, x_c, side="right")
                r = (0.5 * (pos_l + pos_r) + 0.5) / (n_obs + 1.0)
                g = norm.ppf(np.clip(r, 1e-3, 1.0 - 1e-3))
                out[obs, k] = (g - self.g_mean_[k]) / self.g_std_[k]
        return out


class PenalizedCoxPH:
    """Exact Breslow partial likelihood Cox PH with L2 penalty (analytic gradient, L-BFGS-B)."""

    def __init__(
        self,
        l2_alpha: float = 0.2,
        max_iter: int = 300,
        preprocessor: FoldPreprocessor | None = None,
    ) -> None:
        self.l2_alpha = float(l2_alpha)
        self.max_iter = int(max_iter)
        self.prep_ = preprocessor if preprocessor is not None else FoldPreprocessor()
        self.coef_: np.ndarray | None = None

    def fit(self, X: np.ndarray | pd.DataFrame, T: np.ndarray, E: np.ndarray) -> "PenalizedCoxPH":
        Xs = self.prep_.fit_transform(np.asarray(X, dtype=np.float64))
        T = np.asarray(T, dtype=np.float64)
        E = np.asarray(E, dtype=np.float64)

        # Sort descending by time so risk set at t_i is prefix up to last index with T == T[i]
        order = np.argsort(-T, kind="mergesort")
        Xs = Xs[order]
        T_s = T[order]
        E_s = E[order]
        n = len(T_s)
        n_events = float(E_s.sum())
        if n_events <= 0:
            self.coef_ = np.zeros(Xs.shape[1], dtype=np.float64)
            return self

        # Identify unique time blocks (descending order)
        # block_end[k] is the last index (inclusive) of unique time block k
        is_block_end = np.empty(n, dtype=bool)
        is_block_end[:-1] = T_s[:-1] != T_s[1:]
        is_block_end[-1] = True
        block_ends = np.where(is_block_end)[0]
        block_starts = np.concatenate(([0], block_ends[:-1] + 1))
        n_blocks = len(block_ends)

        # Map each sample i -> its block index b_i
        sample_block = np.empty(n, dtype=np.int64)
        events_per_block = np.zeros(n_blocks, dtype=np.float64)
        for b, (s, e) in enumerate(zip(block_starts, block_ends)):
            sample_block[s : e + 1] = b
            events_per_block[b] = E_s[s : e + 1].sum()

        alpha = self.l2_alpha

        def nll_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            eta = np.clip(Xs @ w, -30.0, 30.0)
            eta_shift = eta - np.max(eta)
            exp_eta = np.exp(eta_shift)
            cum_exp = np.cumsum(exp_eta)
            s0_block = cum_exp[block_ends]  # sum_{T_j >= t_b} exp(eta_shift_j)

            # NLL = -1/n_events * sum_{i: E_i=1} (eta_shift_i - log(s0_block[b_i])) + 0.5*alpha*||w||^2
            log_s0_block = np.log(np.maximum(s0_block, 1e-300))
            loss = (
                -np.sum(E_s * eta_shift) + np.sum(events_per_block * log_s0_block)
            ) / n_events + 0.5 * alpha * float(np.dot(w, w))

            # dLoss/d_eta_j = (-E_j + exp_eta_j * sum_{b >= b_j} d_b / s0_b) / n_events
            # Note: blocks are descending in T, so T_b <= T_j corresponds to b >= b_j!
            inv_s0_d = events_per_block / np.maximum(s0_block, 1e-300)
            rev_cum = np.cumsum(inv_s0_d[::-1])[::-1]  # sum_{b >= k} d_b / s0_b
            d_eta = (-E_s + exp_eta * rev_cum[sample_block]) / n_events
            grad = Xs.T @ d_eta + alpha * w
            return float(loss), grad

        w0 = np.zeros(Xs.shape[1], dtype=np.float64)
        res = minimize(
            nll_and_grad,
            w0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter, "ftol": 1e-10},
        )
        self.coef_ = res.x
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        assert self.coef_ is not None
        Xs = self.prep_.transform(np.asarray(X, dtype=np.float64))
        return Xs @ self.coef_


def _encode_cox_label(T: np.ndarray, E: np.ndarray) -> np.ndarray:
    """XGBoost / CatBoost Cox label: +T for event, -T for right-censored."""
    T = np.asarray(T, dtype=np.float64)
    E = np.asarray(E, dtype=np.int64)
    return np.where(E == 1, T, -T)


class XGBCoxModel:
    def __init__(self, seed: int = 42, **overrides: Any) -> None:
        self.params = dict(
            objective="survival:cox",
            eval_metric="cox-nloglik",
            tree_method="hist",
            max_depth=2,
            min_child_weight=20.0,
            learning_rate=0.03,
            n_estimators=220,
            subsample=0.75,
            colsample_bytree=0.35,
            reg_alpha=1.0,
            reg_lambda=10.0,
            random_state=seed,
            n_jobs=4,
        )
        self.params.update(overrides)
        self.model_: xgb.XGBRegressor | None = None

    def fit(self, X: np.ndarray | pd.DataFrame, T: np.ndarray, E: np.ndarray) -> "XGBCoxModel":
        y = _encode_cox_label(T, E)
        self.model_ = xgb.XGBRegressor(**self.params)
        self.model_.fit(X, y, verbose=False)
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        assert self.model_ is not None
        return self.model_.predict(X, output_margin=True)


class CatBoostCoxModel:
    def __init__(self, seed: int = 42, **overrides: Any) -> None:
        self.params = dict(
            loss_function="Cox",
            iterations=320,
            depth=3,
            learning_rate=0.03,
            l2_leaf_reg=15.0,
            subsample=0.75,
            rsm=0.35,
            random_strength=2.0,
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
            thread_count=4,
        )
        self.params.update(overrides)
        self.model_: CatBoostRegressor | None = None

    def fit(self, X: np.ndarray | pd.DataFrame, T: np.ndarray, E: np.ndarray) -> "CatBoostCoxModel":
        y = _encode_cox_label(T, E)
        self.model_ = CatBoostRegressor(**self.params)
        self.model_.fit(np.asarray(X, dtype=np.float32), y)
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        assert self.model_ is not None
        return np.asarray(self.model_.predict(np.asarray(X, dtype=np.float32)), dtype=np.float64)


class LGBMartingaleModel:
    """LightGBM trained on fold-internal Nelson-Aalen martingale residuals (higher = higher risk)."""

    def __init__(self, seed: int = 42, **overrides: Any) -> None:
        self.params = dict(
            objective="huber",
            max_depth=2,
            num_leaves=4,
            min_child_samples=35,
            learning_rate=0.03,
            n_estimators=200,
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.35,
            reg_alpha=1.0,
            reg_lambda=15.0,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
        self.params.update(overrides)
        self.model_: lgb.LGBMRegressor | None = None

    def fit(self, X: np.ndarray | pd.DataFrame, T: np.ndarray, E: np.ndarray) -> "LGBMartingaleModel":
        m = nelson_aalen_martingale(T, E)
        self.model_ = lgb.LGBMRegressor(**self.params)
        self.model_.fit(np.asarray(X, dtype=np.float32), m)
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        assert self.model_ is not None
        return np.asarray(self.model_.predict(np.asarray(X, dtype=np.float32)), dtype=np.float64)


class RankGaussPreprocessor(FoldPreprocessor):
    """Fold-internal rank-normal (RankGauss) transform on top of median/winsorized features."""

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


class PenalizedCoxRG(PenalizedCoxPH):
    """Exact Breslow L2 Cox PH operating on fold-internal RankGauss-transformed features."""

    def __init__(self, l2_alpha: float = 1.0, max_iter: int = 300) -> None:
        super().__init__(l2_alpha=l2_alpha, max_iter=max_iter)
        self.prep_ = RankGaussPreprocessor()


class PairwiseCIndexRanker:
    """Direct smooth logistic Harrell's C-index surrogate + L2 penalty (no PH assumption)."""

    def __init__(
        self,
        l2_alpha: float = 0.5,
        max_iter: int = 250,
        rank_gauss: bool = False,
        preprocessor: FoldPreprocessor | None = None,
    ) -> None:
        self.l2_alpha = float(l2_alpha)
        self.max_iter = int(max_iter)
        if preprocessor is not None:
            self.prep_: FoldPreprocessor = preprocessor
        else:
            self.prep_ = RankGaussPreprocessor() if rank_gauss else FoldPreprocessor()
        self.coef_: np.ndarray | None = None

    def fit(self, X: np.ndarray | pd.DataFrame, T: np.ndarray, E: np.ndarray) -> "PairwiseCIndexRanker":
        Xs = self.prep_.fit_transform(np.asarray(X, dtype=np.float64))
        T = np.asarray(T, dtype=np.float64)
        E = np.asarray(E, dtype=np.int8)
        ev = np.where(E == 1)[0]
        comp = (T[None, :] > T[ev, None]) | ((T[None, :] == T[ev, None]) & (E[None, :] == 0))
        ii, jj = np.where(comp)
        src = ev[ii]
        dst = jj
        n_pairs = float(len(src))
        if n_pairs <= 0:
            self.coef_ = np.zeros(Xs.shape[1], dtype=np.float64)
            return self
        alpha = self.l2_alpha

        def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            eta = Xs @ w
            diff = np.clip(eta[src] - eta[dst], -30.0, 30.0)
            loss = float(np.logaddexp(0.0, -diff).mean()) + 0.5 * alpha * float(np.dot(w, w))
            sig = -1.0 / (1.0 + np.exp(diff)) / n_pairs
            d_eta = np.zeros(len(T), dtype=np.float64)
            np.add.at(d_eta, src, sig)
            np.add.at(d_eta, dst, -sig)
            return loss, Xs.T @ d_eta + alpha * w

        res = minimize(
            loss_and_grad,
            np.zeros(Xs.shape[1], dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter, "ftol": 1e-10},
        )
        self.coef_ = res.x
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        assert self.coef_ is not None
        return self.prep_.transform(np.asarray(X, dtype=np.float64)) @ self.coef_


class XGBAFTModel:
    """XGBoost Accelerated Failure Time (parametric log-normal/logistic survival)."""

    def __init__(self, seed: int = 42, dist: str = "normal", scale: float = 1.2, num_boost_round: int = 220) -> None:
        self.seed = seed
        self.dist = dist
        self.scale = scale
        self.num_boost_round = num_boost_round
        self.bst_: xgb.Booster | None = None

    def fit(self, X: np.ndarray | pd.DataFrame, T: np.ndarray, E: np.ndarray) -> "XGBAFTModel":
        dtrain = xgb.DMatrix(np.asarray(X, dtype=np.float32))
        y_l = np.asarray(T, dtype=np.float32)
        y_u = np.where(np.asarray(E) == 1, y_l, np.inf).astype(np.float32)
        dtrain.set_float_info("label_lower_bound", y_l)
        dtrain.set_float_info("label_upper_bound", y_u)
        params = dict(
            objective="survival:aft",
            eval_metric="aft-nloglik",
            aft_loss_distribution=self.dist,
            aft_loss_distribution_scale=self.scale,
            tree_method="hist",
            max_depth=2,
            min_child_weight=20.0,
            learning_rate=0.03,
            subsample=0.75,
            colsample_bytree=0.4,
            reg_alpha=1.0,
            reg_lambda=15.0,
            seed=self.seed,
            nthread=4,
        )
        self.bst_ = xgb.train(params, dtrain, num_boost_round=self.num_boost_round, verbose_eval=False)
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        assert self.bst_ is not None
        dmat = xgb.DMatrix(np.asarray(X, dtype=np.float32))
        # Higher predicted survival time => LOWER risk, so negate!
        return -np.asarray(self.bst_.predict(dmat), dtype=np.float64)


class ExtraTreesMartingale:
    """Bagged ExtraTrees trained on fold-internal Nelson-Aalen martingale residuals."""

    def __init__(self, seed: int = 42, preprocessor: FoldPreprocessor | None = None) -> None:
        self.seed = seed
        self.prep_ = preprocessor if preprocessor is not None else FoldPreprocessor()
        self.mdl_: ExtraTreesRegressor | None = None

    def fit(self, X: np.ndarray | pd.DataFrame, T: np.ndarray, E: np.ndarray) -> "ExtraTreesMartingale":
        Xs = self.prep_.fit_transform(np.asarray(X, dtype=np.float64))
        m = nelson_aalen_martingale(T, E)
        self.mdl_ = ExtraTreesRegressor(
            n_estimators=400,
            max_depth=5,
            min_samples_leaf=15,
            max_features=0.35,
            random_state=self.seed,
            n_jobs=4,
        )
        self.mdl_.fit(Xs, m)
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        assert self.mdl_ is not None
        return np.asarray(self.mdl_.predict(self.prep_.transform(np.asarray(X, dtype=np.float64))), dtype=np.float64)
