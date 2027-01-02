"""Well-regularized survival model families for novartis-breastcancer (n=1146, shift-aware)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor

from novartis.cv import make_survival_folds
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


def jackknife_km_pseudo_risk(
    T: np.ndarray,
    E: np.ndarray,
    n_quantiles: int = 17,
    q_min: float = 0.05,
    q_max: float = 0.85,
    clip_range: tuple[float, float] = (-0.5, 1.5),
) -> np.ndarray:
    """Vectorized O(n*U) Leave-One-Out Kaplan-Meier multi-horizon pseudo-risk target.

    Returns 1D float64 array `psi` where higher value indicates higher risk (earlier progression).
    Computed strictly inside a training fold without touching validation/test samples.
    """
    T = np.asarray(T, dtype=np.float64)
    E = (np.asarray(E) == 1).astype(np.int8)
    n = len(T)
    if n == 0 or int(E.sum()) == 0:
        return np.zeros(n, dtype=np.float64)

    t_ev = T[E == 1]
    taus = np.unique(np.quantile(t_ev, np.linspace(q_min, q_max, n_quantiles)))
    u = np.unique(t_ev)

    # Full-sample KM at unique event times u (shape: (U,))
    Y = np.sum(T[:, None] >= u[None, :], axis=0).astype(np.float64)
    D = np.sum((T[:, None] == u[None, :]) & (E[:, None] == 1), axis=0).astype(np.float64)
    f = (Y - D) / Y
    S_full_u = np.cumprod(f)

    # Leave-one-out step factor matrix F_loo (shape: (n, U))
    # Case A (default): T_i < u_l -> step factor unchanged
    F_loo = np.broadcast_to(f[None, :], (n, len(u))).copy()

    # Case B: T_i > u_l or (T_i == u_l and E_i == 0) -> Y decreases by 1, D unchanged
    case_b = (T[:, None] > u[None, :]) | ((T[:, None] == u[None, :]) & (E[:, None] == 0))
    f_b = (Y - 1.0 - D) / np.maximum(Y - 1.0, 1.0)
    F_loo = np.where(case_b, f_b[None, :], F_loo)

    # Case C: T_i == u_l and E_i == 1 -> Y decreases by 1, D decreases by 1
    case_c = (T[:, None] == u[None, :]) & (E[:, None] == 1)
    f_c = np.where(Y > 1.0, (Y - D) / np.maximum(Y - 1.0, 1.0), 1.0)
    F_loo = np.where(case_c, f_c[None, :], F_loo)

    S_loo_u = np.cumprod(F_loo, axis=1)

    # Map KM curves to evaluation quantiles taus (shape: (M,))
    idx = np.searchsorted(u, taus, side="right") - 1
    idx_safe = np.maximum(idx, 0)
    S_full_tau = np.where(idx >= 0, S_full_u[idx_safe], 1.0)
    S_loo_tau = np.where(idx[None, :] >= 0, S_loo_u[:, idx_safe], 1.0)

    # Jackknife pseudo-survival & clipped pseudo-risk
    theta = float(n) * S_full_tau[None, :] - float(n - 1) * S_loo_tau
    theta_c = np.clip(theta, clip_range[0], clip_range[1])
    psi = 1.0 - np.mean(theta_c, axis=1)
    return np.asarray(psi, dtype=np.float64)


class PseudoRiskSurvivalForest:
    """Bagged RF + ExtraTrees survival forest trained on fold-internal jackknife KM pseudo-risk."""

    def __init__(
        self,
        seed: int = 42,
        preprocessor: FoldPreprocessor | None = None,
        n_estimators_each: int = 300,
    ) -> None:
        self.seed = int(seed)
        self.prep_ = preprocessor if preprocessor is not None else ConditionalFoldPreprocessor(add_hinges=False)
        self.n_estimators_each = int(n_estimators_each)
        self.rf_: RandomForestRegressor | None = None
        self.et_: ExtraTreesRegressor | None = None

    def fit(self, X: np.ndarray | pd.DataFrame, T: np.ndarray, E: np.ndarray) -> "PseudoRiskSurvivalForest":
        Xs = self.prep_.fit_transform(np.asarray(X, dtype=np.float64))
        psi = jackknife_km_pseudo_risk(T, E)
        self.rf_ = RandomForestRegressor(
            n_estimators=self.n_estimators_each,
            max_depth=5,
            min_samples_leaf=15,
            max_features=0.35,
            bootstrap=True,
            random_state=self.seed,
            n_jobs=4,
        )
        self.et_ = ExtraTreesRegressor(
            n_estimators=self.n_estimators_each,
            max_depth=6,
            min_samples_leaf=12,
            max_features=0.35,
            bootstrap=False,
            random_state=self.seed + 997,
            n_jobs=4,
        )
        self.rf_.fit(Xs, psi)
        self.et_.fit(Xs, psi)
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        assert self.rf_ is not None and self.et_ is not None
        Zt = self.prep_.transform(np.asarray(X, dtype=np.float64))
        return (
            0.5 * np.asarray(self.rf_.predict(Zt), dtype=np.float64)
            + 0.5 * np.asarray(self.et_.predict(Zt), dtype=np.float64)
        )


class CatCoxRegModel:
    """Regularized SymmetricTree (oblivious) CatBoost Cox proportional hazards model."""

    def __init__(
        self,
        seed: int = 42,
        iterations: int = 350,
        learning_rate: float = 0.025,
        depth: int = 3,
        l2_leaf_reg: float = 20.0,
        subsample: float = 0.75,
        rsm: float = 0.50,
    ) -> None:
        self.seed = int(seed)
        self.iterations = int(iterations)
        self.learning_rate = float(learning_rate)
        self.depth = int(depth)
        self.l2_leaf_reg = float(l2_leaf_reg)
        self.subsample = float(subsample)
        self.rsm = float(rsm)
        self.mdl_: CatBoostRegressor | None = None

    def fit(self, X: np.ndarray | pd.DataFrame, T: np.ndarray, E: np.ndarray) -> "CatCoxRegModel":
        X_arr = np.asarray(X, dtype=np.float32)
        t_pos = np.maximum(np.asarray(T, dtype=np.float64), 1e-3)
        y = np.where(np.asarray(E) == 1, t_pos, -t_pos)
        self.mdl_ = CatBoostRegressor(
            loss_function="Cox",
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg,
            grow_policy="SymmetricTree",
            bootstrap_type="Bernoulli",
            subsample=self.subsample,
            rsm=self.rsm,
            nan_mode="Min",
            random_seed=self.seed,
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
        )
        self.mdl_.fit(X_arr, y)
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        assert self.mdl_ is not None
        return np.asarray(self.mdl_.predict(np.asarray(X, dtype=np.float32)), dtype=np.float64)


class BaggedPWENeuralHazard:
    """Subspace-bagged Non-Proportional Piecewise-Exponential Neural Hazard with analytic -RMST scoring."""

    def __init__(
        self,
        seed: int = 42,
        n_bags: int = 5,
        hidden_dim: int = 16,
        subspace_frac: float = 0.70,
        n_intervals: int = 5,
        l2_w1: float = 0.10,
        l2_b1: float = 0.02,
        l2_w0: float = 0.10,
        l2_delta: float = 0.35,
        l2_smooth: float = 0.35,
        max_iter: int = 80,
        preprocessor: FoldPreprocessor | None = None,
    ) -> None:
        self.seed = int(seed)
        self.n_bags = int(n_bags)
        self.hidden_dim = int(hidden_dim)
        self.subspace_frac = float(subspace_frac)
        self.n_intervals = int(n_intervals)
        self.l2_w1 = float(l2_w1)
        self.l2_b1 = float(l2_b1)
        self.l2_w0 = float(l2_w0)
        self.l2_delta = float(l2_delta)
        self.l2_smooth = float(l2_smooth)
        self.max_iter = int(max_iter)
        self.prep_ = preprocessor if preprocessor is not None else ObservedRankGaussPreprocessor()
        self.delta_eval_: np.ndarray | None = None
        self.members_: list[dict[str, Any]] = []

    @staticmethod
    def _unpack_params(
        theta: np.ndarray, d_sub: int, H: int, K: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        i0 = d_sub * H
        i1 = i0 + H
        i2 = i1 + H
        i3 = i2 + H * K
        W1 = theta[:i0].reshape(d_sub, H)
        b1 = theta[i0:i1]
        w0 = theta[i1:i2]
        Delta = theta[i2:i3].reshape(H, K)
        alpha = theta[i3 : i3 + K]
        return W1, b1, w0, Delta, alpha

    def _make_loss_and_grad(
        self,
        X_sub: np.ndarray,
        D_exp: np.ndarray,
        Y_ev: np.ndarray,
        n_ev: float,
        d_sub: int,
        H: int,
        K: int,
    ):
        l2_w1 = self.l2_w1
        l2_b1 = self.l2_b1
        l2_w0 = self.l2_w0
        l2_delta = self.l2_delta
        l2_smooth = self.l2_smooth
        unpack = self._unpack_params

        def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            W1, b1, w0, Delta, alpha = unpack(theta, d_sub, H, K)
            Z = X_sub @ W1 + b1
            A = np.tanh(Z)
            W_head = w0[:, None] + Delta
            raw_log_lam = alpha[None, :] + A @ W_head
            log_lam = np.clip(raw_log_lam, -15.0, 15.0)
            lam = np.exp(log_lam)

            nll = float(np.sum(D_exp * lam - Y_ev * log_lam)) / n_ev
            if K > 1:
                diff_sm = Delta[:, 1:] - Delta[:, :-1]
                reg_sm = 0.5 * l2_smooth * float(np.sum(diff_sm * diff_sm))
            else:
                diff_sm = None
                reg_sm = 0.0

            reg = (
                0.5 * l2_w1 * float(np.sum(W1 * W1))
                + 0.5 * l2_b1 * float(np.sum(b1 * b1))
                + 0.5 * l2_w0 * float(np.sum(w0 * w0))
                + 0.5 * l2_delta * float(np.sum(Delta * Delta))
                + reg_sm
            )
            loss = nll + reg

            in_clip = ((raw_log_lam >= -15.0) & (raw_log_lam <= 15.0)).astype(np.float64)
            G_eta = ((D_exp * lam - Y_ev) / n_ev) * in_clip
            g_alpha = G_eta.sum(axis=0)
            G_head = A.T @ G_eta
            g_w0 = G_head.sum(axis=1) + l2_w0 * w0
            g_Delta = G_head + l2_delta * Delta
            if K > 1 and diff_sm is not None:
                g_Delta[:, 1:] += l2_smooth * diff_sm
                g_Delta[:, :-1] -= l2_smooth * diff_sm

            G_A = G_eta @ W_head.T
            G_Z = G_A * (1.0 - A * A)
            g_W1 = X_sub.T @ G_Z + l2_w1 * W1
            g_b1 = G_Z.sum(axis=0) + l2_b1 * b1

            grad = np.concatenate([g_W1.ravel(), g_b1, g_w0, g_Delta.ravel(), g_alpha])
            return float(loss), grad

        return loss_and_grad

    def _member_risk(self, X_mat: np.ndarray, member: dict[str, Any]) -> np.ndarray:
        assert self.delta_eval_ is not None
        sub_idx = member["sub_idx"]
        W1 = member["W1"]
        b1 = member["b1"]
        w0 = member["w0"]
        Delta = member["Delta"]
        alpha = member["alpha"]

        log_lam = np.clip(
            alpha[None, :] + np.tanh(X_mat[:, sub_idx] @ W1 + b1) @ (w0[:, None] + Delta),
            -15.0,
            15.0,
        )
        lam = np.exp(log_lam)
        u = self.delta_eval_[None, :] * lam
        cum_u_prev = np.concatenate(
            [np.zeros((len(X_mat), 1), dtype=np.float64), np.cumsum(u[:, :-1], axis=1)],
            axis=1,
        )
        S_prev = np.exp(-cum_u_prev)
        mean_frac = np.where(u > 1e-8, -np.expm1(-u) / np.maximum(u, 1e-8), 1.0 - 0.5 * u)
        rmst = np.sum(S_prev * self.delta_eval_[None, :] * mean_frac, axis=1)
        return -rmst

    def fit(self, X: np.ndarray | pd.DataFrame, T: np.ndarray, E: np.ndarray) -> "BaggedPWENeuralHazard":
        Xs = self.prep_.fit_transform(np.asarray(X, dtype=np.float64))
        T = np.asarray(T, dtype=np.float64)
        E = (np.asarray(E) == 1).astype(np.int8)
        n, d = Xs.shape

        t_min = float(np.min(T)) - 1.0
        t_ev = T[E == 1]
        if len(t_ev) == 0 or d == 0:
            self.delta_eval_ = np.array([1.0], dtype=np.float64)
            self.members_ = []
            return self

        q_cuts = np.linspace(0.0, 1.0, self.n_intervals + 1)[1:-1]
        cuts = np.unique(np.quantile(t_ev, q_cuts)) if len(q_cuts) > 0 else np.array([], dtype=np.float64)
        edges = np.concatenate([[t_min], cuts, [np.inf]])
        K = len(edges) - 1

        t_cap = max(
            float(np.quantile(t_ev, 0.95)),
            float(cuts[-1]) + 30.0 if len(cuts) > 0 else t_min + 100.0,
        )
        eval_edges = np.concatenate([[t_min], cuts, [t_cap]])
        self.delta_eval_ = (eval_edges[1:] - eval_edges[:-1]) / 100.0

        D_exp = np.zeros((n, K), dtype=np.float64)
        Y_ev = np.zeros((n, K), dtype=np.float64)
        for k in range(K):
            lo = edges[k]
            hi = edges[k + 1]
            D_exp[:, k] = np.maximum(0.0, np.minimum(T, hi) - lo) / 100.0
            Y_ev[:, k] = ((E == 1) & (T > lo) & (T <= hi)).astype(np.float64)

        n_ev = max(float(np.sum(Y_ev)), 1.0)
        alpha_init = np.log(
            np.maximum(Y_ev.sum(axis=0), 0.5) / np.maximum(D_exp.sum(axis=0), 1e-6)
        )

        H = self.hidden_dim
        d_sub = max(min(16, d), int(round(self.subspace_frac * d)))
        d_sub = min(d_sub, d)

        members: list[dict[str, Any]] = []
        for b in range(self.n_bags):
            rng = np.random.default_rng(self.seed + 1009 * b)
            sub_idx = np.sort(rng.choice(d, size=d_sub, replace=False))
            X_sub = Xs[:, sub_idx]

            W1_0 = rng.normal(0.0, 1.0 / np.sqrt(d_sub), size=(d_sub, H))
            b1_0 = np.zeros(H, dtype=np.float64)
            w0_0 = rng.normal(0.0, 0.15 / np.sqrt(H), size=H)
            Delta_0 = np.zeros((H, K), dtype=np.float64)
            alpha_0 = alpha_init.copy()

            theta0 = np.concatenate([W1_0.ravel(), b1_0, w0_0, Delta_0.ravel(), alpha_0])
            loss_and_grad = self._make_loss_and_grad(X_sub, D_exp, Y_ev, n_ev, d_sub, H, K)
            res = minimize(
                loss_and_grad,
                theta0,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": self.max_iter, "ftol": 1e-9},
            )
            W1, b1, w0, Delta, alpha = self._unpack_params(res.x, d_sub, H, K)
            member: dict[str, Any] = {
                "sub_idx": sub_idx,
                "W1": W1,
                "b1": b1,
                "w0": w0,
                "Delta": Delta,
                "alpha": alpha,
            }
            r_tr = self._member_risk(Xs, member)
            member["mu_tr"] = float(np.mean(r_tr))
            member["std_tr"] = max(float(np.std(r_tr)), 1e-6)
            members.append(member)

        self.members_ = members
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        Xt = self.prep_.transform(np.asarray(X, dtype=np.float64))
        if not self.members_:
            return np.zeros(len(Xt), dtype=np.float64)
        preds = [
            (self._member_risk(Xt, m) - m["mu_tr"]) / m["std_tr"]
            for m in self.members_
        ]
        return np.mean(preds, axis=0).astype(np.float64)


def comparable_pairs_from_survival(T: np.ndarray, E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return index arrays (src, dst) of all comparable right-censored survival pairs."""
    T = np.asarray(T, dtype=np.float64)
    E = (np.asarray(E) == 1).astype(np.int8)
    ev = np.where(E == 1)[0]
    if len(ev) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    comp = (T[None, :] > T[ev, None]) | ((T[None, :] == T[ev, None]) & (E[None, :] == 0))
    ii, jj = np.where(comp)
    return ev[ii].astype(np.int64), jj.astype(np.int64)


def censored_pairwise_cindex_loss(
    preds: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    n_samples: int,
) -> float:
    """Right-censored smooth logistic pairwise C-index loss scaled by alpha = n_samples / |P|."""
    n_pairs = len(src)
    if n_pairs == 0 or n_samples <= 0:
        return 0.0
    preds = np.asarray(preds, dtype=np.float64)
    alpha = float(n_samples) / float(n_pairs)
    diff = np.clip(preds[src] - preds[dst], -30.0, 30.0)
    return float(alpha * np.sum(np.logaddexp(0.0, -diff)))


def censored_pairwise_cindex_grad_hess(
    preds: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic gradient and MM-majorized diagonal Hessian for right-censored pairwise C-index."""
    n = int(n_samples)
    grad = np.zeros(n, dtype=np.float64)
    hess = np.zeros(n, dtype=np.float64)
    n_pairs = len(src)
    if n_pairs == 0 or n <= 0:
        return grad, np.maximum(hess, 1e-3)
    preds = np.asarray(preds, dtype=np.float64)
    alpha = float(n) / float(n_pairs)
    diff = np.clip(preds[src] - preds[dst], -30.0, 30.0)
    p = 1.0 / (1.0 + np.exp(diff))
    w_g = alpha * p
    np.add.at(grad, src, -w_g)
    np.add.at(grad, dst, w_g)
    w_h = (2.0 * alpha) * p * (1.0 - p)
    np.add.at(hess, src, w_h)
    np.add.at(hess, dst, w_h)
    hess = np.maximum(hess, 1e-3)
    return grad, hess


class PairwiseCIndexGBDT:
    """Right-censored pairwise C-index analytic Newton GBDT combining depth-2 XGBoost hist
    and depth-2 extra_trees LightGBM with leak-free train-fold scale alignment."""

    def __init__(self, seed: int = 42, num_boost_round: int = 220) -> None:
        self.seed = int(seed)
        self.num_boost_round = int(num_boost_round)
        self.xgb_bst_: xgb.Booster | None = None
        self.lgb_mdl_: lgb.LGBMRegressor | None = None
        self.mu_xgb_: float = 0.0
        self.sd_xgb_: float = 1.0
        self.mu_lgb_: float = 0.0
        self.sd_lgb_: float = 1.0
        self.is_degenerate_: bool = False

    def fit(self, X: np.ndarray | pd.DataFrame, T: np.ndarray, E: np.ndarray) -> "PairwiseCIndexGBDT":
        X_arr = np.asarray(X, dtype=np.float32)
        n = X_arr.shape[0]
        src, dst = comparable_pairs_from_survival(T, E)
        if len(src) == 0 or n == 0:
            self.is_degenerate_ = True
            self.xgb_bst_ = None
            self.lgb_mdl_ = None
            self.mu_xgb_, self.sd_xgb_ = 0.0, 1.0
            self.mu_lgb_, self.sd_lgb_ = 0.0, 1.0
            return self

        self.is_degenerate_ = False

        # Submodel A: XGBoost hist depth-2 with custom pairwise C-index objective
        def xgb_obj(preds: np.ndarray, _dtrain: xgb.DMatrix) -> tuple[np.ndarray, np.ndarray]:
            return censored_pairwise_cindex_grad_hess(preds, src, dst, n)

        dtrain = xgb.DMatrix(X_arr)
        xgb_params = dict(
            tree_method="hist",
            max_depth=2,
            min_child_weight=25.0,
            learning_rate=0.03,
            subsample=0.75,
            colsample_bytree=0.35,
            reg_alpha=1.0,
            reg_lambda=15.0,
            base_score=0.0,
            seed=self.seed,
            nthread=4,
        )
        self.xgb_bst_ = xgb.train(
            xgb_params,
            dtrain,
            num_boost_round=self.num_boost_round,
            obj=xgb_obj,
            verbose_eval=False,
        )

        # Submodel B: LightGBM extra_trees depth-2 with custom pairwise C-index objective
        def lgb_obj(_y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return censored_pairwise_cindex_grad_hess(y_pred, src, dst, n)

        self.lgb_mdl_ = lgb.LGBMRegressor(
            objective=lgb_obj,
            max_depth=2,
            num_leaves=4,
            min_child_samples=30,
            min_child_weight=25.0,
            extra_trees=True,
            learning_rate=0.03,
            n_estimators=self.num_boost_round,
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.35,
            reg_alpha=1.0,
            reg_lambda=15.0,
            random_state=self.seed + 997,
            n_jobs=4,
            verbose=-1,
        )
        self.lgb_mdl_.fit(X_arr, np.zeros(n, dtype=np.float64))

        # Leak-free train-fold scale alignment
        p_xgb_tr = np.asarray(self.xgb_bst_.predict(dtrain), dtype=np.float64)
        p_lgb_tr = np.asarray(self.lgb_mdl_.predict(X_arr), dtype=np.float64)
        self.mu_xgb_ = float(p_xgb_tr.mean())
        self.sd_xgb_ = max(float(p_xgb_tr.std()), 1e-6)
        self.mu_lgb_ = float(p_lgb_tr.mean())
        self.sd_lgb_ = max(float(p_lgb_tr.std()), 1e-6)
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        if self.is_degenerate_:
            return np.zeros(X_arr.shape[0], dtype=np.float64)
        assert self.xgb_bst_ is not None and self.lgb_mdl_ is not None
        p_xgb = np.asarray(self.xgb_bst_.predict(xgb.DMatrix(X_arr)), dtype=np.float64)
        p_lgb = np.asarray(self.lgb_mdl_.predict(X_arr), dtype=np.float64)
        z_xgb = (p_xgb - self.mu_xgb_) / self.sd_xgb_
        z_lgb = (p_lgb - self.mu_lgb_) / self.sd_lgb_
        return (0.5 * z_xgb + 0.5 * z_lgb).astype(np.float64)


DEFAULT_VIEW_WEIGHTS: tuple[float, ...] = (0.55, 0.25, 0.06, 0.05, 0.05, 0.04)


def make_stratified_view_assignment(
    n_samples: int,
    view_weights: Sequence[float],
    n_rotations: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Quasi-Monte Carlo stratified cyclic view rotation assignment of shape (n_rotations, n_samples).

    Preserves exactly 1 row per patient in every rotation while guaranteeing balanced view coverage
    across rotations without duplicate-patient risk-set ties or subsample collapse.
    """
    n = int(n_samples)
    B = int(n_rotations)
    pi = np.asarray(view_weights, dtype=np.float64)
    if pi.ndim != 1 or len(pi) == 0 or float(pi.sum()) <= 0.0:
        raise ValueError("view_weights must be a 1D sequence with positive sum")
    pi = pi / float(pi.sum())
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    u0 = (perm.astype(np.float64) + 0.5) / float(n)
    cdf = np.cumsum(pi)
    cdf[-1] = 1.0 + 1e-12
    view_idx = np.empty((B, n), dtype=np.int64)
    for b in range(B):
        u_b = (u0 + float(b) / float(B)) % 1.0
        view_idx[b] = np.searchsorted(cdf, u_b, side="right")
    return view_idx


class MultiViewPenalizedCoxPH:
    """Exact Breslow L2 Cox PH marginalized over multiple clinical observation views.

    Fits the fold preprocessor strictly on canonical view X_views[0] (X99_tr) and projects
    auxiliary views m >= 1 via transform() into the exact same coordinate system. Computes
    an independent n_tr-patient Breslow partial likelihood per view (no cross-view duplicate ties)
    and minimizes their convex pi-weighted combination + 0.5 * l2_alpha * ||w||_2^2.
    """

    def __init__(
        self,
        l2_alpha: float = 1.0,
        view_weights: tuple[float, ...] = DEFAULT_VIEW_WEIGHTS,
        max_iter: int = 300,
        preprocessor: FoldPreprocessor | None = None,
    ) -> None:
        self.l2_alpha = float(l2_alpha)
        self.view_weights = tuple(float(w) for w in view_weights)
        self.max_iter = int(max_iter)
        self.prep_ = preprocessor if preprocessor is not None else FoldPreprocessor()
        self.coef_: np.ndarray | None = None

    @staticmethod
    def _build_loss_and_grad(
        Z_s: np.ndarray,
        E_s: np.ndarray,
        block_ends: np.ndarray,
        sample_block: np.ndarray,
        events_per_block: np.ndarray,
        n_events: float,
        pi: np.ndarray,
        alpha: float,
    ) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
        active_m = [m for m in range(Z_s.shape[0]) if pi[m] > 0.0]

        def nll_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            total_loss = 0.0
            total_grad = np.zeros_like(w, dtype=np.float64)
            for m in active_m:
                Zm = Z_s[m]
                eta = np.clip(Zm @ w, -30.0, 30.0)
                eta_shift = eta - np.max(eta)
                exp_eta = np.exp(eta_shift)
                cum_exp = np.cumsum(exp_eta)
                s0_block = cum_exp[block_ends]
                log_s0_block = np.log(np.maximum(s0_block, 1e-300))
                loss_m = (
                    -np.sum(E_s * eta_shift) + np.sum(events_per_block * log_s0_block)
                ) / n_events
                inv_s0_d = events_per_block / np.maximum(s0_block, 1e-300)
                rev_cum = np.cumsum(inv_s0_d[::-1])[::-1]
                d_eta_m = (-E_s + exp_eta * rev_cum[sample_block]) / n_events
                wm = float(pi[m])
                total_loss += wm * float(loss_m)
                total_grad += wm * (Zm.T @ d_eta_m)

            total_loss += 0.5 * alpha * float(np.dot(w, w))
            total_grad += alpha * w
            return float(total_loss), total_grad

        return nll_and_grad

    def fit(self, X: np.ndarray | pd.DataFrame, T: np.ndarray, E: np.ndarray) -> "MultiViewPenalizedCoxPH":
        return self.fit_views([X], T, E)

    def fit_views(
        self,
        X_views: Sequence[np.ndarray | pd.DataFrame],
        T: np.ndarray,
        E: np.ndarray,
    ) -> "MultiViewPenalizedCoxPH":
        M = len(X_views)
        if M == 0:
            raise ValueError("X_views must be non-empty")
        pi = np.asarray(self.view_weights[:M], dtype=np.float64)
        if len(pi) != M or float(pi.sum()) <= 0.0:
            raise ValueError(f"Invalid view_weights for M={M}: {self.view_weights}")
        pi = pi / float(pi.sum())

        Z0 = self.prep_.fit_transform(np.asarray(X_views[0], dtype=np.float64))
        Z_list = [Z0] + [self.prep_.transform(np.asarray(X_views[m], dtype=np.float64)) for m in range(1, M)]

        T = np.asarray(T, dtype=np.float64)
        E = np.asarray(E, dtype=np.float64)
        order = np.argsort(-T, kind="mergesort")
        T_s = T[order]
        E_s = E[order]
        Z_s = np.stack([Z[order] for Z in Z_list], axis=0)
        n = len(T_s)
        p_kept = Z_s.shape[2]
        n_events = float(E_s.sum())
        if n_events <= 0 or p_kept == 0:
            self.coef_ = np.zeros(p_kept, dtype=np.float64)
            return self

        is_block_end = np.empty(n, dtype=bool)
        is_block_end[:-1] = T_s[:-1] != T_s[1:]
        is_block_end[-1] = True
        block_ends = np.where(is_block_end)[0]
        block_starts = np.concatenate(([0], block_ends[:-1] + 1))
        n_blocks = len(block_ends)

        sample_block = np.empty(n, dtype=np.int64)
        events_per_block = np.zeros(n_blocks, dtype=np.float64)
        for b, (s, e) in enumerate(zip(block_starts, block_ends)):
            sample_block[s : e + 1] = b
            events_per_block[b] = E_s[s : e + 1].sum()

        nll_and_grad = self._build_loss_and_grad(
            Z_s=Z_s,
            E_s=E_s,
            block_ends=block_ends,
            sample_block=sample_block,
            events_per_block=events_per_block,
            n_events=n_events,
            pi=pi,
            alpha=self.l2_alpha,
        )
        w0 = np.zeros(p_kept, dtype=np.float64)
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
        return self.prep_.transform(np.asarray(X, dtype=np.float64)) @ self.coef_


class MultiViewPairwiseRanker:
    """Direct smooth logistic Harrell's C-index ranker marginalized over multiple observation views.

    Fits preprocessor strictly on X_views[0] (X99_tr) and projects auxiliary views via transform().
    Computes comparable right-censored pairs once from (T, E) and minimizes the convex pi-weighted
    pairwise logistic loss + 0.5 * l2_alpha * ||w||_2^2.
    """

    def __init__(
        self,
        l2_alpha: float = 0.5,
        view_weights: tuple[float, ...] = DEFAULT_VIEW_WEIGHTS,
        max_iter: int = 250,
        preprocessor: FoldPreprocessor | None = None,
    ) -> None:
        self.l2_alpha = float(l2_alpha)
        self.view_weights = tuple(float(w) for w in view_weights)
        self.max_iter = int(max_iter)
        self.prep_ = preprocessor if preprocessor is not None else FoldPreprocessor()
        self.coef_: np.ndarray | None = None

    @staticmethod
    def _build_loss_and_grad(
        Z_views: np.ndarray,
        src: np.ndarray,
        dst: np.ndarray,
        n_samples: int,
        pi: np.ndarray,
        alpha: float,
    ) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
        active_m = [m for m in range(Z_views.shape[0]) if pi[m] > 0.0]
        n_pairs = float(len(src))

        def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            total_loss = 0.0
            total_grad = np.zeros_like(w, dtype=np.float64)
            for m in active_m:
                Zm = Z_views[m]
                eta_m = Zm @ w
                diff_m = np.clip(eta_m[src] - eta_m[dst], -30.0, 30.0)
                loss_m = float(np.logaddexp(0.0, -diff_m).mean())
                sig_m = -1.0 / (1.0 + np.exp(diff_m)) / n_pairs
                d_eta_m = (
                    np.bincount(src, weights=sig_m, minlength=n_samples)
                    - np.bincount(dst, weights=sig_m, minlength=n_samples)
                )
                wm = float(pi[m])
                total_loss += wm * loss_m
                total_grad += wm * (Zm.T @ d_eta_m)

            total_loss += 0.5 * alpha * float(np.dot(w, w))
            total_grad += alpha * w
            return float(total_loss), total_grad

        return loss_and_grad

    def fit(self, X: np.ndarray | pd.DataFrame, T: np.ndarray, E: np.ndarray) -> "MultiViewPairwiseRanker":
        return self.fit_views([X], T, E)

    def fit_views(
        self,
        X_views: Sequence[np.ndarray | pd.DataFrame],
        T: np.ndarray,
        E: np.ndarray,
    ) -> "MultiViewPairwiseRanker":
        M = len(X_views)
        if M == 0:
            raise ValueError("X_views must be non-empty")
        pi = np.asarray(self.view_weights[:M], dtype=np.float64)
        if len(pi) != M or float(pi.sum()) <= 0.0:
            raise ValueError(f"Invalid view_weights for M={M}: {self.view_weights}")
        pi = pi / float(pi.sum())

        Z0 = self.prep_.fit_transform(np.asarray(X_views[0], dtype=np.float64))
        Z_views = np.stack(
            [Z0] + [self.prep_.transform(np.asarray(X_views[m], dtype=np.float64)) for m in range(1, M)],
            axis=0,
        )
        n = len(T)
        p_kept = Z_views.shape[2]
        src, dst = comparable_pairs_from_survival(T, E)
        if len(src) == 0 or p_kept == 0:
            self.coef_ = np.zeros(p_kept, dtype=np.float64)
            return self

        loss_and_grad = self._build_loss_and_grad(
            Z_views=Z_views,
            src=src,
            dst=dst,
            n_samples=n,
            pi=pi,
            alpha=self.l2_alpha,
        )
        res = minimize(
            loss_and_grad,
            np.zeros(p_kept, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter, "ftol": 1e-10},
        )
        self.coef_ = res.x
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        assert self.coef_ is not None
        return self.prep_.transform(np.asarray(X, dtype=np.float64)) @ self.coef_


class StratifiedViewTreeEnsemble:
    """Quasi-Monte Carlo stratified cyclic view-rotation wrapper for tree models (XGBCox, XGBAFT).

    Trains B submodels each on exactly n_tr unique patients (1 row per patient, native NaN preserved)
    with deterministically rotated clinical views, then averages raw risk predictions.
    """

    def __init__(
        self,
        base_factory: Callable[[int], Any],
        view_weights: tuple[float, ...] = DEFAULT_VIEW_WEIGHTS,
        n_rotations: int = 5,
        seed: int = 42,
    ) -> None:
        self.base_factory = base_factory
        self.view_weights = tuple(float(w) for w in view_weights)
        self.n_rotations = int(n_rotations)
        self.seed = int(seed)
        self.models_: list[Any] = []

    def fit(self, X: np.ndarray | pd.DataFrame, T: np.ndarray, E: np.ndarray) -> "StratifiedViewTreeEnsemble":
        return self.fit_views([X], T, E)

    def fit_views(
        self,
        X_views: Sequence[np.ndarray | pd.DataFrame],
        T: np.ndarray,
        E: np.ndarray,
    ) -> "StratifiedViewTreeEnsemble":
        M = len(X_views)
        if M == 0:
            raise ValueError("X_views must be non-empty")
        if M == 1:
            mdl = self.base_factory(self.seed)
            mdl.fit(X_views[0], T, E)
            self.models_ = [mdl]
            return self

        X_stack = np.stack([np.asarray(Xv) for Xv in X_views], axis=0)
        n = len(T)
        view_idx = make_stratified_view_assignment(
            n_samples=n,
            view_weights=self.view_weights[:M],
            n_rotations=self.n_rotations,
            seed=self.seed,
        )
        rows = np.arange(n)
        models: list[Any] = []
        for b in range(self.n_rotations):
            X_rot_b = X_stack[view_idx[b], rows]
            mdl_b = self.base_factory(self.seed + 131 * b)
            mdl_b.fit(X_rot_b, T, E)
            models.append(mdl_b)
        self.models_ = models
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        assert self.models_, "StratifiedViewTreeEnsemble is not fitted"
        preds = [np.asarray(m.predict(X), dtype=np.float64) for m in self.models_]
        return np.mean(preds, axis=0).astype(np.float64)


class MultiViewExtraTreesMartingale:
    """Multi-view ExtraTrees on fold-internal Nelson-Aalen martingale residuals via stratified view rotation.

    Fits FoldPreprocessor strictly on canonical view X_views[0] (X99_tr) and computes martingale
    target once from (T, E). Trains B rotated ExtraTrees forests (n_estimators_per_rot each,
    min_samples_leaf=15 unique patients) and averages predictions.
    """

    def __init__(
        self,
        seed: int = 42,
        view_weights: tuple[float, ...] = DEFAULT_VIEW_WEIGHTS,
        n_rotations: int = 5,
        n_estimators_per_rot: int = 100,
        preprocessor: FoldPreprocessor | None = None,
    ) -> None:
        self.seed = int(seed)
        self.view_weights = tuple(float(w) for w in view_weights)
        self.n_rotations = int(n_rotations)
        self.n_estimators_per_rot = int(n_estimators_per_rot)
        self.prep_ = preprocessor if preprocessor is not None else FoldPreprocessor()
        self.models_: list[ExtraTreesRegressor] = []

    def fit(self, X: np.ndarray | pd.DataFrame, T: np.ndarray, E: np.ndarray) -> "MultiViewExtraTreesMartingale":
        return self.fit_views([X], T, E)

    def fit_views(
        self,
        X_views: Sequence[np.ndarray | pd.DataFrame],
        T: np.ndarray,
        E: np.ndarray,
    ) -> "MultiViewExtraTreesMartingale":
        M = len(X_views)
        if M == 0:
            raise ValueError("X_views must be non-empty")
        Z0 = self.prep_.fit_transform(np.asarray(X_views[0], dtype=np.float64))
        Z_stack = np.stack(
            [Z0] + [self.prep_.transform(np.asarray(X_views[m], dtype=np.float64)) for m in range(1, M)],
            axis=0,
        )
        m_target = nelson_aalen_martingale(T, E)
        n = len(T)
        view_idx = make_stratified_view_assignment(
            n_samples=n,
            view_weights=self.view_weights[:M],
            n_rotations=self.n_rotations,
            seed=self.seed,
        )
        rows = np.arange(n)
        models: list[ExtraTreesRegressor] = []
        for b in range(self.n_rotations):
            Z_rot_b = Z_stack[view_idx[b], rows]
            et_b = ExtraTreesRegressor(
                n_estimators=self.n_estimators_per_rot,
                max_depth=5,
                min_samples_leaf=15,
                max_features=0.35,
                random_state=self.seed + 131 * b,
                n_jobs=4,
            )
            et_b.fit(Z_rot_b, m_target)
            models.append(et_b)
        self.models_ = models
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        assert self.models_, "MultiViewExtraTreesMartingale is not fitted"
        Zt = self.prep_.transform(np.asarray(X, dtype=np.float64))
        preds = [np.asarray(m.predict(Zt), dtype=np.float64) for m in self.models_]
        return np.mean(preds, axis=0).astype(np.float64)


class EmpiricalProbitCalibrator:
    """Zero-transduction empirical probit score calibrator fitted strictly on fold-internal OOF scores.

    Maps any scalar risk prediction monotonically to a bounded Gaussian probit scale using only
    the sorted training OOF distribution (single-row inference invariant, zero batch dependence).
    """

    def __init__(self, clip_u: tuple[float, float] = (0.01, 0.99)) -> None:
        self.clip_u = (float(clip_u[0]), float(clip_u[1]))
        self.is_constant_: bool = True
        self.sorted_: np.ndarray | None = None
        self.median_: float = 0.0
        self.g_mean_: float = 0.0
        self.g_std_: float = 1.0

    def fit(self, y_oof: np.ndarray) -> "EmpiricalProbitCalibrator":
        y = np.asarray(y_oof, dtype=np.float64).ravel()
        assert np.isfinite(y).all(), "EmpiricalProbitCalibrator.fit requires all finite y_oof"
        if len(y) == 0 or float(np.std(y)) <= 1e-12:
            self.is_constant_ = True
            self.sorted_ = np.sort(y)
            self.median_ = float(np.median(self.sorted_)) if len(y) > 0 else 0.0
            self.g_mean_ = 0.0
            self.g_std_ = 1.0
            return self

        self.is_constant_ = False
        self.sorted_ = np.sort(y)
        self.median_ = float(np.median(self.sorted_))
        n = float(len(self.sorted_))
        pos_l = np.searchsorted(self.sorted_, y, side="left")
        pos_r = np.searchsorted(self.sorted_, y, side="right")
        u = np.clip((0.5 * (pos_l + pos_r) + 0.5) / (n + 1.0), self.clip_u[0], self.clip_u[1])
        g = norm.ppf(u)
        self.g_mean_ = float(np.mean(g))
        self.g_std_ = max(float(np.std(g)), 1e-6)
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if self.is_constant_:
            return np.zeros(len(y_arr), dtype=np.float64)
        assert self.sorted_ is not None
        n = float(len(self.sorted_))
        y_safe = np.where(np.isfinite(y_arr), y_arr, self.median_)
        pos_l = np.searchsorted(self.sorted_, y_safe, side="left")
        pos_r = np.searchsorted(self.sorted_, y_safe, side="right")
        u = np.clip((0.5 * (pos_l + pos_r) + 0.5) / (n + 1.0), self.clip_u[0], self.clip_u[1])
        return ((norm.ppf(u) - self.g_mean_) / self.g_std_).astype(np.float64)

    def transform_ecdf(self, y: np.ndarray) -> np.ndarray:
        """Zero-cost zero-transduction uniform ECDF mapping scaled to unit variance (~sqrt(12))."""
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if self.is_constant_:
            return np.zeros(len(y_arr), dtype=np.float64)
        assert self.sorted_ is not None
        n = float(len(self.sorted_))
        y_safe = np.where(np.isfinite(y_arr), y_arr, self.median_)
        pos_l = np.searchsorted(self.sorted_, y_safe, side="left")
        pos_r = np.searchsorted(self.sorted_, y_safe, side="right")
        u = (0.5 * (pos_l + pos_r) + 0.5) / (n + 1.0)
        return ((u - 0.5) * np.sqrt(12.0)).astype(np.float64)


def simplex_concordance_objective(
    Z_oof: np.ndarray,
    T: np.ndarray,
    E: np.ndarray,
    tau: float = 1.5,
    l2_reg: float = 0.25,
) -> tuple[Callable[[np.ndarray], tuple[float, np.ndarray]], np.ndarray, int]:
    """Build strongly convex L2-shrunk pairwise Harrell logistic loss and analytic gradient."""
    Z = np.asarray(Z_oof, dtype=np.float64)
    T_arr = np.asarray(T, dtype=np.float64)
    E_arr = (np.asarray(E) == 1).astype(np.int8)
    n, m = Z.shape
    w0 = np.full(m, 1.0 / m, dtype=np.float64)
    src, dst = comparable_pairs_from_survival(T_arr, E_arr)
    n_pairs = len(src)
    tau_f = float(tau)
    l2_f = float(l2_reg)

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        w_arr = np.asarray(w, dtype=np.float64)
        dw = w_arr - w0
        if n_pairs == 0:
            return float(0.5 * l2_f * np.dot(dw, dw)), (l2_f * dw).astype(np.float64)
        eta = Z @ w_arr
        diff = np.clip(tau_f * (eta[src] - eta[dst]), -30.0, 30.0)
        loss = float(np.logaddexp(0.0, -diff).mean()) + 0.5 * l2_f * float(np.dot(dw, dw))
        sig = -tau_f / ((1.0 + np.exp(diff)) * float(n_pairs))
        d_eta = (
            np.bincount(src, weights=sig, minlength=n)
            - np.bincount(dst, weights=sig, minlength=n)
        )
        grad = Z.T @ d_eta + l2_f * dw
        return loss, grad.astype(np.float64)

    return loss_and_grad, w0, n_pairs


def _project_bounded_simplex(x: np.ndarray, w_min: float, w_max: float) -> np.ndarray:
    """Exact Euclidean projection onto {w : w_min <= w <= w_max, sum(w) == 1} via bisection."""
    x_arr = np.asarray(x, dtype=np.float64)
    lo = float(np.min(x_arr) - w_max - 1.0)
    hi = float(np.max(x_arr) - w_min + 1.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        s = float(np.sum(np.clip(x_arr - mid, w_min, w_max)))
        if s > 1.0:
            lo = mid
        else:
            hi = mid
    w = np.clip(x_arr - 0.5 * (lo + hi), w_min, w_max)
    return w.astype(np.float64)


def fit_simplex_concordance_weights(
    Z_oof: np.ndarray,
    T: np.ndarray,
    E: np.ndarray,
    tau: float = 1.5,
    l2_reg: float = 0.25,
    w_min: float = 0.02,
    w_max: float = 0.45,
) -> np.ndarray:
    """Optimize strongly convex L2-shrunk pairwise Harrell logistic loss on the bounded simplex."""
    Z = np.asarray(Z_oof, dtype=np.float64)
    m = Z.shape[1]
    w_min_f = float(w_min)
    w_max_f = float(w_max)
    if m * w_min_f > 1.0 + 1e-12 or m * w_max_f < 1.0 - 1e-12:
        raise ValueError(f"Infeasible simplex bounds [{w_min_f}, {w_max_f}] for M={m}")

    loss_and_grad, w0, n_pairs = simplex_concordance_objective(
        Z_oof=Z, T=T, E=E, tau=tau, l2_reg=l2_reg
    )
    if n_pairs <= 0:
        return w0

    bounds = [(w_min_f, w_max_f)] * m
    eq_cons = {
        "type": "eq",
        "fun": lambda w: float(np.sum(w) - 1.0),
        "jac": lambda _w: np.ones(m, dtype=np.float64),
    }
    res = minimize(
        loss_and_grad,
        w0,
        method="SLSQP",
        jac=True,
        bounds=bounds,
        constraints=eq_cons,
        options={"ftol": 1e-12, "maxiter": 200},
    )
    w = _project_bounded_simplex(res.x if np.isfinite(res.x).all() else w0, w_min_f, w_max_f)
    return w


def _predict_maybe_single_thread(mdl: Any, X_query: np.ndarray, single_thread: bool = False) -> np.ndarray:
    """Predict with optional single-threaded ExtraTrees execution for exact perturbation tests."""
    orig_n_jobs = None
    if single_thread and hasattr(mdl, "mdl_") and hasattr(mdl.mdl_, "n_jobs"):
        orig_n_jobs = mdl.mdl_.n_jobs
        mdl.mdl_.n_jobs = 1
    try:
        return np.asarray(mdl.predict(X_query), dtype=np.float64).ravel()
    finally:
        if orig_n_jobs is not None:
            mdl.mdl_.n_jobs = orig_n_jobs


@dataclass
class NestedCalibratedModelFold:
    """Outer-fold calibrated & subbagged base model artifact fitted strictly on outer tr_idx."""

    mdl_full: Any
    mu_full: float
    inner_models: list[tuple[Any, float]]
    cal_probit: EmpiricalProbitCalibrator
    raw_oof: np.ndarray
    z_oof_probit: np.ndarray
    z_oof_ecdf: np.ndarray

    def predict_calibrated(
        self,
        X_query: np.ndarray,
        mode: str = "probit",
        single_thread: bool = False,
    ) -> np.ndarray:
        X_arr = np.asarray(X_query, dtype=np.float64)
        cal_fn = self.cal_probit.transform if mode == "probit" else self.cal_probit.transform_ecdf
        p_full = _predict_maybe_single_thread(self.mdl_full, X_arr, single_thread=single_thread)
        z_full = cal_fn(p_full - self.mu_full)
        k_inner = len(self.inner_models)
        if k_inner == 0:
            return z_full
        z_inner_sum = np.zeros(len(X_arr), dtype=np.float64)
        for mdl_k, mu_k in self.inner_models:
            p_k = _predict_maybe_single_thread(mdl_k, X_arr, single_thread=single_thread)
            z_inner_sum += cal_fn(p_k - mu_k)
        return (0.5 * z_full + (0.5 / float(k_inner)) * z_inner_sum).astype(np.float64)


def fit_nested_calibrated_model_fold(
    model_fn: Callable[[int], Any],
    X_tr: np.ndarray,
    T_tr: np.ndarray,
    E_tr: np.ndarray,
    rep: int,
    fold: int,
    inner_splits: int = 5,
    clip_u: tuple[float, float] = (0.01, 0.99),
) -> NestedCalibratedModelFold:
    """Fit inner-5-fold OOF zero-transduction empirical probit calibrator + full-fold subbagger."""
    X_arr = np.asarray(X_tr, dtype=np.float64)
    T_arr = np.asarray(T_tr, dtype=np.float64)
    E_arr = np.asarray(E_tr, dtype=np.int64)
    n_tr = len(T_arr)

    inner_df = pd.DataFrame({"PROGRESS": E_arr, "PROGRESSDAY": T_arr})
    inner_folds = make_survival_folds(
        inner_df,
        n_splits=inner_splits,
        n_repeats=1,
        base_seed=1000 + int(rep) * 100 + int(fold),
    )

    outer_seed = 42 + int(rep) * 1000 + int(fold) * 17
    raw_oof = np.zeros(n_tr, dtype=np.float64)
    inner_models: list[tuple[Any, float]] = []

    for _, k, in_tr, in_va in inner_folds:
        mdl_k = model_fn(outer_seed + 101 * (int(k) + 1))
        mdl_k.fit(X_arr[in_tr], T_arr[in_tr], E_arr[in_tr])
        mu_k = float(np.mean(mdl_k.predict(X_arr[in_tr])))
        raw_oof[in_va] = np.asarray(mdl_k.predict(X_arr[in_va]), dtype=np.float64).ravel() - mu_k
        inner_models.append((mdl_k, mu_k))

    mdl_full = model_fn(outer_seed)
    mdl_full.fit(X_arr, T_arr, E_arr)
    mu_full = float(np.mean(mdl_full.predict(X_arr)))

    cal_probit = EmpiricalProbitCalibrator(clip_u=clip_u).fit(raw_oof)
    z_oof_probit = cal_probit.transform(raw_oof)
    z_oof_ecdf = cal_probit.transform_ecdf(raw_oof)

    return NestedCalibratedModelFold(
        mdl_full=mdl_full,
        mu_full=mu_full,
        inner_models=inner_models,
        cal_probit=cal_probit,
        raw_oof=raw_oof,
        z_oof_probit=z_oof_probit,
        z_oof_ecdf=z_oof_ecdf,
    )


class NestedProbitConcordanceStacker:
    """Outer-fold zero-transduction nested-OOF probit calibrator + bounded-simplex C-index stacker."""

    def __init__(
        self,
        specs: Sequence[tuple[str, str, str, Callable[[int], Any]]],
        tau: float = 1.5,
        l2_reg: float = 0.25,
        w_min: float = 0.02,
        w_max: float = 0.45,
        inner_splits: int = 5,
        clip_u: tuple[float, float] = (0.01, 0.99),
    ) -> None:
        self.specs = list(specs)
        self.tau = float(tau)
        self.l2_reg = float(l2_reg)
        self.w_min = float(w_min)
        self.w_max = float(w_max)
        self.inner_splits = int(inner_splits)
        self.clip_u = (float(clip_u[0]), float(clip_u[1]))
        self.fitted_models_: list[tuple[str, str, NestedCalibratedModelFold]] = []
        self.weights_probit_: np.ndarray | None = None
        self.weights_ecdf_: np.ndarray | None = None

    def fit(
        self,
        views_tr: dict[str, np.ndarray],
        T_tr: np.ndarray,
        E_tr: np.ndarray,
        rep: int,
        fold: int,
        fold_model_cache: dict[tuple[str, str, str, int, int], NestedCalibratedModelFold] | None = None,
    ) -> "NestedProbitConcordanceStacker":
        fitted: list[tuple[str, str, NestedCalibratedModelFold]] = []
        z_probit_cols: list[np.ndarray] = []
        z_ecdf_cols: list[np.ndarray] = []

        for model_name, view_key, prep_tag, model_fn in self.specs:
            key = (model_name, view_key, prep_tag, int(rep), int(fold))
            if fold_model_cache is not None and key in fold_model_cache:
                art = fold_model_cache[key]
            else:
                art = fit_nested_calibrated_model_fold(
                    model_fn=model_fn,
                    X_tr=views_tr[view_key],
                    T_tr=T_tr,
                    E_tr=E_tr,
                    rep=rep,
                    fold=fold,
                    inner_splits=self.inner_splits,
                    clip_u=self.clip_u,
                )
                if fold_model_cache is not None:
                    fold_model_cache[key] = art
            fitted.append((model_name, view_key, art))
            z_probit_cols.append(art.z_oof_probit)
            z_ecdf_cols.append(art.z_oof_ecdf)

        self.fitted_models_ = fitted
        Z_oof_probit = np.column_stack(z_probit_cols)
        Z_oof_ecdf = np.column_stack(z_ecdf_cols)
        self.weights_probit_ = fit_simplex_concordance_weights(
            Z_oof_probit, T_tr, E_tr,
            tau=self.tau, l2_reg=self.l2_reg, w_min=self.w_min, w_max=self.w_max,
        )
        self.weights_ecdf_ = fit_simplex_concordance_weights(
            Z_oof_ecdf, T_tr, E_tr,
            tau=self.tau, l2_reg=self.l2_reg, w_min=self.w_min, w_max=self.w_max,
        )
        return self

    def predict(
        self,
        views_query: dict[str, np.ndarray],
        mode: str = "probit",
        equal_weights: bool = False,
        single_thread: bool = False,
    ) -> np.ndarray:
        assert self.fitted_models_, "NestedProbitConcordanceStacker is not fitted"
        assert self.weights_probit_ is not None and self.weights_ecdf_ is not None
        z_cols = [
            art.predict_calibrated(views_query[view_key], mode=mode, single_thread=single_thread)
            for _m, view_key, art in self.fitted_models_
        ]
        Z_mat = np.column_stack(z_cols)
        if equal_weights:
            w = np.full(len(self.fitted_models_), 1.0 / len(self.fitted_models_), dtype=np.float64)
        else:
            w = self.weights_probit_ if mode == "probit" else self.weights_ecdf_
        return (Z_mat @ w).astype(np.float64)
