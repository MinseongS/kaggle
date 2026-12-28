"""Exact competition evaluation metrics for Novartis Breast Cancer Progression Prediction.

Official metric: Domain-Stratified Harrell's Concordance Index:
    Score = 0.5 * C_index(STUDYTYPE == 1) + 0.5 * C_index(STUDYTYPE == 2)
Convention: higher `prediction` = HIGHER RISK (earlier progression). Ties count 0.5.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def harrell_cindex(T: np.ndarray, E: np.ndarray, risk: np.ndarray) -> float:
    """Exact O(N^2) vectorized Harrell's C-index (N ~ 1146 -> <2ms).
    Higher risk means earlier progression (smaller T when E == 1).
    """
    T = np.asarray(T, dtype=np.float64)
    E = np.asarray(E, dtype=np.int8)
    r = np.asarray(risk, dtype=np.float64)
    if not np.isfinite(r).all():
        raise ValueError("Non-finite risk predictions")

    ev = np.where(E == 1)[0]
    if len(ev) == 0:
        return 0.5
    # Comparable pair (i, j): E_i == 1 and (T_j > T_i or (T_j == T_i and E_j == 0))
    Ti = T[ev, None]
    Tj = T[None, :]
    Ej = E[None, :]
    comp = (Tj > Ti) | ((Tj == Ti) & (Ej == 0))
    n_comp = int(comp.sum())
    if n_comp == 0:
        return 0.5

    ri = r[ev, None]
    rj = r[None, :]
    concordant = ((ri > rj) & comp).sum()
    tied = ((ri == rj) & comp).sum()
    return float((concordant + 0.5 * tied) / n_comp)


def domain_stratified_cindex(
    T: np.ndarray, E: np.ndarray, risk: np.ndarray, studytype: np.ndarray
) -> tuple[float, dict[int, float]]:
    """Compute official Domain-Stratified Harrell's C-index across STUDYTYPE domains."""
    st = np.asarray(studytype)
    per_domain: dict[int, float] = {}
    for d in sorted(np.unique(st)):
        mask = st == d
        if mask.sum() >= 2 and (E[mask] == 1).sum() >= 1:
            per_domain[int(d)] = harrell_cindex(T[mask], E[mask], risk[mask])
    score = float(np.mean(list(per_domain.values()))) if per_domain else 0.5
    return score, per_domain


def rank_within_studytype(risk: np.ndarray, studytype: np.ndarray) -> np.ndarray:
    """Rank-normalize predictions into (0, 1) separately inside each STUDYTYPE."""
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
    """Null Nelson-Aalen martingale residual M_i = E_i - H0(T_i). Higher = higher risk."""
    T = np.asarray(T, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    ut = np.unique(T)
    d = np.array([E[T == t].sum() for t in ut], dtype=np.float64)
    nrisk = np.array([(T >= t).sum() for t in ut], dtype=np.float64)
    H = np.cumsum(d / np.maximum(nrisk, 1.0))
    return E - H[np.searchsorted(ut, T)]
