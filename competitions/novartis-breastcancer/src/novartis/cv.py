"""Deterministic 5-fold x 3-repeat Stratified Survival CV for Novartis Breast Cancer."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def make_survival_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    n_repeats: int = 3,
    base_seed: int = 42,
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Return list of (repeat_idx, fold_idx, train_idx, val_idx) stratified by (PROGRESS, time_bin)."""
    E = df["PROGRESS"].astype(int).values
    T = df["PROGRESSDAY"].astype(float).values
    # Bin event times into 4 quartiles within each event status for balanced survival folds
    strat = np.zeros(len(df), dtype=int)
    for ev in (0, 1):
        mask = E == ev
        q = pd.qcut(T[mask], q=4, labels=False, duplicates="drop")
        strat[mask] = ev * 4 + np.asarray(q, dtype=int)

    splits: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=base_seed + rep * 100)
        for fold, (tr_i, va_i) in enumerate(skf.split(np.zeros(len(df)), strat)):
            splits.append((rep, fold, tr_i, va_i))
    return splits
