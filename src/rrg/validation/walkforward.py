"""
Gate 3 — Walk-forward analysis.

Operates on the (periods x trials) Arena return matrix produced by the grid
search (so it is fast and consistent with the PBO computation). The timeline is
cut into ``n_folds`` sequential blocks. Walking forward, we select the config
that was best on the in-sample block(s) and measure how it does on the next,
out-of-sample block — with a purge+embargo gap between them so no label horizon
leaks across the boundary.

Walk-Forward Efficiency (WFE) = mean OOS Sharpe / mean IS Sharpe of the rolling
selections. Pardo's rule of thumb is >= 0.5-0.6; the retail bar here is 0.7.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .splits import contiguous_groups


def _ann_sharpe(a: np.ndarray, ppy: int) -> float:
    a = a[~np.isnan(a)]
    if len(a) < 2:
        return float("nan")
    sd = a.std(ddof=1)
    return float(a.mean() / sd * np.sqrt(ppy)) if sd > 0 else float("nan")


@dataclass
class WalkForwardResult:
    wfe: float
    is_sharpe_mean: float
    oos_sharpe_mean: float
    n_folds: int
    selected: list[str]
    passed: bool


def walk_forward(returns_matrix: pd.DataFrame, n_folds: int = 5, purge: int = 60,
                 embargo: int = 5, min_wfe: float = 0.70,
                 periods_per_year: int = 252) -> WalkForwardResult:
    R = returns_matrix.dropna(how="all", axis=1)
    cols = list(R.columns)
    M = R.to_numpy(dtype=float)
    T = M.shape[0]
    groups = contiguous_groups(T, n_folds + 1)
    is_srs, oos_srs, selected = [], [], []
    for k in range(len(groups) - 1):
        train_idx = np.concatenate(groups[: k + 1])
        test_idx = groups[k + 1]
        # purge the tail of train + embargo the head of test
        train_idx = train_idx[train_idx < test_idx.min() - purge]
        test_start = test_idx.min() + embargo
        test_idx = test_idx[test_idx >= test_start]
        if len(train_idx) < 2 or len(test_idx) < 2:
            continue
        is_perf = np.array([_ann_sharpe(M[train_idx, j], periods_per_year) for j in range(len(cols))])
        if np.all(np.isnan(is_perf)):
            continue
        best = int(np.nanargmax(is_perf))
        oos = _ann_sharpe(M[test_idx, best], periods_per_year)
        is_srs.append(is_perf[best])
        oos_srs.append(oos)
        selected.append(cols[best])
    is_mean = float(np.nanmean(is_srs)) if is_srs else float("nan")
    oos_mean = float(np.nanmean(oos_srs)) if oos_srs else float("nan")
    wfe = (oos_mean / is_mean) if (is_mean and is_mean > 0) else float("nan")
    return WalkForwardResult(
        wfe=float(wfe) if not np.isnan(wfe) else float("nan"),
        is_sharpe_mean=is_mean, oos_sharpe_mean=oos_mean,
        n_folds=len(oos_srs), selected=selected,
        passed=(not np.isnan(wfe)) and wfe >= min_wfe,
    )
