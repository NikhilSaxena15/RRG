"""
Gate 4 — Probability of Backtest Overfitting via Combinatorially Symmetric
Cross-Validation (Bailey, Borwein, Lopez de Prado, Zhu 2017).

Input: a (periods x trials) matrix of per-period returns, one column per grid
configuration. CSCV splits the periods into S contiguous groups, forms every
way of choosing S/2 groups as in-sample (the rest out-of-sample), selects the
config that is best in-sample, then asks how that config ranks out-of-sample.

PBO = fraction of splits where the in-sample winner lands in the bottom half
out-of-sample (logit of its relative OOS rank <= 0). A robust strategy family
has PBO well below 0.5; PBO near or above 0.5 means in-sample selection carries
no information about out-of-sample performance — i.e. you are fitting noise.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from .splits import contiguous_groups


def _sharpe_cols(block: np.ndarray) -> np.ndarray:
    """Per-column (per-trial) non-annualized Sharpe of a periods x trials block."""
    mu = np.nanmean(block, axis=0)
    sd = np.nanstd(block, axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sr = np.where(sd > 0, mu / sd, np.nan)
    return sr


@dataclass
class PBOResult:
    pbo: float
    n_splits: int
    n_trials: int
    logits: list[float]
    passed: bool


def compute_pbo(returns_matrix: pd.DataFrame, n_groups: int = 10,
                max_pbo: float = 0.50) -> PBOResult:
    R = returns_matrix.dropna(how="all", axis=1).to_numpy(dtype=float)
    T, N = R.shape
    if N < 2 or T < n_groups:
        return PBOResult(float("nan"), 0, N, [], False)
    if n_groups % 2 == 1:
        n_groups -= 1
    groups = contiguous_groups(T, n_groups)
    S = len(groups)
    half = S // 2

    logits: list[float] = []
    for is_combo in combinations(range(S), half):
        is_idx = np.concatenate([groups[g] for g in is_combo])
        oos_idx = np.concatenate([groups[g] for g in range(S) if g not in is_combo])
        sr_is = _sharpe_cols(R[is_idx])
        sr_oos = _sharpe_cols(R[oos_idx])
        if np.all(np.isnan(sr_is)):
            continue
        n_star = int(np.nanargmax(sr_is))
        # relative rank of the IS winner among OOS Sharpes
        order = pd.Series(sr_oos).rank(method="average").to_numpy()
        omega = order[n_star] / (N + 1)
        omega = min(max(omega, 1e-6), 1 - 1e-6)
        logits.append(float(np.log(omega / (1 - omega))))

    if not logits:
        return PBOResult(float("nan"), 0, N, [], False)
    pbo = float(np.mean([l <= 0 for l in logits]))
    return PBOResult(pbo=pbo, n_splits=len(logits), n_trials=N, logits=logits,
                     passed=pbo <= max_pbo)
