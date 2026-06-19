"""
Gate 5 — Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) and the
Harvey-Liu (2015) multiple-testing haircut.

The DSR asks: given that we tried N strategy variants and picked the best, is the
selected Sharpe still significant once we account for selection under multiple
testing and for non-normal returns? It deflates the observed Sharpe by the
*expected maximum* Sharpe achievable by chance across N (effective) trials.

We count *effective* trials, not raw grid combos: highly-correlated variants are
not independent looks at the data. ``effective_n_trials`` shrinks N by the mean
pairwise correlation of trial return streams.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

_GAMMA = 0.5772156649015329  # Euler-Mascheroni


def effective_n_trials(returns_matrix: pd.DataFrame) -> float:
    """Effective independent-trial count from a (periods x trials) return matrix.

    N_eff = N / (1 + (N-1) * mean_pairwise_corr), clamped to [1, N]. Perfectly
    correlated trials -> 1; uncorrelated -> N.
    """
    R = returns_matrix.dropna(how="all", axis=1)
    n = R.shape[1]
    if n <= 1:
        return float(max(n, 1))
    corr = R.corr().to_numpy()
    iu = np.triu_indices(n, k=1)
    rho = np.nanmean(corr[iu])
    rho = 0.0 if np.isnan(rho) else max(0.0, float(rho))
    n_eff = n / (1.0 + (n - 1) * rho)
    return float(min(max(n_eff, 1.0), n))


def expected_max_sharpe(var_across_trials: float, n_trials: float) -> float:
    """Expected maximum of N i.i.d. standard Sharpe estimates (per-observation
    units), via the False Strategy Theorem approximation."""
    if n_trials <= 1 or var_across_trials <= 0:
        return 0.0
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(var_across_trials) * ((1.0 - _GAMMA) * z1 + _GAMMA * z2))


@dataclass
class DSRResult:
    dsr: float                 # probability the true SR > benchmark (0..1)
    sr0: float                 # expected-max (benchmark) Sharpe, per-obs
    sr_hat: float              # selected strategy Sharpe, per-obs
    n_eff: float
    passed: bool


def deflated_sharpe_ratio(selected_returns: pd.Series, returns_matrix: pd.DataFrame,
                          confidence: float = 0.90) -> DSRResult:
    """Compute the DSR for the selected strategy against the trial family."""
    r = pd.Series(selected_returns).dropna()
    T = len(r)
    sr = r.mean() / r.std(ddof=1) if r.std(ddof=1) > 0 else 0.0   # per-obs
    skew = float(stats.skew(r)) if T > 2 else 0.0
    kurt = float(stats.kurtosis(r, fisher=False)) if T > 3 else 3.0

    trial_srs = []
    for c in returns_matrix.columns:
        x = returns_matrix[c].dropna()
        if len(x) > 2 and x.std(ddof=1) > 0:
            trial_srs.append(x.mean() / x.std(ddof=1))
    var_sr = float(np.var(trial_srs, ddof=1)) if len(trial_srs) > 1 else 0.0
    n_eff = effective_n_trials(returns_matrix)
    sr0 = expected_max_sharpe(var_sr, n_eff)

    denom = np.sqrt(max(1e-12, 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2))
    z = (sr - sr0) * np.sqrt(max(T - 1, 1)) / denom
    dsr = float(stats.norm.cdf(z))
    return DSRResult(dsr=dsr, sr0=float(sr0), sr_hat=float(sr), n_eff=n_eff,
                     passed=dsr >= confidence)


@dataclass
class HaircutResult:
    sr_annual: float
    sr_haircut_annual: float
    haircut_pct: float
    passed: bool


def harvey_liu_haircut(selected_returns: pd.Series, n_trials: float,
                       periods_per_year: int = 252, floor_annual: float = 0.30) -> HaircutResult:
    """Harvey-Liu (2015) BHY-style multiple-testing haircut of the annualized
    Sharpe. The haircut is non-linear: marginal Sharpes are penalised heavily,
    exceptional ones lightly. Pass if the haircut Sharpe stays above the floor.
    """
    r = pd.Series(selected_returns).dropna()
    T = len(r)
    if T < 3 or r.std(ddof=1) == 0:
        return HaircutResult(float("nan"), float("nan"), float("nan"), False)
    sr_obs = r.mean() / r.std(ddof=1)
    sr_annual = sr_obs * np.sqrt(periods_per_year)
    t_stat = sr_obs * np.sqrt(T)
    p_single = 1.0 - stats.norm.cdf(t_stat)            # one-sided

    # BHY adjustment treating the selected strategy as the most significant of
    # n_trials tests (rank 1). c(N) = sum_{i=1..N} 1/i.
    N = max(int(round(n_trials)), 1)
    c_N = np.sum(1.0 / np.arange(1, N + 1))
    p_bhy = min(1.0, p_single * N * c_N)               # conservative rank-1 BHY
    p_bhy = min(max(p_bhy, 1e-16), 0.5 - 1e-9)         # keep t_adj finite both ways
    t_adj = stats.norm.ppf(1.0 - p_bhy)
    sr_obs_hc = max(0.0, t_adj / np.sqrt(T))
    sr_hc_annual = sr_obs_hc * np.sqrt(periods_per_year)
    haircut = 1.0 - (sr_hc_annual / sr_annual) if sr_annual > 0 else 1.0
    return HaircutResult(
        sr_annual=float(sr_annual), sr_haircut_annual=float(sr_hc_annual),
        haircut_pct=float(haircut), passed=sr_hc_annual >= floor_annual,
    )
