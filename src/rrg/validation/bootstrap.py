"""
Gate 6 — Stationary bootstrap robustness (Politis & Romano 1994).

Raw bars are NOT i.i.d. (serial dependence, volatility clustering), so we resample
*blocks* of geometrically-distributed random length, which preserves weak
dependence. The mean block length is chosen automatically (a Politis & White 2004
style heuristic). We bootstrap the strategy's per-period return series, recompute
the annualized Sharpe on each resample, and require the 5th percentile of that
distribution to clear the retail floor (0.2). A strategy whose edge evaporates
under resampling was riding a particular lucky path.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf


def politis_white_block_length(x: np.ndarray, max_lag: int | None = None) -> float:
    """Heuristic automatic mean block length for the stationary bootstrap.

    Uses the first lag at which the autocorrelation becomes statistically
    insignificant (~2/sqrt(n) band) to set the dependence scale, then applies the
    common b ~ n^(1/3) growth. Returns a mean block length >= 2.
    """
    n = len(x)
    if n < 16:
        return 2.0
    if max_lag is None:
        max_lag = min(n - 1, int(10 * np.log10(n)))
    rho = acf(x, nlags=max_lag, fft=True)
    band = 2.0 / np.sqrt(n)
    k = 1
    for lag in range(1, len(rho)):
        if abs(rho[lag]) < band:
            k = lag
            break
        k = lag
    b = max(2.0, (2 * k + 1) * (n ** (1.0 / 3.0)) / 6.0)
    return float(min(b, n / 2.0))


def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """One stationary-bootstrap index path of length n."""
    p = 1.0 / max(mean_block, 1.0)
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(0, n)
    for t in range(1, n):
        if rng.random() < p:
            idx[t] = rng.integers(0, n)
        else:
            idx[t] = (idx[t - 1] + 1) % n
    return idx


@dataclass
class BootstrapResult:
    sharpe_point: float
    sharpe_p05: float
    sharpe_median: float
    mean_block: float
    n_boot: int
    passed: bool


def bootstrap_sharpe(returns: pd.Series, n_boot: int = 2000, pctile: float = 0.05,
                     min_sharpe: float = 0.20, periods_per_year: int = 252,
                     seed: int = 0) -> BootstrapResult:
    r = pd.Series(returns).dropna().to_numpy(dtype=float)
    n = len(r)
    if n < 30 or r.std(ddof=1) == 0:
        return BootstrapResult(float("nan"), float("nan"), float("nan"), float("nan"), 0, False)
    point = r.mean() / r.std(ddof=1) * np.sqrt(periods_per_year)
    block = politis_white_block_length(r)
    rng = np.random.default_rng(seed)
    sims = np.empty(n_boot)
    for i in range(n_boot):
        s = r[stationary_bootstrap_indices(n, block, rng)]
        sd = s.std(ddof=1)
        sims[i] = (s.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else 0.0
    p05 = float(np.percentile(sims, pctile * 100))
    return BootstrapResult(
        sharpe_point=float(point), sharpe_p05=p05,
        sharpe_median=float(np.median(sims)), mean_block=float(block),
        n_boot=n_boot, passed=p05 >= min_sharpe,
    )
