"""
Performance and statistical-sufficiency metrics.

Two families:
  * Portfolio-level (computed on the daily equity/return series): annualized
    Sharpe, Sortino, CAGR, max drawdown, Calmar, Information Ratio.
  * Statistical sufficiency (the research brief, Gate 9): Lo (2002) standard
    error of the Sharpe ratio, and Bailey & Lopez de Prado Minimum Track Record
    Length — both expressed in *independent observations* (bets), not bars.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

# A daily return series with std below this is treated as degenerate (constant)
# rather than producing an absurd Sharpe from floating-point noise.
_STD_EPS = 1e-12


# --------------------------------------------------------------------------- #
# Portfolio-level
# --------------------------------------------------------------------------- #
def annualized_sharpe(returns: pd.Series, periods_per_year: int = 252, rf_annual: float = 0.0) -> float:
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return float("nan")
    rf_per = rf_annual / periods_per_year
    excess = r - rf_per
    sd = excess.std(ddof=1)
    if not np.isfinite(sd) or sd <= _STD_EPS:
        return float("nan")
    return float(excess.mean() / sd * np.sqrt(periods_per_year))


def annualized_sortino(returns: pd.Series, periods_per_year: int = 252, rf_annual: float = 0.0) -> float:
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return float("nan")
    rf_per = rf_annual / periods_per_year
    excess = r - rf_per
    downside = excess[excess < 0]
    dd = np.sqrt((downside**2).mean()) if len(downside) else np.nan
    if not dd or np.isnan(dd):
        return float("nan")
    return float(excess.mean() / dd * np.sqrt(periods_per_year))


def equity_curve(returns: pd.Series, initial: float = 1.0) -> pd.Series:
    return initial * (1.0 + pd.Series(returns).fillna(0.0)).cumprod()


def max_drawdown(equity: pd.Series) -> float:
    eq = pd.Series(equity).dropna()
    if eq.empty:
        return float("nan")
    peak = eq.cummax()
    dd = eq / peak - 1.0
    return float(dd.min())


def cagr(equity: pd.Series, periods_per_year: int = 252) -> float:
    eq = pd.Series(equity).dropna()
    if len(eq) < 2 or eq.iloc[0] <= 0:
        return float("nan")
    total = eq.iloc[-1] / eq.iloc[0]
    years = len(eq) / periods_per_year
    if years <= 0 or total <= 0:
        return float("nan")
    return float(total ** (1.0 / years) - 1.0)


def calmar(returns: pd.Series, periods_per_year: int = 252) -> float:
    eq = equity_curve(returns)
    mdd = max_drawdown(eq)
    g = cagr(eq, periods_per_year)
    if mdd == 0 or np.isnan(mdd):
        return float("nan")
    return float(g / abs(mdd))


def information_ratio(returns: pd.Series, bench: pd.Series, periods_per_year: int = 252) -> float:
    df = pd.concat([pd.Series(returns), pd.Series(bench)], axis=1, keys=["r", "b"]).dropna()
    if len(df) < 2:
        return float("nan")
    active = df["r"] - df["b"]
    te = active.std(ddof=1)
    if te == 0 or np.isnan(te):
        return float("nan")
    return float(active.mean() / te * np.sqrt(periods_per_year))


# --------------------------------------------------------------------------- #
# Statistical sufficiency (independent observations / bets)
# --------------------------------------------------------------------------- #
def sharpe_per_obs(returns: pd.Series) -> float:
    """Non-annualized Sharpe = mean/std over the observation series.

    For Gate-9 estimators feed the *per-trade* return series here.
    """
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return float("nan")
    sd = r.std(ddof=1)
    if not np.isfinite(sd) or sd <= _STD_EPS:
        return float("nan")
    return float(r.mean() / sd)


def lo_sharpe_se(sr_per_obs: float, n_obs: int) -> float:
    """Lo (2002) asymptotic SE of an estimated (per-observation) Sharpe under
    i.i.d. returns:  SE = sqrt((1 + 0.5*SR^2) / T)."""
    if n_obs < 2 or np.isnan(sr_per_obs):
        return float("nan")
    return float(np.sqrt((1.0 + 0.5 * sr_per_obs**2) / n_obs))


def min_track_record_length(
    sr_per_obs: float,
    skew: float,
    kurt: float,
    sr_benchmark: float = 0.0,
    confidence: float = 0.90,
) -> float:
    """Bailey & Lopez de Prado Minimum Track Record Length (in observations).

    MinTRL = (1 - skew*SR + ((kurt-1)/4)*SR^2) * (z_{conf} / (SR - SR*))^2

    ``kurt`` is the (non-excess) kurtosis (normal => 3). Returns +inf if the
    measured Sharpe does not exceed the benchmark.
    """
    if np.isnan(sr_per_obs) or sr_per_obs <= sr_benchmark:
        return float("inf")
    z = stats.norm.ppf(confidence)
    num = 1.0 - skew * sr_per_obs + ((kurt - 1.0) / 4.0) * sr_per_obs**2
    denom = (sr_per_obs - sr_benchmark) ** 2
    return float(num * (z**2) / denom)


# --------------------------------------------------------------------------- #
# Trade-level summary
# --------------------------------------------------------------------------- #
@dataclass
class TradeStats:
    n_trades: int
    win_rate: float
    avg_return: float
    median_return: float
    profit_factor: float
    avg_holding_days: float
    expectancy: float
    sharpe_per_trade: float
    skew: float
    kurtosis: float


def trade_stats(trades: pd.DataFrame) -> TradeStats:
    """Summarize a trade blotter with a ``ret`` (net fractional) and
    ``holding_days`` column."""
    if trades.empty:
        return TradeStats(0, *( [float("nan")] * 8))
    r = trades["ret"].astype(float)
    wins = r[r > 0]
    losses = r[r < 0]
    pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else float("inf")
    return TradeStats(
        n_trades=int(len(r)),
        win_rate=float((r > 0).mean()),
        avg_return=float(r.mean()),
        median_return=float(r.median()),
        profit_factor=float(pf),
        avg_holding_days=float(trades["holding_days"].mean()),
        expectancy=float(r.mean()),
        sharpe_per_trade=sharpe_per_obs(r),
        skew=float(stats.skew(r)) if len(r) > 2 else float("nan"),
        kurtosis=float(stats.kurtosis(r, fisher=False)) if len(r) > 3 else float("nan"),
    )
