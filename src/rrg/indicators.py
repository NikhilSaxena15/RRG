"""
Technical indicators — all strictly causal (no look-ahead).

Every function uses only information available up to and including bar ``t``.
Where a value is meant to describe the bars *strictly before* ``t`` (e.g. the
Donchian channel a breakout must clear), the helper shifts by one bar and the
docstring says so explicitly. The no-look-ahead leakage test in
``tests/test_no_lookahead.py`` corrupts all data after ``t`` and asserts these
outputs at ``t`` are unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range (Wilder's smoothing via RMA)."""
    tr = true_range(high, low, close)
    # Wilder's RMA == EWM with alpha = 1/period
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder's smoothing)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    # when avg_loss == 0 and avg_gain > 0 -> RSI 100; when both 0 -> 50 (flat)
    out = out.where(avg_loss != 0, other=np.where(avg_gain > 0, 100.0, 50.0))
    return out


def prior_high(high: pd.Series, window: int) -> pd.Series:
    """Highest high over the ``window`` bars STRICTLY BEFORE the current bar.

    This is the level a breakout close at bar t must exceed (Donchian upper of
    the lookback window, excluding bar t itself).
    """
    return high.rolling(window, min_periods=window).max().shift(1)


def prior_low(low: pd.Series, window: int) -> pd.Series:
    """Lowest low over the ``window`` bars strictly before the current bar."""
    return low.rolling(window, min_periods=window).min().shift(1)


def rolling_high(high: pd.Series, window: int) -> pd.Series:
    """Highest high over ``window`` bars INCLUDING the current bar."""
    return high.rolling(window, min_periods=window).max()


def rolling_low(low: pd.Series, window: int) -> pd.Series:
    """Lowest low over ``window`` bars including the current bar."""
    return low.rolling(window, min_periods=window).min()


def base_tightness(high: pd.Series, low: pd.Series, window: int) -> pd.Series:
    """Range tightness of the consolidation: (HH - LL) / LL over ``window``.

    Smaller => tighter base. Computed on bars up to and including t.
    """
    hh = high.rolling(window, min_periods=window).max()
    ll = low.rolling(window, min_periods=window).min()
    return (hh - ll) / ll


def realized_vol(close: pd.Series, window: int = 20, annualize: int = 252) -> pd.Series:
    """Annualized realized volatility of daily log returns over ``window``."""
    logret = np.log(close / close.shift(1))
    return logret.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(annualize)


def volume_sma(volume: pd.Series, window: int = 50) -> pd.Series:
    return volume.rolling(window, min_periods=window).mean()


def adv(close: pd.Series, volume: pd.Series, window: int = 20) -> pd.Series:
    """Average Daily traded Value (price * volume) over ``window`` bars."""
    return (close * volume).rolling(window, min_periods=window).mean()


def atr_pct(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    """ATR expressed as a fraction of close — the VCP contraction measure."""
    return atr(high, low, close, period) / close


def rolling_quantile(series: pd.Series, window: int, q: float) -> pd.Series:
    """Trailing quantile of ``series`` over ``window`` bars (inclusive of t)."""
    return series.rolling(window, min_periods=window).quantile(q)
