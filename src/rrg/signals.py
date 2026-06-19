"""
Pre-registered signal family.

Three entry variants (all sharing a fixed Stage-2 trend filter and a volume
surge confirmation), plus the per-bar columns the exit rules need. Everything
is computed on the close of bar ``t``; the backtest executes at the open of
``t+1``. Nothing here looks at future bars.

Entry logic (long-only):
    Common  : Close > SMA200  and  SMA50 > SMA200            (Stage-2 trend)
              Volume >= k_vol * SMA50(Volume)                (volume surge)
    V1_base : Close > prior_high(n_break)                    (Donchian breakout)
              and base_tightness(base_window) <= tightness_max
    V2_vcp  : Close > prior_high(n_break)
              and atr_pct(20) <= rolling 252d quantile(vcp_q)  (contraction)
    V3_mom  : Close >= mom_frac * 252d_high  and  RSI14 >= mom_rsi_min
"""
from __future__ import annotations

import pandas as pd

from . import indicators as ind
from .config import StrategyParams


# Columns that don't depend on the grid parameters — computed once per ticker.
def compute_features(df: pd.DataFrame, fixed: dict) -> pd.DataFrame:
    """Attach all shared indicator columns to an OHLCV frame.

    ``df`` must have columns: open, high, low, close, volume (lower-case),
    indexed by a DatetimeIndex sorted ascending.
    """
    out = df.copy()
    high, low, close, vol = out["high"], out["low"], out["close"], out["volume"]

    tf = fixed["trend_filter"]
    out["sma_fast"] = ind.sma(close, tf["sma_fast"])
    out["sma_slow"] = ind.sma(close, tf["sma_slow"])

    out["vol_sma"] = ind.volume_sma(vol, 50)

    stop = fixed["initial_stop"]
    out["atr_stop"] = ind.atr(high, low, close, stop["atr_period"])

    out["rsi"] = ind.rsi(close, fixed["rsi_period"])

    # VCP contraction measure + its trailing-year quantile threshold
    out["atr_pct"] = ind.atr_pct(high, low, close, 20)
    out["atr_pct_q"] = ind.rolling_quantile(out["atr_pct"], 252, fixed["vcp_quantile"])

    # 52-week high (inclusive) for the momentum variant
    out["high_252"] = ind.rolling_high(high, 252)

    # base tightness for V1
    out["tightness"] = ind.base_tightness(high, low, fixed["base_window"])

    # trend gate shared by all variants
    out["trend_ok"] = (close > out["sma_slow"]) & (out["sma_fast"] > out["sma_slow"])
    return out


def entry_signal(feat: pd.DataFrame, params: StrategyParams) -> pd.Series:
    """Boolean Series: True on bars where an entry is triggered at the close."""
    fixed = params.fixed
    close, vol = feat["close"], feat["volume"]

    volume_ok = vol >= params.k_vol * feat["vol_sma"]
    base_gate = feat["trend_ok"] & volume_ok

    if params.entry_variant == "V1_base":
        breakout = close > ind.prior_high(feat["high"], params.n_break)
        tight = feat["tightness"] <= fixed["base_tightness_max"]
        sig = base_gate & breakout & tight

    elif params.entry_variant == "V2_vcp":
        breakout = close > ind.prior_high(feat["high"], params.n_break)
        contraction = feat["atr_pct"] <= feat["atr_pct_q"]
        sig = base_gate & breakout & contraction

    elif params.entry_variant == "V3_momentum":
        near_high = close >= fixed["momentum_high_frac"] * feat["high_252"]
        strong = feat["rsi"] >= fixed["momentum_rsi_min"]
        sig = base_gate & near_high & strong

    else:  # pragma: no cover - guarded by config schema
        raise ValueError(f"unknown entry_variant {params.entry_variant!r}")

    return sig.fillna(False).astype(bool)


def initial_stop_level(feat: pd.DataFrame, params: StrategyParams) -> pd.Series:
    """Stop level fixed at entry: max(close - atr_mult*ATR, breakout pivot).

    Evaluated on the signal bar t (data available at decision time). The
    backtest reads this at the signal bar and holds it constant for the trade.
    """
    stop_cfg = params.fixed["initial_stop"]
    atr_stop = feat["close"] - stop_cfg["atr_mult"] * feat["atr_stop"]
    pivot = ind.prior_high(feat["high"], params.n_break)
    if params.entry_variant == "V3_momentum":
        # momentum has no Donchian pivot -> use 252d-high-derived pivot
        pivot = feat["high_252"] * params.fixed["momentum_high_frac"]
    return pd.concat([atr_stop, pivot], axis=1).max(axis=1)
