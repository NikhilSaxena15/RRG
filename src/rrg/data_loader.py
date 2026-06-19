"""
Data loading.

Two sources:
  * ``download_panel`` — real OHLCV via yfinance (split/bonus/dividend adjusted),
    with retry/backoff and an on-disk parquet cache so a download is done once.
    NOTE: this requires outbound access to Yahoo Finance. In the sealed build
    environment that host is blocked by the network policy, so the download is
    meant to be run by the user in an open-network env / locally.
  * ``generate_synthetic_panel`` / ``generate_random_walk_panel`` — deterministic
    synthetic OHLCV used to unit-test the whole pipeline and to demonstrate that
    the validation gates PASS on injected-signal data and FAIL on pure noise.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import project_root

CACHE_DIR = project_root() / "data" / "cache"
_OHLCV = ["open", "high", "low", "close", "volume"]


# --------------------------------------------------------------------------- #
# Cleaning shared by both sources
# --------------------------------------------------------------------------- #
def clean_ohlcv(df: pd.DataFrame, min_history: int = 0) -> pd.DataFrame | None:
    """Basic data-quality screen: drop bad/zero rows, enforce OHLC sanity,
    require a minimum history length."""
    if df is None or df.empty:
        return None
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[_OHLCV].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    # OHLC consistency: high must be the max, low the min
    df = df[(df["high"] >= df[["open", "close", "low"]].max(axis=1))
            & (df["low"] <= df[["open", "close", "high"]].min(axis=1))]
    df["volume"] = df["volume"].fillna(0.0).clip(lower=0.0)
    if len(df) < min_history:
        return None
    return df


# --------------------------------------------------------------------------- #
# Real data — yfinance
# --------------------------------------------------------------------------- #
def _cache_path(ticker: str) -> Path:
    return CACHE_DIR / f"{ticker.replace('^', '_idx_')}.parquet"


def download_one(ticker: str, start: str, end: str | None, *, retries: int = 4,
                 use_cache: bool = True) -> pd.DataFrame | None:
    """Download one symbol with retry/backoff; cache to parquet."""
    cp = _cache_path(ticker)
    if use_cache and cp.exists():
        return pd.read_parquet(cp)

    import yfinance as yf  # imported lazily so the rest of the package needs no network

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            raw = yf.download(ticker, start=start, end=end, auto_adjust=True,
                              progress=False, threads=False)
            if raw is None or raw.empty:
                return None
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            raw = raw.rename(columns=str.lower)[_OHLCV]
            raw.index = pd.to_datetime(raw.index)
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            raw.to_parquet(cp)
            return raw
        except Exception as e:  # network / rate-limit etc.
            last_err = e
            time.sleep(2 ** attempt)
    print(f"[data_loader] failed {ticker}: {last_err}")
    return None


def download_panel(tickers: list[str], start: str, end: str | None = None,
                   min_history: int = 300, use_cache: bool = True) -> dict[str, pd.DataFrame]:
    panel: dict[str, pd.DataFrame] = {}
    for i, tkr in enumerate(tickers, 1):
        df = download_one(tkr, start, end, use_cache=use_cache)
        df = clean_ohlcv(df, min_history=min_history)
        if df is not None:
            panel[tkr] = df
        if i % 25 == 0:
            print(f"[data_loader] {i}/{len(tickers)} fetched, {len(panel)} kept")
    return panel


# --------------------------------------------------------------------------- #
# Synthetic data — no network required
# --------------------------------------------------------------------------- #
def _ohlc_from_close(close: np.ndarray, rng: np.random.Generator,
                     dates: pd.DatetimeIndex, base_vol: np.ndarray) -> pd.DataFrame:
    """Build a self-consistent OHLCV frame from a close path."""
    n = len(close)
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1] * (1 + rng.normal(0, 0.003, n - 1))
    intrabar = np.abs(rng.normal(0, 0.008, n)) * close
    high = np.maximum(open_, close) + intrabar
    low = np.minimum(open_, close) - intrabar
    low = np.clip(low, 1e-3, None)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": base_vol},
        index=dates,
    )


def generate_synthetic_panel(n_tickers: int = 30, n_days: int = 2500,
                             seed: int = 7, start: str = "2012-01-02") -> dict[str, pd.DataFrame]:
    """Panel with a TRADEABLE base-breakout edge injected.

    Each name drifts mildly, but periodically forms a tight low-volatility base
    and then breaks out on a volume spike followed by a persistent up-move. This
    is the pattern the strategy is designed to capture, so a correct pipeline
    should find a positive, robust edge here.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_days)
    panel: dict[str, pd.DataFrame] = {}
    for k in range(n_tickers):
        price = 100.0 * (1 + 0.3 * rng.random())
        closes = np.empty(n_days)
        vols = np.empty(n_days)
        daily_drift = 0.0002
        i = 0
        regime = "normal"
        regime_left = rng.integers(40, 120)
        post_break = 0
        while i < n_days:
            if regime == "base":
                shock = rng.normal(0, 0.006)        # tight, low-vol base
                vol = rng.normal(1.0, 0.1)
            elif regime == "breakout":
                shock = rng.normal(0.010, 0.012)    # strong up move
                vol = rng.normal(3.0, 0.4)          # volume spike
                post_break -= 1
                if post_break <= 0:
                    regime, regime_left = "normal", rng.integers(60, 160)
            else:
                shock = rng.normal(daily_drift, 0.015)
                vol = rng.normal(1.0, 0.15)
            price *= (1 + shock)
            closes[i] = price
            vols[i] = max(0.2, vol) * 1_000_000
            regime_left -= 1
            if regime_left <= 0:
                if regime == "normal":
                    regime, regime_left = "base", rng.integers(40, 90)
                elif regime == "base":
                    regime, post_break = "breakout", rng.integers(20, 45)
                    regime_left = post_break
            i += 1
        panel[f"SYN{k:03d}.NS"] = _ohlc_from_close(closes, rng, dates, vols)
    return panel


def generate_random_walk_panel(n_tickers: int = 30, n_days: int = 2500,
                              seed: int = 11, start: str = "2012-01-02") -> dict[str, pd.DataFrame]:
    """Pure driftless random walk — NO edge. The validation suite must FAIL
    here (high PBO, Deflated Sharpe rejects). This is the null that proves the
    gates filter noise rather than rubber-stamping it."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_days)
    panel: dict[str, pd.DataFrame] = {}
    for k in range(n_tickers):
        shocks = rng.normal(0, 0.015, n_days)
        closes = 100.0 * np.exp(np.cumsum(shocks))
        vols = np.clip(rng.normal(1.0, 0.3, n_days), 0.2, None) * 1_000_000
        panel[f"RW{k:03d}.NS"] = _ohlc_from_close(closes, rng, dates, vols)
    return panel
