"""Shared pytest fixtures: a small synthetic panel and a deterministic
consolidation->breakout single-ticker frame."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rrg.data_loader import generate_synthetic_panel  # noqa: E402


@pytest.fixture(scope="session")
def small_panel():
    return generate_synthetic_panel(n_tickers=8, n_days=900, seed=3)


@pytest.fixture
def breakout_frame() -> pd.DataFrame:
    """200 bars rising 50->100 (establishes a Stage-2 uptrend), 130 bars of a
    tight base at 100, then a decisive breakout to 110 on 5x volume followed by
    a continued advance. V1_base must fire on the breakout bar."""
    rng = np.random.default_rng(0)
    rise = np.linspace(50, 100, 200)
    base = 100 + rng.normal(0, 0.2, 130)
    breakout = np.array([110, 113, 116, 119, 122, 125, 128, 131, 134, 137], dtype=float)
    close = np.concatenate([rise, base, breakout])
    n = len(close)
    dates = pd.bdate_range("2015-01-01", periods=n)
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1]
    high = np.maximum(open_, close) + 0.3
    low = np.minimum(open_, close) - 0.3
    vol = np.full(n, 1_000_000.0)
    vol[200 + 130] = 5_000_000.0  # volume spike on the breakout bar
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=dates,
    )
