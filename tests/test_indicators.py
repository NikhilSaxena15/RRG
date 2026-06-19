import numpy as np
import pandas as pd

from rrg import indicators as ind


def test_sma_basic():
    s = pd.Series([1, 2, 3, 4, 5], dtype=float)
    out = ind.sma(s, 3)
    assert np.isnan(out.iloc[1])
    assert out.iloc[2] == 2.0
    assert out.iloc[4] == 4.0


def test_true_range_and_atr():
    high = pd.Series([10, 11, 12], dtype=float)
    low = pd.Series([9, 9.5, 11], dtype=float)
    close = pd.Series([9.5, 10.5, 11.5], dtype=float)
    tr = ind.true_range(high, low, close)
    # bar 0 has no prev close -> just high-low = 1
    assert tr.iloc[0] == 1.0
    # bar 1: max(11-9.5, |11-9.5|, |9.5-9.5|) = 1.5
    assert np.isclose(tr.iloc[1], 1.5)
    atr = ind.atr(high, low, close, period=2)
    assert atr.notna().iloc[-1]


def test_rsi_bounds_and_all_up():
    close = pd.Series(np.arange(1, 40, dtype=float))   # strictly increasing
    r = ind.rsi(close, 14)
    assert r.dropna().between(0, 100).all()
    assert r.iloc[-1] == 100.0   # no down moves -> RSI 100


def test_prior_high_excludes_current_bar():
    high = pd.Series([1, 5, 3, 4, 9], dtype=float)
    ph = ind.prior_high(high, 2)
    # at idx 2, prior 2 bars are idx0,1 -> max(1,5)=5 (excludes current idx2)
    assert ph.iloc[2] == 5.0
    assert ph.iloc[4] == 4.0   # prior of idx4 = max(idx2,idx3)=4


def test_base_tightness_zero_for_flat():
    flat = pd.Series(np.full(30, 100.0))
    t = ind.base_tightness(flat, flat, 10)
    assert np.isclose(t.dropna().iloc[-1], 0.0)
