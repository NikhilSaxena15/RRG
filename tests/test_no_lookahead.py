"""The critical leakage audit: corrupt every bar AFTER t and assert that
features and the entry signal AT t are unchanged. If any indicator peeked into
the future this test fails."""
import numpy as np
import pandas as pd

from rrg.config import load_config
from rrg.signals import compute_features, entry_signal


def test_features_do_not_depend_on_future(breakout_frame):
    p = next(p for p in load_config().expand_grid() if p.entry_variant == "V1_base")
    feat_full = compute_features(breakout_frame, p.fixed)
    sig_full = entry_signal(feat_full, p)

    t = 300  # an index with all indicators warm
    corrupt = breakout_frame.copy()
    rng = np.random.default_rng(123)
    corrupt.iloc[t + 1:] = corrupt.iloc[t + 1:] * (1 + rng.normal(0, 0.5, corrupt.iloc[t + 1:].shape))
    corrupt.iloc[t + 1:] = corrupt.iloc[t + 1:].abs() + 1.0

    feat_corr = compute_features(corrupt, p.fixed)
    sig_corr = entry_signal(feat_corr, p)

    cols = ["sma_fast", "sma_slow", "vol_sma", "atr_stop", "rsi", "atr_pct",
            "high_252", "tightness", "trend_ok"]
    for c in cols:
        a, b = feat_full[c].iloc[:t + 1], feat_corr[c].iloc[:t + 1]
        assert np.allclose(a.fillna(-999), b.fillna(-999)), f"look-ahead leak in {c}"
    assert (sig_full.iloc[:t + 1] == sig_corr.iloc[:t + 1]).all(), "look-ahead leak in signal"
