import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rrg.config import load_config
from rrg.signals import compute_features, entry_signal, initial_stop_level


def _params(variant="V1_base", n_break=50, k_vol=2.0, exit_rule="chandelier"):
    cfg = load_config()
    p = next(p for p in cfg.expand_grid()
             if p.entry_variant == variant and p.n_break == n_break
             and p.k_vol == k_vol and p.exit_rule == exit_rule)
    return p


def test_v1_fires_on_breakout(breakout_frame):
    p = _params()
    feat = compute_features(breakout_frame, p.fixed)
    sig = entry_signal(feat, p)
    breakout_idx = 200 + 130
    # signal should fire on or right around the breakout bar
    window = sig.iloc[breakout_idx: breakout_idx + 3]
    assert window.any(), "V1 base breakout should fire on the breakout bar"


def test_volume_gate_blocks_without_spike(breakout_frame):
    # remove the volume spike -> volume gate fails -> no entry on breakout bar
    df = breakout_frame.copy()
    df["volume"] = 1_000_000.0
    p = _params(k_vol=2.0)
    feat = compute_features(df, p.fixed)
    sig = entry_signal(feat, p)
    breakout_idx = 200 + 130
    assert not sig.iloc[breakout_idx: breakout_idx + 3].any()


def test_initial_stop_below_entry(breakout_frame):
    p = _params()
    feat = compute_features(breakout_frame, p.fixed)
    istop = initial_stop_level(feat, p)
    breakout_idx = 200 + 130
    assert istop.iloc[breakout_idx] < feat["close"].iloc[breakout_idx]


def test_signal_is_boolean(breakout_frame):
    p = _params()
    feat = compute_features(breakout_frame, p.fixed)
    sig = entry_signal(feat, p)
    assert sig.dtype == bool
    assert not sig.isna().any()
