import numpy as np
import pandas as pd

from rrg import metrics


def test_sharpe_of_constant_positive_is_inf_like():
    # zero variance -> nan by construction (guarded)
    r = pd.Series([0.01] * 100)
    assert np.isnan(metrics.annualized_sharpe(r))


def test_sharpe_sign_and_scale():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.001, 0.01, 1000))
    sr = metrics.annualized_sharpe(r, 252)
    # mean/std ~ 0.1 per day * sqrt(252) ~ 1.6
    assert 0.5 < sr < 3.0


def test_max_drawdown_known():
    eq = pd.Series([100, 120, 90, 110, 80])
    # peak 120 -> trough 80 => -33.3%
    assert np.isclose(metrics.max_drawdown(eq), 80 / 120 - 1)


def test_lo_se_decreases_with_T():
    se_small = metrics.lo_sharpe_se(0.1, 100)
    se_big = metrics.lo_sharpe_se(0.1, 1000)
    assert se_big < se_small
    assert np.isclose(se_small, np.sqrt((1 + 0.5 * 0.01) / 100))


def test_min_trl_infinite_when_no_edge():
    assert metrics.min_track_record_length(0.0, 0, 3) == float("inf")
    assert metrics.min_track_record_length(-0.1, 0, 3) == float("inf")


def test_min_trl_positive_finite_with_edge():
    val = metrics.min_track_record_length(0.15, 0.0, 3.0, 0.0, 0.90)
    assert np.isfinite(val) and val > 0


def test_trade_stats_basic():
    trades = pd.DataFrame({
        "ret": [0.05, -0.02, 0.03, -0.01, 0.10],
        "holding_days": [10, 5, 20, 8, 30],
    })
    ts = metrics.trade_stats(trades)
    assert ts.n_trades == 5
    assert np.isclose(ts.win_rate, 0.6)
    assert ts.profit_factor > 1
