import numpy as np
import pandas as pd

from rrg.backtest import run_backtest
from rrg.config import load_config
from rrg.costs import CostModel
from rrg.signals import compute_features, entry_signal


def _v1(cfg, exit_rule="time_stop"):
    return next(p for p in cfg.expand_grid()
                if p.entry_variant == "V1_base" and p.n_break == 50
                and p.k_vol == 2.0 and p.exit_rule == exit_rule)


def test_entry_executes_at_next_open(breakout_frame):
    cfg = load_config()
    p = _v1(cfg)
    feat = compute_features(breakout_frame, p.fixed)
    sig = entry_signal(feat, p)
    first = int(np.argmax(sig.to_numpy()))
    assert sig.iloc[first]   # there is a signal

    res = run_backtest({"X.NS": breakout_frame}, p, CostModel(), cfg.sizing)
    assert not res.trades.empty
    tr = res.trades.iloc[0]
    # entry must be the OPEN of the bar AFTER the signal bar (t+1 execution)
    assert tr["entry_date"] == breakout_frame.index[first + 1]
    assert np.isclose(tr["entry_price"], breakout_frame["open"].iloc[first + 1])


def test_costs_reduce_returns(breakout_frame):
    cfg = load_config()
    p = _v1(cfg)
    free = run_backtest({"X.NS": breakout_frame}, p, CostModel(
        stt_buy=0, stt_sell=0, exch_txn=0, sebi=0, stamp_buy=0, gst=0,
        slippage_per_leg=0, brokerage_per_leg=0), cfg.sizing)
    costed = run_backtest({"X.NS": breakout_frame}, p,
                          CostModel.from_config(cfg.costs), cfg.sizing)
    g = free.trades.iloc[0]
    c = costed.trades.iloc[0]
    # gross identical, but net return is lower once costs apply
    assert np.isclose(g["gross_ret"], c["gross_ret"])
    assert c["ret"] < g["ret"]


def test_no_trade_without_signal():
    # flat series -> never in a Stage-2 breakout -> no trades
    n = 400
    idx = pd.bdate_range("2016-01-01", periods=n)
    flat = pd.DataFrame({
        "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
        "volume": 1e6}, index=idx)
    cfg = load_config()
    p = _v1(cfg)
    res = run_backtest({"X.NS": flat}, p, CostModel(), cfg.sizing)
    assert res.trades.empty


def test_equity_series_well_formed(small_panel):
    cfg = load_config()
    p = _v1(cfg, exit_rule="chandelier")
    res = run_backtest(small_panel, p, CostModel.from_config(cfg.costs), cfg.sizing)
    assert (res.equity > 0).all()
    assert len(res.returns) == len(res.equity)
    assert not res.returns.isna().any()
