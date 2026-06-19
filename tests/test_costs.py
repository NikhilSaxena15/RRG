from rrg.config import load_config
from rrg.costs import CostModel


def test_delivery_roundtrip_in_expected_range():
    cfg = load_config()
    cm = CostModel.from_config(cfg.costs)
    rt = cm.round_trip_frac()
    # delivery: STT 0.1% x2 = 20bps + stamp 1.5bps + slippage 20bps + bits
    # -> round-trip ~ 40-45 bps as a fraction of single-leg notional
    assert 0.0035 < rt < 0.0055


def test_stress_multiplier_raises_cost():
    cfg = load_config()
    base = CostModel.from_config(cfg.costs, stress=False).round_trip_frac()
    stressed = CostModel.from_config(cfg.costs, stress=True).round_trip_frac()
    assert stressed > base


def test_sell_includes_stt():
    cm = CostModel(stt_buy=0.001, stt_sell=0.001, exch_txn=0, sebi=0, stamp_buy=0,
                   gst=0, slippage_per_leg=0)
    assert cm.sell_cost_frac() >= 0.001
    assert cm.buy_cost_frac() >= 0.001
