"""
NSE DELIVERY (CNC) transaction-cost model — 2025-26 schedule.

This is deliberately NOT the research brief's intraday stack (STT 0.025%
sell-only => ~8.3 bps round-trip). The HSCL pattern is a multi-week swing held
in the delivery segment, where STT is 0.10% on BOTH legs (~20 bps before
anything else). Modelling intraday costs here would understate the drag by
~2.5x and flatter the strategy — exactly the kind of self-deception Gate 7
exists to prevent.

Per-leg components (all fractions of leg notional unless noted):
    brokerage   - flat per order (0 for Zerodha delivery)
    STT         - 0.10% buy, 0.10% sell
    exch_txn    - ~0.00297% per side (NSE)
    SEBI        - Rs 10 / crore  = 0.000001 per side
    stamp       - 0.015% buy side only
    GST         - 18% on (brokerage + exch_txn + SEBI)
    slippage    - modeled spread/impact per leg
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    brokerage_per_leg: float = 0.0
    stt_buy: float = 0.0010
    stt_sell: float = 0.0010
    exch_txn: float = 0.0000297
    sebi: float = 0.000001
    stamp_buy: float = 0.00015
    gst: float = 0.18
    slippage_per_leg: float = 0.0010
    stress_multiplier: float = 1.0

    @classmethod
    def from_config(cls, costs: dict, *, stress: bool = False) -> "CostModel":
        mult = costs.get("stress_multiplier", 1.5) if stress else 1.0
        return cls(
            brokerage_per_leg=costs["brokerage_per_leg"],
            stt_buy=costs["stt_buy"],
            stt_sell=costs["stt_sell"],
            exch_txn=costs["exch_txn"],
            sebi=costs["sebi"],
            stamp_buy=costs["stamp_buy"],
            gst=costs["gst"],
            slippage_per_leg=costs["slippage_per_leg"],
            stress_multiplier=mult,
        )

    # -- per-leg cost as a fraction of that leg's notional --------------------
    def buy_cost_frac(self) -> float:
        variable = self.exch_txn + self.sebi
        gst = self.gst * (variable)  # brokerage 0 for delivery
        base = self.stt_buy + variable + self.stamp_buy + gst + self.slippage_per_leg
        return base * self.stress_multiplier

    def sell_cost_frac(self) -> float:
        variable = self.exch_txn + self.sebi
        gst = self.gst * (variable)
        base = self.stt_sell + variable + gst + self.slippage_per_leg
        return base * self.stress_multiplier

    def round_trip_frac(self) -> float:
        """Total cost as a fraction of single-leg notional (approx, ignoring
        the small price drift between legs). Used for quick edge/cost ratios."""
        return self.buy_cost_frac() + self.sell_cost_frac()

    def buy_cost(self, notional: float) -> float:
        return notional * self.buy_cost_frac() + self.brokerage_per_leg * self.stress_multiplier

    def sell_cost(self, notional: float) -> float:
        return notional * self.sell_cost_frac() + self.brokerage_per_leg * self.stress_multiplier
