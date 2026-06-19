"""
Gate 7 — Cost sensitivity / stress.

Re-runs the selected config with all variable costs multiplied by the stress
factor (default 1.5x) and checks two things:
  * the annualized Sharpe must NOT flip sign under stressed costs, and
  * the gross per-trade edge must be at least ``min_edge_cost_ratio`` times the
    modeled round-trip cost.
High-turnover, marginal edges fail here even when the headline backtest looks
fine — which is the point.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..backtest import run_backtest
from ..config import StrategyParams
from ..costs import CostModel
from ..metrics import annualized_sharpe


@dataclass
class CostStressResult:
    sharpe_base: float
    sharpe_stressed: float
    gross_edge_per_trade: float
    round_trip_cost: float
    edge_cost_ratio: float
    sign_flipped: bool
    passed: bool


def cost_stress_test(panel: dict[str, pd.DataFrame], params: StrategyParams,
                     base_costs: CostModel, stressed_costs: CostModel, sizing: dict,
                     *, min_edge_cost_ratio: float = 2.0,
                     periods_per_year: int = 252) -> CostStressResult:
    base = run_backtest(panel, params, base_costs, sizing)
    stressed = run_backtest(panel, params, stressed_costs, sizing)
    sr_base = annualized_sharpe(base.returns, periods_per_year)
    sr_stress = annualized_sharpe(stressed.returns, periods_per_year)

    gross_edge = float(base.trades["gross_ret"].mean()) if not base.trades.empty else float("nan")
    rt_cost = base_costs.round_trip_frac()
    ratio = gross_edge / rt_cost if rt_cost > 0 else float("inf")
    flipped = bool((sr_base > 0) and (sr_stress <= 0))
    passed = (not flipped) and (sr_stress > 0) and (ratio >= min_edge_cost_ratio)
    return CostStressResult(
        sharpe_base=float(sr_base), sharpe_stressed=float(sr_stress),
        gross_edge_per_trade=gross_edge, round_trip_cost=float(rt_cost),
        edge_cost_ratio=float(ratio), sign_flipped=flipped, passed=passed,
    )
