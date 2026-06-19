"""
Arena grid search.

Runs every pre-registered configuration on a panel and collects:
  * a {key: BacktestResult} dict,
  * a (dates x configs) daily-return matrix that feeds PBO / walk-forward / DSR,
  * a tidy summary table (annualized Sharpe, CAGR, MDD, #trades, ...).

ALL selection happens on the Arena. The Lockbox is touched exactly once, later,
by ``scripts/05_lockbox_final.py`` using the single config chosen here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics
from .backtest import BacktestResult, run_backtest
from .config import Config, StrategyParams
from .costs import CostModel


def grid_search(panel: dict[str, pd.DataFrame], config: Config, costs: CostModel,
                periods_per_year: int = 252, verbose: bool = False) -> dict:
    sizing = config.sizing
    params_list = config.expand_grid()
    results: dict[str, BacktestResult] = {}
    params_by_key: dict[str, StrategyParams] = {}
    returns_cols: dict[str, pd.Series] = {}
    rows = []
    for i, p in enumerate(params_list, 1):
        res = run_backtest(panel, p, costs, sizing)
        results[p.key] = res
        params_by_key[p.key] = p
        returns_cols[p.key] = res.returns
        sr = metrics.annualized_sharpe(res.returns, periods_per_year)
        eq = res.equity
        rows.append(
            {
                "key": p.key, "entry_variant": p.entry_variant, "n_break": p.n_break,
                "k_vol": p.k_vol, "exit_rule": p.exit_rule,
                "sharpe": sr,
                "cagr": metrics.cagr(eq, periods_per_year),
                "max_dd": metrics.max_drawdown(eq),
                "calmar": metrics.calmar(res.returns, periods_per_year),
                "n_trades": 0 if res.trades.empty else len(res.trades),
                "capacity_flags": res.n_capacity_flags,
            }
        )
        if verbose and i % 10 == 0:
            print(f"[search] {i}/{len(params_list)} configs done")

    returns_matrix = pd.DataFrame(returns_cols).sort_index()
    summary = pd.DataFrame(rows).sort_values("sharpe", ascending=False).reset_index(drop=True)
    grid_sharpes = {r["key"]: r["sharpe"] for _, r in summary.iterrows()}
    best_key = summary.iloc[0]["key"] if not summary.empty else None
    return {
        "results": results,
        "params_by_key": params_by_key,
        "returns_matrix": returns_matrix,
        "summary": summary,
        "grid_sharpes": grid_sharpes,
        "best_key": best_key,
    }
