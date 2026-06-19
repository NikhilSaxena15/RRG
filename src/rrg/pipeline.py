"""
End-to-end validation pipeline.

Order of operations (mirrors the research brief):
  1. Slice the panel into Arena (in-sample) and a sealed Lockbox.
  2. Grid-search the pre-registered family on the Arena only -> pick best by Sharpe.
  3. Run the anti-overfitting gates on the Arena:
        0a ablation vs random   2 plateau          3 walk-forward
        4 PBO (CSCV)            5 deflated Sharpe   5b Harvey-Liu haircut
        6 stationary bootstrap  7 cost stress       9 statistical sufficiency
  4. ONLY if the candidate clears the gates, open the Lockbox once and report the
     Sharpe / MDD degradation of that single config.

Every gate returns a small dataclass; ``gate_table`` flattens them into a tidy
pass/fail DataFrame for the report.
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from . import metrics
from .backtest import run_backtest
from .config import Config
from .costs import CostModel
from .search import grid_search
from .validation import ablation, bootstrap, cost_stress, cscv_pbo, deflated_sharpe, plateau, walkforward
from .validation.splits import slice_panel


def run_pipeline(panel: dict[str, pd.DataFrame], config: Config, *,
                 ablation_n: int | None = None, verbose: bool = True) -> dict:
    g = config.gates
    ppy = int(g["annualization_factor"])
    rf = float(g.get("risk_free_annual", 0.0))
    base_costs = CostModel.from_config(config.costs, stress=False)
    stressed_costs = CostModel.from_config(config.costs, stress=True)

    # --- 1. splits --------------------------------------------------------
    sp = config.splits
    arena = slice_panel(panel, sp["arena"]["start"], sp["arena"]["end"])
    lockbox = slice_panel(panel, sp["lockbox"]["start"], sp["lockbox"]["end"])
    if verbose:
        print(f"[pipeline] arena tickers={len(arena)} lockbox tickers={len(lockbox)}")

    # --- 2. arena grid search --------------------------------------------
    search = grid_search(arena, config, base_costs, ppy, verbose=verbose)
    best_key = search["best_key"]
    best_params = search["params_by_key"][best_key]
    best_res = search["results"][best_key]
    R = search["returns_matrix"]
    if verbose:
        print(f"[pipeline] best config = {best_key} (arena Sharpe "
              f"{search['grid_sharpes'][best_key]:.2f})")

    gates: dict[str, object] = {}

    # --- 3. gates ---------------------------------------------------------
    gates["pbo"] = cscv_pbo.compute_pbo(R, n_groups=g["pbo"]["n_groups"],
                                        max_pbo=g["pbo"]["max_pbo"])
    gates["walkforward"] = walkforward.walk_forward(
        R, n_folds=g["walkforward"]["n_folds"], purge=sp["purge_days"],
        embargo=sp["embargo_days"], min_wfe=g["walkforward"]["min_wfe"],
        periods_per_year=ppy)
    gates["deflated_sharpe"] = deflated_sharpe.deflated_sharpe_ratio(
        best_res.returns, R, confidence=g["deflated_sharpe"]["confidence"])
    n_eff = deflated_sharpe.effective_n_trials(R)
    gates["harvey_liu"] = deflated_sharpe.harvey_liu_haircut(
        best_res.returns, n_eff, periods_per_year=ppy,
        floor_annual=g["harvey_liu"]["haircut_floor"])
    gates["bootstrap"] = bootstrap.bootstrap_sharpe(
        best_res.returns, n_boot=g["bootstrap"]["n_boot"],
        pctile=g["bootstrap"]["pctile"], min_sharpe=g["bootstrap"]["min_sharpe"],
        periods_per_year=ppy)
    gates["plateau"] = plateau.plateau_test(
        search["grid_sharpes"], search["params_by_key"], best_key,
        n_break_vals=list(config.grid["n_break"]),
        k_vol_vals=[float(x) for x in config.grid["k_vol"]],
        max_drop=g["plateau"]["max_sharpe_drop"])
    gates["cost_stress"] = cost_stress.cost_stress_test(
        arena, best_params, base_costs, stressed_costs, config.sizing,
        min_edge_cost_ratio=g["cost_stress"]["min_edge_cost_ratio"],
        periods_per_year=ppy)
    gates["ablation"] = ablation.ablation_test(
        arena, best_params, base_costs, config.sizing,
        n_random=ablation_n if ablation_n is not None else g["ablation"]["n_random"],
        min_percentile=g["ablation"]["min_percentile"], periods_per_year=ppy)

    # gate 9 — statistical sufficiency on the per-trade series
    tstats = metrics.trade_stats(best_res.trades)
    sr_obs = tstats.sharpe_per_trade
    n_bets = tstats.n_trades
    lo_se = metrics.lo_sharpe_se(sr_obs, n_bets)
    mintrl = metrics.min_track_record_length(
        sr_obs, tstats.skew, tstats.kurtosis, 0.0, g["min_trl"]["confidence"])
    gates["sufficiency"] = {
        "n_bets": n_bets, "sharpe_per_trade": sr_obs, "lo_se": lo_se,
        "min_trl": mintrl, "passed": (not np.isnan(mintrl)) and n_bets >= mintrl,
    }

    # --- 4. Lockbox single pass ------------------------------------------
    lock_res = run_backtest(lockbox, best_params, base_costs, config.sizing)
    arena_sr = metrics.annualized_sharpe(best_res.returns, ppy, rf)
    lock_sr = metrics.annualized_sharpe(lock_res.returns, ppy, rf)
    lockbox_summary = {
        "arena_sharpe": arena_sr,
        "lockbox_sharpe": lock_sr,
        "sharpe_degradation": (lock_sr / arena_sr) if arena_sr and arena_sr > 0 else float("nan"),
        "arena_mdd": metrics.max_drawdown(best_res.equity),
        "lockbox_mdd": metrics.max_drawdown(lock_res.equity),
        "lockbox_cagr": metrics.cagr(lock_res.equity, ppy),
        "lockbox_trades": 0 if lock_res.trades.empty else len(lock_res.trades),
    }

    return {
        "config_hash": config.sha256,
        "best_key": best_key,
        "best_params": best_params,
        "search": search,
        "arena_result": best_res,
        "lockbox_result": lock_res,
        "gates": gates,
        "lockbox_summary": lockbox_summary,
        "trade_stats": tstats,
        "n_eff_trials": n_eff,
        "periods_per_year": ppy,
    }


def gate_table(out: dict) -> pd.DataFrame:
    """Flatten gate results into a pass/fail table for the report."""
    g = out["gates"]
    rows = [
        ("0a Ablation vs random", f"pctile={g['ablation'].percentile_of_strategy:.2f}",
         ">=0.95", g["ablation"].passed),
        ("2 Plateau", f"max_drop={g['plateau'].max_drop:.2f}", "<=0.30", g["plateau"].passed),
        ("3 Walk-forward", f"WFE={g['walkforward'].wfe:.2f}", ">=0.70", g["walkforward"].passed),
        ("4 PBO (CSCV)", f"PBO={g['pbo'].pbo:.2f}", "<=0.50", g["pbo"].passed),
        ("5 Deflated Sharpe", f"DSR={g['deflated_sharpe'].dsr:.2f}", ">=0.90",
         g["deflated_sharpe"].passed),
        ("5b Harvey-Liu haircut", f"SR_hc={g['harvey_liu'].sr_haircut_annual:.2f}",
         ">=0.30", g["harvey_liu"].passed),
        ("6 Bootstrap p05 Sharpe", f"p05={g['bootstrap'].sharpe_p05:.2f}", ">=0.20",
         g["bootstrap"].passed),
        ("7 Cost stress", f"SR_stress={g['cost_stress'].sharpe_stressed:.2f}",
         "sign stable & ratio>=2", g["cost_stress"].passed),
        ("9 Sufficiency (bets>=MinTRL)",
         f"bets={g['sufficiency']['n_bets']} MinTRL={g['sufficiency']['min_trl']:.0f}",
         "bets>=MinTRL", g["sufficiency"]["passed"]),
    ]
    return pd.DataFrame(rows, columns=["gate", "value", "threshold", "passed"])
