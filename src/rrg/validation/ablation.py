"""
Gate 0a — Ablation vs random entries.

The single most important sanity check: does the *entry rule* carry information,
or would random entries with the same machinery do just as well? We hold the exit
rule, sizing, costs and trade frequency fixed, replace the real entries with
random entries (matched per-ticker count), and rebuild the Sharpe distribution
over many random draws. The real strategy must beat a high percentile of that
null distribution; otherwise the "edge" is in the exit/sizing or is pure luck.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..backtest import run_backtest
from ..config import StrategyParams
from ..costs import CostModel
from ..metrics import annualized_sharpe
from ..signals import compute_features, entry_signal


@dataclass
class AblationResult:
    strategy_sharpe: float
    random_sharpe_mean: float
    random_sharpe_p95: float
    percentile_of_strategy: float
    passed: bool


def _random_overrides(panel: dict[str, pd.DataFrame], params: StrategyParams,
                      rng: np.random.Generator) -> dict[str, pd.Series]:
    """Random entry mask per ticker with the SAME number of entries the real
    rule would fire (placed only on bars where indicators are warm)."""
    overrides: dict[str, pd.Series] = {}
    for tkr, df in panel.items():
        f = compute_features(df, params.fixed)
        real = entry_signal(f, params)
        eligible = f["sma_slow"].notna().to_numpy()       # warm-up complete
        k = int(real.sum())
        mask = np.zeros(len(f), dtype=bool)
        pos = np.where(eligible)[0]
        if k > 0 and len(pos) > 0:
            chosen = rng.choice(pos, size=min(k, len(pos)), replace=False)
            mask[chosen] = True
        overrides[tkr] = pd.Series(mask, index=f.index)
    return overrides


def ablation_test(panel: dict[str, pd.DataFrame], params: StrategyParams,
                  costs: CostModel, sizing: dict, *, n_random: int = 200,
                  min_percentile: float = 0.95, periods_per_year: int = 252,
                  seed: int = 0) -> AblationResult:
    real = run_backtest(panel, params, costs, sizing)
    strat_sr = annualized_sharpe(real.returns, periods_per_year)

    rng = np.random.default_rng(seed)
    rand_srs = []
    for _ in range(n_random):
        ov = _random_overrides(panel, params, rng)
        res = run_backtest(panel, params, costs, sizing, entry_overrides=ov)
        rand_srs.append(annualized_sharpe(res.returns, periods_per_year))
    rand = np.array([s for s in rand_srs if not np.isnan(s)])
    if len(rand) == 0:
        return AblationResult(strat_sr, float("nan"), float("nan"), float("nan"), False)
    pct = float((rand < strat_sr).mean())
    return AblationResult(
        strategy_sharpe=float(strat_sr),
        random_sharpe_mean=float(rand.mean()),
        random_sharpe_p95=float(np.percentile(rand, 95)),
        percentile_of_strategy=pct,
        passed=pct >= min_percentile,
    )
