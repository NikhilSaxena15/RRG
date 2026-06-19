"""
Gate 2 — Parameter plateau / sensitivity.

A real edge sits on a plateau: small parameter changes move performance only a
little. A spike that collapses when you nudge n_break or k_vol by one grid step
is an overfit artifact. We take the best config and inspect its grid neighbours
(same entry_variant and exit_rule, one step away in n_break or k_vol). The
worst-case relative Sharpe drop across neighbours must stay below the threshold.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import StrategyParams


@dataclass
class PlateauResult:
    best_key: str
    best_sharpe: float
    worst_neighbor_sharpe: float
    max_drop: float
    n_neighbors: int
    passed: bool


def _neighbors(p: StrategyParams, n_break_vals: list[int], k_vol_vals: list[float]) -> list[tuple]:
    nb_idx = n_break_vals.index(p.n_break)
    kv_idx = k_vol_vals.index(p.k_vol)
    out = []
    for d in (-1, 1):
        if 0 <= nb_idx + d < len(n_break_vals):
            out.append((p.entry_variant, n_break_vals[nb_idx + d], p.k_vol, p.exit_rule))
        if 0 <= kv_idx + d < len(k_vol_vals):
            out.append((p.entry_variant, p.n_break, k_vol_vals[kv_idx + d], p.exit_rule))
    return out


def plateau_test(grid_sharpes: dict[str, float], params_by_key: dict[str, StrategyParams],
                 best_key: str, n_break_vals: list[int], k_vol_vals: list[float],
                 max_drop: float = 0.30) -> PlateauResult:
    best = params_by_key[best_key]
    best_sr = grid_sharpes[best_key]
    neigh_keys = []
    for variant, nb, kv, ex in _neighbors(best, n_break_vals, k_vol_vals):
        key = f"{variant}|N{nb}|k{kv}|{ex}"
        if key in grid_sharpes:
            neigh_keys.append(key)
    if not neigh_keys:
        return PlateauResult(best_key, best_sr, float("nan"), float("nan"), 0, False)
    neigh_srs = [grid_sharpes[k] for k in neigh_keys]
    worst = float(np.nanmin(neigh_srs))
    drop = (best_sr - worst) / abs(best_sr) if best_sr not in (0, np.nan) else float("inf")
    return PlateauResult(
        best_key=best_key, best_sharpe=float(best_sr), worst_neighbor_sharpe=worst,
        max_drop=float(drop), n_neighbors=len(neigh_keys),
        passed=(drop <= max_drop) and (worst > 0),
    )
