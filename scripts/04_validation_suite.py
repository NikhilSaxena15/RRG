#!/usr/bin/env python3
"""
Step 4 — Print the anti-overfitting gate table from the saved pipeline state.

    python scripts/03_arena_search.py --synthetic   # produce state first
    python scripts/04_validation_suite.py
"""
from __future__ import annotations

import pickle

from _common import STATE_PATH

from rrg.pipeline import gate_table


def main() -> None:
    if not STATE_PATH.exists():
        raise SystemExit("No pipeline state. Run scripts/03_arena_search.py first.")
    with open(STATE_PATH, "rb") as fh:
        out = pickle.load(fh)

    gt = gate_table(out)
    print(f"Selected config: {out['best_key']}  (N_eff trials={out['n_eff_trials']:.1f})\n")
    print(gt.to_string(index=False))
    n_pass = int(gt["passed"].sum())
    print(f"\nGates passed: {n_pass}/{len(gt)}")
    suf = out["gates"]["sufficiency"]
    print(f"Statistical sufficiency: bets={suf['n_bets']}  MinTRL={suf['min_trl']:.0f}  "
          f"Lo SE(Sharpe)={suf['lo_se']:.3f}")


if __name__ == "__main__":
    main()
