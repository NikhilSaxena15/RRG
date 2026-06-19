#!/usr/bin/env python3
"""
Step 3 — Run the full pipeline (Arena grid search + gates + sealed Lockbox pass)
and persist the state so steps 4 and 5 can report on it without recomputing.

    python scripts/03_arena_search.py --synthetic
    python scripts/03_arena_search.py --random-null      # gates should FAIL
    python scripts/03_arena_search.py --real             # after step 1
"""
from __future__ import annotations

import argparse
import pickle

from _common import STATE_PATH, add_data_args, load_panel

from rrg.pipeline import gate_table, run_pipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    add_data_args(ap)
    args = ap.parse_args()

    cfg, panel = load_panel(args)
    print(f"Config hash (Gate 0): {cfg.sha256[:16]}...  panel size: {len(panel)} tickers")
    out = run_pipeline(panel, cfg, ablation_n=args.ablation_n)

    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE_PATH, "wb") as fh:
        pickle.dump(out, fh)
    print(f"\nBest config: {out['best_key']}")
    print(gate_table(out).to_string(index=False))
    print(f"\nState saved to {STATE_PATH}")


if __name__ == "__main__":
    main()
