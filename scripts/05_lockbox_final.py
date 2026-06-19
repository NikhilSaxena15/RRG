#!/usr/bin/env python3
"""
Step 5 — Report the sealed Lockbox single-pass result and write the full report
(markdown + figures) to results/.

    python scripts/05_lockbox_final.py --label synthetic
"""
from __future__ import annotations

import argparse
import pickle

from _common import STATE_PATH

from rrg.report import save_report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    args = ap.parse_args()

    if not STATE_PATH.exists():
        raise SystemExit("No pipeline state. Run scripts/03_arena_search.py first.")
    with open(STATE_PATH, "rb") as fh:
        out = pickle.load(fh)

    ls = out["lockbox_summary"]
    print("=== Lockbox single pass (sealed OOS) ===")
    print(f"Arena Sharpe   : {ls['arena_sharpe']:.2f}")
    print(f"Lockbox Sharpe : {ls['lockbox_sharpe']:.2f}")
    print(f"Degradation    : {ls['sharpe_degradation']:.2f} (OOS/IS)")
    print(f"Lockbox MDD    : {ls['lockbox_mdd']:.1%}  CAGR: {ls['lockbox_cagr']:.1%}")

    path = save_report(out, label=args.label)
    print(f"\nReport written: {path}")


if __name__ == "__main__":
    main()
