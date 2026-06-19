#!/usr/bin/env python3
"""
One-shot pipeline runner: data -> Arena grid search -> gates -> Lockbox -> report.

Examples
--------
    # full pipeline on injected-signal synthetic data (no network):
    python run_all.py --synthetic --label synthetic

    # the noise null: validation gates should mostly FAIL here:
    python run_all.py --random-null --label random_null

    # real Nifty-200 run (after `python scripts/01_download_data.py`):
    python run_all.py --real --label nifty200
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from _common import load_panel                 # noqa: E402
from rrg.pipeline import gate_table, run_pipeline  # noqa: E402
from rrg.report import save_report             # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--synthetic", action="store_true")
    grp.add_argument("--random-null", action="store_true")
    grp.add_argument("--real", action="store_true")
    ap.add_argument("--config", default="config/strategy.yaml")
    ap.add_argument("--n-tickers", type=int, default=40)
    ap.add_argument("--ablation-n", type=int, default=None)
    ap.add_argument("--label", default="run")
    args = ap.parse_args()

    cfg, panel = load_panel(args)
    print(f"Config hash (Gate 0): {cfg.sha256[:16]}...   panel: {len(panel)} tickers")
    out = run_pipeline(panel, cfg, ablation_n=args.ablation_n)

    gt = gate_table(out)
    print("\n=== Gate table ===")
    print(gt.to_string(index=False))
    print(f"\nGates passed: {int(gt['passed'].sum())}/{len(gt)}")

    ls = out["lockbox_summary"]
    print("\n=== Lockbox (sealed OOS, single pass) ===")
    print(f"Arena Sharpe {ls['arena_sharpe']:.2f} | Lockbox Sharpe {ls['lockbox_sharpe']:.2f} "
          f"| degradation {ls['sharpe_degradation']:.2f}")

    path = save_report(out, label=args.label)
    print(f"\nReport written: {path}")


if __name__ == "__main__":
    main()
