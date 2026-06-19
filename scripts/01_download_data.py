#!/usr/bin/env python3
"""
Step 1 — Download the Nifty 200 daily history via yfinance into data/cache/.

Run this in an environment WITH outbound access to Yahoo Finance (the sealed
build environment blocks it). Data is split/bonus/dividend adjusted and cached
as parquet, so subsequent runs of the pipeline are offline and fast.

    python scripts/01_download_data.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rrg.config import load_config           # noqa: E402
from rrg.data_loader import download_panel    # noqa: E402
from rrg.universe import load_universe        # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/strategy.yaml")
    ap.add_argument("--no-cache", action="store_true", help="ignore existing cache")
    args = ap.parse_args()

    cfg = load_config(args.config)
    u = cfg.universe
    tickers = load_universe(u["list_csv"]) + [u["benchmark"]]
    print(f"Downloading {len(tickers)} symbols {u['start']} -> {u['end'] or 'today'} ...")
    panel = download_panel(tickers, u["start"], u["end"], u["min_history_days"],
                           use_cache=not args.no_cache)
    print(f"Done. {len(panel)} symbols with usable history cached in data/cache/.")


if __name__ == "__main__":
    main()
