"""Shared helpers for the numbered pipeline scripts."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# make ``src`` importable when scripts are run directly
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rrg.config import load_config            # noqa: E402
from rrg.data_loader import (                 # noqa: E402
    download_panel, generate_random_walk_panel, generate_synthetic_panel,
)
from rrg.universe import load_universe        # noqa: E402

STATE_PATH = ROOT / "results" / "pipeline_state.pkl"


def add_data_args(ap: argparse.ArgumentParser) -> None:
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--synthetic", action="store_true",
                     help="injected-signal synthetic panel (no network)")
    src.add_argument("--random-null", action="store_true",
                     help="pure random-walk panel; gates must FAIL (no network)")
    src.add_argument("--real", action="store_true",
                     help="real Nifty-200 data via yfinance cache (needs network once)")
    ap.add_argument("--config", default="config/strategy.yaml")
    ap.add_argument("--n-tickers", type=int, default=40, help="synthetic panel size")
    ap.add_argument("--ablation-n", type=int, default=None,
                    help="override #random draws in the ablation gate")


def load_panel(args):
    cfg = load_config(args.config)
    if args.real:
        u = cfg.universe
        tickers = load_universe(u["list_csv"])
        panel = download_panel(tickers, u["start"], u["end"], u["min_history_days"])
    elif args.random_null:
        panel = generate_random_walk_panel(n_tickers=args.n_tickers)
    else:  # default = synthetic
        panel = generate_synthetic_panel(n_tickers=args.n_tickers)
    return cfg, panel
