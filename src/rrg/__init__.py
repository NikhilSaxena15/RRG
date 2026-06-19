"""
RRG — Rigorous Research on (base-breakout) s-Grade signals.

A pre-registered, anti-overfitting backtest framework for a daily Stage-2
"base breakout on volume" equity strategy on the NSE Nifty 200 universe.

The package is intentionally split so each concern is independently testable:
    config      - load + SHA-256 hash the pre-registered strategy.yaml (Gate 0)
    universe    - Nifty 200 ticker list (current membership; survivorship caveat)
    data_loader - yfinance download with retry/backoff + on-disk parquet cache
    indicators  - SMA/EMA/ATR/RSI/Donchian/realized-vol/volume-MA (no look-ahead)
    signals     - the pre-registered entry/exit family (V1 base / V2 vcp / V3 mom)
    costs       - NSE delivery (CNC) transaction-cost model
    backtest    - event-driven engine, t+1-open execution, sizing, capacity
    metrics     - performance + statistical estimators (Lo SE, MinTRL)
    validation  - ablation / walk-forward / CSCV-PBO / DSR / bootstrap / plateau
    report      - plots + markdown/HTML summary
"""

__version__ = "1.0.0"
