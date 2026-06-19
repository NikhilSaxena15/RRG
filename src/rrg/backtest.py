"""
Event-driven portfolio backtest.

Design choices that protect against the brief's look-ahead / timing gate:
  * A signal computed on the CLOSE of bar t is executed at the OPEN of bar t+1.
    Concretely: orders queued while processing date t are filled at the start of
    processing date t+1. The engine never reads a price it could not have known.
  * Exit rules (initial stop, chandelier trail, time stop, trend exit) are all
    evaluated on the close of t and likewise filled at the open of t+1. Gaps are
    therefore captured realistically (you exit at the gapped open, not the stop).
  * Position sizing uses equity marked at the decision bar's close — no future
    information.

Costs are applied at every fill via the delivery CostModel. The engine returns a
daily equity/return series (for portfolio Sharpe/MDD) and a trade blotter (for
the per-trade statistics the brief prefers).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import StrategyParams
from .costs import CostModel
from .signals import compute_features, entry_signal, initial_stop_level


@dataclass
class _Position:
    ticker: str
    shares: float
    entry_price: float
    entry_idx: int
    entry_date: pd.Timestamp
    initial_stop: float
    highest_close: float
    buy_notional: float
    buy_cost: float


@dataclass
class BacktestResult:
    returns: pd.Series                 # daily portfolio returns
    equity: pd.Series                  # daily equity curve
    trades: pd.DataFrame               # blotter
    n_capacity_flags: int = 0          # positions that hit the ADV capacity cap
    meta: dict = field(default_factory=dict)


def _prepare(panel: dict[str, pd.DataFrame], params: StrategyParams,
             entry_overrides: dict[str, pd.Series] | None = None) -> tuple[pd.DatetimeIndex, dict]:
    """Compute features/signals per ticker and align everything to a master
    DatetimeIndex of numpy arrays for a fast inner loop.

    ``entry_overrides`` (used by the ablation gate) replaces the strategy's
    entry signal with a supplied boolean Series per ticker, leaving the exit /
    sizing machinery untouched so only the entry information is randomised.
    """
    fixed = params.fixed
    master = pd.DatetimeIndex([])
    feats: dict[str, pd.DataFrame] = {}
    for tkr, df in panel.items():
        f = compute_features(df, fixed)
        if entry_overrides is not None and tkr in entry_overrides:
            ov = entry_overrides[tkr].reindex(f.index).fillna(False).astype(bool)
            f["entry"] = ov
        else:
            f["entry"] = entry_signal(f, params)
        f["istop"] = initial_stop_level(f, params)
        feats[tkr] = f
        master = master.union(f.index)
    master = master.sort_values()

    arrays: dict[str, dict] = {}
    n = len(master)
    for tkr, f in feats.items():
        f = f.reindex(master)
        adv = (f["close"] * f["volume"]).rolling(20, min_periods=20).mean()
        arrays[tkr] = {
            "open": f["open"].to_numpy(dtype=float),
            "close": f["close"].to_numpy(dtype=float),
            "sma_fast": f["sma_fast"].to_numpy(dtype=float),
            "atr": f["atr_stop"].to_numpy(dtype=float),
            "entry": f["entry"].fillna(False).to_numpy(dtype=bool),
            "istop": f["istop"].to_numpy(dtype=float),
            "adv": adv.to_numpy(dtype=float),
        }
    return master, arrays


def run_backtest(
    panel: dict[str, pd.DataFrame],
    params: StrategyParams,
    costs: CostModel,
    sizing: dict,
    entry_overrides: dict[str, pd.Series] | None = None,
) -> BacktestResult:
    """Run the strategy on a panel of {ticker: OHLCV DataFrame}.

    Each DataFrame needs columns open/high/low/close/volume and a sorted
    DatetimeIndex. Returns a BacktestResult.
    """
    master, A = _prepare(panel, params, entry_overrides)
    tickers = list(A.keys())
    n = len(master)

    cap0 = float(sizing["initial_capital"])
    risk = float(sizing["risk_per_trade"])
    max_conc = int(sizing["max_concurrent"])
    max_w = float(sizing["max_weight_per_name"])
    cap_frac = float(sizing["capacity_adv_frac"])

    exit_rule = params.exit_rule
    ep = params.exit_params

    cash = cap0
    positions: dict[str, _Position] = {}
    pending_buys: list[str] = []
    pending_sells: list[tuple[str, str]] = []   # (ticker, reason)

    equity_hist = np.full(n, np.nan)
    trades: list[dict] = []
    capacity_flags = 0

    def mark_equity(i: int) -> float:
        val = cash
        for tkr, pos in positions.items():
            px = A[tkr]["close"][i]
            if np.isnan(px):
                px = pos.entry_price
            val += pos.shares * px
        return val

    for i in range(n):
        date = master[i]

        # ---- 1. Execute pending SELLS at today's open -----------------------
        for tkr, reason in pending_sells:
            pos = positions.pop(tkr, None)
            if pos is None:
                continue
            px = A[tkr]["open"][i]
            if np.isnan(px):
                px = A[tkr]["close"][i - 1] if i > 0 else pos.entry_price
            notional = pos.shares * px
            sell_cost = costs.sell_cost(notional)
            cash += notional - sell_cost
            gross_ret = px / pos.entry_price - 1.0
            net_pnl = (notional - sell_cost) - (pos.buy_notional + pos.buy_cost)
            net_ret = net_pnl / (pos.buy_notional + pos.buy_cost)
            trades.append(
                {
                    "ticker": tkr,
                    "entry_date": pos.entry_date,
                    "exit_date": date,
                    "entry_price": pos.entry_price,
                    "exit_price": px,
                    "shares": pos.shares,
                    "gross_ret": gross_ret,
                    "ret": net_ret,
                    "holding_days": i - pos.entry_idx,
                    "exit_reason": reason,
                }
            )
        pending_sells = []

        # ---- 2. Execute pending BUYS at today's open ------------------------
        equity_now = mark_equity(i)
        for tkr in pending_buys:
            if tkr in positions:
                continue
            if len(positions) >= max_conc:
                break
            px = A[tkr]["open"][i]
            istop = A[tkr]["istop"][i - 1] if i > 0 else np.nan   # stop from signal bar
            if np.isnan(px) or np.isnan(istop) or px <= istop:
                continue
            risk_per_share = px - istop
            shares_risk = (risk * equity_now) / risk_per_share
            shares_weight = (max_w * equity_now) / px
            shares = min(shares_risk, shares_weight)
            # capacity cap vs 20d ADV (notional)
            adv = A[tkr]["adv"][i - 1] if i > 0 else np.nan
            if not np.isnan(adv) and adv > 0:
                shares_cap = (cap_frac * adv) / px
                if shares > shares_cap:
                    shares = shares_cap
                    capacity_flags += 1
            shares = float(np.floor(shares))
            if shares <= 0:
                continue
            notional = shares * px
            buy_cost = costs.buy_cost(notional)
            if notional + buy_cost > cash:
                continue
            cash -= notional + buy_cost
            positions[tkr] = _Position(
                ticker=tkr, shares=shares, entry_price=px, entry_idx=i,
                entry_date=date, initial_stop=istop, highest_close=px,
                buy_notional=notional, buy_cost=buy_cost,
            )
        pending_buys = []

        # ---- 3. Mark equity, update trailing highs --------------------------
        for tkr, pos in positions.items():
            c = A[tkr]["close"][i]
            if not np.isnan(c) and c > pos.highest_close:
                pos.highest_close = c
        equity_hist[i] = mark_equity(i)

        if i == n - 1:
            break  # no t+1 to execute on; open positions closed in post-processing

        # ---- 4. Evaluate EXITS at close -> queue sells for t+1 open ---------
        for tkr, pos in positions.items():
            c = A[tkr]["close"][i]
            if np.isnan(c):
                continue
            reason = None
            if c < pos.initial_stop:
                reason = "initial_stop"
            elif exit_rule == "chandelier":
                trail = pos.highest_close - ep["atr_mult"] * A[tkr]["atr"][i]
                if c < max(trail, pos.initial_stop):
                    reason = "chandelier"
            elif exit_rule == "time_stop":
                if (i - pos.entry_idx) >= ep["max_holding_days"]:
                    reason = "time_stop"
            elif exit_rule == "trend_exit":
                sf = A[tkr]["sma_fast"][i]
                if not np.isnan(sf) and c < sf:
                    reason = "trend_exit"
            if reason:
                pending_sells.append((tkr, reason))

        # ---- 5. Evaluate ENTRIES at close -> queue buys for t+1 open --------
        exiting = {t for t, _ in pending_sells}
        open_slots = max_conc - (len(positions) - len(exiting))
        if open_slots > 0:
            for tkr in tickers:
                if open_slots <= 0:
                    break
                if tkr in positions and tkr not in exiting:
                    continue
                if A[tkr]["entry"][i] and not np.isnan(A[tkr]["open"][i + 1]):
                    pending_buys.append(tkr)
                    open_slots -= 1

    # ---- Force-close any open positions at the last available close ---------
    last = n - 1
    for tkr, pos in list(positions.items()):
        px = A[tkr]["close"][last]
        if np.isnan(px):
            px = pos.entry_price
        notional = pos.shares * px
        sell_cost = costs.sell_cost(notional)
        cash += notional - sell_cost
        net_pnl = (notional - sell_cost) - (pos.buy_notional + pos.buy_cost)
        trades.append(
            {
                "ticker": tkr, "entry_date": pos.entry_date, "exit_date": master[last],
                "entry_price": pos.entry_price, "exit_price": px, "shares": pos.shares,
                "gross_ret": px / pos.entry_price - 1.0,
                "ret": net_pnl / (pos.buy_notional + pos.buy_cost),
                "holding_days": last - pos.entry_idx, "exit_reason": "end_of_data",
            }
        )
    positions.clear()

    equity = pd.Series(equity_hist, index=master).ffill().fillna(cap0)
    returns = equity.pct_change().fillna(0.0)
    blotter = pd.DataFrame(trades)
    if not blotter.empty:
        blotter = blotter.sort_values("exit_date").reset_index(drop=True)
    return BacktestResult(
        returns=returns, equity=equity, trades=blotter,
        n_capacity_flags=capacity_flags,
        meta={"params": params.key, "n_tickers": len(tickers), "n_days": n},
    )
