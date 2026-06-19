# RRG — Base-Breakout Pattern: Pre-Registered, Anti-Overfitting Backtest (NSE Nifty 200)

This project turns the visual pattern on the **HSCL (Himadri Speciality Chemical)**
daily/weekly charts into a **mechanical, mathematically-defined daily strategy**,
then backtests it across the **Nifty 200** universe (2010 → today) under a strict
anti-overfitting protocol so the result is **not noise-fitted**.

The pattern: a long sideways **consolidation/base**, then a **decisive breakout to
new highs** confirmed by a **volume surge**, inside a rising long-term trend —
the classic Weinstein *Stage-2* / Darvas-box / O'Neil–Minervini *VCP* setup.

---

## ⚠️ Two things to read first

**1. Data access.** This repository was built in a sandbox whose network policy
**blocks Yahoo Finance and every NSE/BSE data host** (only PyPI + the git proxy
are reachable). So `yfinance` **cannot download data inside that sandbox**. The
code is fully written and unit-tested there on synthetic data; **you run the real
download** (`scripts/01_download_data.py`) **locally or in an open-network
environment**, after which the whole pipeline runs offline from a parquet cache.

**2. Survivorship bias.** `data/nifty200.csv` is the **current** Nifty 200
membership. Applying today's constituents back to 2010 introduces two *optimistic*
biases the protocol warns about: survivorship (delisted/removed names are absent)
and index look-ahead (we "know" today's winners). Treat absolute returns as an
**upper bound**. Mitigations are built in — see [Caveats](#caveats).

---

## The pattern, formalized (pre-registered — Gate 0)

Everything below is frozen in **`config/strategy.yaml`**, which is SHA-256 hashed
and stamped into every result. Signals are computed on the **close of day t** and
executed at the **open of day t+1** (strict no-look-ahead). Long-only.

**Fixed trend filter (Stage 2):** `Close > SMA200` and `SMA50 > SMA200`
**Fixed volume confirmation:** `Volume ≥ k_vol · SMA50(Volume)`

**Three breakout variants (the small pre-registered family):**

| Variant | Core condition |
|---|---|
| **V1_base** | `Close > prior_high(n_break)` (Donchian) **and** base tightness `(HH−LL)/LL ≤ 0.50` |
| **V2_vcp** | `Close > prior_high(n_break)` **and** `ATR%(20) ≤` trailing-year 25th pct (contraction) |
| **V3_momentum** | `Close ≥ 0.95 × 252d-high` **and** `RSI(14) ≥ 60` |

**Search grid (the only tunable knobs):** `entry_variant × n_break{50,100} ×
k_vol{1.5,2.0,2.5} × exit{chandelier, time_stop, trend_exit}` → 54 trials. The DSR
later deflates by the *effective* number of independent trials, not the raw 54.

**Exit / risk (fixed):** chandelier `3·ATR22` trail, or 40-day time stop, or
`Close < SMA50`; initial hard stop `max(entry − 1.5·ATR22, breakout pivot)`;
0.75% equity risk per trade; ≤20 concurrent; capacity cap `≤1% of 20-day ADV`.

---

## Anti-overfitting protocol (mapped to the research brief)

Split: **Arena** (in-sample, 2010–2019) → purge+embargo gap → **sealed Lockbox**
(2020→today, opened **once**). All tuning happens on the Arena.

| Gate | What it checks | Pass bar (retail) |
|---|---|---|
| 0  Pre-registration | `strategy.yaml` SHA-256 logged before Lockbox | hash recorded |
| 0a Ablation vs random | entry beats matched random entries | ≥95th pctile |
| 2  Plateau | ±1 grid-step Sharpe robustness | drop <30% |
| 3  Walk-forward | rolling OOS/IS efficiency | WFE ≥0.70 |
| 4  PBO (CSCV) | prob. of backtest overfitting | <0.50 |
| 5  Deflated Sharpe | significance after N_eff trials | DSR ≥0.90 |
| 5b Harvey–Liu | multiple-testing haircut | SR_hc ≥0.30 |
| 6  Stationary bootstrap | path robustness (Politis–Romano) | 5th-pct Sharpe ≥0.20 |
| 7  Cost stress | costs ×1.5, no sign flip, edge≥2× cost | pass |
| 9  Sufficiency | independent bets vs MinTRL, Lo SE | bets ≥ MinTRL |
| 10 Lockbox | single sealed OOS pass | degradation reported |

**Costs are DELIVERY (CNC), not intraday.** A multi-week swing pays STT 0.10% on
*both* legs (~20 bps) — the model defaults to ~45 bps round-trip incl. slippage,
far above the brief's 8.3 bps intraday figure. Using intraday costs here would
flatter the strategy by ~2.5×; Gate 7 exists to stop exactly that.

---

## Does the framework actually filter noise?

The single most important validation is that the gates **pass a known edge** and
**reject pure noise**. Run both yourself (no network needed):

```bash
python run_all.py --synthetic   --label synthetic     # injected base-breakout signal
python run_all.py --random-null --label random_null   # pure random walk (no edge)
```

Observed result of the bundled synthetic harness:

| Data | Gates passed | PBO | DSR | Walk-forward | MinTRL |
|---|---|---|---|---|---|
| Injected signal | **9 / 9** | 0.00 | 1.00 | WFE 1.44 | 1 |
| Random-walk null | **0 / 9** | 1.00 | 0.38 | WFE −1.97 | ∞ |

The suite finds the injected edge and unanimously rejects noise. (Synthetic
Sharpes are unrealistically high because the injected signal has little competing
noise — that is a *sanity check of the machinery*, not a performance claim.)

---

## Quickstart

```bash
pip install -r requirements.txt          # pandas, numpy, scipy, yfinance, ...

# 1) (open-network env) download real Nifty-200 history into data/cache/
python scripts/01_download_data.py

# 2) run the full pipeline on the real data + write results/nifty200_report.md
python run_all.py --real --label nifty200

# --- or, with no network, exercise the whole pipeline on synthetic data ---
python run_all.py --synthetic --label synthetic
```

Staged alternative (persists intermediate state):

```bash
python scripts/03_arena_search.py --real   # Arena search + gates + lockbox -> state
python scripts/04_validation_suite.py      # print the gate table
python scripts/05_lockbox_final.py --label nifty200   # report + figures
```

Run the tests:

```bash
python -m pytest -q
```

---

## Project structure

```
config/strategy.yaml     Gate-0 pre-registration (frozen, hashed)
data/nifty200.csv        universe (current membership; survivorship caveat)
src/rrg/
  config.py              load + SHA-256 hash the spec; expand the grid
  universe.py            Nifty 200 loader
  data_loader.py         yfinance download + cache + cleaning; synthetic generators
  indicators.py          SMA/EMA/ATR/RSI/Donchian/realized-vol  (all causal)
  signals.py             the V1/V2/V3 entry family + initial stop
  costs.py               NSE delivery (CNC) cost model + stress
  backtest.py            event-driven engine, t+1-open execution, sizing, capacity
  metrics.py             Sharpe/Sortino/MDD/CAGR/IR + Lo SE + MinTRL
  validation/            ablation, plateau, walkforward, cscv_pbo,
                         deflated_sharpe, bootstrap, cost_stress, splits
  search.py              Arena grid search -> returns matrix + summary
  pipeline.py            runs all gates + the sealed Lockbox pass
  report.py              plots + markdown report
scripts/                 01_download_data, 03_arena_search, 04_validation_suite,
                         05_lockbox_final
run_all.py               one-shot runner (--synthetic / --random-null / --real)
tests/                   pytest incl. test_no_lookahead (leakage audit)
```

---

## Caveats

- **Survivorship + index look-ahead** (above): absolute returns are an upper
  bound. To reduce it, supply a point-in-time membership file and extend
  `universe.load_universe` (a hook is noted in the source), and/or run on a broad
  static liquid universe rather than today's index.
- **yfinance NSE data quality**: adjusted prices, occasional bad ticks, bonus/
  split handling, variable listing dates — screened by `data_loader.clean_ohlcv`,
  but verify a few names against the exchange before trusting results.
- **Cost figures** are current to NSE 2025–26 and configurable in `strategy.yaml`;
  re-verify before each re-validation cycle.
- **CPCV/DSR mitigate but do not eliminate** overfitting risk; the Lockbox is a
  single pass on purpose — re-running it against new ideas voids the test.
- This is **research code, not investment advice.** Validate independently before
  risking capital.
