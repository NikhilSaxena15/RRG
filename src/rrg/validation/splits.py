"""
Data splitting: Arena/Lockbox slicing and combinatorial purged groups.

* ``slice_panel`` cuts a {ticker: OHLCV} panel to a date window, but keeps a
  ``warmup`` lookback before the window start so indicators (SMA200, 252d high)
  are already "warm" on the first tradeable bar — without that warmup the first
  ~year of the Arena would silently have no signals.
* ``purged_groups`` partitions an ordered index into contiguous groups and, for
  a given test group, returns the train mask with a purge+embargo gap removed
  around the test block (Lopez de Prado). Used by walk-forward and CSCV so no
  training observation overlaps the label horizon of a test observation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def slice_panel(panel: dict[str, pd.DataFrame], start: str | None, end: str | None,
                warmup_days: int = 260) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    start_ts = pd.Timestamp(start) if start else None
    end_ts = pd.Timestamp(end) if end else None
    for tkr, df in panel.items():
        d = df
        if end_ts is not None:
            d = d[d.index <= end_ts]
        if start_ts is not None:
            warm_start = start_ts - pd.tseries.offsets.BDay(warmup_days)
            d = d[d.index >= warm_start]
        if len(d) > 0:
            out[tkr] = d
    return out


def contiguous_groups(n: int, n_groups: int) -> list[np.ndarray]:
    """Split range(n) into ``n_groups`` contiguous index blocks (time order
    preserved — no shuffling, per LdP)."""
    return [g for g in np.array_split(np.arange(n), n_groups) if len(g)]


def purged_train_mask(n: int, test_idx: np.ndarray, purge: int, embargo: int) -> np.ndarray:
    """Boolean mask over range(n): True = usable for training given a test block.

    Removes the test indices themselves plus ``purge`` bars before the test
    block and ``embargo`` bars after it.
    """
    mask = np.ones(n, dtype=bool)
    lo, hi = int(test_idx.min()), int(test_idx.max())
    mask[max(0, lo - purge): min(n, hi + embargo + 1)] = False
    return mask
