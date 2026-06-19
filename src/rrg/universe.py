"""
Nifty 200 universe.

IMPORTANT SURVIVORSHIP CAVEAT (read the README): ``data/nifty200.csv`` is the
*current* index membership. Applying it back to 2010 introduces two upward
biases the research brief explicitly warns about:
  1. Survivorship  - names delisted or removed from the index are absent.
  2. Index look-ahead - we "know" today's constituents, i.e. today's winners.
Both flatter returns. The direction of the bias is optimistic. Mitigations:
  * supply a point-in-time membership file and use ``load_universe(asof=...)``;
  * run the robustness pass on a broad static liquid universe.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import project_root


def load_universe(csv: str | Path = "data/nifty200.csv") -> list[str]:
    p = Path(csv)
    if not p.is_absolute():
        p = project_root() / p
    df = pd.read_csv(p)
    return df["ticker"].astype(str).str.strip().tolist()


def load_universe_table(csv: str | Path = "data/nifty200.csv") -> pd.DataFrame:
    p = Path(csv)
    if not p.is_absolute():
        p = project_root() / p
    return pd.read_csv(p)
