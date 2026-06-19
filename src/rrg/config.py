"""
Configuration loading and Gate-0 pre-registration hashing.

The strategy specification lives in ``config/strategy.yaml``. To honour the
research brief's Gate 0 ("pre-register the hypothesis, parameters and costs
before touching the Lockbox"), we compute a SHA-256 hash of the *exact bytes*
of that file and stamp it into every result artifact. If the file changes after
the Lockbox has been opened, the hash changes and the test is void.
"""
from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def project_root() -> Path:
    """Repo root = two levels up from this file (src/rrg/config.py)."""
    return Path(__file__).resolve().parents[2]


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else project_root() / p


@dataclass(frozen=True)
class Config:
    """Parsed strategy config plus its pre-registration hash."""

    raw: dict[str, Any]
    sha256: str
    path: Path

    # convenience accessors -------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    @property
    def universe(self) -> dict[str, Any]:
        return self.raw["universe"]

    @property
    def fixed(self) -> dict[str, Any]:
        return self.raw["fixed"]

    @property
    def grid(self) -> dict[str, Any]:
        return self.raw["grid"]

    @property
    def sizing(self) -> dict[str, Any]:
        return self.raw["sizing"]

    @property
    def costs(self) -> dict[str, Any]:
        return self.raw["costs"]

    @property
    def splits(self) -> dict[str, Any]:
        return self.raw["splits"]

    @property
    def gates(self) -> dict[str, Any]:
        return self.raw["gates"]

    def expand_grid(self) -> list["StrategyParams"]:
        """Cartesian product of the pre-registered grid -> list of trials.

        The number of returned configs is the *raw* trial count N used by the
        Deflated Sharpe Ratio (later deflated to an *effective* N via PnL
        correlation clustering).
        """
        g = self.grid
        combos = itertools.product(g["entry_variant"], g["n_break"], g["k_vol"], g["exit_rule"])
        out: list[StrategyParams] = []
        for variant, n_break, k_vol, exit_rule in combos:
            out.append(
                StrategyParams(
                    entry_variant=variant,
                    n_break=int(n_break),
                    k_vol=float(k_vol),
                    exit_rule=exit_rule,
                    exit_params=dict(g["exit_params"][exit_rule]),
                    fixed=dict(self.fixed),
                )
            )
        return out


@dataclass(frozen=True)
class StrategyParams:
    """A single concrete strategy configuration (one trial)."""

    entry_variant: str          # "V1_base" | "V2_vcp" | "V3_momentum"
    n_break: int                # Donchian breakout lookback
    k_vol: float                # volume multiple
    exit_rule: str              # "chandelier" | "time_stop" | "trend_exit"
    exit_params: dict[str, Any]
    fixed: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.entry_variant}|N{self.n_break}|k{self.k_vol}|{self.exit_rule}"


def sha256_file(path: str | Path) -> str:
    data = _resolve(path).read_bytes()
    return hashlib.sha256(data).hexdigest()


def load_config(path: str | Path = "config/strategy.yaml") -> Config:
    p = _resolve(path)
    raw = yaml.safe_load(p.read_text())
    return Config(raw=raw, sha256=sha256_file(p), path=p)
