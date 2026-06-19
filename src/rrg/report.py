"""
Reporting — plots + a markdown summary written to ``results/``.

Kept deliberately light (matplotlib Agg, no seaborn) so it runs headless in any
environment. ``save_report`` is the single entry point used by the scripts.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import metrics  # noqa: E402
from .pipeline import gate_table  # noqa: E402


def _plot_equity(arena_eq: pd.Series, lock_eq: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    (arena_eq / arena_eq.iloc[0]).plot(ax=ax, label="Arena (in-sample)")
    if lock_eq is not None and len(lock_eq) > 1:
        (lock_eq / lock_eq.iloc[0]).plot(ax=ax, label="Lockbox (OOS)")
    ax.set_title("Equity curve (normalized)")
    ax.set_ylabel("growth of 1")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_drawdown(eq: pd.Series, path: Path) -> None:
    dd = eq / eq.cummax() - 1.0
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.fill_between(dd.index, dd.values, 0, color="crimson", alpha=0.5)
    ax.set_title("Drawdown (Arena best config)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_grid_heatmap(summary: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, variant in zip(axes, ["V1_base", "V2_vcp", "V3_momentum"]):
        sub = summary[summary["entry_variant"] == variant]
        if sub.empty:
            ax.set_visible(False)
            continue
        piv = sub.pivot_table(index="k_vol", columns="n_break", values="sharpe", aggfunc="mean")
        im = ax.imshow(piv.values, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(piv.columns)), piv.columns)
        ax.set_yticks(range(len(piv.index)), piv.index)
        ax.set_title(variant)
        ax.set_xlabel("n_break")
        fig.colorbar(im, ax=ax, fraction=0.046)
    axes[0].set_ylabel("k_vol")
    fig.suptitle("Arena Sharpe across the pre-registered grid (avg over exits)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_report(out: dict, outdir: str | Path = "results", label: str = "run") -> Path:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    arena = out["arena_result"]
    lock = out["lockbox_result"]
    _plot_equity(arena.equity, lock.equity, outdir / f"{label}_equity.png")
    _plot_drawdown(arena.equity, outdir / f"{label}_drawdown.png")
    _plot_grid_heatmap(out["search"]["summary"], outdir / f"{label}_grid.png")

    gt = gate_table(out)
    n_pass = int(gt["passed"].sum())
    ls = out["lockbox_summary"]
    ts = out["trade_stats"]

    lines = []
    lines.append(f"# RRG validation report — `{label}`\n")
    lines.append(f"- Pre-registration hash (Gate 0): `{out['config_hash'][:16]}...`")
    lines.append(f"- Selected config: **{out['best_key']}**")
    lines.append(f"- Effective independent trials (N_eff): {out['n_eff_trials']:.1f}")
    lines.append(f"- **Gates passed: {n_pass}/{len(gt)}**\n")

    lines.append("## Gate results\n")
    lines.append("| Gate | Value | Threshold | Pass |")
    lines.append("|---|---|---|---|")
    for _, r in gt.iterrows():
        lines.append(f"| {r['gate']} | {r['value']} | {r['threshold']} | "
                     f"{'PASS' if r['passed'] else 'FAIL'} |")

    lines.append("\n## Lockbox single pass (sealed OOS)\n")
    lines.append(f"- Arena Sharpe: {ls['arena_sharpe']:.2f}")
    lines.append(f"- Lockbox Sharpe: {ls['lockbox_sharpe']:.2f}")
    lines.append(f"- Sharpe degradation (OOS/IS): {ls['sharpe_degradation']:.2f}")
    lines.append(f"- Arena MDD: {ls['arena_mdd']:.1%} | Lockbox MDD: {ls['lockbox_mdd']:.1%}")
    lines.append(f"- Lockbox CAGR: {ls['lockbox_cagr']:.1%} | trades: {ls['lockbox_trades']}")

    lines.append("\n## Trade statistics (Arena best config)\n")
    lines.append(f"- Trades: {ts.n_trades} | win rate: {ts.win_rate:.1%} | "
                 f"profit factor: {ts.profit_factor:.2f}")
    lines.append(f"- Avg trade return: {ts.avg_return:.2%} | avg holding: "
                 f"{ts.avg_holding_days:.0f} days")
    lines.append(f"- Per-trade Sharpe: {ts.sharpe_per_trade:.3f} | skew: {ts.skew:.2f} | "
                 f"kurtosis: {ts.kurtosis:.2f}")

    lines.append("\n## Figures\n")
    lines.append(f"![equity]({label}_equity.png)")
    lines.append(f"![drawdown]({label}_drawdown.png)")
    lines.append(f"![grid]({label}_grid.png)")

    report_path = outdir / f"{label}_report.md"
    report_path.write_text("\n".join(lines))
    out["search"]["summary"].to_csv(outdir / f"{label}_grid_summary.csv", index=False)
    if not arena.trades.empty:
        arena.trades.to_csv(outdir / f"{label}_arena_trades.csv", index=False)
    return report_path
