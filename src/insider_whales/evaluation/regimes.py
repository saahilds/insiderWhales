"""Regime labels for stratified reporting (Option C).

Annotates dates with `configs/regimes.yaml` windows. Does **not** change
`configs/base.yaml` train/val/final_test splits or `frozen.lock`. Thin cells
keep the go/no-go sample bar (300 signals / 100 issuers) and are marked
INCONCLUSIVE rather than silently dropped. Exploratory / survivor-only.
"""

from __future__ import annotations

from datetime import date

import polars as pl

from insider_whales.config import load_regimes, regime_of
from insider_whales.evaluation.classify import MIN_ISSUERS, MIN_SIGNALS

SAMPLE_BAR_NOTE = (
    f"Per-regime cells use the same go/no-go sample bar ({MIN_SIGNALS} signals / "
    f"{MIN_ISSUERS} issuers). Thin cells (e.g. covid_crash, strict strategies) are "
    "marked **INCONCLUSIVE** / empty — the bar is not lowered."
)

OPTION_C_NOTE = (
    "Regime protocol: **Option C** — calendar splits and M3–M5 claims stay locked; "
    "regime tables reinterpret existing artefacts (exploratory / survivor-only). "
    "Do not blend validation and final-test into one edge, and read metrics by regime."
)


def regime_series(
    sessions: pl.Series,
    regimes: dict[str, tuple[date, date]] | None = None,
) -> pl.Series:
    """Map a Date series to regime ids (None outside labelled windows)."""
    windows = regimes if regimes is not None else load_regimes()
    return pl.Series(
        "regime",
        [regime_of(d, windows) if d is not None else None for d in sessions],
        dtype=pl.String,
    )


def annotate_regime(
    frame: pl.DataFrame,
    date_col: str = "entry_session",
    *,
    regimes: dict[str, tuple[date, date]] | None = None,
    out_col: str = "regime",
) -> pl.DataFrame:
    """Attach a regime column from `date_col` (overwrite if already present)."""
    if date_col not in frame.columns:
        raise ValueError(f"annotate_regime needs {date_col!r}; columns={frame.columns}")
    windows = regimes if regimes is not None else load_regimes()
    labelled = frame.drop(out_col) if out_col in frame.columns else frame
    return labelled.with_columns(
        pl.col(date_col).map_batches(lambda s: regime_series(s, windows)).alias(out_col)
    )


def sample_bar_status(n_signals: int, n_issuers: int) -> str:
    """Return ok / INCONCLUSIVE / empty for a stratified cell."""
    if n_signals <= 0 and n_issuers <= 0:
        return "empty"
    if n_signals < MIN_SIGNALS or n_issuers < MIN_ISSUERS:
        return "INCONCLUSIVE"
    return "ok"


def signal_regime_summary(signals: pl.DataFrame) -> pl.DataFrame:
    """Signals / issuers / complete-horizon per strategy × regime, with sample-bar status."""
    if signals.height == 0:
        return pl.DataFrame(
            schema={
                "strategy": pl.String,
                "regime": pl.String,
                "signals": pl.Int64,
                "issuers": pl.Int64,
                "complete_horizon": pl.Int64,
                "sample_bar": pl.String,
            }
        )
    frame = annotate_regime(signals) if "regime" not in signals.columns else signals
    summary = (
        frame.group_by("strategy", "regime")
        .agg(
            pl.len().alias("signals"),
            pl.col("issuer_cik").n_unique().alias("issuers"),
            pl.col("horizon_complete").sum().alias("complete_horizon")
            if "horizon_complete" in frame.columns
            else pl.lit(0).alias("complete_horizon"),
        )
        .sort("strategy", "regime")
    )
    statuses = [
        sample_bar_status(int(r["signals"]), int(r["issuers"]))
        for r in summary.iter_rows(named=True)
    ]
    return summary.with_columns(pl.Series("sample_bar", statuses, dtype=pl.String))


def portfolio_regime_summary(
    trades: pl.DataFrame,
    *,
    date_col: str = "session",
) -> pl.DataFrame:
    """Buy counts and notional by regime from portfolio trades (entry/exit sessions)."""
    empty = pl.DataFrame(
        schema={
            "regime": pl.String,
            "n_buys": pl.Int64,
            "n_sells": pl.Int64,
            "buy_issuers": pl.Int64,
            "buy_notional": pl.Float64,
            "sample_bar": pl.String,
        }
    )
    if trades.height == 0 or date_col not in trades.columns:
        return empty
    labelled = annotate_regime(trades, date_col=date_col)
    is_buy = pl.col("side") == "buy" if "side" in labelled.columns else pl.lit(True)
    is_sell = pl.col("side") == "sell" if "side" in labelled.columns else pl.lit(False)
    issuer = (
        pl.col("issuer_cik").filter(is_buy).n_unique()
        if "issuer_cik" in labelled.columns
        else pl.lit(0)
    )
    notional = (
        pl.col("notional").filter(is_buy).sum() if "notional" in labelled.columns else pl.lit(0.0)
    )
    summary = (
        labelled.group_by("regime")
        .agg(
            is_buy.sum().alias("n_buys"),
            is_sell.sum().alias("n_sells"),
            issuer.alias("buy_issuers"),
            notional.alias("buy_notional"),
        )
        .sort("regime")
    )
    statuses = [
        sample_bar_status(int(r["n_buys"]), int(r["buy_issuers"] or 0))
        for r in summary.iter_rows(named=True)
    ]
    return summary.with_columns(pl.Series("sample_bar", statuses, dtype=pl.String))


def render_signal_regime_section(
    signals: pl.DataFrame,
    *,
    regimes: dict[str, tuple[date, date]] | None = None,
) -> list[str]:
    """Markdown lines for the per-regime signal breakdown inside one split report."""
    windows = regimes if regimes is not None else load_regimes()
    summary = signal_regime_summary(signals)
    lines = [
        "## Signals by regime (within this split)",
        "",
        OPTION_C_NOTE,
        "",
        SAMPLE_BAR_NOTE,
        "",
        "| Strategy | Regime | Signals | Issuers | Complete horizon | Sample bar |",
        "|---|---|---|---|---|---|",
    ]
    if summary.height == 0:
        lines.append("| — | — | 0 | 0 | 0 | empty |")
        lines.append("")
        return lines

    # Emit every regime window for strategies that appear, so empty cells stay visible.
    strategies = sorted({r["strategy"] for r in summary.iter_rows(named=True)})
    have = {(r["strategy"], r["regime"]): r for r in summary.iter_rows(named=True)}
    for sid in strategies:
        for regime_id in windows:
            r = have.get((sid, regime_id))
            if r is None:
                lines.append(f"| {sid} | `{regime_id}` | 0 | 0 | 0 | empty |")
                continue
            regime_label = r["regime"] if r["regime"] is not None else "(unlabelled)"
            lines.append(
                f"| {sid} | `{regime_label}` | {r['signals']:,} | {r['issuers']:,} | "
                f"{r['complete_horizon']:,} | {r['sample_bar']} |"
            )
        # Any signals outside labelled windows.
        outside = have.get((sid, None))
        if outside:
            lines.append(
                f"| {sid} | (unlabelled) | {outside['signals']:,} | {outside['issuers']:,} | "
                f"{outside['complete_horizon']:,} | {outside['sample_bar']} |"
            )
    lines.append("")
    return lines


def render_portfolio_regime_section(
    trades: pl.DataFrame,
    *,
    regimes: dict[str, tuple[date, date]] | None = None,
    date_col: str = "session",
) -> list[str]:
    """Markdown lines for trade activity by regime."""
    windows = regimes if regimes is not None else load_regimes()
    summary = portfolio_regime_summary(trades, date_col=date_col)
    have = {r["regime"]: r for r in summary.iter_rows(named=True)}
    lines = [
        "## Activity by regime (trade session dates)",
        "",
        OPTION_C_NOTE,
        "",
        SAMPLE_BAR_NOTE,
        "",
        "| Regime | Buys | Sells | Buy notional | Sample bar |",
        "|---|---|---|---|---|",
    ]
    any_row = False
    for regime_id in windows:
        r = have.get(regime_id)
        if r is None:
            lines.append(f"| `{regime_id}` | 0 | 0 | 0.00 | empty |")
            continue
        any_row = True
        lines.append(
            f"| `{regime_id}` | {r['n_buys']:,} | {r['n_sells']:,} | "
            f"{r['buy_notional']:,.2f} | {r['sample_bar']} |"
        )
    outside = have.get(None)
    if outside:
        any_row = True
        lines.append(
            f"| (unlabelled) | {outside['n_buys']:,} | {outside['n_sells']:,} | "
            f"{outside['buy_notional']:,.2f} | {outside['sample_bar']} |"
        )
    if not any_row and summary.height == 0:
        lines.append("| — | 0 | 0 | 0.00 | empty |")
    lines.append("")
    return lines


def render_regimes_list(regimes: dict[str, tuple[date, date]] | None = None) -> str:
    """Plain-text listing of regime windows for the CLI."""
    windows = regimes if regimes is not None else load_regimes()
    lines = [
        "Market-regime labels (configs/regimes.yaml) — Option C reporting only;",
        "does not change configs/base.yaml splits or frozen.lock.",
        "",
    ]
    for name, (lo, hi) in windows.items():
        lines.append(f"{name}: {lo} → {hi}")
    lines.append("")
    return "\n".join(lines)
