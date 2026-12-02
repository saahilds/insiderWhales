"""Run configured strategies over a research split and write their signals.

Signals are generated from Tier 1 events only (research-ready, see `docs/data/research-universe.md`)
whose price history spans the strategy's own holding period. Nothing here reads prices or
returns: the view is the point-in-time feature table joined to the event tiers, cut at the end
of the requested split.
"""

from __future__ import annotations

import polars as pl

from insider_whales.calendar import get_calendar
from insider_whales.config import Settings
from insider_whales.evaluation.regimes import annotate_regime
from insider_whales.guards import require_split_open, split_window
from insider_whales.ingestion.price_runner import prices_dir
from insider_whales.strategies.base import Strategy, empty_signals
from insider_whales.strategies.context import with_purchase_record, with_sale_windows
from insider_whales.strategies.registry import build_strategies


def load_signal_view(settings: Settings) -> pl.DataFrame:
    """All conservative purchases and sales with features, symbol and tier information.

    Adds the S6 purchase-record columns (from development outcomes that had matured before each
    event) and the S7 sale-window columns; both are point-in-time per event.
    """
    fdir = settings.data_dir / "processed" / "features"
    feats = pl.read_parquet(fdir / "event_features.parquet").filter(
        pl.col("is_conservative_set") & pl.col("trans_code").is_in(["P", "S"])
    )
    tiers = pl.read_parquet(fdir / "event_tiers.parquet").select(
        "event_id", "tier", "period", "entry_session", pl.col("^spans_.*$")
    )
    symbols = pl.read_parquet(
        prices_dir(settings) / "event_prices.parquet", columns=["event_id", "symbol_used"]
    ).rename({"symbol_used": "symbol"})
    study_path = settings.data_dir / "processed" / "event_study" / "event_study_events.parquet"
    study = (
        pl.read_parquet(
            study_path,
            columns=["event_id", "insider_group_id", "available_at", "direction"]
            + [f"{n}_60" for n in ("mkt", "exit_date")],
        )
        if study_path.exists()
        else None
    )
    feats = with_sale_windows(with_purchase_record(feats, study))
    return feats.join(tiers, on="event_id").join(symbols, on="event_id").sort("event_id")


def generate_for_split(
    strategy: Strategy,
    view: pl.DataFrame,
    settings: Settings,
    split: str,
    tiers: tuple[int, ...] = (1,),
    allow_validation: bool = False,
) -> pl.DataFrame:
    """Signals of one strategy for events first executable inside `split`.

    Adds `tier`, `exit_session` (entry plus the holding period) and `horizon_complete` (the exit
    falls inside the split). Events without enough price history for the holding period are
    dropped, never padded.
    """
    require_split_open(split, allow_validation=allow_validation)
    lo, hi = split_window(settings, split)
    spans = f"spans_{strategy.holding_days}"
    if spans not in view.columns:
        raise ValueError(
            f"no price-history flag {spans!r}; holding periods must be one of "
            f"{list(settings.event_study.horizons)}"
        )
    scoped = view.filter(
        pl.col("tier").is_in(list(tiers))
        & pl.col("entry_session").is_between(lo, hi)
        & pl.col(spans)
    )
    signals = strategy.generate(scoped)
    if signals.height == 0:
        return empty_signals().with_columns(
            pl.lit(None, dtype=pl.Int8).alias("tier"),
            pl.lit(None, dtype=pl.Date).alias("exit_session"),
            pl.lit(None, dtype=pl.Boolean).alias("horizon_complete"),
            pl.lit(None, dtype=pl.String).alias("regime"),
        )
    cal = get_calendar(settings.calendar.exchange)
    exit_session = cal.shift_sessions(signals["entry_session"], strategy.holding_days)
    out = (
        signals.join(scoped.select("event_id", "tier"), on="event_id")
        .with_columns(exit_session.alias("exit_session"))
        .with_columns((pl.col("exit_session") <= hi).alias("horizon_complete"))
        .sort("decision_ts", "signal_id")
    )
    return annotate_regime(out, date_col="entry_session")


def run_strategies(
    settings: Settings,
    split: str = "development",
    only: list[str] | None = None,
    tiers: tuple[int, ...] = (1,),
    allow_validation: bool = False,
    view: pl.DataFrame | None = None,
) -> pl.DataFrame:
    strategies = build_strategies(settings, only)
    if not strategies:
        raise ValueError(f"no strategy matches {only}")
    view = load_signal_view(settings) if view is None else view
    frames = [
        generate_for_split(s, view, settings, split, tiers, allow_validation) for s in strategies
    ]
    return pl.concat(frames, how="vertical").sort("strategy", "decision_ts", "signal_id")


def signal_summary(signals: pl.DataFrame) -> pl.DataFrame:
    """Signals, issuers and complete-horizon signals per strategy and entry year."""
    return (
        signals.with_columns(pl.col("entry_session").dt.year().alias("year"))
        .group_by("strategy", "year")
        .agg(
            pl.len().alias("signals"),
            pl.col("issuer_cik").n_unique().alias("issuers"),
            pl.col("horizon_complete").sum().alias("complete_horizon"),
            pl.col("score").median().alias("median_score"),
        )
        .sort("strategy", "year")
    )


def strategy_totals(signals: pl.DataFrame) -> pl.DataFrame:
    return (
        signals.group_by("strategy")
        .agg(
            pl.len().alias("signals"),
            pl.col("issuer_cik").n_unique().alias("issuers"),
            pl.col("horizon_complete").sum().alias("complete_horizon"),
            pl.col("holding_days").first().alias("holding_days"),
        )
        .sort("strategy")
    )
