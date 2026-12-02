"""Research-ready universe: point-in-time eligibility plus data readiness, reported as tiers.

Every conservative-set purchase and sale gets exactly one tier:

* **Tier 1, research-ready**: eligible at decision time (Form 4 price, market-cap proxy) and
  measurable (a price series that agrees with the insiders' own Form 4 prices, 20-day dollar
  volume above the floor, ticker mapping of at least the configured confidence). The only set
  used to size portfolios, tune strategies and choose frozen configurations.
* **Tier 2, covered but not ready**: a usable price series exists but at least one eligibility
  or readiness rule fails (sub-$5, small or unknown cap, thin trading, weak mapping). Reported
  separately as exploratory, never used for simulation or selection.
* **Tier 3, eligible but unmeasured**: eligible on Form 4 data but no usable price series
  (delisted, acquired, went dark, bad provider data). Always counted and stress-tested.
* **Tier 0**: ineligible and unmeasured. Counted only for completeness.

Eligibility never uses information from after the event: "currently listed" and "recent Form 4
filings" are look-ahead and appear only as diagnostics elsewhere. History spanning a strategy's
holding period is checked per horizon (`spans_<h>`), not baked into the tier.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import polars as pl

from insider_whales.calendar import get_calendar
from insider_whales.config import Settings
from insider_whales.evaluation.regimes import annotate_regime
from insider_whales.ingestion.price_runner import prices_dir

CONFIDENCE_RANK = {"low": 1, "medium": 2, "high": 3}
TIER_LABELS = {
    1: "Tier 1: research-ready",
    2: "Tier 2: covered, not ready",
    3: "Tier 3: eligible, unmeasured",
    0: "Tier 0: ineligible, unmeasured",
}
STEPS = (
    "0 conservative events",
    "1 Form 4 price at least the floor",
    "2 + market cap known and at least the floor (point-in-time eligible)",
    "3 + usable price series",
    "4 + 20-day dollar volume at least the floor",
    "5 + ticker mapping confidence at least the minimum (Tier 1)",
)


def ticker_confidence(identifiers: pl.DataFrame) -> pl.DataFrame:
    """Best confidence rank of each (security, ticker) pair in the security master."""
    return (
        identifiers.filter(pl.col("id_type") == "ticker")
        .with_columns(
            pl.col("confidence").replace_strict(CONFIDENCE_RANK, default=1).alias("conf_rank")
        )
        .group_by("security_id", "value")
        .agg(pl.col("conf_rank").max())
        .rename({"value": "symbol_used"})
    )


def load_tier_inputs(settings: Settings) -> pl.DataFrame:
    """Conservative purchases and sales with everything the tier rules need."""
    fdir = settings.data_dir / "processed" / "features"
    feats = pl.read_parquet(
        fdir / "event_features.parquet",
        columns=[
            "event_id",
            "issuer_cik",
            "trans_code",
            "is_conservative_set",
            "vwap",
            "mkt_adv_20",
        ],
    )
    ep = pl.read_parquet(
        prices_dir(settings) / "event_prices.parquet",
        columns=[
            "event_id",
            "security_id",
            "symbol_used",
            "symbol_kind",
            "entry_session",
            "market_cap_proxy",
            "mcap_group",
            "price_status",
            "series_last",
        ],
    )
    ident = pl.read_parquet(
        settings.data_dir / "processed" / "sec" / "security_identifiers.parquet"
    )
    return (
        feats.join(ep, on="event_id")
        .join(ticker_confidence(ident), on=["security_id", "symbol_used"], how="left")
        .filter(pl.col("is_conservative_set") & pl.col("trans_code").is_in(["P", "S"]))
        .sort("event_id")
    )


def period_of(settings: Settings, sessions: pl.Series) -> pl.Series:
    return pl.Series(
        "period", [settings.splits.split_of(d) if d else None for d in sessions], dtype=pl.String
    )


def assign_tiers(events: pl.DataFrame, settings: Settings) -> pl.DataFrame:
    """Add eligibility flags, `tier`, `period`, `regime`, `direction`, and `spans_<h>`."""
    u = settings.universe
    cal = get_calendar(settings.calendar.exchange)
    min_rank = CONFIDENCE_RANK[u.min_mapping_confidence]
    out = events.with_columns(
        pl.col("trans_code").replace_strict({"P": "purchase", "S": "sale"}).alias("direction"),
        (pl.col("price_status") == "ok").alias("covered"),
        (pl.col("vwap") >= u.min_price).fill_null(False).alias("price_ok"),
        pl.col("market_cap_proxy").is_not_null().alias("mcap_known"),
        (pl.col("market_cap_proxy") >= u.min_market_cap).fill_null(False).alias("mcap_ok"),
        (pl.col("mkt_adv_20") >= u.min_adv_dollars).fill_null(False).alias("adv_ok"),
        (pl.col("conf_rank").fill_null(1) >= min_rank).alias("mapping_ok"),
    ).with_columns(
        pl.col("entry_session").map_batches(lambda s: period_of(settings, s)).alias("period"),
    )
    out = annotate_regime(out, date_col="entry_session")
    cap_rule = pl.col("mcap_ok")
    if u.unknown_market_cap == "admit":
        cap_rule = cap_rule | ~pl.col("mcap_known")
    out = out.with_columns((pl.col("price_ok") & cap_rule).alias("pit_eligible"))
    ready = pl.col("covered") & pl.col("adv_ok") & pl.col("mapping_ok")
    out = out.with_columns(
        pl.when(pl.col("pit_eligible") & ready)
        .then(1)
        .when(pl.col("covered"))
        .then(2)
        .when(pl.col("pit_eligible"))
        .then(3)
        .otherwise(0)
        .cast(pl.Int8)
        .alias("tier")
    )
    spans = []
    for h in settings.event_study.horizons:
        exit_session = cal.shift_sessions(out["entry_session"].fill_null(date(2005, 1, 3)), h)
        spans.append(
            (pl.Series(exit_session) <= out["series_last"]).fill_null(False).alias(f"spans_{h}")
        )
    return out.with_columns(spans)


def build_event_tiers(settings: Settings) -> pl.DataFrame:
    tiers = assign_tiers(load_tier_inputs(settings), settings)
    return tiers.select(
        "event_id",
        "issuer_cik",
        "security_id",
        "direction",
        "period",
        "regime",
        "entry_session",
        "price_status",
        "covered",
        "price_ok",
        "mcap_known",
        "mcap_ok",
        "adv_ok",
        "mapping_ok",
        "pit_eligible",
        "tier",
        *[c for c in tiers.columns if c.startswith("spans_")],
    ).sort("event_id")


def waterfall(tiers: pl.DataFrame) -> pl.DataFrame:
    """Events and issuers left after each rule, by period and direction."""
    rules = [
        pl.lit(True),
        pl.col("price_ok"),
        pl.col("pit_eligible"),
        pl.col("pit_eligible") & pl.col("covered"),
        pl.col("pit_eligible") & pl.col("covered") & pl.col("adv_ok"),
        pl.col("tier") == 1,
    ]
    rows = []
    for (period, direction), part in tiers.group_by(["period", "direction"], maintain_order=True):
        for name, rule in zip(STEPS, rules, strict=True):
            kept = part.filter(rule)
            rows.append(
                {
                    "period": period,
                    "direction": direction,
                    "step": name,
                    "events": kept.height,
                    "issuers": kept["issuer_cik"].n_unique(),
                }
            )
    return pl.DataFrame(rows).sort("period", "direction", "step")


def tier_counts(tiers: pl.DataFrame) -> pl.DataFrame:
    return (
        tiers.group_by("period", "direction", "tier")
        .agg(pl.len().alias("events"), pl.col("issuer_cik").n_unique().alias("issuers"))
        .sort("period", "direction", "tier")
    )


def eligible_coverage(tiers: pl.DataFrame) -> pl.DataFrame:
    """Share of point-in-time eligible events that are measurable, and that are Tier 1."""
    return (
        tiers.filter(pl.col("pit_eligible"))
        .group_by("period", "direction")
        .agg(
            pl.len().alias("eligible"),
            pl.col("covered").mean().alias("covered_share"),
            (pl.col("tier") == 1).mean().alias("tier1_share"),
        )
        .sort("period", "direction")
    )


def unmeasured_reasons(tiers: pl.DataFrame) -> pl.DataFrame:
    """Why eligible events (Tier 3) have no price, by period and direction."""
    return (
        tiers.filter(pl.col("tier") == 3)
        .group_by("period", "direction", "price_status")
        .len()
        .sort(
            "period",
            "direction",
            "len",
            "price_status",
            descending=[False, False, True, False],
        )
    )


def tier3_stress(
    tiers: pl.DataFrame,
    events: pl.DataFrame,
    horizons: list[int],
    assumed_return: float,
    scenarios: tuple[float, ...] = (0.0, -0.05, -0.10),
    period: str = "development",
) -> pl.DataFrame:
    """Blend the measured eligible edge with assumed excess returns for the unmeasured part.

    `events` are study events (own returns and `exc_<h>`) carrying `pit_eligible`. The weight is
    the share of eligible events (in the same period and direction) that have a price.
    Scenario values are excess returns versus controls; `assumed_return` is the configured
    delisting return, an extreme case that treats every unmeasured event as a failure.
    """
    base = tiers.filter((pl.col("period") == period) & pl.col("pit_eligible"))
    rows = []
    for direction in ("purchase", "sale"):
        elig = base.filter(pl.col("direction") == direction)
        if elig.height == 0:
            continue
        weight = float(elig["covered"].mean())
        measured = events.filter((pl.col("direction") == direction) & pl.col("pit_eligible"))
        for h in horizons:
            col = f"exc_{h}"
            if col not in measured.columns:
                continue
            edge = measured[col].drop_nulls().mean()
            if edge is None:
                continue
            row: dict[str, Any] = {
                "direction": direction,
                "horizon": h,
                "eligible_events": elig.height,
                "measured_share": weight,
                "measured_edge": float(edge),
            }
            for s in (*scenarios, assumed_return):
                row[f"blended_{s:+.2f}"] = weight * float(edge) + (1 - weight) * s
            row["break_even_unmeasured"] = (
                -float(edge) * weight / (1 - weight) if weight < 1 else None
            )
            rows.append(row)
    return pl.DataFrame(rows)


# --- reporting ------------------------------------------------------------------------------

LABEL = (
    "> **Exploratory, survivor-only.** Tier 1 is measurable only because yfinance still has "
    "history for those companies; the eligible events without a price (Tier 3) are exactly the "
    "ones that disappeared. Counts only: no returns after 2020-12-31 are read here."
)


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def render_markdown(tiers: pl.DataFrame, settings: Settings) -> str:
    u = settings.universe
    periods = [
        p
        for p in ("development", "validation", "final_test")
        if p in set(tiers["period"].to_list())
    ]
    lines = [
        "# Research-ready universe (tiers)",
        "",
        LABEL,
        "",
        "Generated by `uv run insider-whales research-universe`. Conservative-set open-market "
        "purchases and sales, grouped by the session of first execution "
        f"(development {settings.splits.development[0]} to {settings.splits.development[1]}, "
        f"validation {settings.splits.validation[0]} to {settings.splits.validation[1]}).",
        "",
        "## Rules",
        "",
        "**Point-in-time eligibility** (known at the decision time, applied to every event):",
        "",
        f"- Form 4 average price at least ${u.min_price:g}.",
        f"- Market-cap proxy (Form 4 price x latest cover-page shares) at least "
        f"${u.min_market_cap / 1e6:,.0f}M. Unknown market cap: `{u.unknown_market_cap}`.",
        "",
        "**Data readiness** (can the outcome be measured):",
        "",
        "- A yfinance series exists and agrees with the insiders' own Form 4 prices.",
        f"- 20-day average dollar volume before entry at least ${u.min_adv_dollars / 1e6:g}M.",
        f"- Ticker mapping confidence of `{u.min_mapping_confidence}` or better in the security "
        "master (tickers that came only from the issuer-level fallback or the SEC current "
        "listing are low).",
        "- History must span the strategy's own holding period: checked per horizon "
        "(`spans_<h>` in `event_tiers.parquet`), not baked into the tier.",
        "",
        "**Tiers:** 1 = eligible and ready (the only set used for simulation, tuning and "
        "freezing); 2 = covered but not ready (exploratory, reported separately); "
        "3 = eligible but unmeasured (always counted, stress-tested); 0 = ineligible and "
        "unmeasured.",
        "",
        "Not eligibility rules: whether the issuer is listed today or filed recent Form 4s "
        "(both use information from after the event).",
        "",
        "## Events and issuers by tier",
        "",
        "| Period | Direction | Tier | Events | Issuers |",
        "|---|---|---|---|---|",
    ]
    for r in tier_counts(tiers).filter(pl.col("period").is_in(periods)).iter_rows(named=True):
        lines.append(
            f"| {r['period']} | {r['direction']} | {TIER_LABELS[r['tier']]} | "
            f"{r['events']:,} | {r['issuers']:,} |"
        )
    wf = waterfall(tiers).filter(pl.col("period").is_in(periods))
    lines += ["", "## Waterfall (events / issuers after each rule)", ""]
    lines += [
        "| Step | " + " | ".join(f"{p} {d}" for p in periods for d in ("purchase", "sale")) + " |",
        "|---|" + "---|" * (2 * len(periods)),
    ]
    for step in STEPS:
        cells = []
        for p in periods:
            for d in ("purchase", "sale"):
                r = wf.filter(
                    (pl.col("period") == p) & (pl.col("direction") == d) & (pl.col("step") == step)
                )
                cells.append(f"{r['events'][0]:,} / {r['issuers'][0]:,}" if r.height else "-")
        lines.append(f"| {step} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## How much of the eligible universe is measurable",
        "",
        "| Period | Direction | Eligible events | With a usable price | Tier 1 |",
        "|---|---|---|---|---|",
    ]
    for r in eligible_coverage(tiers).filter(pl.col("period").is_in(periods)).iter_rows(named=True):
        lines.append(
            f"| {r['period']} | {r['direction']} | {r['eligible']:,} | "
            f"{_pct(r['covered_share'])} | {_pct(r['tier1_share'])} |"
        )
    lines += [
        "",
        "## Why eligible events have no price (Tier 3)",
        "",
        "| Period | Direction | Reason | Events |",
        "|---|---|---|---|",
    ]
    for r in (
        unmeasured_reasons(tiers).filter(pl.col("period").is_in(periods)).iter_rows(named=True)
    ):
        lines.append(f"| {r['period']} | {r['direction']} | {r['price_status']} | {r['len']:,} |")
    lines += [""]
    return "\n".join(lines)


def run_research_universe(settings: Settings) -> dict[str, Any]:
    from insider_whales.config import REPO_ROOT

    tiers = build_event_tiers(settings)
    out = settings.data_dir / "processed" / "features"
    out.mkdir(parents=True, exist_ok=True)
    tiers.write_parquet(out / "event_tiers.parquet")
    doc = REPO_ROOT / "docs" / "data" / "research-universe.md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(render_markdown(tiers, settings))
    rep = settings.reports_dir / "research_universe"
    rep.mkdir(parents=True, exist_ok=True)
    waterfall(tiers).write_csv(rep / "waterfall.csv")
    tier_counts(tiers).write_csv(rep / "tier_counts.csv")
    return {"tiers": tiers, "doc": doc}
