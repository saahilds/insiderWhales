"""Point-in-time context columns that S6 and S7 read from the event view.

Both are computed from disclosures and outcomes that were public before each event:

- S6 needs an insider's earlier completed purchases, judged by return in excess of the market.
  A past purchase counts only once its whole 60-session holding period ended before the
  signal's date, the same rule as `features.history.mature_profitability`.
- S7 needs, per sale, what other non-routine, non-scheduled insiders sold at the same issuer in
  the preceding days, built from the same binary-search windows as the cluster features.
"""

from __future__ import annotations

import polars as pl

from insider_whales.features.cluster import _window_pairs
from insider_whales.features.fundamentals import signal_date
from insider_whales.features.history import KEY, mature_profitability

PURCHASE_RECORD_HORIZON = 60
SALE_WINDOWS = (7, 14, 30)
FIRST_SALE_RATIO = 1e12


def purchase_record_columns() -> list[str]:
    return ["pr_n_completed", "pr_mean_excess", "pr_population_mean"]


def sale_window_columns(windows: tuple[int, ...] = SALE_WINDOWS) -> list[str]:
    return [
        f"sx_{name}_{w}d"
        for w in windows
        for name in ("n_sellers", "value", "min_change", "max_ratio")
    ]


def with_purchase_record(
    events: pl.DataFrame, study: pl.DataFrame | None, horizon: int = PURCHASE_RECORD_HORIZON
) -> pl.DataFrame:
    """Add `pr_n_completed`, `pr_mean_excess` and `pr_population_mean` to `events`.

    `study` holds past events with `direction`, `exit_date_<h>` and `mkt_<h>` (return less the
    broad-market return). `pr_population_mean` is the mean of that excess over every purchase
    completed before the signal's date, whoever made it, which S6 shrinks toward.
    """
    cols = purchase_record_columns()
    if study is None or study.height == 0:
        return events.with_columns(
            pl.lit(0).alias(cols[0]),
            pl.lit(None, dtype=pl.Float64).alias(cols[1]),
            pl.lit(None, dtype=pl.Float64).alias(cols[2]),
        )
    exc, exit_ = f"mkt_{horizon}", f"exit_date_{horizon}"
    past = study.filter(
        (pl.col("direction") == "purchase")
        & pl.col(exc).is_not_null()
        & pl.col(exit_).is_not_null()
    )
    ret = f"ret_{horizon}"
    outcomes = past.select("event_id", pl.col(exc).alias(ret), pl.col(exit_).alias(exit_))
    base = ["event_id", KEY, "available_at", "trans_code"]
    pool = pl.concat(
        [
            past.select(*base[:3], pl.lit("P").alias("trans_code")),
            events.select(base),
        ]
    ).unique("event_id", keep="first")
    own = mature_profitability(pool, outcomes, horizon).rename(
        {"n_mature_observations": cols[0], "hist_mean_signed_return": cols[1]}
    )
    daily = (
        past.sort(exit_, "event_id")
        .group_by(pl.col(exit_).alias("_exit"), maintain_order=True)
        .agg(pl.col(exc).sum().alias("_sum"), pl.len().alias("_n"))
        .sort("_exit")
        .with_columns(pl.col("_sum").cum_sum(), pl.col("_n").cum_sum())
    )
    now = events.select("event_id", signal_date(pl.col("available_at")).alias("_today")).sort(
        "_today"
    )
    population = now.join_asof(
        daily, left_on="_today", right_on="_exit", strategy="backward", allow_exact_matches=False
    ).select("event_id", (pl.col("_sum") / pl.col("_n")).alias(cols[2]))
    return (
        events.join(own.select("event_id", cols[0], cols[1]), on="event_id", how="left")
        .join(population, on="event_id", how="left")
        .with_columns(pl.col(cols[0]).fill_null(0))
    )


def with_sale_windows(
    events: pl.DataFrame, windows: tuple[int, ...] = SALE_WINDOWS
) -> pl.DataFrame:
    """Add, per window, statistics of earlier or simultaneous qualifying sales at the issuer.

    A qualifying sale is an open-market sale that is not known to be scheduled, by an insider who
    is not a routine trader. Per window the columns are: `n_sellers` (distinct insiders), `value`
    (combined sale value), `min_change` (the most negative change in holdings, so the largest
    reduction) and `max_ratio` (largest sale size relative to the seller's own median earlier
    trade, huge for a seller's first sale in a year). Events that are not qualifying sales get
    nulls. A window only holds disclosures public when the event itself became public.
    """
    sale = (
        (pl.col("trans_code") == "S")
        & (pl.col("plan_status") != "scheduled")
        & (pl.col("trader_type") != "routine")
    )
    ratio = (
        pl.when(pl.col("n_sales_12m") == 0)
        .then(pl.lit(FIRST_SALE_RATIO))
        .otherwise(pl.col("total_value") / pl.col("hist_median_value"))
    )
    sales = (
        events.filter(sale)
        .select(
            "event_id",
            "issuer_cik",
            "available_at",
            KEY,
            pl.col("total_value").fill_null(0.0).alias("_value"),
            pl.col("pct_holdings_change").alias("_change"),
            ratio.alias("_ratio"),
        )
        .sort("issuer_cik", "available_at", "event_id")
    )
    if sales.height == 0:
        return events.with_columns(
            *[pl.lit(None, dtype=pl.Float64).alias(c) for c in sale_window_columns(windows)]
        )
    parts = []
    for w in windows:
        left, right = _window_pairs(sales, w)
        pairs = pl.DataFrame(
            {
                "event_id": sales["event_id"].gather(left),
                "_insider": sales[KEY].gather(right),
                "_value": sales["_value"].gather(right),
                "_change": sales["_change"].gather(right),
                "_ratio": sales["_ratio"].gather(right),
            }
        )
        parts.append(
            pairs.sort("event_id", "_insider", "_value", "_change", "_ratio")
            .group_by("event_id", maintain_order=True)
            .agg(
                pl.col("_insider").n_unique().cast(pl.Float64).alias(f"sx_n_sellers_{w}d"),
                pl.col("_value").sum().alias(f"sx_value_{w}d"),
                pl.col("_change").min().alias(f"sx_min_change_{w}d"),
                pl.col("_ratio").max().alias(f"sx_max_ratio_{w}d"),
            )
        )
    out = parts[0]
    for part in parts[1:]:
        out = out.join(part, on="event_id", how="left")
    return events.join(out, on="event_id", how="left")
