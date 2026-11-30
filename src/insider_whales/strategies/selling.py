"""Selling strategies S7 and its naive baseline.

A selling signal is not a trade by itself: the simulator reads it in four independent ways
(avoid new longs, exit simulated longs, reduce exposure, short). Short selling is exploratory
and never reported as a profitable strategy from hypothetical negative returns alone.
"""

from __future__ import annotations

from typing import ClassVar

import polars as pl

from insider_whales.strategies.base import Strategy, cooldown, explain, plan_status_filter
from insider_whales.strategies.context import FIRST_SALE_RATIO


class UnusualSelling(Strategy):
    """S7: at least `min_independent_insiders` non-routine insiders sell within
    `window_calendar_days`, combined value at least `min_combined_value`, at least one reduces
    their holdings by `min_holdings_reduction` or more, and at least one sale is unusual (a first
    sale in a year or at least `unusual_size_multiple` times the seller's median earlier trade).
    Sales known to be scheduled and routine sellers are left out of the cluster entirely. Fires
    once per issuer per window, at the disclosure that completes the cluster."""

    kind: ClassVar[str] = "S7"
    side: ClassVar[str] = "sell"

    @property
    def window(self) -> int:
        return int(self.params.get("window_calendar_days", 14))

    def required(self) -> tuple[str, ...]:
        w = self.window
        return (
            *Strategy.required_columns,
            "trader_type",
            f"sx_n_sellers_{w}d",
            f"sx_value_{w}d",
            f"sx_min_change_{w}d",
            f"sx_max_ratio_{w}d",
        )

    def select(self, view: pl.DataFrame) -> pl.DataFrame:
        p, w = self.params, self.window
        n, value = pl.col(f"sx_n_sellers_{w}d"), pl.col(f"sx_value_{w}d")
        change, ratio = pl.col(f"sx_min_change_{w}d"), pl.col(f"sx_max_ratio_{w}d")
        keep = (
            (pl.col("trans_code") == "S")
            & (n >= int(p.get("min_independent_insiders", 2)))
            & (value >= float(p.get("min_combined_value", 500_000)))
            & (change <= -float(p.get("min_holdings_reduction", 0.10))).fill_null(False)
            & (ratio >= float(p.get("unusual_size_multiple", 3.0))).fill_null(False)
        )
        picked = cooldown(view.filter(keep), w)
        return picked.with_columns(
            value.alias("score"),
            n.cast(pl.Int64).alias("n_events"),
            explain(
                ("window_days", pl.lit(w)),
                ("n_insiders", n),
                ("combined_value", value),
                ("largest_holdings_reduction", change),
                (
                    "largest_size_ratio",
                    pl.when(ratio >= FIRST_SALE_RATIO).then(None).otherwise(ratio),
                ),
                ("trigger_role", pl.col("role_norm")),
            ).alias("explanation"),
        )


class NaiveSelling(Strategy):
    """S7N: any open-market sale of at least `min_value`, the comparison baseline for S7."""

    kind: ClassVar[str] = "S7N"
    side: ClassVar[str] = "sell"

    def select(self, view: pl.DataFrame) -> pl.DataFrame:
        p = self.params
        keep = (
            (pl.col("trans_code") == "S")
            & (pl.col("total_value") >= float(p.get("min_value", 25_000)))
            & plan_status_filter(p.get("plan_status", "any"))
        )
        picked = view.filter(keep)
        return picked.with_columns(
            pl.col("total_value").alias("score"),
            explain(
                ("value", pl.col("total_value")),
                ("role", pl.col("role_norm")),
                ("plan_status", pl.col("plan_status")),
            ).alias("explanation"),
        )
