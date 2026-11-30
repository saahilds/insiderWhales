"""Buying strategies S0 to S3 (naive, meaningful, cluster and opportunistic purchases)."""

from __future__ import annotations

from datetime import timedelta
from typing import ClassVar

import polars as pl

from insider_whales.strategies.base import Strategy, cooldown, explain, plan_status_filter


def _purchase() -> pl.Expr:
    return pl.col("trans_code") == "P"


def _officer_or_director() -> pl.Expr:
    return pl.col("is_officer").fill_null(False) | pl.col("is_director").fill_null(False)


def _meaningful_ownership(min_increase: float, allow_new_position: bool) -> pl.Expr:
    """Holdings rose by at least `min_increase`, or (optionally) a new position was opened.
    `pct_holdings_change` is null when the prior holdings cannot be rebuilt reliably, and a null
    never qualifies."""
    increase = (pl.col("pct_holdings_change") >= min_increase).fill_null(False)
    if allow_new_position:
        return increase | pl.col("is_new_position").fill_null(False)
    return increase


class NaiveBuying(Strategy):
    """S0: any eligible open-market purchase of at least `min_value`."""

    kind: ClassVar[str] = "S0"

    def select(self, view: pl.DataFrame) -> pl.DataFrame:
        min_value = float(self.params.get("min_value", 25_000))
        picked = view.filter(_purchase() & (pl.col("total_value") >= min_value))
        return picked.with_columns(
            pl.col("total_value").alias("score"),
            explain(
                ("value", pl.col("total_value")),
                ("role", pl.col("role_norm")),
                ("plan_status", pl.col("plan_status")),
            ).alias("explanation"),
        )


class MeaningfulBuying(Strategy):
    """S1: purchase of at least `min_value` by an officer or director that raised holdings by
    at least `min_ownership_increase` (or opened a position), not a routine trader, and not
    known to be scheduled."""

    kind: ClassVar[str] = "S1"
    required_columns = (*Strategy.required_columns, "trader_type")

    def select(self, view: pl.DataFrame) -> pl.DataFrame:
        p = self.params
        keep = (
            _purchase()
            & (pl.col("total_value") >= float(p.get("min_value", 100_000)))
            & _meaningful_ownership(
                float(p.get("min_ownership_increase", 0.05)),
                bool(p.get("allow_new_position", True)),
            )
            & plan_status_filter(p.get("plan_status", "not_known_scheduled"))
            & (pl.col("trader_type") != "routine")
        )
        if p.get("require_officer_or_director", True):
            keep = keep & _officer_or_director()
        picked = view.filter(keep)
        return picked.with_columns(
            pl.col("total_value").alias("score"),
            explain(
                ("value", pl.col("total_value")),
                ("role", pl.col("role_norm")),
                ("pct_holdings_change", pl.col("pct_holdings_change")),
                ("new_position", pl.col("is_new_position")),
                ("trader_type", pl.col("trader_type")),
                ("plan_status", pl.col("plan_status")),
            ).alias("explanation"),
        )


class ClusterBuying(Strategy):
    """S2: at least `min_independent_insiders` purchasing insiders within `window_calendar_days`,
    combined value of at least `min_combined_value`, and at least one officer or director among
    them. The cluster counts only disclosures public when the triggering filing became
    available, so the signal fires at the disclosure that completes it, and only once per
    issuer within the window."""

    kind: ClassVar[str] = "S2"

    @property
    def window(self) -> int:
        return int(self.params.get("window_calendar_days", 14))

    def required(self) -> tuple[str, ...]:
        w = self.window
        return (
            *Strategy.required_columns,
            f"n_buyers_{w}d",
            f"buy_value_{w}d",
            f"n_buying_officers_{w}d",
            f"n_buying_directors_{w}d",
        )

    def select(self, view: pl.DataFrame) -> pl.DataFrame:
        p, w = self.params, self.window
        n, value = pl.col(f"n_buyers_{w}d"), pl.col(f"buy_value_{w}d")
        executives = pl.col(f"n_buying_officers_{w}d") + pl.col(f"n_buying_directors_{w}d")
        keep = (
            _purchase()
            & (n >= int(p.get("min_independent_insiders", 2)))
            & (value >= float(p.get("min_combined_value", 250_000)))
            & plan_status_filter(p.get("plan_status", "any"))
        )
        if p.get("require_officer_or_director", True):
            keep = keep & (executives >= 1)
        picked = cooldown(view.filter(keep), w)
        return picked.with_columns(
            value.alias("score"),
            n.alias("n_events"),
            explain(
                ("window_days", pl.lit(w)),
                ("n_insiders", n),
                ("combined_value", value),
                ("n_officers", pl.col(f"n_buying_officers_{w}d")),
                ("n_directors", pl.col(f"n_buying_directors_{w}d")),
                ("trigger_role", pl.col("role_norm")),
            ).alias("explanation"),
        )


class OpportunisticBuying(Strategy):
    """S3: purchase of at least `min_value`, not known to be scheduled, by an insider who is not
    routine, with enough history to judge and either no purchase in the previous
    `lookback_months` or a size far above their usual one.

    `rule: no_recent_purchase` (primary) uses the history rule; `rule: classifier` instead
    requires the formal calendar-pattern classifier to say `opportunistic`, tested independently.
    Enough history means the data had been collecting for at least `lookback_months` before the
    disclosure: earlier, a missing prior purchase says nothing.
    """

    kind: ClassVar[str] = "S3"
    required_columns = (
        *Strategy.required_columns,
        "trader_type",
        "n_purchases_12m",
        "hist_median_value",
    )

    def __init__(self, strategy_id: str, params: dict, history_start=None):
        super().__init__(strategy_id, params)
        self.history_start = history_start

    def select(self, view: pl.DataFrame) -> pl.DataFrame:
        p = self.params
        months = int(p.get("lookback_months", 12))
        multiple = float(p.get("unusual_size_multiple", 3.0))
        rule = p.get("rule", "no_recent_purchase")
        base = (
            _purchase()
            & (pl.col("total_value") >= float(p.get("min_value", 100_000)))
            & plan_status_filter(p.get("plan_status", "not_known_scheduled"))
            & (pl.col("trader_type") != "routine")
        )
        if rule == "classifier":
            base = base & (pl.col("trader_type") == "opportunistic")
        elif rule == "no_recent_purchase":
            start = self.history_start
            if start is None:
                start = view["available_at"].min()
            sufficient = pl.col("available_at") >= (start + timedelta(days=30 * months))
            unusual = pl.col("total_value") >= multiple * pl.col("hist_median_value")
            fresh = (pl.col("n_purchases_12m") == 0) | unusual.fill_null(False)
            base = base & sufficient & fresh
        else:
            raise ValueError(f"unknown S3 rule {rule!r}")
        picked = view.filter(base)
        return picked.with_columns(
            pl.col("total_value").alias("score"),
            explain(
                ("value", pl.col("total_value")),
                ("purchases_12m", pl.col("n_purchases_12m")),
                ("median_prior_value", pl.col("hist_median_value")),
                ("trader_type", pl.col("trader_type")),
                ("rule", pl.lit(rule)),
            ).alias("explanation"),
        )
