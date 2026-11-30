"""Strategy interface: configured rules turn point-in-time event features into signals.

A strategy never reads prices or outcomes. It sees one row per insider event with the features
that were public when the disclosure became available, and returns timestamped, explainable
signals. `decision_ts` is the `available_at` of the event that completed the signal (for a
cluster, the disclosure that made it a cluster), so a signal can never precede the information
it uses. Restricting the view to `available_at <= t` gives exactly the signals with
`decision_ts <= t` (`generate(view, as_of=t)`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, ClassVar

import polars as pl

SIGNAL_SCHEMA: dict[str, Any] = {
    "signal_id": pl.String,
    "strategy": pl.String,
    "side": pl.String,
    "event_id": pl.String,
    "issuer_cik": pl.String,
    "security_id": pl.String,
    "symbol": pl.String,
    "decision_ts": pl.Datetime("us", "UTC"),
    "entry_session": pl.Date,
    "holding_days": pl.Int64,
    "score": pl.Float64,
    "n_events": pl.Int64,
    "explanation": pl.String,
}

# Columns every strategy may read from the event view.
VIEW_COLUMNS = (
    "event_id",
    "issuer_cik",
    "security_id",
    "symbol",
    "trans_code",
    "available_at",
    "entry_session",
    "total_value",
    "plan_status",
    "is_officer",
    "is_director",
    "role_norm",
    "pct_holdings_change",
    "is_new_position",
)


def empty_signals() -> pl.DataFrame:
    return pl.DataFrame(schema=SIGNAL_SCHEMA)


def explain(*pairs: tuple[str, pl.Expr]) -> pl.Expr:
    """A JSON string of named values, one per row, with a stable key order."""
    ordered = sorted(pairs, key=lambda kv: kv[0])
    return pl.struct([e.alias(k) for k, e in ordered]).struct.json_encode()


def plan_status_filter(rule: str) -> pl.Expr:
    """`not_known_scheduled`: discretionary or unknown; `discretionary_only`: explicitly
    unscheduled (reported from April 2023); `any`: no filter."""
    status = pl.col("plan_status")
    if rule == "not_known_scheduled":
        return status != "scheduled"
    if rule == "discretionary_only":
        return status == "not_scheduled_reported"
    if rule == "any":
        return pl.lit(True)
    raise ValueError(f"unknown plan_status rule {rule!r}")


class Strategy(ABC):
    """A configured set of rules. Subclasses implement `select`."""

    kind: ClassVar[str]
    side: ClassVar[str] = "long"
    required_columns: ClassVar[tuple[str, ...]] = VIEW_COLUMNS

    def __init__(self, strategy_id: str, params: dict[str, Any]):
        self.strategy_id = strategy_id
        self.params = dict(params)
        self.holding_days = int(self.params.get("holding_days", 60))

    def required(self) -> tuple[str, ...]:
        return self.required_columns

    @abstractmethod
    def select(self, view: pl.DataFrame) -> pl.DataFrame:
        """Rows of `view` that trigger a signal, with `score` and `explanation` columns added."""

    def generate(self, view: pl.DataFrame, as_of: datetime | None = None) -> pl.DataFrame:
        """Signals for every qualifying event in `view`, optionally as known at `as_of`."""
        missing = [c for c in self.required() if c not in view.columns]
        if missing:
            raise ValueError(f"{self.strategy_id} needs view columns {missing}")
        if as_of is not None:
            view = view.filter(pl.col("available_at") <= as_of)
        view = view.sort("issuer_cik", "available_at", "event_id")
        picked = self.select(view)
        if picked.height == 0:
            return empty_signals()
        return (
            picked.with_columns(
                pl.format("{}:{}", pl.lit(self.strategy_id), pl.col("event_id")).alias("signal_id"),
                pl.lit(self.strategy_id).alias("strategy"),
                pl.lit(self.side).alias("side"),
                pl.col("available_at").alias("decision_ts"),
                pl.lit(self.holding_days, dtype=pl.Int64).alias("holding_days"),
                pl.col("n_events").cast(pl.Int64)
                if "n_events" in picked.columns
                else pl.lit(1, dtype=pl.Int64).alias("n_events"),
            )
            .select(*SIGNAL_SCHEMA)
            .sort("decision_ts", "signal_id")
        )

    def describe(self) -> dict[str, Any]:
        return {"strategy": self.strategy_id, "kind": self.kind, "params": self.params}


def cooldown(picked: pl.DataFrame, days: int) -> pl.DataFrame:
    """Keep the first signal per issuer and drop later ones within `days` calendar days of the
    last kept signal (a cluster should fire once, not at every later disclosure). Causal: it
    depends only on earlier signals."""
    if picked.height == 0:
        return picked
    ordered = picked.sort("issuer_cik", "available_at", "event_id")
    issuers = ordered["issuer_cik"].to_list()
    times = ordered["available_at"].to_list()
    keep: list[bool] = []
    last_issuer, last_kept = None, None
    for issuer, t in zip(issuers, times, strict=True):
        if issuer != last_issuer:
            last_issuer, last_kept = issuer, None
        if last_kept is None or (t - last_kept).total_seconds() > days * 86400:
            keep.append(True)
            last_kept = t
        else:
            keep.append(False)
    return ordered.filter(pl.Series(keep))
