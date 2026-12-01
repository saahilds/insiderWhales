"""S8: combined insider signal — interpretable weighted ranking of validated features.

Weights are fitted on the development split only (`evaluation.s8_fit`) and frozen into
`configs/s8_weights.yaml`. This module never refits: it applies the stored means, scales and
coefficients to point-in-time features. Machine learning is deliberately avoided.
"""

from __future__ import annotations

from typing import Any, ClassVar

import polars as pl

from insider_whales.strategies.base import Strategy, explain, plan_status_filter

# Named transforms used both at fit time and at score time (order is the weight vector order).
FEATURE_NAMES: tuple[str, ...] = (
    "log_value",
    "ownership",
    "cluster_size",
    "unusualness",
    "executive",
    "drawdown",
    "prior_perf",
    "fcf_health",
    "conflict_sales",
)


def _purchase() -> pl.Expr:
    return pl.col("trans_code") == "P"


def _officer_or_director() -> pl.Expr:
    return pl.col("is_officer").fill_null(False) | pl.col("is_director").fill_null(False)


def feature_frame(view: pl.DataFrame) -> pl.DataFrame:
    """Compute the nine interpretable features for every row of `view`."""
    median = pl.col("hist_median_value")
    unusual = (
        pl.when(median.is_not_null() & (median > 0))
        .then((pl.col("total_value") / median).log1p())
        .otherwise(0.0)
    )
    ownership = pl.col("pct_holdings_change").clip(0.0, 2.0).fill_null(0.0) + pl.col(
        "is_new_position"
    ).fill_null(False).cast(pl.Float64)
    return view.with_columns(
        pl.col("total_value").log1p().alias("log_value"),
        ownership.alias("ownership"),
        pl.col("n_buyers_14d").fill_null(1).cast(pl.Float64).alias("cluster_size"),
        unusual.alias("unusualness"),
        pl.col("role_norm")
        .is_in(["CEO", "CFO"])
        .fill_null(False)
        .cast(pl.Float64)
        .alias("executive"),
        (-pl.col("mkt_drawdown_252")).clip(0.0, 1.0).fill_null(0.0).alias("drawdown"),
        pl.col("hist_mean_signed_return").clip(-0.5, 0.5).fill_null(0.0).alias("prior_perf"),
        (pl.col("free_cash_flow") > 0).fill_null(False).cast(pl.Float64).alias("fcf_health"),
        pl.col("sell_value_14d").fill_null(0.0).log1p().alias("conflict_sales"),
    )


def score_expr(
    means: dict[str, float],
    scales: dict[str, float],
    weights: dict[str, float],
    intercept: float,
) -> pl.Expr:
    """Linear score: intercept + Σ w_i * (x_i − mean_i) / scale_i."""
    score: pl.Expr = pl.lit(float(intercept))
    for name in FEATURE_NAMES:
        scale = float(scales.get(name) or 1.0)
        if scale <= 0:
            scale = 1.0
        z = (pl.col(name) - float(means.get(name, 0.0))) / scale
        score = score + z * float(weights.get(name, 0.0))
    return score


class CombinedBuying(Strategy):
    """S8: gate on meaningful discretionary purchases, rank by a development-fitted score.

    Default gate mirrors the common S1 filters (value, ownership or new position, officer or
    director, not known scheduled, not routine). Rows with `score >= min_score` become signals.
    `min_score` defaults to 0 (predicted non-negative development excess after the fit).
    """

    kind: ClassVar[str] = "S8"
    required_columns = (
        *Strategy.required_columns,
        "trader_type",
        "hist_median_value",
        "hist_mean_signed_return",
        "n_buyers_14d",
        "sell_value_14d",
        "mkt_drawdown_252",
        "free_cash_flow",
    )

    def select(self, view: pl.DataFrame) -> pl.DataFrame:
        p = self.params
        means = dict(p.get("means") or {})
        scales = dict(p.get("scales") or {})
        weights = dict(p.get("weights") or {})
        intercept = float(p.get("intercept", 0.0))
        if not weights:
            raise ValueError(
                f"{self.strategy_id} needs fitted weights (run `insider-whales fit-s8` "
                "or pass means/scales/weights in params)"
            )
        keep = (
            _purchase()
            & (pl.col("total_value") >= float(p.get("min_value", 100_000)))
            & plan_status_filter(p.get("plan_status", "not_known_scheduled"))
            & (pl.col("trader_type") != "routine")
        )
        if p.get("require_officer_or_director", True):
            keep = keep & _officer_or_director()
        if p.get("require_ownership", True):
            min_own = float(p.get("min_ownership_increase", 0.05))
            own = (pl.col("pct_holdings_change") >= min_own).fill_null(False)
            if p.get("allow_new_position", True):
                own = own | pl.col("is_new_position").fill_null(False)
            keep = keep & own

        gated = feature_frame(view.filter(keep))
        if gated.height == 0:
            return gated
        scored = gated.with_columns(
            score_expr(means, scales, weights, intercept).alias("score"),
        )
        min_score = float(p.get("min_score", 0.0))
        picked = scored.filter(pl.col("score") >= min_score)
        return picked.with_columns(
            explain(
                ("score", pl.col("score")),
                ("value", pl.col("total_value")),
                ("cluster_size", pl.col("cluster_size")),
                ("unusualness", pl.col("unusualness")),
                ("executive", pl.col("executive")),
                ("drawdown", pl.col("drawdown")),
                ("prior_perf", pl.col("prior_perf")),
                ("fcf_health", pl.col("fcf_health")),
                ("conflict_sales", pl.col("conflict_sales")),
                ("role", pl.col("role_norm")),
            ).alias("explanation"),
        )


def default_weight_params() -> dict[str, Any]:
    """Empty shell; `registry` merges `configs/s8_weights.yaml` when present."""
    return {
        "min_value": 100_000,
        "min_ownership_increase": 0.05,
        "allow_new_position": True,
        "require_officer_or_director": True,
        "require_ownership": True,
        "plan_status": "not_known_scheduled",
        "holding_days": 60,
        "min_score": 0.0,
    }
