"""Placebo tests: random entry dates, random controls, scheduled vs discretionary.

A real disclosure-timing edge should shrink when entry dates are scrambled or when the
"treated" names are replaced by random same-sector stocks. Scheduled vs discretionary is
reported separately; before April 2023 most plan status is unknown, so the discretionary-only
cell is usually empty on development data.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import polars as pl

from insider_whales.evaluation.inference import clustered_mean


@dataclass(frozen=True)
class PlaceboResult:
    name: str
    n: int
    mean: float
    se: float
    t_stat: float
    detail: dict[str, Any]


def _codes(series: pl.Series) -> np.ndarray:
    return series.rank("dense").to_numpy().astype(np.int64) - 1


def mean_with_clusters(frame: pl.DataFrame, col: str) -> PlaceboResult:
    sub = frame.filter(pl.col(col).is_not_null() & pl.col(col).is_finite())
    if sub.height == 0:
        return PlaceboResult("empty", 0, float("nan"), float("nan"), float("nan"), {})
    issuer = _codes(sub["issuer_cik"]) if "issuer_cik" in sub.columns else np.arange(sub.height)
    month = (
        _codes(sub["entry_month"])
        if "entry_month" in sub.columns
        else _codes(sub["entry_session"].dt.year() * 12 + sub["entry_session"].dt.month())
    )
    est = clustered_mean(sub[col].to_numpy(), issuer, month)
    return PlaceboResult(
        name=col,
        n=est.n,
        mean=est.mean,
        se=est.se,
        t_stat=est.t_stat,
        detail={"ci": est.ci},
    )


def randomize_entry_dates(
    events: pl.DataFrame,
    *,
    window_days: int = 60,
    seed: int = 0,
    date_col: str = "entry_session",
) -> pl.DataFrame:
    """Shift each event's entry date by a uniform draw in ±window_days (deterministic seed).

    The return columns are cleared: callers must recompute forward returns at the new dates.
    Metadata (issuer, sector, plan_status) is kept so the same event can be re-measured.
    """
    rng = np.random.default_rng(seed)
    offsets = rng.integers(-window_days, window_days + 1, size=events.height)
    base = events[date_col].to_list()
    shifted = [d + timedelta(days=int(o)) for d, o in zip(base, offsets, strict=True)]
    # Snap weekends forward to Monday for a simple session stand-in; calendars refine later.
    snapped = []
    for d in shifted:
        while d.weekday() >= 5:
            d += timedelta(days=1)
        snapped.append(d)
    keep = [c for c in events.columns if not c.startswith("ret_") and c != date_col]
    return events.select(keep).with_columns(pl.Series(date_col, snapped))


def random_control_returns(
    events: pl.DataFrame,
    pool_returns: pl.DataFrame,
    *,
    k: int = 3,
    seed: int = 0,
    horizon_col: str = "ret_60",
) -> pl.DataFrame:
    """Assign each event the mean of `k` random same-sector pool returns (placebo controls).

    `pool_returns` needs `sector`, `ret` (or `horizon_col`), and optionally `symbol`. Selection
    never looks at the treated event's own return.
    """
    rng = np.random.default_rng(seed)
    by_sector = {
        key[0]: df for key, df in pool_returns.partition_by("sector", as_dict=True).items()
    }
    means: list[float | None] = []
    for row in events.iter_rows(named=True):
        sector = row.get("sector") or row.get("sector_etf")
        cand = by_sector.get(sector)
        if cand is None or cand.height == 0:
            means.append(None)
            continue
        ret_col = horizon_col if horizon_col in cand.columns else "ret"
        vals = cand[ret_col].drop_nulls().to_numpy()
        if len(vals) == 0:
            means.append(None)
            continue
        take = rng.choice(vals, size=min(k, len(vals)), replace=False)
        means.append(float(np.mean(take)))
    return events.with_columns(pl.Series("placebo_ctrl", means))


def scheduled_vs_discretionary(
    events: pl.DataFrame,
    *,
    return_col: str = "ret_60",
    plan_col: str = "plan_status",
) -> dict[str, PlaceboResult]:
    """Compare mean returns by plan-status bucket.

    Buckets: `scheduled`, `not_scheduled_reported` (discretionary), `unknown`, and the primary
    research set `not_known_scheduled` (discretionary or unknown).
    """
    out: dict[str, PlaceboResult] = {}
    mapping = {
        "scheduled": events.filter(pl.col(plan_col) == "scheduled"),
        "discretionary": events.filter(pl.col(plan_col) == "not_scheduled_reported"),
        "unknown": events.filter(pl.col(plan_col) == "unknown"),
        "not_known_scheduled": events.filter(pl.col(plan_col) != "scheduled"),
    }
    for name, frame in mapping.items():
        res = mean_with_clusters(frame, return_col)
        out[name] = PlaceboResult(
            name=name,
            n=res.n,
            mean=res.mean,
            se=res.se,
            t_stat=res.t_stat,
            detail=res.detail,
        )
    return out


def exposure_matched_benchmark(
    strategy_returns: pl.DataFrame,
    benchmark_returns: pl.DataFrame,
    *,
    invested_col: str = "invested",
    date_col: str = "date",
    strategy_col: str = "ret",
    bench_col: str = "ret",
) -> pl.DataFrame:
    """Benchmark that earns the index return only on days the strategy has market exposure.

    `strategy_returns` needs date, strategy return, and an `invested` weight in [0, 1]
    (average portfolio exposure that day). The matched series is `invested * bench_ret`.
    """
    return (
        strategy_returns.select(date_col, strategy_col, invested_col)
        .join(
            benchmark_returns.select(date_col, pl.col(bench_col).alias("_bench")),
            on=date_col,
            how="left",
        )
        .with_columns(
            (pl.col(invested_col) * pl.col("_bench")).alias("exposure_matched"),
            pl.col(strategy_col).alias("strategy"),
        )
        .select(date_col, "strategy", "exposure_matched", invested_col)
        .sort(date_col)
    )


def equal_weight_universe_returns(
    panel: pl.DataFrame,
    *,
    date_col: str = "date",
    ret_col: str = "ret",
) -> pl.DataFrame:
    """Daily equal-weighted mean return across names present that day (eligible universe)."""
    return (
        panel.group_by(date_col)
        .agg(pl.col(ret_col).mean().alias("ew_ret"), pl.len().alias("n_names"))
        .sort(date_col)
    )


def placebo_summary_table(results: dict[str, PlaceboResult]) -> pl.DataFrame:
    rows = [
        {
            "placebo": name,
            "n": r.n,
            "mean": r.mean,
            "se": r.se,
            "t": r.t_stat,
        }
        for name, r in results.items()
    ]
    return pl.DataFrame(rows)
