"""One-parameter-at-a-time sensitivity grid (spec section 11).

Baselines come from `configs/strategies.yaml`. Each run varies a single parameter across the
predefined grid, scores the resulting signal set (counts always; mean return when an event
return column is supplied), appends every attempt to the experiment registry — including
thin-sample and empty results — and applies Benjamini–Hochberg FDR across the family.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any

import numpy as np
import polars as pl

from insider_whales.config import REPO_ROOT, Settings, load_settings
from insider_whales.evaluation.fdr import two_sided_p_from_t
from insider_whales.evaluation.inference import clustered_mean
from insider_whales.evaluation.registry import (
    append_experiment,
    registry_with_fdr,
    write_registry_report,
)
from insider_whales.guards import require_split_open
from insider_whales.strategies.registry import build_strategy, kind_of

# Spec section 11 grid. One axis at a time from a baseline; never the full Cartesian product.
SENSITIVITY_GRID: dict[str, list[Any]] = {
    "min_value": [25_000, 100_000, 250_000, 500_000, 1_000_000],
    "min_ownership_increase": [0.01, 0.05, 0.10, 0.25],
    "min_independent_insiders": [2, 3, 4],
    "window_calendar_days": [7, 14, 30],
    "min_drawdown_from_252d_high": [0.10, 0.20, 0.30, 0.50],
    "holding_days": [5, 20, 60, 120],
}

# Which baseline strategies exercise which axes.
STRATEGY_AXES: dict[str, list[str]] = {
    "S0_naive_buying": ["min_value", "holding_days"],
    "S1_meaningful_buying": ["min_value", "min_ownership_increase", "holding_days"],
    "S2_cluster_buying": ["min_independent_insiders", "window_calendar_days", "holding_days"],
    "S4A_no_fundamental_filter": ["min_drawdown_from_252d_high", "min_value", "holding_days"],
    "S5_high_conviction": ["min_value", "min_ownership_increase", "holding_days"],
}

MIN_SIGNALS = 30  # below this, status=thin; still registered for FDR


def _baseline_params(strategy_id: str, settings: Settings) -> dict[str, Any]:
    import yaml

    raw = yaml.safe_load((REPO_ROOT / "configs" / "strategies.yaml").read_text())
    if strategy_id not in raw:
        raise ValueError(f"unknown strategy {strategy_id!r}")
    return dict(raw[strategy_id])


def _codes(series: pl.Series) -> np.ndarray:
    return series.rank("dense").to_numpy().astype(np.int64) - 1


def score_signals(
    signals: pl.DataFrame,
    events: pl.DataFrame | None = None,
    *,
    return_col: str = "ret_60",
) -> dict[str, Any]:
    """Counts always; clustered mean/t/p when event returns can be joined."""
    n = signals.height
    issuers = int(signals["issuer_cik"].n_unique()) if n and "issuer_cik" in signals.columns else 0
    out: dict[str, Any] = {"n": n, "issuers": issuers, "mean": None, "se": None, "t": None}
    if n == 0 or events is None or return_col not in events.columns:
        return out
    joined = signals.select("event_id", "issuer_cik").join(
        events.select("event_id", return_col, "entry_session"), on="event_id", how="inner"
    )
    joined = joined.filter(pl.col(return_col).is_not_null() & pl.col(return_col).is_finite())
    if joined.height == 0:
        return out
    month = joined["entry_session"].dt.year() * 12 + joined["entry_session"].dt.month()
    est = clustered_mean(
        joined[return_col].to_numpy(),
        _codes(joined["issuer_cik"]),
        _codes(month),
    )
    out.update({"mean": est.mean, "se": est.se, "t": est.t_stat, "n_returns": est.n})
    return out


def expand_grid(strategy_id: str, settings: Settings | None = None) -> list[dict[str, Any]]:
    """Baseline plus one-at-a-time variants for the axes assigned to this strategy."""
    settings = settings or load_settings()
    base = _baseline_params(strategy_id, settings)
    axes = STRATEGY_AXES.get(strategy_id, ["holding_days"])
    runs = [{"_varied": "baseline", "_value": "baseline", **base}]
    for axis in axes:
        if axis not in SENSITIVITY_GRID:
            continue
        for value in SENSITIVITY_GRID[axis]:
            if base.get(axis) == value:
                continue  # baseline already recorded
            params = deepcopy(base)
            params[axis] = value
            params["_varied"] = axis
            params["_value"] = value
            runs.append(params)
    return runs


GenerateFn = Callable[[dict[str, Any]], pl.DataFrame]


def run_sensitivity(
    settings: Settings,
    *,
    strategy_id: str = "S0_naive_buying",
    split: str = "development",
    allow_validation: bool = False,
    view: pl.DataFrame | None = None,
    events: pl.DataFrame | None = None,
    generate: GenerateFn | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run the OAT grid for one strategy, append to the registry, write FDR report."""
    require_split_open(split, allow_validation=allow_validation)
    runs = expand_grid(strategy_id, settings)
    rows: list[dict[str, Any]] = []

    if generate is None:
        from insider_whales.strategies.engine import generate_for_split, load_signal_view

        view = load_signal_view(settings) if view is None else view

        def generate(params: dict[str, Any]) -> pl.DataFrame:
            clean = {k: v for k, v in params.items() if not k.startswith("_")}
            strat = build_strategy(strategy_id, clean, settings)
            return generate_for_split(
                strat, view, settings, split, tiers=(1,), allow_validation=allow_validation
            )

    for params in runs:
        varied = params.get("_varied", "baseline")
        value = params.get("_value", "baseline")
        experiment_id = f"{strategy_id}:{varied}={value}:{split}"
        try:
            signals = generate(params)
            metrics = score_signals(signals, events)
            n = int(metrics["n"])
            if n == 0:
                status = "empty"
            elif n < MIN_SIGNALS:
                status = "thin"
            else:
                status = "ok"
            p_value = None
            if metrics.get("t") is not None and np.isfinite(metrics["t"]):
                p_value = two_sided_p_from_t(float(metrics["t"]))
            row = append_experiment(
                settings,
                experiment_id=experiment_id,
                strategy=strategy_id,
                split=split,
                params=params,
                metrics=metrics,
                status=status,
                p_value=p_value,
                notes=f"OAT sensitivity; kind={kind_of(strategy_id, params)}",
                family="sensitivity",
            )
            rows.append(row)
        except Exception as exc:
            # Failed experiments stay in the registry so FDR covers the whole family.
            row = append_experiment(
                settings,
                experiment_id=experiment_id,
                strategy=strategy_id,
                split=split,
                params=params,
                metrics={"n": 0, "error": str(exc)},
                status="failed",
                p_value=None,
                notes=str(exc),
                family="sensitivity",
            )
            rows.append(row)

    registry = registry_with_fdr(settings, alpha=alpha)
    doc = write_registry_report(settings, alpha=alpha)
    stability = _stability_table(registry, strategy_id)
    stab_path = settings.reports_dir / "experiments" / f"stability_{strategy_id}_{split}.csv"
    stab_path.parent.mkdir(parents=True, exist_ok=True)
    if stability.height:
        stability.write_csv(stab_path)
    md = REPO_ROOT / "docs" / "results" / f"sensitivity-{strategy_id}-{split}.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(_sensitivity_markdown(strategy_id, split, stability, registry, alpha))
    return {
        "runs": rows,
        "registry": registry,
        "stability": stability,
        "doc": md,
        "registry_doc": doc,
    }


def _stability_table(registry: pl.DataFrame, strategy_id: str) -> pl.DataFrame:
    if registry.height == 0:
        return registry
    return (
        registry.filter(pl.col("strategy") == strategy_id)
        .select(
            [
                c
                for c in (
                    "experiment_id",
                    "varied_param",
                    "varied_value",
                    "metric_n",
                    "metric_mean",
                    "p_value",
                    "fdr_q",
                    "reject_fdr",
                    "status",
                    "config_hash",
                )
                if c in registry.columns
            ]
        )
        .sort("varied_param", "varied_value")
    )


def _sensitivity_markdown(
    strategy_id: str,
    split: str,
    stability: pl.DataFrame,
    registry: pl.DataFrame,
    alpha: float,
) -> str:
    lines = [
        f"# Parameter sensitivity: {strategy_id} / {split}",
        "",
        "> **Exploratory, survivor-only.** One-parameter-at-a-time grid from the spec. "
        f"Benjamini–Hochberg FDR at α={alpha} over the whole experiment registry "
        "(including empty/thin/failed runs).",
        "",
        "Prefer broad regions of parameter stability over isolated peaks. Strategies below "
        f"{MIN_SIGNALS} signals are marked `thin` and kept in the family for FDR.",
        "",
    ]
    if stability.height == 0:
        lines.append("_No runs._")
    else:
        cols = stability.columns
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join("---" for _ in cols) + "|")
        for r in stability.iter_rows(named=True):
            cells = []
            for c in cols:
                v = r[c]
                cells.append(f"{v:.4g}" if isinstance(v, float) else str(v))
            lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Registry rows (all families): {registry.height}.",
        "",
    ]
    return "\n".join(lines)
