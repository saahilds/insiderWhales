"""Orchestrate benchmark comparisons, factor regressions and placebo tests for one strategy.

Works on synthetic inputs in tests. With the research data tree it reads development-period
signal returns / portfolio equity and Ken French factors from `data/raw/factors/` (downloadable
via `insider-whales fetch-factors`). Every written artefact is labelled exploratory /
survivor-only. Validation and final-test splits stay behind the usual guards.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from insider_whales.config import REPO_ROOT, Settings, load_regimes
from insider_whales.evaluation.factors import (
    download_factors,
    load_factors_from_dir,
    regress_factors,
    regress_factors_by_group,
    regression_to_row,
)
from insider_whales.evaluation.metrics import (
    daily_returns_from_equity,
    summarize_returns,
)
from insider_whales.evaluation.placebos import (
    equal_weight_universe_returns,
    exposure_matched_benchmark,
    mean_with_clusters,
    random_control_returns,
    randomize_entry_dates,
    scheduled_vs_discretionary,
)
from insider_whales.evaluation.regimes import OPTION_C_NOTE, annotate_regime
from insider_whales.guards import require_split_open


def factors_dir(settings: Settings) -> Path:
    return settings.data_dir / "raw" / "factors"


def fetch_factors(settings: Settings) -> pl.DataFrame:
    return download_factors(factors_dir(settings))


def run_robustness(
    settings: Settings,
    *,
    strategy: str = "S0_naive_buying",
    split: str = "development",
    allow_validation: bool = False,
    events: pl.DataFrame | None = None,
    equity: pl.DataFrame | None = None,
    factors: pl.DataFrame | None = None,
    bench_daily: pl.DataFrame | None = None,
    universe_daily: pl.DataFrame | None = None,
    seed: int | None = None,
    by_regime: bool = False,
) -> dict[str, Any]:
    """Build robustness tables from provided frames or from on-disk artefacts when present.

    When `by_regime` is true, also write FF5+Mom alpha / residual-IR tables sliced by
    `configs/regimes.yaml` session labels (Option C; exploratory / survivor-only).
    """
    require_split_open(split, allow_validation=allow_validation)
    seed = settings.seed if seed is None else seed
    out_dir = settings.data_dir / "processed" / "robustness" / split / strategy
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = settings.reports_dir / "robustness"
    rep.mkdir(parents=True, exist_ok=True)

    if factors is None:
        fdir = factors_dir(settings)
        factors = load_factors_from_dir(fdir) if (fdir / "ff5_daily.csv").exists() else None

    metric_rows: list[dict[str, Any]] = []
    factor_rows: list[dict[str, Any]] = []
    placebo_rows: list[dict[str, Any]] = []
    factor_by_regime = pl.DataFrame()
    return_panel: pl.DataFrame | None = None

    # --- portfolio equity curve metrics + exposure-matched SPY ----------------------------
    if equity is not None and equity.height >= 2:
        rets = daily_returns_from_equity(equity)
        bench = None
        invested = None
        if "invested" in equity.columns:
            invested = equity.sort("session")["invested"].to_numpy()[1:]
        if bench_daily is not None and "SPY" in bench_daily.columns:
            # Align SPY to equity sessions.
            joined = equity.sort("session").join(
                bench_daily.rename({"date": "session"}), on="session", how="left"
            )
            spy = joined["SPY"].to_numpy().astype(float)
            spy_rets = spy[1:] / spy[:-1] - 1.0
            bench = spy_rets
            if invested is not None:
                matched = exposure_matched_benchmark(
                    pl.DataFrame(
                        {
                            "date": equity.sort("session")["session"].to_list()[1:],
                            "ret": rets,
                            "invested": invested,
                        }
                    ),
                    pl.DataFrame(
                        {
                            "date": equity.sort("session")["session"].to_list()[1:],
                            "ret": spy_rets,
                        }
                    ),
                )
                matched.write_parquet(out_dir / "exposure_matched.parquet")
                metric_rows.append(
                    summarize_returns(
                        matched["exposure_matched"].to_numpy(),
                        label="exposure_matched_SPY",
                    )
                )
        metric_rows.append(summarize_returns(rets, benchmark=bench, label=strategy))
        return_panel = pl.DataFrame(
            {
                "date": equity.sort("session")["session"].to_list()[1:],
                "ret": rets,
            }
        )
        if factors is not None:
            try:
                reg = regress_factors(return_panel, factors)
                factor_rows.append(regression_to_row(reg, strategy))
            except ValueError:
                pass

    if universe_daily is not None and universe_daily.height:
        ew = equal_weight_universe_returns(universe_daily)
        ew.write_parquet(out_dir / "equal_weight_universe.parquet")
        metric_rows.append(
            summarize_returns(ew["ew_ret"].to_numpy(), label="equal_weight_universe")
        )

    # --- event-level placebos -------------------------------------------------------------
    if events is not None and events.height:
        actual = mean_with_clusters(events, "ret_60")
        placebo_rows.append(
            {
                "placebo": "actual",
                "n": actual.n,
                "mean": actual.mean,
                "se": actual.se,
                "t": actual.t_stat,
            }
        )
        # Random-date placebo: compare the distribution of the *original* returns after a
        # scramble of labels would require recomputed returns; here we scramble the return
        # column against events as a lower-bound null (permutation of outcomes).
        rng = np.random.default_rng(seed)
        shuffled = events.with_columns(
            pl.Series("ret_60", rng.permutation(events["ret_60"].to_numpy()))
        )
        perm = mean_with_clusters(shuffled, "ret_60")
        placebo_rows.append(
            {
                "placebo": "permuted_returns",
                "n": perm.n,
                "mean": perm.mean,
                "se": perm.se,
                "t": perm.t_stat,
            }
        )
        # Entry-date scramble metadata (for callers that recompute returns).
        scrambled = randomize_entry_dates(events, seed=seed)
        scrambled.write_parquet(out_dir / "random_entry_dates.parquet")

        if "sector_etf" in events.columns or "sector" in events.columns:
            sector_col = "sector_etf" if "sector_etf" in events.columns else "sector"
            pool = events.select(
                pl.col(sector_col).alias("sector"), pl.col("ret_60").alias("ret")
            ).drop_nulls()
            with_ctrl = random_control_returns(
                events.rename({sector_col: "sector"}) if sector_col != "sector" else events,
                pool,
                seed=seed,
                horizon_col="ret",
            )
            # Excess over random controls.
            excess = with_ctrl.with_columns(
                (pl.col("ret_60") - pl.col("placebo_ctrl")).alias("excess_placebo")
            )
            rnd = mean_with_clusters(excess, "excess_placebo")
            placebo_rows.append(
                {
                    "placebo": "vs_random_sector_controls",
                    "n": rnd.n,
                    "mean": rnd.mean,
                    "se": rnd.se,
                    "t": rnd.t_stat,
                }
            )

        if "plan_status" in events.columns:
            buckets = scheduled_vs_discretionary(events)
            for name, res in buckets.items():
                placebo_rows.append(
                    {
                        "placebo": f"plan_{name}",
                        "n": res.n,
                        "mean": res.mean,
                        "se": res.se,
                        "t": res.t_stat,
                    }
                )

    if by_regime and factors is not None and return_panel is not None and return_panel.height:
        windows = load_regimes()
        labelled = annotate_regime(return_panel, date_col="date")
        factor_by_regime = regress_factors_by_group(
            labelled,
            factors,
            group_col="regime",
            group_order=tuple(windows.keys()),
        )

    metrics = pl.DataFrame(metric_rows) if metric_rows else pl.DataFrame()
    factor_table = pl.DataFrame(factor_rows) if factor_rows else pl.DataFrame()
    placebos = pl.DataFrame(placebo_rows) if placebo_rows else pl.DataFrame()

    if metrics.height:
        metrics.write_parquet(out_dir / "metrics.parquet")
        metrics.write_csv(rep / f"metrics_{strategy}_{split}.csv")
    if factor_table.height:
        factor_table.write_parquet(out_dir / "factor_regression.parquet")
        factor_table.write_csv(rep / f"factors_{strategy}_{split}.csv")
    if placebos.height:
        placebos.write_parquet(out_dir / "placebos.parquet")
        placebos.write_csv(rep / f"placebos_{strategy}_{split}.csv")
    if factor_by_regime.height:
        factor_by_regime.write_parquet(out_dir / "factor_regression_by_regime.parquet")
        factor_by_regime.write_csv(rep / f"factors_{strategy}_{split}_by_regime.csv")

    doc = REPO_ROOT / "docs" / "results" / f"robustness-{strategy}-{split}.md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(
        _markdown(
            strategy,
            split,
            metrics,
            factor_table,
            placebos,
            factors_by_regime=factor_by_regime if by_regime else None,
        )
    )
    return {
        "metrics": metrics,
        "factors": factor_table,
        "factors_by_regime": factor_by_regime,
        "placebos": placebos,
        "doc": doc,
        "out_dir": out_dir,
    }


def _table(frame: pl.DataFrame) -> str:
    if frame.height == 0:
        return "_empty_"
    cols = frame.columns
    header = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    rows = []
    for r in frame.iter_rows(named=True):
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append(f"{v:.4g}")
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def _regime_factor_section(factors_by_regime: pl.DataFrame) -> list[str]:
    """Compact alpha / residual-IR markdown for stratified regime cells."""
    lines = [
        "## Factor regression by regime (FF5 + Mom)",
        "",
        OPTION_C_NOTE,
        "",
        "Residual IR is annualized alpha over residual volatility after FF5+Mom "
        "(appraisal ratio). Thin cells (too few overlapping factor days, e.g. "
        "`covid_crash`) stay **INCONCLUSIVE** / empty — no new virgin OOS claim.",
        "",
        "| Regime | n | Alpha (ann) | Alpha t | Residual IR | R² | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    if factors_by_regime.height == 0:
        lines.append("| — | 0 | — | — | — | — | empty |")
        lines.append("")
        return lines
    for r in factors_by_regime.iter_rows(named=True):
        regime = r.get("regime")
        label = f"`{regime}`" if regime not in (None, "(unlabelled)") else "(unlabelled)"
        if regime is None:
            label = "(unlabelled)"
        n = int(r["n"] or 0)
        status = r.get("status") or "empty"
        if status in ("empty", "INCONCLUSIVE") and r.get("alpha_ann") is None:
            lines.append(f"| {label} | {n} | — | — | — | — | {status} |")
            continue

        def _fmt(v: Any) -> str:
            return f"{v:.4g}" if isinstance(v, float) and v == v else "—"

        lines.append(
            f"| {label} | {n} | {_fmt(r.get('alpha_ann'))} | {_fmt(r.get('alpha_t'))} | "
            f"{_fmt(r.get('residual_ir'))} | {_fmt(r.get('r_squared'))} | {status} |"
        )
    lines.append("")
    return lines


def _markdown(
    strategy: str,
    split: str,
    metrics: pl.DataFrame,
    factors: pl.DataFrame,
    placebos: pl.DataFrame,
    *,
    factors_by_regime: pl.DataFrame | None = None,
) -> str:
    lines = [
        f"# Robustness: {strategy} / {split}",
        "",
        "> **Exploratory, survivor-only.** Free prices; Ken French factors when cached. "
        "Not valid for profitability conclusions.",
        "",
        "## Portfolio metrics",
        "",
        _table(metrics) if metrics.height else "_No equity curve supplied._",
        "",
        "## Factor regression (FF5 + Mom)",
        "",
        _table(factors)
        if factors.height
        else "_No overlapping factor panel (run `fetch-factors` or pass factors)._",
        "",
    ]
    if factors_by_regime is not None:
        if factors_by_regime.height:
            lines.extend(_regime_factor_section(factors_by_regime))
        else:
            lines.extend(
                [
                    "## Factor regression by regime (FF5 + Mom)",
                    "",
                    OPTION_C_NOTE,
                    "",
                    "_No overlapping factor panel for regime slice "
                    "(run `fetch-factors` or pass factors)._",
                    "",
                ]
            )
    lines.extend(
        [
            "## Placebos",
            "",
            _table(placebos) if placebos.height else "_No event-level returns supplied._",
            "",
            "Placebo notes: `permuted_returns` scrambles outcomes across events (null of no "
            "cross-sectional structure); `vs_random_sector_controls` subtracts random same-sector "
            "means; `plan_*` buckets are by Form 4 plan status (discretionary-only is thin before "
            "April 2023). `random_entry_dates.parquet` holds scrambled entry dates for recomputing "
            "forward returns on a machine with prices.",
            "",
        ]
    )
    return "\n".join(lines)
