"""Command-line interface: `uv run insider-whales <command>`."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Annotated

import typer

from insider_whales import __version__
from insider_whales.config import REPO_ROOT, load_settings

app = typer.Typer(
    name="insider-whales",
    help="Insider-trading research pipeline (research only; no live trading).",
    no_args_is_help=True,
    add_completion=False,
)

ConfigOpt = Annotated[
    Path | None, typer.Option("--config", "-c", help="Path to a base YAML config.")
]


QuarterOpt = Annotated[
    list[str] | None, typer.Option("--quarter", "-q", help="Quarter such as 2019q1 (repeatable).")
]
StartOpt = Annotated[str | None, typer.Option(help="First quarter, e.g. 2012q1.")]
EndOpt = Annotated[str | None, typer.Option(help="Last quarter, e.g. 2022q4.")]


@app.callback()
def _main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _not_yet(command: str, milestone: str) -> None:
    typer.secho(f"`{command}` is not implemented yet (planned for {milestone}).", fg="yellow")
    raise typer.Exit(code=2)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command("show-config")
def show_config(config: ConfigOpt = None) -> None:
    """Print the resolved configuration and its hash."""
    settings = load_settings(config)
    typer.echo(settings.model_dump_json(indent=2))
    typer.echo(f"config_hash: {settings.config_hash()}")


@app.command("download-sec")
def download_sec(
    quarter: QuarterOpt = None,
    start: StartOpt = None,
    end: EndOpt = None,
    config: ConfigOpt = None,
) -> None:
    """Download SEC quarterly insider data sets (cached; unchanged files are skipped)."""
    from insider_whales.ingestion.sec import download_quarters

    if not (quarter or start or end):
        raise typer.BadParameter("give --quarter, or --start/--end")
    settings = load_settings(config)
    results = asyncio.run(download_quarters(settings, quarter, start, end))
    failed = 0
    for r in results:
        typer.echo(f"{r['quarter']}: {r['status']} {r.get('path') or r.get('error', '')}")
        failed += r["status"] == "failed"
    if failed:
        raise typer.Exit(code=1)


@app.command("inspect-sec")
def inspect_sec(
    quarter: QuarterOpt = None,
    write_docs: Annotated[bool, typer.Option(help="Write docs/data/sec-schema.md")] = False,
    config: ConfigOpt = None,
) -> None:
    """Record table schemas of downloaded quarters and report changes across quarters."""
    from insider_whales.ingestion.sec import (
        SchemaRegistry,
        SecDataSets,
        inspect_archive,
        render_schema_markdown,
        schema_changes,
    )

    settings = load_settings(config)
    ds = SecDataSets(settings, client=None)  # type: ignore[arg-type]
    registry = SchemaRegistry(settings.data_dir / "manifests" / "sec_schemas.json")
    wanted = quarter or sorted({r["quarter"] for r in ds.manifest.records()})
    for q in wanted:
        rec = ds.current(q)
        if rec is None:
            typer.secho(f"{q}: not downloaded", fg="red")
            continue
        schema = inspect_archive(Path(rec["path"]))
        registry.record(q, rec["sha256"], schema)
        rows = {t: v["rows"] for t, v in schema["tables"].items()}
        typer.echo(f"{q}: {rows} missing={schema['missing_tables']}")
    data = registry.load()
    for ch in schema_changes(data):
        typer.echo(f"schema change {ch}")
    if write_docs:
        out = REPO_ROOT / "docs" / "data" / "sec-schema.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_schema_markdown(data))
        typer.echo(f"wrote {out}")


@app.command()
def normalize(
    quarter: QuarterOpt = None,
    stop_after: Annotated[
        int | None, typer.Option(help="Stop after N newly built quarters (resume demo)")
    ] = None,
    config: ConfigOpt = None,
) -> None:
    """Stage downloaded SEC archives and build normalized point-in-time tables."""
    from insider_whales.normalization.pipeline import normalize as run

    counts = run(load_settings(config), quarter, stop_after=stop_after)
    for name, n in counts.items():
        typer.echo(f"{name}: {n} rows")


@app.command("ingest-sec")
def ingest_sec(
    start: Annotated[str, typer.Option(help="First quarter")] = "2012q1",
    end: Annotated[str, typer.Option(help="Last quarter")] = "2026q3",
    header_fallback_limit: Annotated[int, typer.Option(help="Max per-filing header fetches")] = 200,
    stop_after: Annotated[
        int | None, typer.Option(help="Stop after N newly built quarters (resume demo)")
    ] = None,
    audit: Annotated[bool, typer.Option(help="Run the data-quality audit at the end")] = True,
    config: ConfigOpt = None,
) -> None:
    """Resumable SEC pipeline: download, schema, stage, timestamps, normalize, drift, audit.

    Safe to interrupt; rerun with the same arguments to continue where it stopped.
    """
    from insider_whales.ingestion.ingest import run_ingest

    run_ingest(
        load_settings(config),
        start,
        end,
        header_fallback_limit=header_fallback_limit,
        stop_after=stop_after,
        audit=audit,
        say=typer.echo,
    )


@app.command("acceptance-times")
def acceptance_times(
    quarter: QuarterOpt = None,
    header_fallback_limit: Annotated[int, typer.Option(help="Max per-filing header fetches")] = 200,
    max_age_days: Annotated[int, typer.Option(help="Reuse bulk file younger than this")] = 30,
    config: ConfigOpt = None,
) -> None:
    """Fetch EDGAR acceptance timestamps for staged filings (bulk submissions file)."""
    from insider_whales.normalization.pipeline import build_timestamps

    ts = build_timestamps(
        load_settings(config),
        quarter,
        header_fallback_limit=header_fallback_limit,
        max_age_days=max_age_days,
    )
    for src, n in ts.group_by("acceptance_source").len().sort("acceptance_source").iter_rows():
        typer.echo(f"{src}: {n}")


@app.command("audit-data")
def audit_data(
    quarter: QuarterOpt = None,
    output_dir: Annotated[Path | None, typer.Option(help="Report folder")] = None,
    config: ConfigOpt = None,
) -> None:
    """Reconcile with EDGAR's full-index and write the data-quality report."""
    from insider_whales.evaluation.data_quality import run_audit

    settings = load_settings(config)
    paths = run_audit(settings, quarter, output_dir or settings.reports_dir)
    for p in paths:
        typer.echo(f"wrote {p}")


@app.command("validate-filings")
def validate_filings(
    resample: Annotated[bool, typer.Option(help="Draw a new sample")] = False,
    config: ConfigOpt = None,
) -> None:
    """Compare sampled filings with their original SEC XML and the recorded manual reviews."""
    import json

    from insider_whales.evaluation.filing_validation import run_validation
    from insider_whales.normalization.pipeline import load_processed

    settings = load_settings(config)
    tables = {
        n: load_processed(settings, n)
        for n in ("filings", "reporting_owners", "transactions", "insider_events")
    }
    vdir = REPO_ROOT / "docs" / "validation"
    out = run_validation(
        settings,
        tables,
        vdir / "m1-sample.csv",
        vdir / "m1-reviews.yaml",
        vdir / "m1-filing-validation.md",
        resample=resample,
    )
    dump = settings.data_dir / "processed" / "validation" / "m1_results.json"
    dump.parent.mkdir(parents=True, exist_ok=True)
    dump.write_text(json.dumps(out["results"], indent=2, default=str))
    results = out["results"]
    typer.echo(
        f"{sum(r['parse']['all_match'] for r in results)}/{len(results)} filings match the "
        f"original XML on every check; details in docs/validation/m1-filing-validation.md"
    )


@app.command("download-prices")
def download_prices_cmd(
    provider: Annotated[str, typer.Option(help="yfinance | csv_import")] = "yfinance",
    symbol: Annotated[list[str] | None, typer.Option("--symbol", "-s")] = None,
    start: Annotated[str | None, typer.Option(help="YYYY-MM-DD")] = None,
    end: Annotated[str | None, typer.Option(help="YYYY-MM-DD")] = None,
    config: ConfigOpt = None,
) -> None:
    """Download sample OHLCV prices and write a coverage report (survivor-only on free data)."""
    from datetime import date as date_cls

    from insider_whales.ingestion.prices import (
        build_and_write_security_master,
        coverage_report_markdown,
        download_prices,
        map_sample_prices_to_securities,
    )

    settings = load_settings(config)
    secs, ids = build_and_write_security_master(settings)
    typer.echo(f"securities: {secs.height}; identifiers: {ids.height}")
    result = download_prices(
        settings,
        symbols=symbol,
        provider_name=provider,
        start=date_cls.fromisoformat(start) if start else None,
        end=date_cls.fromisoformat(end) if end else None,
    )
    cov = result["coverage"]
    for status, n in cov.group_by("status").len().sort("status").iter_rows():
        typer.echo(f"{status}: {n}")
    report = coverage_report_markdown(cov, result["capabilities"])
    out = settings.reports_dir / "price_coverage.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)
    typer.echo(f"wrote {out}")
    try:
        mapped = map_sample_prices_to_securities(settings)
        typer.echo(f"mapped price rows to securities: {mapped.height}")
    except FileNotFoundError:
        pass


@app.command("build-universe")
def build_universe_cmd(
    refresh_listings: Annotated[bool, typer.Option(help="Refetch SEC current listings")] = False,
    config: ConfigOpt = None,
) -> None:
    """Security master and universe roster from Form 3/4/5 history plus current SEC listings."""
    from insider_whales.ingestion.prices import build_and_write_security_master
    from insider_whales.ingestion.universe import write_universe

    settings = load_settings(config)
    secs, ids = build_and_write_security_master(settings)
    typer.echo(f"securities: {secs.height:,}; identifiers: {ids.height:,}")
    universe, symbols = write_universe(settings, refresh_listings)
    typer.echo(
        f"universe: {universe.height:,} securities "
        f"({int(universe['currently_listed'].sum()):,} currently listed); "
        f"candidate symbols: {symbols.height:,}"
    )


@app.command("build-fundamentals")
def build_fundamentals_cmd(config: ConfigOpt = None) -> None:
    """Shares outstanding and annual financials per issuer from the SEC companyfacts archive."""
    import polars as pl

    from insider_whales.ingestion.fundamentals import build_fundamentals
    from insider_whales.normalization.pipeline import processed_dir

    settings = load_settings(config)
    ciks = pl.read_parquet(processed_dir(settings) / "universe.parquet")["issuer_cik"].unique()
    shares, facts = build_fundamentals(settings, ciks.to_list())
    typer.echo(
        f"{ciks.len():,} issuers: {shares.height:,} share counts, {facts.height:,} annual facts "
        f"({facts['issuer_cik'].n_unique():,} issuers with financials)"
    )


@app.command("fetch-benchmarks")
def fetch_benchmarks_cmd(config: ConfigOpt = None) -> None:
    """Download benchmark ETF prices (SPY, IWM, MDY and the sector SPDRs)."""
    from insider_whales.ingestion.benchmarks import BENCHMARKS, fetch_benchmarks

    settings = load_settings(config)
    adjusted = fetch_benchmarks(settings, say=typer.echo)
    typer.echo(
        f"{adjusted['symbol'].n_unique()} of {len(BENCHMARKS)} benchmarks, {adjusted.height:,} bars"
    )


@app.command("build-features")
def build_features_cmd(config: ConfigOpt = None) -> None:
    """Point-in-time features and development-period outcomes for every insider event."""
    import logging

    from insider_whales.features.build import build_event_features

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = load_settings(config)
    table = build_event_features(settings)
    typer.echo(f"{table.height:,} events x {table.width} columns")


@app.command("coverage")
def coverage_cmd(config: ConfigOpt = None) -> None:
    """Event-level price status and coverage by year, market cap and transaction type."""
    from insider_whales.evaluation.price_coverage import build_event_prices, write_reports

    settings = load_settings(config)
    table = build_event_prices(settings)
    paths = write_reports(
        settings, table, settings.reports_dir / "price_coverage", REPO_ROOT / "docs" / "data"
    )
    ok = int((table["price_status"] == "ok").sum())
    typer.echo(f"{table.height:,} events; {ok:,} with usable prices ({ok / table.height:.1%})")
    for p in paths:
        typer.echo(f"wrote {p}")


@app.command("fetch-prices")
def fetch_prices(
    sample: Annotated[
        int | None, typer.Option(help="Stratified subset of N symbols (deterministic)")
    ] = None,
    all_symbols: Annotated[bool, typer.Option("--all", help="Every candidate symbol")] = False,
    workers: Annotated[int, typer.Option(help="Parallel requests")] = 3,
    pause_seconds: Annotated[
        float, typer.Option(help="Pause after each request, per worker")
    ] = 0.4,
    retry_missing: Annotated[
        bool, typer.Option(help="Ask again for symbols with no history")
    ] = False,
    start: Annotated[str, typer.Option(help="YYYY-MM-DD")] = "2011-01-01",
    end: Annotated[str, typer.Option(help="YYYY-MM-DD")] = "2026-09-30",
    config: ConfigOpt = None,
) -> None:
    """Download daily prices (yfinance) for the universe. Resumable: rerun to continue.

    Symbols with a final outcome (prices written, or the provider has none) are skipped;
    throttled or failed ones are retried. Stops early if Yahoo keeps throttling.
    """
    from datetime import date as date_cls

    from insider_whales.ingestion.price_runner import (
        consolidate_prices,
        fetch_symbols,
        stratified_sample,
    )
    from insider_whales.normalization.pipeline import processed_dir

    if not (sample or all_symbols):
        raise typer.BadParameter("give --sample N or --all")
    settings = load_settings(config)
    path = processed_dir(settings) / "candidate_symbols.parquet"
    if not path.exists():
        raise typer.BadParameter("run build-universe first")
    import polars as pl

    candidates = pl.read_parquet(path)
    symbols = (
        candidates["symbol"].to_list()
        if all_symbols
        else stratified_sample(candidates, sample, settings.seed)
    )
    typer.echo(f"{len(symbols):,} symbols requested")
    counts = fetch_symbols(
        settings,
        symbols,
        start=date_cls.fromisoformat(start),
        end=date_cls.fromisoformat(end),
        workers=workers,
        pause_seconds=pause_seconds,
        retry_missing=retry_missing,
        say=typer.echo,
    )
    typer.echo(f"done: {counts}")
    n_p, n_a = consolidate_prices(settings)
    typer.echo(f"prices_daily rows: {n_p:,}; corporate actions: {n_a:,}")
    if counts.get("aborted_by_rate_limit"):
        typer.secho("stopped early: Yahoo is throttling; rerun later to resume", fg="red")
        raise typer.Exit(code=3)


@app.command("build-sectors")
def build_sectors_cmd(config: ConfigOpt = None) -> None:
    """Sector ETF per issuer from SIC codes in the EDGAR submissions archive."""
    from insider_whales.ingestion.sectors import build_sectors

    table = build_sectors(load_settings(config))
    typer.echo(
        f"{table.height:,} issuers; {table['sector_etf'].null_count():,} without a sector mapping"
    )


@app.command("research-universe")
def research_universe(config: ConfigOpt = None) -> None:
    """Assign every event to a research tier (point-in-time eligibility plus data readiness)."""
    from insider_whales.evaluation.research_universe import run_research_universe

    result = run_research_universe(load_settings(config))
    counts = result["tiers"].group_by("tier").len().sort("tier")
    summary = ", ".join(f"tier {r['tier']}: {r['len']:,}" for r in counts.iter_rows(named=True))
    typer.echo(f"{result['tiers'].height:,} events ({summary}); wrote {result['doc']}")


@app.command()
def regimes(config: ConfigOpt = None) -> None:
    """List market-regime label windows (Option C reporting; does not change splits)."""
    from insider_whales.evaluation.regimes import render_regimes_list

    _ = config  # reserved for future overrides of regimes.yaml path
    typer.echo(render_regimes_list())


@app.command()
def signals(
    strategy: Annotated[
        list[str] | None,
        typer.Option("--strategy", help="Strategy id or kind (S0..S7); repeatable"),
    ] = None,
    split: Annotated[
        str, typer.Option(help="warmup | development | validation | final_test")
    ] = "development",
    allow_validation: Annotated[
        bool, typer.Option(help="Deliberately open the validation split (2021-2022)")
    ] = False,
    tiers: Annotated[str, typer.Option(help="Comma-separated tiers; default research-ready")] = "1",
    by_regime: Annotated[
        bool,
        typer.Option(
            "--by-regime",
            help="Add per-regime breakdown tables (Option C; sample bar unchanged)",
        ),
    ] = False,
    config: ConfigOpt = None,
) -> None:
    """Generate strategy signals from Tier 1 events for one research split."""
    from insider_whales.strategies.report import run_signals

    settings = load_settings(config)
    result = run_signals(
        settings,
        split,
        strategy,
        tuple(int(t) for t in tiers.split(",")),
        allow_validation,
        by_regime=by_regime,
    )
    typer.echo(f"{result['signals'].height:,} signals in {split}; wrote {result['doc']}")


@app.command("event-study")
def event_study(config: ConfigOpt = None) -> None:
    """Baseline event study on the development period (2015-2020)."""
    from insider_whales.evaluation.event_study import run_event_study
    from insider_whales.evaluation.event_study_report import write_markdown

    settings = load_settings(config)
    result = run_event_study(settings)
    doc = write_markdown(result, REPO_ROOT / "docs" / "results" / "event-study-baseline.md")
    typer.echo(f"{result['events'].height:,} events; wrote {doc}")


@app.command()
def backtest(
    strategy: Annotated[
        str, typer.Option(help="Strategy id (e.g. S0_naive_buying)")
    ] = "S0_naive_buying",
    split: Annotated[
        str, typer.Option(help="warmup | development | validation | final_test")
    ] = "development",
    exit_rule: Annotated[
        str,
        typer.Option(help="fixed_holding | opposing_signal | stop_loss | profit_target"),
    ] = "fixed_holding",
    cost_bps: Annotated[
        float | None, typer.Option(help="Round-trip cost in bps (default: config baseline)")
    ] = None,
    max_positions: Annotated[int | None, typer.Option(help="Override max positions")] = None,
    allow_validation: Annotated[
        bool, typer.Option(help="Deliberately open the validation split (2021-2022)")
    ] = False,
    by_regime: Annotated[
        bool,
        typer.Option(
            "--by-regime",
            help="Add per-regime trade breakdown (Option C; sample bar unchanged)",
        ),
    ] = False,
    config: ConfigOpt = None,
) -> None:
    """Run a cash-only portfolio backtest for one strategy (exploratory / survivor-only)."""
    from insider_whales.backtesting.runner import run_backtest

    settings = load_settings(config)
    try:
        result = run_backtest(
            settings,
            strategy=strategy,
            split=split,
            exit_rule=exit_rule,  # type: ignore[arg-type]
            allow_validation=allow_validation,
            cost_bps=cost_bps,
            max_positions=max_positions,
            by_regime=by_regime,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    s = result["summary"]
    typer.echo(
        f"{strategy}/{split}/{exit_rule}: return {s['total_return']:.2%} "
        f"({s['n_buys']} buys, {s['n_rejections']} rejected); wrote {result['doc']}"
    )


@app.command("fetch-factors")
def fetch_factors_cmd(config: ConfigOpt = None) -> None:
    """Download Ken French FF5 + momentum daily factors into data/raw/factors/."""
    from insider_whales.evaluation.robustness import fetch_factors

    frame = fetch_factors(load_settings(config))
    typer.echo(f"{frame.height:,} factor days ({frame['date'].min()} to {frame['date'].max()})")


@app.command()
def robustness(
    strategy: Annotated[str, typer.Option(help="Strategy id")] = "S0_naive_buying",
    split: Annotated[
        str, typer.Option(help="warmup | development | validation | final_test")
    ] = "development",
    allow_validation: Annotated[
        bool, typer.Option(help="Deliberately open the validation split (2021-2022)")
    ] = False,
    by_regime: Annotated[
        bool,
        typer.Option(
            "--by-regime",
            help="Add FF5+Mom alpha / residual-IR tables by regime (Option C; exploratory)",
        ),
    ] = False,
    config: ConfigOpt = None,
) -> None:
    """Benchmarks, factor regressions and placebo tests (exploratory / survivor-only)."""
    from insider_whales.evaluation.robustness import run_robustness

    settings = load_settings(config)
    # Prefer on-disk portfolio equity and event-study rows when present; otherwise write an
    # empty labelled stub so the command stays usable before a full local data run.
    equity_path = (
        settings.data_dir
        / "processed"
        / "portfolio"
        / split
        / strategy
        / "fixed_holding"
        / "equity_curve.parquet"
    )
    events_path = settings.data_dir / "processed" / "event_study" / "event_study_events.parquet"
    import polars as pl

    equity = pl.read_parquet(equity_path) if equity_path.exists() else None
    events = None
    if events_path.exists():
        events = pl.read_parquet(events_path)
        if "strategy" in events.columns:
            events = events.filter(pl.col("strategy") == strategy)
    try:
        result = run_robustness(
            settings,
            strategy=strategy,
            split=split,
            allow_validation=allow_validation,
            events=events,
            equity=equity,
            by_regime=by_regime,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    regime_n = result["factors_by_regime"].height if by_regime else 0
    typer.echo(
        f"{strategy}/{split}: metrics={result['metrics'].height} "
        f"factors={result['factors'].height} placebos={result['placebos'].height}"
        + (f" factors_by_regime={regime_n}" if by_regime else "")
        + f"; wrote {result['doc']}"
    )


@app.command()
def validate(
    freeze: Annotated[
        bool, typer.Option(help="Write configs/frozen/ and frozen.lock after classifying")
    ] = False,
    strategy: Annotated[
        list[str] | None, typer.Option("--strategy", help="Strategy id; default freeze set")
    ] = None,
    config: ConfigOpt = None,
) -> None:
    """2021-2022 validation classifications; optional freeze candidates. No 2023+ returns."""
    from insider_whales.evaluation.validation import run_validation

    result = run_validation(load_settings(config), strategies=strategy, freeze=freeze)
    for c in result["classifications"]:
        typer.echo(f"{c.strategy}: {c.verdict} ({c.n_signals} signals / {c.n_issuers} issuers)")
    typer.echo(f"wrote {result['doc']}")
    if result["frozen"]:
        typer.secho(
            "freeze candidates written — Saahil must approve, then run `freeze` for the lock",
            fg="yellow",
        )


@app.command()
def freeze(
    strategy: Annotated[
        list[str] | None, typer.Option("--strategy", help="Strategy id; default freeze set")
    ] = None,
    config: ConfigOpt = None,
) -> None:
    """Write frozen.lock (opens final-test). Only after Saahil approves the candidates."""
    from insider_whales.evaluation.freeze import write_frozen_configs

    lock = write_frozen_configs(load_settings(config), strategy_ids=strategy, write_lock=True)
    typer.echo(f"froze {len(lock['strategies'])} strategies; lock_hash={lock['lock_hash'][:16]}…")
    typer.secho(
        "frozen.lock written — do not compute any 2023+ returns until Saahil says so",
        fg="yellow",
    )


@app.command()
def sensitivity(
    strategy: Annotated[str, typer.Option(help="Strategy id")] = "S0_naive_buying",
    split: Annotated[str, typer.Option(help="warmup | development | validation")] = "development",
    allow_validation: Annotated[
        bool, typer.Option(help="Deliberately open the validation split (2021-2022)")
    ] = False,
    alpha: Annotated[float, typer.Option(help="BH FDR level")] = 0.05,
    config: ConfigOpt = None,
) -> None:
    """One-parameter-at-a-time sensitivity grid + experiment registry + FDR."""
    from insider_whales.evaluation.sensitivity import run_sensitivity

    settings = load_settings(config)
    events_path = settings.data_dir / "processed" / "event_study" / "event_study_events.parquet"
    import polars as pl

    events = pl.read_parquet(events_path) if events_path.exists() else None
    try:
        result = run_sensitivity(
            settings,
            strategy_id=strategy,
            split=split,
            allow_validation=allow_validation,
            events=events,
            alpha=alpha,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(
        f"{strategy}/{split}: {len(result['runs'])} experiments; "
        f"wrote {result['doc']} and {result['registry_doc']}"
    )


@app.command("fit-s8")
def fit_s8_cmd(config: ConfigOpt = None) -> None:
    """Fit S8 ranking weights on development data only; write configs/s8_weights.yaml."""
    from insider_whales.evaluation.s8_fit import fit_s8

    payload = fit_s8(load_settings(config))
    typer.echo(
        f"S8 fit: n={payload['n_fit']:,} R²={payload['r2']:.4f} "
        f"mean_excess(score≥0)={payload['mean_excess_score_ge_0']:.4%}; "
        f"wrote configs/s8_weights.yaml"
    )


@app.command()
def viability(config: ConfigOpt = None) -> None:
    """PASS/PROMISING/INCONCLUSIVE/FAIL go/no-go + final viability write-up (Milestone 5)."""
    from insider_whales.evaluation.s8_fit import load_s8_weights
    from insider_whales.evaluation.viability import run_viability

    result = run_viability(load_settings(config), s8_fit=load_s8_weights() or None)
    for c in result["classifications"]:
        typer.echo(f"{c.strategy}: {c.verdict} ({c.n_signals} / {c.n_issuers})")
    typer.echo(f"wrote {result['doc']}")


@app.command()
def report(config: ConfigOpt = None) -> None:
    """Build the HTML research report from the reports written by earlier steps."""
    from insider_whales.reporting.html_report import build_report

    typer.echo(f"wrote {build_report(load_settings(config))}")


@app.command()
def pipeline(
    offline: Annotated[
        bool, typer.Option(help="Skip steps that use the network (ingest, prices, benchmarks)")
    ] = False,
    start: Annotated[str | None, typer.Option(help="First step to run")] = None,
    only: Annotated[
        list[str] | None, typer.Option(help="Run only these steps (repeatable)")
    ] = None,
    config: ConfigOpt = None,
) -> None:
    """Run every step end to end, then write reports/run_manifest.json.

    Steps: ingest-sec, build-universe, fetch-prices, fetch-benchmarks, build-fundamentals,
    build-sectors, build-features, coverage, event-study, report. Network steps are resumable.
    """
    from insider_whales.pipeline import run_pipeline

    settings = load_settings(config)
    try:
        records, path = run_pipeline(
            settings, config, offline=offline, start=start, only=only, say=typer.echo
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"wrote {path}")
    if any(r["status"] != "ok" for r in records):
        raise typer.Exit(code=1)


@app.command("verify-determinism")
def verify_determinism_cmd(
    start: Annotated[str, typer.Option(help="First offline step to repeat")] = "build-sectors",
    config: ConfigOpt = None,
) -> None:
    """Run the offline analysis steps twice and check every output is identical (Test 17)."""
    from insider_whales.pipeline import verify_determinism

    result = verify_determinism(load_settings(config), config, start=start, say=typer.echo)
    typer.echo(f"{result['files']} output files compared")
    if not result["identical"]:
        for name in result["differing"]:
            typer.secho(f"differs: {name}", fg="red")
        raise typer.Exit(code=1)
    typer.secho("identical", fg="green")


if __name__ == "__main__":
    app()
