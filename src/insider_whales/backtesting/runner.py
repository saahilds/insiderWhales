"""Load Tier-1 strategy signals and prices, run the portfolio simulator, write artefacts.

Results are always labelled exploratory / survivor-only. The final-test split stays locked
until freeze; validation requires an explicit flag. Full-history runs happen on Saahil's
machine; agents exercise the simulator through synthetic tests.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import polars as pl

from insider_whales.backtesting.execution import CostModel
from insider_whales.backtesting.portfolio import (
    ExitRule,
    PortfolioResult,
    PortfolioSimulator,
    sim_config_from_settings,
)
from insider_whales.backtesting.risk import RiskLimits
from insider_whales.config import REPO_ROOT, Settings
from insider_whales.evaluation.regimes import (
    annotate_regime,
    portfolio_regime_summary,
    render_portfolio_regime_section,
)
from insider_whales.guards import require_split_open, split_window
from insider_whales.ingestion.price_runner import prices_dir
from insider_whales.strategies.engine import run_strategies


def _load_price_panel(settings: Settings, security_ids: list[str]) -> pl.DataFrame:
    root = prices_dir(settings)
    bars = pl.read_parquet(root / "prices_daily.parquet")
    ep = pl.read_parquet(
        root / "event_prices.parquet", columns=["security_id", "symbol_used"]
    ).rename({"symbol_used": "symbol"})
    mapping = ep.filter(pl.col("security_id").is_in(security_ids)).unique()
    return (
        bars.rename({"symbol": "symbol"} if "symbol" in bars.columns else {})
        .join(mapping, on="symbol", how="inner")
        .select("security_id", "date", "open", "high", "low", "close", "volume")
        .unique(subset=["security_id", "date"])
        .sort("security_id", "date")
    )


def _load_actions(settings: Settings, symbols: list[str]) -> pl.DataFrame:
    path = prices_dir(settings) / "corporate_actions.parquet"
    empty = pl.DataFrame(
        schema={
            "security_id": pl.String,
            "symbol": pl.String,
            "ex_date": pl.Date,
            "action": pl.String,
            "ratio": pl.Float64,
            "amount": pl.Float64,
        }
    )
    if not path.exists() or not symbols:
        return empty
    actions = pl.read_parquet(path).filter(pl.col("symbol").is_in(symbols))
    ep = (
        pl.read_parquet(
            prices_dir(settings) / "event_prices.parquet",
            columns=["security_id", "symbol_used"],
        )
        .rename({"symbol_used": "symbol"})
        .unique()
    )
    return actions.join(ep, on="symbol", how="left")


def _load_sectors(settings: Settings, security_ids: list[str]) -> pl.DataFrame:
    sic = settings.data_dir / "processed" / "sec" / "sic.parquet"
    if not sic.exists():
        return pl.DataFrame(
            {"security_id": security_ids, "sector": ["unknown"] * len(security_ids)}
        )
    feats = pl.read_parquet(
        settings.data_dir / "processed" / "features" / "event_features.parquet",
        columns=["security_id", "issuer_cik"],
    ).unique()
    sectors = pl.read_parquet(sic).select("issuer_cik", pl.col("sector_etf").alias("sector"))
    return (
        feats.filter(pl.col("security_id").is_in(security_ids))
        .join(sectors, on="issuer_cik", how="left")
        .select("security_id", pl.col("sector").fill_null("unknown"))
        .unique()
    )


def run_backtest(
    settings: Settings,
    *,
    strategy: str,
    split: str = "development",
    exit_rule: ExitRule = "fixed_holding",
    allow_validation: bool = False,
    cost_bps: float | None = None,
    max_positions: int | None = None,
    signals: pl.DataFrame | None = None,
    by_regime: bool = False,
) -> dict[str, Any]:
    """Run one strategy portfolio over a research split and write parquet/markdown artefacts."""
    require_split_open(split, allow_validation=allow_validation)
    lo, hi = split_window(settings, split)

    if signals is None:
        signals = run_strategies(
            settings,
            split,
            only=[strategy],
            tiers=(1,),
            allow_validation=allow_validation,
        )
    elif "strategy" in signals.columns:
        signals = signals.filter(pl.col("strategy") == strategy)

    overrides: dict[str, Any] = {"exit_rule": exit_rule}
    if cost_bps is not None:
        overrides["cost"] = CostModel(round_trip_bps=cost_bps)
    if max_positions is not None:
        base = sim_config_from_settings(settings)
        overrides["limits"] = RiskLimits(
            max_positions=max_positions,
            max_position_weight=base.limits.max_position_weight,
            max_sector_weight=base.limits.max_sector_weight,
            max_adv_participation=base.limits.max_adv_participation,
        )
    cfg = sim_config_from_settings(settings, **overrides)

    if signals.height == 0 or not portfolio_data_ready(settings):
        empty_prices = pl.DataFrame(
            schema={
                "security_id": pl.String,
                "date": pl.Date,
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
            }
        )
        # Without local prices the simulator still returns a typed empty result so the CLI
        # can report that the data tree is missing; synthetic tests never hit this path.
        if signals.height and not portfolio_data_ready(settings):
            raise FileNotFoundError(
                "portfolio backtest needs data/processed/prices/prices_daily.parquet "
                "(run fetch-prices on a machine with the research data tree)"
            )
        result = PortfolioSimulator(cfg).run(signals, empty_prices)
        return _write(settings, strategy, split, exit_rule, result, lo, hi, by_regime=by_regime)

    security_ids = signals["security_id"].unique().to_list()
    prices = _load_price_panel(settings, security_ids)
    symbol_map = (
        pl.read_parquet(
            prices_dir(settings) / "event_prices.parquet",
            columns=["security_id", "symbol_used"],
        )
        .filter(pl.col("security_id").is_in(security_ids))
        .rename({"symbol_used": "symbol"})
        .unique()
    )
    symbols = symbol_map["symbol"].to_list()
    actions = _load_actions(settings, symbols)
    sectors = _load_sectors(settings, security_ids)

    opposing = None
    if exit_rule == "opposing_signal":
        sell = run_strategies(
            settings,
            split,
            only=["S7_unusual_selling"],
            tiers=(1,),
            allow_validation=allow_validation,
        )
        opposing = sell.select("security_id", "entry_session")

    result = PortfolioSimulator(cfg).run(
        signals, prices, sectors=sectors, actions=actions, opposing=opposing
    )
    return _write(settings, strategy, split, exit_rule, result, lo, hi, by_regime=by_regime)


def _write(
    settings: Settings,
    strategy: str,
    split: str,
    exit_rule: str,
    result: PortfolioResult,
    lo: date,
    hi: date,
    *,
    by_regime: bool = False,
) -> dict[str, Any]:
    out = settings.data_dir / "processed" / "portfolio" / split / strategy / exit_rule
    out.mkdir(parents=True, exist_ok=True)
    trades = result.trades
    if trades.height and "session" in trades.columns:
        trades = annotate_regime(trades, date_col="session")
    trades.write_parquet(out / "trades.parquet")
    result.rejections.write_parquet(out / "rejections.parquet")
    equity = result.equity_curve
    if equity.height and "session" in equity.columns:
        equity = annotate_regime(equity, date_col="session")
    equity.write_parquet(out / "equity_curve.parquet")
    result.open_at_end.write_parquet(out / "open_at_end.parquet")

    rep = settings.reports_dir / "portfolio"
    rep.mkdir(parents=True, exist_ok=True)
    stem = f"{strategy}_{split}_{exit_rule}"
    equity.write_csv(rep / f"equity_{stem}.csv")
    result.rejections.write_csv(rep / f"rejections_{stem}.csv")
    if by_regime:
        portfolio_regime_summary(trades).write_csv(rep / f"regime_{stem}.csv")

    doc = REPO_ROOT / "docs" / "results" / f"portfolio-{strategy}-{split}-{exit_rule}.md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(_markdown(strategy, split, exit_rule, result, lo, hi, by_regime=by_regime))
    return {
        "result": result,
        "doc": doc,
        "out_dir": out,
        "summary": result.summary,
    }


def _markdown(
    strategy: str,
    split: str,
    exit_rule: str,
    result: PortfolioResult,
    lo: date,
    hi: date,
    *,
    by_regime: bool = False,
) -> str:
    s = result.summary
    lines = [
        f"# Portfolio backtest: {strategy} / {split} / {exit_rule}",
        "",
        "> **Exploratory, survivor-only.** Free yfinance prices; delisted names are mostly "
        "absent. Cash earns 0% in the baseline. Not valid for profitability conclusions.",
        "",
        f"Window: {lo} to {hi}. Exit rule: `{exit_rule}`.",
        "",
        "## Summary",
        "",
        f"- Initial capital: {s['initial_capital']:,.0f}",
        f"- Final equity: {s['final_equity']:,.2f}",
        f"- Total return: {s['total_return']:.2%}",
        f"- Buys / sells: {s['n_buys']} / {s['n_sells']}",
        f"- Rejections: {s['n_rejections']}",
        f"- Total transaction costs: {s['total_costs']:,.2f}",
        "",
        "Rejected signals are in `rejections.parquet` with a reason code "
        "(`insufficient_cash`, `max_positions`, `max_position_weight`, `max_sector_weight`, "
        "`max_adv_participation`, `already_holding`, `missing_entry_price`, "
        "`duplicate_issuer_same_day`, `size_rounds_to_zero`).",
        "",
    ]
    if by_regime:
        lines += render_portfolio_regime_section(result.trades)
    return "\n".join(lines)


def portfolio_data_ready(settings: Settings) -> bool:
    root = prices_dir(settings)
    return (root / "prices_daily.parquet").exists()
