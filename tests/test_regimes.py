"""Regime annotation and stratified report sections (Option C / M6a)."""

import re
from datetime import date

import polars as pl
from typer.testing import CliRunner

from insider_whales.cli import app
from insider_whales.config import load_regimes, load_settings
from insider_whales.evaluation.classify import MIN_ISSUERS, MIN_SIGNALS
from insider_whales.evaluation.regimes import (
    annotate_regime,
    portfolio_regime_summary,
    render_portfolio_regime_section,
    render_regimes_list,
    render_signal_regime_section,
    sample_bar_status,
    signal_regime_summary,
)
from insider_whales.strategies.report import render_markdown

runner = CliRunner()
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    """Strip Rich/Typer ANSI so flag names are contiguous for assertions."""
    return _ANSI.sub("", text)


def _signals(*rows: dict) -> pl.DataFrame:
    filled = [{"score": 1.0, "holding_days": 60, **r} for r in rows]
    return pl.DataFrame(filled).with_columns(
        pl.col("entry_session").cast(pl.Date),
        pl.col("horizon_complete").cast(pl.Boolean),
    )


def test_annotate_regime_maps_entry_sessions():
    frame = pl.DataFrame(
        {
            "entry_session": [
                date(2018, 6, 1),
                date(2020, 3, 1),
                date(2020, 6, 15),
                date(2022, 6, 15),
                date(2024, 6, 15),
                date(2013, 1, 1),
            ]
        }
    )
    out = annotate_regime(frame)
    assert out["regime"].to_list() == [
        "pre_covid_late_cycle",
        "covid_crash",
        "covid_recovery_boom",
        "rate_hike_correction",
        "ai_tech_bull",
        None,
    ]


def test_sample_bar_keeps_thresholds():
    assert sample_bar_status(0, 0) == "empty"
    assert sample_bar_status(MIN_SIGNALS - 1, MIN_ISSUERS) == "INCONCLUSIVE"
    assert sample_bar_status(MIN_SIGNALS, MIN_ISSUERS - 1) == "INCONCLUSIVE"
    assert sample_bar_status(MIN_SIGNALS, MIN_ISSUERS) == "ok"


def test_signal_regime_summary_marks_thin_covid_crash():
    signals = _signals(
        {
            "strategy": "S5_high_conviction",
            "issuer_cik": "1",
            "entry_session": date(2020, 3, 1),
            "horizon_complete": True,
        },
        {
            "strategy": "S5_high_conviction",
            "issuer_cik": "2",
            "entry_session": date(2020, 3, 10),
            "horizon_complete": True,
        },
        {
            "strategy": "S0_naive_buying",
            "issuer_cik": "1",
            "entry_session": date(2018, 6, 1),
            "horizon_complete": True,
        },
    )
    summary = signal_regime_summary(signals)
    crash = summary.filter(
        (pl.col("strategy") == "S5_high_conviction") & (pl.col("regime") == "covid_crash")
    )
    assert crash.height == 1
    assert crash["signals"][0] == 2
    assert crash["sample_bar"][0] == "INCONCLUSIVE"


def test_signal_markdown_regime_section_optional():
    settings = load_settings()
    signals = _signals(
        {
            "strategy": "S0_naive_buying",
            "issuer_cik": "1",
            "entry_session": date(2018, 6, 1),
            "horizon_complete": True,
            "holding_days": 60,
        }
    )
    # strategy_totals needs holding_days; render without by_regime stays free of section.
    bare = render_markdown(settings, "development", signals, (1,), by_regime=False)
    assert "Signals by regime" not in bare
    with_regime = render_markdown(settings, "development", signals, (1,), by_regime=True)
    assert "Signals by regime (within this split)" in with_regime
    assert "Option C" in with_regime
    assert "`covid_crash`" in with_regime
    assert "Sample bar" in with_regime
    assert "empty" in with_regime


def test_render_signal_regime_section_lists_empty_cells():
    signals = _signals(
        {
            "strategy": "S0_naive_buying",
            "issuer_cik": "1",
            "entry_session": date(2018, 6, 1),
            "horizon_complete": True,
        }
    )
    text = "\n".join(render_signal_regime_section(signals))
    for name in load_regimes():
        assert f"`{name}`" in text
    assert "empty" in text  # covid_crash etc. with zero rows


def test_portfolio_regime_summary_and_section():
    trades = pl.DataFrame(
        {
            "side": ["buy", "buy", "sell"],
            "session": [date(2020, 3, 2), date(2022, 6, 1), date(2022, 8, 1)],
            "issuer_cik": ["a", "b", "b"],
            "notional": [1000.0, 2000.0, 2000.0],
        }
    )
    summary = portfolio_regime_summary(trades)
    assert set(summary["regime"].to_list()) >= {"covid_crash", "rate_hike_correction"}
    crash = summary.filter(pl.col("regime") == "covid_crash")
    assert crash["n_buys"][0] == 1
    assert crash["sample_bar"][0] == "INCONCLUSIVE"
    text = "\n".join(render_portfolio_regime_section(trades))
    assert "Activity by regime" in text
    assert "`covid_crash`" in text


def test_cli_regimes_lists_windows():
    result = runner.invoke(app, ["regimes"])
    assert result.exit_code == 0
    assert "covid_crash" in result.stdout
    assert "2020-02-19" in result.stdout
    assert "frozen.lock" in result.stdout
    assert render_regimes_list().startswith("Market-regime labels")


def test_cli_signals_help_mentions_by_regime():
    # Rich help under CI/FORCE_COLOR inserts ANSI between hyphens (e.g. -\x1b[1m-by…),
    # so assert on stripped text; also confirm Click accepts the flag.
    result = runner.invoke(app, ["signals", "--help"])
    assert result.exit_code == 0
    assert "--by-regime" in _plain(result.stdout)
    back = runner.invoke(app, ["backtest", "--help"])
    assert back.exit_code == 0
    assert "--by-regime" in _plain(back.stdout)
    # Unknown option would exit 2; missing data exits 1/2 after the flag is parsed.
    accepted = runner.invoke(app, ["signals", "--by-regime", "--help"])
    assert accepted.exit_code == 0
    assert "--by-regime" in _plain(accepted.stdout)
