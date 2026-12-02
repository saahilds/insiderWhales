"""Benchmarks, factor regressions and placebo tests (plan PR 16)."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from insider_whales.config import load_settings
from insider_whales.evaluation.factors import (
    REGIME_FACTOR_MIN_OBS,
    merge_factors,
    parse_ff5_csv,
    parse_mom_csv,
    regress_factors,
    regress_factors_by_group,
    synthetic_factors,
)
from insider_whales.evaluation.metrics import (
    equity_from_returns,
    max_drawdown,
    sharpe,
    summarize_returns,
)
from insider_whales.evaluation.placebos import (
    equal_weight_universe_returns,
    exposure_matched_benchmark,
    random_control_returns,
    randomize_entry_dates,
    scheduled_vs_discretionary,
)
from insider_whales.evaluation.regimes import annotate_regime
from insider_whales.evaluation.robustness import run_robustness

SETTINGS = load_settings()


# --- metrics -------------------------------------------------------------------------------


def test_max_drawdown_and_sharpe_on_known_path():
    eq = np.array([100.0, 110.0, 105.0, 120.0])
    assert max_drawdown(eq) == pytest.approx(105 / 110 - 1)
    rets = np.array([0.01, -0.005, 0.02, 0.0, -0.01])
    s = sharpe(rets)
    assert s == pytest.approx(np.sqrt(252) * rets.mean() / rets.std(ddof=1))
    summary = summarize_returns(rets, label="x")
    assert summary["n"] == 5 and summary["label"] == "x"
    assert summary["max_drawdown"] == pytest.approx(max_drawdown(equity_from_returns(rets)))


# --- factors -------------------------------------------------------------------------------


FF5_SAMPLE = """This file was created by CMPT_ME_BEME_OP_INV_RETS_DAILY using the 202412 CRSP database.
The 1-month TBill return is from Ibbotson and Associates, Inc.

,Mkt-RF,SMB,HML,RMW,CMA,RF
20180102,0.85,-0.12,0.20,0.05,-0.03,0.01
20180103,0.60,0.10,-0.15,0.02,0.01,0.01
20180104,-0.20,0.05,0.30,-0.01,0.04,0.01
20180105,0.40,-0.08,0.10,0.03,-0.02,0.01
20180108,0.10,0.02,0.00,0.00,0.00,0.01
20180109,-0.50,0.20,0.25,0.01,0.02,0.01
20180110,0.30,-0.05,-0.10,0.02,0.01,0.01
20180111,0.15,0.01,0.05,-0.01,0.00,0.01
20180112,0.25,0.00,0.08,0.01,-0.01,0.01
20180116,-0.10,0.03,0.12,0.00,0.02,0.01

Annual Factors: January-December
,Mkt-RF,SMB,HML,RMW,CMA,RF
2018,10.0,1.0,2.0,0.5,0.3,1.5
"""

MOM_SAMPLE = """Momentum Factor (Mom)
,Mom
20180102,0.10
20180103,-0.05
20180104,0.20
20180105,0.00
20180108,0.05
20180109,-0.10
20180110,0.15
20180111,0.02
20180112,0.08
20180116,-0.03
"""


def test_parse_ken_french_daily_stops_before_annual_section():
    ff5 = parse_ff5_csv(FF5_SAMPLE)
    mom = parse_mom_csv(MOM_SAMPLE)
    assert ff5.height == 10
    assert ff5["date"][0] == date(2018, 1, 2)
    # Percents converted to decimals.
    assert ff5["Mkt-RF"][0] == pytest.approx(0.0085)
    factors = merge_factors(ff5, mom)
    assert factors.height == 10 and "Mom" in factors.columns
    assert factors["Mom"][0] == pytest.approx(0.001)


def test_factor_regression_recovers_known_alpha_and_beta():
    factors = synthetic_factors(date(2018, 1, 2), 80, seed=1)
    # ret = 0.0005 + 1.2 * Mkt-RF + noise
    rng = np.random.default_rng(2)
    ret = 0.0005 + 1.2 * factors["Mkt-RF"].to_numpy() + rng.normal(0, 0.001, 80)
    panel = factors.select("date").with_columns(pl.Series("ret", ret))
    # Include RF so excess is ret - RF; bake RF into the constructed series instead.
    panel = panel.with_columns(pl.col("ret") + factors["RF"])
    reg = regress_factors(panel, factors, nw_lags=2)
    assert reg.n == 80
    assert reg.alpha_daily == pytest.approx(0.0005, abs=0.0004)
    assert reg.betas["Mkt-RF"] == pytest.approx(1.2, abs=0.1)
    assert reg.r_squared > 0.9
    assert reg.residual_std > 0
    # Residual IR ≈ annualized alpha / residual vol.
    assert reg.residual_ir == pytest.approx(
        np.sqrt(252) * reg.alpha_daily / reg.residual_std, rel=1e-9
    )


def test_regress_factors_by_group_marks_thin_and_empty_regimes():
    # Span pre-COVID + a few crash days so one cell is thin / INCONCLUSIVE.
    factors = synthetic_factors(date(2019, 11, 1), 120, seed=11)
    rng = np.random.default_rng(12)
    ret = 0.0003 + 0.9 * factors["Mkt-RF"].to_numpy() + rng.normal(0, 0.002, factors.height)
    panel = annotate_regime(
        factors.select("date").with_columns(pl.Series("ret", ret) + factors["RF"]),
        date_col="date",
    )
    grouped = regress_factors_by_group(
        panel,
        factors,
        group_order=(
            "pre_covid_late_cycle",
            "covid_crash",
            "covid_recovery_boom",
            "rate_hike_correction",
            "ai_tech_bull",
        ),
        nw_lags=2,
    )
    assert grouped.height == 5
    by_id = {r["regime"]: r for r in grouped.iter_rows(named=True)}
    # Later regimes fall outside the 2019–early-2020 toy panel.
    assert by_id["rate_hike_correction"]["status"] == "empty"
    assert by_id["ai_tech_bull"]["status"] == "empty"
    pre = by_id["pre_covid_late_cycle"]
    assert pre["n"] >= REGIME_FACTOR_MIN_OBS
    assert pre["status"] == "ok"
    assert pre["residual_ir"] is not None and pre["residual_ir"] == pre["residual_ir"]
    # Crash / early-recovery cells are short → empty or INCONCLUSIVE (bar not lowered).
    assert by_id["covid_crash"]["status"] in ("empty", "INCONCLUSIVE")
    assert by_id["covid_recovery_boom"]["status"] in ("empty", "INCONCLUSIVE")


# --- placebos ------------------------------------------------------------------------------


def _events(n: int = 20) -> pl.DataFrame:
    rows = []
    for i in range(n):
        rows.append(
            {
                "event_id": f"e{i}",
                "issuer_cik": f"c{i % 5}",
                "entry_session": date(2018, 1, 2) + timedelta(days=i * 2),
                "entry_month": 2018 * 12 + 1,
                "sector_etf": "XLK" if i % 2 == 0 else "XLF",
                "plan_status": ["unknown", "scheduled", "not_scheduled_reported"][i % 3],
                "ret_60": 0.02 if i % 2 == 0 else -0.01,
            }
        )
    return pl.DataFrame(rows)


def test_randomize_entry_dates_is_deterministic_and_keeps_metadata():
    ev = _events(10)
    a = randomize_entry_dates(ev, seed=7)
    b = randomize_entry_dates(ev, seed=7)
    assert a["entry_session"].to_list() == b["entry_session"].to_list()
    assert a["entry_session"].to_list() != ev["entry_session"].to_list()
    assert "ret_60" not in a.columns
    assert a["issuer_cik"].to_list() == ev["issuer_cik"].to_list()


def test_random_controls_and_plan_buckets():
    ev = _events(30)
    pool = ev.select(pl.col("sector_etf").alias("sector"), pl.col("ret_60").alias("ret"))
    out = random_control_returns(ev.rename({"sector_etf": "sector"}), pool, seed=3)
    assert out["placebo_ctrl"].null_count() == 0
    buckets = scheduled_vs_discretionary(ev)
    assert buckets["scheduled"].n + buckets["discretionary"].n + buckets["unknown"].n == 30
    assert buckets["not_known_scheduled"].n == buckets["discretionary"].n + buckets["unknown"].n


def test_exposure_matched_and_equal_weight():
    strat = pl.DataFrame(
        {
            "date": [date(2018, 1, 2), date(2018, 1, 3), date(2018, 1, 4)],
            "ret": [0.01, 0.0, -0.005],
            "invested": [1.0, 0.5, 0.0],
        }
    )
    bench = pl.DataFrame(
        {
            "date": [date(2018, 1, 2), date(2018, 1, 3), date(2018, 1, 4)],
            "ret": [0.02, 0.01, 0.03],
        }
    )
    matched = exposure_matched_benchmark(strat, bench)
    assert matched["exposure_matched"].to_list() == pytest.approx([0.02, 0.005, 0.0])
    panel = pl.DataFrame(
        {
            "date": [date(2018, 1, 2)] * 3 + [date(2018, 1, 3)] * 2,
            "ret": [0.01, 0.03, -0.01, 0.02, 0.00],
        }
    )
    ew = equal_weight_universe_returns(panel)
    assert ew.height == 2
    assert ew.filter(pl.col("date") == date(2018, 1, 2))["ew_ret"][0] == pytest.approx(0.01)


def test_run_robustness_end_to_end_synthetic(tmp_path, monkeypatch):
    # Keep the markdown writer out of the real docs/results/ tree.
    monkeypatch.setattr("insider_whales.evaluation.robustness.REPO_ROOT", tmp_path)
    settings = load_settings(
        overrides={"paths": {"data_dir": str(tmp_path), "reports_dir": str(tmp_path / "rep")}}
    )
    factors = synthetic_factors(date(2018, 1, 2), 40, seed=4)
    # Equity curve over the same dates.
    sessions = factors["date"].to_list()
    rng = np.random.default_rng(5)
    rets = 0.0004 + 0.8 * factors["Mkt-RF"].to_numpy() + rng.normal(0, 0.002, 40)
    equity = 100_000 * np.cumprod(1 + rets)
    curve = pl.DataFrame(
        {
            "session": sessions,
            "equity": equity,
            "invested": np.clip(rng.random(40), 0.2, 1.0),
            "cash": 0.0,
            "positions_value": equity,
            "n_positions": 5,
        }
    )
    bench = factors.select(pl.col("date"), (1 + pl.col("Mkt-RF") + pl.col("RF")).alias("SPY"))
    # Turn SPY into a price index.
    bench = bench.with_columns((1 + pl.col("SPY")).cum_prod().alias("SPY")).select("date", "SPY")
    events = _events(24).with_columns(
        pl.col("entry_session").map_elements(
            lambda d: sessions[min(sessions.index(d) if d in sessions else 0, 39)],
            return_dtype=pl.Date,
        )
    )
    # Fix entry sessions to actual factor dates.
    events = events.with_columns(
        pl.Series("entry_session", [sessions[i % 40] for i in range(events.height)])
    )
    result = run_robustness(
        settings,
        strategy="S0_test",
        split="development",
        events=events,
        equity=curve,
        factors=factors,
        bench_daily=bench,
        universe_daily=pl.DataFrame(
            {
                "date": sessions * 2,
                "ret": list(rets) + list(rets[::-1]),
            }
        ),
        seed=9,
    )
    assert result["doc"].exists()
    assert result["metrics"].height >= 2
    assert result["factors"].height == 1
    assert "residual_ir" in result["factors"].columns
    assert result["factors_by_regime"].height == 0  # default: no regime slice
    assert "actual" in result["placebos"]["placebo"].to_list()
    assert "plan_unknown" in result["placebos"]["placebo"].to_list()


def test_run_robustness_by_regime_writes_stratified_factor_table(tmp_path, monkeypatch):
    monkeypatch.setattr("insider_whales.evaluation.robustness.REPO_ROOT", tmp_path)
    settings = load_settings(
        overrides={"paths": {"data_dir": str(tmp_path), "reports_dir": str(tmp_path / "rep")}}
    )
    factors = synthetic_factors(date(2019, 6, 3), 200, seed=21)
    sessions = factors["date"].to_list()
    rng = np.random.default_rng(22)
    rets = 0.0004 + 0.7 * factors["Mkt-RF"].to_numpy() + rng.normal(0, 0.002, factors.height)
    equity = 100_000 * np.cumprod(1 + rets)
    curve = pl.DataFrame(
        {
            "session": sessions,
            "equity": equity,
            "invested": np.clip(rng.random(factors.height), 0.2, 1.0),
            "cash": 0.0,
            "positions_value": equity,
            "n_positions": 3,
        }
    )
    result = run_robustness(
        settings,
        strategy="S0_test",
        split="development",
        equity=curve,
        factors=factors,
        seed=3,
        by_regime=True,
    )
    by_reg = result["factors_by_regime"]
    assert by_reg.height == 5
    assert (tmp_path / "rep" / "robustness" / "factors_S0_test_development_by_regime.csv").exists()
    text = result["doc"].read_text()
    assert "Factor regression by regime" in text
    assert "Residual IR" in text
    assert "Option C" in text
    # Default path without --by-regime stays free of the section.
    bare = run_robustness(
        settings,
        strategy="S0_test",
        split="development",
        equity=curve,
        factors=factors,
        seed=3,
        by_regime=False,
    )
    assert "Factor regression by regime" not in bare["doc"].read_text()


def test_cli_robustness_help_mentions_by_regime():
    from typer.testing import CliRunner

    from insider_whales.cli import app

    runner = CliRunner()
    result = runner.invoke(app, ["robustness", "--help"])
    assert result.exit_code == 0
    plain = result.stdout.replace("\x1b[", "")
    # Strip remaining ANSI-ish noise for Rich wraps.
    import re

    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.stdout)
    assert "--by-regime" in plain
    assert "residual" in plain.lower() or "regime" in plain.lower()
