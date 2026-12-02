from datetime import date

import pytest

from insider_whales.config import (
    load_regimes,
    load_settings,
    load_watchlist,
    regime_of,
    sec_user_agent,
)


def test_base_config_loads_and_hash_is_stable():
    a = load_settings()
    b = load_settings()
    assert a.config_hash() == b.config_hash()
    assert a.sec.max_requests_per_second <= 5
    assert a.event_study.horizons == (1, 5, 10, 20, 60, 120)


def test_override_changes_hash():
    base = load_settings()
    other = load_settings(overrides={"execution": {"extra_delay_sessions": 1}})
    assert other.execution.extra_delay_sessions == 1
    assert other.config_hash() != base.config_hash()


def test_rate_limit_above_spec_cap_is_rejected():
    with pytest.raises(ValueError):
        load_settings(overrides={"sec": {"max_requests_per_second": 6}})


def test_split_lookup():
    s = load_settings().splits
    assert s.split_of(date(2013, 6, 1)) == "warmup"
    assert s.split_of(date(2018, 6, 1)) == "development"
    assert s.split_of(date(2022, 1, 3)) == "validation"
    assert s.split_of(date(2024, 1, 3)) == "final_test"


def test_watchlist_has_example_tickers():
    wl = load_watchlist()
    assert "NVDA" in wl and len(wl) == 14


def test_regimes_yaml_loads_and_maps_dates():
    regimes = load_regimes()
    assert list(regimes) == [
        "pre_covid_late_cycle",
        "covid_crash",
        "covid_recovery_boom",
        "rate_hike_correction",
        "ai_tech_bull",
    ]
    assert regimes["covid_crash"] == (date(2020, 2, 19), date(2020, 3, 23))
    assert regimes["ai_tech_bull"][1] == date(2026, 9, 30)
    # Labels only: research splits in base.yaml are unchanged.
    splits = load_settings().splits
    assert splits.development == (date(2015, 1, 1), date(2020, 12, 31))
    assert splits.validation == (date(2021, 1, 1), date(2022, 12, 31))
    assert splits.final_test == (date(2023, 1, 1), date(2026, 9, 30))
    assert regime_of(date(2018, 6, 1), regimes) == "pre_covid_late_cycle"
    assert regime_of(date(2020, 3, 1), regimes) == "covid_crash"
    assert regime_of(date(2020, 6, 15), regimes) == "covid_recovery_boom"
    assert regime_of(date(2022, 6, 15), regimes) == "rate_hike_correction"
    assert regime_of(date(2024, 6, 15), regimes) == "ai_tech_bull"
    assert regime_of(date(2013, 1, 1), regimes) is None


def test_user_agent_required(monkeypatch):
    monkeypatch.setattr("insider_whales.config.load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(RuntimeError):
        sec_user_agent()
    monkeypatch.setenv("SEC_USER_AGENT", "Research (Someone) someone@example.com")
    assert sec_user_agent().endswith("someone@example.com")
