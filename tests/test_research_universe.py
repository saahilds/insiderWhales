"""Research-ready universe: eligibility boundaries, tiers, horizon spans, stress arithmetic."""

from datetime import date

import polars as pl
import pytest

from insider_whales.config import load_settings
from insider_whales.evaluation.research_universe import (
    assign_tiers,
    eligible_coverage,
    ticker_confidence,
    tier3_stress,
    waterfall,
)

SETTINGS = load_settings()


def event(i: int, **kw) -> dict:
    base = {
        "event_id": f"e{i}",
        "issuer_cik": f"c{i}",
        "security_id": f"c{i}:COMMON",
        "trans_code": "P",
        "vwap": 20.0,
        "mkt_adv_20": 5e6,
        "symbol_used": "AAA",
        "symbol_kind": "historical",
        "entry_session": date(2018, 3, 5),
        "market_cap_proxy": 1e9,
        "mcap_group": "small",
        "price_status": "ok",
        "series_last": date(2022, 12, 30),
        "conf_rank": 2,
    }
    return {**base, **kw}


def tiers_of(rows: list[dict], settings=SETTINGS) -> pl.DataFrame:
    df = pl.DataFrame(rows, schema_overrides={"conf_rank": pl.Int64, "series_last": pl.Date})
    return assign_tiers(df, settings)


def tier(**kw) -> int:
    return tiers_of([event(0, **kw)])["tier"][0]


def test_a_clean_event_is_tier_1():
    assert tier() == 1


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        ({"vwap": 5.0}, 1),
        ({"vwap": 4.99}, 2),
        ({"market_cap_proxy": 300e6}, 1),
        ({"market_cap_proxy": 299_999_999.0}, 2),
        ({"mkt_adv_20": 2e6}, 1),
        ({"mkt_adv_20": 1_999_999.0}, 2),
        ({"mkt_adv_20": None}, 2),
        ({"conf_rank": 2}, 1),
        ({"conf_rank": 1}, 2),
        ({"conf_rank": None}, 2),
        ({"conf_rank": 3}, 1),
    ],
)
def test_eligibility_boundaries(kw, expected):
    assert tier(**kw) == expected


def test_unmeasured_events_are_tier_3_when_eligible_and_tier_0_otherwise():
    gone = {"price_status": "delisted_or_acquired_likely", "series_last": None, "mkt_adv_20": None}
    assert tier(**gone) == 3
    assert tier(**gone, vwap=2.0) == 0
    assert tier(**gone, market_cap_proxy=100e6) == 0


def test_an_unmeasured_event_is_never_dropped():
    rows = [
        event(0),
        event(1, price_status="went_dark_but_still_filing", series_last=None, mkt_adv_20=None),
        event(2, vwap=1.0),
    ]
    out = tiers_of(rows)
    assert out.height == 3
    assert sorted(out["tier"].to_list()) == [1, 2, 3]


def test_unknown_market_cap_is_excluded_by_default_and_admitted_on_request():
    assert tier(market_cap_proxy=None) == 2
    admit = load_settings(overrides={"universe": {"unknown_market_cap": "admit"}})
    assert tiers_of([event(0, market_cap_proxy=None)], admit)["tier"][0] == 1
    # admitting unknown caps never rescues a failed price or liquidity rule
    assert tiers_of([event(0, market_cap_proxy=None, vwap=3.0)], admit)["tier"][0] == 2
    assert tiers_of([event(0, market_cap_proxy=None, mkt_adv_20=1e6)], admit)["tier"][0] == 2


def test_mapping_confidence_threshold_follows_the_config():
    strict = load_settings(overrides={"universe": {"min_mapping_confidence": "high"}})
    assert tiers_of([event(0, conf_rank=2)], strict)["tier"][0] == 2
    lax = load_settings(overrides={"universe": {"min_mapping_confidence": "low"}})
    assert tiers_of([event(0, conf_rank=1)], lax)["tier"][0] == 1


def test_history_must_span_each_horizon_separately():
    # 2022-06-30 is about 80 sessions after a 2022-03-07 entry
    out = tiers_of([event(0, entry_session=date(2022, 3, 7), series_last=date(2022, 6, 30))])
    assert out["tier"][0] == 1
    assert out["spans_20"][0] and out["spans_60"][0]
    assert not out["spans_120"][0]
    gone = tiers_of([event(1, price_status="x", series_last=None)])
    assert not any(gone[f"spans_{h}"][0] for h in SETTINGS.event_study.horizons)


def test_period_follows_the_configured_splits():
    rows = [
        event(0, entry_session=date(2014, 6, 2)),
        event(1, entry_session=date(2018, 6, 4)),
        event(2, entry_session=date(2022, 6, 1)),
        event(3, entry_session=date(2023, 1, 3)),
    ]
    assert tiers_of(rows)["period"].to_list() == [
        "warmup",
        "development",
        "validation",
        "final_test",
    ]


def test_regime_sits_beside_period():
    rows = [
        event(0, entry_session=date(2018, 6, 4)),
        event(1, entry_session=date(2020, 3, 2)),
        event(2, entry_session=date(2022, 6, 1)),
        event(3, entry_session=date(2024, 6, 3)),
    ]
    out = tiers_of(rows)
    assert out["regime"].to_list() == [
        "pre_covid_late_cycle",
        "covid_crash",
        "rate_hike_correction",
        "ai_tech_bull",
    ]


def test_ticker_confidence_takes_the_best_rank_per_security_and_symbol():
    ident = pl.DataFrame(
        {
            "security_id": ["s1", "s1", "s2", "s3"],
            "id_type": ["ticker", "ticker", "ticker", "cusip"],
            "value": ["AAA", "AAA", "BBB", "XXX"],
            "confidence": ["low", "medium", "low", "high"],
        }
    )
    out = {
        (r["security_id"], r["symbol_used"]): r["conf_rank"]
        for r in ticker_confidence(ident).iter_rows(named=True)
    }
    assert out == {("s1", "AAA"): 2, ("s2", "BBB"): 1}


def test_waterfall_and_coverage_shares():
    rows = [
        event(0),
        event(1, vwap=2.0),
        event(2, market_cap_proxy=None),
        event(3, price_status="delisted_or_acquired_likely", series_last=None, mkt_adv_20=None),
        event(4, mkt_adv_20=1e6),
    ]
    out = tiers_of(rows)
    wf = waterfall(out).filter(pl.col("direction") == "purchase")
    counts = dict(zip(wf["step"].to_list(), wf["events"].to_list(), strict=True))
    steps = list(counts)
    assert [counts[s] for s in steps] == [5, 4, 3, 2, 1, 1]
    cov = eligible_coverage(out).row(0, named=True)
    assert cov["eligible"] == 3
    assert cov["covered_share"] == pytest.approx(2 / 3)
    assert cov["tier1_share"] == pytest.approx(1 / 3)


def test_tier3_stress_blends_measured_edge_with_the_assumed_unmeasured_return():
    rows = [event(i) for i in range(6)] + [
        event(i, price_status="went_dark_but_still_filing", series_last=None, mkt_adv_20=None)
        for i in range(6, 8)
    ]
    tiers = tiers_of(rows)
    events = pl.DataFrame(
        {
            "direction": ["purchase"] * 6,
            "pit_eligible": [True] * 6,
            "exc_60": [0.04, 0.02, 0.0, 0.06, 0.04, 0.02],
        }
    )
    out = tier3_stress(tiers, events, [60], assumed_return=-0.30).row(0, named=True)
    assert out["eligible_events"] == 8
    assert out["measured_share"] == pytest.approx(0.75)
    assert out["measured_edge"] == pytest.approx(0.03)
    assert out["blended_+0.00"] == pytest.approx(0.0225)
    assert out["blended_-0.05"] == pytest.approx(0.0225 - 0.0125)
    assert out["blended_-0.30"] == pytest.approx(0.0225 - 0.075)
    # blended edge is zero exactly at the break-even unmeasured return
    be = out["break_even_unmeasured"]
    assert 0.75 * 0.03 + 0.25 * be == pytest.approx(0.0)
