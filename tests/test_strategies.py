"""Strategy interface and S0-S3: thresholds, point-in-time behaviour, universe and guards."""

from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from insider_whales.config import load_settings
from insider_whales.guards import LockedSplitError, require_split_open
from insider_whales.strategies.base import SIGNAL_SCHEMA
from insider_whales.strategies.buying import (
    ClusterBuying,
    MeaningfulBuying,
    NaiveBuying,
    OpportunisticBuying,
)
from insider_whales.strategies.engine import generate_for_split
from insider_whales.strategies.registry import build_strategies, build_strategy, kind_of

SETTINGS = load_settings()
T0 = datetime(2018, 3, 5, 14, 0, tzinfo=UTC)


def ev(i: int, **kw) -> dict:
    base = {
        "event_id": f"e{i:04d}",
        "issuer_cik": "c1",
        "security_id": "c1:COMMON",
        "symbol": "AAA",
        "trans_code": "P",
        "available_at": T0 + timedelta(days=i),
        "entry_session": date(2018, 3, 6) + timedelta(days=i),
        "total_value": 150_000.0,
        "plan_status": "unknown",
        "is_officer": True,
        "is_director": False,
        "role_norm": "CEO",
        "pct_holdings_change": 0.10,
        "is_new_position": False,
        "trader_type": "opportunistic",
        "n_purchases_12m": 0,
        "hist_median_value": 40_000.0,
        "n_buyers_14d": 1,
        "buy_value_14d": 150_000.0,
        "n_buying_officers_14d": 1,
        "n_buying_directors_14d": 0,
        "tier": 1,
        "spans_60": True,
        "spans_120": True,
    }
    return {**base, **kw}


def view(*rows: dict) -> pl.DataFrame:
    return pl.DataFrame(list(rows), infer_schema_length=None).with_columns(
        pl.col("available_at").cast(pl.Datetime("us", "UTC"))
    )


def ids(signals: pl.DataFrame) -> list[str]:
    return signals["event_id"].to_list()


def s(kind, **params):
    return build_strategy(f"{kind}_test", {"holding_days": 60, **params}, SETTINGS)


def test_signals_have_the_documented_schema_and_an_explanation():
    out = s("S0").generate(view(ev(0)))
    assert dict(out.schema) == SIGNAL_SCHEMA
    assert out["signal_id"][0] == "S0_test:e0000"
    assert out["decision_ts"][0] == T0
    assert '"value":150000' in out["explanation"][0].replace(".0", "")
    assert out["side"][0] == "long"


def test_s0_threshold_is_inclusive_and_only_purchases_count():
    v = view(
        ev(0, total_value=25_000.0),
        ev(1, total_value=24_999.99),
        ev(2, trans_code="S", total_value=1e6),
    )
    assert ids(s("S0").generate(v)) == ["e0000"]
    assert ids(s("S0", min_value=24_999).generate(v)) == ["e0000", "e0001"]


def test_s1_needs_value_ownership_role_and_a_non_scheduled_non_routine_buyer():
    v = view(
        ev(0),
        ev(1, total_value=99_999.0),
        ev(2, pct_holdings_change=0.0499),
        ev(3, pct_holdings_change=0.05),
        ev(4, pct_holdings_change=None),
        ev(5, pct_holdings_change=None, is_new_position=True),
        ev(6, is_officer=False, is_director=False, role_norm="TenPct"),
        ev(7, is_officer=False, is_director=True, role_norm="Director"),
        ev(8, plan_status="scheduled"),
        ev(9, trader_type="routine"),
        ev(10, trader_type="unclassified"),
    )
    assert ids(s("S1").generate(v)) == [f"e{i:04d}" for i in (0, 3, 5, 7, 10)]
    assert ids(s("S1", allow_new_position=False).generate(v)) == [
        f"e{i:04d}" for i in (0, 3, 7, 10)
    ]
    # the strict discretionary-only variant needs an explicit negative, absent before 2023
    assert s("S1", plan_status="discretionary_only").generate(v).height == 0
    assert ids(
        s("S1", plan_status="discretionary_only").generate(
            view(ev(0, plan_status="not_scheduled_reported"))
        )
    ) == ["e0000"]


def cluster_view():
    """Insider A buys alone; B joins three days later; C joins later still."""
    return view(
        ev(0, issuer_cik="x", n_buyers_14d=1, buy_value_14d=150_000.0),
        ev(
            3,
            issuer_cik="x",
            n_buyers_14d=2,
            buy_value_14d=300_000.0,
            is_officer=False,
            is_director=True,
            n_buying_officers_14d=1,
            n_buying_directors_14d=1,
        ),
        ev(
            5,
            issuer_cik="x",
            n_buyers_14d=3,
            buy_value_14d=450_000.0,
            n_buying_officers_14d=1,
            n_buying_directors_14d=2,
        ),
    )


def test_s2_fires_at_the_second_disclosure_not_the_first_or_the_trade_dates():
    out = s("S2").generate(cluster_view())
    assert ids(out) == ["e0003"]
    assert out["decision_ts"][0] == T0 + timedelta(days=3)
    assert out["n_events"][0] == 2
    assert out["score"][0] == 300_000.0


def test_s2_fires_once_per_window_and_again_after_it():
    rows = [
        *cluster_view().to_dicts(),
        ev(40, issuer_cik="x", n_buyers_14d=2, buy_value_14d=500_000.0),
    ]
    out = s("S2").generate(view(*rows))
    assert ids(out) == ["e0003", "e0040"]


def test_s2_needs_value_two_insiders_and_an_executive():
    v = view(
        ev(0, n_buyers_14d=2, buy_value_14d=249_999.0),
        ev(
            1,
            issuer_cik="b",
            n_buyers_14d=2,
            buy_value_14d=300_000.0,
            n_buying_officers_14d=0,
            n_buying_directors_14d=0,
        ),
        ev(2, issuer_cik="c", n_buyers_14d=1, buy_value_14d=900_000.0),
        ev(3, issuer_cik="d", n_buyers_14d=2, buy_value_14d=300_000.0),
    )
    assert ids(s("S2").generate(v)) == ["e0003"]
    assert ids(s("S2", require_officer_or_director=False).generate(v)) == ["e0001", "e0003"]
    assert ids(s("S2", min_independent_insiders=3).generate(v)) == []


def test_s2_window_parameter_selects_the_matching_cluster_columns():
    v = view(
        ev(
            0,
            n_buyers_7d=2,
            buy_value_7d=300_000.0,
            n_buying_officers_7d=1,
            n_buying_directors_7d=0,
        )
    )
    assert ids(s("S2", window_calendar_days=7).generate(v)) == ["e0000"]
    with pytest.raises(ValueError, match="needs view columns"):
        s("S2", window_calendar_days=30).generate(v)


def test_s3_requires_no_recent_purchase_or_an_unusually_large_one():
    start = datetime(2012, 1, 1, tzinfo=UTC)
    late = datetime(2014, 6, 1, tzinfo=UTC)
    v = view(
        ev(0, available_at=late),
        ev(1, available_at=late, n_purchases_12m=2, total_value=150_000.0),
        ev(
            2,
            available_at=late,
            n_purchases_12m=2,
            total_value=130_000.0,
            hist_median_value=40_000.0,
        ),
        ev(
            3,
            available_at=late,
            n_purchases_12m=2,
            total_value=119_999.0,
            hist_median_value=40_000.0,
        ),
        ev(4, available_at=late, trader_type="routine"),
        ev(5, available_at=late, plan_status="scheduled"),
        ev(6, available_at=late, total_value=99_000.0),
    )
    strategy = OpportunisticBuying("S3_test", {"holding_days": 60}, history_start=start)
    assert ids(strategy.generate(v)) == ["e0000", "e0001", "e0002"]


def test_s3_needs_enough_history_before_the_first_disclosure_can_count():
    start = datetime(2012, 1, 1, tzinfo=UTC)
    v = view(
        ev(0, available_at=datetime(2012, 6, 1, tzinfo=UTC)),
        ev(1, available_at=datetime(2013, 1, 15, tzinfo=UTC)),
    )
    strategy = OpportunisticBuying("S3_test", {"holding_days": 60}, history_start=start)
    assert ids(strategy.generate(v)) == ["e0001"]


def test_s3_classifier_variant_needs_the_opportunistic_label():
    v = view(ev(0, trader_type="unclassified"), ev(1, trader_type="opportunistic"))
    assert ids(s("S3", rule="classifier").generate(v)) == ["e0001"]


@pytest.mark.parametrize("kind", ["S0", "S1", "S2", "S3"])
def test_no_look_ahead_restricting_the_view_equals_filtering_the_signals(kind):
    rows = [
        *cluster_view().to_dicts(),
        *[ev(10 + i, issuer_cik=f"i{i}", total_value=60_000.0 + 50_000 * i) for i in range(6)],
    ]
    v = view(*rows)
    strat = s(kind)
    full = strat.generate(v)
    for cut in (T0 + timedelta(days=4), T0 + timedelta(days=12), T0 + timedelta(days=100)):
        early = strat.generate(v, as_of=cut)
        expected = full.filter(pl.col("decision_ts") <= cut)
        assert early.drop("explanation").equals(expected.drop("explanation"))


def test_changing_a_later_event_never_changes_earlier_signals():
    base = [ev(i, issuer_cik=f"i{i}") for i in range(5)]
    a = s("S1").generate(view(*base, ev(9, issuer_cik="z", total_value=500_000.0)))
    b = s("S1").generate(view(*base, ev(9, issuer_cik="z", total_value=1.0)))
    cutoff = T0 + timedelta(days=8)
    assert a.filter(pl.col("decision_ts") < cutoff).equals(b.filter(pl.col("decision_ts") < cutoff))


def test_engine_keeps_only_tier_1_events_with_enough_history_inside_the_split():
    v = view(
        ev(0),
        ev(1, tier=2),
        ev(2, tier=3),
        ev(3, spans_60=False),
        ev(4, entry_session=date(2021, 3, 1)),
        ev(5, entry_session=date(2020, 12, 15), issuer_cik="late"),
    )
    out = generate_for_split(s("S0"), v, SETTINGS, "development")
    assert ids(out) == ["e0000", "e0005"]
    assert out["tier"].to_list() == [1, 1]
    # the December 2020 entry cannot complete 60 sessions inside the development period
    assert out["horizon_complete"].to_list() == [True, False]
    assert out["exit_session"][0] > out["entry_session"][0]
    both = generate_for_split(s("S0"), v, SETTINGS, "development", tiers=(1, 2))
    assert ids(both) == ["e0000", "e0001", "e0005"]


def test_engine_refuses_locked_splits(tmp_path, monkeypatch):
    # Isolate from a repo `frozen.lock` (Milestone 3 freeze opens final-test for real runs).
    lock = tmp_path / "configs" / "frozen" / "frozen.lock"
    monkeypatch.setattr("insider_whales.guards.FROZEN_LOCK", lock)

    v = view(ev(0, entry_session=date(2023, 3, 1)))
    with pytest.raises(LockedSplitError, match="validation"):
        generate_for_split(s("S0"), v, SETTINGS, "validation")
    with pytest.raises(LockedSplitError, match="final-test"):
        generate_for_split(s("S0"), v, SETTINGS, "final_test", allow_validation=True)

    ok = generate_for_split(
        s("S0"),
        view(ev(0, entry_session=date(2021, 3, 1))),
        SETTINGS,
        "validation",
        allow_validation=True,
    )
    assert ids(ok) == ["e0000"]
    require_split_open("development")
    with pytest.raises(ValueError, match="unknown split"):
        require_split_open("nope")

    # With a lock present, final-test opens; validation still needs an explicit allow.
    lock.parent.mkdir(parents=True)
    lock.write_text("{}")
    require_split_open("final_test")
    with pytest.raises(LockedSplitError, match="validation"):
        require_split_open("validation")


def test_holding_period_must_be_a_horizon_with_a_history_flag():
    with pytest.raises(ValueError, match="spans_17"):
        generate_for_split(s("S0", holding_days=17), view(ev(0)), SETTINGS, "development")


def test_registry_builds_every_configured_strategy():
    names = {x.strategy_id: x for x in build_strategies(SETTINGS)}
    assert {
        "S0_naive_buying",
        "S1_meaningful_buying",
        "S2_cluster_buying",
        "S3_opportunistic_buying",
    } <= set(names)
    assert isinstance(names["S0_naive_buying"], NaiveBuying)
    assert isinstance(names["S1B_discretionary_only"], MeaningfulBuying)
    assert isinstance(names["S2_cluster_buying"], ClusterBuying)
    assert names["S2_cluster_buying"].params["window_calendar_days"] == 14
    assert kind_of("S3B_calendar_classifier", {"kind": "S3"}) == "S3"
    assert [x.strategy_id for x in build_strategies(SETTINGS, ["S0"])] == ["S0_naive_buying"]
    with pytest.raises(KeyError):
        build_strategy("S9_future", {}, SETTINGS)


def test_a_signal_is_a_pure_function_of_the_view():
    v = view(*[ev(i, issuer_cik=f"i{i}") for i in range(20)])
    assert s("S1").generate(v).equals(s("S1").generate(v.reverse()))
