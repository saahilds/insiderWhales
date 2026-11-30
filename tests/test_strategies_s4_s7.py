"""S4-S7: dip buying, high conviction, successful insiders and unusual selling."""

from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from insider_whales.strategies.base import SIGNAL_SCHEMA
from insider_whales.strategies.buying import (
    DipBuying,
    HighConvictionBuying,
    SuccessfulInsiderBuying,
)
from insider_whales.strategies.context import with_purchase_record, with_sale_windows
from insider_whales.strategies.registry import build_strategies
from insider_whales.strategies.selling import NaiveSelling, UnusualSelling
from test_strategies import SETTINGS, T0, ev, ids, s, view


def dip(i: int, **kw) -> dict:
    base = {
        "issuer_cik": f"d{i}",
        "mkt_drawdown_252": -0.30,
        "free_cash_flow": 5e6,
        "revenue_growth": 0.10,
    }
    return ev(i, **{**base, **kw})


def test_s4_needs_a_20_percent_drawdown_and_a_large_unscheduled_purchase():
    v = view(
        dip(0),
        dip(1, mkt_drawdown_252=-0.19),
        dip(2, mkt_drawdown_252=-0.20),
        dip(3, mkt_drawdown_252=None),
        dip(4, total_value=99_999.0),
        dip(5, plan_status="scheduled"),
        dip(6, trans_code="S"),
    )
    assert ids(s("S4", holding_days=120).generate(v)) == ["e0000", "e0002"]
    deeper = s("S4", min_drawdown_from_252d_high=0.25).generate(v)
    assert ids(deeper) == ["e0000"]


def test_s4_variants_add_fundamental_filters_and_missing_data_never_passes():
    v = view(
        dip(0),
        dip(1, free_cash_flow=-1.0),
        dip(2, free_cash_flow=None),
        dip(3, revenue_growth=-0.05),
        dip(4, revenue_growth=None),
    )
    assert ids(s("S4", fundamental_filter="none").generate(v)) == [f"e000{i}" for i in range(5)]
    assert ids(s("S4", fundamental_filter="fcf").generate(v)) == ["e0000", "e0003", "e0004"]
    assert ids(s("S4", fundamental_filter="fcf_growth").generate(v)) == ["e0000"]
    with pytest.raises(ValueError, match="fundamental_filter"):
        s("S4", fundamental_filter="bogus").generate(v)


def test_s4_variants_are_nested():
    v = view(*[dip(i, free_cash_flow=(-1.0 if i % 2 else 1.0)) for i in range(8)])
    a = set(ids(s("S4", fundamental_filter="none").generate(v)))
    b = set(ids(s("S4", fundamental_filter="fcf").generate(v)))
    c = set(ids(s("S4", fundamental_filter="fcf_growth").generate(v)))
    assert c <= b <= a


def test_s5_needs_a_ceo_or_cfo_a_large_purchase_and_a_real_ownership_change():
    v = view(
        ev(0, issuer_cik="a", total_value=250_000.0, role_norm="CEO"),
        ev(1, issuer_cik="b", total_value=250_000.0, role_norm="CFO"),
        ev(2, issuer_cik="c", total_value=249_999.0),
        ev(3, issuer_cik="d", role_norm="Director", total_value=500_000.0),
        ev(4, issuer_cik="e", total_value=300_000.0, pct_holdings_change=0.04),
        ev(
            5, issuer_cik="f", total_value=300_000.0, pct_holdings_change=None, is_new_position=True
        ),
        ev(6, issuer_cik="g", total_value=300_000.0, pct_holdings_change=None),
        ev(7, issuer_cik="h", total_value=300_000.0, plan_status="scheduled"),
    )
    assert ids(s("S5").generate(v)) == ["e0000", "e0001", "e0005"]
    assert ids(s("S5", roles=["ceo"]).generate(v)) == ["e0000", "e0005"]
    assert ids(s("S5", allow_new_position=False).generate(v)) == ["e0000", "e0001"]


def study_row(i: int, group: str, avail: datetime, exit_: date, excess: float | None) -> dict:
    return {
        "event_id": f"h{i:03d}",
        "insider_group_id": group,
        "available_at": avail,
        "direction": "purchase",
        "mkt_60": excess,
        "exit_date_60": exit_,
    }


def history(group: str, excesses: list[float | None], start: int = 0) -> list[dict]:
    t = datetime(2016, 1, 4, 15, 0, tzinfo=UTC)
    rows = []
    for k, x in enumerate(excesses):
        avail = t + timedelta(days=100 * k)
        rows.append(study_row(start + k, group, avail, (avail + timedelta(days=90)).date(), x))
    return rows


def study_frame(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows).with_columns(pl.col("available_at").cast(pl.Datetime("us", "UTC")))


def now_event(i: int, group: str, avail: datetime) -> dict:
    return {
        "event_id": f"n{i:03d}",
        "insider_group_id": group,
        "available_at": avail,
        "trans_code": "P",
    }


def events_frame(*rows: dict) -> pl.DataFrame:
    return pl.DataFrame(list(rows)).with_columns(
        pl.col("available_at").cast(pl.Datetime("us", "UTC"))
    )


def test_purchase_record_counts_only_trades_whose_holding_period_had_ended():
    study = study_frame(history("A", [0.10, 0.20, -0.05, 0.15, 0.05, 0.40]))
    # purchases are 100 days apart and complete 90 days later; the sixth began 2016-04-... + 500d
    sixth_done = datetime(2016, 1, 4, 15, tzinfo=UTC) + timedelta(days=500 + 90)
    before = sixth_done - timedelta(days=1)
    after = sixth_done + timedelta(days=1)
    out = with_purchase_record(
        events_frame(now_event(0, "A", before), now_event(1, "A", after), now_event(2, "B", after)),
        study,
    ).sort("event_id")
    assert out["pr_n_completed"].to_list() == [5, 6, 0]
    assert out["pr_mean_excess"][0] == pytest.approx((0.10 + 0.20 - 0.05 + 0.15 + 0.05) / 5)
    assert out["pr_mean_excess"][1] == pytest.approx(0.85 / 6)
    assert out["pr_mean_excess"][2] is None
    # the population mean is over everyone's completed purchases before the date
    assert out["pr_population_mean"][0] == pytest.approx(0.45 / 5)
    assert out["pr_population_mean"][1] == pytest.approx(0.85 / 6)


def test_purchase_record_never_counts_the_event_itself_or_later_disclosures():
    rows = history("A", [0.1, 0.2, 0.3])
    study = study_frame(rows)
    mid = rows[1]["available_at"] + timedelta(days=100)
    out = with_purchase_record(
        events_frame(now_event(0, "A", rows[1]["available_at"]), now_event(1, "A", mid)), study
    ).sort("event_id")
    assert out["pr_n_completed"][0] == 1
    assert out["pr_n_completed"][1] == 2


def test_purchase_record_ignores_unfinished_unpriced_and_sales():
    rows = [
        *history("A", [0.10, None]),
        {**study_row(50, "A", datetime(2016, 1, 5, tzinfo=UTC), date(2016, 3, 1), 0.9)},
        {
            **study_row(51, "A", datetime(2016, 1, 6, tzinfo=UTC), date(2016, 3, 1), 0.9),
            "direction": "sale",
        },
    ]
    study = study_frame(rows)
    late = datetime(2018, 1, 1, tzinfo=UTC)
    out = with_purchase_record(events_frame(now_event(0, "A", late)), study)
    assert out["pr_n_completed"][0] == 2  # h000 and the early 0.9 purchase; not the sale or null
    assert out["pr_mean_excess"][0] == pytest.approx((0.10 + 0.9) / 2)


def test_purchase_record_without_a_study_is_empty():
    out = with_purchase_record(events_frame(now_event(0, "A", T0)), None)
    assert out["pr_n_completed"][0] == 0
    assert out["pr_mean_excess"][0] is None


def test_purchase_record_is_unchanged_by_data_that_arrives_later():
    study = study_frame(history("A", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]))
    base = datetime(2016, 1, 4, 15, tzinfo=UTC) + timedelta(days=500)
    events = events_frame(*[now_event(i, "A", base + timedelta(days=30 * i)) for i in range(20)])
    full = with_purchase_record(events, study)
    cut = base + timedelta(days=30 * 7)
    early = with_purchase_record(
        events.filter(pl.col("available_at") <= cut),
        study.filter(pl.col("exit_date_60") < cut.date()),
    )
    cols = ["event_id", "pr_n_completed", "pr_mean_excess", "pr_population_mean"]
    expected = full.filter(pl.col("available_at") <= cut).select(cols).sort("event_id")
    assert early.select(cols).sort("event_id").equals(expected)


def test_s6_requires_five_completed_purchases_and_beating_the_population():
    def row(i, n, mean, pop, **kw):
        return ev(
            i,
            issuer_cik=f"s{i}",
            pr_n_completed=n,
            pr_mean_excess=mean,
            pr_population_mean=pop,
            **kw,
        )

    v = view(
        row(0, 5, 0.05, 0.01),
        row(1, 4, 0.20, 0.01),
        row(2, 8, -0.01, 0.01),
        row(3, 8, 0.005, 0.01),
        row(4, 0, None, None),
        row(5, 6, 0.04, 0.01, total_value=24_999.0),
        row(6, 6, 0.04, 0.01, plan_status="scheduled"),
        row(7, 6, 0.04, 0.01, trans_code="S"),
    )
    assert ids(s("S6").generate(v)) == ["e0000"]
    assert ids(s("S6", min_completed_purchases=4).generate(v)) == ["e0000", "e0001"]
    assert ids(s("S6", min_completed_purchases=9).generate(v)) == []


def test_s6_shrinks_toward_the_population_mean():
    v = view(
        ev(0, pr_n_completed=5, pr_mean_excess=0.10, pr_population_mean=0.0),
        ev(1, issuer_cik="b", pr_n_completed=50, pr_mean_excess=0.10, pr_population_mean=0.0),
    )
    out = s("S6", shrinkage_strength=10).generate(v).sort("event_id")
    assert out["score"].to_list() == pytest.approx([5 * 0.10 / 15, 50 * 0.10 / 60])
    assert out["n_events"].to_list() == [5, 50]
    raw = s("S6", shrinkage=False).generate(v).sort("event_id")
    assert raw["score"].to_list() == pytest.approx([0.10, 0.10])


def sale(i: int, group: str, **kw) -> dict:
    return {
        "event_id": f"x{i:03d}",
        "issuer_cik": kw.pop("issuer_cik", "c1"),
        "insider_group_id": group,
        "available_at": T0 + timedelta(days=kw.pop("day", i)),
        "trans_code": "S",
        "plan_status": "unknown",
        "trader_type": "opportunistic",
        "total_value": 300_000.0,
        "pct_holdings_change": -0.30,
        "n_sales_12m": 0,
        "hist_median_value": 50_000.0,
        **kw,
    }


def sales_frame(*rows: dict) -> pl.DataFrame:
    return pl.DataFrame(list(rows), infer_schema_length=None).with_columns(
        pl.col("available_at").cast(pl.Datetime("us", "UTC"))
    )


def test_sale_windows_aggregate_earlier_qualifying_sales_by_the_same_issuer():
    f = sales_frame(
        sale(0, "A"),
        sale(1, "B", total_value=250_000.0, pct_holdings_change=-0.02, n_sales_12m=3),
        sale(2, "C", issuer_cik="other"),
        sale(3, "A", day=30),
    )
    out = with_sale_windows(f, windows=(14,)).sort("event_id")
    assert out["sx_n_sellers_14d"].to_list() == [1.0, 2.0, 1.0, 1.0]
    assert out["sx_value_14d"][:2].to_list() == [300_000.0, 550_000.0]
    assert out["sx_min_change_14d"][1] == pytest.approx(-0.30)
    assert out["sx_max_ratio_14d"][1] >= 1e12  # A's first sale in a year is unusual


def test_sale_windows_leave_out_scheduled_routine_and_non_sales():
    f = sales_frame(
        sale(0, "A", plan_status="scheduled"),
        sale(1, "B", trader_type="routine"),
        sale(2, "C", trans_code="P"),
        sale(3, "D"),
    )
    out = with_sale_windows(f, windows=(14,)).sort("event_id")
    assert out["sx_n_sellers_14d"].to_list() == [None, None, None, 1.0]


def test_sale_windows_are_unchanged_by_later_events():
    rows = [sale(i, f"P{i % 3}", day=i * 2) for i in range(12)]
    full = with_sale_windows(sales_frame(*rows), windows=(14,))
    early = with_sale_windows(sales_frame(*rows[:7]), windows=(14,))
    cols = [c for c in full.columns if c.startswith("sx_") or c == "event_id"]
    assert (
        full.filter(pl.col("event_id").is_in(early["event_id"].implode()))
        .select(cols)
        .sort("event_id")
        .equals(early.select(cols).sort("event_id"))
    )


def s7_view(rows: list[dict], **extra) -> pl.DataFrame:
    base = ev(0)
    out = []
    for r in with_sale_windows(sales_frame(*rows)).to_dicts():
        out.append({**base, **r, "event_id": r["event_id"], "role_norm": "CEO", **extra})
    return view(*out)


def test_s7_fires_when_the_cluster_is_complete_not_at_the_first_sale():
    v = s7_view([sale(0, "A", total_value=300_000.0), sale(1, "B", total_value=300_000.0)])
    out = s("S7").generate(v)
    assert ids(out) == ["x001"]
    assert out["side"][0] == "sell"
    assert out["n_events"][0] == 2
    assert dict(out.schema) == SIGNAL_SCHEMA


def test_s7_needs_two_insiders_value_a_real_reduction_and_an_unusual_sale():
    def case(**second):
        return s7_view([sale(0, "A"), sale(1, "B", **second)])

    assert ids(s("S7").generate(case())) == ["x001"]
    assert ids(s("S7").generate(s7_view([sale(0, "A"), sale(1, "A")]))) == []
    assert ids(s("S7").generate(s7_view([sale(0, "A", total_value=800_000.0)]))) == []
    small = s7_view([sale(0, "A", total_value=100_000.0), sale(1, "B", total_value=100_000.0)])
    assert ids(s("S7").generate(small)) == []
    tiny_cut = s7_view(
        [
            sale(0, "A", pct_holdings_change=-0.02),
            sale(1, "B", pct_holdings_change=-0.02),
        ]
    )
    assert ids(s("S7").generate(tiny_cut)) == []
    usual = s7_view(
        [
            sale(0, "A", n_sales_12m=4, total_value=300_000.0, hist_median_value=290_000.0),
            sale(1, "B", n_sales_12m=4, total_value=300_000.0, hist_median_value=290_000.0),
        ]
    )
    assert ids(s("S7").generate(usual)) == []
    one_big = s7_view(
        [
            sale(0, "A", n_sales_12m=4, hist_median_value=290_000.0),
            sale(1, "B", n_sales_12m=4, hist_median_value=50_000.0),
        ]
    )
    assert ids(s("S7").generate(one_big)) == ["x001"]


def test_s7_ignores_scheduled_and_routine_sellers_and_respects_the_window():
    scheduled = s7_view([sale(0, "A"), sale(1, "B", plan_status="scheduled")])
    assert ids(s("S7").generate(scheduled)) == []
    routine = s7_view([sale(0, "A"), sale(1, "B", trader_type="routine")])
    assert ids(s("S7").generate(routine)) == []
    late = s7_view([sale(0, "A"), sale(1, "B", day=20)])
    assert ids(s("S7").generate(late)) == []
    assert ids(s("S7", window_calendar_days=30).generate(late)) == ["x001"]


def test_s7_fires_once_per_window():
    rows = [sale(i, f"P{i}", day=i) for i in range(6)]
    assert ids(s("S7").generate(s7_view(rows))) == ["x001"]
    rows = [sale(0, "A"), sale(1, "B"), sale(2, "C", day=40), sale(3, "D", day=41)]
    assert ids(s("S7").generate(s7_view(rows))) == ["x001", "x003"]


def test_naive_selling_baseline_fires_on_any_sale_of_enough_value():
    v = view(
        ev(0, trans_code="S", total_value=25_000.0),
        ev(1, trans_code="S", total_value=24_999.0, issuer_cik="b"),
        ev(2, trans_code="P", issuer_cik="c"),
        ev(3, trans_code="S", plan_status="scheduled", issuer_cik="d"),
    )
    out = build_strategies(SETTINGS, ["S7N"])[0].generate(v)
    assert ids(out) == ["e0000", "e0003"]
    assert set(out["side"]) == {"sell"}


@pytest.mark.parametrize("kind", ["S4", "S5", "S6"])
def test_no_look_ahead_for_s4_s6(kind):
    rows = [
        dip(i, total_value=300_000.0, pr_n_completed=6, pr_mean_excess=0.05, pr_population_mean=0.0)
        for i in range(10)
    ]
    v = view(*rows)
    strat = s(kind)
    full = strat.generate(v)
    assert full.height > 0
    for cut in (T0 + timedelta(days=3), T0 + timedelta(days=7)):
        early = strat.generate(v, as_of=cut)
        expected = full.filter(pl.col("decision_ts") <= cut)
        assert early.drop("explanation").equals(expected.drop("explanation"))


def test_no_look_ahead_for_s7():
    rows = [sale(i, f"P{i % 4}", day=i) for i in range(16)]
    v = s7_view(rows)
    full = s("S7").generate(v)
    assert full.height > 0
    for day in (3, 9):
        cut = T0 + timedelta(days=day)
        early = s("S7").generate(v, as_of=cut)
        assert early.drop("explanation").equals(
            full.filter(pl.col("decision_ts") <= cut).drop("explanation")
        )


def test_registry_builds_s4_to_s7_and_each_variant():
    names = {x.strategy_id: x for x in build_strategies(SETTINGS)}
    assert isinstance(names["S4A_no_fundamental_filter"], DipBuying)
    assert names["S4B_positive_fcf"].params["fundamental_filter"] == "fcf"
    assert names["S4C_positive_fcf_and_revenue_growth"].holding_days == 120
    assert isinstance(names["S5_high_conviction"], HighConvictionBuying)
    assert isinstance(names["S6_successful_insiders"], SuccessfulInsiderBuying)
    assert isinstance(names["S7_unusual_selling"], UnusualSelling)
    assert isinstance(names["S7N_naive_selling"], NaiveSelling)
    assert names["S6_successful_insiders"].params["min_completed_purchases"] == 5
    assert "short_exploratory" in names["S7_unusual_selling"].params["uses"]
    assert [x.strategy_id for x in build_strategies(SETTINGS, ["S7"])] == ["S7_unusual_selling"]
