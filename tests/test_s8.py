"""S8 combined ranking: feature score, gate, and development-only weight application."""

from datetime import UTC, date, datetime, timedelta

import polars as pl

from insider_whales.strategies.base import SIGNAL_SCHEMA
from insider_whales.strategies.combined import FEATURE_NAMES, CombinedBuying, feature_frame
from insider_whales.strategies.registry import build_strategy

T0 = datetime(2018, 3, 5, 14, 0, tzinfo=UTC)

WEIGHTS = {
    "means": {n: 0.0 for n in FEATURE_NAMES},
    "scales": {n: 1.0 for n in FEATURE_NAMES},
    "weights": {
        "log_value": 0.01,
        "ownership": 0.02,
        "cluster_size": 0.03,
        "unusualness": 0.02,
        "executive": 0.01,
        "drawdown": 0.02,
        "prior_perf": 0.01,
        "fcf_health": 0.01,
        "conflict_sales": -0.02,
    },
    "intercept": 0.0,
    "min_score": 0.0,
    "min_value": 100_000,
    "holding_days": 60,
}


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
        "hist_median_value": 40_000.0,
        "hist_mean_signed_return": 0.05,
        "n_buyers_14d": 2,
        "sell_value_14d": 0.0,
        "mkt_drawdown_252": -0.25,
        "free_cash_flow": 1_000_000.0,
    }
    return {**base, **kw}


def view(*rows: dict) -> pl.DataFrame:
    return pl.DataFrame(list(rows), infer_schema_length=None).with_columns(
        pl.col("available_at").cast(pl.Datetime("us", "UTC"))
    )


def test_feature_frame_has_expected_columns():
    framed = feature_frame(view(ev(0)))
    for name in FEATURE_NAMES:
        assert name in framed.columns
    assert framed["executive"][0] == 1.0
    assert framed["drawdown"][0] == 0.25
    assert framed["fcf_health"][0] == 1.0


def test_s8_keeps_positive_score_purchases_and_explains():
    strat = CombinedBuying("S8_test", WEIGHTS)
    out = strat.generate(
        view(
            ev(0),
            ev(1, total_value=50_000.0),  # below min_value
            ev(2, trans_code="S"),  # sale
            ev(3, trader_type="routine"),
        )
    )
    assert dict(out.schema) == SIGNAL_SCHEMA
    assert out.height == 1
    assert out["event_id"][0] == "e0000"
    assert out["score"][0] >= 0
    assert '"score":' in out["explanation"][0]


def test_s8_min_score_filters():
    high_bar = {**WEIGHTS, "min_score": 1e9}
    out = CombinedBuying("S8_test", high_bar).generate(view(ev(0)))
    assert out.height == 0


def test_registry_builds_s8_with_inline_weights():
    strat = build_strategy("S8_combined_signal", {"kind": "S8", **WEIGHTS})
    assert strat.kind == "S8"
    assert strat.generate(view(ev(0))).height == 1
