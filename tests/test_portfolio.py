"""Portfolio simulator: costs, cash sizing, exposure limits, splits (T9/T14/T15/T16)."""

from datetime import date, timedelta

import polars as pl
import pytest

from insider_whales.backtesting.execution import (
    CostModel,
    fill_price,
    net_round_trip_return,
)
from insider_whales.backtesting.portfolio import PortfolioSimulator, SimConfig
from insider_whales.backtesting.risk import (
    PortfolioSnapshot,
    RiskLimits,
    reject_adv_participation,
    reject_max_positions,
    reject_position_weight,
    reject_sector_weight,
)

# --- helpers -------------------------------------------------------------------------------


def sessions(start: date, n: int) -> list[date]:
    """n weekdays starting at `start` (enough for short synthetic paths)."""
    out: list[date] = []
    d = start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def flat_prices(
    security_id: str,
    days: list[date],
    *,
    open_=100.0,
    close=100.0,
    high=None,
    low=None,
    split_day: date | None = None,
    split_ratio: float = 1.0,
) -> pl.DataFrame:
    rows = []
    o, c = open_, close
    for d in days:
        if split_day is not None and d == split_day:
            o /= split_ratio
            c /= split_ratio
        hi = high if high is not None else max(o, c) * 1.01
        lo = low if low is not None else min(o, c) * 0.99
        # After a split, subsequent days keep the post-split level.
        rows.append(
            {
                "security_id": security_id,
                "date": d,
                "open": o,
                "high": hi if high is None else (high if d != split_day else hi),
                "low": lo if low is None else (low if d != split_day else lo),
                "close": c,
            }
        )
    return pl.DataFrame(rows)


def rising_prices(security_id: str, days: list[date], start: float = 100.0, step: float = 1.0):
    rows = []
    px = start
    for d in days:
        rows.append(
            {
                "security_id": security_id,
                "date": d,
                "open": px,
                "high": px + abs(step) + 1,
                "low": px - abs(step) - 1,
                "close": px + step,
            }
        )
        px += step
    return pl.DataFrame(rows)


def signal(
    *,
    sid: str = "s1",
    issuer: str = "c1",
    security: str = "c1:COMMON",
    symbol: str = "AAA",
    entry: date,
    exit: date,
    score: float = 1.0,
    strategy: str = "S0_test",
) -> dict:
    return {
        "signal_id": sid,
        "strategy": strategy,
        "issuer_cik": issuer,
        "security_id": security,
        "symbol": symbol,
        "entry_session": entry,
        "exit_session": exit,
        "score": score,
        "side": "long",
        "holding_days": 5,
    }


def signals(*rows: dict) -> pl.DataFrame:
    return pl.DataFrame(list(rows))


# --- T14: costs reduce returns correctly ---------------------------------------------------


def test_t14_fill_price_splits_round_trip_evenly():
    # 25 bps round trip → 12.5 bps each way.
    buy = fill_price(100.0, "buy", one_way_bps=12.5)
    sell = fill_price(100.0, "sell", one_way_bps=12.5)
    assert buy == pytest.approx(100.125)
    assert sell == pytest.approx(99.875)


def test_t14_known_path_net_return_matches_hand_calculation():
    # Entry bar 100, exit bar 110, 25 bps round trip, no slippage.
    # buy = 100 * 1.00125 = 100.125; sell = 110 * 0.99875 = 109.8625
    # net = 109.8625 / 100.125 - 1
    expected = (110.0 * (1 - 0.00125)) / (100.0 * (1 + 0.00125)) - 1.0
    assert net_round_trip_return(100.0, 110.0, round_trip_bps=25.0) == pytest.approx(expected)
    assert expected == pytest.approx(0.09725343320848934)


def test_t14_portfolio_costs_match_one_share_round_trip():
    days = sessions(date(2018, 1, 2), 10)
    entry, exit_ = days[0], days[5]
    # Force exactly 1 share: capital 100k, weight 5% → $5k, price $5000 → 1 share.
    prices = flat_prices("c1:COMMON", days, open_=5000.0, close=5500.0)
    # Make exit day close 5500, entry open 5000; keep other days at 5000/5000 then jump.
    prices = prices.with_columns(
        pl.when(pl.col("date") == exit_)
        .then(5500.0)
        .when(pl.col("date") == entry)
        .then(5000.0)
        .otherwise(5000.0)
        .alias("close"),
        pl.lit(5000.0).alias("open"),
    )
    cfg = SimConfig(
        initial_capital=100_000.0,
        target_position_weight=0.05,
        cost=CostModel(25.0),
        limits=RiskLimits(max_positions=20, max_position_weight=1.0, max_sector_weight=1.0),
    )
    result = PortfolioSimulator(cfg).run(
        signals(signal(entry=entry, exit=exit_, security="c1:COMMON")),
        prices,
    )
    buys = result.trades.filter(pl.col("side") == "buy")
    sells = result.trades.filter(pl.col("side") == "sell")
    assert buys.height == 1 and sells.height == 1
    assert buys["shares"][0] == 1.0
    buy_fill = buys["fill_price"][0]
    sell_fill = sells["fill_price"][0]
    assert buy_fill == pytest.approx(5000.0 * 1.00125)
    assert sell_fill == pytest.approx(5500.0 * 0.99875)
    # Cash path: start 100000 - buy_fill + sell_fill
    expected_cash = 100_000.0 - buy_fill + sell_fill
    assert result.equity_curve["cash"][-1] == pytest.approx(expected_cash)
    assert result.summary["total_costs"] == pytest.approx(
        abs(1.0 * (buy_fill - 5000.0)) + abs(1.0 * (5500.0 - sell_fill))
    )


# --- T15: sizing cannot exceed cash --------------------------------------------------------


def test_t15_more_signals_than_cash_rejects_excess_and_cash_never_negative():
    days = sessions(date(2018, 1, 2), 8)
    entry, exit_ = days[0], days[5]
    # Three issuers at $100; target 5% of 10k = $500 → 5 shares each = $1500+, but only
    # enough cash for a few after costs. Use tiny capital so the third must be rejected.
    capital = 1_000.0
    secs = [f"c{i}:COMMON" for i in range(3)]
    prices = pl.concat([flat_prices(s, days, open_=100.0, close=100.0) for s in secs])
    sigs = signals(
        *[
            signal(
                sid=f"s{i}",
                issuer=f"c{i}",
                security=secs[i],
                symbol=f"S{i}",
                entry=entry,
                exit=exit_,
                score=10.0 - i,  # higher score first
            )
            for i in range(3)
        ]
    )
    cfg = SimConfig(
        initial_capital=capital,
        target_position_weight=0.5,  # try to put half equity into each → will exhaust cash
        cost=CostModel(25.0),
        limits=RiskLimits(
            max_positions=20,
            max_position_weight=1.0,
            max_sector_weight=1.0,
            max_adv_participation=1.0,
        ),
    )
    result = PortfolioSimulator(cfg).run(sigs, prices)
    assert result.summary["n_buys"] >= 1
    assert result.summary["n_rejections"] >= 1
    assert (result.equity_curve["cash"] >= -1e-6).all()
    # Whole shares only: every buy is an integer share count.
    buys = result.trades.filter(pl.col("side") == "buy")
    assert all(float(s).is_integer() for s in buys["shares"].to_list())
    reasons = set(result.rejections["reason"].to_list())
    assert reasons & {"insufficient_cash", "size_rounds_to_zero", "max_position_weight"}


def test_t15_whole_shares_only_by_default():
    days = sessions(date(2018, 1, 2), 6)
    entry, exit_ = days[0], days[4]
    # 5% of 100k = 5000; price 75 → floor 66 shares.
    prices = flat_prices("c1:COMMON", days, open_=75.0, close=75.0)
    cfg = SimConfig(allow_fractional_shares=False, cost=CostModel(0.0))
    result = PortfolioSimulator(cfg).run(signals(signal(entry=entry, exit=exit_)), prices)
    assert result.trades.filter(pl.col("side") == "buy")["shares"][0] == 66.0


# --- T16: exposure respects limits ---------------------------------------------------------


def test_t16_max_positions_at_boundary():
    limits = RiskLimits(max_positions=2)
    snap = PortfolioSnapshot(
        equity=100_000, n_positions=2, position_value=0, sector_value=0, cash=50_000
    )
    assert reject_max_positions(limits, snap, is_new=True) == "max_positions"
    assert reject_max_positions(limits, snap, is_new=False) is None


def test_t16_position_and_sector_caps_at_boundary():
    limits = RiskLimits(max_position_weight=0.05, max_sector_weight=0.25)
    snap = PortfolioSnapshot(
        equity=100_000, n_positions=1, position_value=4_000, sector_value=20_000, cash=50_000
    )
    # Adding 1,001 pushes position over 5%.
    assert reject_position_weight(limits, snap, 1_001) == "max_position_weight"
    assert reject_position_weight(limits, snap, 1_000) is None
    # Sector already at 20%; +5,001 → over 25%.
    assert reject_sector_weight(limits, snap, 5_001) == "max_sector_weight"
    assert reject_sector_weight(limits, snap, 5_000) is None


def test_t16_adv_participation_at_boundary():
    limits = RiskLimits(max_adv_participation=0.01)
    assert reject_adv_participation(limits, 10_000, 1_000_000) is None
    assert reject_adv_participation(limits, 10_000.01, 1_000_000) == "max_adv_participation"
    assert reject_adv_participation(limits, 10_000, None) is None


def test_t16_simulator_enforces_max_positions_and_sector():
    days = sessions(date(2018, 1, 2), 8)
    entry, exit_ = days[0], days[5]
    # Four issuers, two sectors; max_positions=2 should reject the 3rd and 4th.
    prices = pl.concat(
        [
            flat_prices("c1:COMMON", days, open_=100.0, close=100.0),
            flat_prices("c2:COMMON", days, open_=100.0, close=100.0),
            flat_prices("c3:COMMON", days, open_=100.0, close=100.0),
            flat_prices("c4:COMMON", days, open_=100.0, close=100.0),
        ]
    )
    sectors = pl.DataFrame(
        {
            "security_id": ["c1:COMMON", "c2:COMMON", "c3:COMMON", "c4:COMMON"],
            "sector": ["XLK", "XLK", "XLF", "XLF"],
        }
    )
    sigs = signals(
        *[
            signal(
                sid=f"s{i}",
                issuer=f"c{i}",
                security=f"c{i}:COMMON",
                symbol=f"S{i}",
                entry=entry,
                exit=exit_,
                score=10.0 - i,
            )
            for i in range(1, 5)
        ]
    )
    cfg = SimConfig(
        initial_capital=100_000.0,
        target_position_weight=0.05,
        cost=CostModel(0.0),
        limits=RiskLimits(
            max_positions=2,
            max_position_weight=0.05,
            max_sector_weight=0.25,
            max_adv_participation=1.0,
        ),
    )
    result = PortfolioSimulator(cfg).run(sigs, prices, sectors=sectors)
    assert result.summary["n_buys"] == 2
    assert "max_positions" in result.rejections["reason"].to_list()


def test_t16_simulator_enforces_adv_cap():
    days = sessions(date(2018, 1, 2), 6)
    entry, exit_ = days[0], days[4]
    prices = flat_prices("c1:COMMON", days, open_=100.0, close=100.0)
    # ADV $10k, 1% participation → max $100 → 1 share; target wants 50 shares.
    adv = pl.DataFrame({"security_id": ["c1:COMMON"], "date": [entry], "adv_dollars": [10_000.0]})
    cfg = SimConfig(
        target_position_weight=0.05,
        cost=CostModel(0.0),
        limits=RiskLimits(
            max_adv_participation=0.01, max_position_weight=1.0, max_sector_weight=1.0
        ),
    )
    result = PortfolioSimulator(cfg).run(signals(signal(entry=entry, exit=exit_)), prices, adv=adv)
    buys = result.trades.filter(pl.col("side") == "buy")
    assert buys.height == 1
    assert buys["shares"][0] == 1.0


# --- T9 integration: hold through split inside the portfolio -------------------------------


def test_t9_portfolio_holds_through_split_and_pnl_matches():
    days = sessions(date(2018, 1, 2), 12)
    entry, split_day, exit_ = days[0], days[3], days[8]
    # Pre-split raw price $100; 10-for-1 split; post-split $10. Exit close $11.
    rows = []
    for d in days:
        if d < split_day:
            o = c = 100.0
        else:
            o = c = 10.0
        if d == exit_:
            c = 11.0
        rows.append(
            {
                "security_id": "c1:COMMON",
                "date": d,
                "open": o if d != entry else 100.0,
                "high": c + 1,
                "low": c - 1,
                "close": c,
            }
        )
    prices = pl.DataFrame(rows)
    actions = pl.DataFrame(
        {
            "security_id": ["c1:COMMON"],
            "ex_date": [split_day],
            "action": ["split"],
            "ratio": [10.0],
            "amount": [None],
        }
    )
    cfg = SimConfig(
        initial_capital=100_000.0,
        target_position_weight=0.05,  # $5k → 50 shares pre-split
        cost=CostModel(0.0),
        limits=RiskLimits(
            max_position_weight=1.0, max_sector_weight=1.0, max_adv_participation=1.0
        ),
    )
    result = PortfolioSimulator(cfg).run(
        signals(signal(entry=entry, exit=exit_)), prices, actions=actions
    )
    buys = result.trades.filter(pl.col("side") == "buy")
    sells = result.trades.filter(pl.col("side") == "sell")
    assert buys["shares"][0] == 50.0
    # After 10:1, 500 shares sold at 11 → 5500; cost basis cash outlay was 5000.
    assert sells["shares"][0] == 500.0
    assert sells["bar_price"][0] == pytest.approx(11.0)
    expected_final = 100_000.0 - 5_000.0 + 500.0 * 11.0
    assert result.equity_curve["equity"][-1] == pytest.approx(expected_final)


# --- exits ---------------------------------------------------------------------------------


def test_fixed_holding_exit_and_stop_loss_exit():
    days = sessions(date(2018, 1, 2), 10)
    entry, exit_ = days[0], days[7]
    # Price path: open 100, then drop so low hits 89 on day 3 (10% stop).
    rows = []
    for i, d in enumerate(days):
        close = 100.0 - i
        rows.append(
            {
                "security_id": "c1:COMMON",
                "date": d,
                "open": 100.0 if i == 0 else close + 1,
                "high": 101.0,
                "low": 89.0 if i == 3 else close - 1,
                "close": 90.0 if i == 3 else close,
            }
        )
    prices = pl.DataFrame(rows)
    stop_cfg = SimConfig(
        exit_rule="stop_loss",
        stop_loss_pct=0.10,
        cost=CostModel(0.0),
        target_position_weight=0.05,
        limits=RiskLimits(
            max_position_weight=1.0, max_sector_weight=1.0, max_adv_participation=1.0
        ),
    )
    stopped = PortfolioSimulator(stop_cfg).run(signals(signal(entry=entry, exit=exit_)), prices)
    sell = stopped.trades.filter(pl.col("side") == "sell")
    assert sell.height == 1
    assert sell["reason"][0] == "stop_loss"
    assert sell["session"][0] == days[3]


def test_duplicate_issuer_same_day_keeps_highest_score():
    days = sessions(date(2018, 1, 2), 6)
    entry, exit_ = days[0], days[4]
    prices = flat_prices("c1:COMMON", days, open_=100.0, close=100.0)
    sigs = signals(
        signal(sid="low", entry=entry, exit=exit_, score=1.0),
        signal(sid="high", entry=entry, exit=exit_, score=9.0),
    )
    cfg = SimConfig(cost=CostModel(0.0))
    result = PortfolioSimulator(cfg).run(sigs, prices)
    buys = result.trades.filter(pl.col("side") == "buy")
    assert buys.height == 1
    assert buys["signal_id"][0] == "high"
    assert "duplicate_issuer_same_day" in result.rejections["reason"].to_list()


def test_empty_signals_return_typed_empty_frames():
    result = PortfolioSimulator().run(
        signals(),
        flat_prices("c1:COMMON", sessions(date(2018, 1, 2), 3)),
    )
    assert result.trades.is_empty() and result.rejections.is_empty()
    assert result.summary["n_buys"] == 0
