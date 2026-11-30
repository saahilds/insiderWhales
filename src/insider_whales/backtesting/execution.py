"""Fills and transaction costs for simulated trades.

Round-trip costs are split evenly between entry and exit (spec section 12). One-way cost is
applied against the trade notional: buyers pay more, sellers receive less. Liquidity-sensitive
slippage, when provided, is added on top of the fixed cost in the same direction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Side = Literal["buy", "sell"]


@dataclass(frozen=True)
class CostModel:
    """Fixed round-trip cost in basis points, applied half on entry and half on exit."""

    round_trip_bps: float = 25.0

    @property
    def one_way_bps(self) -> float:
        return self.round_trip_bps / 2.0

    def cost_fraction(self) -> float:
        return self.one_way_bps / 10_000.0


def fill_price(
    bar_price: float,
    side: Side,
    *,
    one_way_bps: float,
    slippage_bps: float = 0.0,
) -> float:
    """Effective fill including one-way cost and optional liquidity slippage.

    Long entry (buy) pays a higher price; long exit (sell) receives a lower price.
    """
    if bar_price <= 0:
        raise ValueError(f"bar price must be positive, got {bar_price}")
    if one_way_bps < 0 or slippage_bps < 0:
        raise ValueError("cost and slippage must be non-negative")
    adj = (one_way_bps + slippage_bps) / 10_000.0
    if side == "buy":
        return bar_price * (1.0 + adj)
    if side == "sell":
        return bar_price * (1.0 - adj)
    raise ValueError(f"unknown side {side!r}")


def notional_cost(notional: float, one_way_bps: float) -> float:
    """Absolute cost paid on a trade of the given notional (always non-negative)."""
    if notional < 0:
        raise ValueError("notional must be non-negative")
    return notional * (one_way_bps / 10_000.0)


def net_round_trip_return(
    entry_bar: float,
    exit_bar: float,
    *,
    round_trip_bps: float,
    entry_slippage_bps: float = 0.0,
    exit_slippage_bps: float = 0.0,
) -> float:
    """Net return of a long round trip after costs (and optional per-leg slippage)."""
    one_way = round_trip_bps / 2.0
    buy = fill_price(entry_bar, "buy", one_way_bps=one_way, slippage_bps=entry_slippage_bps)
    sell = fill_price(exit_bar, "sell", one_way_bps=one_way, slippage_bps=exit_slippage_bps)
    return sell / buy - 1.0


def liquidity_slippage_bps(
    trade_dollars: float,
    adv_dollars: float | None,
    *,
    participation_cap: float = 0.01,
    max_slippage_bps: float = 50.0,
) -> float:
    """Simple participation-linear slippage. Zero when ADV is unknown or trade is tiny.

    At the participation cap the slippage equals `max_slippage_bps`; below that it scales
    linearly. Used on top of the fixed cost model when ADV is available.
    """
    if adv_dollars is None or adv_dollars <= 0 or trade_dollars <= 0:
        return 0.0
    participation = trade_dollars / adv_dollars
    if participation_cap <= 0:
        return 0.0
    return min(max_slippage_bps, max_slippage_bps * (participation / participation_cap))
