"""Portfolio exposure limits: position count, weight, sector and ADV participation.

Each check returns a rejection reason string when a proposed trade would breach a limit, or
None when the trade is allowed. Checks are independent so callers can surface the first
failure in a fixed order.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RiskLimits:
    max_positions: int = 20
    max_position_weight: float = 0.05
    max_sector_weight: float = 0.25
    max_adv_participation: float = 0.01


@dataclass(frozen=True)
class PortfolioSnapshot:
    """Point-in-time state used for limit checks (equity and open exposures)."""

    equity: float
    n_positions: int
    position_value: float  # current market value of this issuer, if any
    sector_value: float  # current market value of this sector
    cash: float


def reject_max_positions(limits: RiskLimits, snap: PortfolioSnapshot, is_new: bool) -> str | None:
    if is_new and snap.n_positions >= limits.max_positions:
        return "max_positions"
    return None


def reject_position_weight(
    limits: RiskLimits, snap: PortfolioSnapshot, add_notional: float
) -> str | None:
    if snap.equity <= 0:
        return "non_positive_equity"
    proposed = snap.position_value + add_notional
    if proposed / snap.equity > limits.max_position_weight + 1e-12:
        return "max_position_weight"
    return None


def reject_sector_weight(
    limits: RiskLimits, snap: PortfolioSnapshot, add_notional: float
) -> str | None:
    if snap.equity <= 0:
        return "non_positive_equity"
    proposed = snap.sector_value + add_notional
    if proposed / snap.equity > limits.max_sector_weight + 1e-12:
        return "max_sector_weight"
    return None


def reject_adv_participation(
    limits: RiskLimits, trade_dollars: float, adv_dollars: float | None
) -> str | None:
    if adv_dollars is None:
        return None  # unknown ADV: do not invent a filter; eligibility already gated Tier 1
    if adv_dollars <= 0:
        return "adv_unavailable"
    if trade_dollars > limits.max_adv_participation * adv_dollars + 1e-9:
        return "max_adv_participation"
    return None


def reject_insufficient_cash(snap: PortfolioSnapshot, cost: float) -> str | None:
    if cost > snap.cash + 1e-9:
        return "insufficient_cash"
    return None


def first_rejection(*reasons: str | None) -> str | None:
    for r in reasons:
        if r is not None:
            return r
    return None
