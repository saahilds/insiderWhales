"""Cash-only long portfolio simulator: sizing, limits, costs, exits and rejection log.

Rules (spec section 13 and configs/base.yaml):
- Long only; available cash only; whole shares by default; no pyramiding.
- Simultaneous signals ranked by score desc, then issuer CIK, then signal_id.
- Multiple signals for the same issuer on the same day collapse to the top-ranked one.
- Unallocated capital stays in cash (cash earns `cash_rate_annual`, default 0).
- Every entry and exit fill goes through the cost model; every rejected signal is logged.

Exit rules are independent runs (baseline is fixed holding period, no stop/target tuning):
`fixed_holding`, `opposing_signal`, `stop_loss`, `profit_target`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any, Literal

import polars as pl

from insider_whales.backtesting.execution import (
    CostModel,
    fill_price,
    liquidity_slippage_bps,
)
from insider_whales.backtesting.risk import (
    PortfolioSnapshot,
    RiskLimits,
    first_rejection,
    reject_adv_participation,
    reject_insufficient_cash,
    reject_max_positions,
    reject_position_weight,
    reject_sector_weight,
)
from insider_whales.normalization.corporate_actions import Position, apply_split

ExitRule = Literal["fixed_holding", "opposing_signal", "stop_loss", "profit_target"]

TRADE_SCHEMA: dict[str, Any] = {
    "trade_id": pl.String,
    "signal_id": pl.String,
    "strategy": pl.String,
    "issuer_cik": pl.String,
    "security_id": pl.String,
    "symbol": pl.String,
    "sector": pl.String,
    "side": pl.String,
    "shares": pl.Float64,
    "bar_price": pl.Float64,
    "fill_price": pl.Float64,
    "notional": pl.Float64,
    "cost": pl.Float64,
    "session": pl.Date,
    "reason": pl.String,
}

REJECTION_SCHEMA: dict[str, Any] = {
    "signal_id": pl.String,
    "strategy": pl.String,
    "issuer_cik": pl.String,
    "security_id": pl.String,
    "symbol": pl.String,
    "entry_session": pl.Date,
    "reason": pl.String,
    "score": pl.Float64,
}

EQUITY_SCHEMA: dict[str, Any] = {
    "session": pl.Date,
    "cash": pl.Float64,
    "positions_value": pl.Float64,
    "equity": pl.Float64,
    "n_positions": pl.Int64,
}


@dataclass
class OpenPosition:
    signal_id: str
    strategy: str
    issuer_cik: str
    security_id: str
    symbol: str
    sector: str
    entry_session: date
    exit_session: date
    shares: float
    cost_basis: float
    entry_fill: float
    entry_bar: float
    stop_price: float | None = None
    target_price: float | None = None


@dataclass
class SimConfig:
    initial_capital: float = 100_000.0
    target_position_weight: float = 0.05
    allow_fractional_shares: bool = False
    cash_rate_annual: float = 0.0  # documented: baseline cash earns nothing
    exit_rule: ExitRule = "fixed_holding"
    stop_loss_pct: float = 0.10
    profit_target_pct: float = 0.20
    delist_return: float = -0.30
    sessions_per_year: int = 252
    cost: CostModel = field(default_factory=CostModel)
    limits: RiskLimits = field(default_factory=RiskLimits)


@dataclass
class PortfolioResult:
    trades: pl.DataFrame
    rejections: pl.DataFrame
    equity_curve: pl.DataFrame
    open_at_end: pl.DataFrame
    summary: dict[str, Any]


def _empty(schema: dict[str, Any]) -> pl.DataFrame:
    return pl.DataFrame(schema=schema)


def _rank_key(row: dict[str, Any]) -> tuple:
    # Higher score first; then stable issuer and signal id.
    score = row.get("score")
    score_key = float("-inf") if score is None else -float(score)
    return (score_key, str(row["issuer_cik"]), str(row["signal_id"]))


def _mark(pos: OpenPosition, price: float | None) -> float:
    if price is None:
        return 0.0
    return pos.shares * price


class PortfolioSimulator:
    """Event-driven long-only cash portfolio over a price panel and a signal table."""

    def __init__(self, config: SimConfig | None = None):
        self.config = config or SimConfig()

    def run(
        self,
        signals: pl.DataFrame,
        prices: pl.DataFrame,
        *,
        sectors: pl.DataFrame | None = None,
        actions: pl.DataFrame | None = None,
        opposing: pl.DataFrame | None = None,
        adv: pl.DataFrame | None = None,
    ) -> PortfolioResult:
        """Simulate from the earliest signal entry through the last price session.

        `prices` columns: security_id, date, open, high, low, close (raw).
        `sectors` columns: security_id, sector (string; missing → "unknown").
        `actions` columns: security_id, ex_date, action, ratio, amount (optional).
        `opposing` columns: security_id, available_at date or entry_session (exit decision day).
        `adv` columns: security_id, date, adv_dollars (optional; used for participation + slippage).
        """
        cfg = self.config
        if signals.height == 0:
            return PortfolioResult(
                trades=_empty(TRADE_SCHEMA),
                rejections=_empty(REJECTION_SCHEMA),
                equity_curve=_empty(EQUITY_SCHEMA),
                open_at_end=_empty(TRADE_SCHEMA),
                summary=self._summary([], [], cfg.initial_capital, cfg.initial_capital),
            )

        sector_map = {}
        if sectors is not None and sectors.height:
            sector_map = {
                r["security_id"]: (r["sector"] or "unknown") for r in sectors.iter_rows(named=True)
            }

        price_by: dict[str, dict[date, dict[str, float]]] = {}
        for r in prices.sort("security_id", "date").iter_rows(named=True):
            price_by.setdefault(r["security_id"], {})[r["date"]] = r

        actions_by: dict[str, list[dict[str, Any]]] = {}
        if actions is not None and actions.height:
            for r in actions.sort("ex_date").iter_rows(named=True):
                actions_by.setdefault(r["security_id"], []).append(r)

        adv_by: dict[str, dict[date, float]] = {}
        if adv is not None and adv.height:
            for r in adv.iter_rows(named=True):
                adv_by.setdefault(r["security_id"], {})[r["date"]] = float(r["adv_dollars"])

        opposing_by: dict[str, set[date]] = {}
        if opposing is not None and opposing.height and cfg.exit_rule == "opposing_signal":
            day_col = "entry_session" if "entry_session" in opposing.columns else "session"
            for r in opposing.iter_rows(named=True):
                opposing_by.setdefault(r["security_id"], set()).add(r[day_col])

        # One signal per issuer per entry session (top-ranked); no pyramiding later either.
        ranked = sorted(signals.iter_rows(named=True), key=_rank_key)
        by_day: dict[date, list[dict[str, Any]]] = {}
        seen_day_issuer: set[tuple[date, str]] = set()
        collapsed: list[dict[str, Any]] = []
        for row in ranked:
            key = (row["entry_session"], row["issuer_cik"])
            if key in seen_day_issuer:
                collapsed.append({**row, "reject_reason": "duplicate_issuer_same_day"})
                continue
            seen_day_issuer.add(key)
            by_day.setdefault(row["entry_session"], []).append(row)

        sessions = sorted({d for book in price_by.values() for d in book})
        if not sessions:
            raise ValueError("prices is empty")

        cash = cfg.initial_capital
        open_pos: dict[str, OpenPosition] = {}  # security_id -> position (no pyramid)
        trades: list[dict[str, Any]] = []
        rejections: list[dict[str, Any]] = [
            {
                "signal_id": r["signal_id"],
                "strategy": r["strategy"],
                "issuer_cik": r["issuer_cik"],
                "security_id": r["security_id"],
                "symbol": r.get("symbol") or "",
                "entry_session": r["entry_session"],
                "reason": r["reject_reason"],
                "score": float(r.get("score") or 0.0),
            }
            for r in collapsed
        ]
        equity_rows: list[dict[str, Any]] = []
        trade_n = 0
        daily_rate = cfg.cash_rate_annual / cfg.sessions_per_year

        start = min(min(by_day), sessions[0])
        end = sessions[-1]
        active = [d for d in sessions if start <= d <= end]

        for session in active:
            # Cash interest on the prior close's cash (baseline: 0).
            if daily_rate:
                cash *= 1.0 + daily_rate

            # Corporate actions at the open.
            for sid, pos in list(open_pos.items()):
                for act in actions_by.get(sid, []):
                    if act["ex_date"] != session:
                        continue
                    if act["action"] == "split":
                        close = price_by.get(sid, {}).get(session, {}).get("close", 0.0)
                        updated = apply_split(
                            Position(pos.shares, pos.cost_basis),
                            float(act["ratio"]),
                            close,
                            allow_fractional=cfg.allow_fractional_shares,
                        )
                        cash += updated.cash
                        pos.shares = updated.shares
                        pos.cost_basis = updated.cost_basis
                        if pos.stop_price is not None:
                            pos.stop_price /= float(act["ratio"])
                        if pos.target_price is not None:
                            pos.target_price /= float(act["ratio"])
                    elif act["action"] == "cash_dividend":
                        cash += pos.shares * float(act["amount"] or 0.0)

            # Exits first (free capital before new entries on the same session).
            for sid, pos in list(open_pos.items()):
                bar = price_by.get(sid, {}).get(session)
                exit_reason = self._exit_reason(pos, session, bar, opposing_by.get(sid, set()))
                if exit_reason is None:
                    # Delisted / no more prices and past exit: force with assumed return.
                    last = max(price_by.get(sid, {}), default=None)
                    if last is not None and session >= pos.exit_session and bar is None:
                        exit_reason = "delist_assumed"
                    elif bar is None and last is not None and session > last:
                        continue
                    else:
                        continue
                if exit_reason == "delist_assumed":
                    bar_price = pos.entry_bar * (1.0 + cfg.delist_return)
                else:
                    assert bar is not None
                    # Exits fill at the close of the exit decision session (daily data).
                    bar_price = float(bar["close"])
                slip = liquidity_slippage_bps(
                    pos.shares * bar_price,
                    adv_by.get(sid, {}).get(session),
                    participation_cap=cfg.limits.max_adv_participation,
                )
                fill = fill_price(
                    bar_price, "sell", one_way_bps=cfg.cost.one_way_bps, slippage_bps=slip
                )
                proceeds = pos.shares * fill
                cost = abs(pos.shares * (bar_price - fill))
                cash += proceeds
                trade_n += 1
                trades.append(
                    {
                        "trade_id": f"T{trade_n:06d}",
                        "signal_id": pos.signal_id,
                        "strategy": pos.strategy,
                        "issuer_cik": pos.issuer_cik,
                        "security_id": pos.security_id,
                        "symbol": pos.symbol,
                        "sector": pos.sector,
                        "side": "sell",
                        "shares": float(pos.shares),
                        "bar_price": float(bar_price),
                        "fill_price": float(fill),
                        "notional": float(proceeds),
                        "cost": float(cost),
                        "session": session,
                        "reason": exit_reason,
                    }
                )
                del open_pos[sid]

            # Entries for signals whose entry_session is today.
            for row in by_day.get(session, []):
                sid = row["security_id"]
                bar = price_by.get(sid, {}).get(session)
                if bar is None or bar.get("open") is None or bar["open"] <= 0:
                    rejections.append(self._rej(row, "missing_entry_price"))
                    continue
                if sid in open_pos:
                    rejections.append(self._rej(row, "already_holding"))
                    continue

                equity = cash + sum(
                    _mark(p, (price_by.get(p.security_id, {}).get(session) or {}).get("close"))
                    for p in open_pos.values()
                )
                sector = sector_map.get(sid, row.get("sector") or "unknown")
                sector_value = sum(
                    _mark(p, (price_by.get(p.security_id, {}).get(session) or {}).get("close"))
                    for p in open_pos.values()
                    if p.sector == sector
                )
                target = cfg.target_position_weight * equity
                bar_open = float(bar["open"])
                # Size by target weight at the open, whole shares, then re-check cash after costs.
                if cfg.allow_fractional_shares:
                    shares = target / bar_open
                else:
                    shares = float(int(target // bar_open))
                if shares <= 0:
                    rejections.append(self._rej(row, "size_rounds_to_zero"))
                    continue

                # Cap by ADV participation before costing.
                day_adv = adv_by.get(sid, {}).get(session)
                if day_adv is not None and day_adv > 0:
                    max_shares = (cfg.limits.max_adv_participation * day_adv) / bar_open
                    if not cfg.allow_fractional_shares:
                        max_shares = float(int(max_shares))
                    if shares > max_shares:
                        if max_shares <= 0:
                            rejections.append(self._rej(row, "max_adv_participation"))
                            continue
                        shares = max_shares

                slip = liquidity_slippage_bps(
                    shares * bar_open,
                    day_adv,
                    participation_cap=cfg.limits.max_adv_participation,
                )
                fill = fill_price(
                    bar_open, "buy", one_way_bps=cfg.cost.one_way_bps, slippage_bps=slip
                )
                # Shrink to cash if needed (whole shares).
                while shares > 0 and shares * fill > cash + 1e-9:
                    if cfg.allow_fractional_shares:
                        shares = cash / fill
                        break
                    shares -= 1
                if shares <= 0:
                    rejections.append(self._rej(row, "insufficient_cash"))
                    continue

                notional = shares * fill
                snap = PortfolioSnapshot(
                    equity=equity,
                    n_positions=len(open_pos),
                    position_value=0.0,
                    sector_value=sector_value,
                    cash=cash,
                )
                reason = first_rejection(
                    reject_max_positions(cfg.limits, snap, is_new=True),
                    reject_position_weight(cfg.limits, snap, notional),
                    reject_sector_weight(cfg.limits, snap, notional),
                    reject_adv_participation(cfg.limits, shares * bar_open, day_adv),
                    reject_insufficient_cash(snap, notional),
                )
                if reason:
                    rejections.append(self._rej(row, reason))
                    continue

                cost = abs(shares * (fill - bar_open))
                cash -= notional
                assert cash >= -1e-6
                cash = max(0.0, cash)
                exit_session = row["exit_session"]
                stop = (
                    bar_open * (1.0 - cfg.stop_loss_pct) if cfg.exit_rule == "stop_loss" else None
                )
                target_px = (
                    bar_open * (1.0 + cfg.profit_target_pct)
                    if cfg.exit_rule == "profit_target"
                    else None
                )
                open_pos[sid] = OpenPosition(
                    signal_id=row["signal_id"],
                    strategy=row["strategy"],
                    issuer_cik=row["issuer_cik"],
                    security_id=sid,
                    symbol=row.get("symbol") or "",
                    sector=sector,
                    entry_session=session,
                    exit_session=exit_session,
                    shares=float(shares),
                    cost_basis=float(notional),
                    entry_fill=float(fill),
                    entry_bar=bar_open,
                    stop_price=stop,
                    target_price=target_px,
                )
                trade_n += 1
                trades.append(
                    {
                        "trade_id": f"T{trade_n:06d}",
                        "signal_id": row["signal_id"],
                        "strategy": row["strategy"],
                        "issuer_cik": row["issuer_cik"],
                        "security_id": sid,
                        "symbol": row.get("symbol") or "",
                        "sector": sector,
                        "side": "buy",
                        "shares": float(shares),
                        "bar_price": bar_open,
                        "fill_price": float(fill),
                        "notional": float(notional),
                        "cost": float(cost),
                        "session": session,
                        "reason": "entry",
                    }
                )

            # Mark to market at the close.
            pos_value = 0.0
            for p in open_pos.values():
                close = (price_by.get(p.security_id, {}).get(session) or {}).get("close")
                if close is not None:
                    pos_value += p.shares * float(close)
            equity_rows.append(
                {
                    "session": session,
                    "cash": float(cash),
                    "positions_value": float(pos_value),
                    "equity": float(cash + pos_value),
                    "n_positions": len(open_pos),
                }
            )

        open_rows = [
            {
                "trade_id": f"OPEN-{p.signal_id}",
                "signal_id": p.signal_id,
                "strategy": p.strategy,
                "issuer_cik": p.issuer_cik,
                "security_id": p.security_id,
                "symbol": p.symbol,
                "sector": p.sector,
                "side": "buy",
                "shares": float(p.shares),
                "bar_price": float(p.entry_bar),
                "fill_price": float(p.entry_fill),
                "notional": float(p.cost_basis),
                "cost": 0.0,
                "session": p.entry_session,
                "reason": "open_at_end",
            }
            for p in open_pos.values()
        ]
        final_equity = equity_rows[-1]["equity"] if equity_rows else cfg.initial_capital
        return PortfolioResult(
            trades=pl.DataFrame(trades, schema=TRADE_SCHEMA) if trades else _empty(TRADE_SCHEMA),
            rejections=(
                pl.DataFrame(rejections, schema=REJECTION_SCHEMA)
                if rejections
                else _empty(REJECTION_SCHEMA)
            ),
            equity_curve=(
                pl.DataFrame(equity_rows, schema=EQUITY_SCHEMA)
                if equity_rows
                else _empty(EQUITY_SCHEMA)
            ),
            open_at_end=(
                pl.DataFrame(open_rows, schema=TRADE_SCHEMA) if open_rows else _empty(TRADE_SCHEMA)
            ),
            summary=self._summary(trades, rejections, cfg.initial_capital, final_equity),
        )

    def _exit_reason(
        self,
        pos: OpenPosition,
        session: date,
        bar: dict[str, float] | None,
        opposing_days: set[date],
    ) -> str | None:
        rule = self.config.exit_rule
        if rule == "fixed_holding":
            if session == pos.exit_session and bar is not None:
                return "fixed_holding"
            return None
        if rule == "opposing_signal":
            if session in opposing_days and bar is not None and session > pos.entry_session:
                return "opposing_signal"
            if session == pos.exit_session and bar is not None:
                return "fixed_holding"  # fallback if no opposing signal arrives
            return None
        if bar is None:
            return None
        if rule == "stop_loss" and pos.stop_price is not None:
            if float(bar["low"]) <= pos.stop_price:
                return "stop_loss"
            if session == pos.exit_session:
                return "fixed_holding"
            return None
        if rule == "profit_target" and pos.target_price is not None:
            if float(bar["high"]) >= pos.target_price:
                return "profit_target"
            if session == pos.exit_session:
                return "fixed_holding"
            return None
        return None

    @staticmethod
    def _rej(row: dict[str, Any], reason: str) -> dict[str, Any]:
        return {
            "signal_id": row["signal_id"],
            "strategy": row["strategy"],
            "issuer_cik": row["issuer_cik"],
            "security_id": row["security_id"],
            "symbol": row.get("symbol") or "",
            "entry_session": row["entry_session"],
            "reason": reason,
            "score": float(row.get("score") or 0.0),
        }

    @staticmethod
    def _summary(
        trades: list[dict[str, Any]],
        rejections: list[dict[str, Any]],
        initial: float,
        final: float,
    ) -> dict[str, Any]:
        buys = [t for t in trades if t["side"] == "buy"]
        sells = [t for t in trades if t["side"] == "sell"]
        return {
            "initial_capital": initial,
            "final_equity": final,
            "total_return": (final / initial - 1.0) if initial else 0.0,
            "n_buys": len(buys),
            "n_sells": len(sells),
            "n_rejections": len(rejections),
            "total_costs": sum(t["cost"] for t in trades),
            "label": "exploratory / survivor-only",
        }


def sim_config_from_settings(settings: Any, **overrides: Any) -> SimConfig:
    """Build a SimConfig from `Settings.portfolio` / `Settings.costs` / delisting."""
    p = settings.portfolio
    cfg = SimConfig(
        initial_capital=p.initial_capital,
        target_position_weight=p.target_position_weight,
        allow_fractional_shares=p.allow_fractional_shares,
        delist_return=settings.delisting.assumed_return_performance_delist,
        cost=CostModel(round_trip_bps=p.transaction_cost_bps_round_trip),
        limits=RiskLimits(
            max_positions=p.max_positions,
            max_position_weight=p.max_position_weight,
            max_sector_weight=p.max_sector_weight,
            max_adv_participation=p.max_adv_participation,
        ),
    )
    return replace(cfg, **overrides) if overrides else cfg
