"""Performance metrics for equity curves and period-return series.

All ratios that annualize assume `sessions_per_year` trading days (default 252). Incomplete
observations are never treated as zero: callers must pass only complete returns.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl


def max_drawdown(equity: np.ndarray) -> float:
    """Most negative peak-to-trough decline (negative number, or 0 if none)."""
    x = np.asarray(equity, dtype=float)
    if len(x) == 0:
        return float("nan")
    peak = np.maximum.accumulate(x)
    dd = x / peak - 1.0
    return float(dd.min())


def sharpe(returns: np.ndarray, sessions_per_year: int = 252, rf: float = 0.0) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return float("nan")
    excess = r - rf / sessions_per_year
    vol = excess.std(ddof=1)
    if vol == 0:
        return float("nan")
    return float(math.sqrt(sessions_per_year) * excess.mean() / vol)


def sortino(returns: np.ndarray, sessions_per_year: int = 252, rf: float = 0.0) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return float("nan")
    excess = r - rf / sessions_per_year
    downside = excess[excess < 0]
    if len(downside) == 0:
        return float("nan")
    dvol = math.sqrt((downside**2).mean())
    if dvol == 0:
        return float("nan")
    return float(math.sqrt(sessions_per_year) * excess.mean() / dvol)


def information_ratio(
    strategy: np.ndarray, benchmark: np.ndarray, sessions_per_year: int = 252
) -> float:
    s = np.asarray(strategy, dtype=float)
    b = np.asarray(benchmark, dtype=float)
    n = min(len(s), len(b))
    if n < 2:
        return float("nan")
    active = s[:n] - b[:n]
    active = active[np.isfinite(active)]
    if len(active) < 2:
        return float("nan")
    vol = active.std(ddof=1)
    if vol == 0:
        return float("nan")
    return float(math.sqrt(sessions_per_year) * active.mean() / vol)


def calmar(total_return: float, max_dd: float, years: float) -> float:
    if years <= 0 or not np.isfinite(max_dd) or max_dd >= 0:
        return float("nan")
    ann = (1.0 + total_return) ** (1.0 / years) - 1.0 if total_return > -1 else float("nan")
    return float(ann / abs(max_dd)) if np.isfinite(ann) else float("nan")


def equity_from_returns(returns: np.ndarray, initial: float = 1.0) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    r = np.where(np.isfinite(r), r, 0.0)
    return initial * np.cumprod(1.0 + r)


def summarize_returns(
    returns: np.ndarray,
    *,
    benchmark: np.ndarray | None = None,
    sessions_per_year: int = 252,
    label: str = "strategy",
) -> dict[str, Any]:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return {"label": label, "n": 0}
    eq = equity_from_returns(r)
    total = float(eq[-1] / eq[0] - 1.0) if len(eq) else float("nan")
    years = len(r) / sessions_per_year
    dd = max_drawdown(eq)
    if years > 0 and total > -1:
        ann_return = float((1.0 + total) ** (1.0 / years) - 1.0)
    else:
        ann_return = float("nan")
    ann_vol = float(r.std(ddof=1) * math.sqrt(sessions_per_year)) if len(r) > 1 else float("nan")
    out: dict[str, Any] = {
        "label": label,
        "n": len(r),
        "total_return": total,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe(r, sessions_per_year),
        "sortino": sortino(r, sessions_per_year),
        "max_drawdown": dd,
        "calmar": calmar(total, dd, years),
        "win_rate": float((r > 0).mean()),
        "mean": float(r.mean()),
    }
    if benchmark is not None:
        b = np.asarray(benchmark, dtype=float)
        n = min(len(r), len(b))
        out["information_ratio"] = information_ratio(r[:n], b[:n], sessions_per_year)
        if n:
            b_ok = b[:n][np.isfinite(b[:n])]
            out["excess_total"] = float(np.prod(1.0 + r[:n]) / np.prod(1.0 + b_ok) - 1.0)
        else:
            out["excess_total"] = float("nan")
    return out


def daily_returns_from_equity(curve: pl.DataFrame, equity_col: str = "equity") -> np.ndarray:
    eq = curve.sort("session")[equity_col].to_numpy().astype(float)
    if len(eq) < 2:
        return np.array([], dtype=float)
    return eq[1:] / eq[:-1] - 1.0
