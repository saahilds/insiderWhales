"""Benjamini–Hochberg false-discovery-rate control across the experiment registry.

Every registered experiment (including failed / thin-sample ones) enters the family.
Tests with missing p-values are kept in the table but do not consume a discovery slot:
they are marked `fdr_q = null` and `reject_fdr = false`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl


def benjamini_hochberg(
    p_values: np.ndarray,
    *,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (q_values, reject_flags) for the BH procedure at level `alpha`.

    p-values that are NaN stay NaN / False. The BH step-up uses only the finite p-values;
    their ranks are among that finite set (m = number of finite tests).
    """
    p = np.asarray(p_values, dtype=float)
    q = np.full(len(p), np.nan)
    reject = np.zeros(len(p), dtype=bool)
    finite = np.isfinite(p)
    if not finite.any():
        return q, reject
    idx = np.flatnonzero(finite)
    pv = p[idx]
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(ranked)
    # q_i = min_{k>=i} (m/k * p_(k)); enforce monotonicity from the right.
    raw = ranked * m / np.arange(1, m + 1)
    q_sorted = np.minimum.accumulate(raw[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q_vals = np.empty(m)
    q_vals[order] = q_sorted
    q[idx] = q_vals
    # Reject the largest k with p_(k) <= alpha * k / m.
    thresh = alpha * np.arange(1, m + 1) / m
    ok = ranked <= thresh
    if ok.any():
        k = int(np.flatnonzero(ok)[-1])
        reject[idx[order[: k + 1]]] = True
    return q, reject


def apply_fdr(
    frame: pl.DataFrame,
    *,
    p_col: str = "p_value",
    alpha: float = 0.05,
) -> pl.DataFrame:
    """Add `fdr_q` and `reject_fdr` columns to an experiment table."""
    if frame.height == 0:
        return frame.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("fdr_q"),
            pl.lit(False).alias("reject_fdr"),
        )
    if p_col not in frame.columns:
        raise ValueError(f"missing p-value column {p_col!r}")
    q, reject = benjamini_hochberg(frame[p_col].to_numpy(), alpha=alpha)
    return frame.with_columns(
        pl.Series("fdr_q", q),
        pl.Series("reject_fdr", reject),
        pl.lit(alpha).alias("fdr_alpha"),
    )


def two_sided_p_from_t(t_stat: float, df: int | None = None) -> float:
    """Normal (or t if df given) two-sided p-value from a t-statistic."""
    from math import erfc

    if not np.isfinite(t_stat):
        return float("nan")
    if df is None or df <= 0:
        # 2 * (1 - Φ(|t|)) via erfc.
        return float(erfc(abs(t_stat) / np.sqrt(2.0)))
    from scipy import stats

    return float(2 * stats.t.sf(abs(t_stat), df))


def fdr_summary(frame: pl.DataFrame) -> dict[str, Any]:
    if frame.height == 0:
        return {"n": 0, "n_reject": 0, "n_missing_p": 0}
    return {
        "n": frame.height,
        "n_reject": int(frame["reject_fdr"].sum()) if "reject_fdr" in frame.columns else 0,
        "n_missing_p": int(frame["p_value"].is_null().sum())
        if "p_value" in frame.columns
        else frame.height,
    }
