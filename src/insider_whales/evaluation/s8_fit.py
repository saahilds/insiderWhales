"""Fit S8 ranking weights on the development split only.

Uses ordinary least squares of 60-session market-excess return on the nine interpretable
features in `strategies.combined`, with a small ridge penalty for stability. Standardization
means/scales and the coefficient vector are written to `configs/s8_weights.yaml` so later
splits never re-estimate. Exploratory / survivor-only.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from insider_whales.config import REPO_ROOT, Settings
from insider_whales.guards import require_split_open
from insider_whales.strategies.combined import FEATURE_NAMES, feature_frame
from insider_whales.strategies.engine import load_signal_view

WEIGHTS_PATH = REPO_ROOT / "configs" / "s8_weights.yaml"
RIDGE = 1.0


def _gate(view: pl.DataFrame, params: dict[str, Any]) -> pl.DataFrame:
    min_own = float(params.get("min_ownership_increase", 0.05))
    own = (pl.col("pct_holdings_change") >= min_own).fill_null(False)
    if params.get("allow_new_position", True):
        own = own | pl.col("is_new_position").fill_null(False)
    keep = (
        (pl.col("trans_code") == "P")
        & (pl.col("total_value") >= float(params.get("min_value", 100_000)))
        & (pl.col("plan_status") != "scheduled")
        & (pl.col("trader_type") != "routine")
        & (pl.col("is_officer").fill_null(False) | pl.col("is_director").fill_null(False))
        & own
        & (pl.col("tier") == 1)
        & pl.col("spans_60")
        & (pl.col("period") == "development")
    )
    return view.filter(keep)


def _design(
    frame: pl.DataFrame,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, float]]:
    """Z-score features; return X (with intercept column), y, means, scales."""
    y = frame["mkt_60"].to_numpy().astype(float)
    means: dict[str, float] = {}
    scales: dict[str, float] = {}
    cols = []
    for name in FEATURE_NAMES:
        x = frame[name].to_numpy().astype(float)
        mu = float(np.nanmean(x))
        sd = float(np.nanstd(x))
        if not np.isfinite(sd) or sd < 1e-12:
            sd = 1.0
        means[name] = mu
        scales[name] = sd
        z = (x - mu) / sd
        z = np.nan_to_num(z, nan=0.0)
        cols.append(z)
    x_mat = np.column_stack([np.ones(len(y)), *cols])
    return x_mat, y, means, scales


def _ridge(x: np.ndarray, y: np.ndarray, lam: float = RIDGE) -> np.ndarray:
    """Ridge OLS; intercept (column 0) is unpenalized."""
    xtx = x.T @ x
    pen = np.eye(xtx.shape[0]) * lam
    pen[0, 0] = 0.0
    return np.linalg.solve(xtx + pen, x.T @ y)


def fit_s8(
    settings: Settings,
    *,
    path: Path | None = None,
    ridge: float = RIDGE,
    min_value: float = 100_000,
) -> dict[str, Any]:
    """Fit on development Tier-1 gated purchases; write `configs/s8_weights.yaml`."""
    require_split_open("development")
    view = load_signal_view(settings)
    study_path = settings.data_dir / "processed" / "event_study" / "event_study_events.parquet"
    if not study_path.exists():
        raise FileNotFoundError(f"need {study_path} (run event-study on development)")
    study = pl.read_parquet(study_path, columns=["event_id", "mkt_60"])
    params = {
        "min_value": min_value,
        "min_ownership_increase": 0.05,
        "allow_new_position": True,
    }
    gated = (
        _gate(view, params)
        .join(study, on="event_id", how="inner")
        .filter(pl.col("mkt_60").is_not_null())
    )
    if gated.height < 100:
        raise ValueError(f"too few development rows to fit S8 ({gated.height})")
    feats = feature_frame(gated)
    x, y, means, scales = _design(feats)
    beta = _ridge(x, y, ridge)
    intercept = float(beta[0])
    weights = {name: float(beta[i + 1]) for i, name in enumerate(FEATURE_NAMES)}
    pred = x @ beta
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) or 1.0
    r2 = 1.0 - ss_res / ss_tot
    # Development lift: score >= 0 vs all gated vs naive value filter.
    score = pred
    pos = score >= 0
    mean_all = float(y.mean())
    mean_pos = float(y[pos].mean()) if pos.any() else float("nan")
    payload: dict[str, Any] = {
        "fitted_at": datetime.now(UTC).isoformat(),
        "fitted_on": "development",
        "label": "exploratory / survivor-only",
        "n_fit": int(gated.height),
        "n_issuers": int(gated["issuer_cik"].n_unique()),
        "ridge": ridge,
        "target": "mkt_60",
        "features": list(FEATURE_NAMES),
        "means": means,
        "scales": scales,
        "weights": weights,
        "intercept": intercept,
        "r2": r2,
        "mean_excess_all_gated": mean_all,
        "mean_excess_score_ge_0": mean_pos,
        "n_score_ge_0": int(pos.sum()),
        "gate": {
            "min_value": min_value,
            "min_ownership_increase": 0.05,
            "allow_new_position": True,
            "require_officer_or_director": True,
            "plan_status": "not_known_scheduled",
            "min_score": 0.0,
            "holding_days": 60,
        },
    }
    out = path or WEIGHTS_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(payload, sort_keys=False))
    return payload


def load_s8_weights(path: Path | None = None) -> dict[str, Any]:
    """Read fitted weights; empty dict if the file is missing."""
    p = path or WEIGHTS_PATH
    if not p.exists():
        return {}
    raw = yaml.safe_load(p.read_text()) or {}
    return dict(raw)


def weights_as_params(payload: dict[str, Any]) -> dict[str, Any]:
    """Merge gate + fitted coefficients into strategy params."""
    gate = dict(payload.get("gate") or {})
    return {
        **gate,
        "means": dict(payload.get("means") or {}),
        "scales": dict(payload.get("scales") or {}),
        "weights": dict(payload.get("weights") or {}),
        "intercept": float(payload.get("intercept", 0.0)),
        "min_score": float(gate.get("min_score", 0.0)),
    }
