"""Build configured strategies from `configs/strategies.yaml`."""

from __future__ import annotations

import re
from datetime import UTC, datetime, time
from pathlib import Path
from typing import Any

import yaml

from insider_whales.config import REPO_ROOT, Settings
from insider_whales.strategies.base import Strategy
from insider_whales.strategies.buying import (
    ClusterBuying,
    DipBuying,
    HighConvictionBuying,
    MeaningfulBuying,
    NaiveBuying,
    OpportunisticBuying,
    SuccessfulInsiderBuying,
)
from insider_whales.strategies.combined import CombinedBuying
from insider_whales.strategies.selling import NaiveSelling, UnusualSelling

STRATEGIES_FILE = REPO_ROOT / "configs" / "strategies.yaml"
KINDS: dict[str, type[Strategy]] = {
    "S0": NaiveBuying,
    "S1": MeaningfulBuying,
    "S2": ClusterBuying,
    "S3": OpportunisticBuying,
    "S4": DipBuying,
    "S5": HighConvictionBuying,
    "S6": SuccessfulInsiderBuying,
    "S7": UnusualSelling,
    "S7N": NaiveSelling,
    "S8": CombinedBuying,
}


def load_strategy_configs(path: Path | None = None) -> dict[str, dict[str, Any]]:
    raw = yaml.safe_load((path or STRATEGIES_FILE).read_text()) or {}
    return {str(k): dict(v or {}) for k, v in raw.items()}


def kind_of(strategy_id: str, params: dict[str, Any]) -> str:
    match = re.match(r"S\d+", strategy_id)
    return str(params.get("kind") or (match.group(0) if match else strategy_id))


def build_strategy(
    strategy_id: str, params: dict[str, Any], settings: Settings | None = None
) -> Strategy:
    kind = kind_of(strategy_id, params)
    if kind not in KINDS:
        raise KeyError(f"no strategy class for {strategy_id!r} (kind {kind!r})")
    clean = {k: v for k, v in params.items() if k != "kind"}
    cls = KINDS[kind]
    if cls is CombinedBuying and not clean.get("weights"):
        from insider_whales.evaluation.s8_fit import load_s8_weights, weights_as_params

        fitted = load_s8_weights()
        if fitted:
            clean = {**weights_as_params(fitted), **clean}
    if cls is OpportunisticBuying and settings is not None:
        start = datetime.combine(settings.splits.warmup[0], time(), tzinfo=UTC)
        return OpportunisticBuying(strategy_id, clean, history_start=start)
    return cls(strategy_id, clean)


def build_strategies(
    settings: Settings | None = None,
    only: list[str] | None = None,
    path: Path | None = None,
) -> list[Strategy]:
    configs = load_strategy_configs(path)
    out = []
    for sid, params in configs.items():
        if only and sid not in only and kind_of(sid, params) not in only:
            continue
        if kind_of(sid, params) in KINDS:
            out.append(build_strategy(sid, params, settings))
    return out
