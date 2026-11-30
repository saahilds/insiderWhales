"""PASS / PROMISING / INCONCLUSIVE / FAIL classification (spec section 20).

Sample-size bars come first: fewer than 300 signals or 100 issuers is never PASS.
With returns, a positive mean excess and an information ratio above 0.5 can raise a
well-sampled strategy to PROMISING or PASS; otherwise it stays INCONCLUSIVE. S5 is
expected to land INCONCLUSIVE when the validation sample is thin.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

Verdict = Literal["PASS", "PROMISING", "INCONCLUSIVE", "FAIL"]

MIN_SIGNALS = 300
MIN_ISSUERS = 100
TARGET_ANN_EXCESS = 0.03
TARGET_IR = 0.5


@dataclass(frozen=True)
class Classification:
    strategy: str
    verdict: Verdict
    n_signals: int
    n_issuers: int
    reasons: tuple[str, ...]
    metrics: dict[str, Any]


def classify_strategy(
    strategy: str,
    *,
    n_signals: int,
    n_issuers: int,
    mean_excess: float | None = None,
    ann_excess: float | None = None,
    information_ratio: float | None = None,
    fdr_reject: bool | None = None,
    stable: bool | None = None,
) -> Classification:
    reasons: list[str] = []
    metrics = {
        "n_signals": n_signals,
        "n_issuers": n_issuers,
        "mean_excess": mean_excess,
        "ann_excess": ann_excess,
        "information_ratio": information_ratio,
        "fdr_reject": fdr_reject,
        "stable": stable,
    }

    if n_signals == 0:
        return Classification(strategy, "FAIL", n_signals, n_issuers, ("no signals",), metrics)
    if n_signals < 100 or n_issuers < 50:
        return Classification(
            strategy,
            "FAIL",
            n_signals,
            n_issuers,
            (f"sample far below bar ({n_signals} signals / {n_issuers} issuers)",),
            metrics,
        )
    if n_signals < MIN_SIGNALS or n_issuers < MIN_ISSUERS:
        reasons.append(
            f"below go/no-go sample bar ({MIN_SIGNALS} signals / {MIN_ISSUERS} issuers); "
            f"got {n_signals} / {n_issuers}"
        )
        if mean_excess is not None and mean_excess < 0:
            reasons.append("mean excess return is negative")
            return Classification(strategy, "FAIL", n_signals, n_issuers, tuple(reasons), metrics)
        return Classification(
            strategy, "INCONCLUSIVE", n_signals, n_issuers, tuple(reasons), metrics
        )

    # Sample bar met.
    if mean_excess is None and ann_excess is None:
        reasons.append("sample bar met; returns not supplied for this split")
        return Classification(strategy, "PROMISING", n_signals, n_issuers, tuple(reasons), metrics)

    if mean_excess is not None and mean_excess <= 0 and (ann_excess is None or ann_excess <= 0):
        reasons.append("non-positive excess return")
        return Classification(strategy, "FAIL", n_signals, n_issuers, tuple(reasons), metrics)

    strong = True
    if ann_excess is not None and ann_excess < TARGET_ANN_EXCESS:
        strong = False
        reasons.append(f"ann excess {ann_excess:.2%} below {TARGET_ANN_EXCESS:.0%} target")
    if information_ratio is not None and information_ratio < TARGET_IR:
        strong = False
        reasons.append(f"IR {information_ratio:.2f} below {TARGET_IR} target")
    if fdr_reject is False:
        strong = False
        reasons.append("does not reject at FDR across the experiment registry")
    if stable is False:
        strong = False
        reasons.append("parameter sensitivity is not broadly stable")

    if strong and (
        (ann_excess is not None and ann_excess >= TARGET_ANN_EXCESS)
        or (information_ratio is not None and information_ratio >= TARGET_IR)
        or fdr_reject is True
    ):
        if not reasons:
            reasons.append("meets sample bar and research targets")
        return Classification(strategy, "PASS", n_signals, n_issuers, tuple(reasons), metrics)

    if not reasons:
        reasons.append("meets sample bar; evidence incomplete for PASS")
    return Classification(strategy, "PROMISING", n_signals, n_issuers, tuple(reasons), metrics)
