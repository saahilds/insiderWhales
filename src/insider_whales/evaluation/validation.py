"""2021–2022 validation: signal counts, optional returns, classification, freeze prep.

Opens the validation split deliberately (`allow_validation=True`). Never touches the
final-test window. When local prices/features are missing, writes a checkpoint report that
tells Saahil which commands to run on his machine before approving the freeze.
"""

from __future__ import annotations

from typing import Any

import polars as pl

from insider_whales.config import REPO_ROOT, Settings
from insider_whales.evaluation.classify import Classification, classify_strategy
from insider_whales.evaluation.freeze import DEFAULT_FREEZE, write_frozen_configs
from insider_whales.guards import require_split_open
from insider_whales.strategies.engine import run_strategies, strategy_totals


def run_validation(
    settings: Settings,
    *,
    strategies: list[str] | None = None,
    freeze: bool = False,
    signals: pl.DataFrame | None = None,
    return_metrics: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Classify strategies on the validation split and optionally write the freeze lock."""
    require_split_open("validation", allow_validation=True)
    selected = list(strategies or DEFAULT_FREEZE)
    lo, hi = settings.splits.validation

    if signals is None:
        try:
            signals = run_strategies(
                settings,
                split="validation",
                only=selected,
                tiers=(1,),
                allow_validation=True,
            )
        except FileNotFoundError:
            signals = pl.DataFrame()

    classifications: list[Classification] = []
    if signals.height:
        totals = strategy_totals(signals)
        by = {r["strategy"]: r for r in totals.iter_rows(named=True)}
        for sid in selected:
            row = by.get(sid)
            n = int(row["signals"]) if row else 0
            issuers = int(row["issuers"]) if row else 0
            extra = (return_metrics or {}).get(sid, {})
            classifications.append(
                classify_strategy(
                    sid,
                    n_signals=n,
                    n_issuers=issuers,
                    mean_excess=extra.get("mean_excess"),
                    ann_excess=extra.get("ann_excess"),
                    information_ratio=extra.get("information_ratio"),
                    fdr_reject=extra.get("fdr_reject"),
                    stable=extra.get("stable"),
                )
            )
    else:
        # No local data: classify from development signal counts already published in
        # docs/results/strategy-signals-development.md (hard-coded snapshot for the checkpoint).
        for sid, n, issuers in _development_counts():
            if sid not in selected:
                continue
            classifications.append(classify_strategy(sid, n_signals=n, n_issuers=issuers))

    verdict_map = {c.strategy: c.verdict for c in classifications}
    out_dir = settings.data_dir / "processed" / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pl.DataFrame(
        [
            {
                "strategy": c.strategy,
                "verdict": c.verdict,
                "n_signals": c.n_signals,
                "n_issuers": c.n_issuers,
                "reasons": "; ".join(c.reasons),
            }
            for c in classifications
        ]
    )
    if table.height:
        table.write_parquet(out_dir / "classifications.parquet")
        rep = settings.reports_dir / "validation"
        rep.mkdir(parents=True, exist_ok=True)
        table.write_csv(rep / "classifications.csv")

    lock = None
    if freeze:
        # Candidates only: YAML + frozen.candidate.json. The real frozen.lock is written by
        # `insider-whales freeze` after Saahil approves (keeps final-test locked until then).
        lock = write_frozen_configs(
            settings,
            strategy_ids=selected,
            classifications=verdict_map,
            notes=(
                "Milestone 3 freeze candidates. STOP: Saahil must approve before "
                "`insider-whales freeze` writes frozen.lock. exploratory / survivor-only."
            ),
            write_lock=False,
        )

    doc = REPO_ROOT / "docs" / "results" / "validation-checkpoint.md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(_markdown(lo, hi, classifications, signals.height > 0, freeze, lock))
    return {
        "classifications": classifications,
        "table": table,
        "signals": signals,
        "doc": doc,
        "lock": lock,
        "frozen": freeze,
    }


def _development_counts() -> list[tuple[str, int, int]]:
    """Published development Tier-1 signal counts (strategy-signals-development.md)."""
    return [
        ("S0_naive_buying", 10302, 1268),
        ("S1_meaningful_buying", 3638, 967),
        ("S2_cluster_buying", 1184, 583),
        ("S3_opportunistic_buying", 3561, 1042),
        ("S4A_no_fundamental_filter", 3599, 839),
        ("S4B_positive_fcf", 1761, 490),
        ("S4C_positive_fcf_and_revenue_growth", 1172, 362),
        ("S5_high_conviction", 355, 214),
        ("S6_successful_insiders", 807, 114),
        ("S7_unusual_selling", 3789, 966),
        ("S7N_naive_selling", 65894, 1566),
    ]


def _markdown(
    lo,
    hi,
    classifications: list[Classification],
    has_validation_signals: bool,
    froze: bool,
    lock: dict[str, Any] | None,
) -> str:
    lines = [
        f"# Validation checkpoint: {lo} to {hi}",
        "",
        "> **Exploratory, survivor-only.** Free yfinance prices. **STOP for Saahil:** approve "
        "the frozen set before anyone computes 2023+ returns (Milestone 4 / final-test).",
        "",
        "## Status",
        "",
    ]
    if has_validation_signals:
        lines.append(
            "Validation-period Tier 1 signals were available locally; classifications below "
            "use those counts (and return metrics when supplied)."
        )
    else:
        lines += [
            "This cloud VM does not hold the research data tree. Classifications below use the "
            "**development** (2015–2020) Tier 1 signal counts already published in "
            "`strategy-signals-development.md` as a sample-size screen. On Saahil's machine run:",
            "",
            "```bash",
            "uv run insider-whales signals --split validation --allow-validation",
            "uv run insider-whales backtest --strategy S0_naive_buying \\",
            "  --split validation --allow-validation",
            "uv run insider-whales validate --freeze",
            "uv run insider-whales freeze   # only after Saahil approves",
            "```",
            "",
            "Review `configs/frozen/*.yaml` before writing `frozen.lock`.",
        ]
    lines += [
        "",
        "## Verdicts",
        "",
        "| Strategy | Verdict | Signals | Issuers | Reasons |",
        "|---|---|---|---|---|",
    ]
    for c in classifications:
        lines.append(
            f"| {c.strategy} | **{c.verdict}** | {c.n_signals:,} | {c.n_issuers:,} | "
            f"{'; '.join(c.reasons)} |"
        )
    lines += [
        "",
        "Go/no-go sample bar: 300 signals and 100 issuers. S5 is expected to be "
        "**INCONCLUSIVE** when thin; that is reported, not loosened. S1B (discretionary-only) "
        "is never tuned on development/validation and is not in the freeze set.",
        "",
        "## Freeze",
        "",
    ]
    if froze and lock:
        lines.append(
            f"Wrote freeze **candidates** (`configs/frozen/*.yaml`, "
            f"`frozen.candidate.json`, lock_hash `{lock['lock_hash'][:12]}…`, "
            f"{len(lock['strategies'])} strategies). Final-test stays locked until Saahil "
            "approves and someone runs `uv run insider-whales freeze`."
        )
    else:
        lines.append(
            "Candidates not written in this run. After reviewing verdicts, run "
            "`uv run insider-whales validate --freeze`, then after Saahil approves "
            "`uv run insider-whales freeze`."
        )
    lines += [
        "",
        "## What this does not do",
        "",
        "- No 2023+ returns, outcomes, or portfolio results.",
        "- No Milestone 4 / out-of-sample evaluation.",
        "- No paid data; every number stays labelled exploratory / survivor-only.",
        "",
    ]
    return "\n".join(lines)
