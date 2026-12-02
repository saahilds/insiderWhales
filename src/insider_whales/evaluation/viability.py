"""Final go/no-go classification and viability write-up (Milestone 5 / spec §20).

Pulls freeze-set + S8 signal counts across splits, optional portfolio total returns, and
emits PASS/PROMISING/INCONCLUSIVE/FAIL via `classify_strategy`. Everything stays labelled
exploratory / survivor-only. Does not blend validation and final-test into one edge estimate.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from insider_whales.config import REPO_ROOT, Settings
from insider_whales.evaluation.classify import Classification, classify_strategy
from insider_whales.evaluation.freeze import DEFAULT_FREEZE
from insider_whales.strategies.engine import run_strategies, strategy_totals

VIABILITY_STRATEGIES = (*DEFAULT_FREEZE, "S8_combined_signal")


def _parse_portfolio_return(doc: Path) -> float | None:
    if not doc.exists():
        return None
    text = doc.read_text()
    m = re.search(r"Total return:\s*([+-]?\d+(?:\.\d+)?)%", text)
    return float(m.group(1)) / 100.0 if m else None


def _ann_from_total(total: float, start: date, end: date) -> float:
    years = max((end - start).days / 365.25, 1 / 12)
    if total <= -1:
        return -1.0
    return (1.0 + total) ** (1.0 / years) - 1.0


def _equity_ir(equity_path: Path) -> float | None:
    """Crude information ratio from daily equity changes (cash earns 0 → absolute IR)."""
    if not equity_path.exists():
        return None
    eq = pl.read_parquet(equity_path)
    if "equity" not in eq.columns or eq.height < 5:
        return None
    order = "session" if "session" in eq.columns else ("date" if "date" in eq.columns else None)
    frame = eq.sort(order) if order else eq
    # Restrict to the period with open risk (equity moved at least once).
    changed = frame.filter(pl.col("equity") != pl.col("equity").first())
    if changed.height < 5:
        rets = frame["equity"].pct_change().drop_nulls()
    else:
        start_idx = max(frame.height - changed.height - 1, 0)
        rets = frame.slice(start_idx)["equity"].pct_change().drop_nulls()
    if rets.len() < 5:
        return None
    mu, sd = float(rets.mean()), float(rets.std())
    if sd <= 0 or mu != mu:  # NaN guard
        return None
    return (mu / sd) * (252**0.5)


def load_split_counts(
    settings: Settings,
    split: str,
    strategies: tuple[str, ...] = VIABILITY_STRATEGIES,
    *,
    allow_validation: bool = False,
    signals: pl.DataFrame | None = None,
) -> dict[str, dict[str, int]]:
    if signals is None:
        try:
            signals = run_strategies(
                settings,
                split=split,
                only=list(strategies),
                tiers=(1,),
                allow_validation=allow_validation,
            )
        except (FileNotFoundError, ValueError):
            return {sid: {"signals": 0, "issuers": 0} for sid in strategies}
    if signals.height == 0:
        return {sid: {"signals": 0, "issuers": 0} for sid in strategies}
    totals = strategy_totals(signals)
    by = {r["strategy"]: r for r in totals.iter_rows(named=True)}
    out = {}
    for sid in strategies:
        row = by.get(sid)
        out[sid] = {
            "signals": int(row["signals"]) if row else 0,
            "issuers": int(row["issuers"]) if row else 0,
        }
    return out


def classify_universe(
    settings: Settings,
    *,
    strategies: tuple[str, ...] = VIABILITY_STRATEGIES,
    primary_split: str = "final_test",
) -> list[Classification]:
    """Classify each strategy using primary-split sample size + portfolio metrics when present."""
    lo, hi = getattr(settings.splits, primary_split)
    counts = load_split_counts(
        settings,
        primary_split,
        strategies,
        allow_validation=primary_split == "validation",
    )
    results: list[Classification] = []
    for sid in strategies:
        n = counts[sid]["signals"]
        issuers = counts[sid]["issuers"]
        doc = REPO_ROOT / "docs" / "results" / f"portfolio-{sid}-{primary_split}-fixed_holding.md"
        total = _parse_portfolio_return(doc)
        ann = _ann_from_total(total, lo, hi) if total is not None else None
        # Portfolio total return is absolute (cash=0), used as a coarse stand-in for ann excess.
        mean_excess = total if total is not None else None
        eq = (
            settings.data_dir
            / "processed"
            / "portfolio"
            / primary_split
            / sid
            / "fixed_holding"
            / "equity_curve.parquet"
        )
        ir = _equity_ir(eq)
        results.append(
            classify_strategy(
                sid,
                n_signals=n,
                n_issuers=issuers,
                mean_excess=mean_excess,
                ann_excess=ann,
                information_ratio=ir,
            )
        )
    return results


def write_viability_report(
    settings: Settings,
    classifications: list[Classification],
    *,
    s8_fit: dict[str, Any] | None = None,
    val_counts: dict[str, dict[str, int]] | None = None,
    path: Path | None = None,
) -> Path:
    """Markdown recommendation under docs/results/."""
    out = path or (REPO_ROOT / "docs" / "results" / "viability-recommendation.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    lo, hi = settings.splits.final_test
    lines = [
        "# Final viability recommendation (Milestone 5)",
        "",
        "> **Exploratory, survivor-only.** Free yfinance prices; delisted names mostly absent. "
        "Go/no-go thresholds are research decision rules, not guarantees of statistical "
        "significance. Do not blend validation (2021–2022) and final-test (2023–2026Q3) into "
        "one edge estimate. Regime protocol is **Option C**: calendar splits and M3–M5 claims "
        "stay locked; read val vs final-test by regime (`insider-whales signals --by-regime` / "
        "`backtest --by-regime`) rather than averaging across narratives.",
        "",
        f"Primary OOS window: **{lo} → {hi}**. Classifications use final-test sample size plus "
        "portfolio total return / equity-curve IR when a backtest artefact exists.",
        "",
        "## Go/no-go summary (final-test)",
        "",
        "| Strategy | Verdict | Signals | Issuers | Ann. return (port.) | IR (equity) | Notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in classifications:
        ann = c.metrics.get("ann_excess")
        ir = c.metrics.get("information_ratio")
        ann_s = f"{ann:.1%}" if isinstance(ann, float) else "—"
        ir_s = f"{ir:.2f}" if isinstance(ir, float) else "—"
        note = "; ".join(c.reasons) if c.reasons else ""
        lines.append(
            f"| {c.strategy} | **{c.verdict}** | {c.n_signals:,} | {c.n_issuers:,} | "
            f"{ann_s} | {ir_s} | {note} |"
        )

    passed = [c for c in classifications if c.verdict == "PASS"]
    promising = [c for c in classifications if c.verdict == "PROMISING"]
    inconclusive = [c for c in classifications if c.verdict == "INCONCLUSIVE"]
    failed = [c for c in classifications if c.verdict == "FAIL"]

    lines += [
        "",
        "## Recommendation",
        "",
    ]
    if passed:
        names = ", ".join(c.strategy for c in passed)
        lines.append(
            f"**Paper-trading candidates (PASS):** {names}. Still exploratory / survivor-only; "
            "paper trade only, **no automatic live execution**."
        )
        lines.append(
            "S7* PASS readings use the same long cash simulator as purchases (sell-strategy "
            "uses / exploratory short reading) — interpret with care; do not treat them as a "
            "validated short book."
        )
    else:
        lines.append(
            "**No strategy reaches PASS** against the predefined research targets on this "
            "survivor-only OOS evidence. **Recommend against automatic live execution.** "
            "The monitoring / research surface can still be useful."
        )
    if promising:
        lines.append(
            "PROMISING (sample bar met; evidence incomplete or below IR/ann targets): "
            + ", ".join(c.strategy for c in promising)
            + "."
        )
    if inconclusive:
        lines.append(
            "INCONCLUSIVE (below sample bar or thin evidence): "
            + ", ".join(c.strategy for c in inconclusive)
            + "."
        )
    if failed:
        lines.append("FAIL: " + ", ".join(c.strategy for c in failed) + ".")
    lines += ["", "## S8 combined signal", ""]
    if s8_fit:
        w = s8_fit.get("weights") or {}
        ordered = sorted(w.items(), key=lambda kv: -abs(float(kv[1])))
        lines += [
            f"Fitted on **development only** (n={s8_fit.get('n_fit'):,}, "
            f"R²={float(s8_fit.get('r2', 0)):.4f}, ridge={s8_fit.get('ridge')}). "
            f"Mean mkt_60 excess on all gated events: "
            f"{float(s8_fit.get('mean_excess_all_gated', 0)):.4%}; "
            f"on score≥0: {float(s8_fit.get('mean_excess_score_ge_0', 0)):.4%} "
            f"(n={s8_fit.get('n_score_ge_0'):,}).",
            "",
            "Largest |weights| (z-scored features):",
            "",
        ]
        for name, coef in ordered[:6]:
            lines.append(f"- `{name}`: {float(coef):+.4f}")
        lines.append("")
        s8 = next((c for c in classifications if c.strategy.startswith("S8")), None)
        if s8:
            lines.append(
                f"S8 final-test verdict: **{s8.verdict}** "
                f"({s8.n_signals:,} signals / {s8.n_issuers:,} issuers)."
            )
        # Compare portfolio totals vs best individual purchase PASS (S4A when present).
        results = REPO_ROOT / "docs" / "results"
        s8_ret = _parse_portfolio_return(
            results / "portfolio-S8_combined_signal-final_test-fixed_holding.md"
        )
        s4a_ret = _parse_portfolio_return(
            results / "portfolio-S4A_no_fundamental_filter-final_test-fixed_holding.md"
        )
        s8_val = _parse_portfolio_return(
            results / "portfolio-S8_combined_signal-validation-fixed_holding.md"
        )
        if s8_ret is not None and s4a_ret is not None:
            better = "above" if s8_ret > s4a_ret else "below/at"
            lines.append(
                f"OOS portfolio total return: S8 {s8_ret:.1%} vs S4A (best individual purchase "
                f"PASS) {s4a_ret:.1%} — S8 is {better} that baseline on the same simulator "
                f"(exploratory / survivor-only)."
            )
        if s8_val is not None:
            lines.append(
                f"Validation portfolio total return for S8: {s8_val:.1%} "
                "(purchase strategies were mostly negative in M4 on this window)."
            )
    else:
        lines.append("S8 weights not available in this run.")

    if val_counts:
        lines += [
            "",
            "## Validation contrast (2021–2022 counts only)",
            "",
            "Validation portfolio returns were mostly negative for purchase strategies "
            "(see Milestone 4 exit). Counts here for sample-size context:",
            "",
            "| Strategy | Val signals | Val issuers |",
            "|---|---|---|",
        ]
        for sid, row in val_counts.items():
            lines.append(f"| {sid} | {row['signals']:,} | {row['issuers']:,} |")

    lines += [
        "",
        "## Spec §20 checklist (research thresholds)",
        "",
        "- Positive final OOS net alpha (portfolio total return stand-in)",
        "- ≥3% annualized excess target",
        "- Information ratio > 0.5",
        "- ≥300 signals and ≥100 issuers",
        "- Parameter stability / FDR / factor adjustment: deferred where artefacts absent; "
        "absence blocks PASS rather than inventing evidence",
        "",
        "Label: **exploratory / survivor-only** throughout.",
        "",
    ]
    out.write_text("\n".join(lines))
    # Machine-readable copy
    table = pl.DataFrame(
        [
            {
                "strategy": c.strategy,
                "verdict": c.verdict,
                "n_signals": c.n_signals,
                "n_issuers": c.n_issuers,
                "ann_excess": c.metrics.get("ann_excess"),
                "information_ratio": c.metrics.get("information_ratio"),
                "mean_excess": c.metrics.get("mean_excess"),
                "reasons": "; ".join(c.reasons),
            }
            for c in classifications
        ]
    )
    rep = settings.reports_dir / "viability"
    rep.mkdir(parents=True, exist_ok=True)
    table.write_csv(rep / "classifications.csv")
    return out


def run_viability(settings: Settings, *, s8_fit: dict[str, Any] | None = None) -> dict[str, Any]:
    classifications = classify_universe(settings)
    val_counts = load_split_counts(settings, "validation", allow_validation=True)
    doc = write_viability_report(settings, classifications, s8_fit=s8_fit, val_counts=val_counts)
    return {
        "classifications": classifications,
        "doc": doc,
        "val_counts": val_counts,
    }
