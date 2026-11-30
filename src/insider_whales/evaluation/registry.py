"""Append-only experiment registry.

Every configuration that is run — including thin samples and failed experiments — appends one
JSONL row: config hash, parameters, split, git commit, metrics, p-value, status, timestamp.
Rows are never edited in place; FDR is recomputed over the whole file when requested.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from insider_whales.config import REPO_ROOT, Settings
from insider_whales.evaluation.fdr import apply_fdr


def registry_path(settings: Settings) -> Path:
    return settings.data_dir / "processed" / "experiment_registry.jsonl"


def config_hash(params: dict[str, Any]) -> str:
    payload = json.dumps(params, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def append_experiment(
    settings: Settings,
    *,
    experiment_id: str,
    strategy: str,
    split: str,
    params: dict[str, Any],
    metrics: dict[str, Any],
    status: str = "ok",
    p_value: float | None = None,
    notes: str = "",
    family: str = "sensitivity",
) -> dict[str, Any]:
    """Append one registry row. Returns the row that was written."""
    path = registry_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "recorded_at": datetime.now(UTC).isoformat(),
        "experiment_id": experiment_id,
        "family": family,
        "strategy": strategy,
        "split": split,
        "config_hash": config_hash(params),
        "params": params,
        "metrics": metrics,
        "p_value": p_value,
        "status": status,
        "notes": notes,
        "git_commit": git_commit(),
        "seed": settings.seed,
        "label": "exploratory / survivor-only",
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True, default=str) + "\n")
    return row


def load_registry(settings: Settings) -> pl.DataFrame:
    path = registry_path(settings)
    if not path.exists():
        return pl.DataFrame(
            schema={
                "recorded_at": pl.String,
                "experiment_id": pl.String,
                "family": pl.String,
                "strategy": pl.String,
                "split": pl.String,
                "config_hash": pl.String,
                "params": pl.String,
                "metrics": pl.String,
                "p_value": pl.Float64,
                "status": pl.String,
                "notes": pl.String,
                "git_commit": pl.String,
                "seed": pl.Int64,
                "label": pl.String,
            }
        )
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        return pl.DataFrame(
            schema={
                "recorded_at": pl.String,
                "experiment_id": pl.String,
                "family": pl.String,
                "strategy": pl.String,
                "split": pl.String,
                "config_hash": pl.String,
                "params": pl.String,
                "metrics": pl.String,
                "p_value": pl.Float64,
                "status": pl.String,
                "notes": pl.String,
                "git_commit": pl.String,
                "seed": pl.Int64,
                "label": pl.String,
                "metric_mean": pl.Float64,
                "metric_n": pl.Int64,
                "varied_param": pl.String,
                "varied_value": pl.String,
            }
        )
    flat = []
    for r in rows:
        flat.append(
            {
                **{
                    k: r.get(k)
                    for k in (
                        "recorded_at",
                        "experiment_id",
                        "family",
                        "strategy",
                        "split",
                        "config_hash",
                        "status",
                        "notes",
                        "git_commit",
                        "seed",
                        "label",
                    )
                },
                "params": json.dumps(r.get("params") or {}, sort_keys=True),
                "metrics": json.dumps(r.get("metrics") or {}, sort_keys=True),
                "p_value": r.get("p_value"),
                "metric_mean": (r.get("metrics") or {}).get("mean"),
                "metric_n": (r.get("metrics") or {}).get("n"),
                "varied_param": (r.get("params") or {}).get("_varied"),
                "varied_value": (r.get("params") or {}).get("_value"),
            }
        )
    return pl.DataFrame(flat, infer_schema_length=None)


def registry_with_fdr(settings: Settings, *, alpha: float = 0.05) -> pl.DataFrame:
    frame = load_registry(settings)
    if frame.height == 0:
        return frame
    return apply_fdr(frame, alpha=alpha)


def write_registry_report(settings: Settings, *, alpha: float = 0.05) -> Path:
    frame = registry_with_fdr(settings, alpha=alpha)
    out = settings.reports_dir / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "experiment_registry.csv"
    if frame.height:
        frame.write_csv(csv_path)
    doc = REPO_ROOT / "docs" / "results" / "experiment-registry.md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Experiment registry",
        "",
        "> **Exploratory, survivor-only.** Append-only log of every sensitivity and strategy "
        "configuration tested, including thin-sample and failed runs. FDR is Benjamini–Hochberg "
        f"at α={alpha} over every row with a finite p-value.",
        "",
        f"Rows: {frame.height}. Rejected at FDR: "
        + str(
            int(frame["reject_fdr"].sum()) if frame.height and "reject_fdr" in frame.columns else 0
        )
        + ".",
        "",
    ]
    if frame.height:
        show = frame.select(
            [
                c
                for c in (
                    "experiment_id",
                    "strategy",
                    "varied_param",
                    "varied_value",
                    "metric_n",
                    "metric_mean",
                    "p_value",
                    "fdr_q",
                    "reject_fdr",
                    "status",
                )
                if c in frame.columns
            ]
        )
        cols = show.columns
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join("---" for _ in cols) + "|")
        for r in show.iter_rows(named=True):
            cells = []
            for c in cols:
                v = r[c]
                if isinstance(v, float):
                    cells.append(f"{v:.4g}")
                else:
                    cells.append(str(v))
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    doc.write_text("\n".join(lines))
    return doc
