"""Freeze selected strategy configs into `configs/frozen/` with `frozen.lock`.

Writing the lock is what opens the final-test split in `guards.require_split_open`. The
Milestone 3 checkpoint stops here: Saahil reviews the frozen set before anyone computes
2023+ returns (Milestone 4). This module never reads prices or outcomes in the final-test
window.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from insider_whales.config import REPO_ROOT, Settings
from insider_whales.evaluation.registry import config_hash, git_commit
from insider_whales.strategies.registry import load_strategy_configs

FROZEN_DIR = REPO_ROOT / "configs" / "frozen"
FROZEN_LOCK = FROZEN_DIR / "frozen.lock"

# Default freeze set: primary research strategies. S1B is 2023+ only (never tuned).
# S7 short reading stays exploratory; the long-side uses (avoid/exit) are frozen as metadata.
DEFAULT_FREEZE = (
    "S0_naive_buying",
    "S1_meaningful_buying",
    "S2_cluster_buying",
    "S3_opportunistic_buying",
    "S4A_no_fundamental_filter",
    "S4B_positive_fcf",
    "S4C_positive_fcf_and_revenue_growth",
    "S5_high_conviction",
    "S6_successful_insiders",
    "S7_unusual_selling",
    "S7N_naive_selling",
)


def frozen_dir(repo_root: Path | None = None) -> Path:
    return (repo_root or REPO_ROOT) / "configs" / "frozen"


def write_frozen_configs(
    settings: Settings,
    *,
    strategy_ids: list[str] | None = None,
    classifications: dict[str, str] | None = None,
    notes: str = "",
    repo_root: Path | None = None,
    write_lock: bool = True,
) -> dict[str, Any]:
    """Snapshot selected strategies into configs/frozen/.

    When `write_lock` is True, also writes `frozen.lock` (opens final-test). The Milestone 3
    checkpoint commits YAML candidates first; Saahil approves, then someone runs freeze with
    the lock. Does not compute any returns.
    """
    root = repo_root or REPO_ROOT
    out = frozen_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    configs = load_strategy_configs(root / "configs" / "strategies.yaml")
    selected = list(strategy_ids or DEFAULT_FREEZE)
    missing = [s for s in selected if s not in configs]
    if missing:
        raise ValueError(f"unknown strategies: {missing}")

    snapshots: dict[str, Any] = {}
    for sid in selected:
        params = dict(configs[sid])
        snap = {
            "strategy": sid,
            "params": params,
            "config_hash": config_hash({"strategy": sid, **params}),
            "verdict": (classifications or {}).get(sid, "PENDING_REVIEW"),
        }
        snapshots[sid] = snap
        path = out / f"{sid}.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "strategy": sid,
                    "params": params,
                    "config_hash": snap["config_hash"],
                    "verdict": snap["verdict"],
                    "label": "exploratory / survivor-only",
                },
                sort_keys=True,
            )
        )

    lock = {
        "frozen_at": datetime.now(UTC).isoformat(),
        "git_commit": git_commit(),
        "seed": settings.seed,
        "settings_hash": settings.config_hash(),
        "strategies": {
            sid: {
                "config_hash": snapshots[sid]["config_hash"],
                "verdict": snapshots[sid]["verdict"],
            }
            for sid in selected
        },
        "lock_hash": "",  # filled below
        "notes": notes
        or (
            "Milestone 3 freeze. Saahil must approve this set before any 2023+ returns "
            "(final-test split). Results remain exploratory / survivor-only."
        ),
        "label": "exploratory / survivor-only",
    }
    digest_src = {k: v for k, v in lock.items() if k != "lock_hash"}
    lock["lock_hash"] = hashlib.sha256(
        json.dumps(digest_src, sort_keys=True, default=str).encode()
    ).hexdigest()
    if write_lock:
        (out / "frozen.lock").write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    else:
        (out / "frozen.candidate.json").write_text(
            json.dumps(lock, indent=2, sort_keys=True) + "\n"
        )
    return lock


def read_frozen_lock(repo_root: Path | None = None) -> dict[str, Any] | None:
    path = frozen_dir(repo_root) / "frozen.lock"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def is_frozen(repo_root: Path | None = None) -> bool:
    return (frozen_dir(repo_root) / "frozen.lock").exists()
