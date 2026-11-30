"""Access guards for the research splits.

The final-test split stays locked until strategy configurations are frozen (`configs/frozen/`
with a `frozen.lock`, written by `insider-whales freeze`). The validation split may be read only
by code that asks for it explicitly, so development work cannot drift into it by accident.
"""

from __future__ import annotations

from insider_whales.config import REPO_ROOT, Settings

FROZEN_LOCK = REPO_ROOT / "configs" / "frozen" / "frozen.lock"
SPLITS = ("warmup", "development", "validation", "final_test")


class LockedSplitError(RuntimeError):
    """Raised when code asks for data in a split that is not yet open."""


def require_split_open(split: str, *, allow_validation: bool = False) -> None:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose from {', '.join(SPLITS)}")
    if split == "final_test" and not FROZEN_LOCK.exists():
        raise LockedSplitError(
            "the final-test split (2023 onward) is locked until strategies are frozen "
            "(`insider-whales freeze` writes configs/frozen/frozen.lock)"
        )
    if split == "validation" and not allow_validation:
        raise LockedSplitError(
            "the validation split (2021-2022) is only opened for final strategy selection; "
            "pass allow_validation=True (CLI: --allow-validation) deliberately"
        )


def split_window(settings: Settings, split: str):
    return getattr(settings.splits, split)
