"""Validation classification and freeze lock (plan PR 18)."""

import polars as pl
import pytest

from insider_whales.config import load_settings
from insider_whales.evaluation.classify import classify_strategy
from insider_whales.evaluation.freeze import is_frozen, read_frozen_lock, write_frozen_configs
from insider_whales.evaluation.validation import run_validation
from insider_whales.guards import LockedSplitError, require_split_open


def test_classify_sample_bars():
    assert classify_strategy("S5", n_signals=200, n_issuers=80).verdict == "INCONCLUSIVE"
    assert classify_strategy("Sx", n_signals=50, n_issuers=20).verdict == "FAIL"
    assert classify_strategy("S0", n_signals=1000, n_issuers=200).verdict == "PROMISING"
    assert (
        classify_strategy(
            "S0",
            n_signals=1000,
            n_issuers=200,
            mean_excess=0.02,
            ann_excess=0.05,
            information_ratio=0.7,
            fdr_reject=True,
            stable=True,
        ).verdict
        == "PASS"
    )
    assert (
        classify_strategy(
            "S0", n_signals=1000, n_issuers=200, mean_excess=-0.01, ann_excess=-0.02
        ).verdict
        == "FAIL"
    )


def test_freeze_writes_lock_and_opens_final_test(tmp_path, monkeypatch):
    monkeypatch.setattr("insider_whales.evaluation.freeze.REPO_ROOT", tmp_path)
    monkeypatch.setattr("insider_whales.guards.REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        "insider_whales.evaluation.freeze.FROZEN_DIR", tmp_path / "configs" / "frozen"
    )
    monkeypatch.setattr(
        "insider_whales.guards.FROZEN_LOCK", tmp_path / "configs" / "frozen" / "frozen.lock"
    )
    # Minimal strategies file for the freeze snapshot.
    (tmp_path / "configs").mkdir(parents=True)
    (tmp_path / "configs" / "strategies.yaml").write_text(
        "S0_naive_buying:\n  codes: [P]\n  min_value: 25000\n  holding_days: 60\n"
        "S5_high_conviction:\n  min_value: 250000\n  holding_days: 60\n"
        "  roles: [ceo, cfo]\n  plan_status: not_known_scheduled\n"
        "  min_ownership_increase: 0.05\n  allow_new_position: true\n"
    )
    settings = load_settings(
        overrides={
            "paths": {"data_dir": str(tmp_path / "data"), "reports_dir": str(tmp_path / "r")}
        }
    )
    assert not is_frozen(tmp_path)
    with pytest.raises(LockedSplitError):
        require_split_open("final_test")
    lock = write_frozen_configs(
        settings,
        strategy_ids=["S0_naive_buying", "S5_high_conviction"],
        classifications={"S0_naive_buying": "PROMISING", "S5_high_conviction": "INCONCLUSIVE"},
        repo_root=tmp_path,
    )
    assert is_frozen(tmp_path)
    require_split_open("final_test")  # unlocked
    loaded = read_frozen_lock(tmp_path)
    assert loaded is not None and loaded["lock_hash"] == lock["lock_hash"]
    assert (tmp_path / "configs" / "frozen" / "S0_naive_buying.yaml").exists()
    assert loaded["strategies"]["S5_high_conviction"]["verdict"] == "INCONCLUSIVE"


def test_run_validation_checkpoint_without_data(tmp_path, monkeypatch):
    monkeypatch.setattr("insider_whales.evaluation.validation.REPO_ROOT", tmp_path)
    monkeypatch.setattr("insider_whales.evaluation.freeze.REPO_ROOT", tmp_path)
    monkeypatch.setattr("insider_whales.guards.REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        "insider_whales.guards.FROZEN_LOCK", tmp_path / "configs" / "frozen" / "frozen.lock"
    )
    (tmp_path / "configs").mkdir(parents=True)
    # Copy real strategies so freeze can snapshot the default set.
    import shutil

    from insider_whales.config import REPO_ROOT as REAL_ROOT

    shutil.copy(REAL_ROOT / "configs" / "strategies.yaml", tmp_path / "configs" / "strategies.yaml")
    settings = load_settings(
        overrides={
            "paths": {"data_dir": str(tmp_path / "data"), "reports_dir": str(tmp_path / "r")}
        }
    )
    # Empty signals → development-count fallback.
    result = run_validation(
        settings,
        strategies=["S0_naive_buying", "S5_high_conviction"],
        freeze=True,
        signals=pl.DataFrame(
            schema={
                "signal_id": pl.String,
                "strategy": pl.String,
                "issuer_cik": pl.String,
                "event_id": pl.String,
            }
        ),
    )
    verdicts = {c.strategy: c.verdict for c in result["classifications"]}
    # Development counts: S0 clears the sample bar → PROMISING without returns; S5 (355/214)
    # also clears the bar on development. Validation-thin S5 is covered separately.
    assert verdicts["S0_naive_buying"] == "PROMISING"
    assert verdicts["S5_high_conviction"] == "PROMISING"
    assert result["doc"].exists()
    assert "STOP for Saahil" in result["doc"].read_text()
    assert result["frozen"] is True
    assert (tmp_path / "configs" / "frozen" / "frozen.candidate.json").exists()
    assert not (tmp_path / "configs" / "frozen" / "frozen.lock").exists()


def test_s5_inconclusive_when_validation_thin():
    c = classify_strategy("S5_high_conviction", n_signals=180, n_issuers=90)
    assert c.verdict == "INCONCLUSIVE"
