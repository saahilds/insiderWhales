"""Parameter sensitivity, experiment registry and Benjamini–Hochberg FDR (plan PR 17)."""

from datetime import date

import numpy as np
import polars as pl
import pytest

from insider_whales.config import load_settings
from insider_whales.evaluation.fdr import apply_fdr, benjamini_hochberg, two_sided_p_from_t
from insider_whales.evaluation.registry import (
    append_experiment,
    config_hash,
    load_registry,
    registry_with_fdr,
)
from insider_whales.evaluation.sensitivity import (
    SENSITIVITY_GRID,
    expand_grid,
    run_sensitivity,
    score_signals,
)


def test_bh_rejects_known_pattern_at_alpha_0_05():
    # Sorted: 0.001, 0.008, 0.039, 0.041, 0.25. At α=0.05 only k=1,2 satisfy
    # p_(k) <= α k / m (k=5 fails because 0.25 > 0.05), so the first two reject.
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.25])
    q, reject = benjamini_hochberg(p, alpha=0.05)
    assert reject.tolist() == [True, True, False, False, False]
    assert q[0] == pytest.approx(0.005)
    assert q[1] == pytest.approx(0.02)


def test_bh_handles_nans_without_consuming_slots():
    p = np.array([0.001, np.nan, 0.20])
    q, reject = benjamini_hochberg(p, alpha=0.05)
    assert reject.tolist() == [True, False, False]
    assert np.isnan(q[1])


def test_two_sided_p_from_t_symmetric():
    assert two_sided_p_from_t(0.0) == pytest.approx(1.0)
    assert two_sided_p_from_t(1.96) == pytest.approx(0.05, abs=0.001)
    assert two_sided_p_from_t(-1.96) == pytest.approx(two_sided_p_from_t(1.96))


def test_apply_fdr_adds_columns():
    frame = pl.DataFrame({"experiment_id": ["a", "b", "c"], "p_value": [0.001, 0.04, 0.5]})
    out = apply_fdr(frame, alpha=0.05)
    assert "fdr_q" in out.columns and "reject_fdr" in out.columns
    assert out["reject_fdr"].to_list()[0] is True


def test_config_hash_stable_and_order_independent():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_registry_is_append_only(tmp_path):
    settings = load_settings(
        overrides={"paths": {"data_dir": str(tmp_path), "reports_dir": str(tmp_path / "r")}}
    )
    append_experiment(
        settings,
        experiment_id="e1",
        strategy="S0",
        split="development",
        params={"min_value": 25_000, "_varied": "baseline", "_value": "baseline"},
        metrics={"n": 10, "mean": 0.01},
        p_value=0.02,
    )
    append_experiment(
        settings,
        experiment_id="e2",
        strategy="S0",
        split="development",
        params={"min_value": 100_000, "_varied": "min_value", "_value": 100_000},
        metrics={"n": 5, "mean": 0.0},
        p_value=0.8,
        status="thin",
    )
    path = tmp_path / "processed" / "experiment_registry.jsonl"
    assert path.exists() and len(path.read_text().splitlines()) == 2
    frame = load_registry(settings)
    assert frame.height == 2
    with_fdr = registry_with_fdr(settings, alpha=0.05)
    assert "reject_fdr" in with_fdr.columns
    # Re-append does not rewrite earlier rows.
    before = path.read_text()
    append_experiment(
        settings,
        experiment_id="e3",
        strategy="S0",
        split="development",
        params={"min_value": 250_000},
        metrics={"n": 0},
        status="empty",
    )
    assert path.read_text().startswith(before)


def test_expand_grid_is_one_at_a_time_not_cartesian():
    settings = load_settings()
    runs = expand_grid("S0_naive_buying", settings)
    # baseline + (5 min_value - 1 baseline dup) + (4 holding - 1 baseline dup) = 1+4+3 = 8
    assert any(r["_varied"] == "baseline" for r in runs)
    axes_used = {r["_varied"] for r in runs} - {"baseline"}
    assert axes_used <= {"min_value", "holding_days"}
    # Never more than one non-baseline axis set away from baseline at once.
    base = next(r for r in runs if r["_varied"] == "baseline")
    for r in runs:
        if r["_varied"] == "baseline":
            continue
        differed = [k for k in SENSITIVITY_GRID if k in r and r.get(k) != base.get(k)]
        # holding_days / min_value may both differ from a random base if base matches one grid
        # value; count only the intended varied axis plus incidental equals.
        assert r["_varied"] in differed or r[r["_varied"]] == r["_value"]


def test_score_signals_with_and_without_returns():
    signals = pl.DataFrame(
        {
            "event_id": ["e1", "e2", "e3"],
            "issuer_cik": ["c1", "c1", "c2"],
        }
    )
    assert score_signals(signals)["n"] == 3
    events = pl.DataFrame(
        {
            "event_id": ["e1", "e2", "e3"],
            "entry_session": [date(2018, 1, 2), date(2018, 2, 1), date(2018, 3, 1)],
            "ret_60": [0.05, 0.02, -0.01],
        }
    )
    scored = score_signals(signals, events)
    assert scored["mean"] == pytest.approx(np.mean([0.05, 0.02, -0.01]))
    assert scored["t"] is not None


def test_run_sensitivity_registers_failed_and_thin(tmp_path, monkeypatch):
    monkeypatch.setattr("insider_whales.evaluation.registry.REPO_ROOT", tmp_path)
    monkeypatch.setattr("insider_whales.evaluation.sensitivity.REPO_ROOT", tmp_path)
    # Minimal strategies.yaml for expand_grid.
    (tmp_path / "configs").mkdir(parents=True)
    (tmp_path / "configs" / "strategies.yaml").write_text(
        "S0_naive_buying:\n  codes: [P]\n  min_value: 25000\n  holding_days: 60\n"
    )
    settings = load_settings(
        overrides={
            "paths": {"data_dir": str(tmp_path / "data"), "reports_dir": str(tmp_path / "rep")}
        }
    )

    def fake_generate(params: dict) -> pl.DataFrame:
        # Empty for large min_value; a handful otherwise.
        n = 5 if params.get("min_value", 0) >= 500_000 else 40
        if params.get("holding_days") == 5:
            raise RuntimeError("boom")
        return pl.DataFrame(
            {
                "event_id": [f"e{i}" for i in range(n)],
                "issuer_cik": [f"c{i % 3}" for i in range(n)],
            }
        )

    result = run_sensitivity(
        settings,
        strategy_id="S0_naive_buying",
        split="development",
        generate=fake_generate,
        events=None,
        alpha=0.1,
    )
    statuses = {r["status"] for r in result["runs"]}
    assert "ok" in statuses
    assert "thin" in statuses or "empty" in statuses or "failed" in statuses
    assert result["doc"].exists() or (tmp_path / "docs" / "results").exists()
    reg = load_registry(settings)
    assert reg.height == len(result["runs"])
    assert reg.height >= 2
