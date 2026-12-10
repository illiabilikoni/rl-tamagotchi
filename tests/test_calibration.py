"""Tests for Stage 1 scripted baselines and reward calibration ordering (PRD Sections 8, 13)."""

from __future__ import annotations

from pathlib import Path

from care_game.config import load_config
from care_game.evaluation.calibrate import run_calibration

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_stage1_calibration_ordering_holds_on_default_config() -> None:
    cfg = load_config(CONFIG_DIR / "default.yaml")
    report = run_calibration(cfg, num_seeds=5, rounds_per_seed=500)

    by_name = {s.scenario_name: s for s in report.scenarios}
    safe = by_name["safe_feeding (appropriately_timed_assistance)"]
    falls = by_name["feeding_with_falls (self_feeding_child + waiting_parent)"]
    hunger = by_name["persistent_severe_hunger"]
    overeat = by_name["repeated_overconsumption"]
    unnecessary = by_name["unnecessary_assistance"]

    # PRD Section 8 required ordering: safe feeding > feeding with falls > persistent severe hunger
    assert report.ordering_passed is True
    assert safe.meals_per_100_rounds > 0.0
    assert safe.falls_per_1000_rounds < falls.falls_per_1000_rounds
    assert hunger.meals_per_100_rounds == 0.0
    assert overeat.mean_fullness >= safe.mean_fullness
    assert unnecessary.mean_parent_energy < safe.mean_parent_energy
    assert unnecessary.mean_parent_return < safe.mean_parent_return
