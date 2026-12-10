"""Tests for YAML preset loading and Pydantic configuration validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from care_game.config import (
    ParentObservationPreset,
    UpdateMode,
    WorldConfig,
    config_hash,
    load_config,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize(
    ("filename", "expected_preset"),
    [
        ("default.yaml", ParentObservationPreset.MAIN_PARTIAL),
        ("debug_full.yaml", ParentObservationPreset.DEBUG_FULL),
        ("main_partial.yaml", ParentObservationPreset.MAIN_PARTIAL),
        ("smoke.yaml", ParentObservationPreset.DEBUG_FULL),
    ],
)
def test_preset_configs_load_and_validate(
    filename: str,
    expected_preset: ParentObservationPreset,
) -> None:
    cfg = load_config(CONFIG_DIR / filename)
    assert cfg.observation.parent_preset == expected_preset
    assert cfg.training.update_mode == UpdateMode.SIMULTANEOUS
    assert len(config_hash(cfg)) == 64


def test_world_config_rejects_invalid_hysteresis() -> None:
    with pytest.raises(ValueError, match="crying_stop_threshold"):
        WorldConfig(crying_start_threshold=0.5, crying_stop_threshold=0.7)


def test_config_hash_is_deterministic() -> None:
    cfg_a = load_config(CONFIG_DIR / "default.yaml")
    cfg_b = load_config(CONFIG_DIR / "default.yaml")
    assert config_hash(cfg_a) == config_hash(cfg_b)
