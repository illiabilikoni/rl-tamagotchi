"""Atomic paired checkpoint save/load (PRD Section 15)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass
class PairedCheckpoint:
    """Complete paired state for deterministic resume and frozen demo playback.

    Must include both models, both optimizer states, RNG states
    (Python/NumPy/worlds/PyTorch/device), histories, collector phase,
    world states, counters, config hash/schema, package versions, and git revision.
    """

    config_dict: dict[str, Any]
    config_hash: str
    update_step: int
    total_rounds: int
    child_policy_version: int
    parent_policy_version: int
    child_model_state: dict[str, Any]
    parent_model_state: dict[str, Any]
    child_optimizer_state: dict[str, Any]
    parent_optimizer_state: dict[str, Any]
    world_states: list[dict[str, Any]]
    collector_state: dict[str, Any]
    rng_states: dict[str, Any]
    metadata: dict[str, Any]


def save_checkpoint(checkpoint: PairedCheckpoint, path: str | Path) -> Path:
    """Write checkpoint to a temporary file on the same filesystem and atomically replace."""
    raise NotImplementedError("Implement atomic checkpoint write per PRD Section 15.")


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> PairedCheckpoint:
    """Load a complete paired checkpoint."""
    raise NotImplementedError("Implement checkpoint loader per PRD Section 15.")
