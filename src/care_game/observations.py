"""Versioned, named observation schemas and builders (PRD Section 9)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from care_game.config import ParentObservationPreset, WorldConfig
from care_game.world import ChildAction, WorldState

CHILD_OBSERVATION_SCHEMA_VERSION = "1.0"
PARENT_OBSERVATION_SCHEMA_VERSION = "1.0"

_MAX_PLATFORM_DISTANCE = 3.0

# Child observation excludes parent energy, action, identity, policy version, and calming timer.
CHILD_FEATURE_NAMES: tuple[str, ...] = (
    "hunger",
    "boredom",
    "fullness",
    "injury_norm",
    "on_chair",
    "platform_distance_norm",
    "food_norm",
    "refill_phase_norm",
    "crying_intensity",
)

PARENT_MAIN_PARTIAL_FEATURE_NAMES: tuple[str, ...] = (
    "on_chair",
    "injured_indicator",
    "platform_distance_norm",
    "food_norm",
    "refill_phase_norm",
    "crying_intensity",
    "parent_energy",
    "child_action_play_toy",
    "child_action_move_platform",
    "child_action_climb_chair",
    "child_action_eat",
    "child_action_cry",
    "child_action_leave_chair",
)

PARENT_DEBUG_FULL_FEATURE_NAMES: tuple[str, ...] = (
    *PARENT_MAIN_PARTIAL_FEATURE_NAMES,
    "hunger",
    "boredom",
    "fullness",
    "injury_norm",
    "need_cry_active",
    "fall_cry_norm",
    "calm_norm",
)


@dataclass(frozen=True)
class ObservationSpec:
    """Metadata describing an observation vector schema."""

    schema_version: str
    feature_names: tuple[str, ...]

    @property
    def dim(self) -> int:
        return len(self.feature_names)


def child_observation_spec() -> ObservationSpec:
    """Return the versioned child observation specification."""
    return ObservationSpec(
        schema_version=CHILD_OBSERVATION_SCHEMA_VERSION,
        feature_names=CHILD_FEATURE_NAMES,
    )


def parent_observation_spec(preset: ParentObservationPreset) -> ObservationSpec:
    """Return the versioned parent observation specification for the given preset."""
    if preset == ParentObservationPreset.DEBUG_FULL:
        names = PARENT_DEBUG_FULL_FEATURE_NAMES
    elif preset == ParentObservationPreset.MAIN_PARTIAL:
        names = PARENT_MAIN_PARTIAL_FEATURE_NAMES
    else:
        raise ValueError(f"Unsupported parent observation preset: {preset}")
    return ObservationSpec(
        schema_version=PARENT_OBSERVATION_SCHEMA_VERSION,
        feature_names=names,
    )


def build_child_observation(state: WorldState, world_config: WorldConfig) -> np.ndarray:
    """Build normalized float32 child observation vector (PRD Section 9)."""
    return np.array(
        [
            state.hunger,
            state.boredom,
            state.fullness,
            state.injury_remaining / float(world_config.injury_ticks),
            1.0 if state.on_chair else 0.0,
            state.platform_distance / _MAX_PLATFORM_DISTANCE,
            state.food_portions / float(world_config.food_capacity),
            state.refill_phase / float(world_config.food_refill_interval),
            state.crying_intensity,
        ],
        dtype=np.float32,
    )


def build_parent_observation(
    state: WorldState,
    world_config: WorldConfig,
    preset: ParentObservationPreset,
) -> np.ndarray:
    """Build normalized float32 parent observation vector (PRD Section 9)."""
    num_child_actions = len(ChildAction)
    child_action_one_hot = [0.0] * num_child_actions
    if state.last_child_action is not None:
        if not (0 <= state.last_child_action < num_child_actions):
            raise ValueError(f"Invalid last_child_action: {state.last_child_action}")
        child_action_one_hot[state.last_child_action] = 1.0

    partial_features = [
        1.0 if state.on_chair else 0.0,
        1.0 if state.injury_remaining > 0 else 0.0,
        state.platform_distance / _MAX_PLATFORM_DISTANCE,
        state.food_portions / float(world_config.food_capacity),
        state.refill_phase / float(world_config.food_refill_interval),
        state.crying_intensity,
        state.parent_energy,
        *child_action_one_hot,
    ]
    if preset == ParentObservationPreset.MAIN_PARTIAL:
        return np.array(partial_features, dtype=np.float32)

    if preset == ParentObservationPreset.DEBUG_FULL:
        full_features = [
            *partial_features,
            state.hunger,
            state.boredom,
            state.fullness,
            state.injury_remaining / float(world_config.injury_ticks),
            1.0 if state.need_cry_active else 0.0,
            state.fall_cry_remaining / float(world_config.fall_cry_ticks),
            state.calm_remaining / float(world_config.calm_ticks),
        ]
        return np.array(full_features, dtype=np.float32)

    raise ValueError(f"Unsupported parent observation preset: {preset}")
