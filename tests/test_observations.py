"""Tests for observation builders, bounds, child isolation, and partial-parent isolation."""

from __future__ import annotations

import numpy as np

from care_game.config import ParentObservationPreset, RewardConfig, WorldConfig
from care_game.observations import (
    build_child_observation,
    build_parent_observation,
    child_observation_spec,
    parent_observation_spec,
)
from care_game.world import CareWorld, ChildAction, ParentAction


def test_observation_shapes_dtypes_and_bounds() -> None:
    w_cfg = WorldConfig()
    world = CareWorld(w_cfg, RewardConfig(), seed=0)
    world.step_child(ChildAction.CRY)

    c_obs = build_child_observation(world.state, w_cfg)
    assert c_obs.dtype == np.float32
    assert c_obs.shape == (child_observation_spec().dim,)
    assert np.all((c_obs >= 0.0) & (c_obs <= 1.0))

    p_partial = build_parent_observation(
        world.state, w_cfg, ParentObservationPreset.MAIN_PARTIAL
    )
    assert p_partial.dtype == np.float32
    assert p_partial.shape == (parent_observation_spec(ParentObservationPreset.MAIN_PARTIAL).dim,)
    assert np.all((p_partial >= 0.0) & (p_partial <= 1.0))

    p_full = build_parent_observation(world.state, w_cfg, ParentObservationPreset.DEBUG_FULL)
    assert p_full.dtype == np.float32
    assert p_full.shape == (parent_observation_spec(ParentObservationPreset.DEBUG_FULL).dim,)
    assert np.all((p_full >= 0.0) & (p_full <= 1.0))


def test_child_observation_excludes_parent_state() -> None:
    w_cfg = WorldConfig()
    world = CareWorld(w_cfg, RewardConfig(), seed=0)
    base_state = world.state

    altered = base_state.copy()
    altered.parent_energy = 0.05
    altered.last_parent_action = int(ParentAction.CALM)
    altered.last_parent_reward = -12.34
    altered.calm_remaining = 2

    obs_base = build_child_observation(base_state, w_cfg)
    obs_altered = build_child_observation(altered, w_cfg)
    assert np.array_equal(obs_base, obs_altered)


def test_main_partial_parent_hides_needs_and_internal_counters_and_no_mask_leakage() -> None:
    w_cfg = WorldConfig()
    world_a = CareWorld(w_cfg, RewardConfig(), seed=0)
    world_a.step_child(ChildAction.MOVE_PLATFORM)

    state_a = world_a.state
    state_b = state_a.copy()
    # Mutate hidden variables only: h, b, s, need_cry_active, fall_cry_remaining, calm_remaining,
    # and exact injury tick count (keeping > 0 indicator identical).
    state_a.injury_remaining = 5
    state_b.injury_remaining = 1
    state_b.hunger = 0.99
    state_b.boredom = 0.98
    state_b.fullness = 0.95
    state_b.need_cry_active = True
    state_b.fall_cry_remaining = 3
    state_b.calm_remaining = 2

    obs_a = build_parent_observation(state_a, w_cfg, ParentObservationPreset.MAIN_PARTIAL)
    obs_b = build_parent_observation(state_b, w_cfg, ParentObservationPreset.MAIN_PARTIAL)
    assert np.array_equal(obs_a, obs_b)

    # Full preset must reflect the hidden differences.
    full_a = build_parent_observation(state_a, w_cfg, ParentObservationPreset.DEBUG_FULL)
    full_b = build_parent_observation(state_b, w_cfg, ParentObservationPreset.DEBUG_FULL)
    assert not np.array_equal(full_a, full_b)

    # Parent legal masks depend only on on_chair and parent_energy (observed in main_partial).
    world_b = CareWorld(w_cfg, RewardConfig(), seed=0)
    payload_b = world_a.state_dict()
    payload_b["state"] = {
        **payload_b["state"],
        "hunger": 0.99,
        "boredom": 0.98,
        "fullness": 0.95,
        "calm_remaining": 2,
    }
    world_b.load_state_dict(payload_b)
    assert np.array_equal(world_a.parent_legal_mask(), world_b.parent_legal_mask())
