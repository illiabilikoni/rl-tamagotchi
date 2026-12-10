"""Deterministic transition, timer, hysteresis, and reward tests (PRD Sections 7, 8)."""

from __future__ import annotations

import pytest

from care_game.config import RewardConfig, WorldConfig
from care_game.world import CareWorld, ChildAction, ParentAction


def test_meal_followed_by_help_down_retains_benefit_and_avoids_fall() -> None:
    world = CareWorld(
        WorldConfig(
            platform_start_distance=0,
            initial_hunger=0.80,
            initial_boredom=0.40,
            initial_fullness=0.10,
            fall_probability=1.0,  # Would guarantee fall if still elevated
        ),
        RewardConfig(),
        seed=42,
    )
    world.step_child(ChildAction.CLIMB_CHAIR)
    outcome_climb = world.step_parent(ParentAction.STEADY_CHAIR)
    # steadied_fall_probability=0.005; seed 42 does not fall
    assert outcome_climb.accidental_fall is False

    # Wait until on_chair (if accidental fall happened, fail loudly)
    assert world.state.on_chair is True

    world.step_child(ChildAction.EAT)
    outcome = world.step_parent(ParentAction.HELP_DOWN)

    assert outcome.meal_consumed is True
    assert outcome.fall_occurred is False
    assert world.state.on_chair is False
    assert world.state.food_portions == 1
    # Hunger: max(0, 0.80 + 0.02 - 0.60) + 0.02 = 0.24
    assert world.state.hunger == pytest.approx(0.24)
    # Boredom: (0.40 + 0.02) - 0.10 + 0.02 = 0.34
    assert world.state.boredom == pytest.approx(0.34)
    # Fullness: (0.10 - 0.03) + 0.35 - 0.03 = 0.39
    assert world.state.fullness == pytest.approx(0.39)


def test_injury_blocks_exactly_next_five_child_decisions() -> None:
    world = CareWorld(WorldConfig(platform_start_distance=0, fall_probability=0.0), RewardConfig())
    world.step_child(ChildAction.CLIMB_CHAIR)
    world.step_parent(ParentAction.WAIT)

    # Round 1: voluntary fall occurs immediately
    world.step_child(ChildAction.LEAVE_CHAIR)
    outcome = world.step_parent(ParentAction.WAIT)
    assert outcome.voluntary_fall is True
    assert outcome.accidental_fall is False
    assert world.state.injury_remaining == 5

    # Decisions 1..5 after fall: CLIMB_CHAIR must be blocked.
    for decision_idx in range(1, 6):
        assert bool(world.child_legal_mask()[ChildAction.CLIMB_CHAIR]) is False, decision_idx
        world.step_child(ChildAction.PLAY_TOY)
        world.step_parent(ParentAction.WAIT)

    # Decision 6 after fall: injury expired, CLIMB_CHAIR legal again.
    assert world.state.injury_remaining == 0
    assert bool(world.child_legal_mask()[ChildAction.CLIMB_CHAIR]) is True


def test_calm_covers_current_plus_next_two_rounds_and_does_not_stack() -> None:
    world = CareWorld(WorldConfig(calm_multiplier=0.25), RewardConfig())

    # Round 0: child cries voluntarily, parent calms -> current round intensity = 0.25
    world.step_child(ChildAction.CRY)
    out0 = world.step_parent(ParentAction.CALM)
    assert out0.crying_intensity == pytest.approx(0.25)
    assert world.state.calm_remaining == 2

    # Round 1: voluntary cry, parent calms again -> refreshes duration, does NOT stack to 0.0625
    world.step_child(ChildAction.CRY)
    out1 = world.step_parent(ParentAction.CALM)
    assert out1.crying_intensity == pytest.approx(0.25)
    assert world.state.calm_remaining == 2

    # Round 2 (next round 1 after calm): calm active (remaining 2 -> 1)
    world.step_child(ChildAction.CRY)
    out2 = world.step_parent(ParentAction.WAIT)
    assert out2.crying_intensity == pytest.approx(0.25)
    assert world.state.calm_remaining == 1

    # Round 3 (next round 2 after calm): calm active (remaining 1 -> 0)
    world.step_child(ChildAction.CRY)
    out3 = world.step_parent(ParentAction.WAIT)
    assert out3.crying_intensity == pytest.approx(0.25)
    assert world.state.calm_remaining == 0

    # Round 4: calm expired -> full crying intensity 1.0
    world.step_child(ChildAction.CRY)
    out4 = world.step_parent(ParentAction.WAIT)
    assert out4.crying_intensity == pytest.approx(1.0)


def test_need_cry_hysteresis_activation_and_deactivation() -> None:
    world = CareWorld(
        WorldConfig(
            initial_hunger=0.83,
            initial_boredom=0.30,
            hunger_growth=0.02,
            boredom_growth=0.0,
            play_boredom_reduction=0.0,
            crying_start_threshold=0.85,
            crying_stop_threshold=0.65,
        ),
        RewardConfig(),
    )
    assert world.state.need_cry_active is False

    # Round 0: hunger reaches 0.85 at step 8 -> hysteresis turns active at step 12
    world.step_child(ChildAction.PLAY_TOY)
    world.step_parent(ParentAction.WAIT)
    assert world.state.hunger == pytest.approx(0.85)
    assert world.state.need_cry_active is True
    assert world.state.crying_intensity == pytest.approx(1.0)

    # Drop hunger to 0.70 (still > stop_threshold 0.65) -> stays active
    world2 = CareWorld(
        WorldConfig(
            platform_start_distance=0,
            initial_hunger=0.86,
            initial_boredom=0.20,
            hunger_growth=0.0,
            boredom_growth=0.0,
            crying_extra_hunger=0.0,
            crying_extra_boredom=0.0,
            meal_hunger_reduction=0.16,
            meal_boredom_reduction=0.0,
            fall_probability=0.0,
        ),
        RewardConfig(),
    )
    assert world2.state.need_cry_active is True
    world2.step_child(ChildAction.CLIMB_CHAIR)
    world2.step_parent(ParentAction.WAIT)
    world2.step_child(ChildAction.EAT)  # hunger becomes 0.70 (> 0.65)
    world2.step_parent(ParentAction.WAIT)
    assert world2.state.hunger == pytest.approx(0.70)
    assert world2.state.need_cry_active is True

    # Eat again: hunger becomes 0.54 (<= 0.65) and boredom 0.20 (<= 0.65) -> deactivates
    world2.step_child(ChildAction.EAT)
    world2.step_parent(ParentAction.WAIT)
    assert world2.state.hunger == pytest.approx(0.54)
    assert world2.state.need_cry_active is False
    assert world2.state.crying_intensity == pytest.approx(0.0)


def test_food_refill_wraps_and_caps_at_capacity() -> None:
    world = CareWorld(
        WorldConfig(
            platform_start_distance=0,
            food_capacity=2,
            food_refill_interval=3,
            initial_food_portions=1,
            fall_probability=0.0,
        ),
        RewardConfig(),
    )
    # Refill phase: 0 -> 1 -> 2 -> wrap 0 (adds 1 -> 2)
    for expected_phase, expected_food in [(1, 1), (2, 1), (0, 2), (1, 2), (2, 2), (0, 2)]:
        world.step_child(ChildAction.PLAY_TOY)
        world.step_parent(ParentAction.WAIT)
        assert world.state.refill_phase == expected_phase
        assert world.state.food_portions == expected_food


def test_reward_formula_and_shared_benchmark_flag() -> None:
    w_cfg = WorldConfig(
        platform_start_distance=0,
        initial_hunger=0.50,
        initial_boredom=0.40,
        initial_fullness=0.80,
        initial_parent_energy=0.60,
        hunger_growth=0.0,
        boredom_growth=0.0,
        digestion=0.0,
        play_boredom_reduction=0.0,
        energy_recovery_on_wait=0.0,
        fall_probability=0.0,
    )
    r_cfg = RewardConfig(
        overfull_threshold=0.70,
        overfull_coefficient=5.0,
        child_fall_penalty=1.0,
        parent_energy_coefficient=0.10,
        shared_reward_benchmark=False,
    )
    world = CareWorld(w_cfg, r_cfg)
    world.step_child(ChildAction.CLIMB_CHAIR)
    world.step_parent(ParentAction.WAIT)

    # Voluntary fall adds fall penalty 1.0
    world.step_child(ChildAction.LEAVE_CHAIR)
    out = world.step_parent(ParentAction.WAIT)

    # Voluntary fall sets fall_cry_remaining=4, so step 7 intensity=1.0 and step 8 adds +0.005
    # to hunger (0.505) and boredom (0.405).
    # L_C = 0.505^2 + 0.405^2 + 5*(0.8-0.7)^2 + 1.0 = 1.46905
    expected_child = -(0.505**2 + 0.405**2 + 5.0 * (0.10**2) + 1.0)
    expected_parent = expected_child + 0.10 * 0.60
    assert out.child_reward == pytest.approx(expected_child)
    assert out.parent_reward == pytest.approx(expected_parent)

    shared_world = CareWorld(
        w_cfg,
        RewardConfig(shared_reward_benchmark=True),
    )
    shared_world.step_child(ChildAction.CLIMB_CHAIR)
    shared_world.step_parent(ParentAction.WAIT)
    shared_world.step_child(ChildAction.LEAVE_CHAIR)
    shared_out = shared_world.step_parent(ParentAction.WAIT)
    assert shared_out.child_reward == pytest.approx(shared_out.parent_reward)
    assert shared_out.parent_reward == pytest.approx(expected_parent)


def test_wait_caps_energy_at_one_and_steady_does_not_prevent_voluntary_fall() -> None:
    world = CareWorld(WorldConfig(platform_start_distance=0, fall_probability=0.0), RewardConfig())
    assert world.state.parent_energy == pytest.approx(1.0)
    world.step_child(ChildAction.CLIMB_CHAIR)
    world.step_parent(ParentAction.WAIT)
    assert world.state.parent_energy == pytest.approx(1.0)

    # Steadying round 1 does not stop voluntary LEAVE_CHAIR on round 2.
    world.step_child(ChildAction.CRY)
    world.step_parent(ParentAction.STEADY_CHAIR)
    world.step_child(ChildAction.LEAVE_CHAIR)
    out = world.step_parent(ParentAction.WAIT)
    assert out.voluntary_fall is True
    assert out.accidental_fall is False
    assert world.state.injury_remaining == 5

