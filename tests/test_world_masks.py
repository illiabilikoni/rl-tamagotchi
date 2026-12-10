"""Unit tests for CareWorld legal action masks and phase/action validation (PRD Section 6)."""

from __future__ import annotations

import numpy as np
import pytest

from care_game.config import RewardConfig, WorldConfig
from care_game.world import CareWorld, ChildAction, ParentAction, RoundPhase


def _make_world(seed: int = 0, **world_overrides: float | int) -> CareWorld:
    cfg = WorldConfig(**world_overrides)  # type: ignore[arg-type]
    return CareWorld(cfg, RewardConfig(), seed=seed)


def test_initial_child_and_parent_masks() -> None:
    world = _make_world()
    cmask = world.child_legal_mask()
    assert cmask.tolist() == [True, True, False, False, True, False]

    world.step_child(ChildAction.CRY)
    pmask = world.parent_legal_mask()
    # Child is on floor, parent has full energy -> WAIT and CALM only.
    assert pmask.tolist() == [True, True, False, False]


def test_platform_approach_climb_eat_and_food_depletion_masks() -> None:
    world = _make_world(fall_probability=0.0)
    # Distance 3 -> 2 -> 1 -> 0
    for expected_dist in (2, 1, 0):
        world.step_child(ChildAction.MOVE_PLATFORM)
        world.step_parent(ParentAction.WAIT)
        assert world.state.platform_distance == expected_dist

    cmask = world.child_legal_mask()
    assert cmask[ChildAction.MOVE_PLATFORM] is np.bool_(False)
    assert cmask[ChildAction.CLIMB_CHAIR] is np.bool_(True)

    world.step_child(ChildAction.CLIMB_CHAIR)
    # Child is elevated; parent can steady or help_down.
    pmask = world.parent_legal_mask()
    assert pmask.tolist() == [True, True, True, True]
    world.step_parent(ParentAction.WAIT)

    cmask_on_chair = world.child_legal_mask()
    assert cmask_on_chair.tolist() == [False, False, False, True, True, True]

    # Eat twice to empty food_portions (2 -> 1 -> 0).
    world.step_child(ChildAction.EAT)
    world.step_parent(ParentAction.WAIT)
    assert world.state.food_portions == 1
    assert bool(world.child_legal_mask()[ChildAction.EAT]) is True

    world.step_child(ChildAction.EAT)
    world.step_parent(ParentAction.WAIT)
    assert world.state.food_portions == 0
    assert bool(world.child_legal_mask()[ChildAction.EAT]) is False


def test_injury_blocks_move_and_climb_but_allows_play_and_cry() -> None:
    world = _make_world(platform_start_distance=0, fall_probability=0.0)
    world.step_child(ChildAction.CLIMB_CHAIR)
    world.step_parent(ParentAction.WAIT)
    world.step_child(ChildAction.LEAVE_CHAIR)
    world.step_parent(ParentAction.WAIT)

    assert world.state.on_chair is False
    assert world.state.injury_remaining == 5
    cmask = world.child_legal_mask()
    assert cmask[ChildAction.PLAY_TOY] is np.bool_(True)
    assert cmask[ChildAction.CRY] is np.bool_(True)
    assert cmask[ChildAction.MOVE_PLATFORM] is np.bool_(False)
    assert cmask[ChildAction.CLIMB_CHAIR] is np.bool_(False)


def test_parent_low_energy_masks_leave_wait_always_legal() -> None:
    world = _make_world(initial_parent_energy=0.04, platform_start_distance=0)
    world.step_child(ChildAction.CLIMB_CHAIR)
    pmask = world.parent_legal_mask()
    # steady_cost=0.03 (legal), calm_cost=0.05 (illegal), help_down_cost=0.08 (illegal)
    assert pmask.tolist() == [True, False, True, False]

    world.step_parent(ParentAction.STEADY_CHAIR)
    assert world.state.parent_energy == pytest.approx(0.01)

    world.step_child(ChildAction.CRY)
    pmask_depleted = world.parent_legal_mask()
    assert pmask_depleted.tolist() == [True, False, False, False]


def test_phase_and_invalid_action_errors() -> None:
    world = _make_world()
    assert world.state.phase == RoundPhase.AWAITING_CHILD

    with pytest.raises(RuntimeError, match="awaiting_child"):
        world.step_parent(ParentAction.WAIT)

    with pytest.raises(ValueError, match="Illegal ChildAction"):
        world.step_child(ChildAction.EAT)

    with pytest.raises(ValueError, match="Invalid ChildAction"):
        world.step_child(99)

    with pytest.raises(ValueError, match="Boolean"):
        world.step_child(True)  # type: ignore[arg-type]

    world.step_child(ChildAction.CRY)
    assert world.state.phase == RoundPhase.AWAITING_PARENT

    with pytest.raises(RuntimeError, match="awaiting_parent"):
        world.step_child(ChildAction.CRY)

    with pytest.raises(ValueError, match="Illegal ParentAction"):
        world.step_parent(ParentAction.HELP_DOWN)
