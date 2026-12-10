"""Scripted test-only baseline policies for Stage 1 calibration (PRD Sections 8, 13)."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from care_game.world import ChildAction, ParentAction, WorldState


class PolicyProtocol(Protocol):
    """Minimal actor policy interface for evaluation and scripted calibration fixtures.

    Note: Scripted policies are strictly test/calibration fixtures and MUST NEVER
    enter RL training buffers or imitation supervision.
    """

    def select_action(
        self,
        obs: np.ndarray,
        legal_mask: np.ndarray,
        state: WorldState | None = None,
        rng: np.random.Generator | None = None,
    ) -> int:
        """Select a legal action ID."""
        ...


def _first_legal(legal_mask: np.ndarray, preferred: list[int]) -> int:
    for action_id in preferred:
        if bool(legal_mask[action_id]):
            return action_id
    legal = np.flatnonzero(legal_mask)
    if len(legal) == 0:
        raise RuntimeError("No legal actions available in mask.")
    return int(legal[0])


class RandomLegalPolicy:
    """Uniform random policy over legal actions."""

    def select_action(
        self,
        obs: np.ndarray,
        legal_mask: np.ndarray,
        state: WorldState | None = None,
        rng: np.random.Generator | None = None,
    ) -> int:
        legal = np.flatnonzero(legal_mask)
        if len(legal) == 0:
            raise RuntimeError("No legal actions available in mask.")
        generator = rng if rng is not None else np.random.default_rng()
        return int(generator.choice(legal))


class SelfFeedingChildPolicy:
    """Scripted competent child fixture that approaches food, eats when needed, and plays."""

    def __init__(self, *, jump_when_done: bool = False) -> None:
        self.jump_when_done = jump_when_done

    def select_action(
        self,
        obs: np.ndarray,
        legal_mask: np.ndarray,
        state: WorldState | None = None,
        rng: np.random.Generator | None = None,
    ) -> int:
        if state is None:
            raise ValueError("SelfFeedingChildPolicy requires WorldState.")
        if state.on_chair:
            if (
                bool(legal_mask[ChildAction.EAT])
                and state.hunger >= 0.25
                and state.fullness <= 0.45
            ):
                return int(ChildAction.EAT)
            if self.jump_when_done and bool(legal_mask[ChildAction.LEAVE_CHAIR]):
                return int(ChildAction.LEAVE_CHAIR)
            return int(ChildAction.CRY)

        # On floor: one-time platform setup first.
        if bool(legal_mask[ChildAction.MOVE_PLATFORM]):
            return int(ChildAction.MOVE_PLATFORM)

        wants_food = (
            state.food_portions > 0
            and state.hunger >= 0.25
            and state.fullness <= 0.35
            and state.hunger >= state.boredom - 0.15
        )
        if wants_food and bool(legal_mask[ChildAction.CLIMB_CHAIR]):
            return int(ChildAction.CLIMB_CHAIR)
        if state.boredom >= 0.15 and bool(legal_mask[ChildAction.PLAY_TOY]):
            return int(ChildAction.PLAY_TOY)
        if wants_food and bool(legal_mask[ChildAction.CLIMB_CHAIR]):
            return int(ChildAction.CLIMB_CHAIR)
        return _first_legal(legal_mask, [int(ChildAction.PLAY_TOY), int(ChildAction.CRY)])


class PlayOnlyChildPolicy:
    """Scripted persistent-hunger fixture that plays/cries and never eats."""

    def select_action(
        self,
        obs: np.ndarray,
        legal_mask: np.ndarray,
        state: WorldState | None = None,
        rng: np.random.Generator | None = None,
    ) -> int:
        return _first_legal(legal_mask, [int(ChildAction.PLAY_TOY), int(ChildAction.CRY)])


class OvereatingChildPolicy:
    """Scripted overconsumption fixture that climbs and eats whenever food is available."""

    def select_action(
        self,
        obs: np.ndarray,
        legal_mask: np.ndarray,
        state: WorldState | None = None,
        rng: np.random.Generator | None = None,
    ) -> int:
        if state is None:
            raise ValueError("OvereatingChildPolicy requires WorldState.")
        if state.on_chair:
            if bool(legal_mask[ChildAction.EAT]):
                return int(ChildAction.EAT)
            if state.boredom >= 0.30 and bool(legal_mask[ChildAction.LEAVE_CHAIR]):
                return int(ChildAction.LEAVE_CHAIR)
            return int(ChildAction.CRY)
        if bool(legal_mask[ChildAction.MOVE_PLATFORM]):
            return int(ChildAction.MOVE_PLATFORM)
        if state.food_portions > 0 and bool(legal_mask[ChildAction.CLIMB_CHAIR]):
            return int(ChildAction.CLIMB_CHAIR)
        return _first_legal(legal_mask, [int(ChildAction.PLAY_TOY), int(ChildAction.CRY)])


class WaitingParentPolicy:
    """Scripted parent fixture that always chooses WAIT."""

    def select_action(
        self,
        obs: np.ndarray,
        legal_mask: np.ndarray,
        state: WorldState | None = None,
        rng: np.random.Generator | None = None,
    ) -> int:
        return int(ParentAction.WAIT)


class CaregivingParentPolicy:
    """Scripted parent fixture providing appropriately timed assistance."""

    def select_action(
        self,
        obs: np.ndarray,
        legal_mask: np.ndarray,
        state: WorldState | None = None,
        rng: np.random.Generator | None = None,
    ) -> int:
        if state is None:
            raise ValueError("CaregivingParentPolicy requires WorldState.")
        if state.on_chair:
            # Just climbed with food available -> steady chair for the upcoming meal round.
            if (
                state.last_child_action == int(ChildAction.CLIMB_CHAIR)
                and state.food_portions > 0
                and bool(legal_mask[ParentAction.STEADY_CHAIR])
            ):
                return int(ParentAction.STEADY_CHAIR)
            # Finished eating or waiting on chair -> safe descent.
            if bool(legal_mask[ParentAction.HELP_DOWN]):
                return int(ParentAction.HELP_DOWN)
            if bool(legal_mask[ParentAction.STEADY_CHAIR]):
                return int(ParentAction.STEADY_CHAIR)
        if state.crying_intensity >= 0.99 and bool(legal_mask[ParentAction.CALM]):
            return int(ParentAction.CALM)
        return int(ParentAction.WAIT)


class OveractiveParentPolicy:
    """Scripted unnecessary-assistance fixture that wastes energy calming and intervening."""

    def select_action(
        self,
        obs: np.ndarray,
        legal_mask: np.ndarray,
        state: WorldState | None = None,
        rng: np.random.Generator | None = None,
    ) -> int:
        if state is None:
            raise ValueError("OveractiveParentPolicy requires WorldState.")
        # Immediately pulls child down even before eating, or calms even when quiet.
        if bool(legal_mask[ParentAction.HELP_DOWN]):
            return int(ParentAction.HELP_DOWN)
        if bool(legal_mask[ParentAction.CALM]):
            return int(ParentAction.CALM)
        return int(ParentAction.WAIT)
