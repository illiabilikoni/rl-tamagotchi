"""Single-world deterministic simulator and action definitions (PRD Sections 5, 6, 7, 8)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum, StrEnum

import numpy as np

from care_game.config import RewardConfig, WorldConfig


class ChildAction(IntEnum):
    """Fixed child action IDs (PRD Section 6)."""

    PLAY_TOY = 0
    MOVE_PLATFORM = 1
    CLIMB_CHAIR = 2
    EAT = 3
    CRY = 4
    LEAVE_CHAIR = 5


class ParentAction(IntEnum):
    """Fixed parent action IDs (PRD Section 6)."""

    WAIT = 0
    CALM = 1
    STEADY_CHAIR = 2
    HELP_DOWN = 3


class RoundPhase(StrEnum):
    """Phase-checked two-stage turn order within each round (PRD Section 7)."""

    AWAITING_CHILD = "awaiting_child"
    AWAITING_PARENT = "awaiting_parent"


@dataclass
class WorldState:
    """Complete serializable true state of one CareWorld (PRD Section 5)."""

    hunger: float
    boredom: float
    fullness: float
    parent_energy: float
    platform_distance: int
    on_chair: bool
    injury_remaining: int
    food_portions: int
    refill_phase: int
    need_cry_active: bool
    fall_cry_remaining: int
    calm_remaining: int
    crying_intensity: float
    round_index: int

    phase: RoundPhase = RoundPhase.AWAITING_CHILD
    last_child_action: int | None = None
    last_parent_action: int | None = None
    last_child_reward: float = 0.0
    last_parent_reward: float = 0.0

    # Round-scoped transient flags (must remain serializable for mid-round resume).
    round_fall_occurred: bool = False
    round_voluntary_fall: bool = False
    round_accidental_fall: bool = False
    round_meal_consumed: bool = False
    round_steady_active: bool = False
    round_voluntary_cry: bool = False
    round_injury_created_or_refreshed: bool = False
    round_fall_cry_created_or_refreshed: bool = False
    round_calm_created_or_refreshed: bool = False

    def copy(self) -> WorldState:
        """Return a shallow copy of this state."""
        return replace(self)


@dataclass(frozen=True)
class RoundOutcome:
    """Summary of one completed round after step_parent."""

    round_index: int
    child_reward: float
    parent_reward: float
    fall_occurred: bool
    voluntary_fall: bool
    accidental_fall: bool
    meal_consumed: bool
    crying_intensity: float


class CareWorld:
    """Authoritative sequential simulator for one child-parent care world.

    Implementation must enforce the exact 13-step round transition order
    defined in PRD Section 7 and compute rewards per PRD Section 8.
    """

    def __init__(
        self,
        world_config: WorldConfig,
        reward_config: RewardConfig,
        seed: int = 0,
    ) -> None:
        self.world_config = world_config
        self.reward_config = reward_config
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self._state = self._make_initial_state()

    def _make_initial_state(self) -> WorldState:
        cfg = self.world_config
        return WorldState(
            hunger=cfg.initial_hunger,
            boredom=cfg.initial_boredom,
            fullness=cfg.initial_fullness,
            parent_energy=cfg.initial_parent_energy,
            platform_distance=cfg.platform_start_distance,
            on_chair=False,
            injury_remaining=0,
            food_portions=cfg.initial_food_portions,
            refill_phase=cfg.initial_refill_phase,
            need_cry_active=False,
            fall_cry_remaining=0,
            calm_remaining=0,
            crying_intensity=0.0,
            round_index=0,
        )

    @property
    def state(self) -> WorldState:
        """Return a copy of the current true world state."""
        return self._state.copy()

    def reset(self, seed: int | None = None) -> WorldState:
        """Reset world state and optionally reseed the world RNG."""
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)
        self._state = self._make_initial_state()
        return self.state

    def child_legal_mask(self) -> np.ndarray:
        """Return boolean legality mask of shape (len(ChildAction),)."""
        raise NotImplementedError("Implement child action legality mask per PRD Section 6.")

    def parent_legal_mask(self) -> np.ndarray:
        """Return boolean legality mask of shape (len(ParentAction),)."""
        raise NotImplementedError("Implement parent action legality mask per PRD Section 6.")

    def step_child(self, action: ChildAction | int) -> WorldState:
        """Execute steps 1-4 of PRD Section 7 (must be in AWAITING_CHILD phase)."""
        raise NotImplementedError("Implement child half-round transition per PRD Section 7.")

    def step_parent(self, action: ParentAction | int) -> RoundOutcome:
        """Execute steps 5-13 of PRD Section 7 (must be in AWAITING_PARENT phase)."""
        raise NotImplementedError("Implement parent half-round transition per PRD Section 7.")

    def state_dict(self) -> dict[str, object]:
        """Serialize world state and NumPy RNG state for atomic checkpoints."""
        raise NotImplementedError("Implement CareWorld serialization per PRD Section 15.")

    def load_state_dict(self, payload: dict[str, object]) -> None:
        """Restore world state and NumPy RNG state from checkpoint payload."""
        raise NotImplementedError("Implement CareWorld deserialization per PRD Section 15.")
