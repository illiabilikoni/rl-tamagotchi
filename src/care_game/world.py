"""Single-world deterministic simulator and action definitions (PRD Sections 5, 6, 7, 8)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from enum import IntEnum, StrEnum
from typing import Any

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

    # Round-scoped transient flags (serialized so mid-round save/resume is lossless).
    round_fall_occurred: bool = False
    round_voluntary_fall: bool = False
    round_accidental_fall: bool = False
    round_meal_consumed: bool = False
    round_steady_active: bool = False
    round_voluntary_cry: bool = False
    round_injury_created_or_refreshed: bool = False
    round_fall_cry_created_or_refreshed: bool = False
    round_calm_created_or_refreshed: bool = False
    pre_existing_injury: bool = False
    pre_existing_fall_cry: bool = False
    pre_existing_calm: bool = False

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


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


class CareWorld:
    """Authoritative sequential simulator for one child-parent care world.

    Enforces the exact 13-step round transition order defined in PRD Section 7
    and computes rewards per PRD Section 8.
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
        state = WorldState(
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
        self._refresh_need_cry_hysteresis(state)
        state.crying_intensity = self._compute_crying_intensity(state, voluntary_cry=False)
        return state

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
        s = self._state
        on_floor = not s.on_chair
        uninjured = s.injury_remaining == 0
        mask = np.zeros(len(ChildAction), dtype=bool)
        mask[ChildAction.PLAY_TOY] = on_floor
        mask[ChildAction.MOVE_PLATFORM] = on_floor and uninjured and s.platform_distance > 0
        mask[ChildAction.CLIMB_CHAIR] = on_floor and uninjured and s.platform_distance == 0
        mask[ChildAction.EAT] = s.on_chair and s.food_portions > 0
        mask[ChildAction.CRY] = True
        mask[ChildAction.LEAVE_CHAIR] = s.on_chair
        return mask

    def parent_legal_mask(self) -> np.ndarray:
        """Return boolean legality mask of shape (len(ParentAction),)."""
        s = self._state
        cfg = self.world_config
        mask = np.zeros(len(ParentAction), dtype=bool)
        mask[ParentAction.WAIT] = True
        mask[ParentAction.CALM] = s.parent_energy >= cfg.calm_cost
        mask[ParentAction.STEADY_CHAIR] = s.on_chair and s.parent_energy >= cfg.steady_cost
        mask[ParentAction.HELP_DOWN] = s.on_chair and s.parent_energy >= cfg.help_down_cost
        return mask

    def _refresh_need_cry_hysteresis(self, state: WorldState) -> None:
        cfg = self.world_config
        if not state.need_cry_active:
            if (
                state.hunger >= cfg.crying_start_threshold
                or state.boredom >= cfg.crying_start_threshold
            ):
                state.need_cry_active = True
        else:
            if (
                state.hunger <= cfg.crying_stop_threshold
                and state.boredom <= cfg.crying_stop_threshold
            ):
                state.need_cry_active = False

    def _compute_crying_intensity(self, state: WorldState, *, voluntary_cry: bool) -> float:
        any_cry = state.need_cry_active or (state.fall_cry_remaining > 0) or voluntary_cry
        if not any_cry:
            return 0.0
        if state.calm_remaining > 0:
            return float(self.world_config.calm_multiplier)
        return 1.0

    def _apply_fall(self, state: WorldState, *, voluntary: bool) -> None:
        cfg = self.world_config
        state.on_chair = False
        state.injury_remaining = cfg.injury_ticks
        state.fall_cry_remaining = cfg.fall_cry_ticks
        state.round_fall_occurred = True
        if voluntary:
            state.round_voluntary_fall = True
        else:
            state.round_accidental_fall = True
        state.round_injury_created_or_refreshed = True
        state.round_fall_cry_created_or_refreshed = True

    @staticmethod
    def _validate_enum_action(action: int, enum_cls: type[IntEnum], mask: np.ndarray) -> int:
        if isinstance(action, bool):
            raise ValueError(f"Boolean is not a valid {enum_cls.__name__}: {action!r}")
        try:
            action_id = int(enum_cls(action))
        except ValueError as exc:
            raise ValueError(f"Invalid {enum_cls.__name__} ID: {action!r}") from exc
        if not bool(mask[action_id]):
            raise ValueError(
                f"Illegal {enum_cls.__name__} {enum_cls(action_id).name} ({action_id})"
            )
        return action_id

    def step_child(self, action: ChildAction | int) -> WorldState:
        """Execute steps 1-4 of PRD Section 7 (must be in AWAITING_CHILD phase)."""
        s = self._state
        if s.phase != RoundPhase.AWAITING_CHILD:
            raise RuntimeError(
                f"step_child called in phase {s.phase}; expected {RoundPhase.AWAITING_CHILD}"
            )

        # Step 1: record round-start active timers and refresh need-cry hysteresis.
        s.pre_existing_injury = s.injury_remaining > 0
        s.pre_existing_fall_cry = s.fall_cry_remaining > 0
        s.pre_existing_calm = s.calm_remaining > 0

        s.round_fall_occurred = False
        s.round_voluntary_fall = False
        s.round_accidental_fall = False
        s.round_meal_consumed = False
        s.round_steady_active = False
        s.round_voluntary_cry = False
        s.round_injury_created_or_refreshed = False
        s.round_fall_cry_created_or_refreshed = False
        s.round_calm_created_or_refreshed = False

        self._refresh_need_cry_hysteresis(s)

        # Step 2 (caller constructed obs/mask) & Step 3: validate and apply child action.
        action_id = self._validate_enum_action(action, ChildAction, self.child_legal_mask())
        s.last_child_action = action_id
        cfg = self.world_config

        if action_id == ChildAction.PLAY_TOY:
            s.boredom = _clamp01(s.boredom - cfg.play_boredom_reduction)
        elif action_id == ChildAction.MOVE_PLATFORM:
            s.platform_distance -= 1
        elif action_id == ChildAction.CLIMB_CHAIR:
            s.on_chair = True
        elif action_id == ChildAction.EAT:
            s.food_portions -= 1
            s.hunger = _clamp01(s.hunger - cfg.meal_hunger_reduction)
            s.boredom = _clamp01(s.boredom - cfg.meal_boredom_reduction)
            s.fullness = _clamp01(s.fullness + cfg.meal_fullness_increase)
            s.round_meal_consumed = True
        elif action_id == ChildAction.CRY:
            s.round_voluntary_cry = True
        elif action_id == ChildAction.LEAVE_CHAIR:
            self._apply_fall(s, voluntary=True)

        # Step 4: refresh hysteresis and compute pre-parent crying signal.
        self._refresh_need_cry_hysteresis(s)
        s.crying_intensity = self._compute_crying_intensity(
            s, voluntary_cry=s.round_voluntary_cry
        )
        s.phase = RoundPhase.AWAITING_PARENT
        return self.state

    def step_parent(self, action: ParentAction | int) -> RoundOutcome:
        """Execute steps 5-13 of PRD Section 7 (must be in AWAITING_PARENT phase)."""
        s = self._state
        if s.phase != RoundPhase.AWAITING_PARENT:
            raise RuntimeError(
                f"step_parent called in phase {s.phase}; expected {RoundPhase.AWAITING_PARENT}"
            )

        # Step 5 (caller constructed obs/mask) & Step 6: validate and apply parent action.
        action_id = self._validate_enum_action(action, ParentAction, self.parent_legal_mask())
        s.last_parent_action = action_id
        cfg = self.world_config

        if action_id == ParentAction.WAIT:
            s.parent_energy = _clamp01(s.parent_energy + cfg.energy_recovery_on_wait)
        elif action_id == ParentAction.CALM:
            s.parent_energy = _clamp01(s.parent_energy - cfg.calm_cost)
            s.calm_remaining = cfg.calm_ticks
            s.round_calm_created_or_refreshed = True
        elif action_id == ParentAction.STEADY_CHAIR:
            s.parent_energy = _clamp01(s.parent_energy - cfg.steady_cost)
            s.round_steady_active = True
        elif action_id == ParentAction.HELP_DOWN:
            s.parent_energy = _clamp01(s.parent_energy - cfg.help_down_cost)
            s.on_chair = False

        # Step 7: compute crying intensity for this round after any new calming.
        round_crying = self._compute_crying_intensity(s, voluntary_cry=s.round_voluntary_cry)

        # Step 8: passive need growth + crying extra growth + digestion.
        s.hunger = _clamp01(s.hunger + cfg.hunger_growth + cfg.crying_extra_hunger * round_crying)
        s.boredom = _clamp01(
            s.boredom + cfg.boredom_growth + cfg.crying_extra_boredom * round_crying
        )
        s.fullness = _clamp01(s.fullness - cfg.digestion)

        # Step 9: if still elevated, sample one accidental fall.
        if s.on_chair:
            fall_prob = (
                cfg.steadied_fall_probability
                if s.round_steady_active
                else cfg.fall_probability
            )
            if float(self.rng.random()) < fall_prob:
                self._apply_fall(s, voluntary=False)

        # Step 10: advance food-refill phase; on wrap add one portion up to cap.
        s.refill_phase += 1
        if s.refill_phase >= cfg.food_refill_interval:
            s.refill_phase = 0
            s.food_portions = min(cfg.food_capacity, s.food_portions + 1)

        # Step 11: advance timers (created/refreshed keep full count; pre-existing decrement).
        if s.pre_existing_injury and not s.round_injury_created_or_refreshed:
            s.injury_remaining = max(0, s.injury_remaining - 1)
        if s.pre_existing_fall_cry and not s.round_fall_cry_created_or_refreshed:
            s.fall_cry_remaining = max(0, s.fall_cry_remaining - 1)
        if s.pre_existing_calm and not s.round_calm_created_or_refreshed:
            s.calm_remaining = max(0, s.calm_remaining - 1)

        # Step 12: refresh hysteresis and derived crying for next round; increment round_index.
        self._refresh_need_cry_hysteresis(s)
        s.crying_intensity = self._compute_crying_intensity(s, voluntary_cry=False)
        completed_round = s.round_index
        s.round_index += 1
        s.phase = RoundPhase.AWAITING_CHILD

        # Step 13: compute both rewards from final state and round fall-event flag.
        rew = self.reward_config
        overfull = max(0.0, s.fullness - rew.overfull_threshold)
        overfull_penalty = rew.overfull_coefficient * (overfull * overfull)
        fall_flag = 1.0 if s.round_fall_occurred else 0.0
        child_loss = (
            s.hunger * s.hunger
            + s.boredom * s.boredom
            + overfull_penalty
            + rew.child_fall_penalty * fall_flag
        )
        parent_reward = -child_loss + rew.parent_energy_coefficient * s.parent_energy
        child_reward = parent_reward if rew.shared_reward_benchmark else -child_loss

        s.last_child_reward = float(child_reward)
        s.last_parent_reward = float(parent_reward)

        return RoundOutcome(
            round_index=completed_round,
            child_reward=float(child_reward),
            parent_reward=float(parent_reward),
            fall_occurred=s.round_fall_occurred,
            voluntary_fall=s.round_voluntary_fall,
            accidental_fall=s.round_accidental_fall,
            meal_consumed=s.round_meal_consumed,
            crying_intensity=float(round_crying),
        )

    def state_dict(self) -> dict[str, Any]:
        """Serialize world state and NumPy RNG state for atomic checkpoints."""
        state_payload = asdict(self._state)
        state_payload["phase"] = str(self._state.phase)
        return {
            "seed": self.seed,
            "state": state_payload,
            "rng_bit_generator_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        """Restore world state and NumPy RNG state from checkpoint payload."""
        self.seed = int(payload["seed"])
        raw_state = dict(payload["state"])
        raw_state["phase"] = RoundPhase(raw_state["phase"])
        self._state = WorldState(**raw_state)
        rng_state = payload["rng_bit_generator_state"]
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = rng_state
