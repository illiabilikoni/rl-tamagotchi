"""Batched sequential world manager for N independent worlds (PRD Section 12)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from care_game.config import ExperimentConfig
from care_game.observations import build_child_observation, build_parent_observation
from care_game.world import CareWorld, RoundOutcome


class BatchedCareWorlds:
    """Vectorized manager over N independent CareWorld instances.

    Maintains sequential per-world order (batched child step followed by
    batched parent step) in a single learner process.
    """

    def __init__(self, config: ExperimentConfig, num_worlds: int | None = None) -> None:
        self.config = config
        self.num_worlds = num_worlds if num_worlds is not None else config.training.worlds
        self.worlds = [
            CareWorld(
                world_config=config.world,
                reward_config=config.reward,
                seed=config.seed + idx,
            )
            for idx in range(self.num_worlds)
        ]

    def reset_all(self, base_seed: int | None = None) -> None:
        """Reset all worlds with deterministic per-world seeds."""
        seed_root = self.config.seed if base_seed is None else base_seed
        for idx, world in enumerate(self.worlds):
            world.reset(seed=seed_root + idx)

    def reset_world(self, world_index: int, seed: int | None = None) -> None:
        """Reset a single world (e.g., periodic external coverage reset)."""
        self.worlds[world_index].reset(seed=seed)

    def child_observations_and_masks(self) -> tuple[np.ndarray, np.ndarray]:
        """Return stacked child observations [N, D_c] and legal masks [N, A_c]."""
        obs = np.stack(
            [build_child_observation(w.state, self.config.world) for w in self.worlds],
            axis=0,
        ).astype(np.float32, copy=False)
        masks = np.stack(
            [w.child_legal_mask() for w in self.worlds],
            axis=0,
        ).astype(bool, copy=False)
        return obs, masks

    def parent_observations_and_masks(self) -> tuple[np.ndarray, np.ndarray]:
        """Return stacked parent observations [N, D_p] and legal masks [N, A_p]."""
        preset = self.config.observation.parent_preset
        obs = np.stack(
            [build_parent_observation(w.state, self.config.world, preset) for w in self.worlds],
            axis=0,
        ).astype(np.float32, copy=False)
        masks = np.stack(
            [w.parent_legal_mask() for w in self.worlds],
            axis=0,
        ).astype(bool, copy=False)
        return obs, masks

    def _validate_action_batch(self, actions: np.ndarray | Sequence[int]) -> list[int]:
        actions_arr = np.asarray(actions)
        if actions_arr.shape != (self.num_worlds,):
            raise ValueError(
                f"Expected actions of shape ({self.num_worlds},), got {actions_arr.shape}"
            )
        if actions_arr.dtype == np.bool_ or not np.issubdtype(actions_arr.dtype, np.integer):
            raise ValueError(f"Expected integer action IDs, got dtype {actions_arr.dtype}")
        return [int(a) for a in actions_arr.tolist()]

    def step_child_batch(self, actions: np.ndarray | Sequence[int]) -> None:
        """Apply child actions [N] across all worlds."""
        action_ids = self._validate_action_batch(actions)
        for world, action in zip(self.worlds, action_ids, strict=True):
            world.step_child(action)

    def step_parent_batch(self, actions: np.ndarray | Sequence[int]) -> list[RoundOutcome]:
        """Apply parent actions [N] across all worlds and return round outcomes."""
        action_ids = self._validate_action_batch(actions)
        return [
            world.step_parent(action)
            for world, action in zip(self.worlds, action_ids, strict=True)
        ]

    def state_dict(self) -> list[dict[str, object]]:
        """Serialize all world states and RNG states."""
        return [world.state_dict() for world in self.worlds]

    def load_state_dict(self, payloads: list[dict[str, object]]) -> None:
        """Restore all world states and RNG states."""
        if len(payloads) != len(self.worlds):
            raise ValueError(f"Expected {len(self.worlds)} world payloads, got {len(payloads)}")
        for world, payload in zip(self.worlds, payloads, strict=True):
            world.load_state_dict(payload)
