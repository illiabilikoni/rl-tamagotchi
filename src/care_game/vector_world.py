"""Batched sequential world manager for N independent worlds (PRD Section 12)."""

from __future__ import annotations

import numpy as np

from care_game.config import ExperimentConfig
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
        raise NotImplementedError("Implement batched child observations and masks.")

    def parent_observations_and_masks(self) -> tuple[np.ndarray, np.ndarray]:
        """Return stacked parent observations [N, D_p] and legal masks [N, A_p]."""
        raise NotImplementedError("Implement batched parent observations and masks.")

    def step_child_batch(self, actions: np.ndarray) -> None:
        """Apply child actions [N] across all worlds."""
        raise NotImplementedError("Implement batched child step.")

    def step_parent_batch(self, actions: np.ndarray) -> list[RoundOutcome]:
        """Apply parent actions [N] across all worlds and return round outcomes."""
        raise NotImplementedError("Implement batched parent step.")

    def state_dict(self) -> list[dict[str, object]]:
        """Serialize all world states and RNG states."""
        return [world.state_dict() for world in self.worlds]

    def load_state_dict(self, payloads: list[dict[str, object]]) -> None:
        """Restore all world states and RNG states."""
        if len(payloads) != len(self.worlds):
            raise ValueError(f"Expected {len(self.worlds)} world payloads, got {len(payloads)}")
        for world, payload in zip(self.worlds, payloads, strict=True):
            world.load_state_dict(payload)
