"""Explicit sequential rollout collector with boundary handling (PRD Section 11)."""

from __future__ import annotations

from enum import StrEnum

import torch

from care_game.config import ExperimentConfig
from care_game.models.actor_critic import TransformerActorCritic
from care_game.rl.buffer import ActorRolloutBuffer
from care_game.vector_world import BatchedCareWorlds


class CollectorPhase(StrEnum):
    """Explicit collector boundary phase for safe pause/resume/checkpointing."""

    READY_FOR_ROUND = "ready_for_round"
    BOUNDARY_CHILD_COLLECTED = "boundary_child_collected"


class SequentialRolloutCollector:
    """Collects fixed-length rollouts for child and parent actors.

    Crucial boundary invariant (PRD Section 11):
    Parent's next decision observation occurs AFTER the next child action.
    The collector must collect the boundary child action needed to construct
    the next parent history, bootstrap correctly, and retain that in-progress
    round/action so it is never sampled or executed twice on the next rollout.
    """

    def __init__(
        self,
        worlds: BatchedCareWorlds,
        child_model: TransformerActorCritic,
        parent_model: TransformerActorCritic,
        config: ExperimentConfig,
        device: torch.device,
    ) -> None:
        self.worlds = worlds
        self.child_model = child_model
        self.parent_model = parent_model
        self.config = config
        self.device = device
        self.phase = CollectorPhase.READY_FOR_ROUND

    def collect_rollout(
        self,
        child_buffer: ActorRolloutBuffer,
        parent_buffer: ActorRolloutBuffer,
    ) -> dict[str, torch.Tensor]:
        """Collect `rollout_rounds` rounds and return bootstrap values per actor."""
        raise NotImplementedError("Implement sequential rollout collector per PRD Section 11.")

    def state_dict(self) -> dict[str, object]:
        """Serialize window histories and any retained boundary child step."""
        raise NotImplementedError("Implement collector state serialization per PRD Section 15.")

    def load_state_dict(self, payload: dict[str, object]) -> None:
        """Restore window histories and boundary phase from checkpoint."""
        raise NotImplementedError("Implement collector state restoration per PRD Section 15.")
