"""Auditable Independent PPO update step (PRD Section 11)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from care_game.config import TrainingConfig
from care_game.models.actor_critic import TransformerActorCritic
from care_game.rl.buffer import ActorRolloutBuffer
from care_game.rl.gae import GAEResult


@dataclass(frozen=True)
class PPOLossMetrics:
    """Summary diagnostics from one actor's PPO update."""

    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    clip_fraction: float
    explained_variance: float
    grad_norm: float
    epochs_completed: int
    early_stopped_kl: bool


def ppo_update_actor(
    model: TransformerActorCritic,
    optimizer: torch.optim.Optimizer,
    buffer: ActorRolloutBuffer,
    gae: GAEResult,
    training_config: TrainingConfig,
) -> PPOLossMetrics:
    """Run clipped PPO epochs for a single actor on its own rollout buffer.

    Must:
    - Verify old vs recomputed log-probabilities before first optimizer step.
    - Detach advantages/targets; optionally normalize advantages per actor.
    - Shuffle finite whole-window examples (never tokens inside a history).
    - Clip gradients and early-stop remaining epochs when target_kl is exceeded.
    """
    raise NotImplementedError("Implement Independent PPO update per PRD Section 11.")
