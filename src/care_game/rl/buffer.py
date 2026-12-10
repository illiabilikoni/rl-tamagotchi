"""Per-actor rollout buffer storing raw left-padded decision windows (PRD Section 11)."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class ActorRolloutBuffer:
    """Stores one actor's collected rollout transitions for Independent PPO.

    Stores exact raw decision windows (or losslessly reconstructible history),
    padding masks, legal action masks, selected actions, old log-probs,
    old values, rewards, policy versions, and external reset flags.
    """

    num_worlds: int
    rollout_rounds: int
    history_window: int
    obs_dim: int
    num_actions: int
    policy_version: int = 0

    obs_windows: list[torch.Tensor] = field(default_factory=list)
    prev_action_windows: list[torch.Tensor] = field(default_factory=list)
    prev_reward_windows: list[torch.Tensor] = field(default_factory=list)
    valid_masks: list[torch.Tensor] = field(default_factory=list)
    legal_masks: list[torch.Tensor] = field(default_factory=list)
    actions: list[torch.Tensor] = field(default_factory=list)
    log_probs: list[torch.Tensor] = field(default_factory=list)
    values: list[torch.Tensor] = field(default_factory=list)
    rewards: list[torch.Tensor] = field(default_factory=list)
    resets: list[torch.Tensor] = field(default_factory=list)

    def clear(self) -> None:
        """Reset rollout storage after an update."""
        self.obs_windows.clear()
        self.prev_action_windows.clear()
        self.prev_reward_windows.clear()
        self.valid_masks.clear()
        self.legal_masks.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.values.clear()
        self.rewards.clear()
        self.resets.clear()

    def __len__(self) -> int:
        return len(self.actions)

    def add_step(
        self,
        *,
        obs_window: torch.Tensor,
        prev_action_window: torch.Tensor,
        prev_reward_window: torch.Tensor,
        valid_mask: torch.Tensor,
        legal_mask: torch.Tensor,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        value: torch.Tensor,
        reward: torch.Tensor,
        reset: torch.Tensor,
    ) -> None:
        """Append one batched decision step [N, ...] to the buffer."""
        raise NotImplementedError("Implement ActorRolloutBuffer.add_step.")
