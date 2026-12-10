"""Per-actor rollout buffer storing raw left-padded decision windows (PRD Section 11)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class RolloutTensors:
    """Stacked rollout tensors of shape [T, N, ...] (or flattened [T * N, ...])."""

    obs_windows: torch.Tensor
    prev_action_windows: torch.Tensor
    prev_reward_windows: torch.Tensor
    valid_masks: torch.Tensor
    legal_masks: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
    rewards: torch.Tensor
    resets: torch.Tensor
    policy_version: int


@dataclass(frozen=True)
class RolloutMinibatch:
    """One minibatch of whole decision windows [M, ...] for PPO updates."""

    obs_windows: torch.Tensor
    prev_action_windows: torch.Tensor
    prev_reward_windows: torch.Tensor
    valid_masks: torch.Tensor
    legal_masks: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    old_values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    policy_version: int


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
        if len(self) >= self.rollout_rounds:
            raise RuntimeError(
                f"Rollout buffer is full (rollout_rounds={self.rollout_rounds})"
            )

        n, k, d, a = self.num_worlds, self.history_window, self.obs_dim, self.num_actions
        if obs_window.shape != (n, k, d):
            raise ValueError(
                f"obs_window must have shape {(n, k, d)}, got {tuple(obs_window.shape)}"
            )
        if prev_action_window.shape != (n, k):
            raise ValueError(
                f"prev_action_window must have shape {(n, k)}, "
                f"got {tuple(prev_action_window.shape)}"
            )
        if prev_reward_window.ndim == 3 and prev_reward_window.shape == (n, k, 1):
            prev_reward_2d = prev_reward_window.squeeze(-1)
        elif prev_reward_window.shape == (n, k):
            prev_reward_2d = prev_reward_window
        else:
            raise ValueError(
                f"prev_reward_window must have shape {(n, k)} or {(n, k, 1)}, "
                f"got {tuple(prev_reward_window.shape)}"
            )
        if valid_mask.shape != (n, k):
            raise ValueError(f"valid_mask must have shape {(n, k)}, got {tuple(valid_mask.shape)}")
        if legal_mask.shape != (n, a):
            raise ValueError(f"legal_mask must have shape {(n, a)}, got {tuple(legal_mask.shape)}")
        for name, vec in (
            ("action", action),
            ("log_prob", log_prob),
            ("value", value),
            ("reward", reward),
            ("reset", reset),
        ):
            if vec.shape != (n,):
                raise ValueError(f"{name} must have shape {(n,)}, got {tuple(vec.shape)}")

        self.obs_windows.append(obs_window.detach().to(dtype=torch.float32).clone())
        self.prev_action_windows.append(prev_action_window.detach().to(dtype=torch.long).clone())
        self.prev_reward_windows.append(prev_reward_2d.detach().to(dtype=torch.float32).clone())
        self.valid_masks.append(valid_mask.detach().to(dtype=torch.bool).clone())
        self.legal_masks.append(legal_mask.detach().to(dtype=torch.bool).clone())
        self.actions.append(action.detach().to(dtype=torch.long).clone())
        self.log_probs.append(log_prob.detach().to(dtype=torch.float32).clone())
        self.values.append(value.detach().to(dtype=torch.float32).clone())
        self.rewards.append(reward.detach().to(dtype=torch.float32).clone())
        self.resets.append(reset.detach().to(dtype=torch.bool).clone())

    def as_tensors(self) -> RolloutTensors:
        """Stack buffered steps along time dimension -> [T, N, ...]."""
        if len(self) == 0:
            raise RuntimeError("Cannot stack an empty ActorRolloutBuffer.")
        return RolloutTensors(
            obs_windows=torch.stack(self.obs_windows, dim=0),
            prev_action_windows=torch.stack(self.prev_action_windows, dim=0),
            prev_reward_windows=torch.stack(self.prev_reward_windows, dim=0),
            valid_masks=torch.stack(self.valid_masks, dim=0),
            legal_masks=torch.stack(self.legal_masks, dim=0),
            actions=torch.stack(self.actions, dim=0),
            log_probs=torch.stack(self.log_probs, dim=0),
            values=torch.stack(self.values, dim=0),
            rewards=torch.stack(self.rewards, dim=0),
            resets=torch.stack(self.resets, dim=0),
            policy_version=self.policy_version,
        )

    def as_flat_tensors(self) -> RolloutTensors:
        """Flatten [T, N, ...] into [T * N, ...], keeping every [K, ...] window intact."""
        stacked = self.as_tensors()
        batch = len(self) * self.num_worlds
        return RolloutTensors(
            obs_windows=stacked.obs_windows.reshape(batch, self.history_window, self.obs_dim),
            prev_action_windows=stacked.prev_action_windows.reshape(batch, self.history_window),
            prev_reward_windows=stacked.prev_reward_windows.reshape(batch, self.history_window),
            valid_masks=stacked.valid_masks.reshape(batch, self.history_window),
            legal_masks=stacked.legal_masks.reshape(batch, self.num_actions),
            actions=stacked.actions.reshape(batch),
            log_probs=stacked.log_probs.reshape(batch),
            values=stacked.values.reshape(batch),
            rewards=stacked.rewards.reshape(batch),
            resets=stacked.resets.reshape(batch),
            policy_version=stacked.policy_version,
        )

    def iter_minibatches(
        self,
        *,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        minibatch_size: int,
        generator: torch.Generator | None = None,
        shuffle: bool = True,
    ) -> Iterator[RolloutMinibatch]:
        """Yield whole-window minibatches [M, ...], never shuffling tokens inside a window."""
        if minibatch_size < 1:
            raise ValueError(f"minibatch_size must be >= 1, got {minibatch_size}")
        t_steps = len(self)
        if t_steps == 0:
            raise RuntimeError("Cannot sample minibatches from an empty ActorRolloutBuffer.")
        expected_shape = (t_steps, self.num_worlds)
        if advantages.shape != expected_shape:
            raise ValueError(
                f"advantages must have shape {expected_shape}, got {tuple(advantages.shape)}"
            )
        if returns.shape != expected_shape:
            raise ValueError(
                f"returns must have shape {expected_shape}, got {tuple(returns.shape)}"
            )

        flat = self.as_flat_tensors()
        total = t_steps * self.num_worlds
        device = flat.obs_windows.device
        adv_flat = advantages.detach().to(device=device, dtype=torch.float32).reshape(total)
        ret_flat = returns.detach().to(device=device, dtype=torch.float32).reshape(total)

        if shuffle:
            perm = torch.randperm(total, generator=generator, device=torch.device("cpu"))
            if device.type != "cpu":
                perm = perm.to(device)
        else:
            perm = torch.arange(total, device=device)

        for start in range(0, total, minibatch_size):
            idx = perm[start : start + minibatch_size]
            yield RolloutMinibatch(
                obs_windows=flat.obs_windows[idx],
                prev_action_windows=flat.prev_action_windows[idx],
                prev_reward_windows=flat.prev_reward_windows[idx],
                valid_masks=flat.valid_masks[idx],
                legal_masks=flat.legal_masks[idx],
                actions=flat.actions[idx],
                old_log_probs=flat.log_probs[idx],
                old_values=flat.values[idx],
                advantages=adv_flat[idx],
                returns=ret_flat[idx],
                policy_version=flat.policy_version,
            )
