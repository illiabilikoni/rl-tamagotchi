"""Generalized Advantage Estimation for continuing tasks (PRD Section 11)."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GAEResult:
    """Computed advantages and value targets for one actor rollout."""

    advantages: torch.Tensor
    returns: torch.Tensor


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    bootstrap_values: torch.Tensor,
    resets: torch.Tensor,
    gamma: float,
    gae_lambda: float,
    *,
    reset_bootstrap_values: torch.Tensor | None = None,
) -> GAEResult:
    """Compute GAE over [T, N] rollouts with continuing-task bootstrapping.

    At buffer end and external resets, bootstrap from the final pre-reset history
    and never propagate GAE traces across external resets.
    """
    if rewards.ndim != 2:
        raise ValueError(f"Expected 2D rewards [T, N], got {tuple(rewards.shape)}")
    t_steps, n_worlds = rewards.shape
    if t_steps < 1 or n_worlds < 1:
        raise ValueError(f"Rollout dimensions must be >= 1, got {(t_steps, n_worlds)}")
    if values.shape != (t_steps, n_worlds):
        raise ValueError(f"values must have shape {(t_steps, n_worlds)}, got {tuple(values.shape)}")
    if resets.shape != (t_steps, n_worlds):
        raise ValueError(f"resets must have shape {(t_steps, n_worlds)}, got {tuple(resets.shape)}")
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    if not (0.0 <= gae_lambda <= 1.0):
        raise ValueError(f"gae_lambda must be in [0, 1], got {gae_lambda}")

    device = rewards.device
    rewards_f = rewards.detach().to(dtype=torch.float32)
    values_f = values.detach().to(device=device, dtype=torch.float32)
    resets_b = resets.detach().to(device=device, dtype=torch.bool)

    if bootstrap_values.shape == (n_worlds,):
        end_bootstrap = bootstrap_values.detach().to(device=device, dtype=torch.float32)
        if reset_bootstrap_values is not None:
            if reset_bootstrap_values.shape != (t_steps, n_worlds):
                raise ValueError(
                    "reset_bootstrap_values must have shape "
                    f"{(t_steps, n_worlds)}, got {tuple(reset_bootstrap_values.shape)}"
                )
            reset_boot = reset_bootstrap_values.detach().to(device=device, dtype=torch.float32)
        else:
            reset_boot = end_bootstrap.unsqueeze(0).expand(t_steps, n_worlds)
    elif bootstrap_values.shape == (t_steps, n_worlds):
        if reset_bootstrap_values is not None:
            raise ValueError(
                "Pass either 2D bootstrap_values or reset_bootstrap_values, not both."
            )
        reset_boot = bootstrap_values.detach().to(device=device, dtype=torch.float32)
        end_bootstrap = reset_boot[-1]
    else:
        raise ValueError(
            "bootstrap_values must have shape "
            f"({n_worlds},) or ({t_steps}, {n_worlds}), got {tuple(bootstrap_values.shape)}"
        )

    advantages = torch.zeros((t_steps, n_worlds), device=device, dtype=torch.float32)
    last_gae = torch.zeros(n_worlds, device=device, dtype=torch.float32)

    for t in range(t_steps - 1, -1, -1):
        reset_t = resets_b[t]
        if t == t_steps - 1:
            next_values = torch.where(reset_t, reset_boot[t], end_bootstrap)
        else:
            next_values = torch.where(reset_t, reset_boot[t], values_f[t + 1])

        not_reset = (~reset_t).to(dtype=torch.float32)
        delta = rewards_f[t] + gamma * next_values - values_f[t]
        last_gae = delta + gamma * gae_lambda * not_reset * last_gae
        advantages[t] = last_gae

    returns = advantages + values_f
    return GAEResult(advantages=advantages.detach(), returns=returns.detach())
