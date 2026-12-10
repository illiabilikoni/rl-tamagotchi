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
) -> GAEResult:
    """Compute GAE over [T, N] rollouts with continuing-task bootstrapping.

    At buffer end and external resets, bootstrap from the final pre-reset history
    and never propagate GAE traces across external resets.
    """
    raise NotImplementedError("Implement continuing-task GAE per PRD Section 11.")
