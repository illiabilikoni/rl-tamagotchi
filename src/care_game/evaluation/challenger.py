"""Unilateral challenger best-response diagnostic (PRD Section 13)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ChallengerResult:
    """Outcome of training a unilateral challenger against a frozen partner."""

    role_trained: str
    baseline_return: float
    challenger_return: float
    return_gain: float
    challenger_budget_rounds: int
    seeds: tuple[int, ...]


def run_unilateral_challenger(
    checkpoint_path: str | Path,
    *,
    role_to_train: str,
    budget_rounds: int,
    seeds: tuple[int, ...],
    device: str = "cpu",
) -> ChallengerResult:
    """Freeze partner policy and train a fresh challenger to measure unilateral gain."""
    raise NotImplementedError("Implement unilateral challenger diagnostic per PRD Section 13.")
