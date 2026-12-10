"""Calibration, baselines, frozen evaluation, and unilateral challengers (PRD Section 13)."""

from care_game.evaluation.baselines import PolicyProtocol, RandomLegalPolicy
from care_game.evaluation.challenger import ChallengerResult, run_unilateral_challenger

__all__ = [
    "ChallengerResult",
    "PolicyProtocol",
    "RandomLegalPolicy",
    "run_unilateral_challenger",
]
