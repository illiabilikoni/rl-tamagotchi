"""Scripted test-only baseline policies for Stage 1 calibration (PRD Sections 8, 13)."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from care_game.world import WorldState


class PolicyProtocol(Protocol):
    """Minimal actor policy interface for evaluation and scripted calibration fixtures.

    Note: Scripted policies are strictly test/calibration fixtures and MUST NEVER
    enter RL training buffers or imitation supervision.
    """

    def select_action(
        self,
        obs: np.ndarray,
        legal_mask: np.ndarray,
        state: WorldState | None = None,
        rng: np.random.Generator | None = None,
    ) -> int:
        """Select a legal action ID."""
        ...


class RandomLegalPolicy:
    """Uniform random policy over legal actions."""

    def select_action(
        self,
        obs: np.ndarray,
        legal_mask: np.ndarray,
        state: WorldState | None = None,
        rng: np.random.Generator | None = None,
    ) -> int:
        raise NotImplementedError("Implement uniform sampling over legal_mask.")


class SelfFeedingChildPolicy:
    """Scripted child fixture for Stage 1 simulator feasibility calibration."""

    def select_action(
        self,
        obs: np.ndarray,
        legal_mask: np.ndarray,
        state: WorldState | None = None,
        rng: np.random.Generator | None = None,
    ) -> int:
        raise NotImplementedError("Implement scripted self-feeding child fixture.")


class WaitingParentPolicy:
    """Scripted parent fixture that always chooses WAIT."""

    def select_action(
        self,
        obs: np.ndarray,
        legal_mask: np.ndarray,
        state: WorldState | None = None,
        rng: np.random.Generator | None = None,
    ) -> int:
        raise NotImplementedError("Implement waiting parent fixture.")


class CaregivingParentPolicy:
    """Scripted parent fixture that steadies/helps down/calms appropriately."""

    def select_action(
        self,
        obs: np.ndarray,
        legal_mask: np.ndarray,
        state: WorldState | None = None,
        rng: np.random.Generator | None = None,
    ) -> int:
        raise NotImplementedError("Implement scripted caregiving parent fixture.")
