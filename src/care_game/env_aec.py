"""PettingZoo AEC adapter around CareWorld (PRD Sections 3, 7, 17)."""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv

from care_game.config import ExperimentConfig
from care_game.observations import child_observation_spec, parent_observation_spec
from care_game.world import CareWorld, ChildAction, ParentAction


class CareGameAECEnv(AECEnv[str, Any, int]):
    """Sequential PettingZoo AEC environment for child-then-parent care rounds."""

    metadata = {"render_modes": ["ansi"], "name": "care_game_aec_v1"}

    def __init__(self, config: ExperimentConfig, render_mode: str | None = None) -> None:
        super().__init__()
        self.config = config
        self.render_mode = render_mode
        self.world = CareWorld(config.world, config.reward, seed=config.seed)

        self.possible_agents = ["child", "parent"]
        self.agents = list(self.possible_agents)
        self.agent_selection = "child"

        child_dim = child_observation_spec().dim
        parent_dim = parent_observation_spec(config.observation.parent_preset).dim

        self.observation_spaces = {
            "child": spaces.Dict(
                {
                    "observation": self._box_space(child_dim),
                    "action_mask": spaces.MultiBinary(len(ChildAction)),
                }
            ),
            "parent": spaces.Dict(
                {
                    "observation": self._box_space(parent_dim),
                    "action_mask": spaces.MultiBinary(len(ParentAction)),
                }
            ),
        }
        self.action_spaces = {
            "child": spaces.Discrete(len(ChildAction)),
            "parent": spaces.Discrete(len(ParentAction)),
        }

    @staticmethod
    def _box_space(dim: int) -> spaces.Box:
        return spaces.Box(low=0.0, high=1.0, shape=(dim,), dtype=np.float32)

    def observation_space(self, agent: str) -> spaces.Space[Any]:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Space[Any]:
        return self.action_spaces[agent]

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        """Reset AEC state and agent cycle."""
        raise NotImplementedError("Implement CareGameAECEnv.reset per PettingZoo AEC API.")

    def observe(self, agent: str) -> dict[str, Any]:
        """Return observation dict with action_mask for the requested agent."""
        raise NotImplementedError("Implement CareGameAECEnv.observe per PRD Section 9.")

    def step(self, action: int | None) -> None:
        """Advance one agent turn (child or parent) in strict alternating order."""
        raise NotImplementedError("Implement CareGameAECEnv.step per PRD Section 7 & 17.")

    def render(self) -> str | None:
        """Return optional human-readable text state summary."""
        raise NotImplementedError("Implement CareGameAECEnv.render.")

    def close(self) -> None:
        """Release any environment resources."""
        return None


def make_env(config: ExperimentConfig, render_mode: str | None = None) -> CareGameAECEnv:
    """Factory for CareGameAECEnv."""
    return CareGameAECEnv(config=config, render_mode=render_mode)
