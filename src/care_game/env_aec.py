"""PettingZoo AEC adapter around CareWorld (PRD Sections 3, 7, 17)."""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv

from care_game.config import ExperimentConfig
from care_game.observations import (
    build_child_observation,
    build_parent_observation,
    child_observation_spec,
    parent_observation_spec,
)
from care_game.world import CareWorld, ChildAction, ParentAction


class CareGameAECEnv(AECEnv[str, Any, int]):
    """Sequential PettingZoo AEC environment for child-then-parent care rounds."""

    metadata = {"render_modes": ["ansi"], "name": "care_game_aec_v1"}

    def __init__(
        self,
        config: ExperimentConfig,
        render_mode: str | None = None,
        max_rounds: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.render_mode = render_mode
        self.max_rounds = max_rounds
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

        self.rewards: dict[str, float] = {a: 0.0 for a in self.possible_agents}
        self._cumulative_rewards: dict[str, float] = {a: 0.0 for a in self.possible_agents}
        self.terminations: dict[str, bool] = {a: False for a in self.possible_agents}
        self.truncations: dict[str, bool] = {a: False for a in self.possible_agents}
        self.infos: dict[str, dict[str, Any]] = {a: {} for a in self.possible_agents}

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
        self.world.reset(seed=seed)
        self.agents = list(self.possible_agents)
        self.agent_selection = "child"
        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}

    def observe(self, agent: str) -> dict[str, Any]:
        """Return observation dict with action_mask for the requested agent."""
        state = self.world.state
        if agent == "child":
            obs = build_child_observation(state, self.config.world)
            mask = self.world.child_legal_mask().astype(np.int8)
            return {"observation": obs, "action_mask": mask}
        if agent == "parent":
            obs = build_parent_observation(
                state,
                self.config.world,
                self.config.observation.parent_preset,
            )
            mask = self.world.parent_legal_mask().astype(np.int8)
            return {"observation": obs, "action_mask": mask}
        raise ValueError(f"Unknown agent: {agent!r}")

    def step(self, action: int | None) -> None:
        """Advance one agent turn (child or parent) in strict alternating order."""
        agent = self.agent_selection
        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return

        if action is None:
            raise ValueError(f"Action cannot be None for live agent {agent!r}")

        # Reset cumulative reward for the acting agent (already observed via last()).
        self._cumulative_rewards[agent] = 0.0

        if agent == "child":
            self.world.step_child(int(action))
            self.rewards = {"child": 0.0, "parent": 0.0}
            self.infos = {"child": {}, "parent": {}}
            self.agent_selection = "parent"
        elif agent == "parent":
            outcome = self.world.step_parent(int(action))
            self.rewards = {
                "child": outcome.child_reward,
                "parent": outcome.parent_reward,
            }
            self.infos = {
                "child": {
                    "round_index": outcome.round_index,
                    "fall_occurred": outcome.fall_occurred,
                    "meal_consumed": outcome.meal_consumed,
                },
                "parent": {
                    "round_index": outcome.round_index,
                    "fall_occurred": outcome.fall_occurred,
                    "meal_consumed": outcome.meal_consumed,
                    "crying_intensity": outcome.crying_intensity,
                },
            }
            if self.max_rounds is not None and self.world.state.round_index >= self.max_rounds:
                self.truncations = {a: True for a in self.agents}
            self.agent_selection = "child"
        else:
            raise ValueError(f"Unknown agent_selection: {agent!r}")

        self._accumulate_rewards()

    def render(self) -> str | None:
        """Return optional human-readable text state summary."""
        s = self.world.state
        summary = (
            f"round={s.round_index} phase={s.phase} on_chair={s.on_chair} "
            f"dist={s.platform_distance} h={s.hunger:.2f} b={s.boredom:.2f} "
            f"s={s.fullness:.2f} e={s.parent_energy:.2f} food={s.food_portions} "
            f"cry={s.crying_intensity:.2f} inj={s.injury_remaining}"
        )
        if self.render_mode == "ansi":
            return summary
        return None

    def close(self) -> None:
        """Release any environment resources."""
        return None


def make_env(
    config: ExperimentConfig,
    render_mode: str | None = None,
    max_rounds: int | None = None,
) -> CareGameAECEnv:
    """Factory for CareGameAECEnv."""
    return CareGameAECEnv(config=config, render_mode=render_mode, max_rounds=max_rounds)
