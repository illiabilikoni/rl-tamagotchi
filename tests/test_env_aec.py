"""PettingZoo AEC API compliance, seeding, and reward-timing tests (PRD Section 17)."""

from __future__ import annotations

import numpy as np
import pytest
from pettingzoo.test import api_test, seed_test

from care_game.config import ExperimentConfig
from care_game.env_aec import make_env
from care_game.world import CareWorld, ChildAction, ParentAction


def test_pettingzoo_api_compliance() -> None:
    cfg = ExperimentConfig()
    env = make_env(cfg, render_mode="ansi", max_rounds=40)
    api_test(env, num_cycles=200, verbose_progress=False)


def test_pettingzoo_seed_determinism() -> None:
    cfg = ExperimentConfig()
    seed_test(lambda: make_env(cfg, max_rounds=30), num_cycles=60)


def test_aec_reward_timing_matches_care_world() -> None:
    cfg = ExperimentConfig(seed=11)
    env = make_env(cfg)
    env.reset(seed=11)

    ref_world = CareWorld(cfg.world, cfg.reward, seed=11)
    rng = np.random.default_rng(55)

    for _ in range(25):
        # Child turn
        obs_c, cum_r_c, term_c, trunc_c, _ = env.last()
        assert env.agent_selection == "child"
        assert not term_c and not trunc_c
        c_act = int(rng.choice(np.flatnonzero(obs_c["action_mask"])))
        env.step(c_act)
        ref_world.step_child(ChildAction(c_act))

        # Parent turn: parent's reward from previous round (or 0.0 on round 0) is on last()
        obs_p, cum_r_p, term_p, trunc_p, _ = env.last()
        assert env.agent_selection == "parent"
        assert not term_p and not trunc_p
        p_act = int(rng.choice(np.flatnonzero(obs_p["action_mask"])))
        env.step(p_act)
        ref_outcome = ref_world.step_parent(ParentAction(p_act))

        # After parent steps, child's next last() should carry this round's child_reward,
        # and env.rewards should match both outcomes.
        assert env.rewards["child"] == pytest.approx(ref_outcome.child_reward)
        assert env.rewards["parent"] == pytest.approx(ref_outcome.parent_reward)
        assert env._cumulative_rewards["child"] == pytest.approx(ref_outcome.child_reward)
        assert env._cumulative_rewards["parent"] == pytest.approx(ref_outcome.parent_reward)

        # Next child turn sees exact child_reward via last()
        _, next_cum_c, _, _, _ = env.last()
        assert next_cum_c == pytest.approx(ref_outcome.child_reward)
        assert cum_r_c is not None and cum_r_p is not None
