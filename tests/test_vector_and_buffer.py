"""Unit tests for BatchedCareWorlds and ActorRolloutBuffer (Sprint 2 Day 3)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from care_game.config import ExperimentConfig
from care_game.observations import (
    build_child_observation,
    build_parent_observation,
    child_observation_spec,
    parent_observation_spec,
)
from care_game.rl import ActorRolloutBuffer
from care_game.vector_world import BatchedCareWorlds
from care_game.world import CareWorld, ChildAction, ParentAction


def test_batched_worlds_match_single_world_loops() -> None:
    cfg = ExperimentConfig(seed=17)
    num_worlds = 4
    batched = BatchedCareWorlds(cfg, num_worlds=num_worlds)
    singles = [
        CareWorld(world_config=cfg.world, reward_config=cfg.reward, seed=cfg.seed + idx)
        for idx in range(num_worlds)
    ]

    rng = np.random.default_rng(123)
    for round_idx in range(25):
        b_c_obs, b_c_mask = batched.child_observations_and_masks()
        s_c_obs = np.stack(
            [build_child_observation(w.state, cfg.world) for w in singles], axis=0
        )
        s_c_mask = np.stack([w.child_legal_mask() for w in singles], axis=0)
        assert b_c_obs.dtype == np.float32
        assert b_c_mask.dtype == bool
        np.testing.assert_array_equal(b_c_obs, s_c_obs)
        np.testing.assert_array_equal(b_c_mask, s_c_mask)

        c_actions = np.array(
            [int(rng.choice(np.flatnonzero(mask))) for mask in b_c_mask],
            dtype=np.int64,
        )
        batched.step_child_batch(c_actions)
        for world, act in zip(singles, c_actions.tolist(), strict=True):
            world.step_child(act)

        b_p_obs, b_p_mask = batched.parent_observations_and_masks()
        s_p_obs = np.stack(
            [
                build_parent_observation(w.state, cfg.world, cfg.observation.parent_preset)
                for w in singles
            ],
            axis=0,
        )
        s_p_mask = np.stack([w.parent_legal_mask() for w in singles], axis=0)
        assert b_p_obs.dtype == np.float32
        assert b_p_mask.dtype == bool
        np.testing.assert_array_equal(b_p_obs, s_p_obs)
        np.testing.assert_array_equal(b_p_mask, s_p_mask)

        p_actions = np.array(
            [int(rng.choice(np.flatnonzero(mask))) for mask in b_p_mask],
            dtype=np.int64,
        )
        b_outcomes = batched.step_parent_batch(p_actions)
        s_outcomes = [
            world.step_parent(act) for world, act in zip(singles, p_actions.tolist(), strict=True)
        ]
        assert b_outcomes == s_outcomes

        if round_idx == 10:
            batched.reset_world(2, seed=999)
            singles[2].reset(seed=999)


def test_batched_worlds_validation_and_state_round_trip() -> None:
    cfg = ExperimentConfig(seed=3)
    batched = BatchedCareWorlds(cfg, num_worlds=3)

    with pytest.raises(ValueError, match="Expected actions of shape"):
        batched.step_child_batch(np.array([0, 1]))
    with pytest.raises(ValueError, match="Expected integer action IDs"):
        batched.step_child_batch(np.array([True, False, True]))

    snapshot = batched.state_dict()
    batched.step_child_batch(np.array([ChildAction.CRY, ChildAction.PLAY_TOY, ChildAction.CRY]))
    batched.step_parent_batch(
        np.array([ParentAction.WAIT, ParentAction.CALM, ParentAction.WAIT])
    )
    batched.load_state_dict(snapshot)
    obs, _ = batched.child_observations_and_masks()
    fresh = BatchedCareWorlds(cfg, num_worlds=3)
    fresh_obs, _ = fresh.child_observations_and_masks()
    np.testing.assert_array_equal(obs, fresh_obs)


def test_rollout_buffer_storage_cloning_and_whole_window_shuffling() -> None:
    num_worlds = 3
    rollout_rounds = 4
    history_window = 6
    obs_dim = child_observation_spec().dim
    num_actions = len(ChildAction)

    buf = ActorRolloutBuffer(
        num_worlds=num_worlds,
        rollout_rounds=rollout_rounds,
        history_window=history_window,
        obs_dim=obs_dim,
        num_actions=num_actions,
        policy_version=7,
    )

    # Encode unique identifiable token patterns per (t, n) window so we can prove
    # shuffling never mixes tokens across windows.
    for t in range(rollout_rounds):
        obs_w = torch.zeros(num_worlds, history_window, obs_dim)
        prev_act_w = torch.zeros(num_worlds, history_window, dtype=torch.long)
        prev_rew_w = torch.zeros(num_worlds, history_window)
        valid_m = torch.ones(num_worlds, history_window, dtype=torch.bool)
        for n in range(num_worlds):
            window_id = t * num_worlds + n
            for k in range(history_window):
                obs_w[n, k, 0] = float(window_id * 100 + k)
                prev_act_w[n, k] = (window_id + k) % (num_actions + 1)
                prev_rew_w[n, k] = float(window_id) * 0.1 + float(k) * 0.01
            if t == 0:
                valid_m[n, :2] = False

        legal_m = torch.ones(num_worlds, num_actions, dtype=torch.bool)
        action = torch.arange(num_worlds, dtype=torch.long) % num_actions
        log_prob = torch.full((num_worlds,), -0.5 - 0.1 * t)
        value = torch.full((num_worlds,), 0.25 * t)
        reward = torch.full((num_worlds,), -0.05 * (t + 1))
        reset = torch.tensor([t == 2 and n == 1 for n in range(num_worlds)], dtype=torch.bool)

        buf.add_step(
            obs_window=obs_w,
            prev_action_window=prev_act_w,
            prev_reward_window=prev_rew_w,
            valid_mask=valid_m,
            legal_mask=legal_m,
            action=action,
            log_prob=log_prob,
            value=value,
            reward=reward,
            reset=reset,
        )
        # Mutate caller tensors after add_step to verify defensive cloning.
        obs_w.fill_(-999.0)
        prev_act_w.fill_(0)

    assert len(buf) == rollout_rounds
    stacked = buf.as_tensors()
    assert stacked.policy_version == 7
    assert stacked.obs_windows.shape == (rollout_rounds, num_worlds, history_window, obs_dim)
    assert stacked.prev_action_windows.shape == (rollout_rounds, num_worlds, history_window)
    assert stacked.prev_reward_windows.shape == (rollout_rounds, num_worlds, history_window)
    assert stacked.valid_masks.shape == (rollout_rounds, num_worlds, history_window)
    assert stacked.legal_masks.shape == (rollout_rounds, num_worlds, num_actions)
    assert stacked.actions.shape == (rollout_rounds, num_worlds)
    assert stacked.resets.shape == (rollout_rounds, num_worlds)
    assert float(stacked.obs_windows[0, 0, 0, 0].item()) == 0.0

    flat = buf.as_flat_tensors()
    total = rollout_rounds * num_worlds
    assert flat.obs_windows.shape == (total, history_window, obs_dim)

    advantages = torch.arange(total, dtype=torch.float32).reshape(rollout_rounds, num_worlds)
    returns = advantages + 10.0

    gen = torch.Generator().manual_seed(42)
    batches = list(
        buf.iter_minibatches(
            advantages=advantages,
            returns=returns,
            minibatch_size=5,
            generator=gen,
            shuffle=True,
        )
    )
    assert [b.actions.shape[0] for b in batches] == [5, 5, 2]

    seen_window_ids: list[int] = []
    for batch in batches:
        assert batch.policy_version == 7
        for row in range(batch.obs_windows.shape[0]):
            first_code = int(round(float(batch.obs_windows[row, 0, 0].item())))
            window_id = first_code // 100
            seen_window_ids.append(window_id)
            expected_obs = flat.obs_windows[window_id]
            expected_act = flat.prev_action_windows[window_id]
            expected_rew = flat.prev_reward_windows[window_id]
            expected_val_m = flat.valid_masks[window_id]
            torch.testing.assert_close(batch.obs_windows[row], expected_obs)
            assert torch.equal(batch.prev_action_windows[row], expected_act)
            torch.testing.assert_close(batch.prev_reward_windows[row], expected_rew)
            assert torch.equal(batch.valid_masks[row], expected_val_m)
            assert float(batch.advantages[row].item()) == float(window_id)
            assert float(batch.returns[row].item()) == float(window_id + 10)

    assert sorted(seen_window_ids) == list(range(total))
    assert seen_window_ids != list(range(total))

    buf.clear()
    assert len(buf) == 0


def test_rollout_buffer_validation_guards() -> None:
    p_dim = parent_observation_spec(ExperimentConfig().observation.parent_preset).dim
    buf = ActorRolloutBuffer(
        num_worlds=2,
        rollout_rounds=1,
        history_window=4,
        obs_dim=p_dim,
        num_actions=len(ParentAction),
    )
    with pytest.raises(RuntimeError, match="empty"):
        buf.as_tensors()
    with pytest.raises(ValueError, match="obs_window"):
        buf.add_step(
            obs_window=torch.zeros(2, 4, p_dim + 1),
            prev_action_window=torch.zeros(2, 4, dtype=torch.long),
            prev_reward_window=torch.zeros(2, 4),
            valid_mask=torch.ones(2, 4, dtype=torch.bool),
            legal_mask=torch.ones(2, len(ParentAction), dtype=torch.bool),
            action=torch.zeros(2, dtype=torch.long),
            log_prob=torch.zeros(2),
            value=torch.zeros(2),
            reward=torch.zeros(2),
            reset=torch.zeros(2, dtype=torch.bool),
        )

    buf.add_step(
        obs_window=torch.zeros(2, 4, p_dim),
        prev_action_window=torch.zeros(2, 4, dtype=torch.long),
        prev_reward_window=torch.zeros(2, 4, 1),
        valid_mask=torch.ones(2, 4, dtype=torch.bool),
        legal_mask=torch.ones(2, len(ParentAction), dtype=torch.bool),
        action=torch.zeros(2, dtype=torch.long),
        log_prob=torch.zeros(2),
        value=torch.zeros(2),
        reward=torch.zeros(2),
        reset=torch.zeros(2, dtype=torch.bool),
    )
    with pytest.raises(RuntimeError, match="full"):
        buf.add_step(
            obs_window=torch.zeros(2, 4, p_dim),
            prev_action_window=torch.zeros(2, 4, dtype=torch.long),
            prev_reward_window=torch.zeros(2, 4),
            valid_mask=torch.ones(2, 4, dtype=torch.bool),
            legal_mask=torch.ones(2, len(ParentAction), dtype=torch.bool),
            action=torch.zeros(2, dtype=torch.long),
            log_prob=torch.zeros(2),
            value=torch.zeros(2),
            reward=torch.zeros(2),
            reset=torch.zeros(2, dtype=torch.bool),
        )
