"""Unit tests for TransformerActorCritic (Sprint 2 Day 2)."""

from __future__ import annotations

import pytest
import torch

from care_game.config import ModelConfig, ParentObservationPreset
from care_game.models import TransformerActorCritic
from care_game.observations import child_observation_spec, parent_observation_spec
from care_game.world import ChildAction, ParentAction


def _make_child_model(seed: int = 0) -> TransformerActorCritic:
    torch.manual_seed(seed)
    model = TransformerActorCritic(
        obs_dim=child_observation_spec().dim,
        num_actions=len(ChildAction),
        model_config=ModelConfig(),
    )
    model.eval()
    return model


def test_left_padding_invariance_across_window_lengths() -> None:
    model = _make_child_model(seed=10)
    obs_dim = model.obs_dim
    k = model.model_config.history_window

    torch.manual_seed(11)
    valid_len = 4
    obs_short = torch.randn(2, valid_len, obs_dim)
    prev_act_short = torch.tensor(
        [[model.start_action_id, 0, 2, 3], [model.start_action_id, 1, 1, 5]]
    )
    prev_rew_short = torch.tensor([[0.0, -0.1, 0.2, 0.5], [0.0, -0.3, -0.2, 0.1]])
    valid_short = torch.ones(2, valid_len, dtype=torch.bool)

    def _left_pad(total_len: int, garbage_scale: float) -> tuple[torch.Tensor, ...]:
        pad_len = total_len - valid_len
        obs_pad = torch.randn(2, pad_len, obs_dim) * garbage_scale
        act_pad = torch.randint(0, model.num_actions + 1, (2, pad_len))
        rew_pad = torch.randn(2, pad_len) * garbage_scale
        return (
            torch.cat([obs_pad, obs_short], dim=1),
            torch.cat([act_pad, prev_act_short], dim=1),
            torch.cat([rew_pad, prev_rew_short], dim=1),
            torch.cat([torch.zeros(2, pad_len, dtype=torch.bool), valid_short], dim=1),
        )

    obs_mid, act_mid, rew_mid, valid_mid = _left_pad(10, garbage_scale=5.0)
    obs_full, act_full, rew_full, valid_full = _left_pad(k, garbage_scale=10.0)

    with torch.no_grad():
        out_short = model(
            obs_short, prev_act_short, prev_rew_short, valid_short, return_attentions=True
        )
        out_mid = model(obs_mid, act_mid, rew_mid, valid_mid, return_attentions=False)
        out_full = model(obs_full, act_full, rew_full, valid_full, return_attentions=True)

    torch.testing.assert_close(out_short.logits, out_mid.logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_short.logits, out_full.logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_short.values, out_mid.values, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_short.values, out_full.values, atol=1e-5, rtol=1e-5)

    assert out_short.attentions is not None and out_full.attentions is not None
    assert len(out_short.attentions) == model.model_config.n_layers
    for attn_s, attn_f in zip(out_short.attentions, out_full.attentions, strict=True):
        assert attn_s.shape == (2, model.model_config.n_heads, valid_len, valid_len)
        assert attn_f.shape == (2, model.model_config.n_heads, k, k)
        torch.testing.assert_close(
            attn_s,
            attn_f[:, :, -valid_len:, -valid_len:],
            atol=1e-5,
            rtol=1e-5,
        )


def test_blocks_have_independent_weights() -> None:
    model = _make_child_model(seed=12)
    assert len(model.blocks) == 2
    b0_params = dict(model.blocks[0].named_parameters())
    b1_params = dict(model.blocks[1].named_parameters())
    assert set(b0_params) == set(b1_params)

    any_different = False
    for name in b0_params:
        p0, p1 = b0_params[name], b1_params[name]
        assert p0 is not p1
        assert p0.data_ptr() != p1.data_ptr()
        if p0.ndim >= 2 and not torch.allclose(p0, p1):
            any_different = True
    assert any_different


def test_start_token_and_near_uniform_initial_legal_probabilities() -> None:
    model = _make_child_model(seed=13)
    assert model.start_action_id == len(ChildAction)
    assert model.prev_action_emb.num_embeddings == len(ChildAction) + 1

    obs = torch.rand(4, 1, model.obs_dim)
    prev_act = torch.full((4, 1), model.start_action_id, dtype=torch.long)
    prev_rew = torch.zeros(4, 1)
    valid = torch.ones(4, 1, dtype=torch.bool)
    legal = torch.tensor(
        [
            [True, True, False, False, True, False],
            [True, False, True, False, True, False],
            [False, False, False, True, True, True],
            [True, True, True, True, True, True],
        ]
    )

    with torch.no_grad():
        out = model(obs, prev_act, prev_rew, valid)
        masked = model.mask_logits(out.logits, legal)
        probs = torch.softmax(masked, dim=-1)

    assert torch.all(probs[~legal] == 0.0)
    for row in range(legal.shape[0]):
        n_legal = int(legal[row].sum().item())
        expected = 1.0 / n_legal
        torch.testing.assert_close(
            probs[row, legal[row]],
            torch.full((n_legal,), expected),
            atol=0.05,
            rtol=0.05,
        )


def test_sample_and_evaluate_actions_consistency_and_greedy() -> None:
    model = _make_child_model(seed=14)
    k = model.model_config.history_window
    torch.manual_seed(15)
    obs = torch.rand(6, k, model.obs_dim)
    prev_act = torch.randint(0, model.num_actions + 1, (6, k))
    prev_rew = torch.randn(6, k, 1)
    valid = torch.ones(6, k, dtype=torch.bool)
    valid[0, :30] = False
    legal = torch.tensor(
        [
            [True, False, False, True, True, False],
            [False, True, False, False, True, False],
            [True, True, True, False, True, False],
            [False, False, False, True, True, True],
            [True, False, True, False, True, False],
            [False, False, False, False, True, True],
        ]
    )

    gen = torch.Generator().manual_seed(99)
    with torch.no_grad():
        sampled = model.sample_actions(
            obs, prev_act, prev_rew, valid, legal, generator=gen, return_attentions=False
        )
        evaluated = model.evaluate_actions(
            obs, prev_act, prev_rew, valid, legal, sampled.actions, return_attentions=True
        )
        greedy = model.sample_actions(obs, prev_act, prev_rew, valid, legal, greedy=True)

    assert sampled.attentions is None
    assert evaluated.attentions is not None
    assert len(evaluated.attentions) == model.model_config.n_layers
    assert bool(legal.gather(-1, sampled.actions.unsqueeze(-1)).squeeze(-1).all())
    assert bool(legal.gather(-1, greedy.actions.unsqueeze(-1)).squeeze(-1).all())
    torch.testing.assert_close(sampled.log_probs, evaluated.log_probs, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(sampled.values, evaluated.values, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(sampled.logits, evaluated.logits, atol=1e-6, rtol=1e-6)
    assert torch.all(evaluated.entropy >= 0.0)
    assert torch.equal(greedy.actions, greedy.logits.argmax(dim=-1))


def test_zero_parameter_or_gradient_sharing_between_child_and_parent() -> None:
    torch.manual_seed(20)
    cfg = ModelConfig()
    child_model = TransformerActorCritic(
        obs_dim=child_observation_spec().dim,
        num_actions=len(ChildAction),
        model_config=cfg,
    )
    parent_model = TransformerActorCritic(
        obs_dim=parent_observation_spec(ParentObservationPreset.MAIN_PARTIAL).dim,
        num_actions=len(ParentAction),
        model_config=cfg,
    )

    child_ptrs = {p.data_ptr() for p in child_model.parameters()}
    parent_ptrs = {p.data_ptr() for p in parent_model.parameters()}
    assert child_ptrs.isdisjoint(parent_ptrs)

    obs_c = torch.rand(3, 8, child_model.obs_dim)
    act_c = torch.full((3, 8), child_model.start_action_id, dtype=torch.long)
    rew_c = torch.zeros(3, 8)
    val_c = torch.ones(3, 8, dtype=torch.bool)
    leg_c = torch.ones(3, len(ChildAction), dtype=torch.bool)

    eval_c = child_model.evaluate_actions(
        obs_c, act_c, rew_c, val_c, leg_c, torch.zeros(3, dtype=torch.long)
    )
    loss_c = -(eval_c.log_probs + eval_c.entropy).mean() + eval_c.values.pow(2).mean()
    loss_c.backward()

    assert all(p.grad is not None for p in child_model.parameters())
    assert all(p.grad is None for p in parent_model.parameters())

    child_model.zero_grad(set_to_none=True)
    obs_p = torch.rand(3, 8, parent_model.obs_dim)
    act_p = torch.full((3, 8), parent_model.start_action_id, dtype=torch.long)
    rew_p = torch.zeros(3, 8)
    val_p = torch.ones(3, 8, dtype=torch.bool)
    leg_p = torch.ones(3, len(ParentAction), dtype=torch.bool)

    eval_p = parent_model.evaluate_actions(
        obs_p, act_p, rew_p, val_p, leg_p, torch.zeros(3, dtype=torch.long)
    )
    loss_p = -(eval_p.log_probs + eval_p.entropy).mean() + eval_p.values.pow(2).mean()
    loss_p.backward()

    assert all(p.grad is not None for p in parent_model.parameters())
    assert all(p.grad is None for p in child_model.parameters())


def test_validation_guards() -> None:
    model = _make_child_model(seed=21)
    obs = torch.rand(2, 4, model.obs_dim)
    act = torch.zeros(2, 4, dtype=torch.long)
    rew = torch.zeros(2, 4)
    valid = torch.ones(2, 4, dtype=torch.bool)

    with pytest.raises(ValueError, match="seq_len"):
        model(
            torch.rand(2, model.model_config.history_window + 1, model.obs_dim),
            torch.zeros(2, model.model_config.history_window + 1, dtype=torch.long),
            torch.zeros(2, model.model_config.history_window + 1),
            torch.ones(2, model.model_config.history_window + 1, dtype=torch.bool),
        )
    with pytest.raises(ValueError, match="at least one valid token"):
        model(obs, act, rew, torch.zeros(2, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="prev_action_seq IDs"):
        bad_act = act.clone()
        bad_act[0, 0] = model.start_action_id + 1
        model(obs, bad_act, rew, valid)
    with pytest.raises(ValueError, match="at least one legal action"):
        model.mask_logits(
            torch.zeros(2, model.num_actions),
            torch.zeros(2, model.num_actions, dtype=torch.bool),
        )
    with pytest.raises(ValueError, match="illegal action"):
        legal = torch.tensor(
            [[True, False, False, False, False, False], [True, True, True, True, True, True]]
        )
        model.evaluate_actions(obs, act, rew, valid, legal, torch.tensor([1, 0]))
