"""Hand-calculated unit tests for continuing-task GAE (Sprint 2 Day 4)."""

from __future__ import annotations

import pytest
import torch

from care_game.rl import compute_gae


def test_gae_standard_continuing_rollout_hand_calculated() -> None:
    # T = 3, N = 2
    rewards = torch.tensor(
        [
            [1.0, -0.5],
            [2.0, 0.5],
            [0.5, 1.5],
        ]
    )
    values = torch.tensor(
        [
            [0.4, 0.2],
            [0.8, -0.1],
            [1.0, 0.3],
        ]
    )
    bootstrap_values = torch.tensor([1.5, 0.7])
    resets = torch.zeros((3, 2), dtype=torch.bool)
    gamma = 0.9
    gae_lambda = 0.8

    # World 0:
    # d2 = 0.5 + 0.9 * 1.5 - 1.0 = 0.85 -> A2 = 0.85
    # d1 = 2.0 + 0.9 * 1.0 - 0.8 = 2.10 -> A1 = 2.10 + 0.72 * 0.85 = 2.712
    # d0 = 1.0 + 0.9 * 0.8 - 0.4 = 1.32 -> A0 = 1.32 + 0.72 * 2.712 = 3.27264
    # World 1:
    # d2 = 1.5 + 0.9 * 0.7 - 0.3 = 1.83 -> A2 = 1.83
    # d1 = 0.5 + 0.9 * 0.3 - (-0.1) = 0.87 -> A1 = 0.87 + 0.72 * 1.83 = 2.1876
    # d0 = -0.5 + 0.9 * (-0.1) - 0.2 = -0.79 -> A0 = -0.79 + 0.72 * 2.1876 = 0.785072
    expected_adv = torch.tensor(
        [
            [3.27264, 0.785072],
            [2.712, 2.1876],
            [0.85, 1.83],
        ]
    )
    expected_ret = expected_adv + values

    result = compute_gae(
        rewards=rewards,
        values=values,
        bootstrap_values=bootstrap_values,
        resets=resets,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )

    assert not result.advantages.requires_grad
    assert not result.returns.requires_grad
    torch.testing.assert_close(result.advantages, expected_adv, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(result.returns, expected_ret, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("gae_lambda", [0.0, 0.95, 1.0])
def test_gae_lambda_special_cases(gae_lambda: float) -> None:
    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    values = torch.tensor([[0.5], [1.0], [1.5]])
    bootstrap_values = torch.tensor([2.0])
    resets = torch.zeros((3, 1), dtype=torch.bool)
    gamma = 0.9

    result = compute_gae(rewards, values, bootstrap_values, resets, gamma, gae_lambda)

    if gae_lambda == 0.0:
        expected_adv = torch.tensor(
            [
                [1.0 + 0.9 * 1.0 - 0.5],
                [2.0 + 0.9 * 1.5 - 1.0],
                [3.0 + 0.9 * 2.0 - 1.5],
            ]
        )
        torch.testing.assert_close(result.advantages, expected_adv, atol=1e-6, rtol=1e-6)
    elif gae_lambda == 1.0:
        expected_ret = torch.tensor(
            [
                [1.0 + 0.9 * 2.0 + 0.81 * 3.0 + 0.729 * 2.0],
                [2.0 + 0.9 * 3.0 + 0.81 * 2.0],
                [3.0 + 0.9 * 2.0],
            ]
        )
        torch.testing.assert_close(result.returns, expected_ret, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(result.advantages, expected_ret - values, atol=1e-6, rtol=1e-6)
    else:
        # gae_lambda == 0.95 hand check:
        gl = gamma * gae_lambda
        d2 = 3.0 + 0.9 * 2.0 - 1.5
        d1 = 2.0 + 0.9 * 1.5 - 1.0
        d0 = 1.0 + 0.9 * 1.0 - 0.5
        a2 = d2
        a1 = d1 + gl * a2
        a0 = d0 + gl * a1
        expected_adv = torch.tensor([[a0], [a1], [a2]])
        torch.testing.assert_close(result.advantages, expected_adv, atol=1e-6, rtol=1e-6)


def test_gae_mid_rollout_external_reset_bootstraps_and_stops_trace() -> None:
    # T = 4, N = 2; external reset occurs in world 0 after t=1.
    rewards = torch.tensor(
        [
            [1.0, 1.0],
            [0.5, 0.5],
            [10.0, 10.0],
            [2.0, 2.0],
        ]
    )
    values = torch.tensor(
        [
            [0.2, 0.2],
            [0.4, 0.4],
            [0.1, 0.1],
            [0.3, 0.3],
        ]
    )
    end_bootstrap = torch.tensor([1.0, 1.0])
    resets = torch.tensor(
        [
            [False, False],
            [True, False],
            [False, False],
            [False, False],
        ]
    )
    reset_boot = torch.zeros((4, 2))
    reset_boot[1, 0] = 5.0  # Final pre-reset value for world 0 at t=1

    gamma = 0.9
    gae_lambda = 0.95
    gl = gamma * gae_lambda

    result = compute_gae(
        rewards=rewards,
        values=values,
        bootstrap_values=end_bootstrap,
        resets=resets,
        gamma=gamma,
        gae_lambda=gae_lambda,
        reset_bootstrap_values=reset_boot,
    )

    # World 0: t=2,3 are post-reset; t=1 bootstraps from 5.0 and MUST NOT include t=2/t=3!
    w0_a3 = 2.0 + 0.9 * 1.0 - 0.3
    w0_a2 = 10.0 + 0.9 * 0.3 - 0.1 + gl * w0_a3
    w0_a1 = 0.5 + 0.9 * 5.0 - 0.4  # trace stopped by reset[1, 0]=True
    w0_a0 = 1.0 + 0.9 * 0.4 - 0.2 + gl * w0_a1

    # World 1: no reset, trace propagates from t=3 through t=0.
    w1_a3 = w0_a3
    w1_a2 = w0_a2
    w1_a1 = 0.5 + 0.9 * 0.1 - 0.4 + gl * w1_a2
    w1_a0 = 1.0 + 0.9 * 0.4 - 0.2 + gl * w1_a1

    expected_adv = torch.tensor(
        [
            [w0_a0, w1_a0],
            [w0_a1, w1_a1],
            [w0_a2, w1_a2],
            [w0_a3, w1_a3],
        ]
    )
    torch.testing.assert_close(result.advantages, expected_adv, atol=1e-5, rtol=1e-5)

    # Passing 2D bootstrap_values directly must match identically.
    boot_2d = reset_boot.clone()
    boot_2d[-1] = end_bootstrap
    result_2d = compute_gae(rewards, values, boot_2d, resets, gamma, gae_lambda)
    torch.testing.assert_close(result.advantages, result_2d.advantages)
    torch.testing.assert_close(result.returns, result_2d.returns)


def test_gae_detaches_inputs_and_validates_arguments() -> None:
    rewards = torch.ones((2, 2), requires_grad=True)
    values = torch.zeros((2, 2), requires_grad=True)
    boot = torch.ones(2, requires_grad=True)
    resets = torch.zeros((2, 2), dtype=torch.bool)

    res = compute_gae(rewards, values, boot, resets, gamma=0.99, gae_lambda=0.95)
    assert not res.advantages.requires_grad
    assert not res.returns.requires_grad

    with pytest.raises(ValueError, match="2D rewards"):
        compute_gae(torch.ones(4), values, boot, resets, 0.99, 0.95)
    with pytest.raises(ValueError, match="gamma"):
        compute_gae(rewards, values, boot, resets, 1.5, 0.95)
    with pytest.raises(ValueError, match="bootstrap_values"):
        compute_gae(rewards, values, torch.ones(3), resets, 0.99, 0.95)
