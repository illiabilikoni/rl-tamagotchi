"""Serialization, statistical fall-rate, and 100k-round property tests (PRD Sections 15, 17)."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from care_game.config import RewardConfig, WorldConfig
from care_game.world import CareWorld, ChildAction, ParentAction, RoundPhase


def _random_legal_action(mask: np.ndarray, rng: np.random.Generator) -> int:
    legal = np.flatnonzero(mask)
    assert len(legal) >= 1
    return int(rng.choice(legal))


def test_seed_reproducibility_and_checkpoint_resume() -> None:
    w_cfg = WorldConfig()
    r_cfg = RewardConfig()
    ref = CareWorld(w_cfg, r_cfg, seed=1234)
    clone = CareWorld(w_cfg, r_cfg, seed=9999)

    action_rng = np.random.default_rng(77)
    mid_round_snapshot: dict[str, object] | None = None
    round_boundary_snapshot: dict[str, object] | None = None

    ref_outcomes = []
    for round_idx in range(60):
        c_act = _random_legal_action(ref.child_legal_mask(), action_rng)
        ref.step_child(c_act)
        if round_idx == 25:
            mid_round_snapshot = ref.state_dict()
        p_act = _random_legal_action(ref.parent_legal_mask(), action_rng)
        out = ref.step_parent(p_act)
        ref_outcomes.append((c_act, p_act, out))
        if round_idx == 24:
            round_boundary_snapshot = ref.state_dict()

    # Restore from round-boundary snapshot at round 25 and replay rounds 25..59
    assert round_boundary_snapshot is not None
    clone.load_state_dict(round_boundary_snapshot)
    for c_act, p_act, expected_out in ref_outcomes[25:]:
        clone.step_child(c_act)
        got_out = clone.step_parent(p_act)
        assert got_out == expected_out
    assert clone.state == ref.state

    # Restore from mid-round snapshot (after step_child of round 25) and replay
    assert mid_round_snapshot is not None
    mid_clone = CareWorld(w_cfg, r_cfg, seed=0)
    mid_clone.load_state_dict(mid_round_snapshot)
    assert mid_clone.state.phase == RoundPhase.AWAITING_PARENT
    c25, p25, exp25 = ref_outcomes[25]
    assert mid_clone.step_parent(p25) == exp25
    for c_act, p_act, expected_out in ref_outcomes[26:]:
        mid_clone.step_child(c_act)
        assert mid_clone.step_parent(p_act) == expected_out
    assert mid_clone.state == ref.state


def test_statistical_accidental_fall_rates_match_config() -> None:
    n_trials = 4000
    w_cfg = WorldConfig(
        platform_start_distance=0,
        fall_probability=0.10,
        steadied_fall_probability=0.005,
    )
    r_cfg = RewardConfig()

    unprotected_falls = 0
    w_unprot = CareWorld(w_cfg, r_cfg, seed=101)
    for _ in range(n_trials):
        w_unprot.reset()
        w_unprot.step_child(ChildAction.CLIMB_CHAIR)
        out = w_unprot.step_parent(ParentAction.WAIT)
        if out.accidental_fall:
            unprotected_falls += 1

    steadied_falls = 0
    w_steady = CareWorld(w_cfg, r_cfg, seed=202)
    for _ in range(n_trials):
        w_steady.reset()
        w_steady.step_child(ChildAction.CLIMB_CHAIR)
        out = w_steady.step_parent(ParentAction.STEADY_CHAIR)
        if out.accidental_fall:
            steadied_falls += 1

    unprot_rate = unprotected_falls / n_trials
    steady_rate = steadied_falls / n_trials
    # ~4.5+ sigma wide tolerances so seeded test is stable yet catches scaling bugs
    assert 0.080 <= unprot_rate <= 0.120
    assert 0.0005 <= steady_rate <= 0.012


def test_100k_rounds_random_actions_stay_valid_and_bounded() -> None:
    w_cfg = WorldConfig()
    r_cfg = RewardConfig()
    world = CareWorld(w_cfg, r_cfg, seed=2026)
    policy_rng = np.random.default_rng(31415)

    for expected_round in range(100_000):
        cmask = world.child_legal_mask()
        c_act = _random_legal_action(cmask, policy_rng)
        world.step_child(c_act)

        pmask = world.parent_legal_mask()
        p_act = _random_legal_action(pmask, policy_rng)
        out = world.step_parent(p_act)

        st = world.state
        assert st.round_index == expected_round + 1
        assert st.phase == RoundPhase.AWAITING_CHILD
        assert 0.0 <= st.hunger <= 1.0
        assert 0.0 <= st.boredom <= 1.0
        assert 0.0 <= st.fullness <= 1.0
        assert 0.0 <= st.parent_energy <= 1.0
        assert 0 <= st.platform_distance <= 3
        assert 0 <= st.injury_remaining <= w_cfg.injury_ticks
        assert 0 <= st.food_portions <= w_cfg.food_capacity
        assert 0 <= st.refill_phase < w_cfg.food_refill_interval
        assert 0 <= st.fall_cry_remaining <= w_cfg.fall_cry_ticks
        assert 0 <= st.calm_remaining <= w_cfg.calm_ticks
        assert 0.0 <= st.crying_intensity <= 1.0
        assert np.isfinite(out.child_reward)
        assert np.isfinite(out.parent_reward)


@given(
    seed=st.integers(min_value=0, max_value=10_000),
    action_draws=st.lists(st.integers(min_value=0, max_value=100), min_size=50, max_size=120),
)
@settings(max_examples=25, deadline=None)
def test_hypothesis_arbitrary_legal_trajectories_preserve_invariants(
    seed: int,
    action_draws: list[int],
) -> None:
    w_cfg = WorldConfig()
    world = CareWorld(w_cfg, RewardConfig(), seed=seed)
    for draw in action_draws:
        cmask = world.child_legal_mask()
        c_legal = np.flatnonzero(cmask)
        assert len(c_legal) >= 1
        world.step_child(int(c_legal[draw % len(c_legal)]))

        pmask = world.parent_legal_mask()
        p_legal = np.flatnonzero(pmask)
        assert len(p_legal) >= 1
        world.step_parent(int(p_legal[draw % len(p_legal)]))

        st_now = world.state
        assert 0.0 <= st_now.hunger <= 1.0
        assert 0.0 <= st_now.boredom <= 1.0
        assert 0.0 <= st_now.fullness <= 1.0
        assert 0.0 <= st_now.parent_energy <= 1.0
        assert 0 <= st_now.food_portions <= w_cfg.food_capacity

