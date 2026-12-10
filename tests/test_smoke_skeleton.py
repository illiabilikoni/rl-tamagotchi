"""Skeleton import, interface, and CLI help smoke tests."""

from __future__ import annotations

import pytest

from care_game.config import ModelConfig, ParentObservationPreset
from care_game.env_aec import make_env
from care_game.evaluation.calibrate import build_arg_parser as build_calibrate_parser
from care_game.evaluation.evaluate import build_arg_parser as build_evaluate_parser
from care_game.models import TransformerActorCritic
from care_game.observations import child_observation_spec, parent_observation_spec
from care_game.training.train import build_arg_parser as build_train_parser
from care_game.world import CareWorld, ChildAction, ParentAction, RoundPhase


def test_action_ids_match_prd() -> None:
    assert list(ChildAction) == [0, 1, 2, 3, 4, 5]
    assert list(ParentAction) == [0, 1, 2, 3]


def test_observation_schemas_isolate_child_and_partial_parent() -> None:
    child_spec = child_observation_spec()
    partial_spec = parent_observation_spec(ParentObservationPreset.MAIN_PARTIAL)
    full_spec = parent_observation_spec(ParentObservationPreset.DEBUG_FULL)

    assert "parent_energy" not in child_spec.feature_names
    assert "hunger" not in partial_spec.feature_names
    assert "boredom" not in partial_spec.feature_names
    assert "fullness" not in partial_spec.feature_names
    assert "hunger" in full_spec.feature_names
    assert full_spec.dim > partial_spec.dim


def test_world_and_models_instantiate() -> None:
    from care_game.config import ExperimentConfig

    cfg = ExperimentConfig()
    world = CareWorld(cfg.world, cfg.reward, seed=cfg.seed)
    assert world.state.phase == RoundPhase.AWAITING_CHILD

    env = make_env(cfg)
    assert env.possible_agents == ["child", "parent"]

    child_model = TransformerActorCritic(
        obs_dim=child_observation_spec().dim,
        num_actions=len(ChildAction),
        model_config=ModelConfig(),
    )
    parent_model = TransformerActorCritic(
        obs_dim=parent_observation_spec(cfg.observation.parent_preset).dim,
        num_actions=len(ParentAction),
        model_config=ModelConfig(),
    )
    assert child_model is not parent_model


def test_cli_parsers_parse_expected_flags() -> None:
    train_args = build_train_parser().parse_args(
        ["--config", "configs/smoke.yaml", "--seed", "7", "--device", "cpu"]
    )
    assert train_args.seed == 7
    assert train_args.device == "cpu"

    cal_args = build_calibrate_parser().parse_args(["--config", "configs/default.yaml"])
    assert str(cal_args.config) == "configs/default.yaml"

    eval_args = build_evaluate_parser().parse_args(
        ["--checkpoint", "runs/test/ckpt.pt", "--greedy"]
    )
    assert eval_args.greedy is True


@pytest.mark.parametrize(
    "module_name",
    [
        "care_game.ui.app",
        "care_game.ui.queries",
        "care_game.ui.render",
        "care_game.rl.buffer",
        "care_game.rl.collector",
        "care_game.rl.gae",
        "care_game.rl.ppo",
        "care_game.training.checkpoint",
        "care_game.training.telemetry",
        "care_game.evaluation.baselines",
        "care_game.evaluation.challenger",
    ],
)
def test_skeleton_modules_import_cleanly(module_name: str) -> None:
    __import__(module_name)
