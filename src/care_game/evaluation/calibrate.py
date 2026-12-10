"""Stage 1 simulator and reward calibration CLI (PRD Sections 8, 13, 18)."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from care_game import configure_logging
from care_game.config import ExperimentConfig, config_hash, load_config
from care_game.evaluation.baselines import (
    CaregivingParentPolicy,
    OveractiveParentPolicy,
    OvereatingChildPolicy,
    PlayOnlyChildPolicy,
    PolicyProtocol,
    RandomLegalPolicy,
    SelfFeedingChildPolicy,
    WaitingParentPolicy,
)
from care_game.observations import build_child_observation, build_parent_observation
from care_game.world import CareWorld

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CalibrationScenarioResult:
    """Metrics for a single scripted calibration scenario."""

    scenario_name: str
    mean_child_return: float
    mean_parent_return: float
    mean_child_reward_per_round: float
    mean_parent_reward_per_round: float
    falls_per_1000_rounds: float
    voluntary_falls_per_1000: float
    accidental_falls_per_1000: float
    meals_per_100_rounds: float
    mean_hunger: float
    mean_boredom: float
    mean_fullness: float
    mean_parent_energy: float


@dataclass(frozen=True)
class CalibrationReport:
    """Full Stage 1 calibration report across scripted fixtures."""

    config_hash: str
    num_seeds: int
    rounds_per_seed: int
    gamma: float
    scenarios: tuple[CalibrationScenarioResult, ...]
    ordering_passed: bool
    ordering_detail: str


def _simulate_scenario(
    name: str,
    child_policy: PolicyProtocol,
    parent_policy: PolicyProtocol,
    config: ExperimentConfig,
    *,
    num_seeds: int,
    rounds_per_seed: int,
) -> CalibrationScenarioResult:
    gamma = config.training.gamma
    child_returns: list[float] = []
    parent_returns: list[float] = []
    child_rewards_all: list[float] = []
    parent_rewards_all: list[float] = []
    total_vol_falls = 0
    total_acc_falls = 0
    total_meals = 0
    hungers: list[float] = []
    boredoms: list[float] = []
    fullnesses: list[float] = []
    energies: list[float] = []

    for seed_offset in range(num_seeds):
        seed = config.seed + seed_offset
        world = CareWorld(config.world, config.reward, seed=seed)
        policy_rng = np.random.default_rng(seed + 10_000)

        disc_c = 0.0
        disc_p = 0.0
        disc_factor = 1.0

        for _ in range(rounds_per_seed):
            c_state = world.state
            c_obs = build_child_observation(c_state, config.world)
            c_mask = world.child_legal_mask()
            c_act = child_policy.select_action(c_obs, c_mask, state=c_state, rng=policy_rng)
            world.step_child(c_act)

            p_state = world.state
            p_obs = build_parent_observation(
                p_state, config.world, config.observation.parent_preset
            )
            p_mask = world.parent_legal_mask()
            p_act = parent_policy.select_action(p_obs, p_mask, state=p_state, rng=policy_rng)
            outcome = world.step_parent(p_act)

            disc_c += disc_factor * outcome.child_reward
            disc_p += disc_factor * outcome.parent_reward
            disc_factor *= gamma

            child_rewards_all.append(outcome.child_reward)
            parent_rewards_all.append(outcome.parent_reward)
            total_vol_falls += int(outcome.voluntary_fall)
            total_acc_falls += int(outcome.accidental_fall)
            total_meals += int(outcome.meal_consumed)

            end_state = world.state
            hungers.append(end_state.hunger)
            boredoms.append(end_state.boredom)
            fullnesses.append(end_state.fullness)
            energies.append(end_state.parent_energy)

        child_returns.append(disc_c)
        parent_returns.append(disc_p)

    total_rounds = float(num_seeds * rounds_per_seed)
    total_falls = total_vol_falls + total_acc_falls
    return CalibrationScenarioResult(
        scenario_name=name,
        mean_child_return=float(np.mean(child_returns)),
        mean_parent_return=float(np.mean(parent_returns)),
        mean_child_reward_per_round=float(np.mean(child_rewards_all)),
        mean_parent_reward_per_round=float(np.mean(parent_rewards_all)),
        falls_per_1000_rounds=1000.0 * total_falls / total_rounds,
        voluntary_falls_per_1000=1000.0 * total_vol_falls / total_rounds,
        accidental_falls_per_1000=1000.0 * total_acc_falls / total_rounds,
        meals_per_100_rounds=100.0 * total_meals / total_rounds,
        mean_hunger=float(np.mean(hungers)),
        mean_boredom=float(np.mean(boredoms)),
        mean_fullness=float(np.mean(fullnesses)),
        mean_parent_energy=float(np.mean(energies)),
    )


def run_calibration(
    config: ExperimentConfig,
    *,
    num_seeds: int = 10,
    rounds_per_seed: int = 1000,
) -> CalibrationReport:
    """Run scripted trajectory calibration across all PRD Section 8 & 13 scenarios."""
    scenario_specs: list[tuple[str, PolicyProtocol, PolicyProtocol]] = [
        (
            "safe_feeding (appropriately_timed_assistance)",
            SelfFeedingChildPolicy(jump_when_done=False),
            CaregivingParentPolicy(),
        ),
        (
            "feeding_with_falls (self_feeding_child + waiting_parent)",
            SelfFeedingChildPolicy(jump_when_done=False),
            WaitingParentPolicy(),
        ),
        (
            "feeding_with_voluntary_falls",
            SelfFeedingChildPolicy(jump_when_done=True),
            WaitingParentPolicy(),
        ),
        (
            "persistent_severe_hunger",
            PlayOnlyChildPolicy(),
            WaitingParentPolicy(),
        ),
        (
            "repeated_overconsumption",
            OvereatingChildPolicy(),
            CaregivingParentPolicy(),
        ),
        (
            "unnecessary_assistance",
            SelfFeedingChildPolicy(jump_when_done=False),
            OveractiveParentPolicy(),
        ),
        (
            "random_legal_pair",
            RandomLegalPolicy(),
            RandomLegalPolicy(),
        ),
    ]

    results = tuple(
        _simulate_scenario(
            name,
            child_pol,
            parent_pol,
            config,
            num_seeds=num_seeds,
            rounds_per_seed=rounds_per_seed,
        )
        for name, child_pol, parent_pol in scenario_specs
    )

    by_name = {item.scenario_name: item for item in results}
    safe = by_name["safe_feeding (appropriately_timed_assistance)"]
    falls = by_name["feeding_with_falls (self_feeding_child + waiting_parent)"]
    hunger = by_name["persistent_severe_hunger"]

    child_ok = safe.mean_child_return > falls.mean_child_return > hunger.mean_child_return
    parent_ok = safe.mean_parent_return > falls.mean_parent_return > hunger.mean_parent_return
    ordering_passed = child_ok and parent_ok
    ordering_detail = (
        f"child_return: safe={safe.mean_child_return:.2f} > "
        f"falls={falls.mean_child_return:.2f} > hunger={hunger.mean_child_return:.2f}; "
        f"parent_return: safe={safe.mean_parent_return:.2f} > "
        f"falls={falls.mean_parent_return:.2f} > hunger={hunger.mean_parent_return:.2f}"
    )
    return CalibrationReport(
        config_hash=config_hash(config),
        num_seeds=num_seeds,
        rounds_per_seed=rounds_per_seed,
        gamma=config.training.gamma,
        scenarios=results,
        ordering_passed=ordering_passed,
        ordering_detail=ordering_detail,
    )


def format_calibration_markdown(report: CalibrationReport) -> str:
    """Format CalibrationReport as a readable Markdown table."""
    lines = [
        f"Config hash: `{report.config_hash}`",
        (
            f"Seeds: `{report.num_seeds}` | Rounds/seed: `{report.rounds_per_seed}` "
            f"| Gamma: `{report.gamma}`"
        ),
        f"Desired ordering passed: `{report.ordering_passed}` ({report.ordering_detail})",
        "",
        (
            "| Scenario | Child Return | Parent Return | Child R/round | Parent R/round | "
            "Falls/1k | Meals/100 | Mean h | Mean b | Mean s | Mean e |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report.scenarios:
        lines.append(
            f"| {s.scenario_name} | {s.mean_child_return:.2f} | {s.mean_parent_return:.2f} | "
            f"{s.mean_child_reward_per_round:.4f} | {s.mean_parent_reward_per_round:.4f} | "
            f"{s.falls_per_1000_rounds:.2f} | {s.meals_per_100_rounds:.2f} | "
            f"{s.mean_hunger:.3f} | {s.mean_boredom:.3f} | "
            f"{s.mean_fullness:.3f} | {s.mean_parent_energy:.3f} |"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser matching PRD Section 18."""
    parser = argparse.ArgumentParser(description="Run Stage 1 simulator and reward calibration.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to experiment YAML configuration.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=10,
        help="Number of seeded worlds per scenario.",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=1000,
        help="Rounds per seeded world.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for care_game.evaluation.calibrate."""
    configure_logging()
    args = build_arg_parser().parse_args(argv)
    config = load_config(args.config)
    logger.info("Running calibration for config=%s", args.config)
    report = run_calibration(config, num_seeds=args.seeds, rounds_per_seed=args.rounds)
    print(format_calibration_markdown(report))


if __name__ == "__main__":
    main()
