"""Stage 1 simulator and reward calibration CLI (PRD Sections 8, 13, 18)."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

from care_game import configure_logging
from care_game.config import ExperimentConfig, load_config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CalibrationScenarioResult:
    """Metrics for a single scripted calibration scenario."""

    scenario_name: str
    mean_child_return: float
    mean_parent_return: float
    falls_per_1000_rounds: float
    meals_per_100_rounds: float


@dataclass(frozen=True)
class CalibrationReport:
    """Full Stage 1 calibration report across scripted fixtures."""

    config_hash: str
    scenarios: tuple[CalibrationScenarioResult, ...]
    ordering_passed: bool


def run_calibration(config: ExperimentConfig) -> CalibrationReport:
    """Run scripted trajectory calibration (PRD Section 8)."""
    raise NotImplementedError("Implement Stage 1 simulator calibration per PRD Sections 8 & 13.")


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser matching PRD Section 18."""
    parser = argparse.ArgumentParser(description="Run Stage 1 simulator and reward calibration.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to experiment YAML configuration.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for care_game.evaluation.calibrate."""
    configure_logging()
    args = build_arg_parser().parse_args(argv)
    config = load_config(args.config)
    logger.info("Running calibration for config=%s", args.config)
    run_calibration(config)


if __name__ == "__main__":
    main()
