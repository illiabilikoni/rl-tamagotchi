"""Independent PPO training CLI and main loop (PRD Sections 11, 12, 18)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from care_game import configure_logging
from care_game.config import ExperimentConfig, load_config

logger = logging.getLogger(__name__)


def train(
    config: ExperimentConfig,
    *,
    device: str = "cpu",
    resume_from: str | Path | None = None,
) -> Path:
    """Run Independent PPO training and return the run directory path."""
    raise NotImplementedError("Implement IPPO training loop per PRD Sections 11 & 12.")


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser matching PRD Section 18."""
    parser = argparse.ArgumentParser(description="Train two-actor transformer IPPO agents.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to experiment YAML configuration.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional seed override.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "mps"],
        help="Execution device (CPU is reference; MPS optional after capability checks).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional paired checkpoint path to resume training.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for care_game.training.train."""
    configure_logging()
    args = build_arg_parser().parse_args(argv)
    config = load_config(args.config)
    if args.seed is not None:
        config = config.model_copy(update={"seed": args.seed})
    logger.info(
        "Starting training for experiment=%s seed=%s device=%s",
        config.experiment_name,
        config.seed,
        args.device,
    )
    train(config, device=args.device, resume_from=args.resume)


if __name__ == "__main__":
    main()
