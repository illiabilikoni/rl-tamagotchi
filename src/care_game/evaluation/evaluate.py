"""Frozen matched-pair evaluation CLI (PRD Sections 13, 14, 18)."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

from care_game import configure_logging

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregate behavioral and reward metrics over frozen evaluation worlds."""

    checkpoint_path: str
    eval_worlds: int
    eval_rounds: int
    warmup_discard_rounds: int
    greedy: bool
    mean_child_reward: float
    mean_parent_reward: float
    voluntary_falls_per_1000: float
    accidental_falls_per_1000: float
    meals_per_100: float


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str = "cpu",
    greedy: bool = False,
) -> EvaluationSummary:
    """Evaluate a frozen paired checkpoint on held-out seeds."""
    raise NotImplementedError("Implement frozen pair evaluation per PRD Section 13.")


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser matching PRD Section 18."""
    parser = argparse.ArgumentParser(description="Evaluate a frozen paired checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to paired .pt checkpoint file.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "mps"],
        help="Evaluation execution device.",
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Evaluate greedy argmax actions instead of primary sampled policies.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for care_game.evaluation.evaluate."""
    configure_logging()
    args = build_arg_parser().parse_args(argv)
    logger.info("Evaluating checkpoint=%s greedy=%s", args.checkpoint, args.greedy)
    evaluate_checkpoint(args.checkpoint, device=args.device, greedy=args.greedy)


if __name__ == "__main__":
    main()
