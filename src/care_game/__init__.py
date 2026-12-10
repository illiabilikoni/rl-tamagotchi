"""Two-actor causal transformer RL care game (Independent PPO)."""

from __future__ import annotations

import logging

__version__ = "0.1.0"


def configure_logging(level: int = logging.INFO) -> None:
    """Configure structured standard-library logging for CLI entry points."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


__all__ = ["__version__", "configure_logging"]
