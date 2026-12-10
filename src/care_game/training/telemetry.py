"""SQLite WAL telemetry writer for training, evaluation, and diagnostics (PRD Section 14)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


class TelemetryStore:
    """Single-writer SQLite WAL telemetry store.

    Tables required by PRD Section 14:
    - runs
    - rollout_metrics
    - evaluation_results
    - checkpoints
    - diagnostic_events
    """

    TABLES: tuple[str, ...] = (
        "runs",
        "rollout_metrics",
        "evaluation_results",
        "checkpoints",
        "diagnostic_events",
    )

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._conn: sqlite3.Connection | None = None

    def connect(self) -> sqlite3.Connection:
        """Open connection in WAL mode and initialize schema if needed."""
        raise NotImplementedError("Implement SQLite WAL connection and schema initialization.")

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def log_rollout(self, run_id: str, update_step: int, metrics: dict[str, Any]) -> None:
        """Batch-write rollout metrics for one PPO update."""
        raise NotImplementedError("Implement rollout_metrics insertion.")

    def log_evaluation(self, run_id: str, update_step: int, summary: dict[str, Any]) -> None:
        """Write frozen evaluation results."""
        raise NotImplementedError("Implement evaluation_results insertion.")

    def log_diagnostic_event(
        self,
        run_id: str,
        event_type: str,
        payload: dict[str, Any],
    ) -> None:
        """Record a diagnostic or demo-intervention event."""
        raise NotImplementedError("Implement diagnostic_events insertion.")
