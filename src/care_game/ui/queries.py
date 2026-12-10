"""Read-only SQLite WAL query helpers for the Streamlit dashboard (PRD Section 14)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


def open_readonly_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open a read-only SQLite connection against the WAL telemetry database."""
    path = Path(db_path)
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def fetch_runs(db_path: str | Path) -> list[dict[str, Any]]:
    """Return recorded training runs."""
    raise NotImplementedError("Implement SQLite query for runs table.")


def fetch_rollout_metrics(db_path: str | Path, run_id: str) -> list[dict[str, Any]]:
    """Return rollout_metrics rows for the selected run."""
    raise NotImplementedError("Implement SQLite query for rollout_metrics table.")


def fetch_evaluation_results(db_path: str | Path, run_id: str) -> list[dict[str, Any]]:
    """Return evaluation_results rows for the selected run."""
    raise NotImplementedError("Implement SQLite query for evaluation_results table.")
