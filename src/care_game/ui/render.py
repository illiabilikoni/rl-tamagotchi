"""Plotly charts and schematic world rendering helpers (PRD Section 14)."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from care_game.world import WorldState


def render_world_schematic(state: WorldState) -> go.Figure:
    """Render schematic chair, food, movable platform, child elevation, and parent state."""
    raise NotImplementedError("Implement schematic world Plotly figure per PRD Section 14.")


def render_attention_heatmap(
    attention_weights: np.ndarray,
    *,
    layer_index: int,
    head_index: int,
) -> go.Figure:
    """Render per-layer/per-head attention heatmap (diagnostic trace, not proven motive)."""
    raise NotImplementedError("Implement attention heatmap Plotly figure per PRD Section 14.")
