"""Streamlit application entry point for demo playback and telemetry (PRD Section 14)."""

from __future__ import annotations

import streamlit as st


def render_sidebar() -> None:
    """Render simulation/training controls in the sidebar (PRD Section 14)."""
    st.sidebar.header("Controls")
    st.sidebar.info("Demo playback uses frozen paired checkpoints (PRD Section 14).")


def main() -> None:
    """Render the Two-Actor Transformer RL Care Game dashboard."""
    st.set_page_config(
        page_title="Care Game — Two-Actor Transformer RL",
        layout="wide",
    )
    st.title("Two-Actor Transformer RL Care Game")
    st.caption("Skeleton UI — implement world, models, IPPO trainer, and telemetry panels.")
    render_sidebar()

    demo_tab, training_tab, attention_tab = st.tabs(
        ["Demo World", "Training & Evaluation Telemetry", "Attention Inspection"]
    )
    with demo_tab:
        st.write("Schematic world view, true state meters, and masked action probabilities.")
    with training_tab:
        st.write("Rollout metrics, PPO diagnostics, and held-out evaluation charts.")
    with attention_tab:
        st.write("Per-layer/per-head attention heatmaps from selected demo histories.")


if __name__ == "__main__":
    main()
