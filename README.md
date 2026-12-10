# rl-tamagotchi — Two-Actor Transformer RL Care Game

A local Python reinforcement-learning environment and training suite where two separately parameterized causal transformer actor-critics (`child` and `parent`) learn through Independent PPO (IPPO) without demonstrations, action-label supervision, or scripted routines.

See [docs/transformer_rl_care_game_prd.md](docs/transformer_rl_care_game_prd.md) for the full specification, invariants, transition order, and acceptance criteria, and [docs/backlog/README.md](docs/backlog/README.md) for the day-by-day sprint backlog.

## Prerequisites & Setup

- **Python**: `>=3.15` (pinned in `.python-version`)
- **Package manager**: [`uv`](https://docs.astral.sh/uv/)

Sync the environment and install dev tools (`pytest`, `ruff`, `mypy`, `hypothesis`):

```bash
uv sync
```

Verify the skeleton setup:

```bash
uv run pytest
uv run ruff check src tests
```

## Project Layout

```text
pyproject.toml
uv.lock
README.md
configs/
  default.yaml          # Standard partial-observation experiment config
  debug_full.yaml       # Full-state parent observation preset for debugging
  main_partial.yaml     # Main partial-observation parent preset
  smoke.yaml            # Small/fast config for CPU smoke checks
src/care_game/
  config.py             # Pydantic v2 typed configs + YAML loader + config hash
  world.py              # Single-world sequential CareWorld simulator & action IDs
  observations.py       # Versioned, named observation schemas & builders
  env_aec.py            # PettingZoo AEC adapter
  vector_world.py       # Batched sequential world manager
  models/
    attention.py        # Pre-LN causal self-attention block (fast + inspection paths)
    actor_critic.py     # Independent TransformerActorCritic
  rl/
    buffer.py           # Per-actor rollout buffer storing raw decision windows
    collector.py        # Sequential rollout collector with parent boundary handling
    gae.py              # Continuing-task GAE with external reset bootstrapping
    ppo.py              # Auditable clipped PPO update with KL early stopping
  training/
    train.py            # IPPO training loop & CLI
    checkpoint.py       # Atomic paired checkpoints (models, optimizers, RNG, histories)
    telemetry.py        # SQLite WAL telemetry writer
  evaluation/
    baselines.py        # Scripted test-only calibration fixtures
    calibrate.py        # Stage 1 simulator/reward calibration CLI
    evaluate.py         # Frozen matched-pair evaluation CLI
    challenger.py       # Unilateral challenger best-response diagnostic
  ui/
    app.py              # Streamlit dashboard entry point
    render.py           # Plotly world schematic & attention heatmaps
    queries.py          # Read-only SQLite WAL dashboard queries
tests/                  # Unit, property, PettingZoo, PPO, and checkpoint tests
reports/                # Calibration reports, seed summaries, and CPU/MPS benchmarks
```

## CLI Commands

```bash
# Stage 1 simulator & reward calibration
uv run python -m care_game.evaluation.calibrate --config configs/default.yaml

# Training (smoke & full)
uv run python -m care_game.training.train --config configs/smoke.yaml --device cpu
uv run python -m care_game.training.train --config configs/default.yaml --seed 0 --device cpu

# Frozen paired evaluation
uv run python -m care_game.evaluation.evaluate --checkpoint <paired-checkpoint>

# Streamlit demo & telemetry UI
uv run streamlit run src/care_game/ui/app.py

# Tests & checks
uv run pytest
uv run ruff check src tests
```

## Implementation Roadmap (PRD Section 19)

1. **Rules (`world.py`, `observations.py`, `env_aec.py`, `evaluation/calibrate.py`)**:
   Implement legal action masks, the 13-step round transition order, crying hysteresis, reward calculation, observation isolation, PettingZoo AEC wrapper, and Stage 1 calibration tests.
2. **Learning Core (`models/`, `rl/`, `vector_world.py`, `training/train.py`)**:
   Implement `CausalSelfAttentionBlock` (with NaN-safe masking and attention weight inspection), `TransformerActorCritic`, `SequentialRolloutCollector` boundary handling, continuing-task `compute_gae`, and `ppo_update_actor`.
3. **Diagnostics (`evaluation/evaluate.py`, `training/telemetry.py`)**:
   Run isolated single-learner tests, joint `debug_full` / `main_partial` experiments, and multi-seed evaluation reports.
4. **Product (`training/checkpoint.py`, `ui/`)**:
   Implement atomic paired checkpoints, deterministic save/resume tests, SQLite WAL telemetry logging, and the Streamlit/Plotly demo & attention inspection UI.
5. **Optimization & Research Extensions (`evaluation/challenger.py`)**:
   Benchmark Apple MPS vs CPU, profile memory/throughput, and run alternating-update ablations and unilateral challenger diagnostics.
