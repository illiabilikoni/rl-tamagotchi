# Sprint 4 — Atomic Checkpoints, SQLite Telemetry & Streamlit UI

**PRD Milestone 4 (Product)** | **Duration**: 6 days | **Target packages**: `training/telemetry.py`, `training/checkpoint.py`, `ui/`

---

## Day 1 — SQLite WAL Telemetry Schema & Batched Writer (`training/telemetry.py`)

- **Goal**: Implement `TelemetryStore` in SQLite WAL mode with all 5 PRD tables and bounded retention controls.
- **PRD Sections**: 4 (invariant 10), 14, 17
- **Files to read**: `src/care_game/training/telemetry.py`, `src/care_game/training/train.py`
- **Files to edit**: `src/care_game/training/telemetry.py`, `tests/test_telemetry.py` (new)
- **Tasks**:
  1. Implement `connect()` with `PRAGMA journal_mode=WAL;`, `PRAGMA synchronous=NORMAL;`, and schema creation for:
     - `runs` (run_id, experiment_name, config_hash, seed, python_version, torch_version, git_rev, created_at)
     - `rollout_metrics` (run_id, update_step, total_rounds, child/parent losses, KL, clip_fraction, explained_var, grad_norm, rollout rewards & behavioral rates, units/denominators)
     - `evaluation_results` (run_id, update_step, greedy, eval_worlds, eval_rounds, warmup_discard, metrics)
     - `checkpoints` (run_id, update_step, path, child_policy_version, parent_policy_version, created_at)
     - `diagnostic_events` (run_id, event_type, timestamp, payload_json)
  2. Enforce bounded retention / sampling on any high-frequency decision traces.
  3. Wire `TelemetryStore` into `train.py` (one batch write per rollout update).
  4. Write concurrent-reader + single-writer tests verifying WAL mode and non-blocking reads.
- **Verification**:
  ```bash
  uv run pytest tests/test_telemetry.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Implement `TelemetryStore` + tests first; wire into `train.py` if time remains.

---

## Day 2 — Atomic Paired Checkpoints (`training/checkpoint.py`)

- **Goal**: Implement atomic `save_checkpoint` and `load_checkpoint` capturing full training and simulation state.
- **PRD Sections**: 15, 17
- **Files to read**: `src/care_game/training/checkpoint.py`, `src/care_game/rl/collector.py`, `src/care_game/vector_world.py`
- **Files to edit**: `src/care_game/training/checkpoint.py`, `src/care_game/training/train.py`, `tests/test_checkpoint.py` (new)
- **Tasks**:
  1. Capture complete paired payload: both models, both optimizer states, RNG states (Python `random`, NumPy, per-world RNGs, `torch`, device RNG where supported), sliding histories, `CollectorPhase` + retained boundary action, world states, counters, config hash/schema, Python/package versions, and git revision.
  2. Write to a temporary `.pt.tmp` file on the same filesystem, flush/`fsync`, and `os.replace` atomically.
  3. Wire periodic checkpoint saving and `--resume` loading into `train.py` (checkpointing only at declared safe boundaries).
  4. Write unit tests verifying atomic temp-file cleanup and full metadata round-trip.
- **Verification**:
  ```bash
  uv run pytest tests/test_checkpoint.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Complete `save_checkpoint`/`load_checkpoint` + round-trip test first; wire `--resume` on Day 3 if needed.

---

## Day 3 — Deterministic Save/Resume Equivalence Tests

- **Goal**: Prove deterministic CPU checkpoint/resume equivalence against an uninterrupted reference run.
- **PRD Sections**: 15, 17 (Model/PPO)
- **Files to read**: `src/care_game/training/train.py`, `src/care_game/training/checkpoint.py`
- **Files to edit**: `tests/test_resume_determinism.py` (new), `src/care_game/training/train.py` (if RNG/boundary adjustments needed)
- **Tasks**:
  1. Write a deterministic CPU test running `configs/smoke.yaml` for 4 updates uninterrupted vs saving after update 2 and resuming for updates 3–4.
  2. Assert exact equality of final model weights, optimizer state, world states, round counters, and rollout rewards/losses.
  3. Explicitly enforce and test the safe-boundary checkpoint rule (either prohibit mid-round checkpointing loudly or verify mid-round save/resume if exposed).
- **Verification**:
  ```bash
  uv run pytest tests/test_resume_determinism.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Single focused verification day; keeps debugging scope tight.

---

## Day 4 — UI Queries & Plotly Schematic / Attention Renderers

- **Goal**: Implement read-only SQLite queries (`ui/queries.py`) and Plotly figures (`ui/render.py`) for schematic world state, metrics, and attention heatmaps.
- **PRD Sections**: 14
- **Files to read**: `src/care_game/ui/queries.py`, `src/care_game/ui/render.py`, `src/care_game/training/telemetry.py`
- **Files to edit**: `src/care_game/ui/queries.py`, `src/care_game/ui/render.py`, `tests/test_ui_helpers.py` (new)
- **Tasks**:
  1. Implement `fetch_runs`, `fetch_rollout_metrics`, `fetch_evaluation_results`, and `fetch_checkpoints` / `fetch_diagnostic_events` in `ui/queries.py` using read-only SQLite URI mode.
  2. Implement `render_world_schematic(state)` showing chair, movable platform distance (0..3), food portions/refill timer, child elevation/injury/crying, and parent energy/support state.
  3. Implement `render_attention_heatmap(attention_weights, layer_index, head_index)` (with explicit caption noting attention traces are diagnostics, not proven motives) plus metric chart helpers (welfare vs effort, falls/1000, meals/100, losses/KL/entropy).
  4. Write unit tests validating query outputs on a temp WAL DB and figure generation without Streamlit server startup.
- **Verification**:
  ```bash
  uv run pytest tests/test_ui_helpers.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Keep queries + schematic + attention heatmap tested in isolation before assembling Streamlit layout on Day 5.

---

## Day 5 — Streamlit Demo World Tab (Frozen Checkpoint Playback & Human Override)

- **Goal**: Implement the interactive persistent demo world tab in `ui/app.py` with frozen checkpoint loading and demo-only human override.
- **PRD Sections**: 4 (invariant 9), 14
- **Files to read**: `src/care_game/ui/app.py`, `src/care_game/ui/render.py`, `src/care_game/training/checkpoint.py`
- **Files to edit**: `src/care_game/ui/app.py`, `src/care_game/ui/demo_session.py` (new helper for testable demo state), `tests/test_demo_session.py` (new)
- **Tasks**:
  1. Implement `DemoSession` helper managing a frozen loaded paired checkpoint (`model.eval()` + `torch.no_grad()`), sliding `K=32` histories, single-round step, play/pause, restart, sampled-vs-greedy toggle, and checkpoint version display (reloading only explicitly or at safe round boundaries).
  2. Add optional **DEMO ONLY** human action override for child or parent, logging a flagged `diagnostic_events` entry and ensuring it never enters training buffers or formal evaluation.
  3. Render schematic view, true needs/fullness/crying/injury/energy/refill meters, current actions, masked action probabilities, and per-role rewards in `ui/app.py`.
  4. Test `DemoSession` transitions, greedy vs sampled playback, and human-override isolation in `tests/test_demo_session.py`.
- **Verification**:
  ```bash
  uv run pytest tests/test_demo_session.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Put all stateful logic in `demo_session.py` so it is fast to test without launching Streamlit.

---

## Day 6 — Streamlit Telemetry, Training Controls & Attention Inspection Tabs

- **Goal**: Complete `ui/app.py` with `st.fragment(run_every="1s")` live telemetry polling, training control state, config launcher, and attention inspection tab.
- **PRD Sections**: 14, 17, 18
- **Files to read**: `src/care_game/ui/app.py`, `src/care_game/ui/queries.py`, `src/care_game/ui/render.py`
- **Files to edit**: `src/care_game/ui/app.py`, `tests/test_ui_app_smoke.py` (new)
- **Tasks**:
  1. Wire `st.fragment(run_every="1s")` telemetry refresh reading SQLite WAL tables (`rollout_metrics`, `evaluation_results`) without coupling UI speed to training throughput.
  2. Add controls distinguishing **pause simulation** vs **pause/resume training** (via run control file/flag), freeze either learner, paired checkpoint selector, and "create new experiment from edited config" YAML export/launch helper.
  3. Wire the **Attention Inspection** tab displaying per-layer/per-head heatmaps from the selected demo history (`return_attentions=True`).
  4. Add Streamlit `AppTest` smoke test (`streamlit.testing.v1.AppTest`) verifying the app renders cleanly with zero exceptions.
  5. Manually verify `uv run streamlit run src/care_game/ui/app.py`.
- **Verification**:
  ```bash
  uv run pytest tests/test_ui_app_smoke.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Wire telemetry + attention tabs first; config-editor launcher can be a concise YAML textarea + save button.
