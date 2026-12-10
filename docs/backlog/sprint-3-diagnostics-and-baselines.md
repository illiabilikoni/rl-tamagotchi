# Sprint 3 — Diagnostics, Isolated Learners & Stage 3 Joint Baselines

**PRD Milestone 3 (Diagnostics)** | **Duration**: 5 days | **Target packages**: `evaluation/`, `training/train.py`, `reports/`

---

## Day 1 — Run Directories & Frozen Matched-Pair Evaluator (`evaluate.py`)

- **Goal**: Implement run-scoped output paths in `train.py` and the `evaluate_checkpoint` engine + CLI in `evaluation/evaluate.py`.
- **PRD Sections**: 13 (Stage 4), 14, 18
- **Files to read**: `src/care_game/evaluation/evaluate.py`, `src/care_game/training/train.py`, `src/care_game/rl/collector.py`
- **Files to edit**: `src/care_game/evaluation/evaluate.py`, `src/care_game/training/train.py`, `tests/test_evaluate.py` (new)
- **Tasks**:
  1. Add run directory creation (`runs/<experiment>_seed<N>_<timestamp>/`) with resolved config snapshot in `train.py`.
  2. Implement `evaluate_checkpoint` (or an internal `evaluate_policies(child_policy, parent_policy, config)` helper reusable during training):
     - Run `eval_worlds` (`10`) x `eval_rounds` (`2000`) on held-out seeds (`seed + 10_000`), discarding first `eval_warmup_discard_rounds` (`200`) for stationary summaries while retaining raw aggregates.
     - Support both primary sampled policies and `--greedy` mode (distinctly labeled).
  3. Add unit test with smoke config verifying warmup discard indexing and deterministic held-out evaluation.
- **Verification**:
  ```bash
  uv run pytest tests/test_evaluate.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Implement `evaluate_policies` + test first; wire `--checkpoint` loader once Sprint 4 checkpointing lands (or minimal `.pt` save/load stub if needed).

---

## Day 2 — Behavioral Metrics & Diagnostic Counters

- **Goal**: Compute and test the full suite of PRD behavioral & training metrics during evaluation and training rollouts.
- **PRD Sections**: 14, 16, 17 (Behavioral acceptance)
- **Files to read**: `src/care_game/evaluation/evaluate.py`, PRD Section 14
- **Files to edit**: `src/care_game/evaluation/metrics.py` (new) or `src/care_game/evaluation/evaluate.py`, `tests/test_metrics.py` (new)
- **Tasks**:
  1. Implement metric accumulators with explicit units and denominators:
     - `voluntary_falls_per_1000`, `accidental_falls_per_1000`
     - `meals_per_100`
     - `high_hunger_fraction`, `high_boredom_fraction`, `overfull_fraction`
     - `recovery_ticks_per_meal`, `safe_descents_per_1000`, `energy_depletion_fraction`, `interventions_per_meal`
     - `initial_platform_setup_rate`, `completed_feed_cycles`
     - Normalized legal-action entropy, top action probability, repeated-ineffective-action counter (log only, never override).
  2. Write synthetic trajectory unit tests checking exact denominators and edge cases (0 meals, 0 falls).
- **Verification**:
  ```bash
  uv run pytest tests/test_metrics.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Pure deterministic metric computation + tests; fits comfortably in one session.

---

## Day 3 — Stage 2 Diagnostic: Fresh Child vs Fixed Parent

- **Goal**: Add isolated child-only training mode (`--freeze-parent` / fixed scripted parent) and verify child learns against `WaitingParentPolicy` / `CaregivingParentPolicy`.
- **PRD Sections**: 13 (Stage 2), 17 (Behavioral acceptance)
- **Files to read**: `src/care_game/training/train.py`, `src/care_game/evaluation/baselines.py`
- **Files to edit**: `src/care_game/training/train.py`, `tests/test_isolated_learning.py` (new)
- **Tasks**:
  1. Support freezing either role (`freeze_child`, `freeze_parent`) or substituting a fixed scripted partner during Stage 2 isolated training in `train.py`.
  2. Add short isolated child smoke test verifying parent weights stay frozen and child can execute updates cleanly.
  3. Run local terminal experiments (outside AI turn quota): fresh child vs `WaitingParentPolicy` and vs `CaregivingParentPolicy` across 3–5 seeds (`--config configs/default.yaml` with shorter diagnostic budget, e.g., 100k–250k rounds) and save CSV/JSON curves in `reports/`.
- **Verification**:
  ```bash
  uv run pytest tests/test_isolated_learning.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Add freeze flags + smoke test in-session; run multi-seed training locally afterward.

---

## Day 4 — Stage 2 Diagnostic: Fresh Parent vs Fixed Competent Child

- **Goal**: Run the reverse Stage 2 diagnostic (fresh parent vs fixed `SelfFeedingChildPolicy`) and summarize Stage 2 learning curves & failure seeds.
- **PRD Sections**: 13 (Stage 2), 17 (Behavioral acceptance), 19
- **Files to read**: `src/care_game/evaluation/baselines.py`, `reports/` outputs from Day 3
- **Files to edit**: `reports/stage2_isolated_diagnostics.md` (new), `tests/test_isolated_learning.py`
- **Tasks**:
  1. Add isolated parent smoke test verifying child weights/policy remain fixed while parent updates.
  2. Run local terminal experiments: fresh parent vs `SelfFeedingChildPolicy` across 3–5 seeds.
  3. Inspect logs/metrics and write `reports/stage2_isolated_diagnostics.md` documenting verified learning configurations, reward curves, behavioral metrics, and any failure seeds honestly.
- **Verification**:
  ```bash
  uv run pytest tests/test_isolated_learning.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Report generation only needs summary numbers from your local run logs.

---

## Day 5 — Stage 3 Joint Random Initialization (`debug_full`) Baseline

- **Goal**: Execute Stage 3 joint random-initialization experiments with `configs/debug_full.yaml` and produce the Stage 3 diagnostic report.
- **PRD Sections**: 13 (Stage 3), 17 (Behavioral acceptance), 19
- **Files to read**: `configs/debug_full.yaml`, `src/care_game/training/train.py`
- **Files to edit**: `configs/curriculum_stage3.yaml` (optional explicit curriculum preset if needed), `reports/stage3_debug_full.md` (new)
- **Tasks**:
  1. Verify `debug_full.yaml` end-to-end joint run (both actors randomly initialized, simultaneous IPPO).
  2. Run 3–5 seeds locally in terminal (start with 250k–1M rounds per seed depending on throughput; evaluate every 25 updates on held-out seeds).
  3. If platform-distance-3 exploration stalls on random init, test an explicit recorded curriculum (`1 -> 2 -> 3`, evaluated on final fixed `platform_start_distance=3`) as an explicit config rather than hidden adaptive rewards.
  4. Write `reports/stage3_debug_full.md` summarizing sampled vs greedy evaluation, behavioral metrics, and failure-mode analysis.
- **Verification**:
  ```bash
  uv run pytest
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Use AI session solely to inspect local run outputs and draft/review `reports/stage3_debug_full.md`.
