# Sprint 6 — Partial Observation, Alternating Ablations & Challengers

**PRD Milestone 6 (Research Extension)** | **Duration**: 5 days | **Target packages**: `rl/ppo.py`, `training/train.py`, `evaluation/challenger.py`, `configs/`, `reports/`

---

## Day 1 — `main_partial` Multi-Seed Joint Training Runs

- **Goal**: Run the primary partial-observation configuration (`configs/main_partial.yaml`) across `>= 5` independent seeds and validate partial-observation behavior.
- **PRD Sections**: 9, 13 (Stages 3–4), 17 (Behavioral acceptance)
- **Files to read**: `configs/main_partial.yaml`, `src/care_game/observations.py`, `reports/stage3_debug_full.md`
- **Files to edit**: `reports/stage4_main_partial_summary.md` (new, draft/metrics template)
- **Tasks**:
  1. Verify `configs/main_partial.yaml` smoke run with `eval_every_updates=25` and documented partial-observation caveats (previous scalar reward feedback).
  2. Launch 5 independent seeds (`--seed 0..4`) locally in terminal (starting at the PRD-suggested 1M rounds budget, using whichever device won Sprint 5 benchmarking).
  3. Verify all 5 runs record held-out evaluations (`10` worlds x `2,000` rounds, discarding `200` warmup) cleanly in SQLite WAL telemetry.
- **Verification**:
  ```bash
  uv run pytest tests/test_config.py tests/test_observations.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Keep AI session short — validate config/command, then run the 5 seeds locally in terminal.

---

## Day 2 — Alternating IPPO Ablation (`update_mode: alternating`)

- **Goal**: Implement and test `alternating` IPPO updates (`5` PPO updates per active actor) without consuming stale frozen-role buffers.
- **PRD Sections**: 11, 13 (Stage 3), 19
- **Files to read**: `src/care_game/training/train.py`, `src/care_game/config.py`, `src/care_game/rl/buffer.py`
- **Files to edit**: `src/care_game/training/train.py`, `configs/alternating_ablation.yaml` (new), `tests/test_alternating_ippo.py` (new)
- **Tasks**:
  1. Implement `UpdateMode.ALTERNATING` in `train.py`:
     - Active actor collects fresh on-policy rollouts and performs `alternating_updates_per_actor` (`5`) updates while partner acts with frozen weights.
     - On role switch, discard/never reuse any stale buffer from when the newly active role was frozen.
  2. Add unit test verifying partner parameters stay invariant during active-role windows and stale buffers are never consumed on role switch.
  3. Run local alternating ablation seeds (`configs/alternating_ablation.yaml`) in terminal for comparison against simultaneous baseline.
- **Verification**:
  ```bash
  uv run pytest tests/test_alternating_ippo.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Complete `UpdateMode.ALTERNATING` + `tests/test_alternating_ippo.py` in-session; execute multi-seed runs locally afterward.

---

## Day 3 — Unilateral Challenger Best-Response Harness (`evaluation/challenger.py`)

- **Goal**: Implement `run_unilateral_challenger` to freeze one trained actor and train a fresh challenger against it with confidence intervals.
- **PRD Sections**: 13 (Stage 4), 18, 19
- **Files to read**: `src/care_game/evaluation/challenger.py`, `src/care_game/training/train.py`, `src/care_game/evaluation/evaluate.py`
- **Files to edit**: `src/care_game/evaluation/challenger.py`, `tests/test_challenger.py` (new)
- **Tasks**:
  1. Implement `run_unilateral_challenger` (plus optional CLI `__main__` guard):
     - Load paired checkpoint, freeze the target partner policy (`model.eval()`), initialize a fresh challenger model/optimizer, train for `budget_rounds` across `seeds`, and evaluate baseline vs challenger returns on held-out seeds with mean and confidence intervals.
     - Explicitly label outcomes (e.g., `stable under tested deviations` only when gain is negligible within budget; never claim `guaranteed Nash`).
  2. Write `tests/test_challenger.py` verifying the frozen partner's weights do not change and `ChallengerResult` reports exact seed counts and budget.
- **Verification**:
  ```bash
  uv run pytest tests/test_challenger.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Complete `challenger.py` + smoke unit test; run heavy challenger budgets locally outside AI turns.

---

## Day 4 — Cross-Play, Sampled vs Greedy & Challenger Sweeps

- **Goal**: Add cross-play evaluation helper and run held-out sampled/greedy/challenger comparisons across `debug_full`, `main_partial`, and `alternating`.
- **PRD Sections**: 13 (Stage 4), 14, 17 (Behavioral acceptance)
- **Files to read**: `src/care_game/evaluation/evaluate.py`, `src/care_game/evaluation/challenger.py`
- **Files to edit**: `src/care_game/evaluation/cross_play.py` (new, small matrix evaluator) or `src/care_game/evaluation/evaluate.py`, `tests/test_cross_play.py` (new)
- **Tasks**:
  1. Implement a small cross-play evaluator pairing child checkpoint `i` with parent checkpoint `j` across seed/ablation pairs using `evaluate_policies`.
  2. Add unit test checking matrix symmetry/dimensions and sampled vs greedy separation.
  3. Run local terminal evaluation scripts over saved Sprint 3 & Sprint 6 checkpoints to gather final tables and confidence intervals.
- **Verification**:
  ```bash
  uv run pytest tests/test_cross_play.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Keep cross-play helper minimal (<120 lines) reusing `evaluate_policies`.

---

## Day 5 — Final Multi-Seed Diagnostic & Research Synthesis Report

- **Goal**: Compile final Stage 4 multi-seed results, failure analyses, challenger deviations, and release-acceptance assessment in `reports/`.
- **PRD Sections**: 8, 13, 17, 19, 20
- **Files to read**: `reports/stage1_calibration.md`, `reports/stage2_isolated_diagnostics.md`, `reports/stage3_debug_full.md`, `reports/apple_silicon_benchmark.md`, Sprint 6 local metrics
- **Files to edit**: `reports/stage4_final_report.md` (new)
- **Tasks**:
  1. Report all seeds (successes and failures alike) for `debug_full`, `main_partial`, and `alternating` runs with sampled primary and greedy secondary metrics.
  2. Document unilateral challenger gains, challenger budgets/seeds, confidence intervals, and cross-play observations using PRD terminology (`stable under tested deviations`, never `guaranteed Nash`).
  3. Note future-extension status for `shared_reward_benchmark` (off by default, separate research mode).
  4. Run full project check suite (`pytest`, `ruff`, `mypy`) to confirm final green repository state.
- **Verification**:
  ```bash
  uv run pytest
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Final synthesis and full-repo verification pass.
