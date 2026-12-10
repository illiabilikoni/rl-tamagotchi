# Sprint 1 — Simulator, Observation Contracts & Stage 1 Calibration

**PRD Milestone 1 (Rules)** | **Duration**: 5 days | **Target packages**: `world.py`, `observations.py`, `env_aec.py`, `evaluation/baselines.py`, `evaluation/calibrate.py`

---

## Day 1 — Python 3.15+ Environment Check & Action Legality Masks

- **Goal**: Confirm the Python `>=3.15` environment on this machine and implement `CareWorld` legal action masks and phase/action validation.
- **PRD Sections**: 3, 4 (invariants 4–6), 5, 6
- **Files to read**: `src/care_game/config.py`, `src/care_game/world.py`
- **Files to edit**: `src/care_game/world.py`, `tests/test_world_masks.py` (new)
- **Tasks**:
  1. Confirm `uv run python --version` reports `3.15.x` and `torch` / `pettingzoo` import cleanly.
  2. Implement `CareWorld.child_legal_mask()`:
     - `PLAY_TOY`: `not on_chair`
     - `MOVE_PLATFORM`: `not on_chair and injury_remaining == 0 and platform_distance > 0`
     - `CLIMB_CHAIR`: `not on_chair and injury_remaining == 0 and platform_distance == 0`
     - `EAT`: `on_chair and food_portions > 0`
     - `CRY`: always `True`
     - `LEAVE_CHAIR`: `on_chair`
  3. Implement `CareWorld.parent_legal_mask()`:
     - `WAIT`: always `True`
     - `CALM`: `parent_energy >= calm_cost`
     - `STEADY_CHAIR`: `on_chair and parent_energy >= steady_cost`
     - `HELP_DOWN`: `on_chair and parent_energy >= help_down_cost`
  4. Add explicit phase & action-ID/legality guards (fail loudly on invalid ID, illegal action, or wrong `RoundPhase`).
  5. Write unit tests covering every precondition, injury blocking, energy thresholds, and guaranteed non-empty masks.
- **Verification**:
  ```bash
  uv run pytest tests/test_world_masks.py tests/test_config.py tests/test_smoke_skeleton.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Finish `child_legal_mask` + its tests first; `parent_legal_mask` can be completed in 15 lines if needed.

---

## Day 2 — 13-Step Round Transition Order, Hysteresis, Timers & Rewards

- **Goal**: Implement `CareWorld.step_child` (steps 1–4) and `CareWorld.step_parent` (steps 5–13) with exact PRD transition ordering.
- **PRD Sections**: 5, 6, 7, 8
- **Files to read**: `src/care_game/world.py`, PRD Section 7 & 8
- **Files to edit**: `src/care_game/world.py`, `tests/test_world_transitions.py` (new)
- **Tasks**:
  1. Implement `step_child`:
     - Record round-start active timers and refresh `need_cry_active` hysteresis (`>= 0.85` activates, `<= 0.65` deactivates).
     - Apply child action (`play_toy`, `move_platform`, `climb_chair`, `eat` before passive growth, `cry`, or `leave_chair` immediate fall with `injury=5`, `fall_cry=4`, `fall_occurred=True`).
     - Refresh hysteresis and compute pre-parent `crying_intensity` (`1.0` if any source active, `* calm_multiplier` if calm active).
     - Switch phase to `AWAITING_PARENT`.
  2. Implement `step_parent`:
     - Apply parent action and immediate energy cost (`wait` recovers energy up to `1.0`; `calm` sets/refreshes calm timer; `steady_chair` sets `round_steady_active`; `help_down` sets `on_chair=False`).
     - Recompute `crying_intensity` after any new calming.
     - Apply passive hunger/boredom growth (`+ crying_extra * intensity`) and digestion (`s -= digestion`), clamping `[0, 1]`.
     - If still `on_chair`, sample one accidental fall (`steadied_fall_probability` if steadied else `fall_probability`).
     - Advance `refill_phase` (wrap adds 1 portion up to `food_capacity`).
     - Advance timers (created/refreshed this round keep full count; pre-existing decrement by 1 unless refreshed).
     - Refresh next-round hysteresis/crying, increment `round_index`, compute `r_child` and `r_parent`, return `RoundOutcome`.
  3. Write unit tests verifying: meal+`help_down` retains benefit, injury blocks exactly next 5 child decisions, calm covers current + next 2 rounds, hysteresis boundaries, `help_down` prevents accidental fall check, and `leave_chair` skips accidental fall check.
- **Verification**:
  ```bash
  uv run pytest tests/test_world_transitions.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Keep `step_child` + `step_parent` deterministic tests first; move stochastic fall-rate statistical tests to Day 3.

---

## Day 3 — World Serialization, Fall-Rate Statistics & 100k-Round Property Tests

- **Goal**: Implement `CareWorld.state_dict` / `load_state_dict`, statistical fall calibration tests, and Hypothesis/random-action fuzzing.
- **PRD Sections**: 5, 15, 17 (Simulator)
- **Files to read**: `src/care_game/world.py`
- **Files to edit**: `src/care_game/world.py`, `tests/test_world_properties.py` (new)
- **Tasks**:
  1. Implement `state_dict` and `load_state_dict` (including `self.rng.bit_generator.state` and all transient round flags).
  2. Add seed-reproducibility test: same seed + same action sequence produces bitwise identical trajectory; mid-round and round-boundary save/restore matches uninterrupted trajectory.
  3. Add seeded statistical test verifying unprotected fall rate (`~0.10`) vs steadied fall rate (`~0.005`) within binomial confidence tolerance.
  4. Add Hypothesis / random-legal-action property test for `>= 100,000` rounds verifying: all quantities stay within bounds, `>= 1` legal action every turn, no illegal state, bounded memory.
- **Verification**:
  ```bash
  uv run pytest tests/test_world_properties.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Serialization + seed reproducibility first; 100k-round fuzz test is <40 lines.

---

## Day 4 — Observation Schemas, Builders & Leakage Tests

- **Goal**: Implement `build_child_observation` and `build_parent_observation` (`debug_full` and `main_partial`) with strict isolation tests.
- **PRD Sections**: 4 (invariant 3), 9, 17 (isolation & mask leakage)
- **Files to read**: `src/care_game/observations.py`, `src/care_game/world.py`
- **Files to edit**: `src/care_game/observations.py`, `tests/test_observations.py` (new)
- **Tasks**:
  1. Implement `build_child_observation(state, world_config)` returning normalized `float32` array matching `CHILD_FEATURE_NAMES` (all values in `[0, 1]`).
  2. Implement `build_parent_observation(state, world_config, preset)` for both `MAIN_PARTIAL` and `DEBUG_FULL`, including one-hot encoding of the current round's `last_child_action`.
  3. Write isolation tests:
     - Changing parent energy, parent previous action, or calm timer produces identical child observations.
     - Under `MAIN_PARTIAL`, changing `hunger`, `boredom`, `fullness`, `need_cry_active`, `fall_cry_remaining`, or `calm_remaining` (while holding `crying_intensity` and `injury_remaining > 0` indicator constant) produces identical parent observations and identical parent legal masks.
- **Verification**:
  ```bash
  uv run pytest tests/test_observations.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Builders + child isolation test; partial-parent invariance test is small and fast.

---

## Day 5 — PettingZoo AEC Adapter & Stage 1 Calibration Fixtures + Report

- **Goal**: Complete `CareGameAECEnv`, pass PettingZoo `api_test` and `seed_test`, and run Stage 1 scripted calibration.
- **PRD Sections**: 3, 8, 13 (Stage 1), 17, 18
- **Files to read**: `src/care_game/env_aec.py`, `src/care_game/evaluation/baselines.py`, `src/care_game/evaluation/calibrate.py`
- **Files to edit**: `src/care_game/env_aec.py`, `src/care_game/evaluation/baselines.py`, `src/care_game/evaluation/calibrate.py`, `tests/test_env_aec.py` (new), `tests/test_calibration.py` (new), `reports/stage1_calibration.md` (new)
- **Tasks**:
  1. Implement `CareGameAECEnv` (`reset`, `observe`, `step`, `render`) following PettingZoo AEC semantics (`rewards`, `_cumulative_rewards`, `terminations`, `truncations`, `infos`, `agent_selection`), verifying reward timing matches `CareWorld`.
  2. Add `pettingzoo.test.api_test` and `pettingzoo.test.seed_test` plus reward-timing tests in `tests/test_env_aec.py`.
  3. Implement scripted test-only fixtures (`RandomLegalPolicy`, `SelfFeedingChildPolicy`, `WaitingParentPolicy`, `CaregivingParentPolicy`, plus overconsumption/persistent-hunger/unnecessary-assistance fixtures) in `baselines.py`.
  4. Implement `run_calibration` in `calibrate.py` comparing all required trajectories and verifying `safe feeding > feeding with falls > persistent severe hunger`.
  5. Run `uv run python -m care_game.evaluation.calibrate --config configs/default.yaml` and record results in `reports/stage1_calibration.md`.
- **Verification**:
  ```bash
  uv run pytest
  uv run python -m care_game.evaluation.calibrate --config configs/default.yaml
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: If short on quota, finish `CareGameAECEnv` + PettingZoo tests first; split `calibrate.py` + report into a brief follow-up session before starting Sprint 2.
