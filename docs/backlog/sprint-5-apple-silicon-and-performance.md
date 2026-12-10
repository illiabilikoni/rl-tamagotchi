# Sprint 5 — Apple Silicon MPS, Profiling & Memory Bounds

**PRD Milestone 5 (Optimization)** | **Duration**: 4 days | **Target packages**: `models/`, `vector_world.py`, `training/`, `evaluation/benchmark.py` (new), `reports/`

---

## Day 1 — Apple Silicon MPS Capability & Correctness Suite

- **Goal**: Verify `--device mps` forward, backward, masking, NaN-freedom, and PPO update correctness against CPU reference.
- **PRD Sections**: 12, 17 (Model/PPO)
- **Files to read**: `src/care_game/models/attention.py`, `src/care_game/models/actor_critic.py`, `src/care_game/rl/ppo.py`, `src/care_game/training/train.py`
- **Files to edit**: `src/care_game/training/train.py`, `tests/test_mps_capability.py` (new)
- **Tasks**:
  1. Add explicit device validation in `train.py` / `evaluate.py` (`torch.backends.mps.is_available()` check with actionable diagnostic error if unavailable or if an unsupported op occurs — never silently claim CPU fallback as MPS execution).
  2. Write `tests/test_mps_capability.py` (skip cleanly only if `not torch.backends.mps.is_available()`):
     - Compare `CausalSelfAttentionBlock` & `TransformerActorCritic` forward logits/values and inspection attention weights between CPU and MPS within float32 tolerance.
     - Verify backward gradients, masked log-probs, and 1-update `smoke.yaml` PPO run on `--device mps` without NaNs.
- **Verification**:
  ```bash
  uv run pytest tests/test_mps_capability.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Keep this day strictly focused on MPS correctness & diagnostics before any performance tuning.

---

## Day 2 — Simulator & Window Assembly Profiling

- **Goal**: Profile `BatchedCareWorlds` and `SequentialRolloutCollector` on CPU/MPS and eliminate unnecessary allocation/copy bottlenecks.
- **PRD Sections**: 12, 19
- **Files to read**: `src/care_game/vector_world.py`, `src/care_game/rl/collector.py`, `src/care_game/observations.py`
- **Files to edit**: `src/care_game/vector_world.py`, `src/care_game/rl/collector.py` (targeted optimizations only)
- **Tasks**:
  1. Profile 500 rounds (`worlds=32`) with `cProfile` to separate Python simulator time, NumPy observation packing, window tensor assembly, model forward, and PPO backward.
  2. Optimize top hot paths (e.g., pre-allocated NumPy observation/mask buffers, pre-allocated sliding window tensors instead of per-step `torch.stack` allocations).
  3. Re-run the full unit test suite (including determinism and collector boundary tests) to ensure zero semantic regressions.
- **Verification**:
  ```bash
  uv run pytest
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Measure first, optimize at most 1–2 clear hotspots, and verify all existing tests stay green.

---

## Day 3 — Synchronized CPU vs MPS Benchmark & Memory/Retention Verification

- **Goal**: Build a reproducible benchmark script comparing CPU vs MPS throughput and verify `<= 8 GB` memory and bounded history/DB growth.
- **PRD Sections**: 4 (invariant 10), 12, 19
- **Files to read**: `configs/default.yaml`, `src/care_game/training/train.py`, `src/care_game/training/telemetry.py`
- **Files to edit**: `src/care_game/evaluation/benchmark.py` (new), `tests/test_memory_bounds.py` (new)
- **Tasks**:
  1. Implement `python -m care_game.evaluation.benchmark --config configs/default.yaml` measuring (with `torch.mps.synchronize()` on MPS):
     - Wall-clock `rounds/s` and `agent_decisions/s` (`2 * rounds/s`)
     - Rollout collection time vs PPO update time
     - Peak RSS memory (`resource.getrusage` / `psutil`-free stdlib `resource`)
     - Return vs environment interactions parity check on identical seeds.
  2. Add `tests/test_memory_bounds.py` checking rollout buffer clearing, sliding window fixed `K=32` shape, no retained autograd graphs, and bounded SQLite growth over repeated updates.
  3. Execute the benchmark locally in terminal across `worlds=32` (and optional batch sweep) on CPU and MPS.
- **Verification**:
  ```bash
  uv run pytest tests/test_memory_bounds.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Write benchmark script + memory-bound test in-session; run multi-minute benchmark sweeps outside AI turns.

---

## Day 4 — Apple Silicon Benchmark Report

- **Goal**: Record measured CPU vs MPS benchmark numbers, Python 3.15 / macOS / PyTorch versions, and device guidance.
- **PRD Sections**: 12, 19, 20
- **Files to read**: Local benchmark JSON/stdout output from Day 3
- **Files to edit**: `reports/apple_silicon_benchmark.md` (new), `README.md` (optional short benchmark summary link)
- **Tasks**:
  1. Document exact environment versions (`Python 3.15.x`, `macOS`, `torch`, hardware).
  2. Tabulate CPU vs MPS wall-clock `rounds/s`, `decisions/s`, update ms/epoch, peak RSS memory (confirming vs `<= 8 GB` goal), and which device is recommended for `worlds=32, K=32, d_model=64`.
  3. Record any MPS-specific caveats or unsupported-op diagnostics observed.
- **Verification**:
  ```bash
  uv run pytest
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Pure documentation/analysis session using Day 3 outputs.
