# Sprint 2 — Causal Transformer Actor-Critics & Independent PPO Core

**PRD Milestone 2 (Learning Core)** | **Duration**: 6 days | **Target packages**: `models/`, `vector_world.py`, `rl/`, `training/train.py`

---

## Day 1 — `CausalSelfAttentionBlock` (Fast Path, Inspection Path & NaN-Safe Masks)

- **Goal**: Implement `CausalSelfAttentionBlock` with matching training/inspection outputs and NaN-free handling of left-padded short histories.
- **PRD Sections**: 10, 17 (Model/PPO)
- **Files to read**: `src/care_game/models/attention.py`, PRD Section 10
- **Files to edit**: `src/care_game/models/attention.py`, `tests/test_attention.py` (new)
- **Tasks**:
  1. Implement pre-LN residual block around `nn.MultiheadAttention(batch_first=True)` with `d_model=64`, `n_heads=4`, `ffn_width=256`, `dropout=0.0`.
  2. Support `return_attn_weights=False` (`need_weights=False`) and `return_attn_weights=True` (`need_weights=True`, `average_attn_weights=False`, returning `[B, H, T, T]`).
  3. Handle combined causal + left-padding masks without all-masked query rows producing NaNs (e.g., valid-sentinel or masked-row safe handling).
  4. Write tests verifying:
     - `return_attn_weights=False` and `True` match output tensors within `1e-6`.
     - Zero NaNs for 1-token histories, partial windows, and full `K=32` windows.
     - Causality: modifying future positions `> t` does not alter outputs at `<= t`.
- **Verification**:
  ```bash
  uv run pytest tests/test_attention.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Complete `forward` + NaN/causality test; inspection equivalence test takes <20 lines.

---

## Day 2 — `TransformerActorCritic` Token Assembly & Readout

- **Goal**: Implement `TransformerActorCritic` forward pass, left-padded window assembly, and masked action distribution helpers.
- **PRD Sections**: 10, 17 (Model/PPO)
- **Files to read**: `src/care_game/models/actor_critic.py`, `src/care_game/models/attention.py`
- **Files to edit**: `src/care_game/models/actor_critic.py`, `tests/test_actor_critic.py` (new)
- **Tasks**:
  1. Implement token embedding sum: `obs_proj(obs_seq) + prev_action_emb(prev_action_seq) + prev_reward_proj(prev_reward_seq) + pos_emb(rel_positions)` using right-aligned valid tokens in left-padded `K=32` windows.
  2. Verify previous action/reward inputs exclude the action/reward currently being predicted (`START` token at step 0).
  3. Read out final valid token through `final_ln` -> `policy_head` (`[B, A]`) and `value_head` (`[B]`).
  4. Implement `mask_logits` (`-1e9` or `-inf` on illegal actions) and distribution helpers (`sample_actions`, `evaluate_actions`).
  5. Write tests for: left-padding invariance, independent layer weights across blocks, near-uniform initial legal-action probabilities, and zero parameter/gradient sharing between separate child & parent instances.
- **Verification**:
  ```bash
  uv run pytest tests/test_actor_critic.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Core `forward` + padding-invariance test first; distribution helper can be tested inline.

---

## Day 3 — `BatchedCareWorlds` & `ActorRolloutBuffer`

- **Goal**: Implement vectorized world stepping/observations and per-actor rollout window storage.
- **PRD Sections**: 11, 12
- **Files to read**: `src/care_game/vector_world.py`, `src/care_game/rl/buffer.py`, `src/care_game/observations.py`
- **Files to edit**: `src/care_game/vector_world.py`, `src/care_game/rl/buffer.py`, `tests/test_vector_and_buffer.py` (new)
- **Tasks**:
  1. Implement `child_observations_and_masks`, `parent_observations_and_masks`, `step_child_batch`, and `step_parent_batch` in `BatchedCareWorlds`.
  2. Implement `ActorRolloutBuffer.add_step` plus tensor stacking/flattening helpers (`as_tensors()`, minibatch sampler shuffling whole windows, never shuffling tokens inside a history).
  3. Add unit tests verifying batched world outputs match single-world loops and `ActorRolloutBuffer` shapes, policy versions, and whole-window shuffling invariants.
- **Verification**:
  ```bash
  uv run pytest tests/test_vector_and_buffer.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Complete `BatchedCareWorlds` first if needed; `ActorRolloutBuffer` is self-contained.

---

## Day 4 — Continuing-Task GAE (`rl/gae.py`)

- **Goal**: Implement `compute_gae` with exact continuing-task bootstrapping at buffer end and external resets.
- **PRD Sections**: 11, 17 (Model/PPO)
- **Files to read**: `src/care_game/rl/gae.py`, PRD Section 11
- **Files to edit**: `src/care_game/rl/gae.py`, `tests/test_gae.py` (new)
- **Tasks**:
  1. Implement backward GAE loop over `[T, N]` tensors:
     - When `reset[t]` is `True`, bootstrap from the final pre-reset value (`bootstrap_values` / pre-reset estimate) and do NOT propagate future advantage across the reset boundary.
     - At `t = T - 1` (buffer end), bootstrap from `bootstrap_values` (continuing task, never zero terminal).
  2. Return detached `advantages` and `returns = advantages + values`.
  3. Write hand-calculated numeric tests covering: standard continuing rollout, mid-rollout external reset boundary, and `gae_lambda` = `0.0` / `0.95` / `1.0`.
- **Verification**:
  ```bash
  uv run pytest tests/test_gae.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Small single-file day; easily fits well inside one session.

---

## Day 5 — `SequentialRolloutCollector` & Parent Boundary Tests

- **Goal**: Implement the sequential collector handling child-then-parent ordering, left-padded sliding histories (`K=32`), and the parent rollout boundary.
- **PRD Sections**: 10, 11, 17 (Model/PPO)
- **Files to read**: `src/care_game/rl/collector.py`, `src/care_game/rl/buffer.py`, `src/care_game/vector_world.py`
- **Files to edit**: `src/care_game/rl/collector.py`, `tests/test_collector.py` (new)
- **Tasks**:
  1. Maintain per-actor per-world sliding histories (`K=32`, left-padded, reset cleanly on external resets) ensuring `pos_emb` indices match between collection and PPO update.
  2. Implement `collect_rollout`:
     - Handle initial or retained `BOUNDARY_CHILD_COLLECTED` state so the boundary child action is never sampled or executed twice.
     - Collect `rollout_rounds` complete transitions for both actors (`torch.no_grad()`, dropout disabled).
     - Collect the boundary child action for round `T+1` needed to construct parent's next observation/history and bootstrap value `V_parent(s_{T+1})`, retaining that partial round in `CollectorPhase.BOUNDARY_CHILD_COLLECTED`.
  3. Implement `state_dict` / `load_state_dict` for histories and boundary buffer.
  4. Write boundary tests proving: calling `collect_rollout` twice across `T` rounds executes exactly `2 * T + 1` child steps (or `2 * T` completed rounds + 1 buffered step), zero duplicate/omitted child actions, and exact observation/reward alignment.
- **Verification**:
  ```bash
  uv run pytest tests/test_collector.py
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Prioritize exact boundary logic + boundary test; `state_dict` can match fields directly.

---

## Day 6 — Independent PPO Update & Finite CPU Smoke Run

- **Goal**: Implement `ppo_update_actor` and a minimal working `train()` loop, verified with fixed-tensor PPO math tests and `configs/smoke.yaml`.
- **PRD Sections**: 11, 17 (Model/PPO), 18
- **Files to read**: `src/care_game/rl/ppo.py`, `src/care_game/training/train.py`
- **Files to edit**: `src/care_game/rl/ppo.py`, `src/care_game/training/train.py`, `tests/test_ppo.py` (new)
- **Tasks**:
  1. Implement `ppo_update_actor`:
     - Pre-update check verifying old vs recomputed `log_probs` agree within `1e-5`.
     - Per-actor advantage normalization (when enabled).
     - Whole-window minibatch loop (`epochs`), clipped surrogate loss, `0.5 * value_loss`, `- entropy_coeff * entropy`, gradient norm clipping (`0.5`), target-KL (`0.02`) epoch early stopping.
  2. Implement minimal `train(config, device="cpu")` in `training/train.py` instantiating separate child/parent models, Adam optimizers (`lr=3e-4, eps=1e-5`), collector, GAE, and simultaneous updates.
  3. Write `tests/test_ppo.py`:
     - Fixed-tensor PPO loss test checked against independent manual computation.
     - Old/recomputed log-prob agreement test with legal masks and shifted windows.
     - Role isolation test verifying updating child leaves parent parameters untouched (and vice versa).
  4. Run `uv run python -m care_game.training.train --config configs/smoke.yaml --device cpu`.
- **Verification**:
  ```bash
  uv run pytest
  uv run python -m care_game.training.train --config configs/smoke.yaml --device cpu
  uv run ruff check src tests && uv run mypy src
  ```
- **Quota Fallback Boundary**: Finish `ppo_update_actor` + `tests/test_ppo.py` first; wire `train.py` if time remains, or run the smoke CLI at the start of Sprint 3 Day 1.
