# PRD — Two-Actor Transformer RL Care Game

Version: 1.0 | Date: 2026-12-10 | Status: implementation-ready MVP specification

## 1. Mission

Build a local Python application in which two separately parameterized causal transformer actor–critics learn through independent reinforcement learning. A child must manage hunger, boredom, and overconsumption by obtaining food itself. A parent conserves energy while reducing the child's penalties through calming, chair stabilization, and safe descent. No demonstrations, action-label supervision, or scripted successful routines enter training.

The application is a synthetic incentive experiment, not a psychological model. Successful training and Nash convergence are not guaranteed. Guarantee recoverable simulator mechanics, correct learning infrastructure, and transparent evaluation—not a particular learned behavior.

### Priority language
- MUST: release requirement.
- SHOULD: implement unless a documented trade-off prevents it.
- MAY: optional extension, off by default.

## 2. Scope and architectural decisions

### MVP
- Two independent PyTorch transformer actor–critics with QKV self-attention.
- Independent PPO with project-owned sequential collector and auditable loss implementation.
- NumPy simulator plus PettingZoo AEC adapter.
- Batched worlds; child decisions followed by parent decisions each round.
- Persistent demonstration world and finite training rollouts.
- Streamlit/Plotly UI, SQLite telemetry, atomic paired checkpoints.
- CPU correctness first; benchmark Apple MPS on the user's 24 GB Apple-silicon Mac.
- Full-state debugging and partial-observation presets.

### Non-goals
Pixel input, locomotion, 3D physics, LLMs, speech, distributed training, automatic skill discovery, exact general-sum equilibrium solver, guaranteed neural PPO convergence, and prisoner’s-dilemma mechanics.

A future dilemma mode MUST be separately specified and validated; assistance and effort conflict alone do not establish a prisoner's dilemma.

## 3. Stack and dependency policy

Use actively maintained stable packages, not nightly/main releases merely for novelty:

| Layer | Selection |
|---|---|
| Runtime/package management | Python 3.12 initially; uv; pyproject.toml and committed uv.lock |
| Models/optimization | Stable PyTorch supporting selected macOS/CPU/MPS environment |
| Environment | NumPy, dataclasses; Gymnasium spaces; PettingZoo AEC adapter |
| Training | Explicit PyTorch IPPO; TorchRL tutorial as algorithm/reference implementation |
| Configuration | Pydantic v2 typed models; YAML presets |
| UI | Streamlit; Plotly; simple schematic rendering without a game engine |
| Storage | Standard-library sqlite3 in WAL mode; .pt paired checkpoints |
| Testing | pytest; PettingZoo API/seed tests; optional Hypothesis property tests |
| Quality | Ruff; type checking; structured standard-library logging |

Do not invent a latest-version compatibility matrix. The implementation agent MUST resolve stable versions, run installation/forward/backward/UI smoke tests on the target machine, record versions, and lock the tested environment. TorchRL MAY be a dev-only dependency for cross-checks; do not make generic collector integration a release blocker.

No CUDA requirement, Ray, RLlib, VMAS, FlashAttention dependency, external tracking service, or torch.compile requirement in MVP. These are not necessary for this abstract game.

## 4. Product invariants

1. Child and parent have separate weights, optimizers, histories, action spaces, rewards, and buffers.
2. No gradients pass through the other actor or through simulator transitions.
3. Child observations contain no parent identity, action, energy, reward, or model state.
4. Food is acquired only through child `eat`; parent has no feeding action.
5. Every world has finite recovery, renewable food, and a legal action for each actor.
6. Action masks encode physical possibility, not whether an action is strategically sensible.
7. Rewards never give bonuses for prescribed action names or completed routines.
8. Changing world rules/rewards creates a new experiment configuration/version.
9. Human demo interventions never enter on-policy training buffers.
10. Training history has bounded memory; no indefinitely growing autograd graphs or log tables without retention controls.

## 5. State and starting configuration

All quantities are game abstractions. Proposed defaults MUST be calibrated and versioned, not advertised as optimal.

| State | Range | Initial |
|---|---|---:|
| hunger h | [0,1] | 0.30 |
| boredom b | [0,1] | 0.30 |
| stomach fullness s | [0,1] | 0.10 |
| parent energy e | [0,1] | 1.00 |
| platform distance | integer 0..3 | 3 |
| on_chair | bool | false |
| injury_remaining | integer 0..5 | 0 |
| food_portions | integer 0..2 | 2 |
| refill_phase | integer 0..14 | 0 |
| need_cry_active | bool | false |
| fall_cry_remaining | integer 0..4 | 0 |
| calm_remaining | integer 0..2 | 0 |
| crying_intensity | [0,1] | 0 |
| round_index | nonnegative int | 0 |

A separate distress scalar is OMITTED to avoid duplicating needs and crying dynamics in the first version. Any later addition requires a new schema/config version.

```yaml
world:
  platform_start_distance: 3
  hunger_growth: 0.02
  boredom_growth: 0.02
  digestion: 0.03
  play_boredom_reduction: 0.25
  meal_hunger_reduction: 0.60
  meal_boredom_reduction: 0.10
  meal_fullness_increase: 0.35
  food_capacity: 2
  food_refill_interval: 15
  fall_probability: 0.10
  steadied_fall_probability: 0.005
  injury_ticks: 5
  fall_cry_ticks: 4
  crying_start_threshold: 0.85
  crying_stop_threshold: 0.65
  crying_extra_hunger: 0.005
  crying_extra_boredom: 0.005
  calm_ticks: 2
  calm_multiplier: 0.25
  energy_recovery_on_wait: 0.05
  calm_cost: 0.05
  steady_cost: 0.03
  help_down_cost: 0.08
reward:
  overfull_threshold: 0.70
  overfull_coefficient: 5.0
  child_fall_penalty: 1.0
  parent_energy_coefficient: 0.10
```

Counters and all future-affecting state MUST appear in serializable true state, even when hidden from actors. Each world owns an explicitly seeded RNG.

## 6. Actions and legality

### Child (fixed IDs)
0. `play_toy`: floor only; reduce b.
1. `move_platform`: floor, injury_remaining == 0, distance > 0; decrease distance by 1.
2. `climb_chair`: floor, injury_remaining == 0, distance == 0; set on_chair true.
3. `eat`: on chair and food > 0; consume one portion and apply meal changes.
4. `cry`: always legal; emit voluntary crying for this round.
5. `leave_chair`: on chair; immediate guaranteed fall.

Injury prevents only movement of the platform and climbing. Playing remains possible on the floor. No automatic child relocation beyond documented actions/falls. No safe child descent action.

### Parent (fixed IDs)
0. `wait`: always legal; recover energy up to 1.
1. `calm`: enough energy; start/refresh calming duration. Legal even when child is quiet.
2. `steady_chair`: child elevated and enough energy; protect against the end-of-round accidental fall only.
3. `help_down`: child elevated and enough energy; set on_chair false without falling.

Subtract costs immediately. Repeated calming refreshes duration; it does not stack intensity reductions. Steadying protects both climbing and eating rounds when the child remains elevated. It cannot undo an already executed `leave_chair` fall.

All masks MUST have at least one valid action. Invalid IDs/actions fail loudly in development; policies cannot sample them in normal operation.

## 7. Authoritative round transition order

Implement a phase-checked two-stage API; calling parent before child or child twice MUST fail.

1. At round start, record which timers are active and refresh need-cry hysteresis from current h,b.
2. Construct child observation and legal mask; sample child action from frozen collection policy.
3. Apply child action. A voluntary `leave_chair` fall occurs now: floor, injury=5, fall-cry=4, and mark fall event for this round.
4. Refresh need-cry hysteresis. Compute pre-parent crying from automatic/fall/voluntary sources and any active calming. Parent can observe this signal.
5. Construct parent observation/mask; sample parent action.
6. Apply parent effects/cost. `help_down` precedes accidental fall sampling. `wait` recovers energy; active actions do not.
7. Compute crying intensity for this round after any new calming. Base intensity is 1 if any crying source is active, otherwise 0; multiply by 0.25 when calming active.
8. Update h += base hunger growth + crying_extra_hunger * intensity; b similarly. Digest s -= digestion. Clamp.
9. If still elevated, sample one accidental fall using protected/unprotected probability. An accidental fall adds the same recovery/crying effects and fall event. Do not sample another fall after voluntary descent.
10. Advance food-refill phase; on wrap add one portion up to cap.
11. Advance timers: timers created/refreshed by an action/event this round retain their full configured count for subsequent rounds; timers present at round start decrement once unless refreshed. Thus a new injury blocks the next five child decisions. A calm action affects the current round plus its next two rounds under this convention. Document this convention in UI/config help.
12. Refresh need-cry hysteresis and derived crying for the next round. Increment round index.
13. Compute both rewards from final needs/fullness/energy and this round's fall-event flag.

Hysteresis: if inactive, activate when h >= start OR b >= start; if active, deactivate only when h <= stop AND b <= stop.

Fall-related crying starts immediately after a fall; a late accidental fall affects reward through the direct fall penalty now, and crying-related need growth on subsequent rounds. No direct reward penalty for crying itself.

A meal is applied before passive growth and digestion: food -= 1; h -= 0.60; b -= 0.10; s += 0.35, with bounds enforced. Crying/calming never subtract h or b; calming only reduces crying-related growth.

The platform remains adjacent after a successful move sequence. Repeated platform discovery is not forced by arbitrary resets. The UI must show that it becomes a one-time setup task in the fixed world.

## 8. Rewards and objectives

Define O(s)=max(0,s-0.70)^2 and F_t as 1 if a fall happened this round, else 0.

L_C = h^2 + b^2 + 5 O(s) + 1.0 F_t
r_child = -L_C
r_parent = -L_C + 0.10 * e

Both maximize E[sum_t gamma^t r_i,t], gamma=0.99 initially. No reward by action name, no safety-streak bonus, and no mandatory routine completion bonus.

Parent energy preference creates mild conflict. Do not claim this is a potential game merely because welfare is mostly aligned. Separate `shared_reward_benchmark` MAY give both exactly r_parent; doing so changes the child's objective and must never be enabled silently.

Calibration MUST compare full trajectories under scripted test fixtures: safe feeding, feeding with falls, persistent hunger, repeated overconsumption, unnecessary assistance, and appropriately timed assistance. Desired average ordering under a documented start distribution: safe feeding > feeding with falls > persistent severe hunger. If it fails, report rather than silently tune a live run.

No result from earlier conversations' simulations validates these final modified rules. Re-run all calibration.

## 9. Observation contracts

All feature schemas are named, ordered, normalized, versioned, and tested.

### Child
Own h,b,s, injury/5, on_chair, platform_distance/3, visible food/2, refill phase/15, own crying intensity, own previous action, own previous scalar reward. No parent energy/action/identity/policy version or calming timer. It may infer external influences from consequences; this is allowed.

### Parent presets
- `debug_full`: true world state, current visible child action, own prior action/reward.
- `main_partial`: chair status, visible injury indicator, platform distance, food, refill phase, crying intensity, current child action, own energy and own prior action/reward. Hide exact h,b,s and hidden crying-source/calming counters.

Previous scalar reward is feedback that can reveal some hidden needs. Document this partial-observation limitation. Hidden reward components MUST NOT enter policy inputs. Dashboard may display all true state.

Partial mode must not leak hidden variables via legality masks. Parent legality depends only on chair, food-independent actions, and own energy, all observed.

## 10. Transformer actor–critics

Each actor gets its own instance, optimizer, RNG stream, history buffer, policy version, and action vocabulary.

A token is the sum of: projected observation vector, previous-own-action embedding (plus START), previous-reward projection, learned relative window-position embedding. Use last K=32 own decision tokens, left padded. Previous action/reward tokens MUST NOT contain the action/reward currently being predicted.

Architecture: d_model=64; 2 pre-LN causal blocks; 4 heads (d_head=16); GELU FFN width=256; final LayerNorm; final valid-token policy linear head and value scalar head. Dropout=0.0. Float32. Initialize each block independently (do not leave cloned layer weights identical). Small policy output initialization to start near uniform legal actions; document init.

For each head Q=XW_Q, K=XW_K, V=XW_V; A=softmax(QK^T/sqrt(16)+mask); output=A V. No semantic head assignments.

Use a small custom block around nn.MultiheadAttention(batch_first=True). Training need_weights=False. Inspection need_weights=True and average_attn_weights=False, returning [batch, head, query_position, key_position] per layer. Attention traces are diagnostics, not proven explanations of motives.

Handle causal plus padding masks without all-masked query rows causing NaNs. Test short and fully started histories. A developer may use variable-length batches or a valid sentinel design, but must document and test it.

Recompute full short windows; no persistent KV cache across weight updates. No recurrent state outside explicit input window. Position indices must match between collection and update, including window shifts.

## 11. Independent PPO

Defaults:
```yaml
training:
  worlds: 32
  rollout_rounds: 128
  gamma: 0.99
  gae_lambda: 0.95
  learning_rate: 0.0003
  adam_epsilon: 0.00001
  weight_decay: 0.0
  ppo_clip: 0.2
  epochs: 4
  minibatch_size: 256
  value_loss_coefficient: 0.5
  entropy_coefficient: 0.01
  max_grad_norm: 0.5
  target_kl: 0.02
  normalize_advantages_per_actor: true
  reward_normalization: false
  update_mode: simultaneous
```

Simultaneous is the baseline. Add `alternating` with 5 PPO updates per active actor as an explicit ablation; the fixed partner still acts, but is not updated. Do not consume stale frozen-role buffers when it becomes active again. Checkpoint-population training is deferred.

Per actor store exact raw decision windows (or losslessly reconstructible history), padding/legality masks, selected actions, old log-probabilities, old values, rewards, policy version, reset metadata. Build GAE separately. Update only from newly collected data; PPO epochs reuse only the current rollout.

For rho=exp(logp_new-logp_old): policy loss=-mean(min(rho*A,clip(rho,1-eps,1+eps)*A)); value loss=MSE(V,target); total=policy + 0.5*value - entropy_coeff*mean(entropy). Detach advantages/targets, normalize advantages per actor, clip gradients. Early-stop remaining policy epochs for that actor after target KL is exceeded; log threshold behavior.

Before first optimizer step, old vs recomputed log-probabilities MUST agree within documented numeric tolerance. Dropout remains disabled in collection/update. Do not confuse model.eval() with no_grad().

Parent next decision observation occurs AFTER the next child action. Collector MUST collect the boundary child action needed to construct the next parent history, bootstrap correctly, and retain that in-progress round/action so it is not sampled/executed twice next rollout. Implement explicit collector phases and boundary tests. Child/parent discount clocks are one decision round each; there is one reward per completed round for each.

Finite windows can be shuffled as whole examples. Never shuffle tokens inside a history. Do not store stale hidden activations as replacements for raw input windows.

Training worlds may have periodic external coverage resets, initially disabled in the demo; always bootstrap at a continuing-task truncation from the final pre-reset history and never propagate GAE traces across resets. Mere buffer end is not a terminal state. User stop does not define a zero-value world terminal.

Entropy remains 0.01 for baseline. Any annealing is an explicit run setting; nonzero entropy regularization changes the optimization target, and greedy inference is a different evaluated policy. No guarantee attached to either.

## 12. Parallelism and Apple-silicon execution

One learner process, N independent NumPy worlds, batched child forwards followed by batched parent forwards. Separate models do not require separate OS processes; per-world order remains sequential. Optimize simulator batching after profiling.

CPU is the reference device. `--device mps` supported after complete forward/backward/loss/masking tests. Compare wall-clock rounds/s, agent decisions/s (2 per round), update time, memory, and return vs environment interactions on same workloads. Use device synchronization when benchmarking asynchronous device work. Record PyTorch and macOS versions. Unsupported operations should produce actionable diagnostics; do not silently benchmark fallback as native GPU execution.

Do not promise an M5 Pro speed or training duration without measurement. Target <=8 GB total application memory for the default workload as a measured engineering goal, not an unverified claim. Bound replay/window storage and telemetry retention. Keep UI sampling decoupled from training speed.

## 13. Training stages and evaluation

### Stage 1 — simulator feasibility
Scripted policies are test-only fixtures, never imitation data. Compare random legal pair, self-feeding child + waiting parent, competent child + caregiving parent. Record calibration outcomes and route feasibility.

### Stage 2 — isolated learner tests
Fresh child vs fixed parent; fresh parent vs fixed competent child. Report learning curves and failure seeds.

### Stage 3 — joint random initialization
Fresh transformer pair; debug_full first, then main_partial as separate experiments. Compare simultaneous vs alternating updates. Curriculum MAY start platform distance 1 then 2 then 3, but must be explicit, recorded, and evaluated on final fixed rules. No hidden adaptive rewards.

### Stage 4 — diagnostics
At least five independent training seeds for milestone report. Held-out evaluation seeds; sampled policies primary, greedy separately labeled. Suggested initial run budget: 1 million world rounds, with a configurable extension to 5 million only after diagnosing progress. This is a budget, not expected convergence time.

Evaluate every 25 PPO updates with frozen matched pairs; proposed 10 evaluation worlds x 2,000 rounds, discarding first 200 rounds for stationary summary while retaining complete raw evaluation aggregates. Allow reduction for smoke tests and report it.

Freeze both policies for unilateral challenger training. Report actual improvement found, challenger budget/seeds and confidence intervals. Small gain is not a proof of Nash equilibrium. Full cross-play and challengers can follow core MVP but reporting interfaces should be prepared.

Convergence dashboard may say `stable under tested deviations`, never `guaranteed Nash`. Reward plateau or low entropy is not equilibrium. Identical-reward/tabular potential-game research mode is a future separate benchmark, not a guarantee for this game.

## 14. UI and telemetry

Streamlit app in a separate process, Plotly charts, SQLite WAL with a single telemetry writer and concurrent readers. Batch writes per rollout. Use st.fragment(run_every='1s') or equivalent supported stable API. Keep UI at human-observable speed regardless of training throughput.

Panels:
- Schematic chair, food, movable platform, child elevation, parent support state.
- True needs/fullness, crying, injury ticks, energy, refill timer.
- Current child and parent actions, masked action probabilities.
- Per-role rewards/components, normalized legal-action entropy, top probability.
- Losses, approximate KL, clip fraction, value explained variance, grad norm.
- Falls/1000 rounds split into voluntary/unplanned; meals/100 rounds; high hunger/boredom fraction; overfull fraction; recovery ticks/meal; safe descents; energy depletion; intervention/meal; child welfare vs parent effort.
- Successful initial platform setup; completed feed cycles. Do not require platform movement each meal because position persists.
- Per-layer/per-head attention heatmap from selected demo histories. Never label heads as proven motives.

Controls: pause demo; single complete round; pause/resume training; freeze either learner; select paired checkpoint; sampled vs greedy demo; restart demo; create new experiment from edited config; optional human override DEMO ONLY.

The demo uses a frozen loaded checkpoint, not a concurrently mutating training model. Show checkpoint version and reload explicitly or only at safe round boundaries. Distinguish pause simulation from pause learning. Demo interventions are flagged in events and excluded from learning and formal evaluation.

Telemetry tables: runs, rollout_metrics, evaluation_results, checkpoints, diagnostic_events. High-frequency decision traces are sampled or restricted to demo/evaluation to control size. Persist units, count denominators, window lengths, seed and policy versions.

## 15. Persistence and reproducibility

Atomic paired checkpoint includes both models, both optimizer states, RNG states (Python/NumPy/worlds/PyTorch/device as supported), histories, partially collected round and buffer phase, world states, counters, configuration hash/schema, package versions, source revision. Write temporary file then atomic replace on same filesystem. UI reads complete checkpoints only.

Same environment seed + recorded action sequence MUST reproduce simulator trajectory. Training reproducibility scoped to same software/device stack, with deterministic mode where supported. Do not promise bitwise identical CPU vs MPS or cross-version training.

Resume test compares an uninterrupted reference with save/resume at a collection boundary on deterministic CPU. Also test a mid-round save if exposed; otherwise prohibit checkpointing mid-round and checkpoint only at declared safe boundaries.

## 16. Stalls, hints, and experiment integrity

No hints or action switching in MVP. Log repeated ineffective actions, but never silently override or reward them. Stalls trigger diagnostics and optional new-seed restarts recorded as new attempts, not hidden reward changes.

If random switching is added later, treat it as an explicit behavior-policy mixture, log actual executed actions and actual mixture probabilities, and make collection/update distributions consistent. It is an exploration intervention, not semantic advice. Out of scope for release.

## 17. Tests and release acceptance

### Simulator
- Every action precondition/effect, resource bound, crying hysteresis and calming expiry.
- Injury blocks exactly next five child decisions.
- Parent safe descent before accidental-fall check; voluntary fall is immediate.
- Support changes only accidental probability; seeded statistical calibration with confidence tolerance.
- Meal followed by help_down retains meal benefit.
- Full energy/zero energy behavior; food replenishment under arbitrary actions.
- Child feature isolation; partial-parent mask leakage check.
- Property/random-action tests for >=100,000 rounds without illegal state, dead-end masks or unbounded memory.
- PettingZoo api_test and seed_test; wrapper reward timing tests, not just API compliance.

### Model/PPO
- Causality: future tokens cannot affect past outputs.
- Padding invariance, no NaNs for one-token histories.
- Old/recomputed log-probability agreement with masks and shifted windows.
- PPO loss on fixed tensors checked against independently computed expectations.
- Hand-checked GAE including continuing rollout edge and external reset.
- Parent boundary transition does not duplicate/omit child action.
- No parameter/gradient sharing across roles.
- Finite CPU training smoke test; MPS optional capability test.
- Attention fast/inspection paths match logits within tolerance.
- Checkpoint/resume and UI controls/telemetry smoke tests.

### Behavioral acceptance
Do not require every seed to learn or count merely beating random as proof of correctness. Report all seeds. Require at least one verified learning configuration per isolated diagnostic plus joint multi-seed results and failure analysis. Set numerical welfare/safety release thresholds only after feasibility calibration, then freeze them before final evaluation. Do not require joint child to fall to feed; safe parental descent is valid and desired if worthwhile.

## 18. Project layout and commands

```text
pyproject.toml
uv.lock
README.md
configs/{default,debug_full,main_partial,smoke}.yaml
src/care_game/
  config.py
  world.py
  observations.py
  env_aec.py
  vector_world.py
  models/{attention,actor_critic}.py
  rl/{buffer,collector,gae,ppo}.py
  training/{train,checkpoint,telemetry}.py
  evaluation/{baselines,calibrate,evaluate,challenger}.py
  ui/{app,render,queries}.py
tests/
reports/
```

Implement a CLI (standard argparse is sufficient):
```bash
uv sync
uv run python -m care_game.evaluation.calibrate --config configs/default.yaml
uv run python -m care_game.training.train --config configs/smoke.yaml --device cpu
uv run python -m care_game.training.train --config configs/default.yaml --seed 0 --device cpu
uv run python -m care_game.evaluation.evaluate --checkpoint <paired-checkpoint>
uv run streamlit run src/care_game/ui/app.py
uv run pytest
```

CLI paths/flags are implementation targets; adjust once, document consistently, and verify in CI. Entry points MUST use main guards. Paths are run-scoped and configurable.

## 19. Delivery milestones

1. **Rules:** typed config, deterministic world, calibration report, AEC compliance.
2. **Learning core:** transformer QKV blocks, buffers/GAE/PPO, correct sequential collector, CPU smoke test.
3. **Diagnostics:** isolated child/parent learning, fresh joint runs, baseline and seed reports.
4. **Product:** persistent demo, telemetry dashboard, attention inspection, complete checkpoint/resume.
5. **Optimization:** benchmark MPS, profile windows/simulator, verify memory/retention.
6. **Research extension:** partial observation results, alternating ablation, checkpoint cross-play/challengers.

Each milestone ships runnable commands, tests, known limitations, and measured results. Never claim training success from decreasing critic loss alone.

## 20. Developer-agent execution instructions

First inspect available target-machine tooling, resolve dependency compatibility, and record decisions. Implement mechanics/tests before training. Prefer the smallest correct code path over speculative abstraction. Do not silently restore removed feeding, hints, safe child descent, distress state, or an exact-equilibrium promise from earlier drafts. This document supersedes those drafts.

When rules are ambiguous, add a documented decision plus a test; do not add reward bonuses or scripted training policies. Report missing capabilities and failed seeds honestly. Keep research modes/config changes separate from product defaults.

## 21. Research references and evidence boundaries

These are implementation references, not proof that the proposed numerical defaults converge:

- PyTorch/TorchRL multi-agent PPO tutorial: https://docs.pytorch.org/rl/stable/tutorials/multiagent_ppo.html — local vs centralized critics, policy separation, GAE and PPO collection/update structure. Its continuous VMAS example is not drop-in code for this discrete sequential game.
- PyTorch MultiheadAttention: https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html — weights/inspection and optimized-path behavior.
- PettingZoo AEC API: https://pettingzoo.farama.org/api/aec/ — sequential agent interactions.
- PettingZoo environment tests: https://pettingzoo.farama.org/content/environment_tests/ — API, seed, rendering and performance checks.
- Gymnasium time limits: https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/ — truncation vs termination and bootstrapping.
- PyTorch reproducibility: https://docs.pytorch.org/docs/stable/notes/randomness.html — reproducibility limitations across releases/devices.
- PyTorch MPS: https://docs.pytorch.org/docs/stable/notes/mps.html — Apple GPU device support, not workload-specific speed guarantee.
- PPO implementation details: https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/ — optimizer/minibatch/initialization and reproduction details.
- Streamlit fragments: https://docs.streamlit.io/develop/api-reference/execution-flow/st.fragment — periodic partial dashboard refresh.
- Markov-potential-game convergence scope: https://openreview.net/forum?id=pe2ZGTUxVvJ and https://virtual.aistats.org/virtual/2022/poster/3326 — restricted algorithms/games; not a theorem for this project's independent neural PPO.

All numeric defaults, thresholds, run budgets and architecture sizes are project proposals requiring empirical validation. No target-machine benchmark or final-game neural training result has yet been established.
