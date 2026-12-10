# Implementation Backlog — Two-Actor Transformer RL Care Game

This backlog breaks [the PRD](../transformer_rl_care_game_prd.md) into 6 implementation sprints (31 focused daily work units) aligned with PRD Section 19's delivery milestones.

## Toolchain Baseline: Python `>=3.15`

- **Minimum Python requirement**: Python `3.15+` (pinned in [`.python-version`](../../.python-version) and [`pyproject.toml`](../../pyproject.toml)), superseding the PRD's initial `Python 3.12` note.
- **Package management**: `uv` (`uv.lock` committed).
- **Quality gates (every day)**:
  ```bash
  uv run pytest
  uv run ruff check src tests
  uv run mypy src
  ```

## Subscription & Daily Pacing Guidelines

Each day is scoped so you can implement and verify it in **one focused coding session** without hitting daily/session AI quota limits or losing work mid-refactor:

1. **One slice per day**: Each day modifies 1–3 target files plus its dedicated test file (~150–350 lines total). Do not pull next-day tasks into the current session.
2. **Minimal context loading**: Each day lists the exact PRD sections and files to read so your prompt/agent does not need to scan unrelated modules.
3. **Green end-of-day invariant**: Never end a day with failing tests or type errors. If quota runs low mid-day, finish the current unit test and commit at the **Quota Fallback Boundary** noted in that day's plan.
4. **Long training/benchmark runs are detached from prompt turns**: For Sprints 3, 5, and 6, write/test the runner in one session and execute multi-seed/long training runs locally in the terminal outside AI turns, then inspect the resulting SQLite/report files in the next session.
5. **Commit per day**: Tag or commit each completed day (`git commit -m "sprint-X day-Y: ..."`) so rollbacks and context resets stay cheap.

## Sprint Index

| Sprint | PRD Milestone | Days | Focus | File |
|---|---|---:|---|---|
| Sprint 1 | Milestone 1 — Rules | 5 | Deterministic `CareWorld`, observation isolation, PettingZoo AEC, Stage 1 calibration | [sprint-1-simulator-and-rules.md](sprint-1-simulator-and-rules.md) |
| Sprint 2 | Milestone 2 — Learning Core | 6 | QKV causal attention, actor-critic, batched worlds, GAE, boundary collector, IPPO | [sprint-2-transformer-and-ippo-core.md](sprint-2-transformer-and-ippo-core.md) |
| Sprint 3 | Milestone 3 — Diagnostics | 5 | Training/eval CLIs, behavioral metrics, Stage 2 isolated tests, Stage 3 `debug_full` | [sprint-3-diagnostics-and-baselines.md](sprint-3-diagnostics-and-baselines.md) |
| Sprint 4 | Milestone 4 — Product | 6 | SQLite WAL telemetry, atomic checkpoints, resume tests, Streamlit & Plotly UI | [sprint-4-checkpoints-telemetry-ui.md](sprint-4-checkpoints-telemetry-ui.md) |
| Sprint 5 | Milestone 5 — Optimization | 4 | Apple Silicon MPS capability checks, profiling, CPU vs MPS & memory benchmarks | [sprint-5-apple-silicon-and-performance.md](sprint-5-apple-silicon-and-performance.md) |
| Sprint 6 | Milestone 6 — Research Extension | 5 | `main_partial` multi-seed runs, alternating ablation, unilateral challengers, final report | [sprint-6-partial-obs-and-research.md](sprint-6-partial-obs-and-research.md) |

## Non-Negotiable Product Invariants (Quick Reference)

From PRD Section 4 — check against these before closing any sprint:
- Separate weights, optimizers, histories, action spaces, rewards, and buffers for child and parent.
- Child observations exclude parent identity, action, energy, reward, or model state.
- Food comes only from child `eat`; parent has no feeding action and child has no safe descent action.
- Legal masks encode physical possibility only; always >=1 legal action.
- No reward bonuses for action names or routine completion; human demo interventions never enter training buffers.
