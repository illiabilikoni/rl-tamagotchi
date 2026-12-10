# Stage 1 Calibration Report

**Command**: `uv run python -m care_game.evaluation.calibrate --config configs/default.yaml`
**Config**: `configs/default.yaml` (`config_hash`: `801e635d40a6fe8e7886b4b454549d3d99e6e5d794f6efd11edf0c828d6cd07d`)
**Protocol**: 10 seeded worlds per scenario (`seed=0..9`), 1,000 rounds per seed, `gamma=0.99`, Python `3.15.3`.

## Summary

- **Desired ordering passed**: `True`
  - Child discounted return: `safe_feeding (-3.87) > feeding_with_falls (-14.98) > persistent_severe_hunger (-83.87)`
  - Parent discounted return: `safe_feeding (5.98) > feeding_with_falls (-4.98) > persistent_severe_hunger (-73.87)`

## Scenario Metrics

| Scenario | Child Return | Parent Return | Child R/round | Parent R/round | Falls/1k | Meals/100 | Mean h | Mean b | Mean s | Mean e |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `safe_feeding` (`appropriately_timed_assistance`) | -3.87 | 5.98 | -0.0338 | 0.0648 | 0.40 | 6.80 | 0.158 | 0.023 | 0.127 | 0.986 |
| `feeding_with_falls` (`self_feeding_child + waiting_parent`) | -14.98 | -4.98 | -0.1460 | -0.0460 | 54.40 | 6.80 | 0.193 | 0.127 | 0.130 | 1.000 |
| `feeding_with_voluntary_falls` | -13.20 | -3.20 | -0.1179 | -0.0179 | 73.90 | 6.79 | 0.181 | 0.026 | 0.127 | 1.000 |
| `persistent_severe_hunger` | -83.87 | -73.87 | -0.9825 | -0.8825 | 0.00 | 0.00 | 0.988 | 0.025 | 0.000 | 1.000 |
| `repeated_overconsumption` | -4.14 | 5.64 | -0.0348 | 0.0637 | 0.40 | 6.80 | 0.160 | 0.023 | 0.140 | 0.985 |
| `unnecessary_assistance` | -14.76 | -13.71 | -0.1224 | -0.1172 | 52.80 | 6.73 | 0.173 | 0.107 | 0.126 | 0.051 |
| `random_legal_pair` | -39.25 | -33.80 | -0.3749 | -0.3489 | 83.30 | 4.76 | 0.439 | 0.055 | 0.152 | 0.260 |

## Observations & Route Feasibility

1. **One-time platform setup & renewable food**: Moving the platform from distance 3 to 0 takes 3 rounds once and remains adjacent, enabling ~6.80 meals/100 rounds (matching the `1 / 15 = 6.67` steady-state refill rate plus the 2 initial portions).
2. **Value of parental care (`help_down` + `steady_chair`)**: `safe_feeding` drops falls from `54.40 / 1,000` (with `waiting_parent`) to `0.40 / 1,000`, raising child discounted return from `-14.98` to `-3.87` and parent discounted return from `-4.98` to `+5.98` while preserving `mean_parent_energy = 0.986`.
3. **Unnecessary assistance penalty**: `unnecessary_assistance` depletes parent energy (`mean_e = 0.051`) and disrupts feeding (`falls/1k = 52.80`, parent return `-13.71`).
4. **Overconsumption rate under default refill/digestion**: With `food_refill_interval=15` (`0.35` fullness per 15 rounds) and `digestion=0.03` (`0.45` fullness digested per 15 rounds), steady-state food supply is lower than digestion capacity, so overfullness (`s > 0.70`) occurs primarily during initial or hoarded double-meal bursts (`repeated_overconsumption` mean `s = 0.140`, return `-4.14` vs `-3.87`).
