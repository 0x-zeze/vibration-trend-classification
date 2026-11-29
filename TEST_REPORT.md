# Vibration Trend Classification & Onset Estimation — Test Report

## Summary

- **Solver:** `main.py` (Python 3 stdlib only: `bisect`, `json`, `math`, `os`, `statistics`; 1,416 lines, 51,561 bytes raw, 14,154 bytes zlib-9)
- **Official Dev Suite (8 cases, `program/scorer/main.ts` + `examples/reference/checker/main.ts`):** **8/8 PASS** (`score=100`, `passed=1`)
- **Determinism:** **PASS** — byte-identical `.out` files across consecutive runs on all 8 dev cases and the 30,000-point benchmark
- **Speed (1.2s cap):** 62–89 ms per dev case; **503–548 ms** end-to-end subprocess (including Python startup & JSON I/O) on a worst-case 30,000-point, 3,650-day series
- **Extended Synthetic & Boundary Verification:** **68/68** adversarial synthetic cases PASS + **12/12** extreme/boundary edge cases PASS
- **Remaining Failing Cases:** None

## Official Dev Results (`examples/input/` vs `examples/reference/`)

| Case | Status | Determinism | Time (Run 1 / Run 2) | Predicted | Reference | Onset Diff |
|---|---|---|---:|---|---|---:|
| `dev-1` | PASS | Byte-identical | 89.1 ms / 85.2 ms | `sustained_rise`, `43.65` | `sustained_rise`, `42.0869` | `+1.5631 d` |
| `dev-2` | PASS | Byte-identical | 66.3 ms / 64.8 ms | `no_change`, `null` | `no_change`, `null` | — |
| `dev-3` | PASS | Byte-identical | 62.5 ms / 65.2 ms | `insufficient_data`, `null` | `insufficient_data`, `null` | — |
| `dev-4` | PASS | Byte-identical | 72.4 ms / 73.4 ms | `step_stable`, `74.087987` | `step_stable`, `74.088` | `-0.0000 d` |
| `dev-5` | PASS | Byte-identical | 66.7 ms / 69.3 ms | `no_change`, `null` | `no_change`, `null` | — |
| `dev-6` | PASS | Byte-identical | 78.3 ms / 77.4 ms | `step_stable`, `50.992532` | `step_stable`, `50.9925` | `+0.0000 d` |
| `dev-7` | PASS | Byte-identical | 68.8 ms / 67.9 ms | `spike_recovery`, `38.708056` | `spike_recovery`, `38.9931` | `-0.2850 d` |
| `dev-8` | PASS | Byte-identical | 73.3 ms / 72.4 ms | `no_change`, `null` | `no_change`, `null` | — |

Official house scorer output (`node program/scorer/main.ts`):

```json
{"passed":1,"score":100,"tests_passed":8,"tests_total":8}
```

## Approach (`main.py`)

1. **Active vs. Inactive Floor Detection (`find_active_mask`):**
   - Operates scale-invariantly in `log(values)` using top sorted log-gaps and smoothed 80-bin histogram valleys to handle both sparse series and large 30,000-point series.
   - Enforces temporal guards so upward steps, `spike_recovery` baselines (`L -> H -> L`), recurring operating regimes, and isolated high glitches are not misclassified as inactive floors, while properly excluding recurring floors (`dev-1, 4, 5, 6, 7, 8`), initial off-state floors (`dev-3`), and adjacent spin-up/spin-down transition points (`dev-5`).
2. **Rules A & B (`insufficient_data` precedence):**
   - Evaluated on full active timestamps **before** glitch removal: `< 15` active readings (Rule A) or `active_ts[-1] - active_ts[0] < 14.0` days (Rule B) immediately returns `insufficient_data`.
3. **Isolated Glitch Filtering & Cycle-Aware Time Binning (`remove_glitches`, `remove_daily_cycle`, `build_daily_bins`, `remove_weekly_cycle`):**
   - Removes 1-point interior/boundary active outliers relative to local neighbor medians and step-MAD scale without touching 2–5 point elevated tails needed for Rule C.
   - Fits and subtracts daily (1d) and weekly (7d) harmonics only when trimmed high-pass `R^2 >= 0.25` and amplitude `>= 0.04` in log space.
   - Aggregates cleaned active readings into 1-day median bins, neutralizing dense end-of-series sampling bursts while preserving multi-day gaps and capping bin count at `<= 3650`.
4. **Confirmed-Change Detection & Model Selection (`fit_persistent_models`, `classify`):**
   - Enforces confirmed-change bounds (`>= 6` active readings spanning `>= 9.5d` pre-onset; `>= 7` active readings spanning `>= 11.5d` post-onset) and verifies departure already occurred before the final tail (`t < t_end - 6.5d`, excluding the final 5 readings) so tail-only departures never hijack persistent models.
   - Uses O(1) prefix-sum regressions in both `log(v)` and normalized linear amplitude to fit abrupt steps, finite-ramp steps (with persistent plateau), linear hinges, 2-stage monotone rises, and 3-segment recovery bumps (with peak-seeded and step-seeded progressive coarse-to-fine refinement so 3-day spikes and 25-day ramps inside 3,650-day series are localized to 1-day resolution).
   - Evaluates significance with MAD noise scale, lag-1 autocorrelation (`ACF`) inflation, and `B`-invariant F-statistic/BIC thresholds, with explicit guards against recurring operating regimes (`has_earlier_regime` / `has_other_regime`) and post-inactive restart transients (`is_restart_transient_spike`).
5. **Onset Refinement (`estimate_rise_onset_k`, `refine_step_onset`, `refine_spike_onset`, `refine_ramp_or_rise_onset`):**
   - `sustained_rise`: Compares linear, exponential, quadratic, square-root, and 2-stage linear rise shapes under unified log-space NLL (preferring linear unless curved/2-stage decisively reduces log-NLL) and interpolates to gap midpoints for multi-day onset gaps.
   - `step_stable`: Uses finite-ramp onset when a ramp decisively beats an abrupt step (via F-statistic); otherwise performs exact raw active-point L1 step splitting (midpoint between bracketing active readings).
   - `spike_recovery`: Compares box vs. local triangular bump fits to localize onset at the start of smooth climbs or abrupt jumps.
6. **Rule C (`check_rule_c`):**
   - Checked only when no earlier confirmed change is found. Detects 2–5 elevated cleaned active readings at the very end, computes `active_ts[-1] - mid(last_pre_active, first_elev_active) < 7.0` using full active timestamps before glitch removal, and excludes lone glitches, returns to earlier high regimes, and post-inactive decaying restart transients.

## Stress, Boundary & Performance Verification

- **Worst-case 30,000-point, 3,650-day subprocess test (`big30k`):** `547.8 ms` / `502.8 ms` (well below 1,200 ms cap), byte-identical outputs (`{"label":"sustained_rise","onset_time":1801.4575}` vs. true onset `1800.0`).
- **68 Adversarial Synthetic Cases (68/68 PASS):** Covered linear, quadratic, exponential, slowing (`sqrt`/`log`), 2-stage, and paused 2-stage `sustained_rise`; abrupt (small/large), across-gap, across-floor+restart, 10d/20d/25d finite-ramp, overshoot, weekly-cycle, and recurring-regime `step_stable`; sharp, smooth bell, compact 2.5d/4-pt tiny-scale (`0.001`), across-gap, 12d, noisy+glitches, weekly-cycle, and 4d-in-3650d `spike_recovery`; stationary, negligible drift, sinusoidal & square-wave weekly cycles, 10 seeds of heavy-tailed Student-t AR(1) (`rho=0.80`), isolated & trailing glitches, recurring regimes ending high/tail-high, mid & trailing restart transients, early `<10d` step, and Rule-B glitch-saves `no_change`; Rule A (small / heavy floors), Rule B (`13.8d` / floors), Rule C (`2, 3, 5` pts, trailing & pre-tail glitches), and earlier-step-precedes-Rule-C.
- **12 Boundary Edge Cases (12/12 PASS):** Minimum `N=4`, constant series (`1e-9`, `5.0`, `1e6`), ultra-dense sub-day series, 10x max-amplitude step (`1e5 -> 1e6`), exact 14/15 reading & 13.99/14.0-day boundaries, lone spike above floor, and sparse 16-point step.
