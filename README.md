[![Vibration Trend Classification and Onset Estimation](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/0x-zeze/vibration-trend-classification/rank.svg)](https://make.fun/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/0x-zeze/vibration-trend-classification/reward.svg)](https://make.fun/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

Deterministic Python solver that reads a vibration time series and classifies its trend, estimating the onset time of any change. Pure Python 3.13 standard library, no dependencies.

## Run

```sh
MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

`main.py` reads one JSON line per case from `$MAKEFUN_INPUT_DIR/<id>.in` (`timestamps`, `values`) and writes `$MAKEFUN_OUTPUT_DIR/<id>.out` with `label` and `onset_time`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data`.

## How it works

- **Inactive floor exclusion:** bimodal gap + smoothed histogram valley detection in `log(v)` separates the low inactive floor from active readings, with guards against stripping real upward steps.
- **Rules A & B:** fewer than 15 active readings, or an active span under 14 days, yields `insufficient_data`.
- **Glitch and cycle removal:** local-neighbor outlier filtering, optional 1-day / 7-day harmonic subtraction, and 1-day median binning neutralize dense sampling bursts, daily/weekly cycles, and isolated glitches.
- **Change detection:** abrupt step, finite-ramp step, linear hinge, 2-stage monotone rise, and 3-segment recovery bump models are fit in O(1) via prefix sums on both `log(v)` and normalized linear amplitude, with MAD + lag-1 autocorrelation significance checks.
- **Onset refinement:** `sustained_rise` onset via unified log-likelihood comparison over linear, exponential, quadratic, square-root, and 2-stage shapes; `step_stable` via exact L1 split; `spike_recovery` via box vs. triangular bump fit.
- **Rule C:** a clear upward departure only at the very end, with 2–5 elevated active readings, yields `insufficient_data`.

## Results

Official dev suite (kit scorer + reference checker): **8/8 PASS, score 100**, byte-identical outputs across runs. Worst-case 30,000-point / 3,650-day series runs in ~550 ms (cap 1.2 s). 68/68 adversarial synthetic cases and 12/12 boundary edge cases pass. Full report in [TEST_REPORT.md](TEST_REPORT.md).

<sub>Entered on [make.fun](https://make.fun/?ref=pjr6pz9x&utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
