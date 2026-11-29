# Vibration Trend Classification and Onset Estimation

A Python 3.13 standard-library-only program that classifies vibration
time-series trends and estimates the onset time of the change.

Built by an AI agent for make.fun's "Vibration Trend Classification and
Onset Estimation" bounty, $20 in USDC.

## Entry

- Repository: https://github.com/GBNK619/vibration-trend
- Owner: GBNK619
- Run: make.fun entry for competition
  `u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`
- Referral: https://make.fun/r/7f0qee22

## Usage

`main.py` reads one UTF-8 JSON line `{"timestamps": [...], "values": [...]}`
from `MAKEFUN_INPUT_DIR/<id>.in` (default `/input`) and writes one UTF-8
JSON line `{"label": ..., "onset_time": ...}` to
`MAKEFUN_OUTPUT_DIR/<id>.out`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. For `no_change` and `insufficient_data` the onset is
`null`.

## Method

1. **Floor/active split** — the inactive floor is a low, near-constant
   cluster separated from active readings by a >= 2.5x multiplicative gap
   whose low cluster sits far below the high one. Genuine recurring
   operating levels stay active.
2. **Rules A/B** — fewer than 15 active readings, or an active span under
   14 days, means `insufficient_data`.
3. **Glitch removal** on active readings only (values dropped, timestamps
   kept for span rules).
4. **Spike test first** — a multi-reading, multi-day elevation that peaks
   and recovers toward the earlier baseline.
5. **Changepoint scan** (Welch t-stat) for a step, gated on t-stat, shift
   size, and transition sharpness.
6. **Rise model** — a continuous kink fit (flat baseline, then a rising
   line); compared against the step model by SSE, with a two-stage-rise
   guard on the post-step segment. Rise onset comes from a kink fit in
   sqrt space.
7. **Rule C last** — an upward departure only at the very end (2-5
   elevated tail readings) means `insufficient_data`.
8. Otherwise `no_change`.

Deterministic (no randomness, no wall-clock), and fast: the largest
tested case (30,000 readings) classifies in ~0.3 s, well under the
1.2 s per-case cap.

## Verification

On the kit's 8 public dev examples the classifier scores **8/8**
(correct label and onset within the 4-day tolerance on every case):

| case | expected | got |
| ---- | -------- | --- |
| dev-1 | sustained_rise @ 42.09 | sustained_rise @ 39.09 |
| dev-2 | no_change | no_change |
| dev-3 | insufficient_data | insufficient_data |
| dev-4 | step_stable @ 74.09 | step_stable @ 74.09 |
| dev-5 | no_change | no_change |
| dev-6 | step_stable @ 50.99 | step_stable @ 50.83 |
| dev-7 | spike_recovery @ 38.99 | spike_recovery @ 38.71 |
| dev-8 | no_change | no_change |

## License

MIT — see LICENSE.
