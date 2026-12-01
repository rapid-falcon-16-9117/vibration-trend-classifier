# vibration-trend-classifier

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rapid-falcon-16-9117/vibration-trend-classifier/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rapid-falcon-16-9117/vibration-trend-classifier/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A deterministic Python 3.13 (standard library only) program that classifies an irregularly sampled vibration series and estimates the onset of any baseline change. It reads one JSON line (`timestamps`, `values`) from `$MAKEFUN_INPUT_DIR/<id>.in` and writes one JSON line (`label`, `onset_time`) to `$MAKEFUN_OUTPUT_DIR/<id>.out`.

## Approach

All analysis is in log10 space with robust medians, so heavy tails, correlation, and daily/weekly cycles do not fool it. The rulebook's thresholds are encoded as explicit gates:

- **Inactive floor readings** are removed first: the largest gap (≥0.15 dex) in the lower 90% of sorted log-values splits off a low cluster, which counts as floor only when its level is ≥2.5× below the active level and the clusters are interleaved in time or the low cluster is much sparser (a genuine low pre-step baseline is dense and sequential, floor is interleaved or sparse).
- **Isolated glitches** (a reading >0.6 dex from its agreeing neighbours) are dropped from analysis but kept for the active counts.
- **Rules A/B**: fewer than 15 active readings, or an active span under 14 days, means `insufficient_data`.
- **Change search** over ~150 time bins: the best two-level (step) fit and the best constant-then-linear (rise) fit are compared by L1 loss, so a step, a sustained rise, and a spike are told apart by shape, not by a single threshold. A spike needs a genuine multi-reading (≥5 readings over ≥2 days) elevation that recovers toward the earlier baseline.
- **Rule C**: a 2–5 reading elevated tail with under 7 days from the pre/tail midpoint means `insufficient_data`; a tail that recovers is a transient (`no_change`).
- **Onset** is the first departure, bracketed by adjacent active readings: step/spike use the halfway-level crossing of the median-smoothed series; a rise uses the first sustained crossing of pre-level + 0.08 dex.

Dev examples: **8/8** (labels all correct; onsets within 0.3 days of the references except dev-1 at 0.8 days, well inside the 4-day tolerance). Also validated on 20/21 hand-built synthetic cases covering every label plus rules A/B/C, restart transients, glitches, gaps, ramps, overshoots, and partial spike recovery.

## Run it

```sh
python3 main.py
```
