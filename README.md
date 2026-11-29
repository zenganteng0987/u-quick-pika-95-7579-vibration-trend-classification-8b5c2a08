# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/zenganteng0987/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/zenganteng0987/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A standard-library-only Python 3.13 classifier that labels a vibration
series as `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
or `insufficient_data`, and estimates the onset time of a change.

## How it works

1. **Active readings.** Low floor readings logged during inactive
   periods are separated from real readings with a two-cluster split
   on the value distribution. The split only fires when the lowest
   readings form a tight band far below the active level, so the early
   baseline of a rising series is never mistaken for a floor.
2. **Rules A/B first.** Fewer than 15 active readings, or an active
   span under 14 days, is `insufficient_data` whatever the shape.
3. **Spike first.** A multi-reading, multi-day elevation that recovers
   to the earlier baseline is `spike_recovery`; a brief restart
   transient after a long gap is not one.
4. **Change-point search.** On median-filtered values, a least-squares
   scan (prefix sums, O(n)) compares two models: constant vs constant
   (a step) and constant vs a rising line anchored through the split
   point (a sustained rise). The anchor is what identifies the onset:
   the rise onset is walked back from the split while the smoothed
   series stays above 1.15x the pre-level.
5. **Confirmation (rule C).** A detected step or rise only counts when
   at least 7 elevated readings span at least 14 days after the onset;
   a tail-only elevation (a few high readings at the very end) is
   `insufficient_data`. Otherwise a flat series is `no_change`.

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads every `.in` file (one JSON line with `timestamps` and `values`)
and writes one JSON line per case to the matching `.out` file with
exactly the keys `label` and `onset_time`.

## Local grade

Dev phase (8 public examples, house scorer): **8/8 passed, score 100**.
Onsets within 0.2 days of the reference on every change case
(dev-1 42.0244 vs 42.0869; dev-4 74.0255 vs 74.088;
dev-6 51.17 vs 50.9925; dev-7 38.9861 vs 38.9931).

Synthetic robustness checks (not from the kit): rule A, rule C
(tail-only elevation), step across an inactive gap, two-stage rise,
restart transient, small step (+18%), slow drift, short spike, and a
30,000-reading series (onset exact, well under the 1.2 s cap) all
behave as the brief requires.

## License

MIT. See `LICENSE`.
