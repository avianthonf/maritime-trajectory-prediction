# 0035. Past-only CV gate: a hybrid point forecast for the median gap

- Status: Accepted
- Date: 2026-12-14

## Context

On the vessel-split test set the deep ensemble (three GRU+MDN seeds) has a lower mean error than
constant velocity (CV) at every horizon, but CV has a lower median on straight segments. The
median-gap analysis put that gap at 7 to 44 m. The question was whether a cheap point-forecast
hybrid, which predicts with CV when the vessel's past track is straight and with the ensemble
otherwise, closes the median gap without hurting the mean.

The gate must be usable at forecast time. The existing `manoeuvre_labels` uses the future
positions, so it cannot be a gate. It is reported only as an analysis.

The ADE in this ADR is the mean over the 30 future steps of the haversine error. The horizon
error is the error at step 9, 19 or 29 (10, 20 or 30 minutes).

## Options considered

1. **No gate (the ensemble).** The baseline. Mean and median from the same run.
2. **Past course change gate (chosen).** Absolute course change over the last 10 history steps,
   the angle between the first and last segment of that window. Route the window to CV when the
   change is at most a threshold. Implemented in `src/aistraj/eval/hybrid.py`.
3. **Past speed gate.** Not tried. Speed was named as an alternative in the brief; the course
   gate was chosen first because it is the direct analogue of the future-based label.
4. **Future-based manoeuvre label as the gate.** Rejected: it reads `Y`, which is not known at
   forecast time. It is reported as an analysis only, in `by_manoeuvre_test.csv`.
5. **A learned gate or a mixture of CV and the ensemble.** Not tried here. It would need its own
   training and calibration, and is a model change rather than a cheap fix.

## Decision

Option 2, with the threshold picked on the calibration split only. The grid is 0, 2, 5, 10, 15,
20 and 30 degrees. The rule is: minimise the calibration median ADE, subject to the calibration
mean ADE being at most 1 % above the ensemble's calibration mean ADE. Routing is per window.

The rule selected **0 degrees**. At 0 degrees only 0.29 % of calibration windows and 0.27 % of
test windows are routed to CV. The hybrid is therefore effectively the ensemble.

## Why

Calibration grid (`reports/results/hybrid/grid_calib.csv`, 108 553 windows). The ensemble has
mean ADE 627.1 m and median ADE 272.0 m. The mean limit is 633.4 m.

| threshold (deg) | share to CV | mean ADE (m) | median ADE (m) | mean within 1 %? |
|---|---|---|---|---|
| 0 | 0.3 % | 626.9 | 272.0 | yes (selected) |
| 2 | 47 % | 633.5 | 271.2 | no (+1.02 %) |
| 5 | 65 % | 641.1 | 270.6 | no (+2.2 %) |
| 10 | 75 % | 648.9 | 269.4 | no (+3.5 %) |
| 30 | 88 % | 677.6 | 270.3 | no (+8.1 %) |

On calibration, the gated thresholds lower the median by at most about 1 % (30 degrees: -0.6 %;
10 degrees: -0.9 %). Each one raises the mean by 1 % or more, and the 2-degree gate already
breaks the 1 % constraint. Only the threshold that gates almost nothing satisfies the rule.

Test set (`summary_test.csv`, `paired_test.csv`, 157 924 windows, 417 vessels). The hybrid at the
selected threshold is the ensemble to within noise:

- 10 min mean ADE: ensemble 306.2 m, hybrid 306.3 m, CV 346.5 m. Median: ensemble 104.7 m,
  hybrid 104.7 m, CV 96.0 m.
- Hybrid minus ensemble, median, 10 min: -0.002 m (95 % CI -0.06 to 0.04). At 20 min the
  median difference is +0.20 m (95 % CI +0.05 to +0.40), and at 30 min +0.44 m (CI 0.00 to
  +0.72). The hybrid is slightly worse than the ensemble at the median at the longer horizons.
- Hybrid minus CV, median, 10 min: +8.7 m (95 % CI +6.0 to +12.5). The median gap to CV is not
  closed.

The conclusion is that the past-only gate does **not** close the median gap within the 1 % mean
constraint. The result is negative and is reported as such. The rule was applied to the grid
above only; no other threshold was evaluated on the test set.

The gap that exists is concentrated in windows whose future is straight, which is a future-based
property. Breakdown by the future label (analysis only, `by_manoeuvre_test.csv`) shows CV has a
lower median than the ensemble on the future-straight windows by 8.0, 24.7 and 41.8 m at 10, 20
and 30 min. On future-manoeuvring windows the ensemble is better than CV by 19 to 788 m. The
past course change does not separate these two groups well enough to route the straight ones
to CV without also routing the manoeuvring ones, which the mean constraint rules out.

## Consequences

- The hybrid is a point forecast. It has no covariance, so no interval is claimed for it. The
  conformal results of ADR 0012 and 0029 apply to the ensemble only.
- The deep ensemble remains the point forecast of record. The hybrid is kept as a reproducible
  negative result, not as a model in the main evaluation.
- To close the median gap, a future change is needed: either accept a larger mean-error budget
  (the grid shows the trade-off), or train a learned gate or mixture with its own calibration
  split (a new ADR). Neither is a cheap fix.
- The gate and selection functions are pure and tested (`tests/test_hybrid.py`). The script reads
  only the history arrays for the gate. Its outputs are summary CSVs and `meta.json`, with no
  predictions or npz files committed.
- Limitation: the threshold grid is coarse (7 values) and the feature is the course change over
  one window length (k = 10). Speed or other k values were not tried.
