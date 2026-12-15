# 0036. Geometric-median point forecast for the mixture ensemble

- Status: Accepted
- Date: 2026-12-15

## Context

The deep ensemble (three GRU+MDN seeds) has a lower mean error than constant velocity (CV) at
every horizon. On the median it is not lower at +10 and +20 min: 104.7 against 96.0 m and 342.1
against 335.0 m on the test split (`reports/results/summary.csv`). ADR 0035 tested whether a past-only
course gate that routes straight tracks to CV closes that gap. No threshold on the calibration
grid closed it within the mean budget, so the gap stayed open.

The ensemble point forecast is the mean of one pooled Gaussian mixture. The pooled mixture has
3 members times K = 3 components, so 9 components per window and minute (ADR 0028). The mean of
that mixture is a squared-error summary of the predictive distribution. The median-type error
used in this project (the haversine ADE and its median) can favour a different point of the same
distribution. This ADR asks whether a different point summary of the same pooled mixture, with no
gate, closes the median gap without losing mean error.

The forecast code is `src/aistraj/eval/point.py`. The run is `scripts/point_forecast.py`. Its
outputs are in `reports/results/point_forecast/`.

## Options considered

1. **Mean of the pooled mixture (the current ensemble forecast).** The reference. It reproduces
   the ensemble medians in [`summary_test.csv`](../../reports/results/point_forecast/summary_test.csv)
   (row `point_mean_no_gate`) and in [`summary.csv`](../../reports/results/summary.csv). Code:
   [`mean_point`](../../src/aistraj/eval/point.py).
2. **Mean of the component with the largest pooled weight (`top_mode`).** Calibration median
   ADE 278.1 m, mean 658.7 m, without a gate ([`grid_calib.csv`](../../reports/results/point_forecast/grid_calib.csv)).
   Not feasible on the mean budget.
3. **Highest-density mode, by mean-shift from the component means (`hd_mode`).** Capped at 30
   iterations, tolerance 0.01 m ([`meta.json`](../../reports/results/point_forecast/meta.json)). Not chosen.
4. **Geometric (spatial) median of the pooled mixture (`geo_median`).** Weiszfeld iterations on
   256 samples per window and minute drawn from the mixture with a fixed seed. Capped at 100
   iterations, tolerance 0.05 m. **Chosen**, with no gate. Code:
   [`geo_median_point`](../../src/aistraj/eval/point.py).
5. **Past-only gates on any of options 1 to 4.** Three families: speed change (4 settings), course
   change with speed change (6 settings), and a learned straight-track probability (5 settings).
   With the no-gate setting, 16 gate settings in total. The course-change rule is the one of
   [ADR 0035](0035-past-only-cv-gate.md) ([`reports/results/hybrid/`](../../reports/results/hybrid/)).
   The learned gate is fitted on a fixed-seed train subsample, and its label is future-based, so it
   is used only inside the candidate grid.
6. **A learned gate or a mixture of CV and the ensemble.** Not tried here. It needs its own training
   and calibration split, as [ADR 0035](0035-past-only-cv-gate.md) noted.

The grid is 4 point variants times 16 gate settings, so 64 candidates. All 64 are in
[`grid_calib.csv`](../../reports/results/point_forecast/grid_calib.csv). The run script is
[`scripts/point_forecast.py`](../../scripts/point_forecast.py) and its tests are in
[`tests/test_point.py`](../../tests/test_point.py).

## Decision

The point forecast is the geometric median of the pooled mixture, with no gate
(`geo_median | none`). Conformal intervals are unchanged. They stay built on the mean and the
covariance of the pooled mixture, as in ADR 0012 and ADR 0029. The geometric median is a point
forecast only.

The candidate was chosen with the selection rule of ADR 0035, applied to the 64 candidates. The
rule is: among candidates whose calibration mean ADE is at most 1 % above the ensemble's
calibration mean ADE, take the lowest calibration median ADE. The tolerance is 0.01 in
`meta.json`. The calibration split has 108,553 windows.

- Ensemble, calibration: mean ADE 627.13 m, median 271.97 m. Limit: 633.41 m.
- Ten candidates meet the mean limit. `geo_median | none` has the lowest calibration median:
  mean 623.48 m, median 258.91 m, and it routes 0 % of windows to CV.

## Why

- **The rule was not changed for this run.** It is the ADR 0035 rule, applied to a wider candidate
  set. The choice used calibration numbers only.
- **The median gap to CV is closed at each fixed horizon** on the test split
  (`reports/results/point_forecast/summary_test.csv`, `paired_test.csv`). Medians: 92.84, 319.24 and
  684.46 m, against CV at 95.95, 334.99 and 738.73 m. The paired vessel-cluster bootstrap (1,000
  resamples, 417 vessels, 157,924 windows) gives chosen minus CV medians of −3.11 m
  [−4.81, −0.59] at +10 min, −15.75 m [−26.23, −3.53] at +20 min and −54.27 m [−88.79, −23.49]
  at +30 min. All three intervals exclude zero.
- **The mean is not worse than the ensemble mean within noise.** Chosen minus ensemble, mean error
  at each horizon, is −4.58 m [−6.81, −2.48] at +10 min and −4.03 m [−6.45, −1.34] at +20 min, both
  intervals excluding zero. At +30 min the point is 2.86 m higher [−0.81, +6.95], which is not
  significant. The chosen point's test means are 301.7, 896.3 and 1,651.3 m at +10, +20 and +30 min.
  The ensemble mean forecast's values are 306.2, 900.3 and 1,648.5 m (`summary_test.csv`).
- **The trade-off is by manoeuvre.** On straight windows the chosen point has a lower median than
  the ensemble at all horizons (difference of the two medians −10.5, −27.3 and −39.9 m). On
  manoeuvring windows it has a higher median at +20 and +30 min (+23.2 and +57.0 m). These are
  differences of medians with vessel-cluster bootstrap intervals, in
  `reports/results/point_forecast/by_manoeuvre_test.csv`. That breakdown uses the future label, so
  it is an analysis, not a gate.
- **Against CV, the +20 and +30 min gains come from manoeuvring windows.** On straight windows the
  chosen point and CV tie beyond +10 min: chosen minus CV medians are −2.45 m [−3.35, −1.07] at
  +10, −2.66 m [−5.91, +2.78] at +20 and +1.70 m [−5.32, +11.86] at +30. On manoeuvring windows they
  are −30.2, −317.2 and −731.1 m. The manoeuvre label reads the future track (Linear VES-24), so
  this split describes where the gain sits; it cannot be used to route windows.

## Caveats

a. **Test-set exposure during development.** During development, smoke runs evaluated small
   test subsamples of 2,000 to 3,000 windows. The agent saw one such test summary before changing
   two solver tolerances (`hd_mode` from 1e-3 to 1e-2 m, `geo_median` from 1e-3 to 5e-2 m), and
   before switching the Weiszfeld iteration to float32 for runtime
   (`scripts/point_forecast.py` line 154 casts the samples to float32). The final code made the
   choice and the single full test pass. No choice was made by test numbers. The test set was
   therefore not perfectly sealed. The full-test run records `"smoke_max_windows": null` and
   `"subsampled": false` in `reports/results/point_forecast/meta.json`.

b. **The size of the median gap, against the anchors.** The chosen point closes the median gap to CV
   at each horizon, and the intervals above exclude zero. The gap summarised over the ADE is a
   different quantity. The ADE median difference is −10.22 m with interval [−17.94, +0.40]. That
   interval includes zero, so the ADE-level median gain is not significant.
   Two audits qualify the size of the gain. The CV anchor is non-causal: a causal CV baseline is
   worse by about 11 m at the median at +10 min (95 to 106 m; `docs/eda/03-split-integrity-leakage.md`,
   Linear VES-26). The deep models were not re-run with a causal anchor, so the +10 min gain of
   3.1 m over CV is smaller than a bias whose effect on the models is not measured. And the
   ensemble's gain over CV is concentrated: five vessels hold 53% of the +30 min mean gain, and past
   turns of 45 degrees or more (13.3% of windows) give 57% (`docs/eda/04-error-anatomy.md`, Linear
   VES-25).

c. **The intervals are centred on the mean.** The point forecast in this ADR (geometric median) and
   the centre of the conformal intervals (mean) differ. The intervals are still built around the mean
   of the mixture, as before. Their centre is not the reported point. A reader comparing the interval to the point
   forecast will see an offset of the size of the mean-to-median difference.

d. **The geometric median is a sample approximation.** It uses 256 samples per window and minute.
   Its error is the sampling error of those samples. Recorded in `meta.json`: the mean number of
   Weiszfeld iterations is 65.6 (cap 100). The largest share of windows still moving at the last
   step, in any batch of the calibration pass, is 0.00016 (`geo_median_unconverged_share_max_batch`). Seed sensitivity is not recorded in a committed file, so
   no figure is quoted for it.

e. **The learned gate was fitted on train and used on calibration only.** `meta.json` records a
   learned gate fitted on 150,000 train windows with train accuracy 0.725. It is in the grid, but
   it is not the chosen setting.

## Consequences

- The point forecast used for median reporting changes from the ensemble mean to the geometric
  median of the same mixture. The mean forecast, and the mean-based tables in `reports/report.md`
  and `reports/RESULTS.md`, are unchanged. The numbers from those tables stay true for the mean.
- ADR 0035 is not superseded. Its negative result on the course gate stands. Its consequence that
  "the deep ensemble remains the point forecast of record" is narrowed: for median reporting the
  point is `geo_median`. That is what this ADR records.
- Conformal results (ADR 0012, ADR 0029) are unchanged, since the intervals are not rebuilt.
- Anything that reads the point forecast of the ensemble (the demo app under `app/`, the figures
  made by `scripts/make_figures.py`) has not been checked against this decision. It stays on the
  mean until someone checks it and records that check.
- The geometric median costs a sampling step at forecast time. The run took 2,687 s on test
  (`reports/results/point_forecast/meta.json`, `timings_s`).
- Caveat (d) leaves seed sensitivity unmeasured in the committed results; a rerun with a second
  sampler seed would measure it.
