# 0037. Unbounded ACI regions: keep the method, report the share, average over bounded regions

- Status: Accepted
- Date: 2026-12-15

## Context

Delayed adaptive conformal inference (ACI, ADR 0029) runs at the 90% level with step size
gamma = 0.005. Its level moves by alpha_{t+1} = alpha_t + gamma (alpha - err_t). Starting from
alpha = 0.1, a burst of misses can push alpha to 0 or below. The threshold is then the
(at least 1) quantile, which is +inf. The region is then unbounded, and its area is infinite.

Gibbs and Candes (2021, <https://arxiv.org/abs/2106.00170>) keep this case in the method. Their
long-run coverage bound needs it. Before this ADR, 18 of the 60 ACI rows in
`reports/results/coverage.csv` had an infinite mean area. The report did not explain them
(`reports/report.md`, Section 7.3 and Section 10.2).

The diagnostics are in `reports/results/aci_diagnostics.csv`. They cover 157,924 test windows at
level 0.9:

- `inf_share` is below 1% in every row. It runs from 0.00002 (`gru`, +20 min) to 0.0089
  (`gru_mdn`, +30 min).
- 18 model-horizon rows have at least one unbounded window. The 50% level never goes infinite.
- No unbounded window falls in the first 1% of the stream, so the cause is not a warm-up effect.
- Each episode follows a burst of misses. The miss rate in the pre-episode windows
  (`pre_episode_miss_rate`, distinct windows) is 0.110 to 0.169, against 0.100 overall.
- Episode lengths have a median of 2 to 65 windows, and a maximum of up to 222.
- Capping an infinite threshold at the largest calibration score would move coverage by about
  0.0063 points (0.00633, the largest difference over all rows). This is a static recomputation
  on the existing run. The alpha update is not rerun with the capped thresholds, so the figure is
  a first-order estimate, not a counterfactual. Coverage would stay between 0.89993 and 0.90007
  (`capped_cov` and `conformal_cov`).

## Options considered

1. **Change the method, or change the reported area.** Two sub-options are considered.
   - **1a. Change the method.** Clip alpha to [eps, 1), or cap the thresholds used inside the
     update. This keeps the area finite, but it changes the published method. The Gibbs and Candes
     guarantee no longer applies to those rows, so they would no longer be ACI. The coverage
     effect is small, but the rows would be a different procedure. Reference:
     <https://arxiv.org/abs/2106.00170>.
   - **1b. Report-only alternatives.** Leave the update unchanged and change only the reported
     area. Two variants are possible: a capped-area column, with the radius capped at the largest
     calibration score and used for reporting only; or a median-only area for ACI. Either would be
     a reasonable alternative. It was not chosen, for the reasons in the Why section.
2. **Tune gamma.** A smaller gamma gives fewer episodes but adapts more slowly. Choosing gamma on
   the test windows would be selection on the test set, which the project rules forbid
   (`CLAUDE.md`, section (h)).
3. **Keep ACI as published, and change only the reporting.** Add `inf_share` to
   `reports/results/coverage.csv`. Make `area_km2` the mean over windows with a finite region.
   Keep `area_km2_median` over all windows. **Chosen.** Method: [`AdaptiveConformal`](../../src/aistraj/eval/conformal.py).
   Method record: [ADR 0029](0029-conditional-coverage.md).

## Decision

The ACI method is unchanged. `coverage.csv` gains `inf_share`, the share of windows with an
unbounded region. `area_km2` is the mean over windows with a finite region, and is NaN when no
window is finite. `area_km2_median` is unchanged and uses all windows.

## Why

- The method keeps the guarantee that the ACI rows are meant to test. Options 1a and 2 would
  change the rows that the report compares against split and Mondrian conformal.
- Option 1b was considered and is a reasonable alternative. It was not chosen for three reasons.
  - A capped area is a made-up number for regions that really are unbounded. Its value depends on
    the largest calibration score, not on the data in the test window.
  - A median-only column hides the tail. The median says nothing about the windows that have
    unbounded regions.
  - `inf_share` plus the conditional mean states exactly what happened: how many windows were
    unbounded, and the mean over the rest. The median is still published alongside, so the
    reader keeps a robust summary.
- The share is small. It is below 1% in every row, and the coverage numbers do not move. Raw
  coverage, conformal coverage and `area_km2_median` are unchanged. Finite `area_km2` values are
  unchanged too.

## Consequences

- The finite mean is a different estimand from the full mean. It is the mean area conditional on
  a bounded region. The full mean is +inf in those rows, so the finite mean does not understate
  it. It answers a different question. Read it with `inf_share`.
  Example, ensemble at +30 min, 90%: the ACI conditional mean is 61.98 km², and the median is
  30.09 km². The split mean is 48.72 km², and the median is 28.72 km².
  Source: `reports/results/coverage.csv`.
- The `area_km2` column mixes estimands. Split, Mondrian and CV rows are unconditional means,
  because their `inf_share` is 0 and no window is excluded. ACI rows are conditional means over
  bounded windows. Comparing an ACI mean area with a split or CV mean area in that column is not
  like-for-like. Compare medians (`area_km2_median`, all windows), or read the ACI mean together
  with `inf_share`.
- An empty region (threshold -inf, when alpha_t >= 1) has area 0. It is not counted in
  `inf_share`. None occurred in the v5 test stream (`n_neg_inf` is 0 in every row of
  `reports/results/aci_diagnostics.csv`).
- Anything that quotes an ACI mean area must give the share too, or say that the mean is a
  conditional mean over bounded regions.
- Split conformal and Mondrian rows are unchanged. Their `inf_share` is 0.
- The cause of the episodes is recorded here, but not modelled. A later study could test whether
  a different step size, or a bounded alpha on a held-out split, changes the episode count. Any
  such choice must use a split that the test set does not inform.
- This ADR changes no code. The reporting change (`inf_share`, and the finite-mean area) is in
  commit `a552ef9`. The diagnostics script is in commit `ea7d49d`.
