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
- Each episode follows a burst of misses. The miss rate in the 200 windows before an episode is
  0.107 to 0.163, against 0.100 overall.
- Episode lengths have a median of 2 to 65 windows, and a maximum of up to 222.
- Capping an infinite threshold at the largest calibration score would move coverage by at most
  0.0063 percentage points. Coverage would stay between 0.8999 and 0.9001.

## Options considered

1. **Clip alpha to [eps, 1), or cap the radius at the largest calibration score.** This keeps the
   area finite. It changes the published method, and the bound of Gibbs and Candes no longer
   applies. The coverage effect is negligible, but the rows would no longer be ACI. Reference:
   <https://arxiv.org/abs/2106.00170>.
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

- The method keeps the guarantee that the ACI rows are meant to test. Options 1 and 2 would
  change the rows that the report compares against split and Mondrian conformal.
- The share is small. It is below 1% in every row, and the coverage numbers do not move. Raw
  coverage, conformal coverage and `area_km2_median` are unchanged. Finite `area_km2` values are
  unchanged too.
- Reporting a conditional mean over bounded regions keeps the table readable. It stays
  interpretable only if `inf_share` is read with it.

## Consequences

- The ACI 90% mean area is now a mean over bounded regions. It leaves out fewer than 1% of
  windows, so it understates the area of the full region. Read it with `inf_share`.
  Example, ensemble ACI at +30 min, 90%: finite mean 61.98 km², median 30.09 km².
  Source: `reports/results/coverage.csv`.
- Split conformal and Mondrian rows are unchanged. Their `inf_share` is 0.
- Anything that quotes an ACI mean area must give the share too, or say that the mean is over
  bounded regions.
- The cause of the episodes is recorded here, but not modelled. A later study could test whether
  a different step size, or a bounded alpha on a held-out split, changes the episode count. Any
  such choice must use a split that the test set does not inform.
- This ADR changes no code. The reporting change (`inf_share`, and the finite-mean area) is in
  commit `a552ef9`. The diagnostics script is in commit `ea7d49d`.
