# 0029. Conditional coverage, Mondrian conformal and delayed adaptive conformal

- Status: Accepted
- Date: 2026-12-14

## Context

Audit item 4 asks whether the conformal regions (ADR 0012) hold for the groups that matter,
and whether they hold when the traffic shifts. The marginal coverage in `coverage.csv` can be
on target while a ship group, a speed band or a manoeuvre state is far off, because the split
conformal threshold is a single number per horizon and level. Split conformal also assumes the
test windows are exchangeable with calibration; the test stream is a time series, so a shift
between calibration and test is possible.

Adaptive conformal inference (ACI, Gibbs and Candes 2021, <https://arxiv.org/abs/2106.00170>)
moves the miscoverage level online from the realised errors. For trajectory forecasts the
outcome of a window anchored at `t0` is known only at `t0 + (s + 1) min` for horizon step `s`
(the 1-minute grid of ADR 0005). An ACI update that uses an outcome before it is observed would
leak the future into the threshold of the window being decided, so the online update must wait.

## Options considered

Reporting:

1. **Marginal coverage only.** What `coverage.csv` already gave. Hides group failures.
2. **Per-group coverage with vessel-cluster intervals.** Coverage and median region area for
   each ship group, speed band and manoeuvre state, with the cluster bootstrap of ADR 0013.
   Chosen for reporting.

Conditional calibration:

3. **Mondrian (per-group) split conformal.** One calibrator per group label, with a global
   fallback for small groups (Vovk, Gammerman and Shafer, *Algorithmic Learning in a Random
   World*, 2005). Labels are a function of the window, not of its outcome, so they are fixed
   before calibration. Chosen as a variant next to split conformal, not as a replacement.
4. **Weighted or covariate-shift conformal.** Needs a density-ratio model; more moving parts
   than the course budget allows. Not done.

Shift-robust online calibration:

5. **ACI with immediate feedback.** The Gibbs and Candes update as published. Leaks outcomes
   that are not yet observed in deployment. Rejected.
6. **ACI with delayed feedback.** The update of window `j` at step `s` is applied at the first
   decision whose anchor time is at least `t_j + (s + 1) min`. Chosen. Each horizon step has its
   own alpha, updated in anchor-time order, as in a deployed system.
7. **No online adjustment.** Split conformal only. Kept as the reference variant.

## Decision

- Report coverage and median region area per ship group, speed band and manoeuvre state, with
  vessel-cluster intervals. Written to `coverage_by_group.csv` when `coverage_by_group: true`.
- Add Mondrian conformal as the variant `<model>_mondrian`, grouped by `mondrian_by`
  (`ship_group` or `speed_band`), with a global fallback for groups with fewer than
  `mondrian_min_count` (default 200) calibration windows. Per-group calibration and test
  counts and the fallback flag are written to `mondrian_groups.csv`.
- Add delayed ACI as the variant `<model>_aci` with `aci_gamma` (default 0.005). It runs on the
  time-ordered test set and is a different protocol from split conformal. It is reported as a
  separate variant, never mixed into the split conformal numbers.

All three are off by default in the main config, and `configs/eval_main_v3.yaml` turns them on.

## Why

- Group-level numbers are the only way to see a failure that the marginal average hides. The
  cluster bootstrap avoids treating windows from one vessel as independent.
- Mondrian targets the group directly and keeps the split conformal guarantee within each group.
  The global fallback keeps tiny groups from producing unstable thresholds.
- Delayed feedback is the only ACI variant that a deployed system could run. Its long-run
  coverage is checked empirically in the tests. It is not proven: Gibbs and Candes prove their
  bound for immediate feedback, and no bound is derived here for the delayed update. Results
  from it are labelled as such.
- The variants are kept apart so that a reader can see which protocol produced a number.

## Consequences

- `coverage.csv` gains `<model>_mondrian` and `<model>_aci` rows. `coverage_by_group.csv` has
  one row per model, variant, level, horizon, group kind and group, with the coverage and its
  interval. `mondrian_groups.csv` lists calibration and test counts and the fallback flag.
- Evaluation takes longer: the delayed ACI walk is a single pass over the test windows per
  horizon step and level, about 7 s for 100 000 windows with 30 steps and two levels.
- `AdaptiveConformal.run` requires the window anchor times. The times are integer nanoseconds,
  as in the `t0` array of the windows.
- The delayed update assumes the 1-minute grid of ADR 0005. A different grid needs the
  `step_seconds` argument to be changed with it.
- Any claim of guaranteed long-run coverage for the ACI variant must cite the empirical tests,
  not Gibbs and Candes.
