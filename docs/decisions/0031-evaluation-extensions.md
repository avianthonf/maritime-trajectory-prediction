# 0031. Evaluation extensions: density, unflagged subset, robust summary, skill against a reference

- Status: Accepted
- Date: 2026-12-14

## Context

The audit (`docs/handoff.md`) asks for four things the main evaluation does not yet give:

- errors by traffic density, so that busy-water skill can be compared with open water (ADR 0030);
- results with and without the windows that carry a quality flag (ADR 0027);
- the error distribution, not only the mean and median;
- skill relative to constant velocity per segment, because CV beats the deep models at the
  median on straight segments.

Each needs an interval that resamples vessels, not windows (ADR 0013), and each must keep the
existing outputs unchanged for old configs.

## Options considered

1. **Density join.** (a) Recompute the density in the evaluator from the daily files. Rejected:
   it duplicates ADR 0030 and can drift from it. (b) Read `density_<split>.parquet` and check
   that its `mmsi` and `t0` equal the split's row for row (chosen). The join runs on the full
   test split before any subsample or ship-group restriction, so the rows still line up.
2. **Unflagged subset.** (a) Refit the conformal radii on unflagged calib windows. Rejected:
   it would make the two tables use different radii and hides the effect of flags on the
   region. (b) Keep the radii from the full calib split and summarise the unflagged test
   windows (chosen). Flagged calibration windows stay in the radius.
3. **Skill measure.** (a) Ratio of means. Rejected: one large error dominates it. (b) Per window
   `1 - err_model / err_ref`, median over windows (chosen), with `share_better` and the
   difference of medians beside it. Windows whose reference error is below 1 m are dropped and
   counted, because the ratio is unstable there.
4. **Interval for a difference of medians.** `paired_difference_ci` takes a difference of means.
   (a) Use it on the difference of errors: that gives a mean, not a median. Rejected.
   (b) Bootstrap the median of each resample with `np.median` on the expanded window list.
   Correct, but slow when repeated for every segment, horizon and model. (c) Compute the middle value of each
   resample from a cumulative count of window weights (chosen). It is exact, and a brute-force
   test with the same vessel draws checks it.
5. **Robust summary.** Quantiles (p90, p95, p99) and a 5 % trimmed mean, from the per-window
   errors already saved. No second prediction pass.
6. **Config.** A new `configs/eval_vessel_v4.yaml` for the vessel-only build, leaving
   `eval_main_v3.yaml` and its outputs as they are (chosen), rather than editing v3 in place.

## Decision

Add the config keys `density_breakdown`, `flag_variants`, `robust_summary` and `skill_vs`, all
off by default. They write `breakdown_density.csv`, `summary_unflagged.csv` and `flags.json`,
`summary_robust.csv`, and `skill.csv` (with a `reference` column). The skill is measured against
the model named by `skill_vs`, and its intervals use the vessel-cluster draws of
`cluster_bootstrap_ci`. The v4 config turns on all four.

## Why

- Joining the density from its own file keeps one definition of "near" (ADR 0030) and makes a
  misaligned file an error rather than a silent relabelling.
- Keeping the radii from the full calibration split answers "what does the same region do on
  clean windows", which is the question for the flags. A refit would answer a different one.
- The per-window skill is interpretable as "how much better or worse than CV on this window".
  The share of windows where the model wins and the difference of medians are reported with it,
  because a median skill is dominated by windows where the CV error is small: on the
  20,000-window smoke slice, stay-still against CV has a median skill of -25 at +10 min. The reader should look at the share and
  the difference first.
- Off by default, so the outputs of existing configs are the same files, and a test pins the
  exact file set of the default run.

## Consequences

- The v4 evaluation needs the five deep checkpoints (`runs/v_*_s0`) and the Kalman fit at
  `runs/kalman_vessel/kalman.json`. Neither is in git. Nothing in this ADR has been run on the
  full test split yet; the smoke run used stay-still, CV and CTRV on 20,000 windows.
- The skill table has one row per model, horizon and segment. Its size grows with the number of
  ship groups; RESULTS.md shows all of it, so it should be read by segment kind.
- Windows with a reference error below 1 m are excluded from skill only. They stay in every
  other table.
- The density join depends on the density files being built from the same split as the
  `test.npz` it is read beside. The check raises if they are not.
