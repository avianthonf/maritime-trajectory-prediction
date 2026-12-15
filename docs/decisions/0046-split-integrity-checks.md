# 0046. Split-integrity checks: causal anchor, IMO twins and route novelty

- Status: Accepted
- Date: 2026-12-16

## Context

The split audit in `docs/eda/03-split-integrity-leakage.md` (build `773ce47f2150`, ADR 0026)
found three things beyond the MMSI-level split, which is clean:

1. **Non-causal anchor.** The resampler (`src/aistraj/data/resample.py`) interpolates linearly
   onto the 60 s grid. The anchor at t0, the last history point, is therefore interpolated
   between the last raw fix before t0 and the next fix after it. 88.5% of anchors use a later
   fix (median weight 0.44, median shift 16 m, p90 47 m). A forecaster at t0 cannot see that
   later fix. A causal anchor makes CV worse by about 11 m at the median at +10 min (95 to 106 m).
2. **IMO twins.** Two physical vessels carry two MMSIs each, one in test and one in calib or
   train (IMO 9265756 and IMO 9376024). They never report in the same minute, but their static
   inputs match. They hold 371 of 157,924 test windows (0.23%). `check_no_leakage` checks MMSIs
   only and cannot see them.
3. **Route-duplicated test windows.** On a 20k sample, 67.6% of test windows have a train window
   within 1 km whose 30-minute track is within 300 m RMS. The split is by vessel, not by route.

## Options considered

For the anchor:

1. Retrain every model on causal windows. Correct, but it costs a full training budget that the
   project does not have (CPU only; Modal is not allowed without approval).
2. Keep the non-causal build and report it as is. Leaves a known non-causal input in the headline.
3. **Rescore only (chosen).** Add `resample.causal_anchor` (default `false`), build a causal
   variant of the March build for calibration and test, and evaluate the existing checkpoints
   and baselines on it. The models were trained on non-causal anchors, so this measures the
   effect of the input change on the trained models; it does not measure a model trained causally.

For the IMO twins:

1. Rebuild the split with IMO as the grouping key. Clean, but it changes the split of 2 vessels'
   worth of windows and would invalidate every number.
2. **Report with the two test MMSIs dropped (chosen).** Headline results are shown with the
   windows of MMSI 314843000 and 255805937 removed, and vessel-cluster CIs are recomputed. The
   split code docs describe IMO grouping as the next step. `check_no_leakage` takes an optional
   `imo` array and warns when one IMO spans two splits; the pipeline does not pass it yet,
   because windows do not carry IMO.

For route novelty:

1. Route-disjoint split. Would need a new build and a new route definition; out of scope.
2. **Flag the windows and report subsets (chosen).** A window is `route_duplicated` when a train
   window lies within 1 km and within 300 m RMS over the 30-minute track (all 157,924 test
   windows, KD-tree over train anchors). Headline results are reported on duplicated and
   non-duplicated subsets.

## Decision

- Keep `resample.causal_anchor` default `false`. Its key is hashed only when it is non-default,
  so `configs/data_vessel.yaml` keeps hash `773ce47f2150`.
- Do not retrain. Rescore the existing checkpoints and baselines on the causal test with causal
  calibration (`configs/eval_causal_anchor.yaml`), and report the shift.
- Report headline numbers with the two test MMSIs of the IMO twins dropped, and an IMO-grouping
  note in the split docs. Add the optional IMO check to `check_no_leakage`.
- Flag `route_duplicated` per test window and report results on both subsets.

## Why

- Rescoring answers the question the report needs (how much does the non-causal anchor help)
  inside the compute budget. Retraining is the proper fix for a later model iteration.
- The twins affect 0.23% of windows. Dropping them is cheap and does not need a rebuild.
- Route duplication is common, so its effect on the deep-versus-CV comparison should be stated
  rather than hidden in the mean.

## Consequences

- The headline numbers in Section 7 are unchanged. The causal-anchor, twin and route results are
  reported in Section 4.7 and in `reports/results/causal_anchor/`, `reports/results/route_novelty/`.
- A causal-anchor model is not trained. Any claim that a causally trained model does better or
  worse must wait for a retrain.
- The route flag is a property of the test set against the training set. It does not change any
  split.
