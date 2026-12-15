# 0047. Raw-fix gap flag as a post-hoc sensitivity; disclose the skew of val_es

- Status: Accepted
- Date: 2026-12-16

## Context

The resampler (`aistraj.data.resample`) puts each voyage on a one-minute grid and interpolates
linearly between its raw fixes. A voyage only ends after a silence longer than 10 minutes, so a
silence of 2 to 10 minutes inside a voyage is filled with straight-line positions that were never
observed. The quality flags of ADR 0027 do not look for this. A window can have a 6-minute silence
in its span and still pass both flags.

Measured on build `773ce47f2150` (VES-24, `scripts/gap_flags.py`, `reports/results/gap_flags/`):

- Test: 8,636 windows (5.5 %, from 232 vessels) have a raw-fix silence above 2 minutes in their
  59-minute span. 2,828 (1.8 %) have one above 5 minutes. The quality flags mark 6 test windows, and
  none of them is among the 8,636.
- Calibration: 5,540 windows (5.1 %) above 2 minutes.
- Gap windows carry more of the error gain. At +30 minutes they hold 71 of the 314 m ensemble mean
  gain over CV.

The validation split `val_es` is also small and skewed. It has 47,085 windows from 106 vessels, and
its 10 largest vessels hold 41.6 % of its windows (15.6 % in test). Its ship-group mix differs from
train (population stability index 0.35, `docs/eda/02-processed-windows.md`). `val_es` is used for
early stopping, so checkpoint choice depends on it.

## Options considered

1. **Drop the gap windows from the headline.** This changes the test set in a way that depends on
   the data feed, not on the vessel's motion, and a silence can itself indicate a vessel class or a
   coverage area. It also hides the error that the interpolation causes in the windows kept.
2. **Keep the windows, add a post-hoc flag, and report the headline with and without them.**
   The flag is a function of the raw data and of the window span only. The headline is reported on
   both sets with vessel-cluster intervals.
3. **Rebuild the resampler so that it refuses to interpolate across silences over 2 minutes.** This
   is the right fix for the data, but it changes the build hash, the windows and every checkpoint.
   It belongs in a later phase, with its own ADR.
4. **Re-weight or subsample `val_es` to match train, and widen the intervals for it.** The intervals
   already resample vessels, which is the unit of dependence, so widening would double-count. Re-
   weighting would change the checkpoint selection, which is a decision for a new build.

## Decision

Option 2 for the gap. Each test and calibration window gets the longest raw-fix silence that
overlaps its span (`aistraj.data.gaps.RawFixIndex`, computed on the daily parquet files after the
per-(mmsi, ts) de-duplication of the cleaning step). The windows are kept. The 2-minute and 5-minute
flags are reported as counts (`reports/results/gap_flags/counts.csv`), and the headline is reported
with and without the 2-minute windows (`reports/results/gap_flags/sensitivity.csv`, Section 7.5 of the
report).

For `val_es`, option 4 is rejected. The skew is disclosed in Section 4.6 of the report, with its
vessel count, its concentration and its ship-group PSI. No split is changed, and no interval is
widened.

## Why

Without the gap windows the ensemble's mean gain over CV is 257 m at +30 minutes (vessel interval
−465 to −109), against 314 m over all windows (−504 to −154). At +10 minutes the median difference
is +8.9 m [+6.3, +12.3] without them, against +8.7 m with them. The conclusions do not change, so
the headline does not need the flag to be sound. The flag is still reported, because a reader
should see how much of the gain sits in windows whose motion was partly interpolated.

## Consequences

- Every headline number that depends on a window's track now has a gap sensitivity in
  `reports/results/gap_flags/`. The per-window gap values are in `runs/ves24_cache/` and are not
  committed. `scripts/gap_flags.py` reruns them from the daily files.
- The gap is measured on raw fixes, before the cleaning filters (implied-speed outliers, bounding
  box). A fix that a filter later removes still counts as present here, so the flag can understate
  the silences in the cleaned track. It is a lower bound on the gap the resampler sees, and this is
  stated here.
- The rebuild in option 3 remains open. Until then, every result carries the gap sensitivity.
- The skew of `val_es` is a limit of this build. Early-stopping results are read as results on 106
  vessels, not on the population of the test split.
