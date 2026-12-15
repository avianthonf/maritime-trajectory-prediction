# 0046. Past-only manoeuvre label for the breakdowns and conditional coverage

- Status: Accepted
- Date: 2026-12-16

## Context

The breakdowns of Section 7.4 split the test windows into straight and manoeuvring, with the label
of ADR 0013: the absolute change of course between the first and last 1-minute segment of the
future 30-minute track, above 20 degrees. The label is set from the target, so it selects on the
outcome. A window is "manoeuvring" because its own future track turns, and a window whose future
is noisy is labelled that way too.

Two measured effects follow (VES-24, VES-25; `reports/results/manoeuvre_v2/`):

- At anchor speed below 3 kn, 58.3% of the 21,635 test windows are labelled manoeuvring by the
  future label. At that speed GPS jitter, not steering, moves the fixes.
- The future label gives 108.8% of the ensemble's +30 minute mean gain to manoeuvring windows, and
  −8.8% to straight ones. Past turns of 90 degrees or more (the 5-fix past label) are 8.0% of
  windows and hold 42 to 45% of the gain at +10 to +30 minutes, so the outcome, not the history,
  drives the split.

The consequence for coverage is large. The ensemble's 90% split region (ADR 0012) covers 75.2% of
future-labelled manoeuvring windows at +30 minutes (vessel CI 72.9 to 77.2), and ADR 0038 treats
that as a real limit of the region. Part of that gap is the label: a region calibrated on all
windows cannot cover a group chosen by its own large errors.

## Options considered

1. **Keep the future label and add a caveat.** Cheap, but the 108.8% share and the 75% coverage
   would still be read as properties of turning vessels.
2. **Replace the future label by a past-only label, and keep the old one as a labelled analysis
   column.** The past label uses only the history. Its slow class is separate, so GPS jitter at low
   speed is not called manoeuvring.
3. **Recalibrate the regions on the past label.** This changes the production region, so it is a
   separate decision that VES-7 already tested (ADR 0038). It is not made here.

## Decision

Option 2. `aistraj.eval.metrics.past_manoeuvre_labels` labels each window "slow" when the median
history SOG is below 3 kn. Otherwise it labels "manoeuvring" when the course change over the
history is above 20 degrees, and "straight" if not. The course change compares the displacement of
the first 5 history fixes with that of the last 5 (`past_heading_change_deg`), so each side averages
four minutes of motion. The future label stays in `evaluate.py` and in `breakdown_manoeuvre.csv`,
so the committed v5 outputs are unchanged. Breakdowns that are read as steering behaviour use the
past label.

## Why

The past label does not select on the outcome, and its slow class removes the speed range where the
future label was mostly noise. The check on the test split (`scripts/manoeuvre_breakdown.py`,
vessel-cluster CIs) gives the following for the ensemble at +30 minutes:

- Past-manoeuvring windows: 41,561 windows, 414 vessels, mean 2,240 m against CV's 3,168 m. The
  median difference from CV is −435 m [−712, −222].
- Past-straight windows: 99,105 windows, mean 1,503 m against CV's 1,579 m, and median +22 m [9, 40].
  The median gap against CV is real on straight windows, at every horizon.
- Slow windows: 17,258 windows, 240 vessels. At +10 minutes the ensemble's mean is 31 m below CV
  [−60, −13] and its median 2 m above [−9, +8].
- Coverage of the production region on past-manoeuvring windows: 86.7, 88.5 and 88.9% at +10,
  +20 and +30 minutes (CIs include 90% at +20 and +30). On past-straight windows 90.8, 90.6 and 89.9%.

The past label does not remove the gap, and it shrinks the turning under-coverage from 15 points to
about one. Both claims are stated in Section 7.4 and in Section 9.2.

## Consequences

- The breakdown table in Section 7.4 has both labels. The future label is marked as an analysis
  label that uses the outcome, and no new claim rests on it.
- The VES-7 candidate study (ADR 0038) was selected under the future label. Its conclusions hold for
  that label and are not rerun. The statement that no past-only region reaches 90% on manoeuvring
  windows at +30 minutes is qualified accordingly.
- The past label has a 20-degree threshold, the same as the future label, and a 3 kn slow cut. These
  are not tuned on the test split. Sensitivity to the 15 and 45 degree bins is in
  `reports/results/manoeuvre_v2/gain_concentration.csv`.
- `scripts/manoeuvre_breakdown.py` must be rerun on any change to the history features or the
  per-window errors.
