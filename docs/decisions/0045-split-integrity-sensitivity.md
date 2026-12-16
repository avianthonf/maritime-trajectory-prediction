# 0045. Split-integrity sensitivity: report three sensitivities, do not rebuild now

- Status: Accepted
- Date: 2026-12-15

## Context

The split-integrity audit of build `773ce47f2150` (`docs/eda/03-split-integrity-leakage.md`)
confirmed that no MMSI is shared between splits (ADR 0026), and found three partial leaks that
the reported tables do not measure.

1. **IMO twins.** Two physical vessels each carry two MMSIs, one in test and one in calib or
   train. They are 371 of 157,924 test windows (0.23%).
2. **Shared routes.** Most test windows have a train window on the same route. The audit used
   a history-track match, which gave 67.6% of a 20,000-window sample.
3. **Non-causal anchor.** The resampler interpolates across the next raw fix, so the anchor at
   t0 uses a later fix (ADR 0005). The audit estimated a CV shift of about 7 to 11 m at the
   median, using the previous fix's position and its course and speed, without extrapolation to
   t0. The sensitivity extrapolates, so its figures are smaller.

Fixing all three properly means rebuilding the dataset with an IMO-keyed split, a causal anchor
and a route-stratified test, then re-running and re-evaluating every deep model. The Modal ledger
(`docs/modal_costs.md`) records $16.63 of the $25 cap spent, and the converged seeds 1 and 2
($7.79) plus the v2 ablations ($4.40) would cost $12.19 to repeat, against $8.37 left. The budget
rule in `docs/handoff.md` says to stop before passing the cap. The leaks are also small compared
with the error scale. The largest causal shift is for CV at 30 minutes, 9.1 m at the median.
Without the IMO twins, stay-still changes by -10.9 m at 30 minutes, and CV, GRU and the ensemble
change by at most 0.7 m at any horizon. Against a 10-minute CV median of 96 m, these are small.

## Options considered

1. **Rebuild now.** Key the split on IMO, make the anchor causal, add a route-disjoint test
   subset, and re-run and re-evaluate all deep models. Cost: a rebuild, the converged seeds and
   the ablations, which exceed the remaining Modal budget (`docs/modal_costs.md`).
2. **Measure and report the three sensitivities, keep the build** (chosen). The sensitivities
   are computed from the frozen split, the daily cleaned fixes and the committed per-window
   errors, with no deep-model run. The tables are in `reports/results/split_sensitivity/`, and
   the report discloses them in Section 10.4.
3. **Disclose in words only.** Name the leaks without numbers. This leaves the reader unable to
   judge their size, so it is rejected.

## Decision

Keep build `773ce47f2150` and its reported numbers. Measure each leak with
`scripts/split_sensitivity.py`, commit the resulting CSVs and disclose the sensitivities in the
report. Do not rebuild the dataset or re-run the deep models in this change.

`scripts/causal_anchor_shift.py` writes `reports/results/causal_anchor/` (`shift_summary.csv`, `ranking.csv`, `meta.json`) for the causal-anchor rescoring in the addendum.

## Why

- **The ranking is unlikely to change on the measured quantities, but this is an inference.**
  Removing the IMO twins moves the CV, GRU and ensemble medians by at most 0.7 m. The causal anchor
  moves the CV median by +3.2, +6.1 and +9.1 m at 10, 20 and 30 minutes. Almost all of that shift
  comes from the course and speed at t0: the position alone moves CV by +0.05, +0.09 and +0.63 m,
  and the course and speed alone by +3.08, +5.86 and +8.66 m. At 10 minutes the GRU median is
  12.9 m above CV, which is larger than the 3.2 m CV shift. The deep models were not re-scored, so
  this is not measured for them.
- **The cost is not justified by the effect.** The rebuild would take most of the remaining
  budget, and the expected change is small compared with the reported errors.
- **The sensitivities are reproducible.** `scripts/split_sensitivity.py` recomputes CV and
  stay-still with the pipeline anchor and reproduces `per_window_errors.npz` exactly (maximum
  difference 0.0 m for CV). That is the check that the causal numbers use the same method.
- **Route overlap is reported on two bases.** The brief's future-track match conditions on the
  realised future, so it overstates the with/without gap. The history-track match uses only the
  past (indices 0 to 28) and gives a smaller gap: GRU/CV mean ratio 0.848 with a shared route,
  0.870 without, at 30 minutes (`reports/results/split_sensitivity/shared_routes.csv`). The
  six-point match moves the future-track share by about 0.9 points (68.0% on six points, 68.9% on
  all 30).

## Consequences

- Absolute CV errors in the report may be optimistic by the measured shift: about 3 m at 10
  minutes and 9 m at 30 minutes at the median. The deep models use the same interpolated anchor,
  so they may be optimistic in the same way. That is not measured.
- The 201 windows excluded from the causal rows (0.13%) are not a random subset. They come from 18
  MMSIs, all have a causal fix with no course, and their pipeline SOG has a median of 0 kn. Their
  CV 30-minute median is 129.6 m, against 739.2 m for the scored windows. The causal numbers
  describe the moving windows, and they are not a sample of the whole test set.
- The deep-versus-CV ratios are read with the route-overlap result. Most test windows have a
  train window on the same route, so the generalisation claim is about the same routes, not new
  ones.
- The future-track route gap (0.813 with, 0.911 without) must not be quoted as an effect of
  route memorisation, because it selects on the outcome. Quote the history-track gap.
- The IMO check covers only vessels that report an IMO. Vessels without one are not checked.
- Future work, not done here: a causal rebuild with the anchor at the last fix, re-running the
  deep models on it, an IMO-keyed split, a route-disjoint test subset, and a later-month test
  (ADR 0026 already plans it).

## Addendum (VES-26): causal rescoring of the deep models, full-test route novelty, IMO check

Date: 2026-12-16. This extends the decision above. The decision to keep build `773ce47f2150` and
not to retrain stands. The addendum adds three things.

1. **Causal build and rescoring of the deep models.** `resample.causal_anchor` (default `false`,
   not hashed while off) builds the history and the anchor from fixes at or before each grid time,
   dead-reckoned to it. The future targets keep the interpolated positions. The causal build
   `7d76105076dd` (`configs/data_causal_anchor.yaml`) covers the 28 days of March with the same
   split. Its test set has 157,756 windows, against 157,924 in the main build. Every checkpoint and
   baseline is scored on it with causal calibration (`configs/eval_causal_anchor.yaml`,
   `runs/eval_causal_anchor`). The models were trained on non-causal anchors and were not retrained,
   so the shift is the effect of the input change only. Paired on (mmsi, t0), 157,620 windows match.
   The mean CV shift is +7.8, +10.6 and +12.3 m at 10, 20 and 30 minutes (vessel-cluster intervals
   in `reports/results/causal_anchor/shift_summary.csv`). The median CV shift is +3.4, +6.3 and +8.7 m,
   which agrees with the sensitivity above. The ensemble's median shifts by +3.6, +6.3 and +8.9 m. The
   GRU's shifts by +3.2, +5.8 and +9.1 m. Stay-still moves by under 0.3 m, so the shift is the
   motion at t0 and not the position. The ranking holds: the ensemble is first at +10 and +30
   minutes, and the Kendall tau between the causal and non-causal orders is 0.96 at +10 minutes and
   1.0 at +20 and +30 (`ranking.csv`). The audit's 11 m estimate for CV (95 to 106 m) did not
   extrapolate to t0, which the sensitivity does, so the smaller shift is the one to quote.
2. **Route novelty on the full test set.** `scripts/route_novelty.py` and
   `aistraj.eval.route_novelty` flag all 157,924 test windows (66.9%, from 409 vessels) with a
   training window within 1 km and 300 m RMS over six track points. The deep-to-CV mean-error ratio
   is smaller on flagged windows at +10 and +20 minutes (ensemble 0.854 against 0.917, and 0.842
   against 0.880), and equal at +30 minutes (0.840 on both). Results are in
   `reports/results/route_novelty/`. The flags are a property of the test set against the training
   set and do not change any split.
3. **IMO check.** `check_no_leakage` takes an optional `imo` array and warns when one IMO spans two
   splits under different MMSIs. The pipeline does not pass IMO because windows do not carry it, so
   the built data are unaffected. The two twin pairs are still in the build. The headline results
   with their two test MMSIs dropped differ by under 2 m at every horizon
   (`reports/results/route_novelty/subset_summary.csv`, subset `all_minus_imo_twins`).

**Consequences.** The causal rescoring is a sensitivity, not a new model. A causally trained model
is still not measured. The route flags and the twin subset are reported beside the headline numbers,
not used to choose them.

## Update (2026-12-16): figures taken from `shift_summary.csv`

The Context and Why sections above quote an earlier estimate. The figures to use are in `reports/results/causal_anchor/shift_summary.csv`, which the addendum already cites:

- CV median shift from the causal anchor: +3.41, +6.27 and +8.71 m at 10, 20 and 30 minutes (95% CI 2.9 to 4.2, 5.0 to 8.2, and 6.2 to 11.8 m). The Context figure of 9.1 m at 30 minutes and the Why figures of +3.2, +6.1 and +9.1 m are superseded.
- The Why section says the deep models were not re-scored. That was true when it was written. The addendum rescored them: `shift_summary.csv` has rows for gru, lstm, transformer, tcn, gru_mdn and ensemble.
- Deep-model median shifts across the six models and three horizons: +3.21 to +12.93 m. Deep-model mean shifts: +6.41 to +11.90 m. CV mean shifts: +7.78 to +12.34 m.
