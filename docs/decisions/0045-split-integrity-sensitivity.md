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
   median, using the previous fix position without extrapolation.

Fixing all three properly means rebuilding the dataset with an IMO-keyed split, a causal anchor
and a route-stratified test, then re-running and re-evaluating every deep model. The Modal ledger
(`docs/modal_costs.md`) records $16.63 of the $25 cap spent, and the converged seeds 1 and 2
($7.79) plus the v2 ablations ($4.40) would cost $12.19 more, against $8.37 left. The budget rule
in `docs/handoff.md` says to stop before passing the cap. The leaks are also small compared with
the error scale: the largest measured change is 9.1 m at the median (CV at 30 minutes), against
a 10-minute CV median of 96 m.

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

## Why

- **The ranking is unchanged on the measured quantities.** Removing the IMO twins moves the
  medians by at most 0.7 m (CV, GRU and the ensemble, 30 minutes). The causal anchor moves the
  CV median by +3.2, +6.1 and +9.1 m at 10, 20 and 30 minutes. At 10 minutes the GRU median is
  12.9 m above CV, which is larger than the 3.2 m CV shift. This is an inference for the deep
  models, which were not re-scored.
- **The cost is not justified by the effect.** The rebuild would take most of the remaining
  budget, and the expected change is small compared with the reported errors.
- **The sensitivities are reproducible.** `scripts/split_sensitivity.py` recomputes CV and
  stay-still with the pipeline anchor and reproduces `per_window_errors.npz` exactly (maximum
  difference 0.0 m for CV). That is the check that the causal numbers use the same method.
- **Route overlap is reported on two bases.** The brief's future-track match conditions on the
  realised future, so it overstates the with/without gap. The history-track match uses only the
  past and gives a smaller gap: GRU/CV mean ratio 0.847 with a shared route, 0.871 without, at
  30 minutes (`reports/results/split_sensitivity/shared_routes.csv`).

## Consequences

- Absolute errors in the report are optimistic by the measured CV shift: about 3 m at 10
  minutes and 9 m at 30 minutes at the median. The deep models use the same interpolated anchor,
  so they are probably optimistic in the same way. That is not measured.
- The deep-versus-CV ratios are read with the route-overlap result. Most test windows have a
  train window on the same route, so the generalisation claim is about the same routes, not new
  ones.
- The future-track route gap (0.813 with, 0.911 without) must not be quoted as an effect of
  route memorisation, because it selects on the outcome. Quote the history-track gap.
- The IMO check covers only vessels that report an IMO. Vessels without one are not checked.
- Future work, not done here: a causal rebuild with the anchor at the last fix, re-running the
  deep models on it, an IMO-keyed split, a route-disjoint test subset, and a later-month test
  (ADR 0026 already plans it).
