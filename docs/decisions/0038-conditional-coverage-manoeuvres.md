# 0038. Conditional coverage for manoeuvring windows: keep the split region and document the limit

- Status: Accepted
- Date: 2026-12-15

## Context

The ensemble's 90% split conformal region (ADR 0012, method M0) covers 75.2% of manoeuvring
windows at +30 minutes (95% vessel-cluster CI 72.9 to 77.2). Straight windows are covered at
97.3% (96.4 to 97.9). A window is manoeuvring when the absolute change in course over the
future 30 minutes is above 20 degrees (ADR 0013). Marginal coverage is near nominal, so the gap
does not show in the overall numbers. Sources: `reports/results/conditional_coverage.csv` and
`reports/report.md`, Section 7.3.

Mondrian conformal by ship group (ADR 0029) does not close the gap. Its manoeuvring coverage at
+30 minutes is 74.7%. An earlier draft of Section 9.6 of the report named a Mondrian partition by
manoeuvre as the next step; commit 49e6704 removed that. VES-7 asked whether a region built from
information available at forecast time can close the gap.

The manoeuvre label is a property of the future, because it depends on the next 30 minutes. A
region conditioned on it cannot be applied at forecast time. What is available is the past. Two
checks were made on calibration data:

- The past course change over the last 10 minutes separates the future manoeuvre label with an
  AUC of 0.660 (`reports/results/conditional_coverage_meta.json`, `separation_calib.auc`).
- A learned difficulty model, fitted on past-only features and the model's own spread, reaches
  held-out AUCs of 0.652, 0.625 and 0.600 (`difficulty.heldout_auc_manoeuvring`).

Past information separates turning from straight windows only weakly.

The study ran in three rounds, all on the same calibration and test split.

- **Round 1** (M0 to M4) was fitted on calibration only. Its test result was read once. The rule
  picked M2b (`selected` in the meta file at commit e992e7f).
- **Round 2** (M5, M5M1, M6, M6b) was added after round 1's test result had been read. The same
  rule, applied with these candidates added, picked M5M1. Its test result was read once. The
  round 1 candidates were reproduced exactly: the round-2 meta at commit 3a4b23b reports 90 rows
  with maximum difference 0.0 (`round1_reproduction`).
- **Round 3** added coverage by past-turn bin on test (`group_kind` = `past_turn`), after the
  round 2 test read. No selection uses these rows. The round-3 meta reports a reproduction of 180
  rows, with maximum difference 0.0, against an earlier uncommitted round-3 run. So the test set
  was evaluated more than once in round 3. The meta file does not name its reference.
- `git_dirty` is true in the metas of all three rounds (e992e7f, 3a4b23b and the round-3 meta).
  The round-3 result files were rewritten during the run. The commit named in a meta does not by
  itself show that the run used clean code.

The selection rule was written and committed before the first test read (2a44f0a, before the
round 1 results in e992e7f). The candidate set was extended after round 1's test read, and the
same rule was then applied again. It is applied to held-out calibration results only (`apply_selection_rule` in `src/aistraj/eval/conditional.py`, and the
docstring of `scripts/conditional_coverage.py`). Calibration is split into two vessel halves
(seed 0), each half is fitted and scored on the other, and the results are averaged. The
criterion is the worst |coverage - 0.9| over {manoeuvring, straight} x {+10, +20, +30} minutes. A
candidate is eligible if its overall 0.9 coverage is within 2 points at every horizon. Candidates
within 0.5 points of the best criterion are tied, and the tie is broken by the smaller median 0.9
area at +30 minutes.

## Options considered

1. **Adopt the rule's pick, M5M1.** This is the pooled 9-component mixture highest-density region
   with past-turn bins. Links: [selection results](../../reports/results/conditional_coverage_selection.csv),
   [mixture code](../../src/aistraj/eval/mixture.py). Not adopted; see Why.
2. **Keep M0, the global split region, and document the limit.** Method: ADR 0012. Reported in
   [`reports/report.md`](../../reports/report.md), Section 7.3. **Chosen.**
3. **Adopt M1, Mondrian on past-turn bins, as the headline method.** Links:
   [`MondrianCalibrator`](../../src/aistraj/eval/conformal.py), and the past-turn labels in
   [`conditional.py`](../../src/aistraj/eval/conditional.py) (`past_turn_labels`,
   `past_turn_bins`). Available as an option; not the headline. See Why.
4. **Adopt M6, the learned difficulty normaliser.** Link:
   [`difficulty.py`](../../src/aistraj/eval/difficulty.py). Rejected. Its overall 0.9 coverage is
   89.0% at +10 and at +20 minutes, and its manoeuvring coverage at +30 minutes is 75.0%. Its
   median area is smaller (22.1 km² at +30, against 28.7 km² for M0), but the difference is in
   area, not coverage.
5. **Retrain the MDN with more components or heavier tails on Modal (approach 4).** Not run.
   Modal spend is unchanged at $16.63 of the $25 cap (`docs/handoff.md`, Modal budget).

## Decision

Production keeps M0, the global split conformal region. The rule's pick, M5M1, is not adopted,
and this overrides the tie-break pick. M1 (past-turn bins) stays available for users who want
calibration conditional on observable state. It is not used in the main evaluation.

## Why

- **The rule's pick does not improve coverage where it matters.** On manoeuvring windows, M5M1
  covers 77.7, 76.6 and 75.2% at +10, +20 and +30 minutes. M0 covers 79.5, 77.4 and 75.2%. M5M1
  is lower at the two shorter horizons and equal at +30. On straight windows it covers 94.5, 96.1
  and 96.9%, against 94.9, 96.6 and 97.3% for M0. Its overall 0.9 coverage at +10 minutes is
  88.9%, against 89.7% for M0. Its only gain is the median 0.9 area at +30 minutes over all
  windows: 26.4 km², against 28.7 km² for M0 (`area_median_km2` in
  `reports/results/conditional_coverage.csv`). That area is a Monte Carlo estimate on a fixed
  subsample of 20,000 windows per split with 500 samples per window (meta file, `mixture.area`).
- **The differences are not statistically resolved.** The seven candidates in the tie set have
  held-out criterion values from 15.03 to 15.42 points. The test intervals of the three
  candidates below overlap. The manoeuvring 0.9 coverage at +30 minutes is 75.2% (72.9 to 77.2)
  for M0, 75.2% (72.7 to 77.6) for M5M1 and 75.0% (72.5 to 77.3) for M6.
- **No candidate closes the gap, so the rule separates candidates by about half a point.** Every
  candidate has a criterion value between 15.03 and 16.61 points, which is about the size of the
  manoeuvring gap at +30 minutes. The tie-break decides the pick. The tie-break compares areas
  from different estimators: M5 and M5M1 areas are Monte Carlo medians over a 20,000-window
  subsample per split, while the other candidates use all windows.
- **The override is a judgement, not a rule outcome.** The rule chooses a candidate on
  calibration. It does not say whether the pick is adopted. The study was meant to adopt the pick
  only if it improved on M0 on test, but that condition was not written down before the round 2
  test read. M5M1 does not meet that condition: it is no better than M0 on manoeuvring coverage,
  and it is lower on overall and straight coverage at +10 minutes.
- **Past information cannot give conditional coverage on a future event.** The past course change
  gives an AUC of 0.660 for the future manoeuvre label, and the learned difficulty gives 0.600 to
  0.652. A region built on past information separates the two kinds of window only weakly. The
  data do not support a claim that manoeuvring windows can reach 90% at +30 minutes from
  information available at forecast time.
- **M1 is not adopted as the headline method.** The past-turn bin analysis was added in round 3,
  after the round 2 test result was read. At 0.9, the two lower past-turn bins are within one
  point of 90% at +10, +20 and +30 minutes under M1. The lowest bin (below 1.1 degrees) covers
  90.2, 90.6 and 90.3%, and the middle bin (1.1 to 5.5 degrees) covers 90.4, 91.0 and 90.3%. Under
  M0 the lowest bin covers 92.1, 91.4 and 90.5%. In the top bin (at least 5.5 degrees, where 50.8% of windows are manoeuvring), M0
  covers 86.5, 88.5 and 89.0% at 0.9, and M1 covers 88.4, 88.8 and 88.9%. The top-bin change is
  1.9 points at +10 minutes and under 0.3 points at +20 and +30. M1 still covers 1.1 to 1.6 points
  below 90% in the top bin, and its +10 minute interval excludes 90%. At 0.5 the effect is larger.
  In the top bin M0 covers 38.0 to 39.5%, and M1 covers 47.3 to 49.6%. Adopting M1 as the headline
  method would change every downstream number in Sections 7 and 8, for a small gain at 0.9. So M1
  is documented as an option, not made the default.
- **Approach 4 was not run.** The pooled mixture region (M5) already uses the shape of the
  mixture, and it does not help. So the limit lies in the information in the past, not in the
  output head. A retrain with more components or heavier tails would test the head again.

## Consequences

- No production code or number changes. Sections 7.1 to 7.9 of the report keep M0, ACI and
  Mondrian by ship group as before.
- VES-7's acceptance test has two parts: manoeuvring 0.9 coverage within a few points of 90%, and
  straight windows no longer above 95%. Neither part is met. Manoeuvring 0.9 coverage is 75.2% at
  +30 minutes. The straight ceiling: on test at the 90% level, straight coverage at +20 and +30
  minutes is above 95% for each of the seven methods evaluated on test. M0 covers 96.6 and 97.3%,
  M5M1 covers 96.1 and 96.9%, and M6 covers 95.6 and 97.1%. At +10 minutes straight coverage is
  93.5 to 94.9%. The issue is closed as a documented limitation, not as fixed. The issue tracker
  is outside this repository, so its status is not checked here.
- A partition by the manoeuvre label can be built on calibration data, but it cannot be applied
  at forecast time, because the label is not known then.
- M6's thresholds were fitted on one calibration vessel half (about half the calibration windows),
  so M6 is not like-for-like with M0.
- Known issue: the ship-group code vocabulary in `scripts/conditional_coverage.py` is built from
  the calibration and test ship-group codes together. It leaks no outcome, but it should be built
  from calibration only. It is not changed here, because changing it would need another test
  evaluation.
- Commit bodies 429bb5e and ce993c9 overstate M1. 429bb5e says the top bin "stays just below
  nominal", and ce993c9 calls it "the positive result". The numbers in this ADR are authoritative.
- The option is documented with `past_turn_labels(feature, edges)` (or `past_turn_bins` on the
  history) and `MondrianCalibrator(by=...)`, fitted with those labels. `MondrianCalibrator` has no
  `past_turn_bins` argument. Its `by` argument names a label set that is passed to `fit`. The
  edges are the full-calibration tertiles, 1.07 and 5.46 degrees (meta file, `past_turn_bins`).
- The test windows have now been read in three rounds, and round 3 evaluated them twice (see
  Context). Any further candidate must be selected on calibration only and read on test once. A new comparison on the same test windows is a further
  look at the same data.
- The M5 and M6 areas are estimates. M5 uses the Monte Carlo subsample described above. M6's area
  scales with the squared radius (meta file, `difficulty.area`). Read them with the coverage
  rows, not alone.
- The selection differences are small and not resolved (see Why). Do not present M5M1 or M6 as
  an improvement over M0.
