# 0008. Train, validation and test splits

- Status: Accepted
- Date: 2026-12-13

## Context

Windows overlap, and one vessel contributes many windows. A random window split would
put the same vessel in train and test. That leaks: research note 02 (section 5)
cites a 2026 leakage study that found vessel sharing between train and test lowers the
1-hour error of absolute-position models by 23-30 %
(<https://arxiv.org/abs/2609.25827>). `CLAUDE.md` (section h) requires that no vessel
appears in two splits, and that suspiciously good results are checked for leakage.
Time also matters: research note 04 (section 5.4) notes that season and traffic drift
change the error scale, so the test set should come after the training days.

## Options considered

1. **Random window split.** Leaks vessels and overlapping windows into test.
2. **Chronological split only.** Test vessels still appear in train. TrAISformer used a
   chronological split with 10 Mar, 20 Mar and 31 Mar boundaries
   (<https://arxiv.org/html/2109.03958v4>).
3. **Vessel split only.** Removes vessel leakage, but tests on the same days as
   training, so drift is not tested.
4. **Vessel and time split** (chosen). Vessels are assigned to groups, and days are
   assigned to periods. Test is both vessel-disjoint and later in time.

## Decision

- Vessels are assigned by a **stable hash of the MMSI** into 70 % train, 15 % validation
  and 15 % test groups.
- Days 1-18 are train, 19-22 validation and 23-28 test. The pilot uses days 1-4 for
  train, 5 for validation and 6-7 for test.
- Train set = train vessels on train days. Validation set = validation vessels on
  validation days. Test set = test vessels on test days.
- The validation set is split by vessel hash into two halves: one for early stopping and
  one for conformal calibration (ADR 0012).
- No vessel may appear in two splits. This is asserted in the tests and in the pipeline.

## Why

- Vessel-disjoint splits remove the leakage the literature reports. Time-separated test
  days test drift as well.
- A hash keeps the assignment stable when the data grows, and it is reproducible without
  storing lists.
- The calibration half is vessel-disjoint from the test set, which the coverage guarantee
  in ADR 0012 needs.

## Consequences

- Less data is available for each split. With few vessels, the hash will not give exact
  70/15/15 proportions. The report gives the vessel and window counts for every split.
- The pilot test set (days 6-7) is too small for results. It is used only to check the
  pipeline.
- The test period is at the end of March, so results reflect late-March traffic only.
  The report says so.
- The vessel-level bootstrap in ADR 0013 uses the same vessel groups.
