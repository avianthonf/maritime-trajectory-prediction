# 0040. Transfer experiment rerun on the vessel-only split, locally on CPU with three seeds

- Status: Accepted
- Date: 2026-12-16

## Context

ADR 0016 defined the transfer experiment: a Transformer pretrained on cargo and tanker
training windows, then fine-tuned on 10% of passenger and HSC training windows, with a model
trained from scratch on the same 10% as the control. It was run at reduced scale (ADR 0025).
Its results came from build `b8df54efb1b3`, which splits windows rather than vessels, so a
vessel could be in both the training and the test windows. They are kept in
`reports/results/superseded/transfer/` and are not used. The report made no transfer claim
until the experiment was rerun on the vessel-only build `773ce47f2150` (ADR 0026).

Two constraints shape the rerun. Modal and other cloud GPUs are paid services and need
explicit approval (CLAUDE.md, section g), so the rerun is local. The reduced-scale training is
small: one epoch of the 100,000-window pretrain takes about 71 s on 3 threads, and the
fine-tune and scratch runs use about 9,300 windows. A single seed cannot show whether a
difference between arms is larger than the seed-to-seed spread.

## Options considered

1. **Modal T4 GPU runs.** Faster, but a paid service without approval for this run.
2. **Local CPU, one seed (seed 0).** Cheapest. It gives no spread, so an arm difference of a few
   tens of metres cannot be judged against noise.
3. **Local CPU, three seeds (0, 1, 2) per arm, same hyperparameters as ADR 0016 and 0025.**
   Nine training runs. Measured cost: about 23 minutes wall time for all nine on 3 threads,
   well under the four-hour budget, so the one-seed fallback was not needed.
4. **Keep the superseded build-`b8df54efb1b3` numbers.** Rejected: they leak vessels.

## Decision

Option 3. The transfer arms are trained locally on CPU on build `773ce47f2150` with the
ADR 0016 and ADR 0025 hyperparameters, for seeds 0, 1 and 2. The configs are in
`configs/ablations/transfer_v/` (run names `ves5_transfer_<arm>_s<seed>`) and
`configs/eval_transfer_v.yaml` (out dir `reports/results/transfer_v`). The evaluation uses the
passenger and HSC subset of calibration and test, as before.

No vessel may appear in both the source training windows and the target test windows.
`scripts/evaluate.py` asserts this before any restriction, through `check_no_leakage`, when
`source_ship_groups` is set (here cargo and tanker). Training windows of both the source and
the target groups are checked against target-test windows, so the fine-tune and scratch
windows are covered too.

The runs are started with `scripts/train.py`, not `scripts/run_ablations.py`. The runner only
accepts run names with the `abl_` prefix, and the brief asked for `ves5_` names. Renaming the
runs would have meant changing the runner for one experiment, so the nine commands are written
in the config headers instead.

## Why

The control (scratch) and fine-tune arms have to be compared under the same seeds. Three seeds
give a spread to compare against. The local CPU cost is small, so there is no reason to save
compute by dropping seeds. The vessel-overlap assertion sits in the evaluation path, not in a
one-off script, so any later transfer run is checked the same way.

## Results (build `773ce47f2150`, passenger and HSC subset)

Calibration: 11 vessels, 11,483 windows. Test: 24 vessels, 14,357 windows. Overlap check: 0
vessels shared. Full tables: `reports/results/transfer_v/RESULTS.md`, `summary.csv`,
`coverage.csv`, `sanity.json`.

- At +30 min, mean error: fine-tuned 2,570 ± 72 m, from scratch 2,576 ± 30 m, pretrain only
  3,174 ± 1 m, CV 3,264 m (mean ± sd over seeds; baselines are single runs).
- Fine-tuning and training from scratch differ by less than the seed spread at every horizon.
  This experiment does not show a transfer benefit.
- Sanity check 3 (conformal coverage within 5 points of nominal, at the 50% and 90% levels and all
  horizons) **fails**. The largest deviation is 14.4 points: stay still at +30 min and the 50%
  level, where conformal coverage is 35.6%. Stay still over-covers the 90% level instead (98.4%).
  Pretrain-only, CV and CTRV deviate by 9.5 to 10.7 points, and seeds 1 and 2 of the fine-tune
  and scratch arms by 5.4 to 6.4 points. The 5-point tolerance is fixed in
  `COVERAGE_TOLERANCE_PTS` and was not loosened. The check is not leakage: check 4 and the new
  assertion both pass.
- The pooled 90% coverage has a vessel-cluster CI (`coverage_by_group.csv`, group kind `all`).
  The nominal 90% lies inside the 95% CI for 22 of 27 transfer rows. The other five miss the CI by
  about one point, and stay still over-covers. So the subset's misses are mostly within sampling
  noise for 24 test vessels.

## Addendum: full-calibration sensitivity

The 11-vessel calibration set was a candidate cause, so the same models were re-scored with the
90% radius fitted on all seven ship groups (`calib_ship_groups`, 237 vessels, 108,553 windows).
The test set is still the passenger and HSC subset. Config `configs/eval_transfer_v_fullcalib.yaml`,
out dir `reports/results/transfer_v_fullcalib`. Point errors are unchanged, since calibration
only sets the region size.

- Check 3 still **fails**, now more widely. At 90%, pooled coverage is 57 to 60% for stay still,
  73 to 82% for CV and CTRV, and 78 to 88% for the transfer arms. The nominal 90% lies inside the
  vessel-cluster CI for 6 of 27 transfer rows.
- So the subset run's misses are not mainly a small-calibration effect. Radii fitted on other ship
  groups under-cover passenger and HSC, which violates the exchangeability conformal coverage
  needs. A calibration set from the target group, or a conditional method, is needed for a
  coverage claim on this subset.
- The subset calibration stays the primary result, because the full-calibration run does not pass
  the check either. Both are reported. The full-calibration results are in
  `reports/results/transfer_v_fullcalib/`.


## Consequences

- The transfer section of the report (8.3) and the transfer slide use these numbers. The
  claim is limited to "no measurable transfer benefit at this scale and this sample size".
- No coverage claim is made for this subset. Coverage does not pass the sanity check with either
  calibration set. Recalibrating on more ship groups does not fix it, so a coverage claim on
  passenger and HSC needs calibration on that group with more vessels, or a conditional method.
- The pretrained model is not converged: its best epoch is the last one (3 of 3) in all seeds.
  Fine-tuning and scratch stopped on patience in some seeds. Longer pretraining is a possible
  change, but it would need its own decision.
- Old `superseded/transfer/` results stay labelled as superseded, and the README there now
  points to this rerun.

## Update (2026-12-16): the superseded build did not share vessels

The Context above says build `b8df54efb1b3` "splits windows rather than vessels, so a vessel could be in both the training and the test windows". That is wrong. The config hash `b8df54efb1b3` is the default `vessel_date` split (ADR 0008). Its MMSI hash gives each vessel one group, and ADR 0026 and `tests/test_pipeline.py` pin the hash. The superseded ablation and transfer results were computed on data hash `9833a8b56777` from that build, so no vessel was in both train and test there. Option 4 is rejected for a different reason: that build discarded 51 % of windows and had 8 test vessels, so its numbers are not comparable with this build.
