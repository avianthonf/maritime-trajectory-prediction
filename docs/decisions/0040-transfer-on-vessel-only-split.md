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
- Sanity check 3 (conformal coverage within 5 points of nominal) **fails**. The largest
  deviation is 14.4 points (stay still, 50% level). CV, CTRV and the pretrain arm deviate by
  9.5 to 10.7 points at the 50% level, and seeds 1 and 2 of the fine-tune and scratch arms by
  5.5 to 6.4 points. The cause is the small calibration set: the conformal radius is fitted on
  11 vessels, so the coverage error reflects vessel-to-vessel differences. This is not leakage,
  since check 4 and the new assertion both pass. The 5-point tolerance is fixed in
  `COVERAGE_TOLERANCE_PTS` and was not loosened.

## Consequences

- The transfer section of the report (8.3) and the transfer slide use these numbers. The
  claim is limited to "no measurable transfer benefit at this scale and this sample size".
- Coverage on this subset does not meet the sanity check. Any later use of the subset needs
  more calibration vessels, or a coverage method that does not rely on a single 11-vessel
  calibration set, before the coverage claim can be made.
- The pretrained model is not converged: its best epoch is the last one (3 of 3) in all seeds.
  Fine-tuning and scratch stopped on patience in some seeds. Longer pretraining is a possible
  change, but it would need its own decision.
- Old `superseded/transfer/` results stay labelled as superseded, and the README there now
  points to this rerun.
