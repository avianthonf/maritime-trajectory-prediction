# 0025. Ablation study: configs, runner and evaluation

- Status: Accepted
- Date: 2026-12-13

## Context

The report needs one answer per question: does the history length matter, do the static
vessel features help, which loss and which cell work best, how do the uncertainty variants
compare, and does pretraining on common vessel types help rarer ones (ADR 0016). Each answer
must be one config and one command, so the study can be re-run on the GPU path (ADR 0019) or
on this container without hand edits.

Compute is 4 cores and no GPU (`docs/environment.md`). The ablations therefore run at a fixed
reduced scale: `max_windows` 100000 with seed 0, 3 epochs, and 2 threads, which lets one run
finish in minutes. The scale is the same for every arm, so the arms are comparable with each
other. It is not the scale of the final models (ADR 0015).

The trainer already had `history_min` (ADR 0006) and `ship_groups` (ADR 0016), and the
evaluation already had `mc_samples` and conformal calibration (ADR 0011, 0012). Only the
missing pieces were added.

## Options considered

1. **One script per ablation.** Rejected: the settings would drift apart, and each script
   would repeat the trainer's defaults.
2. **Trainer overrides on the command line only** (`--set`). Rejected for the study: a study
   is easier to audit when each arm is a file under version control. `--set` stays available
   for one-off checks.
3. **One config per arm under `configs/ablations/`, a runner that trains them in order, and
   separate eval configs** (chosen). Each arm is a full YAML file. `scripts/run_ablations.py`
   calls `scripts/train.py` once per config and skips finished runs. `configs/eval_ablations.yaml`
   and `configs/eval_transfer.yaml` evaluate them, and the runner never evaluates.
4. **Ensemble members evaluated as separate rows and averaged by hand.** Rejected: the
   ensemble's calibration and coverage would not come from the same calibrator as the other
   rows. An ensemble entry is moment-matched inside the evaluation (see below).

## Decision

- **Keys added.** `train_fraction` (seeded subsample of the filtered train windows, applied
  after `ship_groups` and before `max_windows`). `init_from` (start a fresh run from another
  run's `best.pt`, loaded strictly). Evaluation `ship_groups` (restricts calibration and test
  together) and evaluation entries of `kind: ensemble` with `run_dirs`, moment-matched by
  `combine_ensemble`, the same combination as MC dropout.
- **Hashing.** `init_from` and `train_fraction` are hashed once set. While unset they are left
  out of the hash, so the hash of every earlier config is unchanged.
- **Transfer.** Pretrain on cargo and tanker windows; fine-tune on 10 % of passenger and HSC
  training windows (seed 0) from the pretrained weights; control is the same architecture
  trained from scratch on the same 10 %. The architecture is the Transformer (ADR 0010, 0024),
  as ADR 0016 specifies. The brief's "GRU unless noted" was read as not overriding ADR 0016.
  The pretrained input statistics are kept on fine-tuning, so the weights and their
  normalisation stay paired.
- **History length.** 10, 20 and the reference (full 30 minutes). The 30-minute arm is the
  reference itself, so no separate config is written.
- **Uncertainty.** Raw and conformal coverage come from the same evaluation (both columns are
  already written for every model), so they need no extra entry. MC dropout is
  `reference_mc20` with 20 samples. The 3-seed ensemble is `ensemble3`, built from
  `abl_reference`, `abl_seed1` and `abl_seed2`.
- **Runner.** A run is finished when its `summary.json` exists. An unfinished run resumes from
  `last.pt`. A run whose `init_from` names another ablation's `best.pt` runs after it.
  Its log is `runs/<name>/train.log`.
- **Transfer evaluation.** Passenger and HSC subset only, with the stay-still and CV baselines
  and the pretrained model scored without fine-tuning. Kalman is excluded, since its noise
  terms are fitted on the whole train split.

## Why

- The arms differ in one setting each from the reference, so a difference in the table is
  attributable to that setting.
- Writing each arm as a file makes the study reproducible without hand edits, and the config
  hash names the exact settings of every checkpoint.
- Restricting calibration and test together keeps the conformal radius on the same subset it
  is applied to. Fitting it on the whole calibration split would bias the subset's coverage.
- Ensembles and MC dropout are combined the same way, so their coverage rows are directly
  comparable.
- The fixed scale keeps the study within the CPU budget (`docs/environment.md`). The
  transfer fine-tune has 5,328 training windows, which is small; the report must say so.

## Consequences

- The reduced scale (100k windows, 3 epochs) is not the final scale. Differences between arms
  are measured at this scale only, and the report must say so.
- The HSC group has no windows in the processed `main` test split (HSC counts: train 6,210,
  validation 403, calibration 174, test 0; checked with the trainer's `ship_group` array). The
  passenger and HSC test set is therefore passenger only, and the transfer result is a
  passenger result. ADR 0016 changes the experiment only when HSC is absent from the data;
  HSC is present in train, so that condition does not hold, but the test-side gap needs a
  decision from the orchestrator (report the subset as passenger-only, or use other windows).
- A three-epoch fine-tune on 5,328 windows takes about 21 optimiser steps per epoch. The
  transfer comparison is therefore a comparison of short runs and may understate
  fine-tuning. Longer fine-tuning is a later decision, not part of this study.
- The MC dropout path had a bug for every batch after the first: the batches were cast to
  float64 and the GRU raised. It was found by the first multi-batch evaluation and fixed
  before any ablation was evaluated (`fix(predict)` commit). Earlier MC results do not exist.
- Ensembles cost one forward pass per member at evaluation.
