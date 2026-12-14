# 0032. Converged training on Modal and the ablation recipe

- Status: Accepted
- Date: 2026-12-14

## Context

The CPU container has no GPU and a budget of about 60 minutes per training run (ADR 0015,
`docs/environment.md`). Converged training of the five deep models on the full vessel-split
training set does not fit that budget. ADR 0019 prepared a GPU path with Kaggle first and Modal
as the alternative. `docs/gpu.md` and `docs/handoff.md` say Modal is the route for the
converged runs, with a hard project cap of $25 (of $30 free credit) and a cost ledger.

Measured so far (cost ledger in `docs/modal_costs.md`, on branch
`claude/festive-clarke-hhc2bb`; not yet on `main`):

- **Pilot GRU learning-rate and batch sweep** on a Modal T4, 5 jobs, 15 epochs each, pilot
  build. Batch 256 or 1024 with learning rate 1e-3, 2e-3 or 4e-3. The best validation ADE was
  665 to 680 m for all five. That spread is within the noise of the 2,949-window pilot
  validation set. The team kept batch 256 and learning rate 1e-3. Cost $0.33.
- **Runner smoke test**: 24.6 s per epoch on the pilot build (106k windows, 373,925 parameters).
- **Profiling of the training step**: iterating the DataLoader alone, with no model, took 0.6 s
  per pilot epoch, against 24.6 s for a full GPU epoch. The 30-step autoregressive decoder loop
  is the cost, so a faster data loader is not worth building. (The separate profiling run on
  Modal failed at container start and is not the source of these numbers.)

The vessel-split training set is the full build with 800,052 windows and 1,808 vessels, build
hash `773ce47f2150`. The counts are from the build's `meta.json`.

## Options considered

1. **Kaggle free GPU**: a weekly GPU quota and 12-hour sessions. Notebook sessions need a person
   to keep them running, so runs are not unattended. The quota size changes over time; see
  the docs. Link:
   <https://www.kaggle.com/docs/notebooks>
2. **Google Colab free GPU**: free access in an interactive notebook. No scripted batch
   execution in this setup, so it does not suit many runs with resume. Link:
   <https://colab.research.google.com/>
3. **Modal T4, L4 or A10G**: scripted runs, a volume for checkpoints, and a timeout on every
   function. Prices used in the estimator: T4 $0.59/h, L4 $0.80/h, A10G $1.10/h. Link:
   <https://modal.com/pricing>
4. **CPU only**: no cost, but too slow for converged runs (`docs/environment.md`).

## Decision

Run the converged training on a Modal T4 with `scripts/modal_train.py`, and run the ablations
on the same T4 with a reduced recipe. Both use the vessel-split build `773ce47f2150`.

**Converged recipe (main table).** Full training set (800,052 windows). Early stopping on
validation ADE (`val_es`) with patience 8. A 150-minute Modal timeout. The script sets
`max_minutes` to 145 so the trainer stops itself before the timeout. The checkpoint is written to
the Modal Volume after every epoch, and the Volume is committed every 5 minutes. A timed-out run
resumes when the same jobs file is run again. Five jobs, seed 0, one per deep model: GRU, LSTM,
Transformer, TCN and GRU+MDN. The jobs are in `configs/sweeps/main_seed0.yaml` on branch
`claude/festive-clarke-hhc2bb`.

**Ablation recipe.** 300,000 training windows (a seeded subsample), 20 epochs with warm-up and
cosine decay, patience 8, and a 50-minute timeout. Seven arms, three seeds each (0, 1, 2), 21
jobs: `reference`, `history10`, `history20`, `nostatic`, `loss_nll`, `loss_mse`, `loss_beta_nll`.
The jobs are in `configs/sweeps/ablations_v2.yaml` on the same branch. Each arm changes one thing
against `reference` (ADR 0025). Results are reported as paired differences from the reference
arm, matched by seed.

**Cost plan (upper bounds, GPU price times timeout).**

| Batch | Jobs | Timeout | Estimate |
|---|---|---|---|
| Converged, seed 0 | 5 | 150 min | 5 × 2.5 h × $0.59/h = $7.38 |
| Ablations v2 | 21 | 50 min | 21 × 0.833 h × $0.59/h = $10.33 |
| Pilot sweep (actual) | 5 | 20 min | $0.33 |

The ledger running total with both open estimates is $18.06, under the $25 cap.

## Why

- Modal gives scripted runs, a volume for resume, and a timeout on every job. Kaggle and Colab
  need a person to keep sessions running, so they cannot finish a batch of jobs unattended.
- The T4 is the cheapest GPU that has done the job so far. The pilot used it without errors.
  The L4 and A10G cost more per hour and no measurement shows they are faster enough to pay off.
- The pilot sweep showed that the learning rate and batch size make no measurable difference at
  this scale. Keeping batch 256 and learning rate 1e-3 avoids a larger sweep that would spend
  budget without a clear result.
- Ablations use a 300,000-window subsample and 20 epochs. Twenty-one full-size runs would exceed
  the $25 cap (stated in the brief; no full-size estimate is in the ledger). Paired differences
  over three seeds keep the comparison fair within the ablation set.
- The cost is traded for scale. The ablation numbers are not on the same footing as the main
  table. They must be read as differences from their own reference arm.

## Consequences

- **One seed for the main table.** Seeds 1 and 2 for the five deep models would add
  10 × 2.5 h × $0.59/h = $14.75 at the upper bound. The planned total would then be $32.81, above
  the cap. The measured cost of the first batch will show whether they fit. Until then the main
  table rests on seed 0.
- **Ablation numbers are not comparable with the main table.** They use the subsample and 20
  epochs. Report them as paired differences with their own reference arm (ADR 0025).
- **Hard cap.** Stop and report if the running total plus the next estimate would pass $25
  (`docs/modal_costs.md`). Never add a card or change billing.
- **Every run is logged** in `docs/modal_costs.md` before it starts (estimate) and after it ends
  (actual, from the Modal dashboard or CLI).
- **Resume.** A run that hits its timeout must be restarted with the same jobs file. Checkpoints
  are keyed by config hash. Check the Volume before starting a new job for the same name.
- **ADR 0019 is narrowed.** Kaggle stays documented as a fallback. Modal is the route for the
  converged and ablation runs. ADR 0019 stays Accepted; this ADR
  narrows it, and its index row says so.
- **Not yet measured.** No converged run had finished when this ADR was written, so no
  result in it is a model score.
