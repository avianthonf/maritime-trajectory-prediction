# 0015. Compute plan

- Status: Accepted
- Date: 2026-12-13

## Context

The container has 4 vCPU, 15 GiB RAM with no swap, about 58 GB of free disk, and no GPU
(`docs/environment.md`). The data plan (ADR 0003) gives 28 days of DMA data for the main run
and 7 for the pilot. The budgets in `docs/environment.md` are: raw data at most 20 GB, peak
processing RAM under about 4 GB, a training run at most about 60 min on CPU, and a run
estimated above about 2 h moves to the GPU path. `CLAUDE.md` (section g) forbids paid
services, such as paid Kaggle tiers, Modal or cloud GPUs, without the user's approval.

## Options considered

1. **CPU only, with budgets** (chosen). Pilot first, then the 28-day run, with per-run
   budgets and a documented cut when a budget is exceeded.
2. **Cut the data at the start** to a few days. Makes every run fast, but gives too little
   data for the vessel-disjoint splits in ADR 0008 and for the uncertainty calibration.
3. **GPU now.** Would need a paid service or a different machine, and the user's approval.
   Not chosen. The GPU path is documented in `docs/gpu.md` for later, as in
   `docs/environment.md`.
4. **Pilot only.** Enough to test the pipeline, not enough for results. Rejected as a final
   setting.

## Decision

- Pilot: 7 days, for the pipeline and a smoke training run.
- Main: 28 days (ADR 0003).
- Budget: at most **60 min per training run**, with `torch.set_num_threads` read from
  `nproc` (4 here).
- If a run is estimated to exceed the budget, the training windows are cut by a seeded
  subsample, and the cut is recorded in the run's config and in the report.
- A run estimated above **2 h** on CPU is not run here. It moves to the GPU path in
  `docs/gpu.md`, and that move needs its own ADR.
- The GPU path is prepared in `docs/gpu.md` with a larger data slice: Jan-Mar 2024 daily
  archives (`aisdk-YYYY-MM-DD.zip`) and the full TrAISformer box. It is not run without approval.

## Why

- The 60 min and 2 h limits come from the measured core count and the absence of a GPU
  (`docs/environment.md`). They keep the CPU work inside the session time.
- Subsampling a seeded set of windows is cheaper to explain than cutting epochs silently, and
  it keeps the run resumable.
- The plan respects `CLAUDE.md` section g: no paid service without approval.

## Consequences

- The model size limit in `docs/environment.md` (about 1 M parameters) is looser than ADR 0010
  (about 0.5 M). ADR 0010 is the tighter rule and is the one in force.
- Per-epoch time for each model is not measured yet. The first benchmark sets the cut, and the
  result is recorded in the run's config.
- Results on subsampled training data are reported as such. They are not compared with
  full-data runs without saying so.
