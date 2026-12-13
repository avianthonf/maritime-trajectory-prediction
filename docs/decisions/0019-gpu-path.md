# 0019. GPU path

- Status: Accepted
- Date: 2026-12-13

## Context

The container has 4 vCPU, 15 GiB RAM, no swap and no GPU (`docs/environment.md`). ADR 0015
caps a CPU training run at about 60 minutes and says that a run estimated above about 2 hours
moves to the GPU path, which needs its own ADR. Some planned experiments do not fit the CPU
budget at full size: a full quarter of data, all windows, the 5-member deep ensemble, more
ablation seeds and more MC dropout samples. The project has no paid compute budget, and
`CLAUDE.md` section g forbids paid services (paid Kaggle tiers, Modal, cloud GPUs) without the
user's explicit approval.

## Options considered

1. **Kaggle Notebooks** (chosen as the first path): free GPU quota per week, 12-hour sessions,
   internet can be enabled, a 20 GB saved output. Link: <https://www.kaggle.com/docs/notebooks>
2. **Modal** (chosen as the alternative): scripted, reproducible runs with a volume, and a
   Starter plan with $30 per month of compute credit. Usage beyond the credit is billable.
   Link: <https://modal.com/pricing>
3. **Lightning AI Studios**: a persistent VS Code-like Studio with GPU time paid from credits.
   Free-tier amounts differ between sources (checked 2026-12-13), so it is documented as a guide
   only, with no script. Link: <https://lightning.ai/pricing>
4. **Google Colab**: free GPU access in an interactive notebook. Not chosen as the first path
   because the runs are scripted here and it has no scripted batch execution in this setup.
   Not verified in this PR. Link: <https://colab.research.google.com/>
5. **Own GPU**: a local or lab GPU. None is available to this project, so it is not described
   beyond a pointer in `docs/gpu.md`.

## Decision

Prepare, but do not run, a Kaggle-first GPU path: `docs/gpu.md` and
`scripts/gpu/kaggle_run.sh`. Prepare a Modal alternative in `scripts/gpu/modal_app.py`, which
runs only after the user approves the spend. No GPU job, account or secret is created by this
change.

## Why

- Kaggle gives a free GPU without a card and without a new paid commitment, which matches the
  rule that paid services need the user's approval.
- Kaggle's notebook sessions are interactive, so the script runs as one notebook cell with
  `!bash scripts/gpu/kaggle_run.sh`. This needs no infrastructure beyond what the project has.
- Modal gives a repeatable, scripted run and a volume for data, which suits longer jobs, but
  it can cost money, so it is the alternative and not the default.
- The trainer has no `device` key today, so a GPU run cannot start until a small change lands.
  That change is listed in `docs/gpu.md` and is a separate `feat` commit with a CPU test. This
  is traded for keeping the current PR to documents and scripts.
- The GPU path is not executed, so the figures in `docs/gpu.md` are estimates and free-tier
  facts are marked as unverified where sources disagree.

## Consequences

- Before any GPU run: the trainer device change must merge; a one-epoch smoke run on the GPU
  must pass; the user must approve the platform and any spend.
- The data slice on the GPU can be larger (Jan–Mar 2024 or a full quarter). It must be
  reported as a different slice from the CPU runs, not compared without saying so (ADR 0015).
- ADR 0015 says "monthly archives" for the Jan–Mar 2024 slice. The downloader fetches daily
  archives, so ADR 0015 needs a correction in a later change.
- `scripts/evaluate.py` (Phase 4) is not in this branch; the Kaggle script skips evaluation
  until it exists.
- Free-tier facts for Kaggle, Modal and Lightning must be re-checked on the platform pages
  before each run.
