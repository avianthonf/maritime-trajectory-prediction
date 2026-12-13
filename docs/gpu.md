# GPU path

Status: **prepared, not run.** No GPU job has been started, no account has been created,
and no paid service is used. Everything here needs the user's approval before it runs
(`CLAUDE.md` section g; ADR 0015; ADR 0019). Free-tier facts were checked on 2026-12-13 and
are marked where they are unverified.

## Why

The container has 4 vCPU, 15 GiB RAM and no GPU (`docs/environment.md`). The CPU budgets
there are 60 minutes per training run and 2 hours as the trigger for this path (ADR 0015).
Some planned experiments do not fit inside those budgets at full size: the full data slice,
full-size windows, the larger models, and the seed and ensemble counts. This document says how
to repeat the same experiments on a free notebook GPU. The code is the same; only the device,
the data slice and the budgets change.

## What a GPU run adds

| Item | CPU run here | GPU run (planned) | Where it is set |
|---|---|---|---|
| Data slice | pilot: 2024-03-01 to 03-07 (7 days) | main: 28 days (ADR 0003); or a larger quarter such as 2024-01-01 to 03-31 (91 days) | `configs/download.yaml` (`start_date`, `end_date`), or `--dates` in the Kaggle script |
| Study area | box `lat 55.0–58.0, lon 10.3–13.0` | the TrAISformer box `lat 55.5–58.0, lon 10.3–13.0` (`docs/research/01-dataset.md`) is a different box; choosing it is a new ADR, not a flag | `configs/data.yaml` (`clean.bbox`) |
| Windows | seeded subsample when a run is over budget (ADR 0015) | all windows: `max_windows=null` | `--set max_windows=null` |
| Model size | GRU/LSTM 128 hidden, 2 layers; Transformer d_model 64 | larger hidden sizes, only if a new ADR allows them (ADR 0010 caps the size) | `--set model.kwargs.hidden=...` |
| Ensemble | single model | 5-member deep ensemble: seeds 0–4 of the same config | `--set seed=N --set name=...`; the ensemble aggregation is not written yet (PLAN.md, Phase 3, optional) |
| Ablation seeds | one seed | more seeds for each ablation | same as above |
| MC dropout | not run | more stochastic passes than the CPU budget allows | not implemented in this branch (PLAN.md, Phase 3, optional) |
| Time budget per run | `max_minutes: 60` in the configs | raise it, or the run stops at the budget | `--set max_minutes=240` |

Note on `max_minutes`: it is a run control key, so raising it does not change the config
hash and does not break resume.

Note on the data slice: the downloader fetches **daily** archives (`YYYY/aisdk-YYYY-MM-DD.zip`),
as ADR 0015 states; `docs/research/01-dataset.md` says to avoid the monthly archives (about 17 GB
each).

## Disk and time budgets

| Item | Size | Source |
|---|---|---|
| One daily zip (transient) | about 0.5–0.7 GB per day; deleted after ingest | `configs/download.yaml` (`delete_zip_after_ingest: true`); `docs/environment.md` shows 0.48 GB for 2025-01-01 |
| One day of parquet | about 0.1 GB per day | ADR 0015 planning figure |
| 91 days of parquet | about 9 GB | 91 × 0.1 GB, estimate |
| Kaggle saved output | 20 GB on `/kaggle/working` | Kaggle docs (checked 2026-12-13) |

On Kaggle, put the clone and the interim data on the scratch disk outside `/kaggle/working`
if the saved output limit is at risk. Only the archive needs to be saved.

Runtime figures are **estimates, not measurements.** The first step on any GPU is a one-epoch
benchmark (`configs/models/smoke.yaml` with `--set device=cuda`), and the per-epoch time from
that run replaces these numbers.

- Build of 28 days of windows on 2 workers: about 1–3 h (estimate).
- Training one model, 30 epochs, 28 days, T4 class GPU: about 1–4 h (estimate).
- Three models plus data build for a quarter: plan for one full session of about 12 h (estimate),
  split into several sessions because each run resumes from `last.pt`.

## Trainer device key (merged in PR #17)

The trainer takes a `device` key. PR #17 is merged, so the CPU runs and the GPU runs use the same
code path. Behaviour, from `src/aistraj/train/loop.py` (`resolve_device`, `train`, `evaluate`,
`load_model`) and `src/aistraj/train/predict.py`:

- **Values.** `auto` (the default), `cpu`, `cuda` or `cuda:N`. Any other value fails config
  validation. The model configs in `configs/models/` list `device: auto`, so a reader can see
  where to change it.
- **`auto`** uses CUDA when `torch.cuda.is_available()` is true and the CPU otherwise. The model
  and the five batch tensors are moved to that device.
- **`cuda` or `cuda:N` with no visible GPU** raises `RuntimeError`. It does not fall back to the
  CPU, so a GPU run that did not get a GPU stops at the start instead of running slowly.
- **Run control key.** `device` is in `RUN_CONTROL_KEYS`, with `name`, `epochs`, `max_minutes`
  and `threads`. It is left out of `run_config_hash`, so a checkpoint written on the CPU resumes
  on a GPU, and the other way round. Existing checkpoints still resume.
- **Checkpoints** are always loaded with `map_location="cpu"`; `load_state_dict` then copies the
  weights to the model's device.
- **`load_model` and `predict`** take an optional `device`. `load_model` leaves the model on the
  CPU unless a device is given. `predict` with no device uses the device the model is on.
- **Evaluation** of run models (`src/aistraj/eval/run.py`, `predict_model`) loads them with
  `device="auto"`.
- **`summary.json`** records the device that was used (`"device"`).

What was checked: on the CPU, the results are identical to the code before the change, and the
tests in `tests/test_trainer.py` cover the device spellings, the hash, the `cuda` failure without
CUDA (by patching `torch.cuda.is_available`), and the CPU `map_location`. **Not tested on a real
GPU.** No test in the repository runs a training step on CUDA. The first GPU run is the first
real test of the CUDA path, so the smoke run below is required.

## The data build

`scripts/build_dataset.py` is on `main` (merged with PR #11). Checked on this branch with
`--help`:

```bash
uv run python scripts/build_dataset.py --config configs/data.yaml --period main \
    --daily-dir data/interim/daily --interim-root data/interim \
    --out-root data/processed --workers 2
```

- `--daily-dir`: the `YYYY-MM-DD.parquet` files written by `download_ais.py`.
- `--interim-root`: the per-day window cache, `windows/<config_hash>/`. Finished days are kept,
  so a re-run skips them.
- `--out-root`: the split files, written to `<out-root>/<config_hash>/<period>/` once every day
  of the period is cached.
- `--workers`: the default is 1. The script's docstring says each worker needs about 2.7 GB and
  that two workers exceed the 4 GB processing budget of the CPU container. On a Kaggle or Modal
  GPU host with about 29 GB RAM, two workers fit in memory; check the RAM use in the first log
  before going higher.

## Shared steps, once the environment is ready

```bash
uv sync --frozen                                   # on CPU hosts
# on a GPU host, see the platform sections: torch is installed separately (CUDA build)
uv run --no-sync python scripts/download_ais.py --config configs/download.yaml \
    --dates 2024-03-01 2024-03-02                  # or the full range
uv run --no-sync python scripts/build_dataset.py --config configs/data.yaml --period main \
    --daily-dir data/interim/daily --interim-root data/interim --out-root data/processed --workers 2
uv run --no-sync python scripts/train.py --config configs/models/gru.yaml \
    --data-dir data/processed/<config_hash>/main \
    --set device=cuda --set max_windows=null --set max_minutes=240 --set name=gru_main_gpu
```

Replace `<config_hash>` with the directory the build printed. Use `--no-sync` on a GPU host:
a plain `uv run` would sync the locked CPU build of torch over the CUDA one.

The download host note in `docs/environment.md` still applies: use the plain-HTTP endpoints
(`http://aisdata.ais.dk/`), because the HTTPS host failed from the project container. The
download script already does this.

## (a) Kaggle Notebooks (preferred)

Free GPU quota and the rules below were checked on the Kaggle docs pages on 2026-12-13.

- **Quota.** The Kaggle efficient-GPU page says the weekly GPU quota is about 30 hours, "or
  sometimes higher depending on demand". The quota resets weekly; the notebook shows
  `Quota: X / 30 hrs`.
- **Sessions.** 12 hours per GPU session. A notebook session ends after 20 minutes idle. Use
  **Save & Run All** for long steps, so the run continues without the editor open.
- **GPU types.** One Tesla P100, or two Tesla T4 (the docs list both). Which one a session gets
  is not chosen by the user.
- **Disk.** 20 GB auto-saved on `/kaggle/working`; a scratch disk outside it that is not saved.
- **Internet.** Must be enabled in the notebook Settings pane for `git clone`, `uv` and the
  DMA download. Phone verification may be needed for internet or GPU access (**unverified**;
  check the Kaggle settings page).

Steps:

1. Create a GitHub fine-grained token with read-only access to this repository. Do not paste it
   into a cell or commit it.
2. In the notebook, open **Add-ons → Secrets**, add a secret named `GITHUB_TOKEN`, and attach it
   to the notebook.
3. Settings: accelerator **GPU T4 x2** (or **GPU P100**), **Internet on**.
4. First cell (Python), which reads the secret without printing it:

   ```python
   import os
   from kaggle_secrets import UserSecretsClient

   os.environ["GITHUB_TOKEN"] = UserSecretsClient().get_secret("GITHUB_TOKEN")
   ```

5. Second cell (shell), clones the repository without echoing the token and removes the token
   from the remote URL afterwards:

   ```bash
   %%bash
   cd /kaggle/working
   git clone -q "https://x-access-token:${GITHUB_TOKEN}@github.com/avianthonf/maritime-trajectory-prediction.git" repo
   cd repo && git remote set-url origin https://github.com/avianthonf/maritime-trajectory-prediction.git
   git checkout -q docs/gpu-path        # or the branch you want to run
   ```

6. Third cell: install uv and sync. This is inside the script, so nothing else is needed:

   ```bash
   %%bash
   cd /kaggle/working/repo
   START=2024-03-01 END=2024-03-07 PERIOD=pilot bash scripts/gpu/kaggle_run.sh
   ```

   The script installs uv, runs `uv sync --frozen --no-install-package torch`, installs the CUDA
   torch build from PyPI at the version in `uv.lock`, checks that CUDA is visible (and stops if
   not), downloads the days, builds the dataset, trains `gru`, `lstm` and `transformer` with
   `device=cuda` and no window subsampling, skips evaluation until `scripts/evaluate.py` exists
   (Phase 4), and writes `/kaggle/working/results.tgz`.

7. Change the run through the script's environment variables, not by editing configs:
   `START`, `END`, `PERIOD`, `MODELS`, `MAX_MINUTES`, `WORKERS`. The device is fixed to `cuda`
   in the script.
8. Write-back: the notebook **Output** tab keeps `/kaggle/working/results.tgz`. Download it and
   unpack it into the local checkout under `runs/` and `reports/results/`. Do not commit
   `best.pt`, `last.pt` or anything in `data/` (`.gitignore`; `CLAUDE.md` section c). Commit only
   the small CSVs under `reports/results/` if they are under 1 MB, through the normal PR.

## (b) Modal (alternative, paid only with approval)

Modal's Starter plan is listed on `modal.com/pricing` as $0 per month plus **$30 per month of
free compute credits**, which covers GPU time (checked 2026-12-13). Third-party summaries agree,
but a card or an upgrade can make usage billable. **Do not start Modal without the user's
approval.**

The app is `scripts/gpu/modal_app.py`. It builds an image with uv, clones the repository with a
token from a Modal Secret, runs `scripts/gpu/kaggle_run.sh` with `SKIP_INSTALL=1` on a T4, and
keeps data and runs on a volume.

1. Create the Modal account and a Secret named `github-token` with `GITHUB_TOKEN` (the user does
   this in the Modal dashboard; nothing here does it).
2. Install the client locally and log in: `pip install modal && modal token new`.
3. Run: `modal run scripts/gpu/modal_app.py --start 2024-03-01 --end 2024-03-07 --period pilot`.
4. Fetch the archive: `modal volume get aistraj-data results.tgz ./results.tgz`.
5. Stop a hung run from the Modal dashboard, or with the CLI command for stopping an app (check
   `modal --help`; the command name is not verified here). Check the spend in the dashboard.

The image pins `torch==2.15.0` (from `uv.lock`). The `run_commands(..., secrets=...)` call used
for the clone is **not separately verified** against the Modal version in use; check the first
build log.

## (c) Lightning AI Studios (guide only; no script)

No Lightning script exists in this branch. A Studio can run the same shared steps above, with
the clone and `uv sync` done in the Studio terminal.

Free-tier facts disagree between sources, so **they are unverified**:

- Lightning pricing page excerpt: "Run 1 Studio free 24/7" (wording unclear).
- A third-party guide (fastero.com, 2026) says up to 30 credits, one free Studio at a time, one
  GPU per Studio, two running at once.
- Another third-party guide (aicreditmart.com, 2026) says 15 credits a month.

Check `https://lightning.ai/pricing` before using it. Do not sign up without the user's approval.

Steps, if approved: create a Studio, select a GPU, clone with a read-only token from the
environment (not typed into the terminal history), run the shared steps. Download the archive
from the Studio file browser (check the current Studio UI for the exact menu).

## (d) Own GPU

Not described here. It needs the same shared steps and the trainer change above.

## Results write-back (all platforms)

| File | Keep? | How |
|---|---|---|
| `runs/<name>/summary.json` | yes | in the archive; small |
| `runs/<name>/metrics.csv` | yes | in the archive; small |
| `runs/<name>/best.pt` | keep locally, never commit | in the archive |
| `runs/<name>/last.pt` | no | excluded by `kaggle_run.sh` |
| `reports/results/*.csv` | yes, if under 1 MB, via PR | written by `scripts/evaluate.py` (Phase 4) |

Pushing results to a results branch with the token is possible but not scripted here. The
default is to download the archive and commit only the small files through the normal pull
request.

## Checks before a GPU run

- `make lint` and `make test` pass on the branch.
- PR #17 (the `device` key) is on `main`. `--set device=cuda` is accepted, and on a host with
  no GPU it stops with `RuntimeError` before any training starts.
- A one-epoch smoke run on the GPU (`configs/models/smoke.yaml`) completes.
- The user has approved the platform and the spend.
- The data slice and the disk budget (above) fit the platform.
