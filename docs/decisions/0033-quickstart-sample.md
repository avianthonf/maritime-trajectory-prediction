# 0033. Quickstart on the sample: shared-window fallback and a local quickstart run

- Status: Accepted
- Date: 2026-12-14

## Context

A reader with a fresh clone has no way to see a forecast. The README quickstart ran only the
tests, `runs/` and `data/processed/` are git-ignored, and the full pipeline needs the 28 DMA
daily files and hours of CPU time (`docs/environment.md`). The audit item behind this change
(handoff item 9) asks for one command that runs end to end on `data/sample/ais_sample.csv`
and a demo app that works without any training.

The sample has three vessels and twelve windows (`scripts/quickstart.py`). With the vessel
split of ADR 0026 (`split.mode: vessel`), the hash of the three MMSIs puts 4 windows in
`train`, 0 in `val_es`, 5 in `calib` and 3 in `test`. Training needs `val_es`, so the normal
pipeline cannot train on the sample. The date ranges do not change this: in `vessel` mode the
labels ignore dates, and the cause is the number of vessels. The sample's dates are in 2025,
outside the March 2024 ranges of ADR 0008, so the date split (`vessel_date`) would label every
window "none".

## Options considered

1. **Change the vessel shares or the salt until all four splits are non-empty**: this would
   tune the split to the sample and make the tests depend on a hash choice. Rejected.
2. **Generate more synthetic vessels**: `scripts/make_sample.py` could be rerun with more
   MMSIs. This changes the committed sample that the tests read, and the output is still not
   real data. Rejected for this change.
3. **Use the vessel split when every split has a window, otherwise give every split the same
   windows and label the output demo only** (chosen). The normal pipeline is unchanged.
   `scripts/quickstart.py` writes `demo_only` and the reason to `meta.json`. The evaluation
   prints `DEMO ONLY`, and the app shows a warning when it reads such a file.
4. **Train on `train` and calibrate on `calib`, with no `val_es`**: changes the early-stopping
   protocol for one case. Rejected: the code paths would differ from the real pipeline.
5. **Commit a demo checkpoint under `app/assets/demo_model/best.pt`**: rejected. CLAUDE.md
   section (c) says never to commit checkpoints, and the project owner's rule has no
   exceptions. A 68 KB file under the 1 MB pre-commit limit is not a reason to break it.
6. **Train the quickstart model locally on first use** (chosen, see below). The run takes
   about 9 s on CPU, so no checkpoint has to be shipped and the app still opens with a model.

## Decision

- `scripts/quickstart.py` (`make quickstart`) builds the four split files in
  `data/processed/sample/` (git-ignored). It uses the vessel split when every split has at
  least one window. Otherwise every split holds the same windows and `meta.json` says
  `demo_only: true`. The real pipeline (`scripts/build_dataset.py`) is not changed.
- The quickstart model is `configs/models/quickstart.yaml`: a GRU with hidden size 32, one
  layer, trained for two epochs on CPU. It writes `runs/quickstart/` (git-ignored), and the
  evaluation of stay still, CV, CTRV and the GRU writes `runs/eval_quickstart/`.
- The demo app reads `data/processed/sample/test.npz` when the processed main test set is
  absent, and it loads `runs/quickstart/` by default. When `runs/quickstart/` is missing, the
  app shows the baselines and says to run `make quickstart`. When no test set exists, it
  says the same. `AISTRAJ_RUNS` set to an empty string shows the baselines only.
- No model file is committed. The `.gitignore` rule for `*.pt` is unchanged.

## Why

The shared-window fallback is the only option that runs the whole path on the committed
sample without changing the real protocol. The label `DEMO ONLY` is enforced in three places:
the output, `meta.json`, and the app warning. The tests check both branches.

Training the quickstart model locally costs about 9 s on CPU, which is less than the cost of a
checkpoint exception. Keeping the rule without exceptions means a reviewer never has to ask
whether a binary in the repository is allowed.

## Consequences

- **No checkpoint is committed.** A fresh clone runs `make quickstart` once to get the GRU in
  the app. Until then the app shows the four baselines and the message above.
- Evaluations on the sample are not valid results: the calibration, test and training windows
  are the same, and the sanity checks for shared vessels and conformal coverage fail by design.
  The script prints these checks rather than hiding them.
- The quickstart test set and run are written under `data/processed/sample/` and `runs/`,
  which are git-ignored.
- The app test (`tests/test_app_sample.py`) runs with no run model, so it does not exercise
  the GRU path. `tests/test_quickstart.py` covers the training path on the sample.
