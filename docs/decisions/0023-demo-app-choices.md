# 0023. Demo app: calibration, model keys and inputs

- Status: Accepted
- Date: 2026-12-13

## Context

The demo (`app/streamlit_app.py`, helpers in `src/aistraj/viz/demo.py`) must run on a CPU
while training is still running, and it must start with the baselines alone. It shows 50 %
and 90 % regions per model, so each model needs conformal thresholds (ADR 0012). Run
directories may be missing, unfinished or written by an older architecture.

## Options considered

1. **Fit conformal thresholds on the full `calib.npz`**: most faithful, but every model runs
   on about 15k windows at each page load.
2. **Fit on a random subsample of `calib.npz`** (2000 windows, seed 0, cached per process).
   Thresholds stay valid because the calibration windows are disjoint from the test vessels
   (ADR 0008), and the sample is large enough for both levels (ADR 0012 rank rule).
3. **Require a precomputed calibrator JSON for every model**: no fitting at all, but the app
   fails for any run model without one.
4. **Model key from the run directory name** (e.g. `main_gru`): the map colours and labels
   are keyed by architecture (`aistraj.viz.style`), so a directory name would not match.
5. **Model key from the architecture** (`gru`, `lstm`, `transformer`), with a second run of
   the same architecture reported and skipped.

## Decision

- Calibrators come from `AISTRAJ_CALIB` when given. Otherwise each model is fitted on a
  2000-window subsample of `calib.npz` beside the test set.
- Run models are keyed by architecture (option 5). A missing or broken run directory is
  listed on the page and skipped.
- The test set is `AISTRAJ_DATA`, else the processed test set, else `data/sample/test.npz`.

## Why

Option 2 keeps a page load to a few seconds and keeps the thresholds valid. Option 5 matches
the colour and label keys the plots already use. The fallback in every case keeps the page
running on the baselines, which the brief requires.

## Consequences

- Regions use a subsample, so their size varies a little with `max_windows` and the seed.
  Check the thresholds against the full calibration run in `reports/` before quoting them.
- The default processed-data path is machine-specific. `AISTRAJ_DATA` overrides it.
- Two run directories of the same architecture cannot both be shown. A future comparison
  would need a key per run.
