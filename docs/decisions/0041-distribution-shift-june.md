# 0041. Distribution-shift test: March-trained models on June 2024

- Status: Accepted
- Date: 2026-12-16

## Context

The models are trained, validated and calibrated on the March 2024 DMA data. The report so far
measures them on March test days only. A deployed model meets later months, so the question is
how far error and coverage move when the month changes. This is the shift test (Linear VES-4).

Design constraints:

- No retraining and no Modal compute. The existing v5 checkpoints are evaluated on local CPU.
- Conformal calibration stays on the March calib split. Calibrating on June would absorb the
  shift and hide it.
- The split is by vessel (ADR 0026). A June vessel that is in the March train split is not
  unseen, so good numbers could come from leakage. The shift run must report the unseen vessels
  as their own subset.
- June has the same length as March: 28 days, 2024-06-01 to 2024-06-28. Same box, same filters,
  same data config except the dates, so the config hash is the only difference.

## Options considered

1. **Retrain on March, test on June, calibrate on June.** Rejected. It mixes two effects: the
   shift and a recalibrated threshold. The question needs the threshold fixed.
2. **Evaluate on a single June day or a subset.** Rejected. A partial month weakens the
   comparison with March.
3. **Evaluate all June windows, calibrate on March, and report all vessels and the unseen
   vessels separately.** **Chosen.** Calibration is from March. The June test is every June
   window, in the four split groups under the vessel split. A second run keeps only vessels not
   in the March train split.
4. **Filter the unseen vessels after the fact on the per-window npz.** Rejected. A second
   evaluation run keeps the same code path and writes its own `sanity.json` and `meta.json`, so
   each reported number traces to one run.

## Decision

- Build June with `configs/data_june2024.yaml` (hash `7de62ee2b936`). It is `configs/data_vessel.yaml`
  with the day ranges moved to June.
- `configs/eval_shift_june.yaml` evaluates the v5 models on all June windows. Calibration is the
  March calib split (`data_dir`). The test set is the union of the June splits (`test_dir`,
  `test_splits`).
- `configs/eval_shift_june_unseen.yaml` is the same run with `test_exclude_vessels_in` set to the
  March train split, so only June vessels the March model never trained on are evaluated.
- Density breakdowns are off in the shift runs: the June build has no density sidecar.
- Delayed ACI runs next to the static interval, as in the v5 eval (ADR 0029).

## Why

The shift question needs a fixed threshold, so calibration must stay on March. A test that
includes every June window answers "how do the March models do in June". The unseen-vessel run
answers "could leakage explain it". Both are needed, since the shift is confounded with vessel
overlap otherwise.

## Consequences

- The June build and both shift runs are CPU work (no Modal). The build is about 28 daily
  downloads plus processing, resumable. `docs/data_card.md` gains a June subsection.
- `reports/results/shift/` holds the summary CSVs and `meta.json` for both runs.
- `scripts/shift_report.py` writes `shift_compare.csv` in that folder: March vs June vs unseen-vessel June, with vessel-cluster bootstrap CIs.
- `evaluate.py` gained `test_dir`, `test_splits` and `test_exclude_vessels_in`. Defaults keep the
  v5 behaviour: the test split is the build's own `test.npz`, and nothing is excluded.
- The sanity check for shared vessels audits the March build's own splits. A June test set
  shares vessels with March train by design. This is recorded in `sanity.json` as a note, not as
  a failure.
