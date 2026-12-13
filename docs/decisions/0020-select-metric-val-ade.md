# 0020. Select the best checkpoint on validation ADE

- Status: Accepted
- Date: 2026-12-13

## Context

The probabilistic models (GRU, LSTM, Transformer) are trained with the bivariate Gaussian
NLL. Until now the best checkpoint and early stopping watched `val_nll`. In the pilot GRU
(40k windows, 8 epochs, 2 threads, `runs/pilot_gru/`), validation NLL fell from 38.5 to 16.1
over epochs 2 to 7, while validation ADE at +10 min rose from 364 m to 436 m and swung
between epochs. The chosen checkpoint (epoch 7) had ADE at +10 min of 436 m, against 321 m
for constant velocity. NLL rewards a calibrated sigma as much as a correct mean, so it can
improve while the mean gets worse. The mean is what the evaluation reports.

## Options considered

1. **Keep `val_nll`**: the loss the model is trained on. It can select a checkpoint whose
   mean is worse than the baseline, as the pilot shows.
2. **`val_ade`**: mean Euclidean error over the horizon, in metres. This is the quantity the
   report compares with the baselines.
3. **`val_mse`**: squared error of the mean. Similar to ADE but dominated by large errors.

## Decision

Add the config option `select_metric` with the values `val_ade` (default) and `val_nll`.
Early stopping and `best.pt` use the selected metric. The NLL is still logged every epoch.

## Why

The project's claim is that the model beats the baselines on the mean and that its
uncertainty is calibrated. Selecting on NLL alone could pick a model that is calibrated
but less accurate than constant velocity. Selecting on ADE keeps the checkpoint aligned with
the reported metric. Calibration is then handled by the conformal step, which needs only a
mean and a set of residuals, not a well-tuned sigma.

## Consequences

- The default changes the resolved config and therefore the config hash of every run. Runs
  started under the old default cannot resume under the new one. Set `select_metric: val_nll`
  to reproduce an old run.
- Results from runs selected on NLL are not comparable with runs selected on ADE. Say which
  one a result used.
