# 0021. Robust mean loss for the residual models (Huber, ADE)

- Status: Accepted
- Date: 2026-12-13

## Context

The residual GRU predicts `mu = y_cv + 100 * raw` and was trained with MSE warm-up then the
bivariate Gaussian NLL. On the pilot data it did not match constant velocity (CV): with 20k
windows and 4 epochs, validation ADE at +10/+20/+30 min was 337 to 639 m / 1009 to 1209 m /
1960 to 2064 m against CV 321 / 1027 / 1984 m, and on the test split the median error at
+10 min was 284 m against 111 m for CV. Tuning the learning rate, gradient clipping, sigma
floor, input scaling and teacher forcing did not close the gap.

The cause is the shape of the target. On the pilot `train.npz` (105,904 windows) the residual
`Y - Y_cv` is heavy tailed and skewed:

| horizon | median norm | p90 | p99 | p99.9 | share above 5 km | along-track mean / median |
|---|---|---|---|---|---|---|
| +10 min | 98 m | 1068 m | 3422 m | 6332 m | 0.26% | -163 / -5 m |
| +20 min | 351 m | 3239 m | 7744 m | 15861 m | 4.4% | -562 / -49 m |
| +30 min | 765 m | 5774 m | 13095 m | 25935 m | 12.4% | -1084 / -143 m |

The top 10% of windows hold 45% of the summed +30 min residual. The tail is not bad data: the
implied speed over the future never exceeds 38.6 kn at any horizon (0 windows above 40 kn),
and 3 of 105,904 windows contain a 1-minute step above 40 kn. It is real behaviour (vessels
slowing down, stopping or turning), which is why the mean along-track residual is negative.

A loss that fits the conditional mean (MSE, Gaussian NLL) moves every prediction towards that
tail. Adding the training-set mean residual to CV on the validation split raises ADE from 321
to 388 m at +10 min and from 1984 to 2289 m at +30 min, while adding the median residual leaves
it unchanged (321 / 1026 / 1978 m). The mean is the wrong target for ADE; the geometric median
is the right one.

## Options considered

1. **Keep NLL or MSE and tune.** Tried by earlier runs, did not help.
2. **Euclidean distance loss on the mean (`ade`).** Minimises the reported metric directly.
   Its optimum is the geometric median.
3. **Huber loss on the mean (`huber`, delta 500 m).** Quadratic inside delta, linear outside.
   Smooth near zero, so it is easier to optimise than the distance loss, and robust to the tail
   (Huber 1964, <https://projecteuclid.org/euclid.aoms/1177703732>).
4. **Laplace or Student-t NLL.** Also robust, but it changes the sigma head into a different
   distribution and would need its own conformal check. Not tried.

## Decision

Add `loss: ade` and `loss: huber` (with `huber_delta_m`, default 500). For these two losses the
mean follows the robust loss, and sigma and rho are trained by the Gaussian NLL of the detached
mean, weighted by `sigma_weight` (default 1). The NLL term therefore cannot pull the mean back to
the tail, and the head stays a bivariate Gaussian so conformal calibration is unchanged. The
default configs for the GRU and LSTM use `loss: huber`, no MSE warm-up and no teacher forcing
(`tf_start: 0`). The Transformer already used `tf_start: 0` and gets the same loss.

## Why

On the same 20k-window, 4-epoch setup (raw inputs, 2 threads), `huber` with `tf_start: 0` gave
validation ADE of 314 / 988 / 1934 m at +10 / +20 / +30 min, better than CV at every horizon.
`huber` with teacher forcing 0.5 reached 329 / 999 / 1944 m. See the report for the full table.
Teacher forcing hurts here because the fed-back true residual is only available in training; with
a robust loss the free-running decoder trains stably.

## Consequences

- The default loss changes the config hash of GRU and LSTM runs, so old checkpoints do not resume.
- `val_nll` of these models is no longer minimised directly, only through the sigma term. The
  calibration claim rests on conformal prediction (ADR 0012), not on NLL.
- `huber_delta_m` is a tuned constant. A delta of 200 m was unstable at teacher forcing 0.5 in
  one run and was not pursued.
- Median error on the validation split is still above CV at +10 min (127 m against 114 m): the
  model gains on the tail, and loses a little on the typical vessel. This is reported, not hidden.
