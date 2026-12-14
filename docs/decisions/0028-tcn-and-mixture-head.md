# 0028. TCN encoder and mixture density head

- Status: Accepted
- Date: 2026-12-14

## Context

ADR 0010 chose a GRU or LSTM encoder-decoder and a non-autoregressive Transformer. It
listed a temporal convolutional network (TCN) as option 4, not in the plan, and said
that no stronger published model than the chosen ones was tested. The cited EnvShip
benchmark (<https://arxiv.org/abs/2606.15240>, Table 3) ranks the TCN as the best
trajectory-only learned model on DMA Track A, at ADE 87.0 ± 0.7 m. That protocol uses 10 min
observed and 10 min predicted, so it is not our protocol (30 min history, 10/20/30 min
outputs). Environment-context LSTMs reach 85.5 ± 0.9 m (LSTM + SDF) and 86.2 ± 0.4 m (LSTM +
binary raster) there. A TCN is a cheap, parallel convolutional comparison for the recurrent
and attention models, so the report can test the claim on our protocol.

The single bivariate Gaussian head (ADR 0011) has one mode. At a junction a vessel may
continue straight or turn. The mean of the two futures lies on neither path, so the
single-Gaussian region is wide and off both paths. A mixture of Gaussians can put one
mode on each path. The CPU budget (`docs/environment.md`, ADR 0015) limits model size to
about 0.5 M parameters.

## Options considered

1. **Causal dilated TCN encoder with a direct horizon head** (chosen as the TCN). Kernel 3,
   dilations 1, 2, 4, 8, 16, two convolutions per residual block. Receptive field 125 steps,
   which covers the 30-step history. Source: <https://arxiv.org/abs/1803.01271>
2. **Recurrent or Transformer models only, as in ADR 0010.** Already in place. The TCN adds
   a convolutional comparison, and nothing else. No source: design choice.
3. **Mixture density network head** (chosen). K Gaussian components with softmax weights.
   Trained by the mixture NLL with Huber on the mixture mean. Source: Bishop (1994),
   "Mixture Density Networks", Aston University NCRG/94/004.
4. **Winner-takes-all or multi-hypothesis loss.** Trains K hypotheses without weights, so the
   probabilities are not learned, and conformal regions need an extra step. Not chosen.
   No source: design choice.
5. **Monte Carlo dropout or an ensemble for multimodality.** Costs K forward passes or K
   trainings and does not give a mixture. Not chosen. No source: design choice.

## Decision

Add a causal dilated TCN (`tcn`) and a mixture density head (`model.kwargs.head: mdn`,
`mdn_components: 3`) to the GRU, LSTM, Transformer and TCN models. The mixture loss is
`sigma_weight * NLL + Huber(mixture mean)` with the NLL not detached, unlike the ADR 0021
single-Gaussian loss, because the component means must move towards the modes, which a
detached NLL would prevent.

- TCN: input projection to 96 channels, five residual blocks with dilations 1, 2, 4, 8, 16,
  dropout 0.1, weight norm, GELU. The last time step and a static projection feed one linear
  layer to 30 steps x 5 raw outputs. 294,870 parameters.
- Mixture head: raw output per minute is `[logits (K) | means (2K) | sigma pre (2K) | rho
  pre (K)]`, and the mean is the residual over CV. Final loss `huber` (default) or `nll`;
  `mse` only as `warmup_mse_epochs`. Point forecast: mixture mean (default) or mode
  (`mdn_point`). Predict path: the moment-matched Gaussian, so the Mahalanobis conformal
  score is unchanged. Logits and means start at zero, and the component means are offset
  symmetrically by 50 m, so the untrained mixture mean is constant velocity.
- Configs: `configs/models/gru_mdn.yaml` and `configs/models/tcn.yaml`.

## Why

- The TCN is the best trajectory-only learned model in the cited benchmark (on its own
  10 min protocol), so leaving it out would leave the comparison incomplete. Its cost is
  low on CPU because it has no recurrence.
- Multimodality matters at junctions, where a single Gaussian over-covers the
  straight-or-turn case. The mixture keeps the calibrated Mahalanobis path unchanged, so
  the comparison stays like for like.
- The Huber term on the mixture mean keeps the point accuracy. Without it, the mixture NLL
  can pull the mean towards a minor mode, the heavy-tail effect that ADR 0021 describes for
  the squared error and the Gaussian NLL.
- Zero logits and symmetric offsets keep the residual-over-CV contract that the tests and
  the untrained baseline check.

## Consequences

- No result exists yet. The TCN and the mixture models must be trained on the full data and
  compared on the same test vessels as the other models (ADR 0008). The report must say what
  was found, including if the TCN does not beat the GRU.
- A moment-matched Gaussian is an approximation of the mixture. Its conformal regions are
  ellipses, so they cannot show a bimodal region. The sample method is there for a future
  sample-based score, and the report must say whether it was used.
- `mdn_point` is hashed only when set, so existing run hashes do not change.
- Training with `mdn` costs about K times the head's output work. The GRU mixture model is
  at about 0.38 M parameters, inside the budget.
- The TCN and mixture code is covered by unit tests and a two-epoch run on the committed
  sample. It has not been trained on full data, so its accuracy and per-epoch time on that
  data are unknown.
