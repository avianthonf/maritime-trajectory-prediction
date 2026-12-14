# 0010. Deep models

- Status: Accepted
- Date: 2026-12-13

## Context

The project compares deep sequence models against the baselines in ADR 0009. The machine
has 4 cores and no GPU, and a training run has a 60-minute budget (`docs/environment.md`,
ADR 0015). The published models that fit that budget are small. The published
TrAISformer has about 7.4 million parameters (research note 02, section 5, citing the
2026 leakage study at <https://arxiv.org/abs/2609.25827>), which is too large for CPU
training in our budget. Recurrent encoder-decoders are the standard for AIS prediction
(Capobianco et al., <https://arxiv.org/abs/2101.02486>). A 2026 benchmark found that the
non-autoregressive Transformer did not beat LSTM and TCN at 60 min (EnvShip,
<https://arxiv.org/abs/2606.15240>).

## Options considered

1. **GRU or LSTM encoder-decoder, autoregressive decoder** (chosen as the main recurrent
   model). Standard for AIS. Source: <https://arxiv.org/abs/2101.02486>
2. **Autoregressive Transformer (TrAISformer style).** About 7.4 M parameters, too large
   for our budget. Source: <https://arxiv.org/html/2109.03958v4>
3. **Non-autoregressive Transformer with horizon queries** (chosen as the Transformer).
   One decoding pass; each of the 30 horizon queries attends to the encoder. Source:
   <https://arxiv.org/abs/2606.15240>
4. **Temporal convolutional network (TCN).** The best trajectory-only learned model in
   EnvShip on DMA Track A (ADE 87.0 m), on a 10 min observed / 10 min predicted protocol
   that differs from ours. Not in this plan. Source: <https://arxiv.org/abs/2606.15240>
5. **Discretised four-hot head.** Rejected as the main model, because its grid cells are
   wider than the 10-30 min errors (ADR 0007).

## Decision

- **GRU encoder-decoder seq2seq**: 2 layers, 128 hidden units, autoregressive decoder of
  30 steps, teacher forcing with a decaying ratio. An **LSTM** variant is run as a
  cell-type ablation.
- **Transformer**: encoder with 3 layers, d_model 64, 4 heads and sinusoidal positions.
  Decoder with 30 learned horizon queries that cross-attend to the encoder
  (non-autoregressive). Attention maps are saved.
- Both models have at most about 0.5 M parameters.
- Regularisation: dropout 0.1-0.2, LayerNorm, weight decay with AdamW (lr 1e-3), cosine
  schedule with warm-up, gradient clipping at 1.0, early stopping with patience 5 on
  validation NLL. Initialisation Xavier, with orthogonal recurrent weights for the GRU.
- Seeds are fixed. `torch.set_num_threads` is read from `nproc`.

## Why

- Recurrent encoder-decoders are the best-documented model for AIS at short horizons.
  Keeping the GRU as the main recurrent model gives the report a direct comparison with
  the literature.
- The Transformer is required by the course. The non-autoregressive form keeps its cost
  low and gives an attention map to inspect.
- Sizes are chosen to fit the 60 min CPU budget. The TrAISformer head is rejected on the
  grid argument in ADR 0007 and on size.

## Consequences

- The EnvShip result says the non-autoregressive Transformer may not beat the recurrent
  models at 60 min. We expect no win and the report must say what we found.
- TCN is the best trajectory-only learned model in the cited benchmark, on a different
  protocol. It is not in this plan, so the report must state that a stronger published
  model was not tested.
- Per-epoch time for these sizes is not yet measured (`docs/environment.md`). The modeller
  benchmarks them before the first full run, and ADR 0015 decides whether the run is cut.
