# 0024. Transformer training: input standardisation, decoder query start and learning rate

- Status: Accepted
- Date: 2026-12-13

## Context

The non-autoregressive Transformer (ADR 0010) with the robust mean loss (ADR 0021) did not
beat constant velocity (CV) on the pilot data. On 20k pilot windows and 4 epochs (2 threads),
validation ADE at +10/+20/+30 min was 357/1033/1977 m against CV 321/1027/1984 m and the GRU
315/988/1932 m. Validation ADE was almost flat from epoch 0.

Three causes were checked in order:

1. The untrained model outputs exactly `y_cv` (the mean rows of the head are zero-initialised).
   Encoder gradients are exactly zero at the first step and become non-zero after one update
   (8e-3 norm). This is expected for a zero-initialised output layer and is not a bug.
2. The residual scale matches the GRU (`100 m * raw`). The Transformer had no input
   standardisation, unlike the GRU, which standardises inside `forward`. `standardize_inputs`
   (default true) silently did nothing, because the training loop only calls
   `set_input_stats` when the model has it, and the Transformer did not.
3. The learning rate and the decoder start. The decoder queries are a learned embedding
   initialised at N(0, 1). Their rows have norm about 8, as large as the cross-attention output.
   The trained model's cross-attention was nearly uniform (entropy 3.39 nats against a maximum of
   3.40), and its output carried a mean along-track offset of about -290 m at +30 min.

## Options considered

1. **Keep the Transformer as it is.** Its +20 and +30 min errors were at CV level, and it
   was worse than CV at +10 min.
2. **Input standardisation** (this change). Mirrors `RNNSeq2Seq` and makes the
   `standardize_inputs` option mean what it says. Alone it had no measurable effect.
   Link: <https://pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html>
3. **Small decoder query start** (`query_std`, default None keeps N(0, 1)). Chosen for the
   config at 0.02.
4. **Learning-rate sweep** at 3e-4, 1e-3, 2e-3 and 3e-3 (1 epoch of linear warm-up, cosine decay).

## Measurements

Pilot 20k windows, 4 epochs, threads 2, seed 0, huber loss with `tf_start` 0. Columns are
validation ADE in metres (val_ade is the mean over horizons, used for checkpoint selection per
ADR 0020). Parameters: 204,549. Seconds per epoch: 23 to 25.

| run | lr | query_std | standardise | +10 | +20 | +30 | val_ade | best epoch |
|---|---|---|---|---|---|---|---|---|
| default before the fix (`diag2_default_transformer`) | 5e-4 | N(0,1) | no-op | 356.6 | 1032.9 | 1976.8 | 810.5 | 3 |
| standardise | 5e-4 | N(0,1) | yes | 357.0 | 1033.1 | 1976.8 | 810.0 | 3 |
| lr sweep | 3e-4 | N(0,1) | yes | 343.9 | 1029.4 | 1977.0 | 802.9 | 0 |
| lr sweep | 1e-3 | N(0,1) | yes | 327.1 | 1038.1 | 1977.6 | 793.9 | 3 |
| query start | 1e-3 | 0.02 | yes | **324.0** | 1031.8 | 1977.1 | 793.7 | 3 |
| lr sweep | 2e-3 | 0.02 | yes | 326.6 | 1003.4 | 1952.6 | 777.5 | 3 |
| **chosen** | **3e-3** | **0.02** | yes | 330.8 | 995.0 | 1934.8 | **772.1** | 3 |
| CV (reference) | | | | 321 | 1027 | 1984 | | |
| GRU, huber, tf 0 (reference) | 1e-3 | | | 315 | 988 | 1932 | | |

## Decision

- Standardise the Transformer's inputs in `forward` from train-split statistics, through
  `set_input_stats`, as the GRU does.
- Add `query_std` to the Transformer. Set it to 0.02 in `configs/models/transformer.yaml`.
- Set the learning rate to 3e-3 in `configs/models/transformer.yaml`. The choice follows the
  project's checkpoint selection metric, validation ADE (ADR 0020). Lower rates were worse on
  validation ADE at every rate tried.

## Why

The fix addresses a silent no-op, a decoder that did not read the history, and a learning rate
that was too low for a 4-epoch budget. The rate does more for the long horizons than for +10 min:
at 3e-3 the Transformer beats CV at +20 and +30 min (995 against 1027, 1935 against 1984) and
roughly matches the GRU there, while +10 min is 331 m, worse than CV's 321 m.

## Consequences

- The Transformer does not meet the +10 min target of 321 m or better on this setup. The best
  +10 min is 324.0 m (query start at lr 1e-3), which is still 3 m above CV. The chosen config
  trades a little +10 min accuracy for +20 and +30 min accuracy and the best validation ADE. This is
  reported, not hidden. Closing the +10 min gap needs a longer run or a change to the decoder's
  access to recent history, and is left for a later ADR.
- Only one seed was run. The differences of a few metres at +10 min are within what a second seed
  could move, so the ordering between the 1e-3 and 3e-3 rows is not established.
- Transformer checkpoints written before the standardisation change lack the new buffers and do
  not load with strict state-dict loading. Their config hash also changes with the new config, so
  the runs cannot be resumed under the new config.
- No full-data run was done. These numbers are from the 20k-window pilot only.
