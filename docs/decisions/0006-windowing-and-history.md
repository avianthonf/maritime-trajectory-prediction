# 0006. Windowing and history

- Status: Accepted
- Date: 2026-12-13

## Context

A window is one history and one future. The history length decides what the model sees,
and the cost of training grows with it. The published work uses different lengths:
30 min in the physics-informed paper and in the EnvShip benchmark
(<https://arxiv.org/abs/2506.12029>, <https://arxiv.org/abs/2606.15240>), and 3 h in
TrAISformer and in Capobianco et al. (<https://arxiv.org/html/2109.03958v4>,
<https://arxiv.org/abs/2205.05404>). The CPU budget in `docs/environment.md` limits how long
a training run can be. Windows are made from voyages that are at least 60 min long
(ADR 0004), and ADR 0005 fixes the grid at 1 minute.

## Options considered

1. **10 min history.** Cheapest. Too short for the turn and speed trends the models need
   to learn. EnvShip's short track uses 10 min of history for up to 10 min of prediction,
   which does not cover a 30 min horizon.
   Source: <https://arxiv.org/abs/2606.15240>
2. **30 min history.** Used by EnvShip's long track and by the physics-informed paper.
   Source: <https://arxiv.org/abs/2506.12029>
3. **3 h history.** TrAISformer and Capobianco et al. Six times the input length of the
   30 min window, so roughly six times the encoder cost on CPU. Source: <https://arxiv.org/abs/2205.05404>

Stride between windows within a voyage: stride 1 min (near-identical windows, many more
of them), stride 5 min (chosen), or non-overlapping 60 min blocks (fewest windows).

Stationary windows: keep all, or drop windows whose history is nearly stationary.

## Decision

- History H = **30 min** (30 steps at 1 minute).
- Future = **30 per-minute targets**. The reported horizons are +10, +20 and +30 min.
- Stride **5 min** within a voyage.
- Drop a window when the median SOG over its history is **below 1 kn**. The number of
  dropped windows is reported in the data card.
- History-length ablation: **10, 20 and 30 min**.

## Why

- 30 min is the history used by the two sources closest to our horizons. It gives the
  models a trend to extrapolate at a fraction of the 3 h cost.
- A 5-minute stride keeps the window count manageable, and it limits how much two
  neighbouring windows share.
- Stationary vessels are trivially predicted by staying still. Keeping them would
  inflate every score, and the stay-still baseline would look better than it is.

## Consequences

- Windows overlap, so the split must be by vessel and time (ADR 0008). A window-level
  split would leak.
- Dropping stationary windows changes the population. The evaluation reports the count
  of dropped windows, and the speed-band breakdown (ADR 0013) keeps the slow band visible.
- The history ablation (10, 20, 30 min) is run on the same windows and splits, so the
  effect of history length is measured without changing the test set.
