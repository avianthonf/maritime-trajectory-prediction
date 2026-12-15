# 0039. TrAISformer adaptation: tokens, sampling and selection

- Status: Accepted
- Date: 2026-12-15

## Context

Nguyen and Fablet (2021) model AIS vessel tracks as sequences of discrete "four-hot" tokens
and train a causal Transformer with cross entropy. Forecasts are drawn by sampling. Paper:
<https://arxiv.org/abs/2109.03958>. Authors' code: <https://github.com/CIA-Oceanix/TrAISformer>.
Our reading of both is in [research note 07](../research/07-traisformer.md).

Our task differs from the paper in four ways: 1-minute steps, a 30 minute history, a 30 minute
horizon read at +10, +20 and +30 minutes, and a vessel-only split (ADR 0026). Our windows are
already in a heading frame (ADR 0007). The existing deep models predict a position and a
distribution per horizon (ADR 0011, ADR 0028) and select the checkpoint on validation ADE
(ADR 0020). The TrAISformer is a different kind of model, so it needs its own choices.

The 1 million parameter cap in [docs/environment.md](../environment.md) is for CPU training.
This model trains on a Modal GPU ([docs/gpu.md](../gpu.md), budget rules in
[docs/handoff.md](../handoff.md)). Sampling 16 forecasts per window is too slow on CPU, so the
forecasts are computed on a GPU (decision 7).

## Options considered

### Tokens

1. **Absolute lat/lon bins over a fixed region**, as in the paper: 250 by 270 cells of 0.01
   degree, about 1.1 km of latitude per cell. Link: [paper S.III-A](https://arxiv.org/html/2109.03958v4)
2. **Four-hot tokens in our heading frame** (chosen). x and y are metres from the anchor (the
   last observed point) along and across its course. Speed and course are per step. Link:
   [`traisformer.py`](../../src/aistraj/models/traisformer.py)
3. **Continuous inputs with a Gaussian head**, as in the existing deep models (ADR 0011).

### Time grid

1. **The paper's grid**: 10 minute steps, a 3 hour history and horizons up to 15 hours. Link:
   [paper S.II and S.IV-A](https://arxiv.org/html/2109.03958v4)
2. **1 minute steps, 30 minute history and 30 minute horizon** (chosen). Same grid as ADR 0005
   and ADR 0006.

### Point forecast and uncertainty

1. **Mean of 16 samples** (chosen for the headline number).
2. **Coordinate-wise median of the samples**. The code has this option (`point="median"`), but it
   is not the headline.
3. **Per-step minimum over the samples** (oracle). This is what the authors' code reports. It
   uses the ground truth to pick a sample at each step. Link:
   [research note 07, section 4](../research/07-traisformer.md)
4. **Best whole trajectory among the samples** (oracle). It uses the ground truth to pick one
   sample per window. Link: [paper S.IV-A](https://arxiv.org/html/2109.03958v4)
5. **Uncertainty from the sample covariance** (chosen), against a Gaussian head trained by NLL
   (ADR 0011). With jitter on, the samples carry the bin-width variance, so only a tiny epsilon
   is added to the diagonal.

### Loss and head

1. **Authors' loss**: the sum of four cross entropies, plus a blur term on the probabilities
   with weight 1.0. Link: [research note 07, section 3](../research/07-traisformer.md)
2. **Four cross entropies only** (chosen).
3. **Residual over constant velocity**, as in ADR 0011. Not used for this model.

### Model size

1. **Paper size**: d_model 768, 8 layers, about 57 million parameters (derived in
   [research note 07, section 2](../research/07-traisformer.md)).
2. **d_model 256, 4 layers, 8 heads** (chosen). About 3.5 million parameters.
3. **The code's default embedding sizes** (d_model 384). 7.6 million parameters. Not chosen.

### Selection metric

1. **Validation ADE** (ADR 0020). Needs sampled forecasts on validation every epoch.
2. **Validation token cross entropy** (chosen). It is the training objective, computed in one
   forward pass per batch.

### Where the forecasts are computed

1. **Sample on CPU during evaluation**. Too slow for the test windows at 16 samples per window.
2. **Sample once on a GPU and read the result on CPU** (chosen). The script is
   `scripts/modal_predict.py`, which writes one resumable file per split.

## Decision

1. **Tokens.** Four-hot (x, y, speed, course) in our heading frame, relative to the anchor. The
   bins are in the table below, not absolute lat/lon bins.

   | Attribute | Range | Bins | Bin width | Out of range |
   |---|---|---|---|---|
   | x (m, along course) | -30 000 to 30 000 | 600 | 100 m | clipped to edge bins |
   | y (m, to port) | -15 000 to 15 000 | 300 | 100 m | clipped to edge bins |
   | speed (kn) | 0 to 30 | 30 | 1 kn | clipped to edge bins |
   | course (deg, relative to anchor) | -180 to 180 | 72 | 5 deg | wraps |

2. **Time grid.** 1 minute steps, a 30 minute history (30 tokens) and a 30 minute horizon
   (30 steps).
3. **Point forecast.** The mean of 16 samples is the headline number. Best-of-16 is reported
   separately, labelled as an oracle, in two variants: the per-step minimum (the authors'
   rule) and the best whole trajectory.
4. **Loss and inputs.** Next-token cross entropy, summed over the four attributes. No blur term.
   No static features, since the paper has none. No residual-over-CV head.
5. **Model selection.** Best checkpoint on validation token cross entropy (`val_nll`), in nats
   per step: the loss averaged over the 59 predicted positions, summed over the four attributes.
   The positions include the history tokens, which the model also predicts (see Why). Validation
   ADE is still logged every epoch.
6. **Size.** d_model 256 (embedding sizes 96, 96, 32, 32), 4 layers, 8 heads, dropout 0.1.
   This is 3,522,090 parameters, counted with
   `sum(p.numel() for p in TrAISformer(emb_dims=(96, 96, 32, 32)).parameters())`.
7. **Evaluation.** `scripts/modal_predict.py` runs the samples once on a GPU and writes one file
   per split, `runs/<name>/predictions_<split>.npz`, each with a checksum on Y. A split is done
   in chunks of 16,384 windows, so a timeout loses at most one chunk and a rerun resumes. The CPU
   evaluation reads the run directory as a `predictions` model kind. It refuses a file whose
   checksum does not match, and a file whose config hash differs from the `config_hash` or `run`
   the entry names.

## Why

- **Tokens.** Our windows are already in a heading frame (ADR 0007). Absolute bins would need a
  fixed region of interest. The paper's cells are about 1.1 km of latitude, which is coarser
  than our 10 to 30 minute errors. A 100 m bin is about ten times finer than that. A vessel at
  30 knots covers 27.8 km in 30 minutes (derived), which fits inside the +-30 km x range. The
  cost is that the output cannot name a place, so the model learns motion relative to its last
  point, not fixed geography such as a fairway.
- **Time grid.** The project's horizons and steps are fixed by ADR 0005 and ADR 0006. The cost is
  a short history. The paper argues that long history matters at waypoints
  ([paper S.IV-B](https://arxiv.org/html/2109.03958v4)). We cannot test that here.
- **Point forecast.** The other models report the mean (ADR 0020), so the mean is the comparable
  number. Best-of-16 uses the ground truth, so it is an oracle and not a forecast. The
  per-step minimum is lower than any single trajectory, so it cannot be compared with the mean
  of other models. Reporting both oracle variants lets a reader match the paper's wording.
  With jitter on (the default), each sample is a uniform draw within its bin. The sample
  covariance therefore already holds the bin-width variance (w^2/12, about 29 m standard
  deviation per axis for 100 m bins, derived). An earlier version added that floor again, which
  counted it twice and made the forecast about twice as wide when the samples collapse. The
  covariance now adds only a 1e-6 m^2 epsilon, which keeps it positive definite. With jitter off,
  the samples sit on bin centres, and the w^2/12 floor is added. The conformal step (ADR 0012)
  then uses the same mean and covariance as the Gaussian models.
- **No blur term.** The blur term in the authors' code is a smoothing prior with its own weight.
  Adding it would mix a second effect into a test of the token design. Static features are
  accepted by the class and ignored, because the paper has none. The residual head is left out
  on purpose. It departs from ADR 0011. The point is to test whether the model can learn motion
  from tokens alone.
- **Selection on token cross entropy.** Sampling the whole validation split every epoch is too
  slow. A greedy ADE on a fixed subset of validation windows (4,096 in the plan) is a noisy
  selector. Token cross entropy is one forward pass per batch. It is the training objective, so
  it is the natural selector. It can still prefer a sharper model with a worse mean. Logging the
  ADE every epoch shows that case.
- **History positions in the selector.** The token loss covers all 59 predicted positions, so the
  29 that predict history tokens count too, not only the 30 future steps. This is accepted for
  two reasons. It matches the paper's teacher-forced training loss, which the model is trained
  on. And the forecast quality is tracked separately: `val_ade` and the per-horizon ADEs are
  logged on validation every epoch in `metrics.csv`, so a model that is sharper on history but
  worse on the future still shows in the logs.
- **Size.** The paper's 57 million is too large for 60-token windows on our GPU budget. The
  GRU and LSTM budget in `tests/test_deep_models.py` is 500,000 parameters. This model is about
  seven times that, and it runs on a GPU, so the CPU cap does not apply. The code default
  (d_model 384, 7.6 million) was not chosen.
- **Evaluation on GPU.** Each sample runs the model 30 times, once per step, with no cache, so 16
  samples per window is too slow on CPU. The checksum on Y ties the CPU scoring to the same truth.

## Consequences

- **Scope.** This ADR records design choices. Results are in report Section 7.1 (TrAISformer
  baseline) and `reports/results/traisformer/`. Headline: the mean of 16 samples, which is 330,
  978 and 1,807 m at 10, 20 and 30 minutes, against 306, 900 and 1,648 m for the GRU+MDN
  ensemble and 347, 1,048 and 1,963 m for CV. Best-of-16 is reported only as a labelled oracle.
  Seeds run: one (seed 0). A single seed is the default unless more are run.
- **No sweep.** The settings are: learning rate 6e-4, weight decay 0.1, batch 256, up to 30
  epochs, patience 4. They are in `configs/models/traisformer.yaml`. There is no hyperparameter
  sweep.
- **Paper comparison.** Qualitative only. The grid, history, horizon, region, period
  ([docs/data_card.md](../data_card.md)) and split differ. The paper reports 1 to 3 hours, so its
  numbers are not comparable with our 10 to 30 minutes.
- **Oracle numbers.** An oracle number must never be compared with another model's mean ADE.
- **Top-k and vicinity.** Neither is implemented. The authors' code uses top-k 10 by default
  ([research note 07, section 4](../research/07-traisformer.md)). Our default samples the full
  distribution (`top_k=None`, temperature 1.0). This ADR does not test top-k.
- **Selection metric.** ADR 0020 names `val_nll` as a `select_metric` value. For this model the
  value is the validation token cross entropy, not the Gaussian NLL. Check which one a run used
  before comparing runs.
- **Code.** The `predictions` model kind reads a run directory of per-split files or a single
  file. `scripts/modal_predict.py` writes the files, and `configs/models/traisformer.yaml` and the
  checksum tests in `tests/test_eval_predictions.py` cover them. An entry names a `config_hash` or
  a `run` to check against. Without either the evaluation warns that the hash was not checked.
