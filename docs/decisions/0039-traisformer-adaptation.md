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

- **Scope.** This ADR records the design choices, and the test result of one run in the Results
  section below. Results in the report name the point rule each time (mean, or one of the two
  oracles). Seeds run: one (seed 0). Seeds 1 and 2 were not trained, so the seed spread of this
  model is not known. A single seed is the default unless more are run.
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
- **Numerical precision.** The TrAISformer forecasts were sampled on a T4 GPU under
  `torch.autocast` with fp16. `predict_with_samples` in `src/aistraj/train/predict.py` enables
  autocast on CUDA only, and forms the covariance in float64 outside it. The CPU models ran in
  fp32. The difference between fp16 and fp32 sampling was not measured.

## Results

Seed 0, one run. The selected checkpoint is epoch 29 (zero-based) of a 30-epoch cosine schedule,
chosen on validation token cross entropy (`val_nll`, 1.6446), as the Decision says. The run did
not stop early. It reached the epoch cap (`stop_reason` completed) with the learning rate decayed
to about 0. Validation NLL was still falling slowly at the end: 1.6511 at epoch 23 and 1.6446 at
epoch 29 (`runs/v_traisformer_s0/metrics.csv`). A longer schedule was not tested, so the ranking
below carries that caveat.

The first invocation completed 17 epochs (zero-based epochs 0 to 16) and then ended. The cause is
not recorded in the run outputs. `summary.json` keeps only the resumed invocation:
`resumed_from_epoch` is 17, and `wall_seconds_this_invocation` is 6,519 (about 13 epochs). The
resume restored the model, optimiser and RNG state from `last.pt` and continued at epoch 17.

Test split: 157,924 windows from 417 vessels. Calibration split for the
conformal regions: 108,553 windows from 237 vessels. Scored by `scripts/evaluate.py` with
`configs/eval_traisformer.yaml` at commit 7cb9744. The CSVs are in
`reports/results/traisformer/`. The report (Section 7.1) and the slides show the same numbers,
with the 95% vessel-cluster bootstrap intervals.

Headline is the mean of the 16 samples, in metres:

| Horizon | TrAISformer, mean [95% CI] | CV, mean | GRU+MDN (seed 0), mean | TrAISformer, median |
|---|---|---|---|---|
| +10 min | 330 [290, 381] | 347 | 312 | 131 |
| +20 min | 978 [881, 1,091] | 1,048 | 918 | 450 |
| +30 min | 1,807 [1,660, 1,979] | 1,963 | 1,680 | 946 |

- **Stay still.** The model beats stay still at every horizon, as the sanity check requires.
  Check 1 passes.
- **Error grows with the horizon.** 10 < 20 < 30 minutes, for the mean and the median. Check 2
  passes.
- **Against CV.** The mean is lower by 17, 70 and 155 m. The paired bootstrap interval excludes
  zero only at +30 min (-353 to -5 m); at +10 and +20 min it includes zero. The median is higher
  than CV at every horizon (131 against 96 m at +10 min).
- **Against GRU+MDN.** The model is worse on the mean by 17, 61 and 128 m. The individual
  intervals overlap at every horizon. This pair was not tested with its own paired bootstrap.
- **Conformal coverage.** Nominal 90%. Coverage is 89.5%, 89.9% and 89.9% at +10, +20 and +30
  min, a gap of -0.5, -0.1 and -0.1 percentage points (`reports/results/traisformer/coverage.csv`).
  Check 3 passes: the largest deviation over all models is 1.79 points (`stay_still_mondrian`).
  TrAISformer's is 0.95 pp at the 50% level (horizon 20, 49.05%) and 0.46 pp at the 90% level
  (horizon 10, 89.54%).
- **Split.** No vessel appears in more than one split (check 4 passes, zero shared MMSI).

The best-of-16 rows are oracles that use the ground truth. They are not forecasts, and they are
not comparable with the mean. The per-step minimum (the authors' rule) gives 155, 448 and 808 m
at +10, +20 and +30 min. The best whole trajectory gives 242, 493 and 933 m. Both are in
`reports/results/traisformer/bestofn.csv`.

The oracle numbers use a different distance from the other numbers in this ADR. In
`predict_with_samples` (`src/aistraj/train/predict.py`), the oracle errors are Euclidean distances
in the heading frame, in metres of the model's own coordinates. The mean and the other errors use
haversine on lat/lon (`displacement_errors` in `src/aistraj/eval/metrics.py`). The size of the
gap is small. On the mean forecast in `runs/v_traisformer_s0/predictions_test.npz`, the
heading-frame distance gives 330.67 / 980.76 / 1,812.06 m at +10 / +20 / +30 minutes, against
329.85 / 978.28 / 1,807.45 m with haversine: 0.25 to 0.26 % higher. The oracle numbers carry a
bias of the same order; it does not change any comparison in this ADR.

Result against the paper. The paper reports 1, 2 and 3 hours, in nautical miles, with its
best-of-16 rule (`docs/research/07-traisformer.md`, Table I). Its TrAISformer 1 hour number is
0.48 nmi, which is 0.889 km (derived). Our numbers are for 10 to 30 minutes, so the two are not
directly comparable. The paper's Table I horizon convention is unverified
(`docs/research/07-traisformer.md`, section 10). The gap that the research note records:

- Grid and horizon: 1-minute steps, not 10-minute steps (research note D1), and the horizon is
  defined as steps after the last observed frame (X4).
- History: 30 minutes, not 3 hours (D2). The paper argues that long history matters at waypoints.
- Region and period: a 3.0 degree latitude box, and 1 to 28 March 2024, not the 2019 period (D4,
  Section 8).
- Split: held-out vessels, not a time split (D7).
- Point rule: the mean of 16 samples here. The paper reports best-of-16 per trajectory and the
  authors' code reports the per-step minimum (X3, D8).
- Size: about 3.5 million parameters, not the derived 57 million (D9).
- Heading frame and bins: 100 m bins in a heading frame, not 0.01 degree absolute bins (D10).

We ran one configuration and no ablation, so we cannot split this gap among these causes.

## Seeds and limits

- One seed (seed 0). The seed spread is not known, so the difference to GRU+MDN (17 to 128 m) is
  a single-run comparison.
- The run stopped once and was resumed from `last.pt` at zero-based epoch 17 (see Results). The
  cause of the stop is not recorded, and the effect of the resume on the final weights was not
  checked.
- The selected checkpoint is the last epoch of a 30-epoch cosine schedule, with the learning rate
  near zero, and validation NLL was still falling slowly. A longer schedule could select a
  different model. It was not tested.
- The GPU predictions are git-ignored. The CPU evaluation checks them against the targets (SHA-1)
  and the config hash `f9826027ed02`. The evaluation ran with no config hash warning.
