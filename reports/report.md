---
title: "Short-horizon vessel trajectory prediction from AIS data, with calibrated uncertainty"
subtitle: "PAAML506 Deep Learning, VIT MSc AI/ML, problem P02"
author: "avianthonf"
date: "13 December 2026"
status: "Final."
---

# 1. Abstract

Vessel positions 10, 20 and 30 minutes ahead are predicted from 30 minutes of AIS history for the Kattegat and the Øresund, using Danish Maritime Authority data for March 2024. Three deep sequence models (GRU, LSTM and a non-autoregressive Transformer) are compared with stay-still, constant-velocity (CV), constant-turn-rate (CTRV) and Kalman baselines on 37,099 test windows from 175 vessels unseen in training. The best deep model, the LSTM, has a mean error of 345, 931 and 1,589 m at +10, +20 and +30 minutes, against 418, 1,252 and 2,262 m for CV. For each deep model, the paired vessel-bootstrap difference from CV excludes zero at every horizon. The 90% split-conformal regions of the deep models cover 88.7 to 90.6% of test windows. At +10 minutes the median errors are close to CV (CV 101 m; deep models 113 to 115 m), so most of the gain comes from the hardest cases. Reduced-scale ablations show that the choice of loss matters most. Fine-tuning on a small amount of target data helps at +30 minutes but not at +10.

# 2. Introduction

## 2.1 Problem

The task is to predict where a ship will be 10, 20 and 30 minutes after the last reported position. The input is 30 minutes of past positions and speeds from the Automatic Identification System (AIS). The output is a predicted position for each horizon, with a region that should contain the true position at a stated rate.

The data come from the Danish Maritime Authority (DMA). The study area is a box over the Kattegat and the Øresund, east of Jutland (`docs/data_card.md`, section 3).

## 2.2 Why 10 to 30 minutes, with uncertainty

Forecasts at these horizons are short enough to use current motion, and long enough to show how a vessel's course and speed change. Busy waters such as the Øresund have many vessels close together. A forecast that gives a point without a region can look more certain than it is.

The project does not claim any operational use. The data card says the data are for research on this region only, and "not for navigation, collision avoidance, or any operational or safety decision" (`docs/data_card.md`, section 8).

## 2.3 Contributions

1. A reproducible pipeline from daily DMA files to windows that are split by vessel and by date, with a leakage check (`docs/data_card.md`, sections 4 and 5; `docs/decisions/0008-train-val-test-splits.md`).
2. Four simple baselines: stay still, constant velocity (CV), constant turn rate and velocity (CTRV), and a Kalman filter (`docs/decisions/0009-baselines.md`).
3. GRU, LSTM and Transformer models that predict a residual over constant velocity, with a bivariate Gaussian output (`docs/decisions/0010-deep-models.md`, `docs/decisions/0011-loss-and-probabilistic-head.md`).
4. A robust loss on the mean, with the Gaussian head trained on the detached mean, and checkpoint selection on validation ADE (`docs/decisions/0020-select-metric-val-ade.md`, `docs/decisions/0021-robust-mean-loss.md`).
5. Split conformal regions at the 50 % and 90 % levels, with raw and calibrated coverage reported (`docs/decisions/0012-conformal-calibration.md`).
6. An evaluation with per-horizon metrics and vessel-level bootstrap intervals (`docs/decisions/0013-metrics-and-significance.md`).

# 3. Related work

This section summarises `docs/research/SUMMARY.md`. The numbers quoted from the literature are the values that the summary reports. They use different protocols from ours, and they are not our results.

**Short horizons are not well covered.** The research summary finds few sources that report 10 to 30 minute errors in metres (`docs/research/SUMMARY.md`, section 1, item 5). EnvShip, on DMA data, reports 10 minute ADE values for constant velocity, dead reckoning and a temporal convolutional network (TCN) ([arXiv 2606.15240](https://arxiv.org/abs/2606.15240)). A physics-informed neural network paper reports average displacement error reductions of up to 32% across models and datasets, and its abstract gives no forecast horizon ([arXiv 2506.12029](https://arxiv.org/abs/2506.12029)).

**TrAISformer and best-of-N headlines.** TrAISformer uses a discretised grid head on DMA data from 2019 ([arXiv 2109.03958](https://arxiv.org/html/2109.03958v4)). Its headline numbers are the best of 16 samples. A 2026 study finds that a best-of-16 oracle lowers its error by 2.1 to 3.2 times, and that a noise-perturbed constant-velocity predictor gets about three fifths of that gain. The same study finds that sharing vessels between training and test lowers the one-hour error by 23 to 30 % ([arXiv 2609.25827](https://arxiv.org/abs/2609.25827)) (`docs/research/SUMMARY.md`, section 1, item 6). For these reasons we report single-sample scores only.

**Grid heads are coarse here.** TrAISformer's cells are about 1.1 km in latitude. That is larger than the 10 to 30 minute errors, so we use a Gaussian regression head on a constant-velocity residual (`docs/research/SUMMARY.md`, section 1, item 7; `docs/decisions/0007-coordinate-frame-and-features.md`).

**Recurrent encoder-decoders.** Recurrent encoder-decoders are a standard choice for AIS prediction ([Capobianco et al., arXiv 2101.02486](https://arxiv.org/abs/2101.02486)). EnvShip reports that a non-autoregressive Transformer did not beat LSTM and TCN at 60 minutes (`docs/decisions/0010-deep-models.md`).

**Uncertainty.** A bivariate Gaussian trained by negative log-likelihood is a low-cost region model ([Social LSTM, CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/Alahi_Social_LSTM_Human_CVPR_2016_paper.html)). Beta-NLL is a common fix for unstable variance heads ([arXiv 2203.09168](https://arxiv.org/abs/2203.09168)). Split conformal prediction gives a finite-sample marginal coverage guarantee under exchangeability ([Angelopoulos and Bates, arXiv 2107.07511](https://arxiv.org/abs/2107.07511)). Multivariate standardized residuals, which give Mahalanobis-distance scores for split conformal regression, are described in [Braun et al., arXiv 2507.20941](https://arxiv.org/pdf/2507.20941). Adaptive conformal inference, which adjusts the level online, is in [arXiv 2106.00170](https://arxiv.org/abs/2106.00170). Conformal prediction has been used for safe planning in dynamic environments, and that paper mentions LSTM predictions ([Lindemann et al., arXiv 2210.10254](https://arxiv.org/abs/2210.10254)).

**Baselines.** CTRV is described by [Schubert et al. (2008)](https://www.semanticscholar.org/paper/4c87cf268bef27a01b34eac7566770102c877cfa). Its original paper covers road vehicles, so the vessel parameters here are our choice (`docs/decisions/0009-baselines.md`).

**Data handling.** The TrAISformer filter is the starting point for our cleaning rules ([arXiv 2109.03958](https://arxiv.org/html/2109.03958v4)). The alpha-method framework paper surveys cleaning rules from the literature, including a 10 minute gap and a SOG window of 2 to 20 kn ([Paulig and Okhrin, arXiv 2407.04402](https://arxiv.org/html/2407.04402v3)). We do not use the 20 kn cap, because it would remove fast craft (`docs/decisions/0004-cleaning-thresholds.md`). Reports of GPS jamming in the Baltic concern waters outside our box (`docs/data_card.md`, section 7).

# 4. Data

## 4.1 Source and licence

- Provider: Danish Maritime Authority, historical AIS data. Landing page: <https://www.dma.dk/safety-at-sea/navigational-information/ais-data>.
- Files: one zip per day, `2024/aisdk-2024-03-DD.zip`. The zips are deleted after ingest (`docs/data_card.md`, section 2).
- Licence: **unverified.** The DMA conditions-of-use page returned HTTP 404 when checked. The terms in the data card come from a search summary and must be read from the primary text before any redistribution (`docs/data_card.md`, section 2).
- No raw or processed data are committed.

## 4.2 Region, period and classes

- Region: latitude 55.0 to 58.0 N, longitude 10.3 to 13.0 E. The box extends the TrAISformer box so that the whole Øresund is inside it (`docs/decisions/0003-data-range-and-region.md`).
- Period: 2024-03-01 to 2024-03-28, 28 daily files. A pilot used 7 days for pipeline work. No pilot numbers are used in this report.
- Vessels: Class A only. Base stations, AtoN and SAR transponders are dropped (`docs/decisions/0004-cleaning-thresholds.md`).

## 4.3 Cleaning

The rules are named values in `configs/data.yaml`. Counts are summed over the 28 days (`docs/data_card.md`, section 4).

| Step | Rule | Rows removed |
|---|---|---|
| Ingest | Keep the box and Class A | 451,740,487 read; 166,310,138 kept |
| MMSI | Nine digits, first digit 2 to 7 | 637,447 |
| Duplicates | Exact duplicates, then first fix per (MMSI, timestamp) | 68,760,094 (41.3 % of cleaning input) |
| Implied speed | Drop a fix implying more than 40 kn | 439,514 |
| Short voyages | Drop voyages under 60 min | 712,801 |
| Output | Rows kept after cleaning | 95,760,282 (29,114 voyages) |

Other rules: a voyage splits after a gap above 10 minutes. SOG above 50 kn is set to NaN, and so are impossible heading and COG values. Positions must be valid and inside the box.

The duplicate rate here (41.3 %) differs from the 27.3 % that ADR 0004 measured on one 2026 slice. The two definitions differ, and the reason for the gap is not known (`docs/data_card.md`, section 7).

## 4.4 Resampling and windows

- Each voyage is resampled to a 1-minute grid. Positions are interpolated linearly in a local frame. COG is interpolated through sine and cosine (`docs/decisions/0005-resampling-interval.md`).
- A window has 30 minutes of history and 30 future minutes. Anchors are taken every 5 minutes. A window is dropped when its median history SOG is below 1 kn (`docs/decisions/0006-windowing-and-history.md`).
- Each window is centred on its anchor and rotated so that +x follows the anchor's course over ground (`docs/decisions/0007-coordinate-frame-and-features.md`).
- Arrays per window: `X_seq` (30 steps of x and y in km, SOG/10, sin and cos of the course difference, and minutes before the anchor), `X_static` (ship-type group, length, width, missing flag), and `Y` and `Y_cv` (true and CV future offsets in metres) (`docs/data_card.md`, section 4).
- The number of windows dropped by the stationary rule is not recorded in any file.

## 4.5 Splits

Splits are by vessel and by date (`docs/decisions/0008-train-val-test-splits.md`).

- Vessels are assigned by a SHA-256 hash of MMSI: 70 % train, 15 % validation, 15 % test.
- The validation vessels are split again into `val_es` (early stopping) and `calib` (conformal calibration). A vessel is in one of these only.
- Dates (UTC): train 03-01 to 03-18; validation 03-19 to 03-22; test 03-23 to 03-28. A window is kept only if its whole span is inside its split's date range.

| Split | Days | Vessels | Windows |
|---|---|---|---|
| train | 03-01 to 03-18 (18) | 1,440 | 475,991 |
| val_es | 03-19 to 03-22 (4) | 93 | 13,417 |
| calib | 03-19 to 03-22 (4) | 78 | 15,558 |
| test | 03-23 to 03-28 (6) | 175 | 37,099 |
| Total | | 1,786 | 542,065 |

The build checks for leakage. The data card records zero shared vessels between any pair of splits (`docs/data_card.md`, section 5).

Windows overlap, so the window counts overstate the number of independent samples.

## 4.6 Known differences between splits

Ship-group shares differ between splits. The test split has no HSC windows, and calib and test differ in fishing share and median speed (`docs/data_card.md`, sections 6.1 and 6.2). Results on test should not be read as representative of train or calib.

# 5. Methods

## 5.1 Task

Given a window's history, predict the position offset at each minute of the 30-minute future. Report errors at +10, +20 and +30 minutes. The models predict in the local frame. Errors are computed in latitude and longitude (`docs/decisions/0007-coordinate-frame-and-features.md`).

## 5.2 Baselines

- **Stay still.** The last observed position at every horizon. This is the floor that every model must beat (`docs/decisions/0009-baselines.md`).
- **Constant velocity (CV).** A straight line at the last reported SOG and COG.
- **Constant turn rate and velocity (CTRV).** The turn rate is the robust slope of unwrapped COG over the last 5 minutes. The window is a fixed design choice and was not tuned on test data.
- **Kalman filter.** A constant-velocity filter in local metres, written in numpy. Process and measurement noise are fitted on the training split by grid search, maximising likelihood. Validation and test data are not used for the fit (`docs/decisions/0009-baselines.md`).

## 5.3 Deep sequence models

- **GRU encoder-decoder.** Two layers, 128 hidden units, dropout 0.1, static features on. The decoder produces 30 steps (`configs/models/gru.yaml`; `docs/decisions/0010-deep-models.md`).
- **LSTM encoder-decoder.** The same setup with an LSTM cell. It is a cell-type ablation.
- **Transformer.** An encoder with 3 layers, d_model 64 and 4 heads, with sinusoidal positions. The decoder has 30 learned horizon queries that cross-attend to the encoder, so it is non-autoregressive. Attention maps are saved (`docs/decisions/0010-deep-models.md`).

Parameter counts: GRU 373,925; LSTM 491,941; Transformer 204,549. They are counted from the built models (`count_parameters` in `src/aistraj/models/registry.py`) and recorded in each run's `summary.json`. Both recurrent models must stay under about 0.5 M parameters (`docs/decisions/0010-deep-models.md`).

**Residual over CV.** The deep models predict a residual over the CV position. The mean is the CV position plus a scaled network output (`docs/decisions/0021-robust-mean-loss.md`).

## 5.4 Output head

For each horizon the network outputs a mean, log sigma for x and y, and a correlation term. The correlation is bounded as rho = 0.99 tanh(.). Sigma is floored at 1 m (`docs/decisions/0011-loss-and-probabilistic-head.md`; `configs/models/gru.yaml`).

## 5.5 Losses

- **Mean loss (default for GRU, LSTM and Transformer): Huber, delta 500 m.** The residuals are heavy tailed and skewed. A loss that fits the conditional mean moves every prediction towards the tail. Huber is quadratic near zero and linear in the tail (`docs/decisions/0021-robust-mean-loss.md`).
- **Head loss: Gaussian NLL of the detached mean, weight 1.0.** The NLL trains sigma and rho only. It cannot pull the mean back to the tail (`docs/decisions/0021-robust-mean-loss.md`).
- **Earlier design.** ADR 0011 specified a 2-epoch MSE warm-up before the NLL. The Huber default sets the warm-up to 0 epochs and turns off teacher forcing (`configs/models/gru.yaml`; `docs/decisions/0021-robust-mean-loss.md`). ADR 0011 remains the record of the NLL head.
- **Ablations (Section 8).** The reduced-scale GRU arms are: history of 20 and 10 minutes; no static features; loss MSE, NLL and beta-NLL (beta 0.5, as in ADR 0011); LSTM cell; MC dropout with 20 samples; and a 3-seed ensemble. The Huber mean loss is the default, and it is the reference for every arm.

The Huber default came from an escalated task. Two Haiku attempts failed to find the cause of a residual GRU that did not match CV. A Sonnet run then found the heavy-tailed residual (`docs/escalations.md`, entry 1).

## 5.6 Checkpoint selection

The best checkpoint and early stopping use validation ADE, the mean Euclidean error over the horizon (`docs/decisions/0020-select-metric-val-ade.md`). ADR 0010 first specified validation NLL. ADR 0020 changes the default to ADE, and NLL is still logged each epoch. Runs selected on NLL are not comparable with runs selected on ADE, and each result states which one it used.

## 5.7 Uncertainty calibration

- Split conformal, fitted per horizon on the `calib` split (78 vessels, 15,558 windows).
- Score: Mahalanobis distance under the predicted Gaussian for the probabilistic models and the Kalman filter. Euclidean radius for stay still, CV and CTRV.
- Quantile index: ceil((n + 1) p) / n, with p = 0.5 and p = 0.9.
- Raw and calibrated coverage are both reported.
- Adaptive conformal inference is a sensitivity check on the time-ordered test set (`docs/decisions/0012-conformal-calibration.md`).
- MC dropout (20 passes) and a 5-member ensemble are optional. They are not run (`PLAN.md`, Phase 3).

## 5.8 Training

- Optimiser: AdamW, learning rate 1e-3, weight decay 1e-4. The brief named Adam, but the decision record and the code use AdamW (`docs/decisions/0010-deep-models.md`).
- Batch size 256. One epoch of learning-rate warm-up, then a cosine schedule. Gradient clipping at 1.0 (`configs/models/gru.yaml`; `docs/decisions/0010-deep-models.md`).
- Regularisation: dropout (0.1 in the GRU config; ADR 0010 allows 0.1 to 0.2), weight decay, LayerNorm in the Transformer, gradient clipping, and early stopping with patience 5 on validation ADE.
- Initialisation: Xavier. Orthogonal recurrent weights for the GRU (`docs/decisions/0010-deep-models.md`).
- Up to 30 epochs. Each CPU run is capped at 60 minutes. If a run is estimated to exceed that, the training windows are cut by a seeded subsample, and the cut is recorded (`docs/decisions/0015-compute-plan.md`).
- No teacher forcing in the Huber default (`configs/models/gru.yaml`, `tf_start: 0`).
- Seed 0 in the GRU config. The thread count is read from `nproc`.

# 6. Experimental setup

## 6.1 Metrics

Per horizon (+10, +20, +30 minutes), as set in `docs/decisions/0013-metrics-and-significance.md`:

- Mean and median haversine error in metres, computed with geographiclib on WGS84.
- ADE (mean over the 1 to 30 minute steps) and FDE (the +30 minute error).
- Along-track and cross-track error, relative to the true heading.
- Coverage at 50 % and 90 %, raw and calibrated.
- Mean and median region area in km² at both levels.
- Negative log-likelihood, and the energy score where a model gives samples (scoringrules).
- Inference time in ms per sample.

Breakdowns: ship-type group, speed bands (1 to 5, 5 to 10, 10 to 15, above 15 kn), and straight or manoeuvring (change in COG over the future 30 minutes above 20°).

Best-of-N is not the headline. Any best-of-N number is labelled and set next to the single-sample number.

## 6.2 Uncertainty of the estimates

Intervals come from a paired bootstrap over vessels. There are 1,000 resamples, and the intervals are 95 %. The resampled quantity is the error difference from the best baseline. Groups with too few vessels are reported without intervals (`docs/decisions/0013-metrics-and-significance.md`).

Pre-specified and exploratory comparisons are kept apart. Each deep model against CV, paired per horizon, is pre-specified. All ablation and transfer comparisons are exploratory.

## 6.3 Sanity checks

These checks come from `CLAUDE.md`, section h:

- Baselines beat stay still.
- Error grows with the horizon: 10 minutes below 20 minutes below 30 minutes.
- Conformal coverage on the test set is within a few points of the nominal level.
- No vessel appears in both train and test.
- Results that look too good are checked for leakage first.

## 6.4 Compute

The compute is CPU-only. The container has 4 vCPUs (Intel Xeon, 2.10 GHz), 15 GiB of RAM with no swap, and no GPU. Python is 3.13.18. These values were measured on 2026-12-13 (`docs/environment.md`).

- The budget is 60 minutes per CPU training run. A run estimated above about 2 hours moves to the GPU path (`docs/decisions/0015-compute-plan.md`).
- A GPU path is prepared (`docs/gpu.md`, `docs/decisions/0019-gpu-path.md`). No GPU job has been run. Numerical agreement between CPU and GPU runs has not been measured (`docs/decisions/0022-trainer-device.md`).
- Measured training speed at 2 threads: about 0.99 ms per window for the GRU, 0.95 for the LSTM and 1.32 for the Transformer. One epoch over the main training split (475,991 windows) is therefore about 8, 8 and 10.5 minutes.

# 7. Results

## 7.1 Main test results

The main test uses 37,099 windows from 175 test vessels. The conformal regions are fitted on the calibration split, which has 15,558 windows from 78 vessels. The tables below are copied from `reports/RESULTS.md`, which `scripts/make_results_md.py` writes from the evaluation outputs. Mean and median are haversine errors in metres. Intervals are 95% percentile intervals from a vessel-cluster bootstrap with 1,000 resamples (ADR 0013). Coverage and area refer to the conformal 90% region.

**+10 minutes**

| Model | Mean error m [95% CI] | Median error m [95% CI] | Conformal 90% coverage | 90% region area km² (median) |
|---|---|---|---|---|
| `stay_still` | 2,648 [2,397, 2,911] | 2,915 [2,511, 3,202] | 93.1% | 68.938 |
| `cv` | 418 [323, 523] | 101 [86, 125] | 84.5% | 1.977 |
| `ctrv` | 519 [409, 643] | 153 [131, 189] | 84.6% | 3.517 |
| `kalman` | 444 [345, 556] | 120 [104, 148] | 84.6% | 2.252 |
| `gru` | 350 [283, 421] | 114 [99, 138] | 88.7% | 0.607 |
| `lstm` | 345 [283, 411] | 115 [99, 137] | 89.2% | 0.657 |
| `transformer` | 354 [288, 422] | 113 [95, 140] | 88.8% | 0.561 |

**+20 minutes**

| Model | Mean error m [95% CI] | Median error m [95% CI] | Conformal 90% coverage | 90% region area km² (median) |
|---|---|---|---|---|
| `stay_still` | 5,153 [4,643, 5,695] | 5,618 [4,706, 6,318] | 93.6% | 271.259 |
| `cv` | 1,252 [973, 1,569] | 370 [304, 499] | 84.0% | 21.003 |
| `ctrv` | 1,562 [1,298, 1,875] | 604 [504, 786] | 85.4% | 37.351 |
| `kalman` | 1,289 [1,005, 1,612] | 415 [340, 546] | 84.5% | 22.533 |
| `gru` | 932 [800, 1,067] | 366 [316, 431] | 89.3% | 7.803 |
| `lstm` | 931 [799, 1,065] | 365 [319, 424] | 89.3% | 7.910 |
| `transformer` | 946 [818, 1,081] | 366 [314, 434] | 89.5% | 8.037 |

**+30 minutes**

| Model | Mean error m [95% CI] | Median error m [95% CI] | Conformal 90% coverage | 90% region area km² (median) |
|---|---|---|---|---|
| `stay_still` | 7,522 [6,716, 8,381] | 8,196 [6,847, 9,375] | 93.9% | 601.724 |
| `cv` | 2,262 [1,812, 2,784] | 820 [652, 1,103] | 86.0% | 76.834 |
| `ctrv` | 2,723 [2,354, 3,124] | 1,294 [1,090, 1,579] | 88.0% | 130.380 |
| `kalman` | 2,305 [1,853, 2,836] | 884 [718, 1,157] | 86.3% | 79.192 |
| `gru` | 1,602 [1,425, 1,781] | 724 [637, 816] | 90.1% | 32.116 |
| `lstm` | 1,589 [1,412, 1,766] | 706 [628, 798] | 90.3% | 35.630 |
| `transformer` | 1,615 [1,441, 1,803] | 716 [625, 808] | 90.6% | 33.899 |

![Mean displacement error at +10, +20 and +30 minutes for all seven models, with 95% bootstrap bands. Made by `scripts/make_figures.py` (`reports/figures/README.md`).](figures/error_vs_horizon.png)

The deep models improve the mean, but the median changes less. At +10 minutes CV has a median of 101 m, and the deep models are at 113 to 115 m. At +30 minutes the deep-model medians (706 to 724 m) are below CV (820 m), and the mean gap is larger (1,589 to 1,615 m against 2,262 m). Section 9.1 discusses this.

## 7.2 Paired differences from CV

The paired difference is the mean of (model error minus CV error) for each vessel-resampled bootstrap draw. Negative values mean the model is better than CV. The intervals are from the same bootstrap.

| Model | Horizon | Difference m [95% CI] |
|---|---|---|
| `gru` | +10 | -67 [-110, -31] |
| `gru` | +20 | -320 [-560, -133] |
| `gru` | +30 | -660 [-1,127, -283] |
| `lstm` | +10 | -73 [-124, -31] |
| `lstm` | +20 | -321 [-565, -132] |
| `lstm` | +30 | -673 [-1,151, -289] |
| `transformer` | +10 | -64 [-111, -25] |
| `transformer` | +20 | -307 [-534, -124] |
| `transformer` | +30 | -646 [-1,097, -269] |

Each deep model is better than CV at every horizon, and each interval excludes zero. The gain is about 15 to 18% of the CV mean error at +10 minutes and about 29 to 30% at +30 minutes. The Kalman filter and CTRV are worse than CV at every horizon, with intervals that exclude zero (`reports/RESULTS.md`).

## 7.3 Coverage and region area

| Model | Horizon | Nominal | Raw coverage | Conformal coverage | Conformal gap (pts) | Area km² (mean) |
|---|---|---|---|---|---|---|
| `gru` | +10 | 50% | 78.5% | 46.9% | -3.1 | 0.135 |
| `gru` | +10 | 90% | 89.9% | 88.7% | -1.3 | 2.348 |
| `gru` | +20 | 50% | 74.1% | 46.9% | -3.1 | 0.721 |
| `gru` | +20 | 90% | 87.4% | 89.3% | -0.7 | 16.828 |
| `gru` | +30 | 50% | 71.1% | 48.0% | -2.0 | 2.100 |
| `gru` | +30 | 90% | 86.4% | 90.1% | +0.1 | 47.568 |
| `lstm` | +10 | 50% | 78.7% | 46.5% | -3.5 | 0.122 |
| `lstm` | +10 | 90% | 90.0% | 89.2% | -0.8 | 2.364 |
| `lstm` | +20 | 50% | 74.8% | 46.9% | -3.1 | 0.710 |
| `lstm` | +20 | 90% | 88.1% | 89.3% | -0.7 | 16.749 |
| `lstm` | +30 | 50% | 72.6% | 48.7% | -1.3 | 2.183 |
| `lstm` | +30 | 90% | 87.3% | 90.3% | +0.3 | 49.804 |
| `transformer` | +10 | 50% | 78.2% | 47.6% | -2.4 | 0.132 |
| `transformer` | +10 | 90% | 89.8% | 88.8% | -1.2 | 2.506 |
| `transformer` | +20 | 50% | 75.2% | 47.8% | -2.2 | 0.686 |
| `transformer` | +20 | 90% | 88.2% | 89.5% | -0.5 | 16.458 |
| `transformer` | +30 | 50% | 73.4% | 48.8% | -1.2 | 1.996 |
| `transformer` | +30 | 90% | 88.0% | 90.6% | +0.6 | 48.623 |

![Conformal coverage on the test windows against the nominal level, averaged over horizons. Made by `scripts/make_figures.py`.](figures/coverage_vs_nominal.png)

Conformal 90% coverage is 88.7 to 90.6% for the three deep models, and 84.0 to 86.0% for CV. At +30 minutes the median 90% region is 32 to 36 km² for the deep models and 77 km² for CV. The raw Gaussian of each deep model covers 71.1 to 78.7% at the nominal 50% level, so it is too wide before calibration. After conformal calibration, the 50% coverage of the deep models is 46.5 to 48.8%.

## 7.4 Breakdowns

Breakdowns have no intervals (ADR 0013), and groups with few vessels are less reliable. The figures below are from `reports/RESULTS.md`.

- **Manoeuvre (+30 minutes).** In manoeuvring windows (14,499), CV has a mean error of 4,314 m, and the deep models have 2,691 to 2,756 m. That is 1,558 to 1,623 m below CV. In straight windows (22,600), CV is at 945 m and the deep models at 869 to 884 m, which is 61 to 76 m below CV. The gain is concentrated in manoeuvring windows.
- **Speed band (+30 minutes).** The deep models are below CV in every speed band at every horizon. At +30 minutes, the LSTM has 944 m against 1,232 m for CV in the 1 to 5 kn band (6,953 windows), and 3,338 m against 5,321 m for CV in the 15 kn and above band (3,136 windows).
- **Ship group (+30 minutes).** For the GRU, the mean error is below CV in every group. Cargo has the smallest gap (1,377 m against 1,421 m for CV). Passenger has the largest (1,745 m against 4,515 m), but it has 8 vessels and 3,797 windows.

![Mean error at +30 minutes by manoeuvre, per model, with window counts. Made by `scripts/make_figures.py`.](figures/error_by_manoeuvre.png)

## 7.5 Case panels

![Case panel for a turn at +30 minutes (window 13177): the largest course change of 45 to 120 degrees at 8 kn or more, with the reported SOG matching the track. The best model (LSTM) has a +30-minute error of 2,948 m, at the 83rd error percentile. Made by `scripts/make_figures.py` (`reports/figures/README.md`).](figures/case_turn.png)

![Transformer cross-attention from forecast step to history step, averaged over 2,000 seeded test windows, and for the turn window 13177. The figure is descriptive, and the report does not claim a mechanism from it. Made by `scripts/make_figures.py`.](figures/attention_map.png)

## 7.6 Sanity checks

The checks are from `CLAUDE.md`, section (h). They are reported as in `reports/RESULTS.md`.

| Check | Result | Status |
|---|---|---|
| 1. Baselines beat stay still | All three baselines beat stay still at +10, +20 and +30 minutes | Pass |
| 2. Error grows with the horizon | Holds for all seven models | Pass |
| 3. Conformal coverage within 5 points of nominal | Largest deviation 6.00 points (CV). CTRV 5.36, Kalman 5.48, stay still 3.90, LSTM 3.46, GRU 3.14, Transformer 2.40 | Fail |
| 4. No vessel shared between splits | 0 shared MMSI across train, calibration, test and validation (early stopping) | Pass |

Check 3 fails for the baselines and for stay still, and the deep models are within 3.5 points. The conformal guarantee is marginal and assumes that calibration and test windows are exchangeable. The likely cause is that the calibration days (2024-03-19 to 03-22) are easier than the test days (2024-03-23 to 03-28). The CV mean error at +10 minutes is 283.3 m on calibration against 418.9 m on test, from the per-split table in `docs/data_card.md`, section 6.2. That table uses the data card's own CV distance, so it differs slightly from the 418 m haversine value in `reports/RESULTS.md`.

# 8. Ablations

## 8.1 Setup

The ablations are reduced-scale GRU runs: 100,000 training windows and 3 epochs, evaluated on the full test set of 37,099 windows. Each arm changes one factor from the reference, which uses the Huber mean loss, 30 minutes of history and static features. The static features are the ship-type group, length, width and a missing flag. The ablation and transfer tables are `reports/results/ablations/summary.csv` and `reports/results/transfer/summary.csv`, with the same metrics as the main test. The design is in `configs/eval_ablations.yaml`, `configs/eval_transfer.yaml` and `scripts/run_ablations.py` (ADR 0025).

## 8.2 Ablation arms

Mean test error in metres on the full test set. The last column is the arm minus the reference at +30 minutes, using the rounded values shown.

| Arm | +10 min | +20 min | +30 min | Difference from reference at +30 min (m) |
|---|---:|---:|---:|---:|
| Reference (Huber mean loss, 30 min history, static features) | 370 | 1,008 | 1,822 | 0 |
| History 20 min | 374 | 1,029 | 1,844 | +22 |
| History 10 min | 378 | 1,044 | 1,881 | +59 |
| No static features | 370 | 1,035 | 1,918 | +96 |
| Loss MSE | 390 | 1,045 | 1,875 | +53 |
| Loss NLL | 404 | 1,208 | 2,221 | +399 |
| Loss beta-NLL (beta 0.5) | 396 | 1,099 | 2,049 | +227 |
| LSTM cell | 368 | 1,004 | 1,814 | −8 |
| MC dropout, 20 samples | 371 | 1,009 | 1,823 | +1 |
| 3-seed ensemble | 371 | 1,013 | 1,837 | +15 |

- **Loss.** Among the loss choices, Huber has the lowest error at every horizon. MSE is 20 m worse at +10 minutes and 53 m worse at +30 minutes. Beta-NLL is 227 m worse at +30 minutes. The NLL head is worst, at 404 m at +10 minutes and 2,221 m at +30 minutes. The gap grows with the horizon.
- **Static features.** Removing them makes no difference at +10 minutes and costs 96 m at +30 minutes (1,918 m against 1,822 m).
- **History length.** A 20-minute history is 4, 21 and 22 m worse at +10, +20 and +30 minutes. A 10-minute history is 8, 36 and 59 m worse. The effect is small at +10 minutes and larger at +30 minutes.
- **LSTM and GRU.** The LSTM cell is 2, 4 and 8 m below the GRU reference. We do not interpret differences of under 10 m at this scale.
- **MC dropout and ensembling.** MC dropout with 20 samples changes the error by at most 1 m. The 3-seed ensemble is 1, 5 and 15 m worse than the reference. Neither gives an accuracy gain at this scale.
- **Coverage.** After conformal calibration, the 90% coverage of every ablation arm is between 86.4% and 88.5% on the test set (`reports/results/ablations/coverage.csv`).

## 8.3 Transfer

The test split has passenger vessels only: no HSC vessel is in test (Section 4.6). The transfer arms are therefore evaluated on 3,797 passenger test windows from 8 vessels. With so few vessels the intervals are wide, and the comparison is fragile, so the transfer results are exploratory. The pretrained model is trained on cargo and tanker vessels. The fine-tuned model starts from it and is trained on 10% of the target data. The scratch model is trained on the same 10% without pretraining.

| Model | +10 min | +20 min | +30 min | 50% conformal coverage at +10 / +20 / +30 min (%) |
|---|---:|---:|---:|---|
| Stay still | 3,092 | 6,034 | 8,649 | 61.8 / 61.8 / 61.9 |
| CV | 835 | 2,535 | 4,515 | 26.1 / 23.1 / 23.4 |
| CTRV | 1,028 | 2,967 | 4,652 | 28.8 / 25.7 / 28.2 |
| Trained from scratch on 10% target data | 683 | 1,631 | 3,231 | 26.0 / 34.4 / 27.5 |
| Fine-tuned on the same 10% target data | 688 | 1,591 | 2,886 | 32.1 / 33.5 / 29.0 |
| Pretrained on cargo and tanker, no fine-tuning | 812 | 2,421 | 4,354 | 30.4 / 24.1 / 23.4 |

Fine-tuning helps at +30 minutes: 2,886 m against 3,231 m from scratch, which is 10.7% lower. At +20 minutes it is 2.5% lower (1,591 m against 1,631 m). At +10 minutes it is 0.8% higher (688 m against 683 m). Fine-tuned models are 17.5%, 37.2% and 36.1% below CV at +10, +20 and +30 minutes. The pretrained model without fine-tuning is worse than the scratch model at +30 minutes (4,354 m against 3,231 m) and close to CV at that horizon (4,515 m).

The 50% level is missed for this subset (`reports/results/transfer/coverage.csv`). The transfer arms are 15.6 to 26.6 points below the nominal 50% coverage. CV is 23.9 to 26.9 points below, and CTRV is 21.2 to 24.3 points below. Stay still is 11.8 to 11.9 points above nominal. At the 90% level, the transfer arms are within 5.7 points of nominal (`reports/results/transfer/coverage.csv`). This is consistent with a group shift between the calibration split and the passenger windows, which the conformal guarantee does not cover.

## 8.4 Summary

The loss choice matters most. Huber is best of the loss choices at every horizon, and the likelihood losses are worst at +30 minutes. Static features help at the long horizons. History length has a small effect. The LSTM and the GRU are within the differences we interpret. MC dropout and the 3-seed ensemble give no accuracy gain at this scale. Transfer helps at +30 minutes (10.7% lower than scratch) and not at +10 minutes.

# 9. Discussion

## 9.1 Mean and median

The gains are in the mean, and the median changes less. At +10 minutes the mean falls from 418 m (CV) to 345 to 354 m, but the median rises from 101 m to 113 to 115 m. At +30 minutes the mean falls by 646 to 673 m, and the median falls by 96 to 114 m. The gains come from a small number of windows with large CV errors, mostly manoeuvring windows (Section 7.4). A report with medians alone would show the deep models as slightly worse than CV at +10 minutes. A report with means alone would hide that. Both are reported here.

## 9.2 Large errors and data quality

The windows with the largest errors need to be read individually. Window 22311 has the largest 30-minute error of the best model, at 23,669 m. Window 25397 is a case of reported SOG below 1 kn at the anchor while the last five minutes moved above 5 kn. The best model's +30-minute error there is 6,151 m, at the 95th error percentile. Window 13276 is a vessel that stops at the anchor, with reported SOG of 0.48 kn matching the track, and then leaves at about 9 to 10 kn. Its best-model +30-minute error is 7,653 m, at the 97th percentile (`reports/figures/README.md`).

The SOG mismatch is rare: 148 of 37,099 test windows (0.40%) have it. The models take the reported SOG as an input, so an incorrect SOG value moves the forecast. The cleaning rules in Section 4.3 do not test reported SOG against the track.

## 9.3 Baselines

The Kalman filter is worse than CV at every horizon (+26, +37 and +44 m). Its fitted process noise, q = 0.0052, and measurement noise, r = 1.78, are interior points of the grid stored with the run (q from 0.0001 to 1 and r from 0.01 to 10,000, in `runs/kalman_main/kalman.json`). The reported fit used that stored grid. The r grid in `scripts/fit_kalman.py` is different (eight values from 1 to 10,000), so the script and the stored run do not agree on r. The raw Gaussian of the Kalman filter covers 79.7 to 82.9% at the nominal 50% level, so its raw regions are too wide, and calibration shrinks them. CTRV is also worse than CV, by 101 to 462 m. We did not tune the baselines further.

## 9.4 Transformer and recurrent models

The Transformer is 9, 15 and 26 m behind the LSTM at +10, +20 and +30 minutes. The training logs have five epochs of metrics for the GRU and the LSTM, and four for the Transformer (`runs/main_*/metrics.csv`). The CPU budget caps each run at 60 minutes (`docs/decisions/0015-compute-plan.md`), and the configs allow up to 30 epochs. The gap may come from the shorter run. This study does not separate the two causes.

## 9.5 Calibration and shift

The 90% regions hold on the test set for the deep models (88.7 to 90.6%). Check 3 (Section 7.6) fails for the baselines. At the 50% level, every model is 1.2 to 4.9 points below nominal (Section 7.3). The conformal guarantee assumes exchangeability. The calibration days come before the test days, and the transfer subset (Section 8.3) shows a 15.6 to 26.6 point miss at 50% from a group shift. The regions should be read as calibrated for this month and this region only.

## 9.6 Scope and next steps

The study covers one region, one month and Class A vessels only (Section 10.1). The main models trained for 4 to 5 epochs on CPU. The ablations trained for 3 epochs on 100,000 windows. A GPU run would allow the full epoch budget in the configs and full-scale ablations. The GPU path is documented in `docs/gpu.md` and has not been run (Section 10.2).

# 10. Limitations

## 10.1 Data

- **One month, one season.** The data cover March 2024 only. The test split covers 23 to 28 March. Seasonal and weather effects are not sampled (`docs/data_card.md`, section 7).
- **Class A only.** Class B, leisure craft and small vessels are absent. The traffic mix is commercial-heavy.
- **Region.** The box cuts traffic at its edges. Waters east of 13.0 E are outside the data. The effect of Baltic GPS jamming on this box is not checked.
- **Split imbalance.** Train holds 80.6 % of vessels but 87.8 % of windows. Test holds 9.8 % of vessels and 6.8 % of windows. There are no HSC windows in test.
- **Self-reported ship type.** The type is not checked against a register. Types outside the groups, and undefined types, are placed in "other". Vessel types can also be classified from AIS tracks in straits ([Nielsen, arXiv 2509.18109](https://arxiv.org/html/2509.18109v1)); this study uses the self-reported type and does not do that.
- **Interpolation.** Gaps up to 10 minutes are bridged by linear interpolation. The error from this has not been measured (`docs/decisions/0005-resampling-interval.md`).
- **Units and time zone.** SOG is assumed to be in knots, COG in degrees and the timestamp in UTC. None of these is checked against a DMA specification or a known event.
- **Overlapping windows.** Windows are not independent samples.
- **Stationary windows.** Windows with median SOG below 1 kn are dropped. The count is not recorded.
- **Licence.** The terms are unverified, and data cannot be redistributed (`docs/data_card.md`, section 2).

## 10.2 Method and compute

- Models are small, at most about 0.5 M parameters (`docs/decisions/0010-deep-models.md`). A stronger published model, the TCN, was not tested. It is the strongest learned model at 10 minutes in EnvShip (`docs/decisions/0010-deep-models.md`).
- Each CPU run is capped at 60 minutes. If a run is cut, it trains on a seeded subsample of windows, and results are not compared with full-data runs without saying so (`docs/decisions/0015-compute-plan.md`).
- The conformal guarantee is marginal. Test days come after training days, so drift can weaken exchangeability (`docs/decisions/0012-conformal-calibration.md`).
- MC dropout and the ensemble are optional, and they have not been run.
- Seeds: main models seed 0; reference ablation seeds 0, 1, 2; other ablations seed 0. Each other arm has one seed, so differences between arms are not tested for seed variation.
- The GPU path has not been run. Its CUDA code path has no test on a real GPU (`docs/decisions/0022-trainer-device.md`).

# 11. Syllabus mapping

The module titles below follow the brief. The course syllabus text is not in the repository.

| Module | Topic | Where it appears | Status |
|---|---|---|---|
| Module 2 | Regularisation | Weight decay 1e-4, gradient clipping, LayerNorm (`docs/decisions/0010-deep-models.md`) | Configured |
| Module 2 | Dropout | Dropout 0.1 in the GRU config (`configs/models/gru.yaml`) | Configured |
| Module 2 | Early stopping | Patience 5 on validation ADE (`docs/decisions/0020-select-metric-val-ade.md`) | Configured |
| Module 2 | Adam | AdamW, learning rate 1e-3 (`docs/decisions/0010-deep-models.md`) | Configured |
| Module 2 | Initialisation | Xavier; orthogonal recurrent weights for the GRU (`docs/decisions/0010-deep-models.md`) | Configured |
| Module 3 | Transformers | Non-autoregressive Transformer with horizon queries (`docs/decisions/0010-deep-models.md`) | Run; results in Section 7 |
| Module 3 | Transfer learning | Pretrain on cargo and tanker; fine-tune on 10 % of passenger and HSC (`docs/decisions/0016-transfer-learning-experiment.md`) | Run at reduced scale (Section 8.3). The test split has no HSC windows (Section 4.6). |
| Module 4 | RNNs | GRU and LSTM encoders (`docs/decisions/0010-deep-models.md`) | Run; results in Section 7 |
| Module 4 | Seq2seq | GRU and LSTM encoder-decoder with a 30-step decoder | Run; results in Section 7 |
| Module 4 | LSTM and GRU comparison | LSTM as a cell-type ablation | Run as ablation (Section 8.2) |

# 12. Reproducibility

Run from the repository root. The data are git-ignored and are rebuilt from the scripts.

```bash
uv sync                                    # install the locked environment
make lint                                  # ruff lint and format check
make test                                  # uv run pytest -m "not slow"
uv run pre-commit run --all-files          # all pre-commit hooks

# Data (needs the DMA archive over plain HTTP; see docs/environment.md)
uv run python scripts/download_ais.py --config configs/download.yaml
uv run python scripts/build_dataset.py --config configs/data.yaml --period main

# Training (the hash directory is printed by the build)
uv run python scripts/train.py --config configs/models/gru.yaml \
    --data-dir data/processed/b8df54efb1b3/main

# Evaluation (the deep-model entries gru, lstm and transformer are enabled in configs/eval.yaml for this run)
uv run python scripts/evaluate.py --config configs/eval.yaml \
    --set data_dir=data/processed/b8df54efb1b3/main \
    --set kalman_params=runs/kalman_main/kalman.json \
    --set out_dir=runs/eval_main_v2

# Ablations and transfer (run scripts/run_ablations.py first; see configs/eval_ablations.yaml)
uv run python scripts/evaluate.py --config configs/eval_ablations.yaml \
    --set data_dir=data/processed/b8df54efb1b3/main
uv run python scripts/evaluate.py --config configs/eval_transfer.yaml \
    --set data_dir=data/processed/b8df54efb1b3/main

# Results table (reads reports/results; see the check note below)
uv run python scripts/make_results_md.py --results reports/results --out reports/RESULTS.md

# Figures
OMP_NUM_THREADS=1 uv run python scripts/make_figures.py --results runs/eval_main_v2 --runs runs \
    --data-dir data/processed/b8df54efb1b3/main --out reports/figures --no-map
```

The config hash `b8df54efb1b3` and the build commit are recorded in `docs/data_card.md`. The data card's section 10 gives a read-only command for each number. Use the same commit to reproduce a result.

The main evaluation writes to `runs/eval_main_v2`. Its small tables were copied to `reports/results/` (PR #24), and `make_results_md.py` reads that folder. The ablation and transfer tables are in `reports/results/ablations/` and `reports/results/transfer/`.

GPU runs use `docs/gpu.md`. They are not part of this reproduction.

# 13. References

1. Danish Maritime Authority, AIS data. <https://www.dma.dk/safety-at-sea/navigational-information/ais-data>
2. Nguyen, D. and Fablet, R. (2021). TrAISformer: A Transformer Network with Sparse Augmented Data Representation and Cross Entropy Loss for AIS-based Vessel Trajectory Prediction. arXiv preprint arXiv:2109.03958. <https://arxiv.org/html/2109.03958v4>
3. Ma, K., Han, Q., Song, C., Yao, J., Wang, H. and Wu, C. (2026). EnvShip: A Unified Framework for Context-Aware and Cross-Region Vessel Trajectory Forecasting. arXiv preprint arXiv:2606.15240. <https://arxiv.org/abs/2606.15240>
4. Alam, M. M., Soares, A., Rodrigues-Jr, J. F. and Spadon, G. (2025). Physics-Informed Neural Networks for Vessel Trajectory Prediction: Learning Time-Discretized Kinematic Dynamics via Finite Differences. arXiv preprint arXiv:2506.12029. <https://arxiv.org/abs/2506.12029>
5. Raisi, Z. and Had, V. M. N. (2026). Protocol before progress: Leakage-aware evaluation of AIS-based vessel trajectory prediction. Results in Engineering 32, 114381 (per the arXiv comment field); arXiv:2609.25827. <https://arxiv.org/abs/2609.25827>
6. Li, C., Gan, Y., Lan, T., Cai, Y., Liu, X., Lin, R. and Liu, Q. (2024). DiffuTraj: A Stochastic Vessel Trajectory Prediction Approach via Guided Diffusion Process. arXiv preprint arXiv:2410.09550 (submitted to IEEE Transactions on Intelligent Transportation Systems, per the arXiv comment field). <https://arxiv.org/abs/2410.09550>
7. Capobianco et al., recurrent AIS prediction. arXiv:2101.02486. <https://arxiv.org/abs/2101.02486>
8. Capobianco, S., Forti, N., Millefiori, L. M., Braca, P. and Willett, P. (2022). Recurrent Encoder-Decoder Networks for Vessel Trajectory Prediction with Uncertainty Estimation. arXiv preprint arXiv:2205.05404. <https://arxiv.org/abs/2205.05404>
9. Paulig, N. and Okhrin, O. (2024). An open-source framework for data-driven trajectory extraction from AIS data - the alpha-method. arXiv preprint arXiv:2407.04402. <https://arxiv.org/html/2407.04402v3>
10. Nielsen, J. K. (2025). Machine Learning-Based Classification of Vessel Types in Straits Using AIS Tracks. arXiv preprint arXiv:2509.18109. <https://arxiv.org/html/2509.18109v1>
11. Alahi et al., Social LSTM. CVPR 2016. <https://openaccess.thecvf.com/content_cvpr_2016/html/Alahi_Social_LSTM_Human_CVPR_2016_paper.html>
12. Seitzer, M., Tavakoli, A., Antic, D. and Martius, G. (2022). On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks. ICLR 2022 (per the arXiv comment field); arXiv:2203.09168. <https://arxiv.org/abs/2203.09168>
13. Bishop, Mixture density networks (1994). <https://publications.aston.ac.uk/id/eprint/373>
14. Angelopoulos and Bates, conformal prediction. arXiv:2107.07511. <https://arxiv.org/abs/2107.07511>
15. Braun, S., Berta, E., Jordan, M. I. and Bach, F. (2025). Multivariate Standardized Residuals for Conformal Prediction. arXiv preprint arXiv:2507.20941. <https://arxiv.org/pdf/2507.20941>
16. Gibbs, I. and Candès, E. (2021). Adaptive Conformal Inference Under Distribution Shift. arXiv preprint arXiv:2106.00170. <https://arxiv.org/abs/2106.00170>
17. Lindemann, L., Cleaveland, M., Shim, G. and Pappas, G. J. (2022). Safe Planning in Dynamic Environments using Conformal Prediction. arXiv preprint arXiv:2210.10254. <https://arxiv.org/abs/2210.10254>
18. Schubert et al., CTRV (2008). <https://www.semanticscholar.org/paper/4c87cf268bef27a01b34eac7566770102c877cfa>
19. Huber, robust estimation (1964). <https://projecteuclid.org/euclid.aoms/1177703732>
20. Monte Carlo dropout. arXiv:1506.02142. <https://arxiv.org/abs/1506.02142>
21. Deep ensembles. arXiv:1612.01474. <https://arxiv.org/abs/1612.01474>
