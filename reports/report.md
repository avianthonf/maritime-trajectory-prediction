---
title: "Short-horizon vessel trajectory prediction from AIS data, with calibrated uncertainty"
subtitle: "PAAML506 Deep Learning, VIT MSc AI/ML, problem P02"
author: "avianthonf"
date: "14 December 2026"
status: "Final."
---

# 1. Abstract

Vessel positions 10, 20 and 30 minutes ahead are predicted from 30 minutes of AIS history for the Kattegat and the Øresund. The data are from the Danish Maritime Authority (DMA) for March 2024. The split is by vessel, so no vessel is in more than one split. Five deep sequence models are compared with four baselines on 157,924 test windows from 417 vessels. The deep models are a GRU, an LSTM, a Transformer, a temporal convolutional network (TCN) and a GRU with a three-component mixture head (GRU+MDN). The baselines are stay still, constant velocity (CV), constant turn rate and velocity (CTRV), and a Kalman filter.

The ensemble of three GRU+MDN seeds has the lowest mean error: 306 m at +10 minutes, 900 m at +20 and 1,648 m at +30. CV has 347, 1,048 and 1,963 m. Every deep model has a lower mean than CV at every horizon, and the paired vessel-bootstrap intervals of the difference exclude zero. Over all windows the ensemble's median is 8.7 m above CV's at +10 minutes, with a vessel interval from +6.0 to +12.5 m. At +20 and +30 minutes the median difference has an interval that includes zero. On straight segments the ensemble's median is 8, 25 and 42 m above CV's at +10, +20 and +30 minutes, and each interval excludes zero. A past-only turn gate that routes straight tracks to CV does not close the gap (ADR 0035). Taking the geometric median of the same pooled mixture as the point forecast does close the median gap to CV at +10, +20 and +30 minutes, with paired intervals that exclude zero. Its mean is lower than the ensemble mean at +10 and +20 minutes, and not significantly different at +30 (ADR 0036, Section 9.2). The median difference averaged over the horizon (ADE) is not significant.

Split conformal 90% regions of the deep models cover 89.5 to 90.8% of the test windows. On manoeuvring windows, labelled by the future track, the ensemble's 90% region covers 75% of windows at +30 minutes, against 97% on straight windows. With the past-only label (ADR 0046) the same region covers 89% of manoeuvring windows at +30 minutes (vessel interval 86.6 to 90.6%), and 90% of straight windows. Huber loss gives the lowest error of the loss choices tested, at every horizon. The seed-to-seed standard deviations of the mean error are 0.5 to 11 m.

# 2. Introduction

## 2.1 Problem

The task is to predict where a ship will be 10, 20 and 30 minutes after the last reported position. The input is 30 minutes of past positions and speeds from the Automatic Identification System (AIS). The output is a predicted position for each horizon, with a region that should contain the true position at a stated rate.

The data come from the Danish Maritime Authority (DMA). The study area is a box over the Kattegat and the Øresund, east of Jutland (`docs/data_card.md`, section 3).

## 2.2 Why 10 to 30 minutes, with uncertainty

Forecasts at these horizons are short enough to use current motion, and long enough to show how a vessel's course and speed change. Busy waters such as the Øresund have many vessels close together. A forecast that gives a point without a region can look more certain than it is.

The project does not claim any operational use. The data card says the data are for research on this region only, and "not for navigation, collision avoidance, or any operational or safety decision" (`docs/data_card.md`, section 8).

## 2.3 Contributions

1. A reproducible pipeline from daily DMA files to windows. The windows are split by vessel (`docs/decisions/0026-vessel-only-split.md`). Each window carries quality flags (`docs/decisions/0027-quality-flags.md`). A check confirms that no vessel is in two splits (`reports/results/sanity.json`).
2. Four baselines: stay still, constant velocity (CV), constant turn rate and velocity (CTRV), and a Kalman filter (`docs/decisions/0009-baselines.md`).
3. Five deep models: GRU, LSTM and Transformer encoders, a TCN, and a GRU with a three-component mixture head (`docs/decisions/0010-deep-models.md`, `docs/decisions/0028-tcn-and-mixture-head.md`). The reported ensemble is three GRU+MDN seeds, chosen on validation ADE.
4. A robust mean loss, with the Gaussian head trained on the detached mean, and checkpoint selection on validation ADE (`docs/decisions/0020-select-metric-val-ade.md`, `docs/decisions/0021-robust-mean-loss.md`).
5. Three conformal methods: split, Mondrian by ship group, and delayed adaptive conformal inference. Raw and calibrated coverage are reported (`docs/decisions/0012-conformal-calibration.md`, `docs/decisions/0029-conditional-coverage.md`).
6. Breakdowns by traffic density, ship group, speed band and manoeuvre, and skill against CV (`docs/decisions/0030-traffic-density.md`, `docs/decisions/0031-evaluation-extensions.md`).
7. A median-gap analysis against CV, a past-only turn gate that does not close the gap (`docs/decisions/0035-past-only-cv-gate.md`), and a geometric-median point forecast that closes it at each horizon (`docs/decisions/0036-geometric-median-point-forecast.md`).
8. Ablations with paired differences, and seed variation for the five deep models (`docs/decisions/0025-ablation-study.md`, `docs/decisions/0032-converged-training-on-modal.md`).

# 3. Related work

This section summarises `docs/research/SUMMARY.md`. The numbers quoted from the literature are the values that the summary reports. They use different protocols from ours, and they are not our results.

**Short horizons are not well covered.** The research summary finds few sources that report 10 to 30 minute errors in metres (`docs/research/SUMMARY.md`, section 1, item 5). EnvShip, on DMA data, reports 10 minute ADE values for constant velocity, dead reckoning and a temporal convolutional network (TCN) ([arXiv 2606.15240](https://arxiv.org/abs/2606.15240)). A physics-informed neural network paper reports average displacement error reductions of up to 32% across models and datasets, and its abstract gives no forecast horizon ([arXiv 2506.12029](https://arxiv.org/abs/2506.12029)).

**TrAISformer and best-of-N headlines.** TrAISformer uses a discretised grid head on DMA data from 2019 ([arXiv 2109.03958](https://arxiv.org/html/2109.03958v4)). Its headline numbers are the best of 16 samples. A 2026 study finds that a best-of-16 oracle lowers its error by 2.1 to 3.2 times, and that a noise-perturbed constant-velocity predictor gets about three fifths of that gain. The same study finds that sharing vessels between training and test lowers the one-hour error by 23 to 30 % ([arXiv 2609.25827](https://arxiv.org/abs/2609.25827)) (`docs/research/SUMMARY.md`, section 1, item 6). For these reasons we report no best-of-N scores as headline metrics. The TrAISformer headline is the mean of its 16 samples, a point forecast (Sections 5.3 and 7.1). Oracle best-of-N numbers appear only in ADR 0039, as a diagnostic. The energy score in Section 6.1 is a separate probabilistic score, and it is not a best-of-N result.

**Grid heads are coarse here.** TrAISformer's cells are about 1.1 km in latitude. That is larger than the 10 to 30 minute errors, so the main models use a Gaussian or mixture regression head on a constant-velocity residual (`docs/research/SUMMARY.md`, section 1, item 7; `docs/decisions/0007-coordinate-frame-and-features.md`). The token model (Section 5.3) is a separate test.

**Recurrent encoder-decoders.** Recurrent encoder-decoders are a standard choice for AIS prediction ([Capobianco et al., arXiv 2101.02486](https://arxiv.org/abs/2101.02486)). EnvShip reports that a non-autoregressive Transformer did not beat LSTM and TCN at 60 minutes (`docs/decisions/0010-deep-models.md`).

**Uncertainty.** A bivariate Gaussian trained by negative log-likelihood is a low-cost region model ([Social LSTM, CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/Alahi_Social_LSTM_Human_CVPR_2016_paper.html)). Beta-NLL is a common fix for unstable variance heads ([arXiv 2203.09168](https://arxiv.org/abs/2203.09168)). Split conformal prediction gives a finite-sample marginal coverage guarantee under exchangeability ([Angelopoulos and Bates, arXiv 2107.07511](https://arxiv.org/abs/2107.07511)). Multivariate standardized residuals, which give Mahalanobis-distance scores for split conformal regression, are described in [Braun et al., arXiv 2507.20941](https://arxiv.org/pdf/2507.20941). Adaptive conformal inference, which adjusts the level online, is in [arXiv 2106.00170](https://arxiv.org/abs/2106.00170). Conformal prediction has been used for safe planning in dynamic environments, and that paper mentions LSTM predictions ([Lindemann et al., arXiv 2210.10254](https://arxiv.org/abs/2210.10254)).

**Baselines.** CTRV is described by [Schubert et al. (2008)](https://www.semanticscholar.org/paper/4c87cf268bef27a01b34eac7566770102c877cfa). Its original paper covers road vehicles, so the vessel parameters here are our choice (`docs/decisions/0009-baselines.md`).

**Data handling.** The TrAISformer filter is the starting point for our cleaning rules ([arXiv 2109.03958](https://arxiv.org/html/2109.03958v4)). The alpha-method framework paper surveys cleaning rules from the literature, including a 10 minute gap and a SOG window of 2 to 20 kn ([Paulig and Okhrin, arXiv 2407.04402](https://arxiv.org/html/2407.04402v3)). We do not use the 20 kn cap, because it would remove fast craft (`docs/decisions/0004-cleaning-thresholds.md`). Reports of GPS jamming in the Baltic concern waters outside our box (`docs/data_card.md`, section 7).

# 4. Data

## 4.1 Source and licence

- Provider: Danish Maritime Authority, historical AIS data. Landing page: <https://www.dma.dk/safety-at-sea/navigational-information/ais-data>.
- Files: one zip per day, `2024/aisdk-2024-03-DD.zip`. The zips are deleted after ingest (`docs/data_card.md`, section 2).
- Licence: **unverified.** The DMA terms pages could not be opened when checked. The URLs tried are logged (`docs/handoff.md`, state table). The licence must be read from the primary text before any redistribution.
- No raw or processed data are committed.

## 4.2 Region, period and classes

- Region: latitude 55.0 to 58.0 N, longitude 10.3 to 13.0 E. The box extends the TrAISformer box so that the whole Øresund is inside it (`docs/decisions/0003-data-range-and-region.md`).
- Period: 2024-03-01 to 2024-03-28, 28 daily files. A pilot used 7 days for pipeline work. No pilot numbers are used in this report.
- Vessels: Class A only. Base stations, AtoN and SAR transponders are dropped (`docs/decisions/0004-cleaning-thresholds.md`).
- The split does not use dates, so each split covers the whole month (`docs/decisions/0026-vessel-only-split.md`). The map below shows where the test-window anchors lie.

![Density of the test-window anchor positions over the study area, with coastline. Made by `scripts/make_figures.py` (`reports/figures/README.md`).](figures/coverage_heatmap_test.png)

## 4.3 Cleaning

The rules are named values in `configs/data.yaml`. The vessel-only build (`configs/data_vessel.yaml`) has the same cleaning section and differs only in the split. Counts are summed over the 28 days. They are taken from `docs/data_card.md`, section 4. The data card is being updated, so check it before quoting these counts.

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

- Each day is processed on its own, so a voyage that crosses midnight UTC is cut into two voyages (`docs/decisions/0043-no-voyage-stitching-across-days.md`). Joining 1 and 2 March gives about 2 % more windows.
- Each voyage is resampled to a 1-minute grid. Positions are interpolated linearly in a local frame. COG is interpolated through sine and cosine (`docs/decisions/0005-resampling-interval.md`).
- A window has 30 minutes of history and 30 future minutes. Anchors are taken every 5 minutes. A window is dropped when its median history SOG is below 1 kn (`docs/decisions/0006-windowing-and-history.md`).
- Each window is centred on its anchor and rotated so that +x follows the anchor's course over ground (`docs/decisions/0007-coordinate-frame-and-features.md`).
- Arrays per window: `X_seq` (30 steps of x and y in km, SOG/10, sin and cos of the course difference, and minutes before the anchor), `X_static` (ship-type group, length, width, missing flag), and `Y` and `Y_cv` (true and CV future offsets in metres) (`docs/data_card.md`, section 4).
- The number of windows dropped by the stationary rule is not recorded in any file.

## 4.5 Splits

Splits are by vessel only (`docs/decisions/0026-vessel-only-split.md`). Each vessel is assigned by a hash of its MMSI. The configured shares are 70 % train, 5 % validation for early stopping (`val_es`), 10 % calibration (`calib`) and 15 % test (`configs/data_vessel.yaml`). A window is kept whatever its date. The earlier design also required each window to lie inside a date block, and that dropped 51 % of the windows (ADR 0026). That design is not used here.

| Split | Vessels | Windows | Source |
|---|---:|---:|---|
| train | 1,808 | 800,052 | `docs/decisions/0032-converged-training-on-modal.md` |
| val_es | 106 | 47,085 | split check on the `.npz` files (`docs/data_card.md`) |
| calib | 237 | 108,553 | `reports/results/meta.json` |
| test | 417 | 157,924 | `reports/results/meta.json` |

The build checks for leakage. There are zero shared MMSIs for each of the six pairs of splits (`reports/results/sanity.json`, check 4).

Windows overlap, so the window counts overstate the number of independent samples.

## 4.6 Known differences between splits

Ship-group counts differ between the splits. The test split has 516 HSC windows from 4 vessels. The calibration split has 92 HSC windows, which is below the 200 needed for a Mondrian threshold of its own (`reports/results/mondrian_groups.csv`). Section 7.4 gives the test counts for each ship group. The HSC results rest on four vessels and should be read with that in mind.

The validation split that stops training (`val_es`, 5 % of vessels) is small and skewed. It has 47,085 windows from 106 vessels, and its 10 largest vessels hold 41.6 % of its windows, against 15.6 % in test. Its ship-group mix also differs from train (population stability index 0.35, `docs/eda/02-processed-windows.md`). Early stopping and checkpoint choice therefore rest on a narrow sample. The splits are not re-weighted and no interval is widened for this (ADR 0047).

# 5. Methods

## 5.1 Task

Given a window's history, predict the position offset at each minute of the 30-minute future. Report errors at +10, +20 and +30 minutes. The models predict in the local frame. Errors are great-circle distances on the sphere (`docs/decisions/0007-coordinate-frame-and-features.md`, `docs/decisions/0013-metrics-and-significance.md`).

## 5.2 Baselines

- **Stay still.** The last observed position at every horizon. This is the floor that every model must beat (`docs/decisions/0009-baselines.md`).
- **Constant velocity (CV).** A straight line at the last reported SOG and COG. This is the reference for every paired difference in this report.
- **Constant turn rate and velocity (CTRV).** The turn rate is the robust slope of unwrapped COG over the last 5 minutes. The window is a fixed design choice and was not tuned on test data.
- **Kalman filter.** A constant-velocity filter in local metres, written in numpy. Process and measurement noise are fitted on the training windows by a grid search that maximises likelihood (`scripts/fit_kalman.py`). The grid has 8 values of q from 1e-4 to 1 and 9 values of r from 1e-2 to 1e4. The fit uses 20,000 of the 800,052 training windows with seed 0. The fitted values are q = 0.0052 and r = 10.0 (`reports/results/meta.json`). Both are interior points of their grids. Validation and test data are not used for the fit.

## 5.3 Deep sequence models

- **GRU encoder-decoder.** Two layers, 128 hidden units, dropout 0.1, static features on. The decoder produces 30 steps (`configs/models/gru.yaml`; `docs/decisions/0010-deep-models.md`).
- **LSTM encoder-decoder.** The same setup with an LSTM cell.
- **Transformer.** An encoder with 3 layers, d_model 64 and 4 heads, with sinusoidal positions. The decoder has 30 learned horizon queries that cross-attend to the encoder, so it is non-autoregressive. Attention maps are saved (`docs/decisions/0010-deep-models.md`).
- **TCN.** A causal dilated temporal convolutional network with 96 channels and the shared direct multi-horizon head. It has about 0.3 M parameters (`configs/models/tcn.yaml`; `docs/decisions/0028-tcn-and-mixture-head.md`).
- **GRU+MDN.** The GRU encoder-decoder with a three-component bivariate Gaussian mixture head (`configs/models/gru_mdn.yaml`; `docs/decisions/0028-tcn-and-mixture-head.md`).
- **TrAISformer (one seed).** A causal transformer over four-hot tokens, one token per attribute: x and y in metres in the heading frame (100 m bins), speed (1 kn bins) and course (5 degree bins). It predicts a distribution over tokens and is sampled 16 times per window. Its point forecast is the mean of the 16 samples. Its 3.52 M parameters are above the CPU cap, so it was trained on a GPU (`docs/decisions/0039-traisformer-adaptation.md`; `docs/research/07-traisformer.md`).
- **Ensemble.** The mean of the three GRU+MDN seeds (0, 1 and 2). Its uncertainty is the moment-matched Gaussian of the three members (`src/aistraj/eval/run.py`). The ensemble was chosen because GRU+MDN had the lowest validation ADE, and not on test (`configs/eval_vessel_v5.yaml`).

Parameter counts, from the seed-0 checkpoints: GRU 0.37 M, LSTM 0.49 M, Transformer 0.20 M, TCN 0.29 M, GRU+MDN 0.38 M and TrAISformer 3.52 M. Both recurrent models must stay under about 0.5 M parameters (`docs/decisions/0010-deep-models.md`).

**Residual over CV.** The deep models predict a residual over the CV position. The mean is the CV position plus a scaled network output (`docs/decisions/0021-robust-mean-loss.md`).

## 5.4 Output head

For each horizon, the Gaussian head outputs a mean, log sigma for x and y, and a correlation term. The correlation is bounded as rho = 0.99 tanh(.). Sigma is floored at 1 m (`docs/decisions/0011-loss-and-probabilistic-head.md`; `configs/models/gru.yaml`).

The mixture head (`docs/decisions/0028-tcn-and-mixture-head.md`) outputs K = 3 components for each minute. Each component has a mean, sigma, rho and a softmax weight. The point forecast is the mixture mean. The conformal regions use the moment-matched Gaussian of the mixture (`src/aistraj/train/predict.py`).

## 5.5 Losses

- **Mean loss (GRU, LSTM, Transformer and TCN): Huber, delta 500 m.** The residuals are heavy tailed and skewed. A loss that fits the conditional mean moves every prediction towards the tail. Huber is quadratic near zero and linear in the tail (`docs/decisions/0021-robust-mean-loss.md`).
- **Head loss: Gaussian NLL of the detached mean, weight 1.0.** The NLL trains sigma and rho only. It cannot pull the mean back to the tail (`docs/decisions/0021-robust-mean-loss.md`).
- **GRU+MDN: mixture NLL plus Huber on the mixture mean, weight 1.0.** The NLL is not detached in this case (`docs/decisions/0028-tcn-and-mixture-head.md`).
- **Earlier design.** ADR 0011 specified a 2-epoch MSE warm-up before the NLL. The Huber default sets the warm-up to 0 epochs and turns off teacher forcing (`configs/models/gru.yaml`; `docs/decisions/0021-robust-mean-loss.md`). ADR 0011 remains the record of the NLL head.
- **Ablation arms (Section 8).** Loss MSE, NLL and beta-NLL (beta 0.5, as in ADR 0011). The Huber mean loss is the reference.

The Huber default came from an escalated task. Two Haiku attempts failed to find the cause of a residual GRU that did not match CV. A Sonnet run then found the heavy-tailed residual (`docs/escalations.md`, entry 1).

## 5.6 Checkpoint selection

The best checkpoint and early stopping use validation ADE, the mean Euclidean error over the horizon (`docs/decisions/0020-select-metric-val-ade.md`). ADR 0010 first specified validation NLL. ADR 0020 changes the default to ADE, and NLL is still logged each epoch. Runs selected on NLL are not comparable with runs selected on ADE, and each result states which one it used. The converged runs use patience 8 (`docs/decisions/0032-converged-training-on-modal.md`). The base configs use patience 5.

## 5.7 Uncertainty calibration

Three methods are reported. All three use the same models and the same test windows.

- **Split conformal.** Fitted per horizon and level (0.5 and 0.9) on the `calib` split (237 vessels, 108,553 windows). The score is the Mahalanobis distance under the predicted Gaussian for the probabilistic models and the Kalman filter. It is the Euclidean radius for stay still, CV and CTRV. The quantile index is ceil((n + 1) p) / n (`docs/decisions/0012-conformal-calibration.md`).
- **Mondrian by ship group.** One calibrator per ship group, with the global threshold as the fallback when a group has fewer than 200 calibration windows (`docs/decisions/0029-conditional-coverage.md`). In the test run only the HSC group falls back, with 92 calibration windows (`reports/results/mondrian_groups.csv`).
- **Delayed adaptive conformal inference (ACI).** The level is updated online with a step size of 0.005 (`aci_gamma`). The update for a window waits until its outcome is observed, so it does not use future positions (`docs/decisions/0029-conditional-coverage.md`).

Raw and calibrated coverage are both reported for the split method.

## 5.8 Training

- Optimiser: AdamW, learning rate 1e-3, weight decay 1e-4. The brief named Adam, but the decision record and the code use AdamW (`docs/decisions/0010-deep-models.md`).
- Batch size 256. One epoch of learning-rate warm-up, then a cosine schedule. Gradient clipping at 1.0 (`configs/models/gru.yaml`; `docs/decisions/0010-deep-models.md`).
- Regularisation: dropout 0.1, weight decay, LayerNorm in the Transformer, gradient clipping, and early stopping on validation ADE.
- Initialisation: Xavier. Orthogonal recurrent weights for the GRU (`docs/decisions/0010-deep-models.md`).
- Converged recipe (`docs/decisions/0032-converged-training-on-modal.md`). The full training set of 800,052 windows is used. Each run is on a Modal T4 GPU with a 150-minute timeout. Early stopping uses validation ADE with patience 8. The epoch cap in the configs is 30. Checkpoints are written to a Modal Volume after every epoch. Five models (GRU, LSTM, Transformer, TCN and GRU+MDN) are trained at seed 0 (`configs/sweeps/main_seed0.yaml`). The same five are trained at seeds 1 and 2 (`configs/sweeps/main_seeds12.yaml`), which makes fifteen runs in total.
- Best validation ADE at seed 0: GRU+MDN 548.0 m, GRU 549.1 m, LSTM 551.4 m, Transformer 560.8 m and TCN 562.9 m. The run directories are not in this repository.
- Evaluation runs on CPU, with 4 threads.

![Validation ADE by epoch for the converged deep models at seed 0 (`reports/figures/val_ade_curves.png`). The generator is not listed in `reports/figures/README.md`.](figures/val_ade_curves.png)

# 6. Experimental setup

## 6.1 Metrics

Per horizon (+10, +20 and +30 minutes), as set in `docs/decisions/0013-metrics-and-significance.md`:

- Mean and median haversine error in metres, computed with geographiclib on WGS84.
- ADE (mean over the 1 to 30 minute steps) and FDE (the +30 minute error).
- Along-track and cross-track error, relative to the true heading.
- Coverage at 50 % and 90 %, raw and calibrated.
- Mean and median region area in km² at both levels.
- Negative log-likelihood, and the energy score. The energy score uses 25 samples for every model, so every model gets the same estimator. The pairwise estimator is O(M²), and 25 samples keep the cost bounded (`configs/eval_vessel_v5.yaml`).
- Inference time in ms per sample.

Breakdowns. Ship-type group (seven groups). Speed band in knots (1 to 5, 5 to 10, 10 to 15, and 15 and above). Manoeuvre, with two labels. The past-only label (ADR 0046) is the one to read. A window is "slow" when the median history SOG over the 30 minutes is below 3 kn. Otherwise it is "manoeuvring" when the course change between the first and last 5 history fixes is above 20°, and "straight" if not. It uses only the history. The future-track label of ADR 0013 takes the angle between the first and last 1-minute segments of the target, and is above 20° for "manoeuvring". It selects on the outcome, and it labels 58 % of windows at anchor SOG below 3 kn as manoeuvring (GPS jitter), so it is kept only as an analysis label. Both are in `reports/results/manoeuvre_v2/breakdown_by_label.csv`. Traffic density: the number of other vessels within 5 km of the anchor, in three bins. Low is 0 to 2 vessels, medium is 3 to 9 and high is 10 or more (`docs/decisions/0030-traffic-density.md`).

Skill is 1 − error_model / error_CV, computed per window. Windows with a CV error under 1 m are dropped (`reports/results/skill.csv`; `reports/figures/README.md`).

Best-of-N is not the headline. Any best-of-N number is labelled and set next to the single-sample number.

## 6.2 Uncertainty of the estimates

Intervals come from a paired bootstrap over vessels. There are 1,000 resamples over the 417 test vessels, with seed 0. The intervals are 95 % percentile intervals. The resampled quantity is the difference from CV, which is the reference model (`reports/results/bootstrap.csv`; `docs/decisions/0013-metrics-and-significance.md`).

Every interval in the repository resamples vessels. `aistraj.eval.bootstrap` takes the vessel identifier as its cluster, and `run.py`, `hybrid_gate.py`, `point_forecast.py`, `ablation_paired.py`, `conditional_coverage.py`, `manoeuvre_breakdown.py` and `gap_flags.py` all call it that way. A window-level bootstrap is not used. It gives intervals 6 to 19 times narrower than vessel intervals (the +10 minute mean difference is 3.7 m wide against 43.6 m), because windows from one vessel share its track (`docs/eda/04-error-anatomy.md`, Section 1).

Pre-specified and exploratory comparisons are kept apart. Each deep model against CV, paired per horizon, is pre-specified. The ablations, the seed analysis and the median-gap analysis are exploratory.

## 6.3 Sanity checks

These checks come from `CLAUDE.md`, section (h). Their results are in Section 7.9.

- Baselines beat stay still.
- Error grows with the horizon: 10 minutes below 20 minutes below 30 minutes.
- Conformal coverage on the test set is within a few points of the nominal level.
- No vessel appears in both train and test.
- Results that look too good are checked for leakage first.

## 6.4 Compute

The evaluation runs on a CPU container with 4 vCPUs (Intel Xeon, 2.10 GHz), 15 GiB of RAM with no swap, and no GPU. Python is 3.13.18 (`docs/environment.md`). The main evaluation (`configs/eval_vessel_v5.yaml`) took 2,409 s of elapsed time on 4 threads (`reports/results/meta.json`).

Training runs on Modal T4 GPUs. The project budget was $30 of free credit with a hard cap of $25 (`docs/handoff.md`). The cost ledger records $16.63 metered in total for all runs, including the pilot runs (`docs/modal_costs.md`). The seed-0 converged runs used 6.18 GPU-hours. The ablation runs cost $4.40 metered (`docs/modal_costs.md`). The GPU path is described in `docs/gpu.md`. Numerical agreement between CPU and GPU runs is not measured in this report (`docs/decisions/0022-trainer-device.md`).

## 6.5 Quality flags

Each window has two flags (`docs/decisions/0027-quality-flags.md`).

- `flag_jump` is true if any step of the window implies a speed above 40 kn.
- `flag_speed_mismatch` is true if the median over the history of |SOG − implied speed| is above 10 kn.

Flags do not remove windows. The evaluation reports every window and the unflagged subset (Section 7.5).

The quality flags miss the largest raw-fix gaps. A post-hoc gap flag (`scripts/gap_flags.py`, ADR 0047) gives each window the longest silence between consecutive raw fixes of its vessel that overlaps its 59-minute span. The resampler interpolates straight across such silences, so the positions in them were never observed. In test, 8,636 windows (5.5 %, from 232 vessels) have a silence above 2 minutes, and 2,828 (1.8 %) have one above 5 minutes. The two quality flags catch none of the 8,636 windows, so the flags are not a proxy for the gap. The windows are kept. Their effect on the headline is in Section 7.5 (`reports/results/gap_flags/counts.csv`).

# 7. Results

## 7.1 Main test results

The main test uses 157,924 windows from 417 test vessels. The conformal regions are fitted on the calibration split, which has 108,553 windows from 237 vessels. The tables below are built from `reports/results/bootstrap.csv` (means, medians and their intervals) and `reports/results/coverage.csv` (conformal 90% coverage and the median 90% area). Mean and median are haversine errors in metres. Intervals are 95 % percentile intervals from a vessel-cluster bootstrap with 1,000 resamples (`docs/decisions/0013-metrics-and-significance.md`).

**+10 minutes**

<!-- BEGIN TABLE:main_10 -->
| Model | Mean error m [95% CI] | Median error m [95% CI] | Conformal 90% coverage | 90% region area km² (median) |
|---|---|---|---:|---:|
| Stay still | 2,899 [2,720, 3,100] | 3,138 [2,989, 3,294] | 91.1% | 64.23 |
| CV | 347 [292, 410] | 96 [90, 104] | 90.0% | 2.97 |
| CTRV | 446 [382, 523] | 146 [137, 159] | 89.9% | 5.00 |
| Kalman | 369 [313, 435] | 110 [103, 119] | 89.9% | 3.23 |
| GRU | 315 [273, 365] | 109 [102, 118] | 90.0% | 0.57 |
| LSTM | 315 [274, 364] | 107 [99, 115] | 90.6% | 0.64 |
| Transformer | 318 [275, 367] | 102 [94, 111] | 90.2% | 0.57 |
| TCN | 307 [267, 356] | 105 [98, 115] | 89.7% | 0.55 |
| GRU+MDN | 312 [271, 360] | 107 [99, 116] | 89.6% | 0.56 |
| Ensemble (3 GRU+MDN) | 306 [266, 352] | 105 [98, 113] | 89.7% | 0.51 |
<!-- END TABLE:main_10 -->

**+20 minutes**

<!-- BEGIN TABLE:main_20 -->
| Model | Mean error m [95% CI] | Median error m [95% CI] | Conformal 90% coverage | 90% region area km² (median) |
|---|---|---|---:|---:|
| Stay still | 5,683 [5,316, 6,081] | 6,189 [5,872, 6,509] | 91.4% | 252.50 |
| CV | 1,048 [897, 1,221] | 335 [307, 371] | 89.4% | 26.47 |
| CTRV | 1,416 [1,257, 1,605] | 566 [523, 622] | 88.7% | 42.08 |
| Kalman | 1,084 [930, 1,260] | 367 [338, 408] | 89.3% | 27.28 |
| GRU | 921 [822, 1,033] | 346 [320, 381] | 90.3% | 8.65 |
| LSTM | 921 [824, 1,031] | 342 [317, 376] | 90.7% | 9.03 |
| Transformer | 934 [832, 1,045] | 344 [318, 380] | 90.8% | 9.14 |
| TCN | 900 [806, 1,006] | 350 [323, 385] | 89.9% | 8.14 |
| GRU+MDN | 918 [817, 1,029] | 344 [318, 377] | 89.8% | 8.02 |
| Ensemble (3 GRU+MDN) | 900 [805, 1,009] | 342 [316, 377] | 90.1% | 7.40 |
<!-- END TABLE:main_20 -->

**+30 minutes**

<!-- BEGIN TABLE:main_30 -->
| Model | Mean error m [95% CI] | Median error m [95% CI] | Conformal 90% coverage | 90% region area km² (median) |
|---|---|---|---:|---:|
| Stay still | 8,371 [7,840, 8,974] | 9,167 [8,669, 9,658] | 91.6% | 560.04 |
| CV | 1,963 [1,705, 2,248] | 739 [669, 838] | 89.7% | 88.45 |
| CTRV | 2,631 [2,393, 2,920] | 1,256 [1,160, 1,375] | 89.3% | 144.57 |
| Kalman | 2,009 [1,748, 2,300] | 792 [717, 896] | 89.7% | 91.11 |
| GRU | 1,684 [1,538, 1,845] | 718 [660, 800] | 89.9% | 35.28 |
| LSTM | 1,681 [1,536, 1,846] | 708 [651, 784] | 90.6% | 36.76 |
| Transformer | 1,712 [1,561, 1,879] | 723 [664, 810] | 90.6% | 36.21 |
| TCN | 1,662 [1,526, 1,821] | 733 [672, 811] | 90.3% | 33.55 |
| GRU+MDN | 1,680 [1,533, 1,847] | 712 [652, 790] | 89.5% | 31.30 |
| Ensemble (3 GRU+MDN) | 1,648 [1,505, 1,800] | 707 [649, 787] | 89.8% | 28.72 |
<!-- END TABLE:main_30 -->

<!-- BEGIN TABLE:traisformer_report -->
| Model | Mean +10 min m [95% CI] | Mean +20 min m | Mean +30 min m | Median +10 min m [95% CI] | Median +20 min m | Median +30 min m |
|---|---|---|---|---|---|---|
| CV | 347 [292, 410] | 1,048 [897, 1,221] | 1,963 [1,705, 2,248] | 96 [90, 104] | 335 [307, 371] | 739 [669, 838] |
| GRU+MDN (seed 0) | 312 [271, 360] | 918 [817, 1,029] | 1,680 [1,533, 1,847] | 107 [99, 116] | 344 [318, 377] | 712 [652, 790] |
| TrAISformer (seed 0) | 330 [290, 381] | 978 [881, 1,091] | 1,807 [1,660, 1,979] | 131 [123, 142] | 450 [420, 491] | 946 [876, 1,037] |
<!-- END TABLE:traisformer_report -->

<!-- BEGIN TABLE:traisformer_coverage -->
| Model | Coverage +10 min (gap) | Coverage +20 min (gap) | Coverage +30 min (gap) |
|---|---|---|---|
| CV | 90.0% (-0.0 pp) | 89.4% (-0.6 pp) | 89.7% (-0.3 pp) |
| GRU+MDN (seed 0) | 89.6% (-0.4 pp) | 89.8% (-0.2 pp) | 89.5% (-0.5 pp) |
| TrAISformer (seed 0) | 89.5% (-0.5 pp) | 89.9% (-0.1 pp) | 89.9% (-0.1 pp) |
<!-- END TABLE:traisformer_coverage -->

TrAISformer (seed 0) is the one model here that predicts tokens, not a Gaussian or a mixture. Its mean error is below CV at all three horizons, by 17, 70 and 155 m. The interval excludes zero only at +30 minutes, and the median is above CV's at every horizon. Its mean is above GRU+MDN's by 17, 61 and 128 m. Its 90% conformal coverage is within 0.5 points of nominal. These are single-run numbers, so the seed spread is not known. The first invocation completed 17 epochs, and the run was resumed from that checkpoint. The selected checkpoint is the last epoch (29 of 30) of a cosine schedule, with the learning rate near zero, and a longer schedule was not tested. Section 9.5 discusses the ranking. The paper's TrAISformer numbers are for 1 to 3 hours, with a different grid, history and split, so they are not comparable (ADR 0039, Results).

![Mean displacement error at +10, +20 and +30 minutes for all ten models, with 95% bootstrap bands. Made by `scripts/make_figures.py` (`reports/figures/README.md`).](figures/error_vs_horizon.png)

The deep models have lower means than CV. Their medians are close to CV's, and at +10 and +20 minutes they are slightly higher. At +10 minutes the interval for the median difference excludes zero, and at +20 minutes it includes zero (Section 9.1). At +10 minutes CV has a median of 96 m, and the deep models are at 102 to 109 m. At +20 minutes CV is at 335 m, and the deep models at 342 to 350 m. At +30 minutes CV is at 739 m, and the deep models at 707 to 733 m. Section 9.1 discusses this. These medians are for the ensemble's mean forecast. The geometric-median point forecast of ADR 0036 has a lower median than CV at each horizon (Section 9.2).

The ensemble is 40.3 m (12%) below CV on the mean at +10 minutes, 147 m (14%) below at +20 and 314 m (16%) below at +30.

### TrAISformer oracles and the paper gap

The best-of-16 rows are oracles. They use the ground truth to pick a sample, so they are lower bounds for a forecast and are not comparable with any mean. The mean table above is the forecast. Source: `reports/results/traisformer/bestofn.csv`.

| TrAISformer (seed 0) | +10 min | +20 min | +30 min |
|---|---|---|---|
| Oracle best-of-16, per step: mean / median m | 155 / 43 | 448 / 133 | 808 / 277 |
| Oracle best-of-16, whole trajectory: mean / median m | 242 / 102 | 493 / 173 | 933 / 356 |
| Conformal 50% coverage (nominal 50%) | 49.2% | 49.1% | 49.3% |

The raw 50% regions from the samples are too wide (raw 50% coverage 59 to 62%), and conformal calibration corrects this.

The paper's TrAISformer numbers are not a comparison point for these. The paper reports 1 h, 2 h and 3 h errors on a 2019 DMA region with a 10-minute grid, a 3-hour history, a 250 by 270 cell grid of 0.01 degree and a model of about 57 million parameters, and its headline is a best-of-16 oracle (`docs/research/07-traisformer.md`, Table I). Our model has 3.5 million parameters, a 1-minute grid, a 30-minute history and horizon, 100 m token bins in a heading frame, a vessel-only split and a 2024 build. Our longest horizon, 30 minutes, is half the paper's shortest (1 h), and the paper's Table I horizon convention is unverified, so we do not set our oracle beside the paper's numbers. We did not run the paper's grid. The oracle errors are Euclidean distances in the heading frame, not haversine; on the mean forecast this reads 0.25 to 0.26% higher (ADR 0039).

## 7.2 Paired differences from CV

The paired difference is the mean of (model error minus CV error) for each vessel-resampled bootstrap draw. Negative values mean the model is better than CV. The intervals are from the same bootstrap (`reports/results/bootstrap.csv`).

<!-- BEGIN TABLE:paired_vs_cv -->
| Model | +10 min | +20 min | +30 min |
|---|---|---|---|
| CTRV | +100 [+88, +116] | +368 [+331, +414] | +668 [+572, +770] |
| Kalman | +23 [+17, +28] | +36 [+24, +46] | +47 [+29, +60] |
| GRU | -31 [-54, -11] | -127 [-224, -43] | -279 [-465, -116] |
| LSTM | -31 [-54, -11] | -126 [-227, -45] | -281 [-479, -118] |
| Transformer | -28 [-53, -7] | -114 [-214, -32] | -250 [-455, -80] |
| TCN | -39 [-64, -20] | -148 [-247, -74] | -300 [-493, -151] |
| GRU+MDN | -34 [-58, -16] | -130 [-223, -58] | -283 [-469, -132] |
| Ensemble (3 GRU+MDN) | -40 [-65, -21] | -147 [-245, -71] | -314 [-504, -154] |
<!-- END TABLE:paired_vs_cv -->

Each deep model is better than CV on the mean at every horizon, and each interval excludes zero. The Kalman filter and CTRV are worse than CV at every horizon, with intervals that exclude zero.

Skill against CV, per window, is small over the whole test set. The ensemble has a median skill of 0.4% at +10 minutes, 0.9% at +20 and 1.8% at +30 (`reports/results/skill.csv`). It beats CV on 51%, 52% and 55% of the windows at the three horizons. The skill is positive on manoeuvring windows and negative on straight windows (Section 7.4).

![Median skill against constant velocity at +10, +20 and +30 minutes, for all test windows, with 95 % vessel-cluster bands. The right panel gives the share of windows better than CV. Made by `scripts/make_figures.py` (`reports/figures/README.md`).](figures/skill_vs_cv.png)

## 7.3 Coverage and region area

Three conformal methods are reported (Section 5.7). The first table gives the split method for each model, at the 50% and 90% levels, raw and calibrated. The cells give the coverage at +10, +20 and +30 minutes (`reports/results/coverage.csv`).

| Model | 50% raw +10/+20/+30 | 50% conformal +10/+20/+30 | 90% raw +10/+20/+30 | 90% conformal +10/+20/+30 |
|---|---|---|---|---|
| Kalman | 86.3 / 83.9 / 82.9 | 50.3 / 50.2 / 49.8 | 93.2 / 93.0 / 93.6 | 89.9 / 89.3 / 89.7 |
| GRU | 79.6 / 75.1 / 70.8 | 50.1 / 49.4 / 49.2 | 90.7 / 87.7 / 85.4 | 90.0 / 90.3 / 89.9 |
| LSTM | 79.7 / 74.8 / 71.5 | 50.6 / 49.7 / 49.8 | 90.6 / 87.4 / 85.8 | 90.6 / 90.7 / 90.6 |
| Transformer | 78.2 / 75.0 / 72.7 | 51.5 / 50.5 / 50.3 | 89.6 / 87.7 / 87.1 | 90.2 / 90.8 / 90.6 |
| TCN | 82.2 / 78.1 / 75.1 | 50.2 / 49.4 / 49.4 | 91.8 / 89.8 / 88.8 | 89.7 / 89.9 / 90.3 |
| GRU+MDN | 81.7 / 73.3 / 67.2 | 50.2 / 49.1 / 48.8 | 91.3 / 85.8 / 81.6 | 89.6 / 89.8 / 89.5 |
| Ensemble (3 GRU+MDN) | 83.1 / 75.1 / 68.8 | 49.9 / 49.3 / 48.8 | 92.1 / 87.4 / 83.5 | 89.7 / 90.1 / 89.8 |

![Conformal coverage on the test windows against the nominal level, averaged over horizons. Made by `scripts/make_figures.py`.](figures/coverage_vs_nominal.png)

Split conformal regions are close to nominal. For the five deep models and the ensemble, the 90% regions cover 89.5 to 90.8% of test windows at every horizon, and the 50% regions cover 48.8 to 51.5%. The raw Gaussian regions are too wide at 50%: their raw coverage is 67 to 83%. Calibration narrows them. The raw 90% coverage of the same models is 81.6 to 92.1%, and calibration brings it to the nominal level.

The table below gives the largest deviation from nominal for each method, over all models and horizons (`reports/results/coverage.csv`). The split method has a maximum deviation of 1.59 points, Mondrian 1.79 points and ACI 0.02 points. For the first two, the largest deviation is for the stay-still baseline at the 90% level and +30 minutes.

| Method | Largest deviation, all models (pts) | Largest deviation, deep models and ensemble (pts) | Largest deviation, 50% level (pts) | Largest deviation, 90% level (pts) |
|---|---:|---:|---:|---:|
| Split conformal | 1.59 (Stay still, 30 min, 90%) | 1.46 (Transformer, 10 min) | 1.46 (Transformer, 10 min) | 1.59 (Stay still, 30 min) |
| Mondrian by ship group | 1.79 (Stay still, 30 min, 90%) | 1.66 (GRU, 30 min) | 1.66 (GRU, 30 min) | 1.79 (Stay still, 30 min) |
| Delayed ACI | 0.02 (Stay still, 30 min, 50%) | 0.01 (TCN, 20 min) | 0.02 (Stay still, 30 min) | 0.01 (CV, 30 min) |

Marginal coverage hides groups. The table below gives the 90% coverage of the ensemble for each segment, under the three methods, at +10, +20 and +30 minutes (`reports/results/coverage_by_group.csv`).

| Segment (90% level) | n windows | Split +10/+20/+30 | Mondrian +10/+20/+30 | ACI +10/+20/+30 |
|---|---:|---|---|---|
| Straight | 104,548 | 94.9 / 96.6 / 97.3 | 94.7 / 96.6 / 97.3 | 95.0 / 96.4 / 97.3 |
| Manoeuvring | 53,376 | 79.5 / 77.4 / 75.2 | 79.7 / 77.0 / 74.7 | 80.2 / 77.4 / 75.7 |
| Density low (0-2 vessels within 5 km) | 116,702 | 91.3 / 91.4 / 90.9 | 91.1 / 91.1 / 90.7 | 91.5 / 91.2 / 91.0 |
| Density medium (3-9) | 29,742 | 86.3 / 88.1 / 88.0 | 86.3 / 87.6 / 87.7 | 86.8 / 87.8 / 88.2 |
| Density high (10 or more) | 11,480 | 81.6 / 82.5 / 83.5 | 83.5 / 84.3 / 84.2 | 83.3 / 83.1 / 84.5 |
| Cargo | 65,470 | 91.3 / 91.5 / 91.0 | 90.5 / 90.4 / 90.4 | 91.4 / 91.2 / 91.0 |
| Tanker | 30,500 | 90.3 / 90.8 / 90.4 | 89.4 / 89.7 / 89.9 | 90.5 / 90.6 / 90.5 |
| Fishing | 22,472 | 91.5 / 92.0 / 92.1 | 88.8 / 89.1 / 89.2 | 91.2 / 91.5 / 91.5 |
| Passenger | 13,841 | 84.2 / 83.2 / 82.1 | 89.0 / 91.3 / 86.8 | 85.7 / 84.0 / 83.5 |
| Tug/service | 12,407 | 83.1 / 85.8 / 86.8 | 87.5 / 88.9 / 89.9 | 84.3 / 86.1 / 87.6 |
| Other | 12,718 | 89.2 / 90.2 / 90.2 | 90.0 / 89.7 / 89.4 | 90.0 / 90.4 / 90.8 |
| HSC (4 vessels) | 516 | 79.8 / 77.3 / 78.1 | 79.8 / 77.3 / 78.1 | 82.2 / 78.7 / 81.6 |
| Speed 1-5 kn | 20,473 | 90.7 / 91.9 / 92.5 | 89.1 / 90.1 / 90.7 | 90.9 / 91.8 / 92.4 |
| Speed 5-10 kn | 46,407 | 89.2 / 89.8 / 89.7 | 89.3 / 89.8 / 89.7 | 89.7 / 89.8 / 90.0 |
| Speed 10-15 kn | 71,147 | 90.6 / 90.9 / 90.4 | 90.4 / 90.4 / 90.2 | 90.8 / 90.6 / 90.4 |
| Speed 15 kn and above | 13,634 | 85.7 / 87.8 / 87.5 | 87.9 / 90.5 / 89.4 | 86.5 / 87.9 / 88.0 |

On manoeuvring windows the ensemble's 90% split region covers 79.5, 77.4 and 75.2% of windows at +10, +20 and +30 minutes. On straight windows the same region covers 94.9 to 97.3%. Mondrian by ship group does not change this. It groups by ship type and not by manoeuvre, and the manoeuvring coverage at +30 minutes is 74.7% (Mondrian) and 75.7% (ACI). The HSC group falls back to the global threshold, so its coverage is the same under the split and Mondrian methods (78.1% at +30 minutes). Mondrian raises the coverage of the high-density bin from 81.6 to 83.5% at +10 minutes, and from 83.5 to 84.2% at +30 minutes. This is a partial effect.

With the past-only label (ADR 0046) the same split region covers 86.7, 88.5 and 88.9% of manoeuvring windows at +10, +20 and +30 minutes, with vessel intervals of 85.0 to 88.3, 86.4 to 90.2 and 86.6 to 90.6%. Straight windows are covered at 90.8, 90.6 and 89.9%. Most of the gap in the table above is the label. The future-track label puts into the manoeuvring group the windows whose own future turns make their errors large, and a region calibrated on all windows is not expected to cover a group selected that way. The past-only label does not select on the outcome, and it puts the manoeuvring coverage within 1.1 points of 90% at +30 minutes (`reports/results/manoeuvre_v2/coverage_by_label.csv`).

**Conditional coverage study (VES-7).** We tested whether a region that uses only information available at forecast time can close the manoeuvring gap. Fifteen candidate regions in seven families were fitted on the calibration split only. The selection rule was written and committed before the first test read. Round 1 of the study (M0 to M4) picked M2b. Round 2 then added M5, M5M1, M6 and M6b after round 1's test result had been read, and the same rule picked M5M1, by a tie-break of about half a point. The table below compares that pick with the production region (M0) and with the learned difficulty normaliser (M6), on the test windows, at 90%. The study used the future-track label. No tested candidate reaches 90% on future-labelled manoeuvring windows at +30 minutes, and the pick is no better than M0 there. Production keeps M0. The reasons, including the override of the rule's pick, are in ADR 0038 (`docs/decisions/0038-conditional-coverage-manoeuvres.md`).

| Method | Group | +10 / +20 / +30 min (%) |
|---|---|---|
| M0, production | Manoeuvring | 79.5 / 77.4 / 75.2 |
| M5M1, rule's pick | Manoeuvring | 77.7 / 76.6 / 75.2 |
| M6, learned difficulty | Manoeuvring | 80.1 / 76.2 / 75.0 |
| M0, production | Straight | 94.9 / 96.6 / 97.3 |
| M5M1, rule's pick | Straight | 94.5 / 96.1 / 96.9 |
| M6, learned difficulty | Straight | 93.5 / 95.6 / 97.1 |

Source: `reports/results/conditional_coverage.csv` (`group_kind` = `manoeuvre`, level 0.9). The pick is lower than M0 on manoeuvring windows at +10 and +20 minutes, and equal at +30. M6's thresholds were fitted on one calibration vessel half (about half the calibration windows), so M6 is not like-for-like with M0.

**Straight ceiling.** VES-7's acceptance test has two parts: manoeuvring coverage within a few points of 90%, and straight windows no longer above 95%. Under the future-track label neither part is met. At 90% on test, straight coverage at +20 and +30 minutes is above 95% for each of the seven methods evaluated: M0 covers 96.6 and 97.3%, M5M1 covers 96.1 and 96.9%, and M6 covers 95.6 and 97.1% (`reports/results/conditional_coverage.csv`). At +10 minutes straight coverage is 93.5 to 94.9%. Under the past-only label the production region covers 90.6 and 89.9% of straight windows at +20 and +30 minutes, so the straight ceiling came from grouping by the future track, not from the region.

Conditioning on the past works in part, because the past is observable at forecast time. The second table splits the test windows by the past course change over the last 10 minutes, into three bins at the calibration tertiles. The edges are 1.07 and 5.46°, shown rounded. The bins hold 22.0%, 27.9% and 50.8% manoeuvring windows. M1 fits a separate threshold per bin. At 90%, its lowest bin covers 90.2 to 90.6%, where M0 covers 90.5 to 92.1%. Its top bin covers 88.4 to 88.9%, which is 1.1 to 1.6 points short of nominal, and its +10 minute interval excludes 90%. At 50%, the top bin moves from 38.0 to 39.5% under M0 to 47.3 to 49.6% under M1, and the lowest bin moves from 57.2 to 60.3% to 49.0 to 49.5%. The middle bin is near 90% under both methods. M1 is an option for users who want calibration conditional on observable state. It is not the headline method, because its gain at 90% is small (ADR 0038).

| Past-turn bin (manoeuvring share) | Level | Method | +10 min (%) [95% CI] | +20 min (%) [95% CI] | +30 min (%) [95% CI] |
|----------------------------|------|--------|-----------------|-----------------|-----------------|
| Under 1.1° (22.0%) | 90% | M0 | 92.1 [91.6, 92.5] | 91.4 [90.7, 92.0] | 90.5 [89.6, 91.2] |
| Under 1.1° (22.0%) | 90% | M1 | 90.2 [89.6, 90.7] | 90.6 [89.8, 91.2] | 90.3 [89.4, 91.0] |
| Under 1.1° (22.0%) | 50% | M0 | 60.3 [58.9, 61.6] | 58.8 [57.2, 60.2] | 57.2 [55.4, 58.7] |
| Under 1.1° (22.0%) | 50% | M1 | 49.5 [48.1, 50.9] | 49.1 [47.5, 50.5] | 49.0 [47.4, 50.4] |
| 1.1 to 5.5° (27.9%) | 90% | M0 | 90.6 [90.0, 91.2] | 90.4 [89.5, 91.2] | 90.0 [88.9, 90.8] |
| 1.1 to 5.5° (27.9%) | 90% | M1 | 90.4 [89.8, 91.0] | 91.0 [90.1, 91.7] | 90.3 [89.3, 91.1] |
| 1.1 to 5.5° (27.9%) | 50% | M0 | 51.8 [50.4, 53.2] | 51.0 [49.5, 52.6] | 50.1 [48.5, 51.8] |
| 1.1 to 5.5° (27.9%) | 50% | M1 | 50.1 [48.7, 51.5] | 49.8 [48.3, 51.3] | 49.8 [48.2, 51.5] |
| 5.5° and above (50.8%) | 90% | M0 | 86.5 [84.9, 87.8] | 88.5 [86.5, 90.0] | 89.0 [86.7, 90.5] |
| 5.5° and above (50.8%) | 90% | M1 | 88.4 [87.0, 89.6] | 88.8 [86.8, 90.2] | 88.9 [86.7, 90.4] |
| 5.5° and above (50.8%) | 50% | M0 | 38.0 [36.4, 39.4] | 38.3 [36.4, 40.0] | 39.5 [37.4, 41.4] |
| 5.5° and above (50.8%) | 50% | M1 | 49.6 [47.7, 51.1] | 48.5 [46.5, 50.3] | 47.3 [44.9, 49.2] |

Source: `reports/results/conditional_coverage.csv` (`group_kind` = `past_turn`). The intervals are 95% percentile intervals from a vessel-cluster bootstrap with 1,000 resamples (`reports/results/conditional_coverage_meta.json`, `bootstrap`). The manoeuvring shares are from the same meta file (`past_turn_bins`).

![Left: 90% coverage of the ensemble on the test windows, by horizon, for manoeuvring and straight windows, for M0, M5M1 and M6, with vessel-cluster 95% intervals. Right: 90% coverage at +30 minutes by past-turn bin, for M0 and M1, with the same intervals. Made by `scripts/plot_conditional_coverage.py` from `reports/results/conditional_coverage.csv` (ADR 0038).](figures/conditional_coverage.png)

The median 90% region at +30 minutes is 28.72 km² for the ensemble and 88.45 km² for CV (`reports/results/coverage.csv`). For 18 of the 60 ACI rows, some windows have an unbounded region, so the mean area was infinite before ADR 0037. The cause is a burst of misses that drives the delayed ACI level to zero or below, where the threshold is +inf (ADR 0037). The share of unbounded windows is below 1% in every row (at most 0.89%, `inf_share` in `reports/results/coverage.csv` and `reports/results/aci_diagnostics.csv`), and coverage does not change. In `area_km2`, the ACI rows are conditional means over bounded windows only, while the split, Mondrian and CV rows are unconditional means. The column mixes estimands, so compare medians (`area_km2_median`, all windows), or read an ACI mean with `inf_share`. For the ensemble at +30 minutes, the ACI conditional mean is 61.98 km² and the median is 30.09 km² (ADR 0037).

The report does not claim conditional coverage on manoeuvring windows under the future-track label. Under that label no region that uses only the past reaches 90% there at +30 minutes (VES-7, above). Under the past-only label the production region covers 88.9% at +30 minutes (vessel interval 86.6 to 90.6%), within about one point of nominal. The VES-7 candidates were not rerun on that label. The coverage is near nominal over all windows and over most groups. Conditional on the past-turn bin, M1 brings the lowest bin close to nominal at 90%, but not the top bin, where manoeuvres concentrate. These results are documented, and M1 is not adopted as the headline method (ADR 0038).

## 7.4 Breakdowns

The breakdown tables from the earlier runs have no intervals (`docs/decisions/0013-metrics-and-significance.md`). The label comparison below has vessel-cluster intervals, and the segment table after it does not. Groups with few vessels are less reliable. The segment table uses the means and medians in `reports/results/breakdown_density.csv`, `breakdown_manoeuvre.csv`, `breakdown_speed_band.csv` and `breakdown_ship_group.csv`. The last column is from `reports/results/skill.csv`.

The past-only label (ADR 0046) and the future-track label of ADR 0013 are compared below (`reports/results/manoeuvre_v2/breakdown_by_label.csv`, `scripts/manoeuvre_breakdown.py`). Differences are ensemble minus CV, in metres, with vessel-cluster 95 % intervals.

| Label | Group | Windows | Vessels | Mean +30 m, CV / ensemble | Mean difference +30 m [CI] | Median +30 m, CV / ensemble | Median difference +30 m [CI] | Median difference +10 m [CI] | Ensemble better than CV, +30 min |
|---|---|---:|---:|---|---|---|---|---|---:|
| Both | all | 157,924 | 417 | 1,963 / 1,649 | −314 [−504, −154] | 739 / 707 | −31 [−69, +1] | +8.7 [+6.0, +12.5] | 55% |
| Future | straight | 104,548 | 415 | 899 / 941 | +42 [−13, +119] | 415 / 456 | +42 [+33, +54] | +8.0 [+6.3, +10.2] | 45% |
| Future | manoeuvring | 53,376 | 414 | 4,046 / 3,035 | −1,011 [−1,445, −649] | 3,103 / 2,315 | −788 [−1,020, −588] | −18.9 [−38.8, −1.4] | 73% |
| Past | straight | 99,105 | 414 | 1,579 / 1,503 | −77 [−149, +1] | 597 / 619 | +22 [+9, +40] | +7.1 [+4.9, +9.7] | 52% |
| Past | manoeuvring | 41,561 | 414 | 3,168 / 2,240 | −928 [−1,437, −508] | 1,630 / 1,195 | −435 [−712, −222] | +12.5 [−2.1, +26.2] | 61% |
| Past | slow (history median SOG below 3 kn) | 17,258 | 240 | 1,262 / 1,063 | −199 [−365, −109] | 536 / 487 | −49 [−162, +7] | +2.0 [−8.7, +8.4] | 52% |

On straight windows the ensemble's median is above CV's at +10 minutes under both labels. The future-label manoeuvring figure at +10 minutes (−19 m) is an outcome-selected group, and under the past label the manoeuvring and slow median differences at +10 minutes include zero.

| Segment | Windows | Vessels | CV mean +10 / +30 m | Ensemble mean +10 / +30 m | CV median +30 m | Ensemble median +30 m | Ensemble windows better than CV, +30 min |
|---|---:|---:|---|---|---:|---:|---:|
| High density (10 or more vessels within 5 km) | 11,480 | 287 | 791 / 3,875 | 587 / 2,379 | 3,114 | 1,480 | 76%† |
| Medium density (3-9) | 29,742 | 407 | 521 / 2,684 | 424 / 1,977 | 1,227 | 986 | 60% |
| Low density (0-2) | 116,702 | 411 | 258 / 1,591 | 249 / 1,493 | 595 | 619 | 52% |
| Straight | 104,548 | 415 | 191 / 899 | 187 / 941 | 415 | 456 | 45% |
| Manoeuvring | 53,376 | 414 | 651 / 4,046 | 540 / 3,035 | 3,103 | 2,315 | 74%† |
| Speed 1-5 kn | 20,473 | 279 | 262 / 1,252 | 218 / 1,028 | 655 | 510 | – |
| Speed 5-10 kn | 46,407 | 383 | 364 / 1,891 | 315 / 1,600 | 724 | 716 | – |
| Speed 10-15 kn | 71,147 | 358 | 296 / 1,878 | 269 / 1,636 | 726 | 719 | – |
| Speed 15 kn and above | 13,634 | 113 | 709 / 3,999 | 618 / 2,948 | 1,639 | 1,557 | – |
| Cargo | 65,470 | 199 | 238 / 1,519 | 223 / 1,433 | 612 | 612 | 53% |
| Tanker | 30,500 | 94 | 270 / 1,701 | 241 / 1,512 | 798 | 723 | 56% |
| Fishing | 22,472 | 31 | 193 / 1,086 | 174 / 961 | 503 | 492 | 52% |
| Passenger | 13,841 | 20 | 630 / 3,125 | 496 / 2,376 | 1,841 | 1,527 | 60% |
| Tug/service | 12,407 | 27 | 955 / 4,842 | 829 / 3,205 | 2,539 | 1,825 | 60% |
| Other | 12,718 | 57 | 414 / 2,146 | 372 / 1,847 | 868 | 799 | 55% |
| HSC | 516 | 4 | 1,478 / 6,991 | 1,239 / 5,198 | 5,762 | 3,839 | 62% |

† For the high-density and manoeuvring rows, 76% and 74% are after dropping windows with a CV error under 1 m, the basis of the skill table (Section 6.1). On all windows the shares are 73.7% and 73.1%. The manoeuvring share after the drop is 73.8%, and it uses the future-track label.

- **Traffic density.** In high-density water (10 or more vessels within 5 km, 11,480 windows), the ensemble's mean at +30 minutes is 2,379 m against 3,875 m for CV. The ensemble is better than CV on 76% of these windows after dropping windows with a CV error under 1 m (73.7% on all windows). In low-density water the two are close (1,493 m against 1,591 m). CV has the lower median there (595 m against 619 m).
- **Manoeuvre.** On manoeuvring windows (future-track label, 53,376), the ensemble's mean at +30 minutes is 3,035 m against 4,046 m for CV, and its median is 2,315 m against 3,103 m. On straight windows (104,548), the ensemble is better than CV at +10 minutes (187 m against 191 m) and worse at +20 and +30 minutes (533 m against 523 m, and 941 m against 899 m). The skill on straight windows is negative at all horizons (−1.9%, −3.8% and −3.2%). Under the past-only label the gain is still concentrated in manoeuvring windows, but the straight-window median gap is also present (see the label comparison above).
- **Speed band.** At +20 and +30 minutes the ensemble's mean is below CV in every speed band. At +30 minutes the gap is 224 m at 1 to 5 kn, 291 m at 5 to 10 kn, 242 m at 10 to 15 kn and 1,051 m at 15 kn and above.
- **Ship group.** At +30 minutes the ensemble's mean is below CV for every ship group. Cargo has the smallest gap in both absolute and relative terms (1,433 m against 1,519 m, or 6%). Passenger and tug/service have the largest gaps, but they have 20 and 27 vessels. HSC has 516 windows from 4 vessels.

![Mean displacement error at +10, +20 and +30 minutes by traffic density bin, per model, with window counts. Made by `scripts/make_figures.py`.](figures/error_by_density.png)

![Mean error at +30 minutes by manoeuvre, per model, with window counts. Made by `scripts/make_figures.py`.](figures/error_by_manoeuvre.png)

![Median skill against CV by density bin, ship group and manoeuvre, with 95 % bands. The file is `reports/figures/skill_vs_cv_by_segment.png` in the repository. Made by `scripts/make_figures.py`.](figures/skill_vs_cv_by_segment.png)

## 7.5 Quality flags and the unflagged subset

Gap sensitivity (ADR 0047). Removing the 8,636 windows whose span holds a silence above 2 minutes changes the headline as follows. The ensemble's mean gain over CV at +10 minutes is 29 m [−49, −13] without them, against 40 m over all windows, and at +30 minutes it is 257 m [−465, −109] against 314 m. The median difference at +10 minutes is +8.9 m [+6.3, +12.3] without them, against +8.7 m over all windows. At +30 minutes it is −6 m [−33, +19] without them, against −31 m [−69, +1] over all windows, so the +30 median shift is not distinguishable from zero in either sample. The gap windows are 5.5 % of test windows and contribute 71 of the 314 m mean gain at +30 minutes (`reports/results/gap_flags/sensitivity.csv`).

`flag_jump` marks 6 of the 157,924 test windows (0.004%). `flag_speed_mismatch` marks none at the 10 kn threshold (`reports/results/flags.json`). The unflagged subset has 157,918 windows.

| Model | Horizon | Mean m, all windows | Mean m, unflagged windows | Median m, all | Median m, unflagged |
|---|---|---:|---:|---:|---:|
| CV | +10 | 346.5 | 346.5 | 96.0 | 95.9 |
| CV | +20 | 1,047.8 | 1,047.8 | 335.0 | 335.0 |
| CV | +30 | 1,962.6 | 1,962.5 | 738.7 | 738.7 |
| Ensemble (3 GRU+MDN) | +10 | 306.2 | 306.2 | 104.7 | 104.7 |
| Ensemble (3 GRU+MDN) | +20 | 900.3 | 900.1 | 342.1 | 342.1 |
| Ensemble (3 GRU+MDN) | +30 | 1,648.5 | 1,648.0 | 707.4 | 707.3 |

For CV and the ensemble, removing the flagged windows changes the mean and median by less than 1 m. The flags do not change the conclusions of this report (`reports/results/summary_unflagged.csv`; `reports/results/summary_robust.csv`).

The robust summary (`reports/results/summary_robust.csv`) also gives the 90th, 95th and 99th percentile errors. At +30 minutes the ensemble's 95th percentile is 6,185 m and its 99th percentile is 10,219 m. CV has 7,632 m and 13,535 m. The deep models have lower errors in the tail as well as on the mean.

## 7.6 Seed variation

The five deep models were trained at three seeds each (`reports/results/seeds/summary.csv`). The table gives the mean and sample standard deviation of the mean error over the three seeds.

<!-- BEGIN TABLE:seeds_report -->
| Model (3 seeds) | +10 min mean m, mean ± SD | +20 min | +30 min |
|---|---|---|---|
| GRU | 316.0 ± 1.1 | 921.2 ± 2.7 | 1,684.3 ± 2.0 |
| LSTM | 315.6 ± 0.5 | 925.3 ± 5.7 | 1,691.1 ± 11.2 |
| Transformer | 319.6 ± 2.7 | 937.3 ± 4.8 | 1,713.9 ± 6.7 |
| TCN | 306.5 ± 0.7 | 898.1 ± 1.3 | 1,660.5 ± 1.4 |
| GRU+MDN | 313.4 ± 0.8 | 920.7 ± 2.7 | 1,682.6 ± 2.6 |
<!-- END TABLE:seeds_report -->

The seed standard deviation of the mean error ranges from 0.5 to 11.2 m over the five models and three horizons. It is smallest at +10 minutes (0.5 to 2.7 m) and largest for the LSTM at +30 minutes (11.2 m). The TCN is lower than the other four models at every horizon, by more than the seed standard deviation. The gaps between GRU, LSTM and GRU+MDN are 2 to 3 m at +10 minutes. That is close to their seed standard deviations of 0.5 to 1.1 m, so we do not rank them. The ensemble has no seed interval in this table, because it is itself a mean of three seeds.

## 7.7 Case panels

Seven cases are chosen by fixed rules (`reports/figures/README.md`). The table ranks them by the ensemble's error at +30 minutes. The error percentile is among all test windows.

| Case | Window index | Rule | Rule value | Ensemble error at +30 min (m) | Error percentile |
|---|---:|---|---:|---:|---:|
| straight | 12135 | course change under 2 deg, speed change under 5 %, closest to the median error | −0.16 | 707 | 50 |
| turn | 3016 | largest course change of 45 to 120 deg at 8 kn or more, reported SOG matching the track | −119.98 | 3,280 | 84 |
| slowdown | 38030 | speed at least halved over the history, still moving (last/first speed ratio) | 0.12 | 2,987 | 82 |
| failure | 89259 | largest 30-minute error of the ensemble | 28,334.53 | 28,335 | 100 |
| sog_mismatch | 839 | reported SOG under 1 kn at the anchor while the last 5 min moved over 5 kn; largest speed | 0.00 | 141 | 8 |
| harbour | 12306 | future ends within 2 km of a port, at least 6 kn over the first 10 history minutes, last 10 minutes at most half that speed; nearest port Göteborg | 0.00 | 1,742 | 71 |
| crossing | 116822 | high-density bin, mean speed at least 8 kn, course at the anchor at least 60 deg from the dominant course of its 0.05 deg cell | 152.80 | 205 | 15 |

![Harbour case: history, truth, forecasts and the 50% and 90% regions for window 12306, where the future ends within 2 km of a port. The ensemble error at +30 min is 1,742 m, at the 71st percentile. Made by `scripts/make_figures.py` (`reports/figures/README.md`).](figures/case_harbour.png)

![Crossing case: window 116822, in a high-density bin, with the course at the anchor at least 60 degrees from the dominant course of its cell. The ensemble error at +30 min is 205 m, at the 15th percentile. Made by `scripts/make_figures.py` (`reports/figures/README.md`).](figures/case_crossing.png)

![Turn case: window 3016, the largest course change of 45 to 120 degrees at 8 kn or more, with the reported SOG matching the track. The ensemble error at +30 min is 3,280 m, at the 84th percentile. Made by `scripts/make_figures.py` (`reports/figures/README.md`).](figures/case_turn.png)

![SOG mismatch case: window 839, with reported SOG under 1 kn at the anchor while the last 5 minutes moved over 5 kn. The ensemble error at +30 min is 141 m, at the 8th percentile. Made by `scripts/make_figures.py` (`reports/figures/README.md`).](figures/case_sog_mismatch.png)

![Failure case: window 89259, the test window with the largest +30 minute error of the ensemble (28,335 m). Made by `scripts/make_figures.py` (`reports/figures/README.md`).](figures/case_failure.png)

The sog_mismatch case is one window, and the models do well on it. The ensemble error is at the 8th percentile. We do not claim that the models handle reported-SOG errors in general (Section 10.1).

![Transformer cross-attention from forecast step to history step, averaged over 2,000 seeded test windows, and for the turn window 3016. The figure is descriptive, and the report does not claim a mechanism from it. Made by `scripts/make_figures.py`.](figures/attention_map.png)

The straight and slowdown cases (`reports/figures/case_straight.png` and `reports/figures/case_slowdown.png`) are in the repository but not embedded here. The animated voyage with the most test windows is in `reports/figures/case_voyage.gif`.

## 7.8 Maps and the 3D view

The 3D space-time view shows four cases: longitude, latitude and minutes from the anchor, with the history, the truth and each model's forecast. The interactive version is [maps/trajectory_3d.html](maps/trajectory_3d.html).

![3D space-time view of four cases, with the history, truth and forecasts. Made by `scripts/make_figures.py` (`reports/figures/README.md`).](figures/trajectory_3d.png)

The interactive case panels are in [maps/cases.html](maps/cases.html). The animation of one busy test period, with 250 sampled tracks and three highlighted forecasts, is in [maps/trips.html](maps/trips.html).

The median error and the skill of the ensemble at +30 minutes, per 0.05 degree cell over the coastline, are in the two maps below. A cell is shown when it has at least 50 windows.

![Median +30 min displacement error of the ensemble, per 0.05 degree cell over the coastline. Made by `scripts/make_figures.py` (`reports/figures/README.md`).](figures/error_map_30min.png)

![Median +30 min skill of the ensemble against CV, per 0.05 degree cell. Blue is better than CV. Made by `scripts/make_figures.py` (`reports/figures/README.md`).](figures/skill_map_30min.png)

## 7.9 Sanity checks

The checks are from `CLAUDE.md`, section (h). Their results are in `reports/results/sanity.json`, which reports that all checks pass.

| Check | Result | Status |
|---|---|---|
| 1. Baselines beat stay still | CV, CTRV and Kalman are all below stay still at +10, +20 and +30 minutes | Pass |
| 2. Error grows with the horizon | Holds for all ten models | Pass |
| 3. Conformal coverage within 5 points of nominal | Largest deviation 1.79 points (Mondrian, stay still, 90%, +30 min). Split conformal 1.59 points. ACI 0.02 points | Pass |
| 4. No vessel shared between splits | 0 shared MMSI for all six pairs of splits | Pass |

# 8. Ablations

## 8.1 Setup

The ablations are reduced-scale GRU runs on the converged recipe (`docs/decisions/0032-converged-training-on-modal.md`). Each run uses 300,000 training windows, drawn by a seeded subsample, and 20 epochs with warm-up and cosine decay. Patience is 8, and the timeout is 50 minutes. There are seven arms and three seeds each, so 21 runs. The test set is the full vessel-only test split (157,924 windows from 417 vessels). The energy score is not computed for the ablations.

Each arm changes one factor from the reference, which uses the Huber mean loss, 30 minutes of history and static features. The static features are the ship-type group, length, width and a missing flag. Each arm is compared with the reference, paired by seed (`reports/results/ablations_v2/paired.csv`). The design is in `configs/eval_ablations_v2.yaml`, `configs/sweeps/ablations_v2.yaml` and `docs/decisions/0025-ablation-study.md`.

## 8.2 Ablation arms

The table gives the seed mean of the mean error for each arm (`reports/results/ablations_v2/summary.csv`). The difference columns give the paired difference from the reference, with the 95% vessel-cluster interval (`reports/results/ablations_v2/paired.csv`). The reference row gives its own means.

| Arm (7 arms x 3 seeds) | Mean +10 m | Mean +20 m | Mean +30 m | Difference from reference, mean at +10 min [95% CI] | at +20 min | at +30 min |
|---|---:|---:|---:|---|---|---|
| Reference (Huber mean loss, 30 min history, static features) | 318 | 929 | 1,699 | reference | reference | reference |
| History 10 min | 324 | 956 | 1,755 | +6.5 [+1.1, +13.6] | +27.1 [+10.4, +53.9] | +56.3 [+24.4, +113.0] |
| History 20 min | 320 | 938 | 1,718 | +2.3 [-0.2, +5.7] | +8.7 [+1.7, +17.8] | +18.7 [+6.7, +36.0] |
| No static features | 312 | 915 | 1,690 | -6.4 [-19.6, +2.6] | -14.4 [-60.5, +16.1] | -8.7 [-89.9, +46.5] |
| Loss MSE | 334 | 964 | 1,769 | +16.5 [+13.7, +19.8] | +34.8 [+29.9, +39.2] | +69.8 [+59.5, +80.2] |
| Loss NLL | 326 | 965 | 1,799 | +7.7 [+4.1, +11.1] | +35.7 [+26.0, +45.2] | +100.5 [+67.3, +143.1] |
| Loss beta-NLL (beta 0.5) | 326 | 964 | 1,773 | +7.8 [+4.4, +11.3] | +34.3 [+25.5, +43.1] | +74.3 [+55.6, +92.2] |

- **Loss.** Among the loss choices, Huber has the lowest error at every horizon. MSE is 17, 35 and 70 m worse at +10, +20 and +30 minutes. The NLL loss is 8, 36 and about 100 m worse, and beta-NLL is 8, 34 and 74 m worse. All intervals exclude zero. The gap grows with the horizon.
- **History length.** A 20-minute history is 2, 9 and 19 m worse than 30 minutes at +10, +20 and +30 minutes. A 10-minute history is 7, 27 and 56 m worse. At +10 minutes the median is slightly lower for the shorter histories (2.2 m lower for 10 minutes and 1.6 m lower for 20 minutes). At +20 and +30 minutes the shorter histories are worse on the mean.
- **Static features.** Removing them changes the mean by −6, −14 and −9 m. All three intervals include zero, so we find no effect of static features at this scale.
- **Seed variation of the paired differences.** The seed standard deviation of each paired difference ranges from 0.3 to 25.5 m. It is largest for beta-NLL at +30 minutes (`reports/results/ablations_v2/paired.csv`).
- **Coverage.** After split conformal calibration, the 90% coverage of every ablation arm on the test set is between 88.3% and 90.6%. The 50% coverage is between 47.7% and 51.1% (`reports/results/ablations_v2/coverage.csv`).

## 8.3 Transfer

The transfer experiment pretrains a Transformer on cargo and tanker training windows, then fine-tunes it on 10% of the passenger and HSC training windows. A model trained from scratch on the same 10% is the control (ADR 0016). It is rerun on the vessel-only build `773ce47f2150` at the reduced scale of ADR 0025, with three seeds per arm, trained locally on CPU (ADR 0040). Before evaluation, the pipeline asserts that no vessel has source or target training windows and target test windows; the assertion passed with 0 shared vessels. The primary calibration uses the 11 passenger and HSC calibration vessels; the test set is 24 vessels. A sensitivity run calibrates on all 237 calibration vessels (`reports/results/transfer_v_fullcalib/`). The primary numbers are in `reports/results/transfer_v/`.

Errors are in metres on the test subset. Transfer arms show mean ± sd over seeds 0, 1, 2; baselines are single runs.

| Arm | +10 mean | +10 median | +20 mean | +20 median | +30 mean | +30 median |
|---|---|---|---|---|---|---|
| Stay still | 3,418 | 3,894 | 6,605 | 7,053 | 9,555 | 10,106 |
| CV | 661 | 200 | 1,831 | 853 | 3,264 | 1,929 |
| CTRV | 835 | 309 | 2,366 | 1,270 | 3,928 | 2,430 |
| Transfer, from scratch | 594 ± 16 | 278 ± 5 | 1,452 ± 29 | 828 ± 50 | 2,576 ± 30 | 1,645 ± 63 |
| Transfer, fine-tuned | 589 ± 8 | 294 ± 7 | 1,460 ± 36 | 854 ± 46 | 2,570 ± 72 | 1,675 ± 119 |
| Transfer, pretrain only | 649 ± 2 | 228 ± 1 | 1,775 ± 1 | 842 ± 5 | 3,174 ± 1 | 1,852 ± 3 |

90% conformal coverage on the same subset (target 90%):

| Arm | +10 | +20 | +30 |
|---|---|---|---|
| Stay still | 98.3 | 98.3 | 98.4 |
| CV | 90.5 | 94.5 | 91.1 |
| CTRV | 87.1 | 87.5 | 87.4 |
| Transfer, from scratch | 88.0 ± 1.8 | 90.0 ± 1.6 | 89.0 ± 3.2 |
| Transfer, fine-tuned | 87.4 ± 0.3 | 88.9 ± 0.7 | 87.2 ± 1.6 |
| Transfer, pretrain only | 92.3 ± 1.1 | 94.1 ± 0.6 | 90.8 ± 0.3 |

- Fine-tuning does not beat training from scratch. At +30 min the two means differ by 6 m, less than the seed spread (72 m and 30 m), and the same holds at every horizon.
- The pretrained model without fine-tuning has the lowest median error at +10 min (228 m, against 278 to 294 m for the other learned arms). Its mean error is higher than both other transfer arms at every horizon.
- Every learned arm has a lower mean error than CV at every horizon. At +10 min, CV's median (200 m) is below every learned arm's median.
- The coverage check fails in both runs (`sanity.json`, check 3: 5-point tolerance, largest deviation over both levels and all horizons). With the primary calibration, stay still over-covers the 90% level (98.3%), CV, CTRV, the pretrain arm and some fine-tune and scratch seeds are 5 to 11 points off, and stay still under-covers the 50% level at +30 min by 14.4 points. For the 90% level, the nominal lies inside the 95% vessel-bootstrap CI for 22 of 27 transfer rows, so most misses are within sampling noise for 24 test vessels. Recalibrating on all 237 vessels makes it worse: the transfer arms cover 78 to 88% at 90%, and the nominal lies inside the CI for 6 of 27 transfer rows. Radii fitted on other ship groups do not transfer to passenger and HSC. No coverage claim is made for this subset. The superseded build fails the same check (maximum 26.9 points). The tolerance was not changed.
- The result supports no transfer benefit at this scale beyond the three-seed spread. It is one region, one month, 24 test vessels.

## 8.4 Summary

The loss choice matters most. Huber is the best of the loss choices at every horizon, and the likelihood losses are the worst at +30 minutes. Static features have no measurable effect at this scale. History length has a small effect at +10 minutes and a larger effect at +30 minutes. MC dropout is not run, and there is no LSTM-cell arm in the converged ablation set.

# 9. Discussion

## 9.1 Mean and median

The gains are in the mean, and the median changes less. For the ensemble, the mean at +10 minutes is 40.3 m below CV, but the median is 9 m above CV (105 m against 96 m). The paired difference of the median between the gate hybrid and CV is +8.7 m, with a 95% interval from +6.0 to +12.5 m (`reports/results/hybrid/paired_test.csv`). The hybrid is the ensemble in practice (Section 9.2). At +20 minutes the median difference is +7 m, with an interval from −5 to +21 m that includes zero. At +30 minutes the mean falls by 314 m and the median falls by 31 m, with an interval from −69 to +1 m that includes zero. For the hybrid, the paired median difference at +30 minutes is −31 m, with an interval from −69 to +2 m (`reports/results/hybrid/paired_test.csv`). That interval includes zero.

The mean gains come from a small number of windows with large CV errors. Most of them are manoeuvring windows (Section 7.4). A report with medians alone would show the deep models as slightly worse than CV at +10 and +20 minutes. A report with means alone would hide that. Both are reported here.

## 9.2 The median gap against CV, and a past-only gate

On straight segments, CV has the lower median at every horizon. The ensemble's median is 81 m against 73 m for CV at +10 minutes, 243 m against 218 m at +20 and 456 m against 415 m at +30 (`reports/results/hybrid/by_manoeuvre_test.csv`). The paired differences for the hybrid are 8.0, 24.7 and 41.8 m, and each interval excludes zero. On the same straight windows the ensemble has a lower mean at +10 minutes, and a lower 90th percentile at +10 and +20 minutes. At +30 minutes its 90th percentile is higher. The deep models spend a small amount of error on typical straight windows, and save more on the tail at short horizons.

We tested whether a past-only gate could fix this (`docs/decisions/0035-past-only-cv-gate.md`). The gate routes a window to CV when its past track is straight, measured as the absolute course change over the last 10 steps. The threshold is picked on the calibration split. The candidate thresholds are 0, 2, 5, 10, 15, 20 and 30 degrees. The rule is to minimise the calibration median ADE, subject to the calibration mean ADE staying within 1% of the ensemble's. Only the threshold of 0 degrees passes that rule. At 2 degrees, the gate routes 47% of calibration windows to CV, and the mean ADE is 633.5 m against a limit of 633.4 m (`reports/results/hybrid/grid_calib.csv`). At 0 degrees the gate routes 0.3% of calibration windows and 0.3% of test windows. The hybrid is therefore the ensemble in practice. On the test set its 10-minute mean is 306.3 m against 306.2 m for the ensemble, and its median is the same (`reports/results/hybrid/summary_test.csv`).

So the gate is a negative result. A simple past-only feature does not separate the straight windows where CV has the better median. We did not find a cause that a past-only feature can detect. This is a statement about past-only turn gates under the ADR 0035 rule. It does not hold for every past-only gate. A speed gate that routes windows above 5 kn to CV closes the +10 minute median gap in the analysis of `docs/eda/04-error-anatomy.md` (median 95.3 m against CV's 96.0 m), but it routes 83% of windows to CV and raises the ensemble mean from 306 m to 341 m.

A different point forecast does close the median gap. ADR 0036 takes the geometric median of the same pooled mixture as the point, with no gate. The choice used the ADR 0035 rule on the calibration split, over 64 candidates. Test medians at +10, +20 and +30 minutes are 92.8, 319.2 and 684.5 m, against 96.0, 335.0 and 738.7 m for CV (`reports/results/point_forecast/summary_test.csv`). The differences of medians from CV are −3.1 m [−4.8, −0.6], −15.7 m [−26.2, −3.5] and −54.3 m [−88.8, −23.5] (`reports/results/point_forecast/paired_test.csv`). Over the 30-step ADE the median difference from CV is −10.2 m [−17.9, +0.4]. That interval includes zero. On straight windows the point is not distinguishable from CV at +20 and +30 minutes. On manoeuvring windows its median is higher than the ensemble mean forecast's at +20 and +30 minutes (`reports/results/point_forecast/by_manoeuvre_test.csv`). The point is a 256-sample approximation, and the conformal intervals are still centred on the mean (ADR 0036, caveats a to e).

## 9.3 Large errors and data quality

The windows with the largest errors need to be read individually. Window 89259 has the largest +30 minute error of the ensemble, at 28,335 m (Section 7.7). Window 839 is a case where reported SOG is under 1 kn at the anchor while the last five minutes moved above 5 kn. The ensemble does well there (141 m, 8th percentile). The reported SOG in that window does not match the positions over the last five minutes. The figure README counts 323 test windows (0.20%) with this pattern (`reports/figures/README.md`). The quality flag does not catch it (Section 10.1).

## 9.4 Baselines

The Kalman filter is worse than CV at every horizon, by 23, 36 and 47 m (`reports/results/bootstrap.csv`). Its fitted process and measurement noise are interior points of the stored grid (Section 5.2). Its raw 50% regions cover 83 to 86% of windows, so the raw regions are too wide, and calibration shrinks them. CTRV is also worse than CV, by 100, 368 and 668 m. We did not tune the baselines further.

## 9.5 Recurrent models, the Transformer and the TCN

At +10 minutes the single deep models differ by about 11 m, from 307 m (TCN) to 318 m (Transformer). The ensemble is 1 m below the TCN. The seed analysis (Section 7.6) shows that the TCN is the best single model at every horizon by more than the seed standard deviation. The GRU, LSTM and GRU+MDN differ by less than 3 m from each other at +10 minutes, which is not a reliable ranking.

The validation selection and the test ranking differ. The TCN has the highest validation ADE at seed 0 (562.9 m, Section 5.8). It is the best single model on test at all horizons. The ensemble was chosen from the GRU+MDN on validation before any test result was used, and we keep that choice. The report does not select a model on test.

TrAISformer, the token model of ADR 0039, is 17 to 128 m above GRU+MDN on the mean. The seed SDs of the other models are 0.5 to 11 m (Section 7.6). TrAISformer has one seed, so its own seed spread is unknown, and we do not claim a ranking for the token model.

## 9.6 Calibration and shift

Split conformal regions hold on the test set for the deep models (89.5 to 90.8%). The 50% regions are within 1.5 points of nominal for the deep models. The conformal guarantee is marginal. It assumes that calibration and test windows are exchangeable. The splits are by vessel, and no vessel is in both the calibration and test splits. This removes vessel-level leakage, but it does not make the test set representative of other months.

The per-segment coverage gap is the larger issue under the future-track label. Manoeuvring windows, labelled that way, are covered 75 to 80% at the 90% level, and high-density windows about 82 to 84%. Mondrian by ship group does not close that gap. The future label cannot be used at forecast time, because it is defined from the future track. Under the past-only label (ADR 0046), the production region covers 87 to 89% of past-manoeuvring windows, within about three points of nominal, and its +30 minute interval includes 90%. Section 7.3 reports a study of regions that use only the past, run under the future label (ADR 0038). None of its candidates brings future-labelled manoeuvring windows to 90%. A partition by past course change brings the two lower past-turn bins to within one point of nominal, and leaves the top bin 1.1 to 1.6 points short. The regions should be read as marginally calibrated for this month and this region, and the coverage of turning windows depends on how turning is defined.

## 9.7 Scope and next steps

The study covers one region, one month and Class A vessels only (Section 10.1). The main models were trained to convergence on Modal T4 GPUs, with early stopping and seeds 0, 1 and 2. The ablations used 300,000 training windows and 20 epochs. The later-month test is in Section 9.8. Next steps, in order of value: a richer past-only signal for the coming manoeuvre (Section 7.3, ADR 0038); the transfer experiment on the vessel-only split (Section 8.3); a full-scale ablation; and the CPU and GPU agreement check (`docs/decisions/0022-trainer-device.md`).

## 9.8 Distribution shift (June 2024)

The March-trained models were evaluated on June 2024 (1 to 28 June, same box and filters, build `7de62ee2b936`; ADR 0041). Calibration stays on the March calibration split, so the threshold does not absorb the shift. The June test set is every June window (1,207,862 windows, 2,698 vessels). Of those vessels, 1,786 (627,624 windows) are unseen by the March train split. The unseen-vessel run is reported beside the all-vessel run, because the 912 vessels that June shares with March train could give good numbers by leakage. Each vessel-level CI resamples vessels (ADR 0013). The change CIs treat the March and June samples as independent, which ignores the 912 shared vessels; they are approximate.

Mean error in metres, with 95% vessel-bootstrap CIs (`reports/results/shift/shift_compare.csv`):

| Model | Horizon (min) | March | June, all | June, unseen | Change, all | Change, unseen |
|---|---:|---:|---:|---:|---:|---:|
| CV | 10 | 346.5 [292.4, 410.3] | 394.2 [362.6, 429.7] | 327.7 [301.5, 359.0] | +47.7 [-23.2, +112.6] | -18.8 [-87.2, +45.8] |
| CV | 20 | 1047.8 [896.8, 1220.5] | 1175.5 [1084.4, 1278.2] | 986.4 [915.2, 1072.9] | +127.7 [-60.8, +310.7] | -61.4 [-248.1, +115.6] |
| CV | 30 | 1962.6 [1704.8, 2248.3] | 2159.1 [2009.8, 2326.2] | 1842.0 [1723.2, 1981.9] | +196.6 [-127.3, +508.9] | -120.5 [-432.7, +166.6] |
| Ensemble | 10 | 306.2 [266.0, 351.8] | 297.3 [280.9, 314.3] | 280.9 [264.3, 300.2] | -9.0 [-55.8, +35.7] | -25.4 [-75.1, +21.4] |
| Ensemble | 20 | 900.3 [805.4, 1008.8] | 833.7 [797.3, 871.5] | 831.0 [790.5, 876.5] | -66.6 [-180.2, +36.6] | -69.4 [-180.8, +38.3] |
| Ensemble | 30 | 1648.5 [1504.6, 1800.5] | 1510.2 [1452.6, 1567.4] | 1539.7 [1473.8, 1611.6] | -138.3 [-309.9, +12.5] | -108.7 [-272.1, +52.1] |

Median error in metres, same CIs:

| Model | Horizon (min) | March | June, all | June, unseen | Change, all | Change, unseen |
|---|---:|---:|---:|---:|---:|---:|
| CV | 10 | 96.0 [89.6, 103.9] | 103.4 [98.5, 109.6] | 98.5 [94.5, 103.1] | +7.5 [-1.7, +15.7] | +2.6 [-6.2, +10.5] |
| CV | 20 | 335.0 [306.6, 371.4] | 367.5 [344.0, 397.5] | 337.2 [320.8, 357.3] | +32.5 [-9.7, +72.4] | +2.2 [-37.4, +36.9] |
| CV | 30 | 738.7 [668.8, 838.0] | 803.0 [747.6, 869.8] | 725.2 [685.7, 771.0] | +64.3 [-46.1, +162.1] | -13.5 [-117.8, +69.9] |
| Ensemble | 10 | 104.7 [97.7, 113.5] | 106.9 [103.4, 110.8] | 105.3 [101.3, 109.8] | +2.2 [-6.9, +10.4] | +0.6 [-9.1, +9.2] |
| Ensemble | 20 | 342.1 [316.2, 377.0] | 328.6 [317.6, 341.7] | 337.0 [323.0, 353.1] | -13.4 [-49.8, +16.0] | -5.1 [-43.5, +25.9] |
| Ensemble | 30 | 707.4 [649.1, 787.5] | 657.3 [628.3, 686.1] | 685.6 [655.6, 721.1] | -50.1 [-135.5, +16.4] | -21.8 [-105.4, +48.4] |

Conformal coverage (static split regions, March calibration), 50% and 90% levels:

| Model | Horizon (min) | March 50 / 90 | June, all 50 / 90 | June, unseen 50 / 90 |
|---|---:|---:|---:|---:|
| CV | 10 | 0.502 / 0.900 | 0.481 / 0.878 | 0.494 / 0.906 |
| CV | 20 | 0.503 / 0.894 | 0.481 / 0.872 | 0.501 / 0.904 |
| CV | 30 | 0.500 / 0.897 | 0.483 / 0.877 | 0.504 / 0.908 |
| Ensemble | 10 | 0.499 / 0.897 | 0.497 / 0.897 | 0.498 / 0.899 |
| Ensemble | 20 | 0.493 / 0.901 | 0.496 / 0.905 | 0.499 / 0.905 |
| Ensemble | 30 | 0.488 / 0.898 | 0.501 / 0.906 | 0.499 / 0.905 |

Reading the table:

- **The error change is not significant.** For the ensemble, the mean changes are negative at every horizon (-9, -67 and -138 m, all CIs crossing zero), and the median is 2 m higher at 10 min and 13 to 50 m lower at 20 and 30 min. For CV, the June mean and median are higher on all vessels, and those CIs cross zero too. On the unseen vessels, no change is distinguishable from zero for either model.
- **Coverage at 90% drops for CV only.** CV's static 90% coverage falls by 2.0 to 2.3 points on all June vessels (0.872 to 0.878, against 0.894 to 0.900 in March). The ensemble stays within 1 point of nominal at every horizon (0.897 to 0.906). The unseen subset shows the opposite: CV is at 0.904 to 0.908 and the ensemble at 0.899 to 0.905. So the CV drop sits in the 912 vessels that March train also holds. The cause is not established here [INFERENCE].
- **Delayed ACI keeps the nominal level, but its regions become unbounded.** The ACI 90% coverage is 0.900 for the CV, GRU+MDN and ensemble rows, on both subsets. The share of windows with an unbounded region rises sharply under shift. For GRU+MDN and the ensemble on all June vessels, it is 0.11 at 10 min, 0.53 at 20 min and 0.66 at 30 min. In March it was at most 0.009 at every horizon. On the unseen vessels it is 0.001 at 10 min, 0.15 at 20 min and 0.41 to 0.42 at 30 min. Median ACI area is therefore infinite in those rows, and mean area stays finite over the bounded windows. ADR 0037 covers this case. Under shift it occurs far more often, so the unbounded share has to be read next to any ACI area.
- **Coverage at 50% is slightly low for CV and close to nominal for the ensemble.** CV's 50% coverage is 0.481 to 0.483 on all June vessels, against 0.500 to 0.503 in March.

Sanity check 3 (conformal coverage within 5 points of nominal) fails for the all-vessel June run. The failure is the `stay_still` baseline, at 10.1 points. That is the shift itself. The `stay_still` error distribution changes sharply between months, while the calibration stays on March. The ensemble and the GRU+MDN, which the report relies on, are within 1 point. The check passes on the unseen-vessel run. The run's `sanity.json` records the failure, and the failing check is not hidden.

Sources: `reports/results/shift/summary.csv`, `coverage.csv`, `shift_compare.csv`, `meta.json` and `sanity.json`; the unseen-vessel run is in `reports/results/shift/unseen/`.


# 10. Limitations

## 10.1 Data

- **One month, one season.** The training, validation and calibration data cover March 2024. The split does not use dates, so the main test windows come from the same month as the training windows. The June 2024 test (Section 9.8) is the one later month, and it is a single extra month. Seasonal and weather effects are not sampled (`docs/data_card.md`, section 7).
- **Class A only.** Class B, leisure craft and small vessels are absent. The traffic mix is commercial-heavy.
- **Region.** The box cuts traffic at its edges. Waters east of 13.0 E are outside the data. The effect of Baltic GPS jamming on this box is not checked.
- **Split sizes.** The test set has 417 vessels and 157,924 windows, and the calibration set has 237 vessels and 108,553 windows. Only 4 vessels are HSC (Section 4.6).
- **Self-reported ship type.** The type is not checked against a register. Types outside the groups, and undefined types, are placed in "other". Vessel types can also be classified from AIS tracks in straits ([Nielsen, arXiv 2509.18109](https://arxiv.org/html/2509.18109v1)); this study uses the self-reported type and does not do that.
- **Interpolation.** Gaps up to 10 minutes are bridged by linear interpolation. The error from this has not been measured (`docs/decisions/0005-resampling-interval.md`).
- **Units and time zone.** SOG is assumed to be in knots, COG in degrees and the timestamp in UTC. None of these is checked against a DMA specification or a known event.
- **SOG against the track.** The models take the reported SOG as an input (`X_seq`). A reported SOG that does not match the positions moves the forecast. The `flag_speed_mismatch` flag tests this with a median over the history and a 10 kn threshold. At that threshold no test window is flagged. A separate check finds 323 test windows (0.20%) where reported SOG is under 1 kn at the anchor while the last five minutes moved over 5 kn, and the flag does not capture that pattern. The 10 kn threshold is a choice, and `docs/decisions/0027-quality-flags.md` asks for it to be checked on the full build.
- **The jump flag.** `flag_jump` marks 6 test windows. Removing them changes no result by more than 1 m (Section 7.5). Cleaning already enforces the 40 kn limit on fixes, so few jumps are expected.
- **Overlapping windows.** Windows are not independent samples.
- **Stationary windows.** Windows with median SOG below 1 kn are dropped. The count is not recorded.
- **Licence.** The terms are unverified, and data cannot be redistributed (`docs/data_card.md`, section 2).

## 10.2 Method and compute

- Models are small. The recurrent models are at most about 0.5 M parameters (`docs/decisions/0010-deep-models.md`), and the TCN is about 0.3 M.
- MC dropout is not run (`mc_samples: 0` in the configs). The LSTM-cell comparison is in the main table only, not in an ablation.
- The conformal guarantee is marginal. Manoeuvring windows are under-covered at 90% (Section 7.3). Mondrian by ship group does not fix that.
- For 18 of 60 ACI rows the mean area is over bounded regions only, because some windows have an unbounded region (below 1% of windows in every row). The mean is a conditional mean over bounded regions, so it must be read with `inf_share` (ADR 0037).
- The Kalman filter is fitted on 20,000 training windows, not all of them (`reports/results/meta.json`).
- Seeds: the five deep models have seeds 0, 1 and 2 (Section 7.6). The ablation reference and each arm have seeds 0, 1 and 2. The ensemble is three GRU+MDN seeds.
- The gate of Section 9.2 is a negative result on one split. It was not tuned further.
- The GPU runs are on Modal, and their numerical agreement with CPU runs is not measured (`docs/decisions/0022-trainer-device.md`).

## 10.3 Open items

The following items are not in the listed results files, and are left as placeholders:

- The vessel count of the training split, and the vessel and window counts of the validation split (`val_es`) in the vessel-only build (Section 4.5).
- The parameter counts of the LSTM, the Transformer and the GRU+MDN (Section 5.3).
- The source of the 547 m validation ADE for GRU+MDN in `configs/eval_vessel_v5.yaml`, against 548.0 m in the run record (Section 5.8).
- The transfer experiment on the vessel-only split (Section 8.3).
- A script that writes the tables of Sections 7 and 8 from the CSVs (Section 12).
- A second and third TrAISformer seed. The result is one run, and the run was resumed from epoch 17 (ADR 0039, Results).

One further item is a documented limitation rather than a placeholder. Manoeuvre-conditional coverage: no region that uses only the past brings manoeuvring windows to 90% at +30 minutes (75.2% under the production region), and the top past-turn bin is 1.1 to 1.6 points short under the optional M1 method (Section 7.3, ADR 0038).

## 10.4 Split integrity and leakage

The split is vessel-disjoint at the MMSI level (Section 4.5). An audit of build `773ce47f2150`
(`docs/eda/03-split-integrity-leakage.md`) found three partial leaks. `scripts/split_sensitivity.py`
measures each one on the frozen build and writes `reports/results/split_sensitivity/` (ADR 0045).
No dataset was rebuilt and no deep model was re-run.

- **IMO twins.** Two test MMSIs (255805937 and 314843000) share an IMO with a train, validation
  (`val_es`) or calibration MMSI. "Valid IMO" here means non-placeholder only: no check digit is
  tested. They account for 371 test windows (0.23%). Without them the median error of CV, GRU and
  the ensemble changes by +0.1 to +0.7 m. Stay-still changes by -10.9 m at 30 minutes
  (`imo_twins.csv`).
- **Shared routes.** On the brief's definition, 68.0% of test windows have a train window within
  1 km whose 30-minute future track is within 300 m RMS. That definition conditions on the realised
  future. The match uses six track points, not all 30. With all 30 points the share is 68.9%, so
  the six-point approximation moves it by about 0.9 points. On the history track, which uses only the
  past (indices 0 to 28), 66.9% of windows share a route. At 30 minutes the GRU/CV mean-error ratio
  is 0.813 with a shared future route and 0.911 without. On the history track it is 0.848 with a
  shared route and 0.870 without, and 0.858 over all windows (`shared_routes.csv`). The
  history-track gap is the one to quote.
- **Causal anchor.** The pipeline anchor uses the next raw fix. A causal anchor, the last cleaned
  fix at or before t0 dead-reckoned to t0, moves the CV median by +3.2, +6.1 and +9.1 m at 10, 20
  and 30 minutes. Almost all of that comes from the course and speed at t0, not from the position:
  the position alone moves it by +0.05, +0.09 and +0.63 m, and the course and speed alone by +3.08,
  +5.86 and +8.66 m (`causal_anchor_baselines.csv`). Stay-still moves by under 0.3 m. The 201
  windows (0.13%) excluded from every causal row are not a random subset. They come from 18 MMSIs,
  every one has a causal fix with no course, and the pipeline SOG has a median of 0 kn (55% exactly 0
  kn, 83% under 1 kn). Their CV 30-minute median is 129.6 m, against 739.2 m for the scored windows.
  The causal anchor was then applied to the deep models too, without retraining them (ADR 0045,
  addendum). Paired on (mmsi, t0), 157,620 test windows match. The median shifts are +3.4, +6.3 and
  +8.7 m for CV at 10, 20 and 30 minutes, and +3.6, +6.3 and +8.9 m for the ensemble. The mean
  shifts are +7.8, +10.6 and +12.3 m for CV and +6.8, +8.9 and +10.9 m for the ensemble
  (`reports/results/causal_anchor/shift_summary.csv`). The ranking holds: the ensemble is first at
  +10 and +30 minutes, and the Kendall tau between the two orders is 0.96 at +10 minutes and 1.0
  at +20 and +30 minutes (`ranking.csv`). The models were trained on non-causal anchors, so a
  causally trained model is not measured. The audit's +7 to +11 m estimate did not extrapolate to
  t0, so the smaller shifts above are the ones to quote.

**Disclosure.** The vessel-only split (commits `cced91c` and `c44b09e`, dated 14 December) was
adopted after the main test tables of the earlier `vessel_date` build were committed (`c34974a`,
13 December). ADR 0026 gives a data-volume reason, and nothing links the change to any metric, but
test numbers existed when it was made. The test split shares all 28 calendar days with the training
split (checked from the window timestamps), so there is no test of later dates. The processed build
records git commit `b9456bb`. The evaluation metadata (`runs/eval_vessel_v5/meta.json` and
`reports/results/meta.json`) records `425e32e`, the commit of the rerun `c33eaa0` ("rerun the v5
evaluation at 425e32e"). Section 12 earlier cited `5c69c97`, the commit before that rerun. Between
the two, the predict path is unchanged: `predict()` in `src/aistraj/train/predict.py` and the
per-window error code in `src/aistraj/eval/run.py` are not modified. The changes add an unused
`iter_mixtures` function, the `inf_share` coverage field and the point-forecast code.

# 11. Syllabus mapping

The module titles below follow the brief. The course syllabus text is not in the repository.

| Module | Topic | Where it appears | Status |
|---|---|---|---|
| Module 2 | Regularisation | Weight decay 1e-4, gradient clipping, LayerNorm (`docs/decisions/0010-deep-models.md`) | Configured and run |
| Module 2 | Dropout | Dropout 0.1 in the GRU config (`configs/models/gru.yaml`) | Configured and run |
| Module 2 | Early stopping | Patience 8 on validation ADE in the converged runs (`docs/decisions/0032-converged-training-on-modal.md`) | Run; Section 5.8 |
| Module 2 | Adam | AdamW, learning rate 1e-3 (`docs/decisions/0010-deep-models.md`) | Run |
| Module 2 | Initialisation | Xavier; orthogonal recurrent weights for the GRU (`docs/decisions/0010-deep-models.md`) | Run |
| Module 3 | Transformers | Non-autoregressive Transformer with horizon queries (`docs/decisions/0010-deep-models.md`) | Run; results in Section 7 |
| Module 3 | Transfer learning | Pretrain on cargo and tanker; fine-tune on 10 % of passenger and HSC (`docs/decisions/0016-transfer-learning-experiment.md`) | Re-run on the vessel-only build (Section 8.3) |
| Module 4 | RNNs | GRU and LSTM encoders (`docs/decisions/0010-deep-models.md`) | Run; results in Section 7 |
| Module 4 | Seq2seq | GRU and LSTM encoder-decoder with a 30-step decoder | Run; results in Section 7 |
| Module 4 | LSTM and GRU comparison | Both trained to convergence at seeds 0 to 2 | Run; results in Sections 7.1 and 7.6 |

# 12. Reproducibility

Run from the repository root. The data are git-ignored and are rebuilt from the scripts. The main evaluation was run at commit `425e32e` (the rerun `c33eaa0`) on data hash `a59929d79a62` (`reports/results/meta.json`).

```bash
uv sync                                    # install the locked environment
make lint                                  # ruff lint and format check
make test                                  # uv run pytest -m "not slow"
uv run pre-commit run --all-files          # all pre-commit hooks

# Data (needs the DMA archive; see docs/environment.md)
uv run python scripts/download_ais.py --config configs/download.yaml
uv run python scripts/build_dataset.py --config configs/data_vessel.yaml --period main

# Kalman parameters (reads the training windows of the vessel build)
uv run python scripts/fit_kalman.py --train data/processed/773ce47f2150/main/train.npz \
    --out runs/kalman_vessel/kalman.json

# Converged training on Modal (seed 0; seeds 1 and 2 use configs/sweeps/main_seeds12.yaml)
uv run modal run scripts/modal_train.py --config configs/models/gru.yaml \
    --data-subdir vessel_773ce47f2150 --jobs configs/sweeps/main_seed0.yaml

# Main evaluation, seed evaluation, ablations and the gate
uv run python scripts/evaluate.py --config configs/eval_vessel_v5.yaml
uv run python scripts/evaluate.py --config configs/eval_vessel_v5_seeds.yaml
uv run python scripts/evaluate.py --config configs/eval_ablations_v2.yaml
uv run python scripts/ablation_paired.py --eval-dir reports/results/ablations_v2

uv run python scripts/hybrid_gate.py --data-dir data/processed/773ce47f2150/main \
    --runs runs/v_gru_mdn_s0 runs/v_gru_mdn_s1 runs/v_gru_mdn_s2

# Split-integrity sensitivities (Section 10.4, ADR 0045; needs the daily cleaned fixes)
uv run python scripts/split_sensitivity.py --daily-dir data/interim/daily

# Results table (reads reports/results; see the check note below)
uv run python scripts/make_results_md.py --results reports/results --out reports/RESULTS.md
# Headline tables in report.md, slides.md and RESULTS.md, from reports/results (ADR 0044)
uv run python scripts/make_report_tables.py

# Figures and interactive views
OMP_NUM_THREADS=1 uv run python scripts/make_figures.py

# Report PDF
bash scripts/build_report_pdf.sh
```

The tables in Sections 7 and 8 are assembled from the CSVs named in each caption. They were assembled from those CSVs and checked against them; no script writes this report. The figure command above is the one given in `reports/figures/README.md`.

The ablation and seed analyses are in `reports/results/ablations_v2/` and `reports/results/seeds/`. The hybrid gate is in `reports/results/hybrid/`. The earlier window-level results in `reports/results/superseded/transfer/` and `reports/results/superseded/ablations/` are not used in this report.

The config hash `773ce47f2150` and the data hash `a59929d79a62` are recorded in `reports/results/meta.json`. The data card's section 10 gives a read-only command for each number. Use the same commit to reproduce a result.

GPU training runs use `docs/gpu.md` and `scripts/modal_train.py`. The cost ledger is `docs/modal_costs.md`.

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
