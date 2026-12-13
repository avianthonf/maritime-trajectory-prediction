---
title: "Short-horizon vessel trajectory prediction from AIS data, with calibrated uncertainty"
subtitle: "PAAML506 Deep Learning, VIT MSc AI/ML, problem P02"
author: "[PLACEHOLDER: author names]"
date: "[PLACEHOLDER: submission date]"
status: "DRAFT. Results sections are pending model training and evaluation."
---

# 1. Abstract

<!-- RESULTS: abstract -->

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

**Short horizons are not well covered.** The summary finds only two sources that report 10 to 30 minute errors in metres. EnvShip, on DMA data, reports 10 minute ADE values for constant velocity, dead reckoning and a temporal convolutional network (TCN) ([arXiv 2606.15240](https://arxiv.org/abs/2606.15240)). A physics-informed Arctic paper reports 10, 20 and 30 minute ADE, with units not stated ([arXiv 2506.12029](https://arxiv.org/abs/2506.12029)) (`docs/research/SUMMARY.md`, section 1, item 5).

**TrAISformer and best-of-N headlines.** TrAISformer uses a discretised grid head on DMA data from 2019 ([arXiv 2109.03958](https://arxiv.org/html/2109.03958v4)). Its headline numbers are the best of 16 samples. A 2026 study finds that a best-of-16 oracle lowers its error by 2.1 to 3.2 times, and that a noise-perturbed constant-velocity predictor gets about three fifths of that gain. The same study finds that sharing vessels between training and test lowers the one-hour error by 23 to 30 % ([arXiv 2609.25827](https://arxiv.org/abs/2609.25827)) (`docs/research/SUMMARY.md`, section 1, item 6). For these reasons we report single-sample scores only.

**Grid heads are coarse here.** TrAISformer's cells are about 1.1 km in latitude. That is larger than the 10 to 30 minute errors, so we use a Gaussian regression head on a constant-velocity residual (`docs/research/SUMMARY.md`, section 1, item 7; `docs/decisions/0007-coordinate-frame-and-features.md`).

**Recurrent encoder-decoders.** Recurrent encoder-decoders are a standard choice for AIS prediction ([Capobianco et al., arXiv 2101.02486](https://arxiv.org/abs/2101.02486)). EnvShip reports that a non-autoregressive Transformer did not beat LSTM and TCN at 60 minutes (`docs/decisions/0010-deep-models.md`).

**Uncertainty.** A bivariate Gaussian trained by negative log-likelihood is a low-cost region model ([Social LSTM, CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/Alahi_Social_LSTM_Human_CVPR_2016_paper.html)). Beta-NLL is a common fix for unstable variance heads ([arXiv 2203.09168](https://arxiv.org/abs/2203.09168)). Split conformal prediction gives a finite-sample marginal coverage guarantee under exchangeability ([Angelopoulos and Bates, arXiv 2107.07511](https://arxiv.org/abs/2107.07511)). Mahalanobis scores for split conformal regression are described in [arXiv 2507.20941](https://arxiv.org/pdf/2507.20941). Adaptive conformal inference, which adjusts the level online, is in [arXiv 2106.00170](https://arxiv.org/abs/2106.00170). Conformal regions have been used around LSTM trajectory predictions for planning ([Lindemann et al., arXiv 2210.10254](https://arxiv.org/abs/2210.10254)).

**Baselines.** CTRV is described by [Schubert et al. (2008)](https://www.semanticscholar.org/paper/4c87cf268bef27a01b34eac7566770102c877cfa). Its original paper covers road vehicles, so the vessel parameters here are our choice (`docs/decisions/0009-baselines.md`).

**Data handling.** The TrAISformer filter is the starting point for our cleaning rules ([arXiv 2109.03958](https://arxiv.org/html/2109.03958v4)). The alpha-method review uses a 10 minute gap and a speed cap of 20 kn ([arXiv 2407.04402](https://arxiv.org/html/2407.04402v3)). We do not use the 20 kn cap, because it would remove fast craft (`docs/decisions/0004-cleaning-thresholds.md`). A 2025 study reports GPS jamming in the Baltic, outside our box ([arXiv 2509.18109](https://arxiv.org/html/2509.18109v1)) (`docs/data_card.md`, section 7).

# 4. Data

## 4.1 Source and licence

- Provider: Danish Maritime Authority, historical AIS data. Landing page: <https://www.dma.dk/safety-at-sea/navigational-information/ais-data>.
- Files: one zip per day, `2024/aisdk-2024-03-DD.zip`. The zips are deleted after ingest (`docs/data_card.md`, section 2).
- Licence: **unverified.** The DMA conditions-of-use page returned HTTP 404 when checked. The terms in the data card come from a search summary and must be read from the primary text before any redistribution (`docs/data_card.md`, section 2). [PLACEHOLDER: licence text, once read.]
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
- The number of windows dropped by the stationary rule is not recorded in any file. [PLACEHOLDER: count, from the build log.]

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
- **Ablations.** ADR 0011 plans MSE, NLL and beta-NLL (beta 0.5). [PLACEHOLDER: confirm the final ablation list, including the Huber default.]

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

The study reports which comparisons were pre-specified and which are exploratory. [PLACEHOLDER: list of pre-specified comparisons.]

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

<!-- RESULTS: results -->

# 8. Ablations

<!-- RESULTS: ablations -->

# 9. Discussion

<!-- RESULTS: discussion -->

# 10. Limitations

## 10.1 Data

- **One month, one season.** The data cover March 2024 only. The test split covers 23 to 28 March. Seasonal and weather effects are not sampled (`docs/data_card.md`, section 7).
- **Class A only.** Class B, leisure craft and small vessels are absent. The traffic mix is commercial-heavy.
- **Region.** The box cuts traffic at its edges. Waters east of 13.0 E are outside the data. The effect of Baltic GPS jamming on this box is not checked.
- **Split imbalance.** Train holds 80.6 % of vessels but 87.8 % of windows. Test holds 9.8 % of vessels and 6.8 % of windows. There are no HSC windows in test.
- **Self-reported ship type.** The type is not checked against a register. Types outside the groups, and undefined types, are placed in "other".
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
- Ablation seeds: on CPU, one seed per configuration. [PLACEHOLDER: state the seeds actually used in the results.]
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
| Module 3 | Transformers | Non-autoregressive Transformer with horizon queries (`docs/decisions/0010-deep-models.md`) | Configured; results pending |
| Module 3 | Transfer learning | Pretrain on cargo and tanker; fine-tune on 10 % of passenger and HSC (`docs/decisions/0016-transfer-learning-experiment.md`) | Planned, not run. HSC presence in the data is to be checked. |
| Module 4 | RNNs | GRU and LSTM encoders (`docs/decisions/0010-deep-models.md`) | Configured; results pending |
| Module 4 | Seq2seq | GRU and LSTM encoder-decoder with a 30-step decoder | Configured; results pending |
| Module 4 | LSTM and GRU comparison | LSTM as a cell-type ablation | Planned as ablation |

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

# Evaluation and results table
# [PLACEHOLDER: exact flags for scripts/evaluate.py and scripts/make_results_md.py]
```

The config hash `b8df54efb1b3` and the build commit are recorded in `docs/data_card.md`. The data card's section 10 gives a read-only command for each number. Use the same commit to reproduce a result.

GPU runs use `docs/gpu.md`. They are not part of this reproduction.

# 13. References

1. Danish Maritime Authority, AIS data. <https://www.dma.dk/safety-at-sea/navigational-information/ais-data>
2. TrAISformer. arXiv:2109.03958. <https://arxiv.org/html/2109.03958v4>
3. EnvShip. arXiv:2606.15240. <https://arxiv.org/abs/2606.15240>
4. Physics-informed Arctic prediction. arXiv:2506.12029. <https://arxiv.org/abs/2506.12029>
5. Protocol and leakage study. arXiv:2609.25827. <https://arxiv.org/abs/2609.25827>
6. DiffuTraj. arXiv:2410.09550. <https://arxiv.org/abs/2410.09550>
7. Capobianco et al., recurrent AIS prediction. arXiv:2101.02486. <https://arxiv.org/abs/2101.02486>
8. Capobianco et al., encoder-decoder AIS. arXiv:2205.05404. <https://arxiv.org/abs/2205.05404>
9. Alpha-method AIS review. arXiv:2407.04402. <https://arxiv.org/html/2407.04402v3>
10. DMA Baltic GPS jamming study. arXiv:2509.18109. <https://arxiv.org/html/2509.18109v1>
11. Alahi et al., Social LSTM. CVPR 2016. <https://openaccess.thecvf.com/content_cvpr_2016/html/Alahi_Social_LSTM_Human_CVPR_2016_paper.html>
12. Beta-NLL. arXiv:2203.09168. <https://arxiv.org/abs/2203.09168>
13. Bishop, Mixture density networks (1994). <https://publications.aston.ac.uk/id/eprint/373>
14. Angelopoulos and Bates, conformal prediction. arXiv:2107.07511. <https://arxiv.org/abs/2107.07511>
15. Mahalanobis scores for split conformal regression. arXiv:2507.20941. <https://arxiv.org/pdf/2507.20941>
16. Adaptive conformal inference. arXiv:2106.00170. <https://arxiv.org/abs/2106.00170>
17. Lindemann et al., conformal planning with LSTM predictions. arXiv:2210.10254. <https://arxiv.org/abs/2210.10254>
18. Schubert et al., CTRV (2008). <https://www.semanticscholar.org/paper/4c87cf268bef27a01b34eac7566770102c877cfa>
19. Huber, robust estimation (1964). <https://projecteuclid.org/euclid.aoms/1177703732>
20. Monte Carlo dropout. arXiv:1506.02142. <https://arxiv.org/abs/1506.02142>
21. Deep ensembles. arXiv:1612.01474. <https://arxiv.org/abs/1612.01474>

Author names for references 2 to 6, 8 to 10, 12, 15 and 16 to 17 are [PLACEHOLDER]. The sources in this draft give only titles and links.
