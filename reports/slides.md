---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _class: lead -->

# Vessel trajectory prediction from AIS

## 10 to 30 minutes ahead, with uncertainty

PAAML506, VIT MSc AI/ML, problem P02

avianthonf, 14 December 2026

---

## Why this matters

- Busy waters such as the Kattegat and Øresund need early warning of ship positions.
- Collision avoidance and traffic planning use forecasts 10 to 30 minutes ahead.
- A point forecast alone is not enough: the forecast needs an honest uncertainty region.

---

## The data

- Danish Maritime Authority (DMA) Class A AIS, 1 to 28 March 2024 (28 days).
- Box: lat 55.0 to 58.0 N, lon 10.3 to 13.0 E (Kattegat and Øresund).
- 95,760,282 position rows kept after cleaning, from 29,114 voyages.
- 1,113,614 windows: 30 minutes of history and 30 minutes of future, one window every 5 minutes.

Source: `docs/data_card.md` (sections 4 and 5), `data/processed/773ce47f2150/main/meta.json` (not committed).

---

## Split by vessel

| Split | Vessels | Windows | Used for |
|---|---|---|---|
| train | 1,808 | 800,052 | fitting the models |
| val_es | 106 | 47,085 | early stopping |
| calib | 237 | 108,553 | conformal calibration |
| test | 417 | 157,924 | reported results |

- Each vessel is in one split only. A check of the split files found no shared vessel (ADR 0026).
- Every split covers all 28 days. The test is a same-month test on unseen vessels, not a later-month test.

Source: `reports/results/meta.json`, `docs/data_card.md` (section 5).

---

## The method

- Input: 30 minutes of history, as 30 one-minute steps.
- Target: displacement from a constant-velocity (CV) prediction, in a heading-aligned frame.
- Models: GRU, LSTM and Transformer sequence models, a temporal convolutional network (TCN), and a GRU with a mixture-density head (GRU+MDN, ADR 0028).
- Point loss for the residual models: a robust (Huber) mean loss (ADR 0021).
- Uncertainty: split conformal 50% and 90% regions, calibrated on the calib split (ADR 0012).
- Ensemble: the mean of three GRU+MDN seeds, chosen on validation ADE (`configs/eval_vessel_v5.yaml`).

---

## The baselines

- **Stay still:** predict the last position.
- **Constant velocity (CV):** extend the last velocity.
- **Constant turn rate (CTRV):** extend the last velocity with a turn rate.
- **Kalman filter:** constant-velocity model with fitted noise terms.

Source: `reports/RESULTS.md`, ADR 0009.

---

## Headline: mean error on the test split

Mean haversine error in metres, with 95% vessel-cluster bootstrap CI (1000 resamples).

<!-- BEGIN TABLE:slides_mean -->
| Model | +10 min | +20 min | +30 min |
|---|---|---|---|
| `stay_still` | 2,899.2 [2,719.8, 3,099.5] | 5,683.1 [5,315.7, 6,081.0] | 8,370.7 [7,839.5, 8,973.8] |
| `cv` | 346.5 [292.4, 410.3] | 1,047.8 [896.8, 1,220.5] | 1,962.6 [1,704.8, 2,248.4] |
| `ctrv` | 446.5 [382.4, 522.8] | 1,415.8 [1,256.5, 1,604.6] | 2,630.7 [2,393.5, 2,920.3] |
| `kalman` | 369.3 [313.0, 435.3] | 1,084.1 [930.4, 1,260.4] | 2,009.2 [1,748.4, 2,299.6] |
| `gru` | 315.3 [273.4, 365.5] | 920.9 [822.2, 1,032.9] | 1,683.7 [1,537.7, 1,845.0] |
| `lstm` | 315.2 [273.6, 364.4] | 921.4 [824.0, 1,031.3] | 1,681.2 [1,535.7, 1,845.8] |
| `transformer` | 318.3 [274.7, 367.1] | 933.6 [832.2, 1,045.5] | 1,712.1 [1,561.3, 1,878.7] |
| `tcn` | 307.4 [267.4, 356.2] | 899.6 [805.7, 1,006.3] | 1,662.1 [1,526.1, 1,820.8] |
| `gru_mdn` (seed 0) | 312.4 [270.5, 360.2] | 917.7 [817.3, 1,029.4] | 1,679.8 [1,532.9, 1,846.7] |
| `ensemble` (3 seeds) | 306.2 [266.0, 351.8] | 900.3 [805.4, 1,008.8] | 1,648.5 [1,504.6, 1,800.5] |
<!-- END TABLE:slides_mean -->

Source: `reports/results/bootstrap.csv`, `reports/RESULTS.md`.

---

## Headline: median error on the test split

Median haversine error in metres, with 95% vessel-cluster bootstrap CI.

<!-- BEGIN TABLE:slides_median -->
| Model | +10 min | +20 min | +30 min |
|---|---|---|---|
| `stay_still` | 3,137.6 [2,988.5, 3,294.1] | 6,188.8 [5,872.3, 6,509.4] | 9,166.8 [8,669.0, 9,657.6] |
| `cv` | 96.0 [89.6, 103.9] | 335.0 [306.6, 371.4] | 738.7 [668.8, 838.0] |
| `ctrv` | 146.5 [136.9, 159.0] | 566.1 [522.7, 621.9] | 1,255.7 [1,160.2, 1,375.1] |
| `kalman` | 110.2 [103.4, 119.2] | 367.2 [337.6, 407.7] | 791.9 [717.3, 896.3] |
| `gru` | 108.8 [101.5, 117.9] | 345.9 [319.6, 380.7] | 718.4 [660.2, 800.3] |
| `lstm` | 106.6 [99.4, 115.5] | 342.2 [316.5, 375.8] | 707.8 [651.5, 783.7] |
| `transformer` | 101.7 [94.4, 110.6] | 344.0 [318.0, 380.5] | 723.1 [664.0, 810.1] |
| `tcn` | 105.2 [98.2, 114.6] | 349.8 [323.4, 384.8] | 733.1 [672.4, 811.4] |
| `gru_mdn` (seed 0) | 106.8 [99.4, 116.2] | 343.8 [318.4, 377.1] | 712.5 [652.0, 789.6] |
| `ensemble` (3 seeds) | 104.7 [97.7, 113.5] | 342.1 [316.2, 377.0] | 707.4 [649.1, 787.5] |
<!-- END TABLE:slides_median -->

Source: `reports/results/bootstrap.csv`, `reports/RESULTS.md`.

---

## CV against the ensemble and the best single model

| | +10 min | +20 min | +30 min |
|---|---|---|---|
| CV, mean | 346.5 | 1,047.8 | 1,962.6 |
| Ensemble, mean | 306.2 | 900.3 | 1,648.5 |
| Ensemble minus CV, mean (95% CI) | -40.3 [-64.6, -21.0] | -147.5 [-244.8, -70.7] | -314.1 [-504.4, -153.9] |
| CV, median | 96.0 | 335.0 | 738.7 |
| Ensemble, median | 104.7 | 342.1 | 707.4 |
| TCN, mean (best single model on test) | 307.4 | 899.6 | 1,662.1 |

- The ensemble's mean error is 11.6 %, 14.1 % and 16.0 % lower than CV at 10, 20 and 30 min.
- For the ensemble's mean forecast, the median is lower for CV at 10 and 20 min, and lower for the ensemble at 30 min. The geometric-median point forecast (ADR 0036) is lower than CV at all three horizons.

Source: `reports/results/summary.csv`, `reports/results/bootstrap.csv`.

---

## The median gap and the past-only gate

- On straight segments, CV has the lower median: 73 against 81 m at +10 min, 218 against 243 m at +20 min, and 415 against 456 m at +30 min.
- Gate (ADR 0035): use CV when the past track is straight, otherwise the ensemble. The past course change is the feature.
- The threshold chosen on calib is 0.0 degrees. The gate sends 0.27 % of test windows to CV.
- Result: the gated hybrid is within 1 m of the ensemble on mean and median error at every horizon. A past-only turn gate does not close the gap. This is a negative result for turn gates only (`docs/eda/04-error-anatomy.md`, Section 1).
- A different point forecast of the same mixture does close it (next slide).

Source: `reports/RESULTS.md` (median gap section), `reports/results/hybrid/`, `docs/decisions/0035-past-only-cv-gate.md`.

---

## The point forecast that closes the median gap (ADR 0036)

- Point forecast: the geometric median of the pooled mixture, no gate. Chosen on calib only, by the ADR 0035 rule, from 64 candidates.
- Conformal intervals are unchanged. They are still centred on the mean.

| Forecast | +10 min | +20 min | +30 min |
|---|---|---|---|
| CV, median | 96.0 | 335.0 | 738.7 |
| Ensemble mean forecast, median | 104.7 | 342.1 | 707.4 |
| Geometric median, median | 92.8 | 319.2 | 684.5 |
| Geometric median minus CV, median (95 % CI) | -3.1 [-4.8, -0.6] | -15.7 [-26.2, -3.5] | -54.3 [-88.8, -23.5] |
| Geometric median minus ensemble mean, mean (95 % CI) | -4.6 [-6.8, -2.5] | -4.0 [-6.5, -1.3] | +2.9 [-0.8, +7.0] |

- The ADE median difference from CV is -10.2 m [-17.9, +0.4]. That interval includes zero.
- On manoeuvring windows the chosen point's median is higher than the ensemble's at +20 and +30 min.

Source: `reports/RESULTS.md` (point-forecast section), `reports/results/point_forecast/`, `docs/decisions/0036-geometric-median-point-forecast.md`.

---

## Error grows with the horizon

![w:880](figures/error_vs_horizon.png)

Every model's error rises from +10 to +20 to +30 min (sanity check 2). Paired difference from CV at +30 min, negative is better: ensemble -314 m [-504, -154]; GRU -279 m [-465, -116]; LSTM -281 m [-479, -118].

---

## Breakdown: traffic density and manoeuvre

Mean error at +30 min, in metres. The future-track label selects on the outcome, so it is an analysis only (ADR 0013). The past-only label (ADR 0046) is the one to read: straight, manoeuvring, and slow below 3 kn of history SOG.

| Segment | Windows | CV | Ensemble | Stay still |
|---|---|---|---|---|
| High density | 11,480 | 3,875 | 2,379 | 4,373 |
| Medium density | 29,742 | 2,684 | 1,977 | 6,760 |
| Low density | 116,702 | 1,591 | 1,493 | 9,174 |
| Manoeuvring | 53,376 | 4,046 | 3,035 | 6,546 |
| Straight | 104,548 | 899 | 941 | 9,302 |

- The ensemble beats CV in dense and medium traffic and on manoeuvring segments (future label).
- Past-only label: the ensemble's +30 min median is 22 m above CV on straight windows (9 to 40 m). Its +30 min 90 % coverage on manoeuvring windows is 89 % (vessel interval 86.6 to 90.6 %), against 75 % under the future label (ADR 0046).
- On straight segments the mean is lower for CV at +20 and +30 min, as well as the median.

Source: `reports/results/breakdown_density.csv`, `reports/results/breakdown_manoeuvre.csv`, `reports/results/manoeuvre_v2/`.

---

## Uncertainty: 90% coverage

![w:820](figures/coverage_vs_nominal.png)

- Deep models and CV cover 89.4% to 90.8% of test windows at the 90% level. The 50% regions cover 48.8% to 51.5%.
- The calibration shift seen in the earlier build is gone. CV's mean error at +10 min is 329 m on calib and 347 m on test (`meta.json`).
- All four sanity checks in `reports/results/sanity.json` pass.

Source: `reports/results/coverage.csv`, `reports/results/summary.csv`, `reports/results/sanity.json`.

---

## Case study: a turn

![w:760](figures/case_turn.png)

Window 3016 is picked by rule: the largest course change of 45 to 120 degrees at 8 kn or more. The ensemble's error at +30 min is 3,280 m.

Source: `reports/figures/README.md` (case windows table).

---

## What the Transformer attends to

![w:820](figures/attention_map.png)

Mean cross-attention over 2,000 seeded test windows, and the turn window (window 3016). Source: `reports/figures/README.md`.

---

## Ablations (v2): three seeds per arm

Mean error at +30 min in metres, with the seed SD in brackets, and the median.

| Arm | +30 mean (SD) | +30 median |
|---|---|---|
| `reference` (Huber, full history) | 1,699.0 (7.8) | 731.9 |
| `history10` | 1,755.2 (5.9) | 739.2 |
| `history20` | 1,717.6 (11.1) | 734.6 |
| `nostatic` | 1,690.3 (0.6) | 716.6 |
| `loss_mse` | 1,768.8 (5.3) | 897.6 |
| `loss_nll` | 1,799.4 (8.4) | 908.9 |
| `loss_beta_nll` | 1,773.3 (25.5) | 898.2 |

- The Huber reference is the best of the loss choices at every horizon.
- History length and static features change the +30 min mean by at most 3.3%. Removing the static features gives a slightly lower mean.

Source: `reports/results/ablations_v2/summary.csv`, `reports/RESULTS.md` (ablations section).

---

## Seeds: three training seeds per model

Mean error in metres over seeds 0, 1 and 2, with the SD in brackets.

<!-- BEGIN TABLE:slides_seeds -->
| Model | +10 min | +20 min | +30 min |
|---|---|---|---|
| `gru` | 316.0 (1.1) | 921.2 (2.7) | 1,684.3 (2.0) |
| `lstm` | 315.6 (0.5) | 925.3 (5.7) | 1,691.1 (11.2) |
| `transformer` | 319.6 (2.7) | 937.3 (4.8) | 1,713.9 (6.7) |
| `tcn` | 306.5 (0.7) | 898.1 (1.3) | 1,660.5 (1.4) |
| `gru_mdn` | 313.4 (0.8) | 920.7 (2.7) | 1,682.6 (2.6) |
<!-- END TABLE:slides_seeds -->

The spread between seeds is small next to the gap to CV. Source: `reports/results/seeds/summary.csv`.

---

## TrAISformer, one seed

Mean error in metres with 95% vessel-cluster bootstrap CI (1000 resamples). Single seed, mean of 16 samples.

<!-- BEGIN TABLE:slides_traisformer -->
| Model | +10 min | +20 min | +30 min |
|---|---|---|---|
| CV | 346.5 [292.4, 410.3] | 1,047.8 [896.8, 1,220.5] | 1,962.6 [1,704.8, 2,248.4] |
| GRU+MDN (seed 0) | 312.4 [270.5, 360.2] | 917.7 [817.3, 1,029.4] | 1,679.8 [1,532.9, 1,846.7] |
| TrAISformer (seed 0) | 329.9 [289.7, 380.6] | 978.3 [880.7, 1,091.4] | 1,807.4 [1,659.8, 1,978.8] |
<!-- END TABLE:slides_traisformer -->

- One seed. Its mean is below CV by 17 to 155 m, and above GRU+MDN by 17 to 128 m.
- The first invocation completed 17 epochs, and the run was resumed from that checkpoint. The best checkpoint is the last epoch (29 of 30) of the schedule, so a longer run was not tested (ADR 0039).
- The paper's numbers are for 1 to 3 hours, with another grid and split, so they are not comparable (ADR 0039).

Source: `reports/results/traisformer/bootstrap.csv`.

---

## Interactive views

- Case panels on a map: [`reports/maps/cases.html`](reports/maps/cases.html)
- Three-dimensional space-time view: [`reports/maps/trajectory_3d.html`](reports/maps/trajectory_3d.html)
- Animated map of one busy test period: [`reports/maps/trips.html`](reports/maps/trips.html)

The plotly view loads its script from a CDN, so it needs internet access. Source: `reports/figures/README.md`, ADR 0034.

---

## Transfer learning (vessel-only build)

- Cargo and tanker pretraining, then fine-tuning on 10% of passenger and HSC windows, against a model trained from scratch on the same 10%. Build `773ce47f2150`, three seeds, 24 test vessels.
- At +30 min, mean error (mean ± sd over seeds): fine-tuned 2,570 ± 72 m, from scratch 2,576 ± 30 m, pretrain only 3,174 m, CV 3,264 m.
- Fine-tuning and scratch differ by less than the seed spread: no transfer benefit at this scale.
- Coverage check fails in both calibrations (`sanity.json`, check 3). With 11 calibration vessels, 90% coverage is within the vessel-bootstrap CI for 22 of 27 transfer rows; with all 237 vessels the transfer arms cover 78 to 88%. No coverage claim for this subset. Source: `reports/results/transfer_v/` and `transfer_v_fullcalib/`, ADR 0040.

---

## Split integrity: three sensitivities (ADR 0045 addendum)

- **Causal anchor, deep models rescored, not retrained.** Median shift at +10/+20/+30 min: CV +3.4/+6.3/+8.7 m, ensemble +3.6/+6.3/+8.9 m. The ensemble stays first at +10 and +30 min (`reports/results/causal_anchor/`).
- **Route novelty.** 66.9% of test windows share a route with training. Ensemble/CV mean ratio at +30 min is 0.840 on both subsets; at +10 min it is 0.854 on shared routes against 0.917 on the rest (`reports/results/route_novelty/`).
- **IMO twins.** 371 test windows (0.23%). With them dropped, every headline change is under 2 m.

---

## Distribution shift: March models on June 2024

- Same models, March calibration, every June window (1.21 M windows, 2,698 vessels). 1,786 vessels are unseen by March train; the unseen-vessel run is shown too.
- **Ensemble mean error** (m, 10 / 20 / 30 min): March 306 / 900 / 1,649; June 297 / 834 / 1,510. Changes are not significant (vessel-bootstrap CIs cross zero).
- **CV coverage at 90%** drops from 0.90 to 0.87 to 0.88 on all June vessels. The ensemble stays at 0.90 to 0.91. On the unseen vessels both stay near 0.90.
- **Delayed ACI** holds 0.90 coverage, but its 90% region is unbounded for 53 to 66% of windows at 20 and 30 min under shift (against under 1% in March).

---

## Limitations

- **Same month.** The test vessels are unseen, but all four weeks are in every split. The June 2024 shift test (the slide above) covers a later month.
- **One region, one month, Class A only.** Results may not hold for other waters, seasons or vessel classes.
- **Median gap.** A past-only turn gate does not fix it. The geometric-median point forecast (ADR 0036) closes it at each horizon, but its ADE-level gain is not significant, and the intervals stay centred on the mean. The point was chosen on calib and its test pass was run once, after smoke runs on small test subsamples (ADR 0036, caveat a).
- **Gap windows.** 5.5 % of test windows span a raw-fix silence above 2 minutes that the resampler interpolated. They carry 23 % of the +30 min mean gain, and the quality flags do not catch them (ADR 0047).
- **Overlapping windows.** Windows 60 minutes long, 5 minutes apart, so the window counts overstate the independent samples.
- **Data licence.** The DMA conditions of use have not been read (`docs/data_card.md`, section 2).

---

## Cost and next steps

- Converged training ran on Modal T4 GPUs: **$16.63** in total, from the $30 free credit, under the $25 project cap (`docs/modal_costs.md`).
- Next: the licence check, and a longer training run if the budget allows.
- Syllabus: Modules 2 to 4 are covered; see `README.md`, "Syllabus mapping".
