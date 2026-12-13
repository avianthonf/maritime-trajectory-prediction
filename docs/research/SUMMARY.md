# Phase 1 research summary

Status: orchestrator-approved synthesis of the five research notes in this folder. The
decisions in section 4 are final and are recorded in the ADRs in [../decisions/](../decisions/).
This file explains the evidence behind them. It does not change them.

Notes: [01 dataset](01-dataset.md), [02 prior work](02-prior-work.md),
[03 reusable code](03-reusable-code.md), [04 uncertainty](04-uncertainty.md),
[05 visualisation](05-visualisation.md). Compute limits are in
[docs/environment.md](../environment.md).

## 1. Key findings

1. The data is daily and large. DMA publishes one zip per day from 2024-03-01, with no
   missing days to 2026-12-10 (observed listing). A median day is about 641 MB compressed
   and about 6.5 GB of CSV, roughly 36-37 million rows per day (estimate). Each day must be
   streamed, not unzipped. [01, section 1](01-dataset.md); source:
   <https://www.dma.dk/safety-at-sea/navigational-information/ais-data>
2. Only plain HTTP works from this container. HTTPS fails TLS, so downloads use
   `http://aisdata.ais.dk.s3.eu-central-1.amazonaws.com/`.
   [environment.md, network table](../environment.md)
3. The raw data is messy in known ways. In a 1.05 million row slice: 27.3 % of rows are
   exact consecutive duplicates, 7.1 % have a non-nine-digit MMSI (mostly base stations),
   and 10,406 rows have invalid or (0, 0) positions. Unavailable fields are blank, not
   sentinel codes. One 2025 paper reports no duplicates, so the rate is measured on our
   days. [01, section 5](01-dataset.md)
4. The published DMA filter is TrAISformer's: region 55.5-58.0 N, 10.3-13.0 E; SOG of
   30 kn or more removed; 2 h voyage gap; 40 kn implied-speed limit; 10-minute resampling;
   20 h maximum sequence. [02, section 1](02-prior-work.md); source:
   <https://arxiv.org/html/2109.03958v4>. Code licence CeCILL-C (read from its LICENSE file).
5. Short horizons are a thin literature. Only two sources report 10-30 min errors in
   metres. EnvShip (DMA, 10 min): constant velocity 98.4 m ADE, dead reckoning 91.6 m,
   TCN 87.0 m ([02, section 6](02-prior-work.md); <https://arxiv.org/abs/2606.15240>). A
   physics-informed Arctic paper reports 10/20/30 min ADE with units not stated
   ([02, section 6](02-prior-work.md); <https://arxiv.org/abs/2506.12029>).
6. Best-of-N headlines are misleading. TrAISformer's headline numbers are best of 16
   samples. A 2026 leakage study finds the best-of-16 oracle lowers error by 2.1-3.2x and
   that about three fifths of that gain is also obtained by a noise-perturbed
   constant-velocity predictor; vessel sharing between train and test lowers 1 h error by
   23-30 % ([02, section 5](02-prior-work.md); <https://arxiv.org/abs/2609.25827>).
7. A discretised head is the wrong tool at this scale. TrAISformer's cells are about
   1.1 km in latitude, larger than 10-30 min errors. We use a Gaussian regression head on a
   constant-velocity residual instead ([02, section 7](02-prior-work.md); ADR 0007, ADR 0011).
8. A Gaussian head plus conformal calibration is a cheap, checkable uncertainty method.
   Split conformal gives a finite-sample marginal guarantee under exchangeability, and a
   Mahalanobis score yields elliptical regions. Time-ordered data weakens exchangeability,
   so the calibration set is vessel-disjoint, and adaptive conformal inference is a
   sensitivity check ([04, sections 5 and 7](04-uncertainty.md);
   <https://arxiv.org/abs/2107.07511>, <https://arxiv.org/abs/2106.00170>).
9. The needed libraries are small and permissive: pyproj (MIT), geographiclib (MIT),
   scoringrules (Apache-2.0) and pyarrow install on Python 3.13. No AIS decoder is needed
   because the DMA CSVs are decoded. AGPL and stale packages are excluded
   ([03, sections 1-2](03-reusable-code.md)).
10. Visualisation needs no paid service: folium (MIT) with OpenStreetMap tiles; a
    matplotlib GIF of 60 frames is about 56 KB; Okabe-Ito palette is colour-blind safe
    ([05, sections 0 and 5](05-visualisation.md)).
11. Gaps we could not close: no source gives a constant-velocity error at 20 or 30 min on
    AIS; the ITU Class B reporting table was not read from the primary source; GitHub API
    metadata was unavailable for third-party repositories (section 7).

## 2. What we reuse

| Package or source | Purpose in this project | Licence | Note |
|---|---|---|---|
| numpy | arrays, hand-written Kalman and conformal maths | BSD-3-Clause | [03, sec. 9](03-reusable-code.md) |
| pandas | cleaning DMA CSVs, per-MMSI grouping, resampling | BSD-3-Clause | [03, sec. 9](03-reusable-code.md) |
| pyarrow | parquet for per-day filtered tables | Apache-2.0 | [03, sec. 8](03-reusable-code.md) |
| scipy | bootstrap utilities | BSD-3-Clause | [03, sec. 9](03-reusable-code.md) |
| PyTorch (CPU wheel) | GRU, LSTM and Transformer models, training loop | BSD-3-Clause | [03, sec. 4](03-reusable-code.md); ADR 0010 |
| pyproj | check of the local frame; map projection | MIT | [03, sec. 2](03-reusable-code.md); ADR 0007 |
| geographiclib | exact WGS84 geodesic distance | MIT | [03, sec. 2](03-reusable-code.md); ADR 0013 |
| scoringrules | energy score and CRPS | Apache-2.0 | [04, sec. 6](04-uncertainty.md); ADR 0013 |
| PyYAML, dataclasses | YAML configs loaded into typed objects | MIT | [03, sec. 7](03-reusable-code.md); ADR 0014 |
| matplotlib | report figures, animations | Matplotlib licence | [05, sec. 4](05-visualisation.md) |
| folium, shapely | interactive maps and convex-hull cones | MIT, BSD-3-Clause | [05, secs. 1-2](05-visualisation.md); ADR 0014 |
| Natural Earth 50 m coastline | static map coastlines, vendored for offline builds | Public domain | [05, sec. 3](05-visualisation.md) |
| Streamlit, streamlit-folium | demo app (Phase 5) | Apache-2.0, MIT | [05, sec. 7](05-visualisation.md); ADR 0014 |
| pytest | unit tests on `data/sample/` | MIT | [03, sec. 9](03-reusable-code.md) |
| TrAISformer (reference only) | ROI, cleaning rules, design ideas; no code copied | CeCILL-C | [02, sec. 1](02-prior-work.md); ADR 0014 |

## 3. What we build ourselves

| Component | Why we build it | ADR |
|---|---|---|
| DMA download and per-day streaming | Resumable, checksummed, streams from zip; no library fits | [0003](../decisions/0003-data-range-and-region.md) |
| Cleaning rules and voyage splitting | Project-specific rules as named config values | [0004](../decisions/0004-cleaning-thresholds.md) |
| 1-minute resampling and windowing | Horizon targets must land on grid points | [0005](../decisions/0005-resampling-interval.md), [0006](../decisions/0006-windowing-and-history.md) |
| Local frame and features | Rotation-invariant, fast, validated against pyproj | [0007](../decisions/0007-coordinate-frame-and-features.md) |
| Vessel and time splits | Leakage control is the project's own rule | [0008](../decisions/0008-train-val-test-splits.md) |
| Stay-still, CV, CTRV and Kalman baselines | About 50 lines each; transparent for the report | [0009](../decisions/0009-baselines.md) |
| GRU, LSTM and Transformer models | Required by the course; sized for CPU | [0010](../decisions/0010-deep-models.md) |
| Gaussian NLL head with warm-up | Small, standard, easy to explain | [0011](../decisions/0011-loss-and-probabilistic-head.md) |
| Split conformal step (about 20 lines) | MAPIE/crepes lack 2-D region support | [0012](../decisions/0012-conformal-calibration.md) |
| Metrics, breakdowns, vessel bootstrap | Must match our units and single-sample protocol | [0013](../decisions/0013-metrics-and-significance.md) |
| Run logs (CSV/JSON), RESULTS generator | No tracker server; plain files reproduce a run | [0014](../decisions/0014-libraries.md) |
| Maps, ellipses, cones, animations | Built on folium and pyproj; geometry is tested | [0014](../decisions/0014-libraries.md) |

## 4. Experimental design

**Data and region.** DMA daily files 2024-03-01..28 (main), 2024-03-01..07 (pilot).
Region 55.0-58.0 N, 10.3-13.0 E: the TrAISformer box extended south to include the whole
Øresund. Class A only. [ADR 0003](../decisions/0003-data-range-and-region.md),
[ADR 0004](../decisions/0004-cleaning-thresholds.md).

**Cleaning.** Drop non-Class-A rows, MMSIs that are not nine digits or whose first digit is
outside 2-7, invalid or (0, 0) positions, exact and (MMSI, timestamp) duplicates. SOG above
50 kn becomes NaN. Drop fixes implying more than 40 kn. Split voyages at gaps above 10 min;
keep voyages of at least 60 min. [ADR 0004](../decisions/0004-cleaning-thresholds.md).

**Resampling.** 1-minute grid; positions linearly interpolated in a local frame; COG via
sine and cosine; SOG linear. [ADR 0005](../decisions/0005-resampling-interval.md).

**Windows.** History 30 min, 30 per-minute future targets, evaluated at +10/+20/+30 min.
Stride 5 min. Windows with median history SOG below 1 kn are dropped.
[ADR 0006](../decisions/0006-windowing-and-history.md).

**Frame and features.** Local tangent frame centred on the last fix and rotated to its
COG. Inputs x, y (km), SOG (kn/10), sin/cos of COG difference, time before anchor. Static:
ship-type group one-hot, length and width with a missing flag. Deep models predict a
residual over constant velocity. [ADR 0007](../decisions/0007-coordinate-frame-and-features.md).

**Splits.** Vessels hashed by MMSI into 70/15/15 groups; days 1-18 train, 19-22
validation, 23-28 test; validation vessels split into early-stopping and calibration
halves. No vessel appears in two splits. [ADR 0008](../decisions/0008-train-val-test-splits.md).

**Baselines.** Stay still, constant velocity (last SOG/COG), CTRV (5-minute turn-rate
slope), hand-written constant-velocity Kalman filter. Each must beat stay-still.
[ADR 0009](../decisions/0009-baselines.md).

**Deep models.** GRU encoder-decoder (2 x 128) with an LSTM ablation; non-autoregressive
Transformer encoder-decoder (3 layers, d_model 64, 4 heads, 30 horizon queries). Both
≤ ~0.5 M parameters, AdamW + cosine schedule, early stopping on validation NLL, fixed
seeds. [ADR 0010](../decisions/0010-deep-models.md).

**Loss.** Bivariate Gaussian NLL per step after a 2-epoch MSE warm-up, sigma floor 1 m,
bounded rho. Ablation: MSE, NLL, beta-NLL (0.5).
[ADR 0011](../decisions/0011-loss-and-probabilistic-head.md).

**Uncertainty.** Split conformal per horizon on the calibration half: Mahalanobis scores for
probabilistic models and Kalman, Euclidean radii for stay-still/CV/CTRV; levels 50 % and
90 %; raw and conformal coverage both reported. Optional MC dropout (T = 20) and 5-member
ensemble. [ADR 0012](../decisions/0012-conformal-calibration.md).

**Metrics.** Per horizon: mean and median geodesic error (m), ADE/FDE, along-/cross-track
error, coverage, region area, NLL, energy score, inference time. Breakdowns by ship-type
group, speed band (1-5, 5-10, 10-15, >15 kn) and straight vs manoeuvring (|ΔCOG| over the
future 30 min > 20°). Vessel-level paired bootstrap, 1000 resamples, 95 % intervals.
Best-of-N is never the headline. [ADR 0013](../decisions/0013-metrics-and-significance.md).

**Ablations.** History length 10/20/30 min; static features on/off; loss MSE/NLL/beta-NLL;
uncertainty method raw/conformal/MC dropout or ensemble; GRU vs LSTM; transfer learning
(pretrain on cargo+tanker, fine-tune on 10 % of passenger+HSC vs from scratch,
[ADR 0016](../decisions/0016-transfer-learning-experiment.md)).

**Compute.** Pilot 7 days, main 28 days; ≤ ~60 min per CPU training run with seeded
subsampling if over budget; anything over ~2 h moves to the GPU path
([ADR 0015](../decisions/0015-compute-plan.md)).

**Sanity checks** ([CLAUDE.md](../../CLAUDE.md)): baselines beat stay-still; error grows
with horizon; test coverage within a few points of nominal; no vessel in two splits;
results that look too good are checked for leakage first.

## 5. Expected magnitudes

Literature values, not results; used to judge plausibility.

| Setting | Source | Reported value | Caveat |
|---|---|---|---|
| DMA, 10 min, ADE | EnvShip | CV 98.4 m, dead reckoning 91.6 m, TCN 87.0 m | Different protocol; best learned ≈ 12 % better than CV |
| DMA, 10 min, FDE | EnvShip | CV 243.6 m, TCN 222.0 m | Same caveat |
| Arctic tankers, 10/20/30 min | Physics-informed paper | 895 / 1091 / 1384 ADE | Units not stated (metres presumed); other region |
| Danish Straits, 30 min | DiffuTraj | ADE 0.210 km | Stochastic model; sampling protocol unchecked |
| DMA, 1 h | TrAISformer Table I | 0.48 nmi best-of-16 | Headline is best-of-16 |
| DMA, 1 h | Capobianco et al. 2021 | linear 1.51 nmi, encoder-decoder 0.80 nmi | 15-min sampling |

We expect 10-minute errors of the order of 100 m and 30-minute errors of several hundred
metres for straight-course vessels, larger for manoeuvring vessels. Every comparison must
state region, year, sampling, history, metric, best-of-N vs single sample and whether the
test set is vessel-disjoint. Ours: single sample, vessel- and time-disjoint.

## 6. Deviations from research recommendations (deliberate)

- 1-minute grid rather than 2 minutes; interpolation error to be measured
  ([ADR 0005](../decisions/0005-resampling-interval.md)).
- CV uses the last SOG/COG, not EnvShip's three-point mean ([ADR 0009](../decisions/0009-baselines.md)).
- TCN (EnvShip's best at 10 min) is not in the plan; the report says so
  ([ADR 0010](../decisions/0010-deep-models.md)).
- Streamlit kept despite note 03, because a demo app is a required deliverable
  ([ADR 0014](../decisions/0014-libraries.md)).
- The local frame uses a first-order equirectangular approximation (≈ 12 m from a true
  azimuthal-equidistant projection at 10 km); forward and inverse are exact inverses and
  all metrics are computed in lat/lon ([ADR 0007](../decisions/0007-coordinate-frame-and-features.md)).

## 7. Risks and open questions

1. DMA licence text is unread (conditions page HTTP 404); credit line from a search summary.
2. Timestamp time zone assumed UTC; day-based splits depend on it.
3. SOG/COG/ROT units unverified against the DMA source (knots and degrees assumed).
4. Duplicate rate (27 % on one slice vs 0 in a 2025 study) is measured on every pilot day.
5. HSC may be absent or rare in March 2024; ADR 0016 is superseded if so.
6. Volume and duplicate figures come from one 41-minute slice.
7. TrAISformer's coastline and moored filters are not in ADR 0004 (no land mask yet);
   stationary windows are removed by the 1 kn median-SOG rule instead.
8. Interpolation error near the 10-minute gap limit is unmeasured.
9. GeoTrackNet references conflict between notes 02 and 03; resolve before citing.
10. scoringrules energy-score signature unconfirmed.
11. Convex-hull cones are an upper bound, not checked against coverage.
12. folium loads Leaflet from a CDN; offline maps untested.
13. Conformal coverage is marginal and approximate under vessel/time shift.
14. One month, one season; test days at the end of March.
15. GitHub Actions is blocked by billing; merges run the CI commands locally
    ([ADR 0017](../decisions/0017-local-checks-while-ci-blocked.md)).
16. No AIS source gives CV at 20 or 30 min; ITU Class B table not read from the primary source.
