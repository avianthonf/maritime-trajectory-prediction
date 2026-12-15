# EDA 02: model-ready windows (build 773ce47f2150, period main)

Scope: the four split files `train`, `val_es`, `calib` and `test` in
`data/processed/773ce47f2150/main/` (main checkout, git-ignored), their density sidecars and `meta.json`.
Every number below comes from a script in the appendix. Outputs are under
`/tmp/claude-0/s/214614274004/scratchpad/eda2/out/` (scratch, not committed). Figures are in
`reports/figures/eda/02/`. Nothing in the pipeline, data, tests, report, ADRs or CLAUDE.md was changed.

## 1. TL;DR

1. **Counts match the data card.** 1,113,614 windows: train 800,052 (1,808 vessels), val_es 47,085 (106),
   calib 108,553 (237), test 157,924 (417). No vessel appears in two splits (0 of 6 pairs). The test
   straight share is 66.2% (104,548 straight, 53,376 manoeuvring), so the report's "66%" is confirmed.
2. **The tensor layout is what the code says, to numerical precision.** Targets are metres in the anchor's
   heading frame, relative to the anchor, not absolute. Recomputing `Y` and `Y_cv` from the raw lat/lon with
   `aistraj.geo` gives a maximum error of 0.0019 m. The history channels match to 2e-6 km. Consecutive windows
   of one voyage are 5 minutes apart and their overlapping history and future arrays are identical in
   154,713 of 154,713 test pairs (780,558 of 780,558 in train).
3. **No detectable train-to-test covariate shift from history features.** A vessel-grouped domain classifier
   (train vs test) reaches out-of-fold AUC 0.52, against 0.50 for chance. The largest test PSI is 0.084
   (width), and every test KS statistic is at most 0.091 (length). The validation split is the exception: its ship-group PSI
   is 0.35, because it has 106 vessels and 60% cargo.
4. **The manoeuvre label is mostly a speed effect.** 58.3% of test windows with SOG under 3 kn are labelled
   "manoeuvring" (63.1% in train). The label reads only the first and the last one-minute segment of the future
   track. It does not use course over ground, as `reports/report.md` says.
5. **Effective sample size is about 10% of the window count.** Within a voyage the lag-1 autocorrelation of the
   +30 min constant-velocity error is 0.78. The effective sample size is 15,254 of 157,924 windows in test,
   66,472 of 800,052 in train and 13,271 of 108,553 in calib.
6. **A few vessels dominate the validation split.** The top 10 vessels hold 41.6% of val_es windows (Gini 0.56).
   In test they hold 15.6% (Gini 0.47), and the largest single vessel holds 2.4%.
7. **About 5.5% of test windows span a data gap.** 8,636 test windows (5.5%) contain an ingested fix gap longer
   than 2 minutes inside their 60-minute span (1.8% longer than 5 minutes, and none longer than 10 minutes).
   These gap windows are 66% manoeuvring, against 34% over all test windows. The figures are a lower bound,
   because gaps are measured on fixes before cleaning.
8. **Targets are plausible, with a few stationary vessels and no test window above 40 kn.** 2.3% of test windows
   move less than 50 m in 30 minutes (3,605 windows). The median displacement at +30 min is 9,185 m. No test
   target implies more than 40 kn. In train one window does, at +10 min (40.0 kn, the cap). Train target tails are
   heavier than test: excess kurtosis at +10 min is 2.46 in train and −0.06 in test.
9. **No duplicates and no all-zero histories.** Zero exact duplicate history arrays in any split (hash and
   exact check). Zero all-zero histories, because the windowing keeps only windows with a median history SOG of
   at least 1 kn. The 1 kn filter is a second source of selection that the data card does not quantify.

## 2. Tensor layout

Shapes are for train. Other splits have the same layout with different N. Checked in
`s01_summaries.py` (dtypes, NaN and inf counts) and `s02_structure.py` (recomputation and overlap).

| Array | Shape | dtype | Content and units | How verified |
|---|---|---|---|---|
| `X_seq[:,:,0]` | (N, 30, ·) | float32 | heading-frame x of the history, km, along the anchor's COG | recomputed from `hist_lat/lon`, max error 2e-6 km |
| `X_seq[:,:,1]` | | | heading-frame y, km, to port | recomputed, max error 1e-6 km |
| `X_seq[:,:,2]` | | | SOG / 10, so units of 10 kn; max 4.70 (train), 3.97 (test) | stride overlap (positions only) |
| `X_seq[:,:,3]`, `[:,:,4]` | | | sin and cos of (history COG − anchor COG), unitless in [−1, 1] | `arctan2` gives a unit circle |
| `X_seq[:,:,5]` | | | (minutes before anchor) / 30; values 0 to 0.967 in 1/30 steps | exactly 30 distinct values |
| `X_static[:, 0:7]` | (N, 10) | float32 | one-hot ship group: cargo, fishing, hsc, other, passenger, tanker, tug_service | row sums exactly 1.0 in all splits |
| `X_static[:, 7]` | | | length / 100 m (max 4.87 train); **0 when the dimension is missing** | min 0.0 in every split |
| `X_static[:, 8]` | | | width / 100 m (max 0.61) | |
| `X_static[:, 9]` | | | missing-dimension flag (1.2% train, 1.8% test) | |
| `Y` | (N, 30, 2) | float32 | future offset in metres, heading frame, at +1 to +30 min, relative to the anchor. x is along COG, y to port. **Not absolute.** | recomputed from `future_lat/lon`, max error 0.0019 m |
| `Y_cv` | (N, 30, 2) | float32 | constant-velocity baseline: x = SOG0 × k minutes, y = 0 | max error 0.0019 m against SOG0 |
| model target | | | `(Y − Y_cv) / 100` (`train/data.py`, `TARGET_SCALE_M`), dimensionless | code read |
| horizons | | | +10 min = `Y[:, 9]`, +20 = `Y[:, 19]`, +30 = `Y[:, 29]` | code read |
| history span | | | 30 points at 1-minute steps, `t0 − 29 min` to `t0`. That is 29 minutes between first and last point | `t0` diffs and overlap check |
| future span | | | 30 points, `t0 + 1` to `t0 + 30` minutes | overlap check |
| stride | | | 5 minutes between anchors of one voyage | 780,558 of 780,558 pairs (train) and 154,713 of 154,713 (test) |
| `t0` | (N,) | int64 | UTC nanoseconds on the 60 s grid (100% of windows) | `t0 % 60e9 == 0` |
| `lat0, lon0, cog0, sog0` | (N,) | float64 | anchor position, course and speed | `hist_lat[:, -1] == lat0` exactly |
| `hist_lat/lon`, `future_lat/lon` | (N, 30) | float64 | positions in degrees | used for the checks |
| `flag_jump`, `flag_speed_mismatch`, `flagged` | (N,) | bool | ADR 0027 flags; kept, not dropped | counts in §7 |
| `mmsi`, `voyage_id`, `ship_group`, `ship_type` | (N,) | int64, str | identifiers and group | |

**Normalisation.** The `.npz` files store raw values. The models standardise inputs with per-channel mean and
standard deviation computed on the training dataset (`train/loop.py`, `input_stats`), and set them as buffers. Calib
and test therefore use the train statistics. Checked in `s04_extra.py`: the calib and test channel means lie within
0.12 train standard deviations of the train mean, and the standard-deviation ratios are between 0.84 and 1.02
(`out/extra.json`).

Other checks: NaN and inf counts are zero in every channel and split. Every window has finite history (`hist_nan_rows` = 0).

## 3. Per-feature distributions

Quantiles are on the full split for the history features (`s03_analysis.py`), and on the full split for the
channel moments (`s01_summaries.py`).

| Feature | Split | 1% | 25% | median | 75% | 99% |
|---|---|---|---|---|---|---|
| SOG at anchor (kn) | train | 0.0 | 6.6 | 9.7 | 11.9 | 20.7 |
| SOG at anchor (kn) | test | 0.0 | 7.4 | 10.3 | 12.3 | 19.3 |
| history turn rate (deg/min) | train | −11.9 (at 1%) | −0.34 | 0.00 | 0.32 | 12.3 |
| history turn rate (deg/min) | test | −10.7 | −0.29 | 0.00 | 0.28 | 11.2 |
| history net move (km) | train | 0.19 | 5.1 | 8.4 | 10.4 | 17.6 |
| history net move (km) | test | 0.65 | 6.1 | 9.0 | 10.8 | 16.5 |
| length (m) | train | 0 | 35 | 90 | 160 | 289 |
| length (m) | test | 0 | 32 | 100 | 179 | 277 |
| hour UTC | train, test | 0 | 6 | 12 | 17 | 23 |

Channel-level statistics (`X_seq`, mean ± SD over all windows and steps, test):

| Channel | Train mean (SD) | Test mean (SD) | Test mean shift, train SD units | Test SD ratio |
|---|---|---|---|---|
| hx (km) | −3.78 (3.40) | −4.05 (3.38) | −0.08 | 0.99 |
| hy (km) | 0.01 (1.18) | 0.02 (1.14) | 0.01 | 0.97 |
| SOG/10 | 0.93 (0.47) | 0.97 (0.43) | +0.10 | 0.92 |
| sin(rel COG) | −0.00 (0.34) | 0.00 (0.32) | 0.01 | 0.96 |
| cos(rel COG) | 0.82 (0.47) | 0.86 (0.39) | +0.09 | 0.84 |
| minutes/30 | 0.48 (0.29) | 0.48 (0.29) | 0 | 1.00 |

Target displacement (metres) at each horizon, from the norm of `Y` at that step.

| Split | +10 median | +20 median | +30 median | +30 1st pct | +30 99th pct |
|---|---|---|---|---|---|
| train | 2,952 | 5,808 | 8,601 | 2 | 17,864 |
| val_es | 3,077 | 6,105 | 9,082 | 72 | 16,722 |
| calib | 3,169 | 6,269 | 9,303 | 4 | 18,341 |
| test | 3,144 | 6,202 | 9,185 | 2 | 17,040 |

**Degenerate features.** `X_seq[:,:,5]` takes 30 values that depend only on the step, so it carries no
per-window information. Its per-window variance is zero. `X_static[:,7]` is 0 whenever the dimension is missing
(9,817 train windows, 2,813 test), which is a sentinel inside a continuous feature. The flag `X_static[:,9]`
exists, but the length channel still reads 0 m.

## 4. Target displacement at +10, +20 and +30 min

Source: `s03_analysis.py`, `s04_extra.py`, figure 1.

- **Heavy tails.** Excess kurtosis at +10, +20, +30 min is 2.46, 2.04, 1.51 in train and −0.06, −0.18, −0.28 in test.
  Skewness in train is positive (0.40, 0.36, 0.28), and in test it is negative (−0.29 at all horizons). Train
  has a heavier right tail, and the train-versus-test difference is visible in figure 1.
- **Two modes.** Figure 1 shows a cruise mode near 10 to 11 kn (about 3.3 km at +10 min and 10 km at +30 min)
  and a slow mode near 2.5 kn. The slow mode is 10.9% of train windows, 10.2% of calib and 9.6% of test (15,194
  windows at +30 min with implied speed 2 to 3.5 kn). Of the slow-mode test windows, 77% are fishing vessels,
  against 14% of all test windows. The top vessel holds 14% of the slow-mode test windows (`s07_slow_mode.py`).
- **Stationary vessels.** Share of windows with displacement under 50 m at +10, +20, +30 min: train 3.3%, 2.5%, 2.6%;
  test 2.7%, 2.4%, 2.3%. The test count at +30 min is 3,605.
- **Implausible speeds.** Implied speed `disp_k / k min` above 40 kn: train 1 window at +10 min (the cap of 40.0 kn), 0
  at +20 and +30 min. Test has none. Maximum implied speed in test is 39.0 kn at +10 min and 37.2 kn at +30 min.
- **Constant-velocity error (median).** Test: 96 m, 336 m, 741 m at +10, +20, +30 min. These match `meta.json`
  (96.2, 335.8, 740.9 m).

## 5. Window structure

Source: `s03_analysis.py` (`autocorr`, `concentration`), `s02_structure.py` (stride), `s04_extra.py` (`n_eff`).

**Stride and overlap.** Consecutive anchors of one voyage are 5 minutes apart, and the 60-minute span of each window
overlaps the next by 55 minutes. Of the within-voyage pairs at 5 minutes, 780,558 of 780,558 in train and 154,713 of
154,713 in test share their overlapping history and future arrays exactly. Other gaps (10, 15, 25 minutes and so
on) are consistent with anchors removed by the 1 kn filter; the removed anchors are not recorded, so this is an
inference.

**Effective sample size.** Autocorrelation of the +30 min CV error at lags 5 to 60 minutes, computed within voyage.
`n_eff = N / (1 + 2 Σ ρ_k)`, summed over lags until ρ drops below 0.02.

| Split | Windows | Lag-1 ρ (5 min) | Lag-12 ρ (60 min) | n_eff | n_eff / N |
|---|---|---|---|---|---|
| train | 800,052 | 0.78 | 0.41 | 66,472 | 8.3% |
| val_es | 47,085 | 0.79 | 0.13 | 6,395 | 13.6% |
| calib | 108,553 | 0.74 | 0.20 | 13,271 | 12.2% |
| test | 157,924 | 0.78 | 0.29 | 15,254 | 9.7% |

For the manoeuvre label the effective sample sizes are 89,512 (train), 6,657 (val_es), 15,015 (calib) and 19,224 (test).

**Vessel concentration.** Windows per vessel:

| Split | Vessels | Gini | Top-10 share | Top 1% of vessels, share | Max windows, one vessel | Median per vessel |
|---|---|---|---|---|---|---|
| train | 1,808 | 0.52 | 6.0% | 9.5% | 6,868 | 268 |
| val_es | 106 | 0.56 | 41.6% | 6.9% | 3,236 | 225 |
| calib | 237 | 0.48 | 20.7% | 5.3% | 3,051 | 315 |
| test | 417 | 0.47 | 15.6% | 8.0% | 3,746 | 236 |

Figure 4 shows the Lorenz curves. No single vessel dominates train or test. The validation split, which drives
early stopping, depends on a few vessels.

## 6. Covariate shift

Source: `s03_analysis.py` (`shift_vs_train`, `domain_classifier_*`). KS is the two-sample statistic against train.
PSI uses 10 quantile bins from train (numeric) or the category shares (categorical). The rule of thumb is PSI
below 0.10 as no shift and above 0.25 as major shift.

| Feature | val_es KS / PSI | calib KS / PSI | test KS / PSI |
|---|---|---|---|
| SOG at anchor | 0.083 / 0.061 | 0.070 / 0.030 | 0.065 / 0.024 |
| history mean SOG | 0.078 / 0.052 | 0.068 / 0.032 | 0.065 / 0.024 |
| history turn rate | 0.047 / 0.067 | 0.024 / 0.014 | 0.021 / 0.011 |
| history net move | 0.104 / 0.072 | 0.076 / 0.039 | 0.061 / 0.035 |
| hour UTC | 0.045 / 0.033 | 0.030 / 0.009 | 0.011 / 0.001 |
| latitude | 0.088 / 0.061 | 0.048 / 0.037 | 0.034 / 0.019 |
| longitude | 0.059 / 0.031 | 0.040 / 0.036 | 0.054 / 0.023 |
| length | 0.173 / 0.165 | 0.117 / 0.081 | 0.091 / 0.080 |
| width | 0.123 / 0.352 | 0.097 / 0.127 | 0.056 / 0.084 |
| density count (5 km) | 0.081 / 0.050 | 0.016 / 0.003 | 0.017 / 0.002 |
| ship group (categorical) | PSI 0.347 | PSI 0.076 | PSI 0.045 |
| density bin (categorical) | PSI 0.041 | PSI 0.003 | PSI 0.001 |
| manoeuvre label (categorical) | PSI 0.034 | PSI 0.008 | PSI 0.005 |

**Domain classifier.** HistGradientBoosting on history features, SOG, length, width, dims-missing, hour and one-hot
group, on 100,000 windows from each side, with 5-fold `GroupKFold` by MMSI.

- Train vs test: out-of-fold AUC **0.522** (fold AUCs 0.43 to 0.63). Chance is 0.50.
- Train vs calib: out-of-fold AUC **0.547** (fold AUCs 0.46 to 0.64).
- Leak demonstration: with a random window-level split and static features only, the AUC is **0.90**. Vessel
  identity is recoverable from length and width, so a window-level split would make the classifier look much better
  than it is. The vessel-grouped version is the one to trust.

**Shift conclusion.** Train and test look the same on every history feature. The validation split is not
representative of train (ship-group PSI 0.35), so anything tuned or early-stopped on it reflects a different fleet
mix.

## 7. Manoeuvre composition

Source: `s03_analysis.py` (`manoeuvre`), `s04_extra.py`. The label is
`manoeuvre_labels` in `src/aistraj/eval/metrics.py`, threshold 20°.

**The label.** `manoeuvre_angle_deg(Y)` is the angle between `Y[1] − Y[0]` and `Y[−1] − Y[−2]`, which are the first and
last one-minute segments of the future track. It is a position-track angle, not a course-over-ground change. The
report (`reports/report.md`, section 5) says "the absolute change in COG over the future 30 minutes is above 20°".
That wording does not match the code.

| Split | Straight share | Straight, SOG ≥ 3 kn | Straight, SOG < 3 kn | Share of windows with SOG < 3 kn |
|---|---|---|---|---|
| train | 62.9% | 68.1% | 36.9% | 16.9% |
| val_es | 71.5% | not computed | not computed | 9.0% |
| calib | 67.2% | not computed | not computed | 14.7% |
| test | 66.2% | 70.1% | 41.7% | 13.7% |

Labelled "manoeuvring" when SOG is below 3 kn: train 63.1%, val_es 58.0%, calib 53.7%, test 58.3%. Above 20 kn:
train 52.5%, test 48.2%, calib 30.0%. A 20° threshold on a 1-minute position segment at 1 to 3 kn is dominated by
position noise. The label therefore mixes real turns with slow drift.

**By ship group, straight share in test:** cargo 75.5%, tanker 70.5%, other 60.7%, fishing 60.2%, passenger
54.9%, hsc 24.2%, tug_service 37.5%. Tug and hsc windows are labelled manoeuvring most often. The hsc group is
only 0.3% of test windows, so its share is a small-sample figure (figure 5).

## 8. Edge cases

Source: `s02_structure.py` (`gap_windows`), `s03_analysis.py` (`edge`).

**Data gaps inside windows.** For each window, the span `[t0 − 29 min, t0 + 30 min]` was checked against gaps between
consecutive ingested fixes of the same MMSI. The ingested fixes are the 166,310,138 rows in `data/interim/daily`, the
input to cleaning, and 28 daily files were read in turn. Gaps longer than 2, 5 and 10 minutes were tested.

| Split | Gap > 2 min | Gap > 5 min | Gap > 10 min | Of the > 2 min windows, manoeuvring |
|---|---|---|---|---|
| train | 50,678 (6.3%) | 16,719 (2.1%) | 0 | 70% |
| val_es | 1,809 (3.8%) | 460 (1.0%) | 0 | 65% |
| calib | 5,540 (5.1%) | 1,791 (1.6%) | 0 | 66% |
| test | 8,636 (5.5%) | 2,828 (1.8%) | 0 | 66% |

The zero count above 10 minutes is a consistency check. The voyage split cuts at gaps over 10 minutes, so no window
should span one. This holds. The counts above 2 and 5 minutes are a lower bound on interpolated spans, because
cleaning removed 439,514 implied-speed outliers and 68,760,094 duplicate rows before resampling, and the resampler
then interpolated across the cleaned gaps. The window-level gap flags are written to `out/gaps_<split>.parquet`.

**Other edge cases:**

| Check | train | val_es | calib | test |
|---|---|---|---|---|
| all-zero history | 0 | 0 | 0 | 0 |
| windows with ≥ 50% zero-SOG history steps | 379 | 0 | 37 | 46 |
| anchor SOG exactly 0 | 26,183 (3.3%) | 256 | 2,572 | 2,994 (1.9%) |
| exact duplicate history arrays (hash, then exact check) | 0 | 0 | 0 | 0 |
| `flag_jump` (implied speed above 40 kn somewhere in the span) | 94 | 0 | 0 | 6 |
| `flag_speed_mismatch` | 669 | 0 | 0 | 0 |
| `flagged` (either) | 763 | 0 | 0 | 6 |
| missing dimensions (length 0) | 9,817 (1.2%) | 186 | 266 | 2,813 (1.8%) |
| non-finite values in any channel | 0 | 0 | 0 | 0 |

Duplicate handling: the row hash in `s01_summaries.py` is a 64-bit wrapping hash over the 180 values of each window.
`s02_structure.py` repeated the check with exact byte comparison (`np.unique` on the raw rows) in all four splits,
and found no duplicate groups.

## 9. Claims checked

Verdicts: **Confirmed** means the number or statement matches the data. **Refuted** means it does not. Each
row cites the script output that shows it (`claims.json`, `analysis.json`, `struct.json`, `extra.json`).

| # | Claim (source) | Verdict | Evidence |
|---|---|---|---|
| 1 | 1,113,614 windows, 2,568 vessels (data card §1, §5) | Confirmed | 800,052 + 47,085 + 108,553 + 157,924 = 1,113,614; vessels 1,808 + 106 + 237 + 417 = 2,568 (`claims.json`) |
| 2 | Per-split window counts (data card §5, `meta.json`) | Confirmed | `claims.json` `meta_split_windows` equals the npz row counts |
| 3 | No vessel in two splits (data card §5) | Confirmed | 0 shared MMSI in all six pairs (`claims.json`) |
| 4 | Test vessels are 16.2% of the total (data card §5) | Confirmed | 16.24% (`claims.json`) |
| 5 | Each window has 30 minutes of 1-minute history (data card §1) | Refuted as worded | 30 points at 1-minute steps, the first 29 minutes before the anchor and the anchor itself. The history span is 29 minutes |
| 6 | 30 minutes of future positions at 1-minute steps (data card §1) | Confirmed | `Y` has 30 steps, `+1` to `+30` min; recomputed exactly (max 0.0019 m) |
| 7 | `X_seq` (N, 30, 6): heading-frame km, SOG/10, sin and cos of relative course, minutes/30 (data card §4) | Confirmed | Channels 0 and 1 recomputed (≤ 2e-6 km); channel 5 takes 30 values (`s02`, `s01`) |
| 8 | `X_static` (N, 10): one-hot ship group, length/100, width/100, missing flag (data card §4) | Confirmed | One-hot row sums = 1.0; length max 4.87 (487 m); missing dimensions give length 0 |
| 9 | `Y` and `Y_cv` in metres, heading frame, relative to the anchor (data card §4, `windows.py`) | Confirmed | Max recomputation error 0.0019 m (`s02`) |
| 10 | Windows every 5 minutes; anchors with median SOG below 1 kn dropped (data card §4) | Confirmed for the stride; the drop is confirmed by the minimum history median of 0.99999998 kn | 780,558 of 780,558 overlap-exact pairs (train); `min_hist_median_sog_kn` (`analysis.json`) |
| 11 | Overlapping windows, not independent samples (data card §5) | Confirmed and quantified | n_eff is 8 to 14% of N (§5) |
| 12 | Splits share the 28 days; every split spans 1 to 28 March (data card §5) | Confirmed | `t0` range 2024-03-01 00:29 to 2024-03-28 23:29 in all four splits (`claims.json`) |
| 13 | Test is 66% straight (report §7, summary) | Confirmed | 66.2%, 104,548 of 157,924 (`claims.json`) |
| 14 | 53,376 manoeuvring test windows (report §7.4) | Confirmed | 53,376 (`claims.json`) |
| 15 | Density bands in test: low 116,702, medium 29,742, high 11,480 (report §7.4 table) | Confirmed | Same counts from the density sidecar join (`analysis.json`, `manoeuvre.test.density_bin_counts`) |
| 16 | Manoeuvring means the absolute change in COG over the future 30 min is above 20° (report §3, `docs/decisions/0013`) | Refuted as implemented | The code uses the angle between the first and last one-minute position segments, `manoeuvre_angle_deg` in `src/aistraj/eval/metrics.py`. Course over ground is not read |
| 17 | Raw ingest rows kept: 166,310,138 (data card §4) | Confirmed | Row count of the 28 files in `data/interim/daily` (`struct.json` `raw_fix_rows_ingested`) |
| 18 | Vessel-level leakage check passed (data card §5, `meta.json`) | Confirmed for the vessel split | §0 vessel overlap = 0. The leakage check itself was not re-run |
| 19 | Density is "other vessels within 5 km" (report §3) | Not checked | The sidecar count was not recomputed from raw fixes |
| 20 | Calibration coverage and model skill numbers (report §6 onward) | Out of scope | Not measured here |

## 10. Risks to model validity (ranked)

1. **Calibration and test intervals assume exchangeable windows, but windows are strongly dependent.** Lag-1
   correlation of the +30 min error is 0.78. The calib split has about 13,000 effective samples, not 108,000.
   Conformal quantiles and naive window bootstraps are too narrow. The report's paired vessel bootstrap is the right
   tool, and this should be stated where coverage is reported.
2. **The manoeuvre label measures noise at low speed.** 58% of test windows with SOG under 3 kn are labelled
   manoeuvring. The label is a two-segment position angle, not a course change. Every straight-versus-manoeuvring
   result (the report's §7.4 breakdown and the claim that deep-model gains concentrate in manoeuvring windows) rests
   on a label that partly measures GPS jitter at slow speed.
3. **Interpolated gap windows carry no flag.** 5.5% of test windows (lower bound) span an ingested gap longer than
   2 minutes, and 66% of them are manoeuvring. The flags in the data catch 6 test windows. Gap windows are a
   non-random subset, so errors on them could bias the manoeuvring breakdowns.
4. **The validation split is not a stable early-stopping signal.** val_es has 106 vessels, its top 10 hold 42% of the
   windows, and its ship-group PSI against train is 0.35. Early stopping on it is noisy and tilts the fleet mix.
5. **One fishing vessel can drive a slow-mode group.** The slow mode (2 to 3.5 kn at +30 min) is 77% fishing. In test,
   one vessel is 14% of those windows, so per-group errors for fishing can rest on a few vessels.
6. **Shared time window across splits.** All four splits cover the same 28 days. The density feature counts vessels in
   any split, so a test vessel can be surrounded by train vessels. This interaction channel was not measured (see
   open question 1).
7. **Missing dimensions are coded as 0 m.** 1.8% of test windows (2,813) have length 0. The flag is present, but the
   continuous channel still reads 0 m, which the model may learn as a real small vessel.
8. **Target tails differ between train and test.** Excess kurtosis at +10 min is 2.46 in train and −0.06 in test,
   and one train window reaches 40 kn. Losses fitted on train will see heavier tails than they are tested on.
9. **The 1 kn history filter is a selection.** It removes windows whose history has a median SOG below 1 kn. The
   models therefore never see a window in which the vessel was stationary for most of its 30-minute history, such
   as a long anchorage. The number removed is not recorded in any file (data card §4 says so too).

## 11. Open questions

1. **Cross-split neighbour leakage.** For each test window, how many vessels within 5 km at the same time are in train?
   The density sidecar gives a count, not identities, so it needs a join of raw fixes by time and position.
2. **Gap share with cleaned fixes.** The gap counts here use ingested fixes, so they are a lower bound. Rerunning the
   gap check on the cleaned, resampled input would give the exact interpolated share.
3. **A course-based manoeuvre label.** How much do the straight and manoeuvring shares change if the label uses the
   course-over-ground change over the future 30 minutes, as the report describes? This needs the future COG from the
   interim fixes.
4. **Windows dropped by the 1 kn filter.** How many anchors were removed, and does their distribution differ from the
   kept windows? The count is not stored.
5. **Length 0 as a sentinel.** Does a model with the length channel masked, or with a true missing indicator, change
   the error on the 1.8% of test windows with missing dimensions?

## Appendix A. Scripts

All scripts are in `/tmp/claude-0/s/214614274004/scratchpad/eda2/`. Run with
`OMP_NUM_THREADS=1 uv run --project /home/user/maritime-trajectory-prediction python -I <script>`. The main checkout
supplies the environment. The scripts import the package from the worktree's `src/` by path, so they read the code
in this branch.

| Script | Purpose | Output |
|---|---|---|
| `s01_summaries.py` | Per-window summary table, X_seq channel stats, target and encoding checks, 64-bit row hash | `out/summ_<split>.parquet`, `out/chan_<split>.json` |
| `s02_structure.py` | t0 grid, stride overlap, exact target and history recomputation with `aistraj.geo`, exact duplicates, raw-fix gaps | `out/struct.json`, `out/gaps_<split>.parquet` |
| `s03_analysis.py` | Target quantiles, feature quantiles, KS and PSI, domain classifier (grouped and leaky), manoeuvre composition, autocorrelation, concentration, edge counts | `out/analysis.json` |
| `s04_extra.py` | Normalisation check, degenerate features, n_eff table, speed split of the label | `out/extra.json` |
| `s05_claims.py` | Direct checks of claims: vessel overlap, counts, straight counts, meta totals | `out/claims.json` |
| `s06_figures.py` | Six figures | `reports/figures/eda/02/*.png` |
| `s07_slow_mode.py` | Composition of the 2 to 3.5 kn mode at +30 min | `out/slow_mode.json` |
| `inspect_keys.py`, `schema.py`, `s_peek.py` | Keys and shapes, parquet schema, quick summaries used while planning | printed only |

The rough frame check in `s01_summaries.py` (column `frame_check_max_abs_m_at30`, 121 m) used a spherical
approximation. It is superseded by the exact recomputation in `s02_structure.py` with the package's WGS84
projection (max 0.0019 m). Only the `s02` value is reported above.

## Appendix B. Figures

All in `reports/figures/eda/02/`, each under 60 KB, Okabe-Ito palette, axes labelled with units.

1. [fig1_target_displacement_log.png](../../reports/figures/eda/02/fig1_target_displacement_log.png): displacement at +10, +20 and +30 min, log x, train vs test, with the 40 kn line.
2. [fig2_covariate_ecdf.png](../../reports/figures/eda/02/fig2_covariate_ecdf.png): ECDF of SOG at the anchor, and of the absolute history turn rate, for train, calib and test.
3. [fig3_autocorrelation_within_voyage.png](../../reports/figures/eda/02/fig3_autocorrelation_within_voyage.png): autocorrelation of the +30 min CV error against lag, with n_eff per split.
4. [fig4_vessel_concentration_lorenz.png](../../reports/figures/eda/02/fig4_vessel_concentration_lorenz.png): Lorenz curves of windows per vessel, with Gini and top-10 share.
5. [fig5_manoeuvre_label_by_speed_and_group.png](../../reports/figures/eda/02/fig5_manoeuvre_label_by_speed_and_group.png): manoeuvring share by SOG band, and straight share by ship group.
6. [fig6_covariate_psi.png](../../reports/figures/eda/02/fig6_covariate_psi.png): PSI of each covariate for calib and test against train, with the 0.10 and 0.25 lines.

## Appendix C. Environment and resource use

- Machine: 4 CPUs, 15 GB RAM, shared. `OMP_NUM_THREADS=1` throughout.
- Peak RSS (`resource.getrusage`, includes the package import): `s01_summaries.py` 2.19 GB (after replacing a
  void-type `np.unique` that peaked at 3.18 GB); `s02_structure.py` 1.86 GB.
- Wall time: `s01` 23 s; `s02` 89 s; `s03` 41 s. The other scripts were not timed. They read summary tables only.
- Peak RSS of `s03` to `s07` was not measured. Their inputs are the summary and gap parquet files (about 163 MB in
  total), and their largest allocation is a 200,000-row design matrix for the classifier.

## Appendix D. What was not verified

- The gap check uses ingested fixes, so the gap shares are lower bounds (open question 2).
- Density counts were taken from the sidecar, not recomputed from raw fixes.
- The data-card claims about the DMA licence and the calibration numbers in the report were not checked.
- The leakage check in `meta.json` was not re-run; the vessel overlap was checked directly.
- The 1 kn filter's removed count is not in any file, so its selection effect is not measured.
