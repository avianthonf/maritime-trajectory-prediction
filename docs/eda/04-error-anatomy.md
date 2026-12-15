# EDA 04: error anatomy of the per-window test errors

Scope. This note looks at the per-window displacement errors of the test split
(`runs/eval_vessel_v5/per_window_errors.npz`: 157,924 windows from 417 vessels, 10 models,
horizons +10, +20, +30 min). It joins `data/processed/773ce47f2150/main/test.npz` and
`density_test.parquet`, after checking that the rows align (same `mmsi` and `t0` in the same
order, no duplicate keys). Errors are haversine distances in metres. "Ensemble" is the
`ensemble` key of the npz, which the report describes as three GRU+MDN seeds.

Intervals are 95% percentile intervals from 1,000 resamples with seed 0, drawn over vessels
(the unit the report uses), unless marked otherwise. Every number here comes from a script
listed in Appendix A. The scripts live in a scratch directory and are not committed.

Acceptance check. The CV and ensemble overall means and medians reproduce the brief to 0.1 m
(Appendix B). Nothing was stopped.

## 1. TL;DR

1. **The mean gain holds.** Ensemble minus CV, mean error: −40.3 m [−64.6, −21.0] at +10,
   −147.5 m [−244.8, −70.7] at +20, −314.1 m [−504.4, −153.9] at +30 (vessel cluster).
2. **The mean gain depends on a few vessels.** The 5 vessels with the largest net gain at +30
   hold 53% of the gain. Removing them halves the +30 gain (−314.1 to −156.8 m). The ensemble
   still wins the mean after removing the top 10 (−118.7 m). 361 of 417 vessels favour the
   ensemble individually. The gain is broad in count and concentrated in size.
3. **The median loss is significant only at +10.** Ensemble minus CV median: +8.7 m
   [6.0, 12.5] at +10. At +20 it is +7.1 m [−4.6, 20.9], and at +30 it is −31.3 m
   [−69.2, +1.4]. The +20 and +30 intervals include zero, which the report does not say.
4. **The gap is a bulk shift, not just the median.** The ensemble's quantile function lies
   above CV's up to quantile 0.715 at +10 (0.539 at +20, 0.434 at +30). Its 1st-percentile
   error is 7.4 m against CV's 2.0 m. Paired, the ensemble wins on 50.6% of windows at +10,
   so the shift is in the marginal distribution, not a uniform loss.
5. **Errors are heavy-tailed, and the tail index is unstable.** The top 10% of windows carry
   57% of CV's +10 mean (ensemble 53%); the top 1% carry 14% (13%). The Hill estimate on the
   top 5% is about 2.3 for both, close to the finite-variance boundary, but it moves from 2.3
   to 3.3 to 3.5 as the number of tail windows changes. No window has a +10 error above 12.5 km.
6. **The mean is won where history turns sharply, not where the report's label says.**
   Windows with a past turn of 90 degrees or more are 6.2% of windows and give 41% of the +30
   mean gain. Past turns of 45 degrees or more (13.3% of windows) give 57%. The report's
   manoeuvre label uses the future track, so it partly selects on the outcome and gives
   94–109% of the gain.
7. **A past-only gate can close the median gap, but only by costing the mean.** No turn
   threshold closes the +10 median gap (best 96.5 m against CV's 96.0 m). A speed gate does
   (route to CV above 5 kn: median 95.3 m), but it routes 83% of windows to CV, and the mean
   rises from 306.2 m to 340.7 m. The report's "does not close the gap" holds for its turn
   gate only.
8. **The report's intervals are the right width.** A window-level bootstrap gives intervals
   6 to 19 times narrower than the vessel-cluster ones (the +10 mean difference is 3.7 m wide
   against 43.6 m). The design effect at +10 is 59. Voyage clustering gives 12.1 m, which is
   too narrow because dependence persists across voyages of one vessel. The repo's bootstrap
   matches an explicit resampling loop exactly.
9. **Sanity checks pass, with one small exception.** Horizon ordering holds in 998 of 1,000
   subgroup checks. The 2 failures are in the 6 jump-flagged windows of one tug. Every
   baseline beats stay still at every horizon in the overall set. Test and train,
   calibration and validation share no vessel. No window has a +10 error above 20 km
   (maximum 12.5 km).

## 2. Error distribution

Table T1. Error quantiles in metres over the 157,924 windows.

| model | horizon | mean | p1 | p10 | p25 | p50 | p75 | p90 | p95 | p99 | p99.9 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cv | 10 | 346.5 | 2.0 | 22.8 | 44.5 | 96.0 | 304.9 | 969.9 | 1,612.5 | 3,241.7 | 6,951.3 |
| cv | 20 | 1,047.8 | 2.7 | 66.8 | 137.4 | 335.0 | 1,192.4 | 3,031.9 | 4,411.9 | 8,274.4 | 15,439.3 |
| cv | 30 | 1,962.6 | 3.2 | 131.2 | 277.4 | 738.7 | 2,503.6 | 5,399.8 | 7,632.0 | 13,534.6 | 24,142.9 |
| ensemble | 10 | 306.2 | 7.4 | 27.2 | 50.1 | 104.7 | 294.5 | 805.8 | 1,326.1 | 2,735.7 | 5,416.0 |
| ensemble | 20 | 900.3 | 18.7 | 83.6 | 155.9 | 342.1 | 1,034.3 | 2,520.8 | 3,649.7 | 6,443.9 | 11,404.6 |
| ensemble | 30 | 1,648.5 | 29.1 | 156.6 | 303.1 | 707.4 | 2,117.7 | 4,547.1 | 6,185.3 | 10,219.1 | 17,228.2 |
| gru_mdn | 10 | 312.4 | 7.6 | 27.8 | 51.1 | 106.8 | 297.5 | 824.1 | 1,351.0 | 2,805.5 | 5,554.2 |
| gru_mdn | 20 | 917.7 | 19.1 | 84.1 | 157.6 | 343.8 | 1,041.6 | 2,576.1 | 3,738.5 | 6,657.7 | 11,825.1 |
| gru_mdn | 30 | 1,679.8 | 29.5 | 157.8 | 303.9 | 712.5 | 2,140.6 | 4,602.1 | 6,356.4 | 10,586.7 | 17,511.5 |

Stay still is far worse: mean 2,899 m, median 3,138 m at +10 (npz key `stay_still`).

Table T1b. Tail shares and tail index. "Top x%" is the share of the mean carried by the
largest x% of windows. The Hill estimate is 1 / mean(log(x_i / x_k)) over the top k windows,
with k = 1,000 and k = 7,900 (5%).

| model | horizon | top 1% share of mean | top 5% | top 10% | Hill, k=1,000 | Hill, k=7,900 |
|---|---|---|---|---|---|---|
| cv | 10 | 13.8% | 39.0% | 57.1% | 3.26 | 2.28 |
| cv | 20 | 10.7% | 32.3% | 49.6% | 4.23 | 2.72 |
| cv | 30 | 9.1% | 28.9% | 45.1% | 4.27 | 2.87 |
| ensemble | 10 | 12.7% | 36.3% | 53.1% | 3.47 | 2.27 |
| ensemble | 20 | 9.5% | 30.1% | 46.9% | 4.36 | 2.89 |
| ensemble | 30 | 8.0% | 26.5% | 42.4% | 4.74 | 3.25 |

Reading. The two models differ mainly in the lower tail. At +10 the ensemble's 1st
percentile is 7.4 m against CV's 2.0 m, and its 25th percentile is 50.1 m against 44.5 m.
Above the median it is lower: its 75th percentile is 294.5 m against 304.9 m. The
Hill estimate is not stable across k, so it does not support a clean power law. Its value
near 2.3 means the variance is borderline. Bootstrap intervals for the Hill estimate were
not computed.

Figure 1 shows the ECDF per horizon. Figure: `reports/figures/eda/04/f1_error_ecdf.png`.

![Error ECDF per horizon](../../reports/figures/eda/04/f1_error_ecdf.png)

## 3. Paired differences: where the ensemble wins and loses

Overall (T2). Ensemble minus CV, paired by window. Intervals are vessel-cluster 95%. The
crossover is the quantile level q where the two quantile functions are equal.

| horizon | mean diff (m) [CI] | median diff (m) [CI] | share of windows ensemble better | quantile crossover q |
|---|---|---|---|---|
| +10 | −40.3 [−64.6, −21.0] | +8.7 [6.0, 12.5] | 50.6% | 0.715 |
| +20 | −147.5 [−244.8, −70.7] | +7.1 [−4.6, 20.9] | 52.0% | 0.539 |
| +30 | −314.1 [−504.4, −153.9] | −31.3 [−69.2, +1.4] | 54.7% | 0.434 |

Paired differences at +10 have quantiles (1, 5, 10, 25, 40, 50, 60, 75, 90, 95, 99%):
−1,579, −424, −156, −27, −8, −0.4, +6, +20, +72, +165, +762 m. The ensemble's large wins
are in the tail, and its small losses are in the bulk. Figure 2 shows the quantile
difference against quantile level. Figure: `reports/figures/eda/04/f2_quantile_difference.png`.

![Quantile difference](../../reports/figures/eda/04/f2_quantile_difference.png)

Segments (T3, condensed). Share of windows where the ensemble is better, median difference
at +10 with its CI, mean difference at +30, and the share of the +30 mean gain. Shares sum
to 100% within each split, except for the outcome-based labels.

| segment | group | n | ensemble better, +10 | median diff +10 [CI] | mean diff +30 | share of +30 gain |
|---|---|---|---|---|---|---|
| past turn (9 min) | <5 deg | 76,811 | 50.1% | +4.3 [2.7, 6.1] | −41.7 | 6.5% |
| past turn | 5–20 deg | 38,345 | 49.2% | +12.1 [8.4, 16.5] | −214.8 | 16.6% |
| past turn | 20–45 deg | 21,784 | 51.5% | +11.4 [5.3, 19.4] | −450.5 | 19.8% |
| past turn | 45–90 deg | 11,184 | 52.3% | +6.5 [−9.0, 19.1] | −713.6 | 16.1% |
| past turn | ≥90 deg | 9,800 | 55.9% | −37.5 [−165.0, 40.6] | −2,078.4 | 41.1% |
| SOG (kn) | 1–2 | 8,502 | 48.2% | −9.3 [−39.0, 13.3] | −90.1 | 1.5% |
| SOG (kn) | 2–5 | 18,234 | 48.8% | +1.0 [−10.1, 7.7] | −210.0 | 7.7% |
| SOG (kn) | 5–10 | 46,407 | 52.9% | +11.2 [4.6, 21.9] | −291.0 | 27.2% |
| SOG (kn) | 10–15 | 71,147 | 50.5% | +9.5 [7.5, 11.4] | −241.4 | 34.6% |
| SOG (kn) | 15–25 | 13,519 | 47.7% | +30.0 [18.7, 68.7] | −1,016.8 | 27.7% |
| future label (outcome) | straight | 104,548 | 47.1% | +8.0 [6.3, 10.2] | +41.8 | −8.8% |
| future label (outcome) | manoeuvring | 53,376 | 57.6% | −18.9 [−38.8, −1.4] | −1,011.2 | 108.8% |
| density (5 km) | low | 116,702 | 48.7% | +9.1 [6.7, 12.0] | −97.8 | 23.0% |
| density (5 km) | medium | 29,742 | 53.5% | +3.5 [−2.6, 10.0] | −706.5 | 42.4% |
| density (5 km) | high | 11,480 | 62.1% | −80.4 [−162.2, −18.8] | −1,496.3 | 34.6% |
| ship group | cargo (199 vessels) | 65,470 | 51.3% | +5.8 [4.3, 7.4] | −86.0 | 11.4% |
| ship group | tanker (94 vessels) | 30,500 | 53.4% | +4.2 [0.1, 7.4] | −189.3 | 11.6% |
| ship group | tug_service (27 vessels) | 12,407 | 46.9% | +66.1 [−2.3, 125.4] | −1,637.6 | 41.0% |
| ship group | passenger (20 vessels) | 13,841 | 52.0% | +52.8 [−155.7, 210.5] | −748.8 | 20.9% |

Definitions. "Past turn" is the absolute change in course between the first and the last
9 minutes of the 30-minute history, computed from positions. It uses only the history. The
SOG bins use the anchor SOG, which is known at prediction time. The "outcome" label uses
the true future course change above 20 degrees. It is an analysis label, not a model input.

Counterfactual medians (T7 and `counterfactual_routes.csv`). Replacing the ensemble with
CV on a subset of windows, at +10, against the ensemble median of 104.7 m and CV's 96.0 m:

| CV used on | share routed | median (m) | fraction of the median gap closed | mean (m) |
|---|---|---|---|---|
| outcome-straight windows (oracle label) | 66% | 97.9 | 78% | 308.8 |
| past turn below 5 deg | 49% | 102.3 | 27% | 310.0 |
| past turn below 20 deg | 73% | 99.2 | 62% | 318.1 |
| past turn 45 deg or more | 13% | 103.5 | 14% | 326.5 |
| SOG below 5 kn | 17% | 105.7 | −11% | 312.0 |
| SOG above 5 kn (speed gate) | 83% | 95.3 | more than 100% | 340.7 |

The fraction closed is (104.7 − median) / (104.7 − 96.0). The speed gate row is from the
turn/speed grid in `gate_grid.csv` (threshold above 5 kn).

Answers to the brief's two questions.
- Is the median loss concentrated in low-speed or straight windows? Not in low-speed
  windows. At 1–5 kn the median difference is −9.3 m and +1.0 m at +10, and neither is
  significant. The loss is at 5–25 kn, and it is largest at 15–25 kn (+30.0 m). Straight
  windows (by the outcome label) carry +8.0 m, and past-straight windows carry +4.3 m. Both
  are significant, but a straight-window switch closes at most 78% of the gap, and it needs
  the future to decide the route.
- Is the mean win concentrated in turning windows? Yes. Past turns of 45 degrees or more
  are 13.3% of windows and give 50% of the +10 gain and 57% of the +30 gain. Past turns of
  90 degrees or more are 6.2% of windows and give 41% of the +30 gain. The outcome-based
  manoeuvring label gives 94–109% of the gain. That figure is inflated, because the label
  selects windows in which CV's straight-line forecast fails.

Figure 3 shows the median difference with vessel-cluster intervals by segment, at +10 and
+30. Figure: `reports/figures/eda/04/f3_median_gap_by_segment.png`.

![Median gap by segment](../../reports/figures/eda/04/f3_median_gap_by_segment.png)

## 4. Error drivers

Binned medians use vessel-cluster intervals (`cluster_bootstrap_ci`, `stat=np.median`).

Speed. The median error grows with speed, as expected. At +30 it is 244 m (ensemble) and
516 m (CV) at 1–2 kn, and 7,031 m and 15,648 m at 25 kn or more (only 115 windows from 13
vessels). Error relative to the distance covered at the reported SOG is more informative.
The median relative error of CV is 3.7%, 6.6% and 9.9% at +10, +20 and +30 min. The
ensemble's is 4.1%, 7.1% and 9.9%. So the ensemble is a little worse in the bulk at +10 and
+20, and equal at +30. Its 90th-percentile relative error is lower: 35%, 48% and 57%,
against CV's 45%, 67% and 80%.

Past-only turn. At +30 the median difference is −417 m for past turns of 45–90 degrees
and −1,566 m for 90 degrees or more. Both intervals exclude zero. For past turns under 20
degrees, the median is slightly worse for the ensemble at +10.

Ship group and density. Tug service (27 vessels) has a +30 median difference of −714 m
[−2,539, −21]. Passenger (20 vessels) is −314 m [−2,322, +871], which is not significant.
Cargo (199 vessels) is +0.4 m [−8.5, 9.2]. High-density water (11,480 windows) has −1,634 m
[−2,525, −938] at +30. Low-density water has +24.1 m [4.2, 49.9], a small ensemble
disadvantage.

Hour of day. Hours are local (Europe/Copenhagen). At +10 the ensemble's median is worse in
23 of 24 hours, with each difference significant, ranging from +4.3 to +13.9 m. At +30 the
differences range from −125.7 to +19.5 m. Three hours are significantly better for the
ensemble, and none are significantly worse. Hour is not a major driver.

Figure 4 shows medians against speed and past turn at +30. Figure:
`reports/figures/eda/04/f4_error_by_speed_and_turn.png`.

![Error by speed and past turn](../../reports/figures/eda/04/f4_error_by_speed_and_turn.png)

## 5. Per-vessel heterogeneity

Windows per vessel: minimum 1, median 236, maximum 3,746. Per-vessel median comparisons:

- At +10 the ensemble has the lower per-vessel median for 30% of vessels. At +20 it is 44%,
  and at +30 it is 60%. The median loss is spread across most vessels, not carried by a few.
- The median of per-vessel medians is 99.0 m for the ensemble and 92.4 m for CV at +10.
- The top 1% of vessels (4) hold 12–20% of each model's total error. The top 10% (42)
  hold 45–52%.

Dropping the vessels with the largest error (ranked by each model's per-vessel mean), mean
ensemble minus CV, against 314.1 m for all windows at +30:

| horizon | dropped | ranking | ensemble − CV mean (m) |
|---|---|---|---|
| +10 | none | — | −40.3 |
| +10 | 5 worst (ensemble) | ensemble | −41.7 |
| +10 | 10 worst (ensemble) | ensemble | −33.7 |
| +30 | none | — | −314.1 |
| +30 | 5 worst (ensemble) | ensemble | −331.0 |
| +30 | 10 worst (ensemble) | ensemble | −304.7 |

Dropping the vessels that favour the ensemble most (ranked by total net gain). This is the
more demanding test, because the mean gain is what the report headlines (`drop_gain_vessels.csv`):

| horizon | dropped | ensemble − CV mean (m) | ensemble − CV median (m) |
|---|---|---|---|
| +10 | none | −40.3 | +8.7 |
| +10 | top 5 gain | −20.5 | +8.6 |
| +10 | top 10 gain | −15.9 | +8.3 |
| +20 | none | −147.5 | +7.1 |
| +20 | top 5 gain | −71.8 | +10.8 |
| +20 | top 10 gain | −56.7 | +10.4 |
| +30 | none | −314.1 | −31.3 |
| +30 | top 5 gain | −156.8 | −14.5 |
| +30 | top 10 gain | −118.7 | −7.7 |

The ranking does not flip at any horizon. The mean gain roughly halves at +30, and the
median results are stable. Removing the 5 vessels that favour CV most makes the ensemble's
mean advantage larger (−357.0 m at +30).

Concentration. The top 5 vessels by net gain hold 52–54% of the net mean gain at each
horizon, and the top 10 hold 64–66%. The tug group alone (27 vessels, 7.9% of windows) holds
41% of the +30 gain.

## 6. Statistical honesty: window versus vessel intervals

Code. The report's intervals resample vessels, not windows.

- `src/aistraj/eval/bootstrap.py:19-79` (`cluster_bootstrap_ci`). It draws vessels with
  replacement and keeps all windows of each drawn vessel. The mean path (lines 53–65) uses
  per-vessel sums and counts. The general statistic path (lines 66–75) loops over resamples.
- `src/aistraj/eval/bootstrap.py:82-100` (`paired_difference_ci`) and
  `src/aistraj/eval/bootstrap.py:103-157` (`paired_median_difference_ci`). The second draws
  vessels at line 140 and builds the per-resample weights at line 143.
- `src/aistraj/eval/run.py:691-720` (`bootstrap_rows`) passes `mmsi` as the cluster label:
  the mean at line 709, the median at lines 710–712, and the paired difference at lines
  716–718. The coverage bootstrap at `src/aistraj/eval/run.py:622` also clusters by `mmsi`.
  No call site resamples windows.

Verification. `s43_verify_bootstrap.py` reimplements the paired median and mean bootstrap as
an explicit loop over the same vessel draws. It matches the repo's helper exactly: the
per-resample difference has maximum absolute error 0.0 over 300 resamples. The +10 median
difference interval is [6.0, 12.5] at 1,000 resamples, which matches the report.

Table T6. Intervals by resampling unit. Window = iid resampling of windows. Vessel = the
report's method. Voyage = clusters of the 2,269 voyages (sensitivity only). Width ratio is
vessel width over window width. Design effect and effective n use the intra-vessel
correlation of the paired difference.

| horizon | statistic | estimate | window CI | vessel CI | voyage CI | width ratio | design effect | effective n |
|---|---|---|---|---|---|---|---|---|
| +10 | mean diff | −40.3 | [−42.0, −38.4] | [−64.6, −21.0] | [−46.5, −34.3] | 12.0× | 59.4 | 2,661 |
| +10 | median diff | +8.7 | [8.1, 9.3] | [6.0, 12.5] | [7.5, 10.0] | 5.8× | 59.4 | 2,661 |
| +20 | mean diff | −147.5 | [−152.5, −142.2] | [−244.8, −70.7] | [−169.6, −125.6] | 16.9× | 86.3 | 1,831 |
| +20 | median diff | +7.1 | [4.9, 9.2] | [−4.6, 20.9] | [2.0, 11.7] | 6.0× | 86.3 | 1,831 |
| +30 | mean diff | −314.1 | [−323.1, −304.7] | [−504.4, −153.9] | [−359.1, −270.0] | 19.0× | 107.9 | 1,463 |
| +30 | median diff | −31.3 | [−36.1, −26.8] | [−69.2, +1.4] | [−44.9, −18.9] | 7.6× | 107.9 | 1,463 |

The intra-vessel correlation of the paired difference is 0.15, 0.23 and 0.28 at the three
horizons. Windows within a vessel are strongly dependent, and 157,924 windows carry about
1,500 to 2,700 independent windows' worth of information.

Reading. The report's intervals are not too narrow. They are the vessel-cluster intervals,
and the window-level versions would be 6 to 19 times too narrow. The voyage intervals are
narrower than the vessel ones, so clustering on voyages would be too optimistic. Two caveats
apply. The +20 and +30 median intervals include zero. The mean intervals rest on 417 vessels,
and the 27 tug vessels carry much of the signal (Section 5).

Figure 5 shows the three intervals side by side. Figure:
`reports/figures/eda/04/f5_ci_by_resampling_unit.png`.

![Intervals by resampling unit](../../reports/figures/eda/04/f5_ci_by_resampling_unit.png)

## 7. Sanity checks

Horizon ordering (CLAUDE.md h). 1,000 checks: 10 models, 2 statistics (mean and median),
and 50 subgroups. The subgroups are overall, speed band, past turn, ship group, density,
outcome label, local hour (24 values), and flagged or clean. Error increases with horizon in
998 checks. The 2 failures are both in the flagged subgroup, which has n = 6:

- CV mean: +10 1,681 m, +20 1,419 m, +30 2,380 m.
- Kalman median: +10 2,414 m, +20 2,324 m, +30 3,551 m.

All 6 flagged windows belong to one tug (MMSI 219184000), with anchors on 2024-03-18 from
12:15 to 12:40 UTC. Their history steps imply speeds of 27 to 40 kn. Three of the six reach
exactly 40.0 kn, which is the implied-speed cap of the `flag_jump` rule. Their reported SOG
differs from the track-implied speed by a median of 0.1 to 4.3 kn, against 0.07 kn over all
windows. The non-monotone result
is sample-size noise on a glitch. It is not a property of the models. Removing the flagged
windows changes the CV and ensemble mean and median by at most 0.5 m (`summary_unflagged.csv`,
rechecked here).

Baselines beat stay still (CLAUDE.md h). All 9 non-stay models (CV, CTRV, Kalman, the five
deep models, and the ensemble) have a lower mean and a lower median than stay still at all
three horizons, in the overall set. The stay-still median is 3,138 m at +10, and CV's is 96 m.

Leakage. No vessel appears in both test and train (1,808 vessels), calibration (237) or
validation-ES. The vessel split is the only guard against leakage that the npz allows, and
it holds. The stay-still errors recomputed from `test.npz` match the stored values to 0.05 m,
so the row alignment is correct. The density join is row-aligned on `mmsi` and `t0`.

Outliers. No window has a +10 error above 20 km. The maxima at +10 are 12,471 m for CV,
10,705 m for the ensemble and 12,010 m for stay still. Nine CV windows exceed 10 km at +10,
and all nine are tug-service windows from 4 vessels. The 10 largest CV errors at +10 are all
tug windows as well. Their history turns range from 2 to 177 degrees and their future turns
from 6 to 176 degrees. Their reported SOG matches the track: the median gap between reported
and track-implied speed over the history is under 1 kn in 9 of these 10 windows (the tenth
is 5.2 kn), against 0.07 kn over all windows. These are genuine sharp manoeuvres, not data
errors. The largest one is window index 22183 (MMSI 211121190, 2024-03-05 13:43 UTC): CV is
off by 12,471 m at +10, and the ensemble by 6,657 m.

"Too good" check. The ensemble's gain at +30 is 16% of CV's mean (314 m of 1,963 m). The gain
is concentrated in tugs and high-density windows (Sections 3 and 5). I found no leakage
signature. The splits are vessel-disjoint, the density join is row-aligned, and the stay-still
recomputation matches the stored errors. Time overlap across splits is excluded by the vessel
split, but I did not check it independently.

## 8. Claims checked

Each claim comes from `reports/report.md` or `reports/RESULTS.md`, and I checked it against
the npz and the repo CSVs (`s30_claims.py` and `s21_paired.py`). Verdicts are PASS, PASS
WITH NOTE, or FAIL.

| claim (report) | our number | verdict |
|---|---|---|
| Ensemble mean 306 / 900 / 1,648 m; CV 347 / 1,048 / 1,963 m | 306.2 / 900.3 / 1,648.5; 346.5 / 1,047.8 / 1,962.6 | PASS |
| Every deep model's mean below CV at every horizon, with vessel intervals excluding zero | all 6 deep models below CV at all 3 horizons; all 18 intervals (`bootstrap.csv`) exclude zero | PASS |
| CV has the lower median on straight segments; ensemble gap 8, 25, 42 m | +8.0, +24.6, +41.6 m (CIs exclude zero) | PASS |
| A past-only gate that routes straight tracks to CV does not close the gap | true for the turn gates (best median 96.5 m against CV 96.0 m at +10). A speed gate closes it (95.3 m) at a mean cost (340.7 m). | PASS WITH NOTE: scope to turn gates |
| Ensemble beats CV on 51%, 52%, 55% of windows | 50.9%, 52.2%, 54.9% (`skill.csv`) | PASS |
| Median skill 0.4%, 0.9%, 1.8% | 0.44%, 0.94%, 1.76% (`skill.csv`) | PASS |
| Straight-window skill −1.9%, −3.8%, −3.2% | −1.91%, −3.77%, −3.17% (`skill.csv`) | PASS |
| High density: ensemble mean 2,379 m against CV 3,875 m at +30; better on 76% of windows | means 2,378.8 and 3,875.1; 75.6% in `skill.csv` (which drops 291 windows whose CV error is below 1 m). 73.7% over all windows. | PASS WITH NOTE: definition |
| Manoeuvring at +30: ensemble better on 74% of windows; mean 3,035 against 4,046 m; median 2,315 against 3,103 m | 73.8% (`skill.csv`; 73.1% over all windows); 3,034.6 and 4,045.8; 2,315.0 and 3,103.1 | PASS WITH NOTE: definition |
| Straight at +10: ensemble 187 m against CV 191 m; worse at +20 (533 against 523) and +30 (941 against 899) | 187.0 / 190.9; 533.1 / 522.9; 940.8 / 899.0 | PASS |
| Ensemble mean gain comes from a small number of large-CV-error windows, mostly manoeuvring | top 5% of CV-error windows hold 75–102% of the net gain. Manoeuvring (outcome) holds 94–109%. Past turn of 45 degrees or more holds 57% at +30. | PASS WITH NOTE: selection is on the outcome; gain also concentrated in 5 vessels (53%) |
| Ensemble 95th percentile 6,185 m and 99th 10,219 m at +30; CV 7,632 m and 13,535 m | identical (`summary_robust.csv` and npz) | PASS |
| Removing flagged windows changes CV and ensemble mean and median by under 1 m | at most 0.5 m | PASS |
| At +10 CV 96 m, deep models 102–109 m; +20 CV 335 m, deep 342–350 m; +30 CV 739 m, deep 707–733 m | +10: 101.7–108.8; +20: 342.2–349.8; +30: 707.8–733.1 | PASS |
| Ensemble mean at +10 is 41 m below CV; median 9 m above (105 against 96) | mean −40.3 m (report says 41; off by 0.7 m); median +8.7 m | PASS WITH NOTE: rounding |
| +30: mean falls 314 m, median falls 31 m | −314.1 m; −31.3 m | PASS (median CI includes zero, not stated) |
| At +20 the median difference is about +7 m | +7.1 m, CI [−4.6, 20.9] | PASS WITH NOTE: CI includes zero, not stated |
| Hybrid paired median difference +8.7 m [+6.0, +12.5] at +10 | ensemble-CV median +8.7 [6.0, 12.5] | PASS |
| Baselines beat stay still | all 9 non-stay models, every horizon, mean and median | PASS |
| Kalman and CTRV are worse than CV at every horizon | CTRV 446 / 1,416 / 2,631 m; Kalman 369 / 1,084 / 2,009 m; CV 347 / 1,048 / 1,963 m | PASS |

Not checked here. Conformal coverage (89.5–90.8%), the Huber loss claim (lowest error among
the losses tested), the ablations, and the hybrid gate beyond the median test. Their outputs
are not in `runs/eval_vessel_v5`.

## 9. Implications for modelling

- The median gap is a bulk effect. The ensemble is worse than CV over the lower 71% of its
  error distribution at +10 (quantile below 0.715), and its bulk error is about 10% larger in
  relative terms (median relative error 4.1% against 3.7%). It is concentrated at 5–25 kn, where constant-velocity
  extrapolation is already good. This points at the objective, not the capacity. Two
  hypotheses follow, neither tested here. (a) The Huber loss with delta 500 m is quadratic
  across most of the bulk, so it fits a mean of the bulk. An L1-like loss or a smaller delta
  would target the median there. (b) A head that predicts a correction to CV, initialised at
  zero, would keep the bulk at CV's quality and let the network spend capacity on turns.
- A learned gate or mixture on speed might close the median gap. The in-sample speed gate
  closes it, but its mean cost is large (+34 m at +10). Any gate has to be chosen on the
  calibration or validation split and scored on test. Choosing it on test is optimistic.
- The mean headline rests on few vessels. The top 5 vessels carry about half the gain, and
  the 27 tug vessels carry 41% of the +30 gain. Generalisation claims about the mean should
  come with a vessel-level interval over a larger or stratified set of vessels, and the
  report's +20 and +30 median claims should state that their intervals include zero.
- Heavy tails make the mean fragile. Report trimmed or robust summaries next to the mean
  (`summary_robust.csv` already has the trimmed mean). The tail index is not stable enough to
  quote.
- The manoeuvre breakdown in the report uses the future track, so it selects on the outcome.
  Report it beside a past-only split (past turn of 45 degrees or more), or label it as
  outcome-based.

## 10. Open questions

1. Does the median gap close with a bulk-targeting loss, while the mean stays where it is?
   This needs a delta or L1-bulk ablation, reporting both statistics.
2. Is the speed gate's median gain out of sample? It was scanned on test, so it is an upper
   bound. It needs selection on the calibration or validation split and a test score.
3. Why do tug and passenger vessels carry the mean gain? A per-vessel breakdown by turn and
   speed would show whether the ensemble models their low-speed manoeuvres better.
4. The Hill tail index has no interval. A per-vessel bootstrap of the tail index would show
   whether the estimate is stable enough to quote.
5. The six flagged windows are one tug's glitch. Does the same glitch appear in training
   data, and does it hurt the models there?
6. Are the 41% and 53% gain shares stable across other months? This is one month of data.

## Appendix A. Scripts and commands

All scripts are in `/tmp/claude-0/s/214614274004/scratchpad/eda4/` (scratch, not committed).
Each was run from the worktree with `OMP_NUM_THREADS=1 uv run python <script>`, and no
script changes any file in the repo. Peak resident memory of the heaviest script
(`s25_bootstrap.py`) was 277 MB, measured with `resource.getrusage`. The largest array read is
the 113 MB `X_seq` block.

- `common.py`: loads the joined table, sets the horizon index, and defines the bins.
- `s01_check.py`: npz keys; overall means and medians for every model (acceptance check).
- `s02_align.py`: `mmsi` alignment; recomputed stay-still errors against the stored ones.
- `s03_meta.py`: `t0` units; voyage and density schema.
- `s04_density_align.py`: density row alignment on `mmsi` and `t0`.
- `s10_build.py`: builds `joined.npz`. Past-only features (history turn from positions and
  from COG), future-based manoeuvre angle (analysis only), local hour, density.
- `s20_distribution.py`: quantiles, tail shares, Hill estimates, windows above 10 and 20 km.
- `s21_paired.py`: paired differences, crossovers, vessel-cluster intervals, segment table.
- `s22_gate.py`: single-feature routing to CV (in-sample grid).
- `s23_drivers.py`: binned medians with vessel-cluster intervals; relative error.
- `s24_vessels.py`: per-vessel statistics; dropping worst-error vessels.
- `s25_bootstrap.py`: window, vessel and voyage intervals; design effect.
- `s26_sanity.py`: horizon ordering across subgroups; baselines; vessel overlap.
- `s27_outliers.py`: flagged windows; top errors; implied speeds.
- `s30_claims.py`: report claims against the npz and the repo CSVs.
- `s40_figures.py`: figures F1–F6 (written to `reports/figures/eda/04/`).
- `s41_tables.py`: markdown tables from the CSVs.
- `s42_counterfactual.py`: routing counterfactuals.
- `s43_verify_bootstrap.py`: independent check of the repo bootstrap.
- `s44_gain_vessels.py`, `s45_drop_gain.py`: concentration of the gain across vessels.

## Appendix B. Acceptance output

`s01_check.py` printed (metres):

- CV mean 346.5, 1,047.8, 1,962.6; median 96.0, 335.0, 738.7.
- Ensemble mean 306.2, 900.3, 1,648.5; median 104.7, 342.1, 707.4.

The brief gives the same figures to one decimal place. The largest difference is 0.05 m,
which is within the 0.5 m tolerance.

## Appendix C. Figures

Six PNG files in `reports/figures/eda/04/`, each under 120 KB (limit 300 KB):

- `f1_error_ecdf.png`: error ECDF, log scale, per horizon.
- `f2_quantile_difference.png`: ensemble minus CV quantile difference, symlog axis.
- `f3_median_gap_by_segment.png`: median difference with vessel-cluster intervals.
- `f4_error_by_speed_and_turn.png`: median error at +30 by speed and past turn.
- `f5_ci_by_resampling_unit.png`: intervals by window, vessel and voyage.
- `f6_gate_tradeoff.png`: mean against median for single-feature routing to CV.

Colours follow the Okabe-Ito palette. Each axis is labelled with its unit.
