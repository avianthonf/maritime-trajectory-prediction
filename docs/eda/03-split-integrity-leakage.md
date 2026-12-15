# EDA 03: split integrity and leakage (build 773ce47f2150)

Scope: the vessel-only split of build `773ce47f2150` (ADR 0026), its evaluation `runs/eval_vessel_v5`,
and the preprocessing that feeds it. The question is whether the claim "no vessel appears in more than
one of train, val_es, calib and test" holds, and whether the test results look too good because of
leakage. Every number below comes from a script listed in the appendix. Figures are in
`reports/figures/eda/03/`.

## 1. TL;DR verdict

**Partial.** The MMSI-level claim holds exactly. Other leakage paths exist, and two of them are
measurable.

- **MMSI overlap: none.** All six pairs of splits share 0 MMSIs (train 1,808 vessels, val_es 106,
  calib 237, test 417). Split-level voyage IDs and (MMSI, t0) keys also share 0 values.
- **Physical-vessel identity leak: yes, small.** Two physical vessels (IMO 9265756 and IMO 9376024)
  each carry two MMSIs, one in test and one in calib or train. Their static fields match exactly
  (length, width, ship type). They never report in the same minute. 371 of 157,924 test windows
  (0.23%) belong to these vessels. `check_no_leakage` cannot see this, because it only checks MMSIs.
- **Route-level near-duplicates: yes, large.** 68% of a 20,000-window test sample has a train window
  within 1 km with a 30-minute track within 300 m RMS (44% also within 60 minutes of time of day).
  Those windows are much easier for every model. The deep-model advantage over CV is only about 5
  points larger on them (GRU/CV mean error ratio 0.840 vs 0.889), so most of the easiness is route
  geometry, not memorisation.
- **Simultaneous encounters: no excess.** 10.8% of test anchors have a train vessel within 1 km
  at the same time (±30 s). Controls at +3 h and +24 h give 9.9% and 10.3%. The excess is about 0.5
  points, which is traffic density, not leakage.
- **Non-causal anchor: yes, small but systematic.** The resampler interpolates across the next raw
  fix. 88.5% of test anchors use a later fix, with median weight 0.44 and median shift 16 m (p90 47
  m). A causal CV baseline is worse by about 11 m at the median at 10 min (95 to 106 m).
- **Preprocessing fits, test-set selection, and conformal calibration: clean.** Normalisation,
  Kalman, conformal, Mondrian, the hybrid gate and early stopping all use only their allowed splits.
  The only test-outcome use is ACI, which is labelled as a different protocol.
- **Process: the split was changed after test numbers existed.** The main test tables of the
  `vessel_date` build were generated on 2026-12-13, and the vessel-only split was added on
  2026-12-14. The ADR gives a data-volume reason, which is defensible, but the change should be
  disclosed as made after test results were seen.

Overall: the reported test numbers are not inflated by a wrong split. They are somewhat optimistic
because of the anchor leak and because test vessels share routes and days with training. The
numbers are still usable with those caveats.

## 2. Tests

### 2.1 MMSI overlap and identity (test 1)

Method. Read the `mmsi` array of each split and intersect the sets. For identity, read `imo` and
`name` from the 28 daily cleaned parquet files (`pairs_imo.parquet`, `pairs_name.parquet`). Placeholder
values (`Unknown`, `0`, `none`, `nan`, `null`) were excluded after a first run counted `Unknown` as an
IMO (that first run is discarded). Cross-split candidates were checked with (a) co-location of
simultaneous raw fixes within 100 m and (b) length, width and ship type from the daily files. Window
counts come from the split npz files.

Result.

| Split | Windows | Vessels (MMSI) |
|---|---:|---:|
| train | 800,052 | 1,808 |
| val_es | 47,085 | 106 |
| calib | 108,553 | 237 |
| test | 157,924 | 417 |

Pairwise MMSI overlap: 0 for all six pairs.

IMO-based identity (2,214 distinct IMOs over 2,219 MMSIs that report one):

- IMO 9265756: MMSI 538010082 in calib (55 windows) and MMSI 314843000 in test (178 windows).
  Both 249 m x 44 m, tanker. No common minute in the raw fixes (0 of 540 and 1,000 occupied minutes).
- IMO 9376024: MMSI 511101364 in train (142 windows) and MMSI 255805937 in test (193 windows).
  Both 134 m x 23 m, cargo. No common minute in the raw fixes.
- Test windows affected: 371 of 157,924 (0.23%). Occupied minutes of each pair never overlap
  (0 minutes), so there is no direct trajectory overlap, but the static inputs (length, width, ship
  group) are the same, so a model can recognise the vessel.

Name-only candidates (20 names with MMSIs in more than one split) were checked against dimensions.
Only the two IMO-linked names above match on dimensions. The other 18 have different dimensions and
are coincidences.

Two MMSIs map to two IMOs each: 218850000 (test, 185 windows) and 259075000 (train, 118 windows). Their
simultaneous raw fixes sit at identical positions (median spread 0 m, no same-second pair more than
1 km apart), so these are duplicate reports from one transmitter with a static-data mismatch. This is
not evidence of two physical vessels on one MMSI.

Limits. The IMO check covers only vessels that report an IMO in March 2024. Vessels without an IMO
are not checked.

Severity: **medium**. The vessel-level claim ("no vessel appears in both") is false for two physical
vessels. The affected share is 0.23% of test windows, so the headline effect is probably small. The
gap is in the split code, which cannot see it.

### 2.2 Route-level near-duplicates (test 2)

Method. Features per window (`t2_route_dups.py`): the anchor in ENU metres about a fixed origin, plus the
30-minute history at six points (steps 0, 6, 12, 18, 24, 29) as ENU offsets from the anchor, in
absolute orientation. All 800,052 train windows are in a KD-tree (14 dimensions). A 20,000-window
random test sample (seed 0) is queried. A train window is a near-duplicate when its anchor is within
1,000 m and the RMS of the six offsets is within T (150, 300, 600 m). A second version also requires
a time of day within 60 minutes (circular). The brief suggested a grid-cell approach; I used a radius
query instead, which avoids cell-boundary effects. The full test set was not run (sample = 12.7%).
Per-window errors come from `runs/eval_vessel_v5/per_window_errors.npz`. Its rows match `test.npz`
row for row (length 157,924 and identical `mmsi` array, checked in the script).

Result (sample n = 20,000).

| Threshold | Near-duplicate, any time | Near-duplicate, same time of day |
|---|---:|---:|
| T = 150 m | 46.4% | 20.6% |
| T = 300 m | 67.6% | 44.2% |
| T = 600 m | 82.6% | 63.2% |

Errors at 30 minutes, dup vs non-dup (T = 300 m, any time), from `t2b_groups.py`:

| Group | n | CV median / mean (m) | GRU median / mean (m) | GRU/CV mean ratio |
|---|---:|---|---|---:|
| near-duplicate | 13,512 | 629 / 1,654 | 620 / 1,389 | 0.840 |
| no near-duplicate | 6,488 | 1,083 / 2,619 | 1,114 / 2,328 | 0.889 |

Duplicate windows also move faster (stay-still mean error 8,959 m vs 7,362 m), which fits a
straight-track, liner-type route. The CV baseline does not use training data, so its advantage on
these windows is route geometry. The deep models' relative advantage is larger by about 5 points,
which is the upper bound for a memorisation effect here, and that gap is confounded by track type.

Severity: **medium**. The test set is not route-disjoint, and generalisation to new routes is not
measured. The effect on the deep-versus-CV comparison is small.

### 2.3 Temporal encounters (test 3)

Method (`t3_encounters.py`). For each test anchor (t0, lat0, lon0), fixes of train, val_es and calib
vessels with timestamps in [t0-30 s, t0+30 s) are queried with a KD-tree on the unit sphere. The
chord threshold for 1 km is 2 sin(1000 / 2R). Two controls query the same anchor positions at t0+180
min and t0+1440 min. An earlier run used the metre formula on unit-sphere chords and reported that
every anchor had about 3,200 vessels within 1 km. That bug is fixed, and the unit-sphere conversion
was checked (1,000 m maps to chord 1.57e-4 and back to 1,000.0 m). Only the corrected run is reported.

Result (n = 157,924 test anchors):

| Anchor time | Train vessel within 1 km | Train vessel within 300 m | Any other split within 1 km |
|---|---:|---:|---:|
| t0 (same time) | 10.85% | 3.95% | 12.23% |
| t0 + 3 h (control) | 9.92% | 3.43% | 11.06% |
| t0 + 24 h (control) | 10.32% | 3.37% | 11.66% |

Nearest other-split vessel within 1 km at t0: train 83%, calib 12%, val_es 5%. Test vessels share
the same 28 days with training vessels (ADR 0026), so the controls are the right null for "density".

Severity: **low / none**. There is no simultaneous-encounter excess above the traffic-density
control (about 0.5 points at 1 km and 300 m). The splits do share days, which ADR 0026 acknowledges,
but this does not produce a measurable encounter leak.

### 2.4 Preprocessing and fitted quantities (test 4)

Method. Trace every fitted quantity to its code and check the call sites. Resampling and anchor
construction (`resample.py`, `windows.py`) were checked numerically (`t4_resample_future.py`,
`t4b_causal_cv.py`).

| Quantity | Fitted on | Evidence |
|---|---|---|
| Input normalisation (mean, std) | train only | `src/aistraj/train/loop.py:455-458` (`input_stats(train_ds)`) |
| Early stopping and best checkpoint | val_es | `loop.py:77-78` (`val_split: val_es`), `loop.py:443` |
| Kalman noise (q, r) | train only (20,000 of 800,052 windows) | `eval/run.py:915-919`; `runs/eval_vessel_v5/meta.json` |
| Split-conformal thresholds | calib only | `eval/run.py:941-947`, `995-996` |
| Mondrian thresholds (ship group, min 200) | calib only | `eval/run.py:1016-1018` |
| ACI (adaptive) | calib scores; test outcomes read online | `eval/conformal.py:345-364`; separate variant `_aci` |
| Hybrid gate threshold | calib only, one test run | `scripts/hybrid_gate.py` (`calibrate` on calib); `eval/hybrid.py:82` |
| Density bins | fixed (`density.py:166`), breakdown only | not a model input |
| Quality flag thresholds (40 kn, 10 kn) | fixed in config | flagged test windows are not used to refit calibration |
| Model selection | val ADE (ADR 0020) | `select_metric` default |

Non-causal anchor (the one real finding). The resampler interpolates linearly between cleaned fixes on
a one-minute grid (`resample.py:70-133`). An anchor at t0 that falls between two raw fixes therefore
uses the fix after t0. The test anchor position is checked against the interpolation (`t4_resample_future.py`):

- `lat0`/`lon0` match the linear interpolation of the bracketing fixes to 0.0 m (median and p95).
  They differ from the previous fix alone by 16 m (median). So the anchor does include the next fix.
- Share of anchors whose weight on the next fix is above zero: 88.5%. Median weight 0.44. Share above
  0.5: 40.5%.
- Metres the anchor moves toward the next fix: median 16 m, p90 47 m, p99 111 m. Share above 100 m: 1.2%.
- Next fix within 60 s of t0: 99.2% of anchors (median gap 5 s, p90 10 s).

Size of the effect (`t4b_causal_cv.py`). CV dead-reckoning from the pipeline anchor reproduces the
eval CV medians (95.4 / 335.3 / 742.1 m vs eval 96.0 / 335.0 / 738.7 m at 10 / 20 / 30 min). Replacing
the anchor with the causal previous fix and its own SOG and COG gives:

| Horizon | Pipeline anchor median (m) | Causal prev-fix median (m) | Difference (m) |
|---|---:|---:|---:|
| 10 min | 95.4 | 106.3 | +10.9 |
| 20 min | 335.3 | 343.2 | +7.9 |
| 30 min | 742.1 | 749.5 | +7.4 |

Mean errors differ by 8 to 10 m. The deep models use the same non-causal anchor and were not re-run,
so their size of optimism is not measured. The CV number is a lower bound for the short-horizon
effect in the models.

Severity: **medium**. Short-horizon errors are optimistic by about 10% in the median, and the
effect is systematic across all models. It is a construction issue, not a split issue, and it does not
change the ranking in the reported tables by itself.

### 2.5 Test-set use in selection (test 5)

Method. Grep every script and module for use of `test`, and trace the selection points.

- `scripts/evaluate.py`, `src/aistraj/eval/run.py`, `viz/report.py`: test is read for final
  reporting only. `eval/run.py:1-13` states that nothing is fitted on the test split.
- `scripts/hybrid_gate.py`: the threshold is chosen on calib by a rule that does not look at test
  (`eval/hybrid.py:82`), and the chosen gate is applied once to test. Only the chosen threshold is
  evaluated on test (ADR 0035).
- Model and checkpoint selection: validation ADE (ADR 0020). The pilot learning-rate sweep was judged on
  validation ADE (`docs/modal_costs.md`).
- No code path selects a hyperparameter, a model or a configuration using test results.

Process concern. The `vessel_date` build's main test tables were generated on 2026-12-13. The audit
that followed (`docs/handoff.md`) reported the small test set (175 vessels) and 51% discarded windows.
The vessel-only split was then added (`cced91c` 2026-12-14 01:46, `c44b09e` 02:37). ADR 0026 gives a
data-volume reason and keeps vessel disjointness, which is defensible. The change was still made after
test numbers existed, so it must be disclosed as such. There is no evidence that the change was
chosen to improve any metric.

Severity: **medium** (disclosure and process, not a code-path leak).

### 2.6 Window construction and overlap (test 6)

Method (`t6_window_overlap.py`). Voyage IDs and (MMSI, t0) keys across splits. Successor windows in
the same test voyage. Occupied minute sets (history start to future end) of the IMO-linked MMSI pairs.

Result.

- Voyage IDs shared across splits: 0 for all pairs. (MMSI, t0) shared: 0.
- Test voyages: 2,269. Median windows per voyage 55, maximum 276.
- 98.1% of test windows have another test window of the same voyage starting within 30 minutes. With
  a 30-minute history, a 30-minute horizon and a 5-minute stride, a window's target overlaps the
  history of its successors. This is inherent and stays inside the split.
- Occupied minutes of the IMO-linked MMSI pairs: 0 overlapping minutes.

Severity: **low**. Cross-split overlap of windows is zero. Within-test correlation is strong, and the
bootstrap in `eval/run.py` resamples by MMSI (vessel cluster), which is the right unit.

### 2.7 Sanity checks from the project rules (test 7)

From `runs/eval_vessel_v5/summary.csv` and `coverage.csv` (test set, 157,924 windows, 417 vessels):

- Baselines beat "stay still": ADE mean 799 m (CV) and 703 m (GRU), against 4,404 m (stay still).
  CV beats GRU on the 10-minute median (96 vs 109 m), and the deep models win on the mean.
- Error grows with the horizon for every model. CV median 96 / 335 / 739 m at 10 / 20 / 30 min. GRU
  median 109 / 346 / 718 m.
- Split-conformal coverage at nominal 90% (test): CV 0.900 / 0.894 / 0.897; GRU 0.900 / 0.903 /
  0.899; ensemble 0.897 / 0.901 / 0.898. Nominal 50%: CV 0.502 / 0.503 / 0.500; GRU 0.501 / 0.494 /
  0.492. All within 1 point.
- Mondrian (ship-group) 50% regions run about 1.5 points low (GRU 0.490 / 0.486 / 0.483), and the
  ACI variants hold nominal (0.900) by construction.

Severity: **none** for the sanity rules. The test numbers pass them.

## 3. Claims checked

| Claim (source) | Status |
|---|---|
| "No vessel appears in both train and test" (`reports/report.md:223`) | True at MMSI level. False at physical-vessel level (IMO 9265756, IMO 9376024). Section 2.1. |
| "Zero shared MMSIs for each of the six pairs" (`reports/report.md:114`, `:490`) | Verified (0 for all six pairs). |
| "leakage_check passed" (`docs/data_card.md:130`) | Verified for MMSI. `check_no_leakage` cannot detect the IMO twins (`src/aistraj/data/splits.py:169-184`). |
| "The splits share the 28 days" (`docs/data_card.md:18`, `:112`) | Verified. |
| "Results that look too good are checked for leakage first" (`reports/report.md:224`) | Partly done here. The route and encounter checks are new. The anchor leak is a real finding. |
| Deep-model 90% coverage 89.5 to 90.8% (`reports/report.md:560`) | Consistent with `coverage.csv` (split conformal). |
| "50% regions within 1.5 points of nominal for the deep models" (`reports/report.md:560`) | Consistent for split conformal (within 1 point). Mondrian is about 1.5 points low. |
| Vessel split keeps leakage out (ADR 0008, 0026) | True for the MMSI-level leak. Route and encounter overlap remain, as the ADR notes for temporal generalisation. |

## 4. Recommended fixes (ranked)

1. **Group identity-linked MMSIs as one vessel before splitting** (section 2.1). Build a
   vessel key from IMO when available, otherwise from MMSI, and hash on that key. Add a test that
   fails when one IMO maps to two splits. Expected effect: small, 0.23% of test windows.
2. **Make the anchor causal** (section 2.4). Anchor at the last raw fix at or before t0, or
   resample with a backward-only interpolation, and rebuild. Expected effect: about 10% of the
   short-horizon median, and the same bias for every model. Re-run the evaluation after the change.
3. **Report a route-disjoint test subset** (section 2.2). Hold out whole corridors, or report the
   near-duplicate and non-duplicate groups separately, so the generalisation claim covers new routes.
   Keep the deep-versus-CV ratio in the report next to the groups.
4. **Disclose the split change in the report** (section 2.5). State that the vessel-only split was
   adopted after the `vessel_date` test numbers were produced, with the data-volume reason.
5. **Add a later-month test** (ADR 0026 already plans it). The current test shares its days with
   training, so temporal generalisation is untested.
6. **Label ACI as a separate protocol in every table that shows it** (section 2.5). It already is
   in the run output; keep it out of any headline coverage claim.

## 5. Open questions

- Are there other MMSI reassignments in the full month that the IMO-based check misses, for example
  vessels without an IMO in the data? The check covers only vessels that report an IMO.
- How much of the 0.23% IMO-twin share changes the reported ADE? A re-run without those 371 windows
  would settle it. Not run here.
- The deep models were not re-run with a causal anchor. The size of their optimism is not measured.
- The route-duplicate analysis used a 20,000-window sample. The full 157,924 windows were not run.
- The eval run records `git_commit` 5c69c97, and the split build records b9456bb. Both are on the
  same day. A provenance check on the exact code behind `eval_vessel_v5` would close this.
- `viz/report.py` selects case windows for figures. The selection rule was not traced here.
- Whether the vessel-only split decision was discussed against the `vessel_date` test numbers in
  any record other than ADR 0026 and the handoff.

## Appendix: scripts and outputs

All scripts live outside the repository, in `/tmp/claude-0/s/214614274004/scratchpad/eda3/`, and were
run with `OMP_NUM_THREADS=1` on `.venv/bin/python` in this worktree. Outputs (JSON, CSV, parquet) are in
the same folder.

- `t1_mmsi_identity.py`: split MMSI overlap, IMO and name identity (corrected run: placeholders excluded). Output `t1.json`.
- `t1b_cross_identity.py`: co-location and dimension check for cross-split candidates. Output `t1b_cross_pairs.csv`.
- `t1c_identity_windows.py`: window counts for identity-linked MMSIs; raw-fix check for two-IMO MMSIs.
- `t1d_shared_mmsi.py`: spread of simultaneous raw fixes for two-IMO MMSIs (median 0 m).
- `t2_route_dups.py`: route near-duplicate sample, 20,000 windows, KD-tree; alignment check against `per_window_errors.npz`. Output `t2_summary.json`, `t2_per_window.npz`.
- `t2b_groups.py`: group errors by near-duplicate status, with and without time of day. Output `t2b_groups.csv`.
- `t3_encounters.py`: encounter test with +3 h and +24 h controls (corrected unit-sphere run). Output `t3_summary.json`, `t3_anchor_encounters.parquet`.
- `t4_resample_future.py`: anchor interpolation check and future-weight distribution. Output `t4_resample.json`, `t4_anchor_shift.parquet`.
- `t4b_causal_cv.py`: CV from the pipeline anchor vs the causal prev fix. Output `t4b.json`.
- `t6_window_overlap.py`: voyage and key overlap, successor windows, IMO-twin occupancy. Output `t6.json`.
- `make_figs.py`: renders the three figures into `reports/figures/eda/03/`.

Read-only sources: `data/processed/773ce47f2150/main/*.npz`, `meta.json`,
`data/interim/daily/2024-03-*.parquet`, `runs/eval_vessel_v5/*.csv`, `per_window_errors.npz`, `meta.json`,
`src/aistraj/data/splits.py`, `windows.py`, `pipeline.py`, `resample.py`, `src/aistraj/train/loop.py`,
`src/aistraj/eval/run.py`, `conformal.py`, `hybrid.py`, `scripts/hybrid_gate.py`, `docs/decisions/0008`,
`0020`, `0026`, `0030`, `0035`, `docs/data_card.md`, `docs/handoff.md`, `reports/report.md`.

Figures:

- `reports/figures/eda/03/fig1_encounters.png`: encounter rate against the +3 h and +24 h controls.
- `reports/figures/eda/03/fig2_route_duplicates.png`: near-duplicate shares and the GRU/CV ratio.
- `reports/figures/eda/03/fig3_resampling_anchor.png`: anchor shift distribution and causal vs pipeline CV.
