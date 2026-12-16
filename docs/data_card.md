# Data card: DMA AIS windows, main period (2024-03-01 to 2024-03-28)

- Dataset: processed AIS trajectory windows, build hash `773ce47f2150`, period `main`, from
  `configs/data_vessel.yaml` (split mode `vessel`, ADR 0026).
- Built from git commit `b9456bb582407d6e4aac70d411925a547c48c657` (`git_dirty: false`), as recorded
  in `data/processed/773ce47f2150/main/meta.json`. The `data/processed/773ce47f2150/...` and `data/interim/...` paths in this card are local build outputs (`data/` is git-ignored).
- Location: the files are git-ignored. They live in `data/processed/773ce47f2150/main/` of the main
  checkout, not in a worktree. Nothing in this card is committed as data.
- Every number below comes from `meta.json`, from the daily window logs in
  `data/interim/windows/773ce47f2150/`, from `data/raw/manifest.json`, or from a command listed in
  section 10. Numbers that no file records are labelled as such.

## 1. Summary

The dataset holds 1,113,614 fixed-length windows from 2,568 Class A vessels that were inside a box
south of Denmark (lat 55.0 to 58.0 N, lon 10.3 to 13.0 E) during the 28 days of March 2024. Each
window has 30 minutes of 1-minute history and 30 minutes of future positions. The split is by
vessel, so no vessel appears in two splits. The splits share the 28 days (ADR 0026). The data are
one month of Class A traffic in one season. They are suitable for short-horizon (10, 20 and
30 minute) research on this region, and not for other regions, other seasons or navigation use.

## 2. Source and licence

- Provider: Danish Maritime Authority (DMA), historical AIS data.
- Landing page: <https://www.dma.dk/safety-at-sea/navigational-information/ais-data>. It says the data are "continuously updated historical AIS data for free", and links to the archive at `http://aisdata.ais.dk/` (research note 01, section 1).
- Files used: one zip per day, `2024/aisdk-2024-03-DD.zip`, from the DMA S3 bucket (`data/raw/manifest.json`, key and etag per day). The zips are deleted after ingest (`configs/download.yaml`, `delete_zip_after_ingest: true`).
- Licence and terms: **Unverified: the DMA conditions-of-use text has not been read.** Checked on 2026-12-14 (fetched directly, not from search snippets):
  - `https://dma.dk/safety-at-sea/navigational-information/download-data/conditions-for-the-use-of-data` returned HTTP 404 (also 404 at `https://www.dma.dk/...` with the `www` host, via WebFetch and Firecrawl).
  - `https://dma.dk/safety-at-sea/navigational-information/download-data` returned HTTP 404. `https://admin.dma.dk/safety-at-sea/navigational-information/download-data` returned HTTP 404.
  - `https://www.dma.dk/safety-at-sea/navigational-information/ais-data/ais-data-management-policy-` returned HTTP 404. `https://admin.dma.dk/.../ais-data-management-policy-` returned HTTP 403.
  - `https://www.dma.dk/safety-at-sea/navigational-information/ais-data` returned content (HTTP 200) but no licence, attribution or terms text. It says historical AIS data are free and links to the download site only.
  - `https://web.ais.dk/aisdata/` and `https://aisdata.ais.dk/` returned HTTP 503 (WebFetch) and a connection error (Firecrawl) on 2026-12-14.
  - Search snippets (not opened) quote a DMA conditions page saying data may be used commercially and non-commercially, the source must be credited, and the data are provided as-is with no responsibility for accuracy or damage. The AIS policy snippet says access can be cut off without notice on breach. These are unverified until the primary text is opened.
  - Source credit to the Danish Maritime Authority is required (snippet, unverified). The data are supplied "as is" with no warranty (snippet, unverified). Access can be revoked (snippet, unverified). Read the primary text before any redistribution.
- Re-checked on 2026-12-16 (fetched directly): `https://www.dma.dk/safety-at-sea/navigational-information/ais-data` returned HTTP 200. It still gives no licence, attribution or terms text, and its navigation lists an "AIS data management policy" page in the same section, which this check did not open. Licence status: **unverified**. A person must read the primary terms before any redistribution.
- Redistribution: none. Raw CSVs and processed windows are not committed (`CLAUDE.md`, section c).

## 3. Region, period and vessel classes

| Item | Value | Source |
|---|---|---|
| Bounding box | lat 55.0 to 58.0 N, lon 10.3 to 13.0 E (inclusive) | `configs/data.yaml` (`clean.bbox`); ADR 0003 |
| Period | 2024-03-01 to 2024-03-28, 28 daily files, all marked `done` | `meta.json` (`days`); `data/raw/manifest.json` |
| Vessel classes | Class A only (`Type of mobile`) | `configs/data.yaml` (`keep_mobile_types`); ADR 0004 |
| MMSI | nine digits, first digit 2 to 7 | `configs/data.yaml` (`mmsi_first_digit_min/max`) |

The box extends the box used by TrAISformer (2019 data) so that the whole Øresund is
inside it (ADR 0003). The 2024 period is not the 2019 period, so the results are not
directly comparable with the published numbers.

## 4. Processing

The steps run per day, in the order of `src/aistraj/data/clean.py` (`clean_pipeline`).
The removal counts below are summed over the 28 days from `meta.json` (`clean_totals`).
They are the same as the sums of the per-day logs in `data/interim/windows/773ce47f2150/`.

| Step | Rule (config value) | Rows removed | Share of cleaning input |
|---|---|---|---|
| Ingest | Stream each day's CSV from the zip. Keep the box and Class A (`src/aistraj/data/ingest.py`). | Read 451,740,487 rows; kept 166,310,138 (36.8 % of rows read) | n/a |
| Cleaning input | Rows entering the cleaning step | 166,310,138 | 100 % |
| Mobile type | Keep Class A only | 0 (already done at ingest) | 0 % |
| MMSI | Nine digits, first digit 2 to 7 | 637,447 | 0.38 % |
| Positions | Lat and lon finite, within ±90 and ±180, not (0, 0), and inside the box | 0 | 0 % |
| Duplicates | Exact duplicate rows, then the first fix per (MMSI, timestamp) | 68,760,094 | 41.3 % |
| Kinematic values | SOG above 50 kn or equal to 102.3 set to NaN; COG 360 or more set to NaN; heading 511 or above 359 set to NaN (values, not rows) | SOG 326, heading 10, COG 0 values set to NaN | n/a |
| Implied speed | Drop a fix whose implied speed from the previous fix is above 40 kn | 439,514 | 0.26 % |
| Voyage split | New voyage after a gap above 10 min | 70,646 voyages before the duration filter | n/a |
| Short voyages | Drop voyages shorter than 60 min | 712,801 | 0.43 % |
| Output | Rows kept after cleaning | 95,760,282 | 57.6 % |

Check: 637,447 + 68,760,094 + 439,514 + 712,801 = 70,549,856, and
166,310,138 − 70,549,856 = 95,760,282 (the output count). Voyages kept: 29,114. This is a
sum of per-day counts, so a vessel that sails on two days counts twice.

Later steps:

1. **Resample** to a 1-minute grid per voyage. Positions are interpolated linearly in a
   local equirectangular frame centred on the voyage's mean position. Speed and course
   are interpolated over their valid values, with a fallback to values derived from the
   positions (`src/aistraj/data/resample.py`; ADR 0005).
2. **Window**: history of 30 minutes (30 steps) and future of 30 minutes (30 steps).
   Anchors are taken every 5 minutes inside a voyage (ADR 0006). A window is dropped when
   the median SOG over its history is below 1 kn or is NaN. The number of windows dropped this
   way is 3,103,517 over the 28 days (`n_dropped_stationary` in `meta.json`, not split by period;
   section 9). The count of 1,113,614 windows below is after this filter.
3. **Local frame**: each window is centred on its anchor and rotated so that +x points
   along the anchor's course over ground. Units are metres (`src/aistraj/data/windows.py`,
   ADR 0007).
4. **Arrays** in each split file: `X_seq` (N, 30, 6) with heading-frame x and y in km,
   SOG/10, sin and cos of course relative to the anchor, and minutes before the anchor
   divided by 30; `X_static` (N, 10) with one-hot ship group, length/100, width/100 and a
   missing-dimension flag; `Y` and `Y_cv` (N, 30, 2) with the true and constant-velocity
   future offsets in metres; `mmsi`, `t0`, `lat0`, `lon0`, `cog0`, `sog0`, `voyage_id`,
   `ship_group`, and the lat and lon of history and future.
5. **Split labels** are applied per window (section 5). Windows that fit no split are
   labelled `none` and are not written.

Windows before the split: 1,113,614 (`windows_total` in `meta.json`). In the vessel-only build every
window takes the split of its vessel, so no window is labelled `none` (ADR 0026). The four split
counts in `meta.json` sum to 1,113,614, and the per-day logs in `data/interim/windows/773ce47f2150/`
sum to the same per-split counts.

## 5. Splits

Rules (`src/aistraj/data/splits.py`, function `vessel_split`; ADR 0026 for this build):

- Mode `vessel` (`configs/data_vessel.yaml`, `split.mode: "vessel"`). A SHA-256 hash of the MMSI,
  salted with `aistraj` in its own namespace, puts each vessel in one of four splits by cumulative
  vessel shares: `train` 70 %, `val_es` 5 %, `calib` 10 % and `test` 15 %. Every window takes the
  split of its vessel. No window is labelled `none`.
- The date blocks of the earlier mode (`vessel_date`, ADR 0008: train 1 to 18 March, validation
  19 to 22 March, test 23 to 28 March) are not applied in this build. Every split spans 1 to 28
  March, so the splits share days. The earlier mode stays available in `configs/data.yaml`.

| Split | Vessels | Windows | Share of windows | Share of vessels | First t0 (UTC) | Last t0 (UTC) |
|---|---|---|---|---|---|---|
| train | 1,808 | 800,052 | 71.8 % | 70.4 % | 2024-03-01 00:29 | 2024-03-28 23:29 |
| val_es | 106 | 47,085 | 4.2 % | 4.1 % | 2024-03-01 00:29 | 2024-03-28 23:29 |
| calib | 237 | 108,553 | 9.7 % | 9.2 % | 2024-03-01 00:29 | 2024-03-28 23:29 |
| test | 417 | 157,924 | 14.2 % | 16.2 % | 2024-03-01 00:29 | 2024-03-28 23:29 |
| **Total** | **2,568** | **1,113,614** | 100 % | 100 % | | |

The vessel shares are close to the targets. The test split has 16.2 % of the vessels against a
target of 15 %, because the hash is applied to a finite set of vessels.

Checks run on 2026-12-14 against build `773ce47f2150` (section 10):

- Shared vessels: 0 for each of the 6 pairs of splits.
- Every vessel hashes to the split it is in: 0 mismatches, using `vessel_split` with shares
  0.70, 0.05, 0.10 and 0.15.
- The build calls `check_no_leakage` before it writes the split files, and `meta.json` records
  `"leakage_check": "passed"`.
- Window counts in the split files equal the counts in `meta.json`, and the per-day logs sum to
  the same counts.

Windows overlap: consecutive anchors are 5 minutes apart and each window spans 60 minutes. The
windows are therefore not independent samples, and the window counts overstate the number of
independent observations. Vessels that share the same weather and traffic on a given day appear in
every split (ADR 0026, consequences).

## 6. Distributions per split

### 6.1 Ship groups (share of windows)

The group comes from the `Ship type` text of the anchor fix. Types outside the listed groups, and
missing values, are `other` (`src/aistraj/data/windows.py`, `SHIP_TYPE_GROUPS`).

| Ship group | train | val_es | calib | test |
|---|---|---|---|---|
| cargo | 37.6 % | 59.8 % | 42.4 % | 41.5 % |
| tanker | 19.5 % | 12.4 % | 22.0 % | 19.3 % |
| passenger | 10.0 % | 7.6 % | 10.5 % | 8.8 % |
| fishing | 16.6 % | 10.2 % | 15.5 % | 14.2 % |
| tug_service | 9.5 % | 7.1 % | 6.0 % | 7.9 % |
| hsc | 1.6 % | 0 % (no windows) | 0.1 % | 0.3 % |
| other | 5.2 % | 3.0 % | 3.6 % | 8.1 % |

Source: `meta.json`, `splits.<split>.ship_group_fraction`. The values were checked against the split
files. Rounded values may not sum to 100 %.

### 6.2 Speed and constant-velocity baseline error

The constant-velocity (CV) error is the distance in metres between `Y` and `Y_cv` at each evaluation
horizon, computed in the build. The baseline is a straight line at the anchor's speed. The
stay-still baseline (predict the last position) is computed only in `reports/results/summary.csv` (model `stay_still`, test split: 157,924 windows, 417 vessels, haversine metres). Mean and median error: at +10 min 2,899.2 and 3,137.6 m, at +20 min 5,683.1 and 6,188.8 m, at +30 min 8,370.7 and 9,166.8 m. These values are
planar offsets from the build, so they differ slightly from the haversine errors in
`reports/RESULTS.md` (for example, the test mean at +10 min is 347.4 m here and 346.5 m there).

| Split | Median SOG at anchor (kn) | CV median error at 10 / 20 / 30 min (m) | CV mean error at 10 / 20 / 30 min (m) |
|---|---|---|---|
| train | 9.7 | 101.2 / 365.3 / 801.4 | 389.5 / 1,178.6 / 2,169.3 |
| val_es | 10.0 | 84.6 / 286.4 / 613.9 | 249.9 / 783.0 / 1,504.8 |
| calib | 10.3 | 96.9 / 339.5 / 740.9 | 329.2 / 998.9 / 1,857.5 |
| test | 10.3 | 96.2 / 335.8 / 740.9 | 347.4 / 1,050.5 / 1,967.6 |

Source: `meta.json`, `splits.<split>.median_sog0_kn`, `cv_error_median_m`, `cv_error_mean_m`. The error
grows with the horizon in every split (10 < 20 < 30 min), as `CLAUDE.md` section h requires.

### 6.3 June 2024 build (distribution-shift test, ADR 0041)

The same box, filters and split rule as March, on 2024-06-01 to 2024-06-28, build `7de62ee2b936`
(`configs/data_june2024.yaml`). It is evaluated as test data against the March models and March
calibration. It is not used for training or calibration.

| Split | Windows | Vessels |
|---|---:|---:|
| train | 851,101 | 1,879 |
| val_es | 48,387 | 132 |
| calib | 128,307 | 264 |
| test | 180,067 | 423 |
| all June splits | 1,207,862 | 2,698 |

Of the 2,698 June vessels, 912 also appear in the March train split (the split is by MMSI, so a
vessel keeps its group across months). The remaining 1,786 are unseen by the March train split
(627,624 windows). The unseen-vessel run uses those.

Source: `data/processed/7de62ee2b936/main/meta.json` and the split files, counted with
`aistraj.eval.run.split_vessels`.

## 7. Known limitations and biases

- **One month, one season.** March 2024 only. Every split covers 1 to 28 March, and the splits
  share the days (ADR 0026). The test results therefore show generalisation to unseen vessels in
  the same month, not to later months. Seasonal and weather effects are not sampled.
- **Class A only.** Class B, leisure craft and small vessels are not in the data. The traffic mix is
  therefore commercial-heavy.
- **Region.** The box cuts traffic at its edges. Only fixes inside the box are kept, so a vessel that
  leaves the box is cut off, and waters east of 13.0 E are outside the data. Reports of GPS jamming in
  the Baltic (research note 01, section 5) concern waters outside this box, and their effect on the
  data here has not been checked.
- **Split imbalance.** Vessels are split by hash, not by traffic. Train holds 70.4 % of vessels and
  71.8 % of windows. Test holds 16.2 % of vessels and 14.2 % of windows. The ship-group mix differs
  between the splits (section 6.1). HSC is 1.6 % of train windows, 0.1 % of calib, 0.3 % of test and
  absent from val_es. Results on one split should not be assumed to hold for another.
- **Quality flags are rare.** On the test split, 6 of 157,924 windows (0.004 %) have an implied
  speed above the cleaning limit (`flag_jump`). None have a reported SOG that disagrees with the
  positions (`flag_speed_mismatch`). The source is `reports/results/flags.json`.
- **Ship type is self-reported.** The `Ship type` text is taken from the transmitting ship. We have
  not checked it against any register. `Undefined` and `Unknown` are placed in `other` together with
  every other type not in the group list. `other` is 3.0 to 8.1 % of windows in each split.
- **AIS gaps and interpolation.** Voyages are split at gaps above 10 minutes. Gaps below that are
  bridged by linear interpolation onto the 1-minute grid. The interpolation error has not been
  measured (ADR 0005, Consequences). Positions in the data are AIS reports, not ground truth.
- **Duplicates are common.** 41.3 % of the rows entering cleaning were removed as duplicates
  (section 4). ADR 0004 reported 27.3 % exact consecutive duplicates on a 1.05 million row slice of
  one 2026 day. The definitions differ, so the two figures are not directly comparable, and the
  reason for the gap is not known.
- **Units and time zone are not verified.** The DMA README gives no units for SOG, COG and ROT. The
  code treats SOG as knots and COG as degrees (`KN_TO_MS` in `windows.py`). The timestamp is read as
  UTC (`ingest.py` docstring). Neither is checked against the DMA specification or a known event
  (research note 01, section 5, item 10). Day boundaries depend on the UTC assumption.
- **Stationary windows are dropped** (median SOG below 1 kn over the history). The number dropped is in `meta.json` (`n_dropped_stationary`, section 4), so the population of stopped vessels can be sized from the files.
- **Voyages are cut at midnight UTC.** Each day is built on its own, so a voyage crossing midnight becomes two (ADR 0018, ADR 0043). Joining two days gives about 2 % more windows (1,468 of 70,260 on 1-2 March 2024).
- **Windows are not independent** (section 5).
- **Licence.** The terms are unverified (section 2).
- **Pilot build (superseded).** `data/processed/b8df54efb1b3/pilot/meta.json` was built from a dirty tree
  (`git_dirty: true`, commit `7cb6942c9fcdf48b097f64c516db3e08a0836285`). The `b8df54efb1b3` build is superseded (ADR 0040) and is no longer on disk.

## 8. Intended use

- Research and coursework on short-term (10, 20 and 30 minute) vessel position
  forecasting in this box, with the baselines named in `CLAUDE.md` (constant velocity,
  constant turn rate, Kalman filter) and the stay-still baseline.
- Not for navigation, collision avoidance, or any operational or safety decision.
- Not for use as a sample of other regions, other seasons, or Class B traffic.
- Not for redistribution of the raw or processed data until the licence (section 2) is
  read and confirmed.

## 9. Reproduction

```bash
uv sync
# 1. Download the 28 daily zips (2024-03-01 to 03-28) and ingest them to data/interim/daily/.
#    Resumable: days already ingested are skipped. Logs append to data/raw/download.log.
uv run python scripts/download_ais.py --config configs/download.yaml
# 2. Build the main period with the vessel-only split (ADR 0026). The config hash must print 773ce47f2150.
#    Output: data/processed/773ce47f2150/main/ (split files, meta.json, build.log).
uv run python scripts/build_dataset.py --config configs/data_vessel.yaml --period main --workers 1
```

`configs/download.yaml` covers 2024-03-01 to 03-28, so the config alone fetches all 28 days; no `--dates` override is needed. The original fetch ran in two parts (pilot 03-01 to 03-07, then 03-08 to 03-28 with `--dates`), and that exact command was not recorded. The scripts write their logs to fixed paths since commit 32e03e4: the download log to `data/raw/download.log` and the build log to `data/processed/773ce47f2150/main/build.log`. Logs of runs made before that commit were not found on 2026-12-14.

Reproduction check (2026-12-16): the 28 daily zips were downloaded and ingested again, then built with
`--out-root data/processed_rebuild --interim-root data/interim/windows_rebuild` (both git-ignored; the
build in `data/processed/773ce47f2150/` was not touched). The hash is `773ce47f2150`. The split counts,
`splits`, `clean_totals` and `windows_total` match that build. The files are not identical: in 19 windows
(17 train, 1 val_es, 1 test) the sine and cosine of the course in `X_seq` features 3 and 4 differ, by up
to 0.72. Positions agree to about 1e-14 degrees. The cause is not identified. The rebuilt `meta.json`
carries `n_dropped_stationary`; the original folder predates that counter.

## 10. Where each number comes from

Run from the repository root of the main checkout, where the git-ignored data live.

| Numbers | Source | Command |
|---|---|---|
| Rows read and kept (ingest), days done | `data/raw/manifest.json` | `python3 -c "import json;d=json.load(open('data/raw/manifest.json'))['days'];print(len(d), sum(v['rows_read'] for v in d.values()), sum(v['rows_kept'] for v in d.values()))"` |
| Cleaning counts, output rows, voyages | `meta.json` `clean_totals` | `python3 -c "import json;print(json.load(open('data/processed/773ce47f2150/main/meta.json'))['clean_totals'])"` |
| Windows before split, per day, per split | `data/interim/windows/773ce47f2150/<day>.json`, key `labels.main` | `python3 -c "import json,glob;print(sum(json.load(open(f))['windows'] for f in glob.glob('data/interim/windows/773ce47f2150/2024-03-*.json')))"` |
| Windows dropped by the 1 kn filter | `data/processed_rebuild/773ce47f2150/main/meta.json` `n_dropped_stationary` (reproduction, section 9) | `python3 -c "import json;print(json.load(open('data/processed_rebuild/773ce47f2150/main/meta.json'))['n_dropped_stationary'])"` |
| Split counts, vessels, ship groups, median SOG, CV errors | `meta.json` `splits` | `python3 -c "import json;m=json.load(open('data/processed/773ce47f2150/main/meta.json'));[print(k,v['windows'],v['vessels'],v['median_sog0_kn'],v['cv_error_median_m']) for k,v in m['splits'].items()]"` |
| Quality flag counts and rates (test) | `reports/results/flags.json` | `cat reports/results/flags.json` |
| Shared vessels, first and last t0, ship-group shares, hash check | split `.npz` files (read-only) | see the command below |

The last row is one read-only command. It loads each split file, prints the window and vessel counts,
the first and last `t0` (UTC), the ship-group shares, the number of MMSIs shared between each pair of
splits, and the number of vessels whose hash does not match their split under `vessel_split`. Run it
after `uv sync`, with `D` set to the main checkout's data directory:

```bash
D=/home/user/maritime-trajectory-prediction/data/processed/773ce47f2150/main
uv run python -c "
import numpy as np
from aistraj.data.splits import vessel_split
D='$D'
shares=(0.70,0.05,0.10,0.15)
names=['train','val_es','calib','test']
sets={}; bad=0
for s in names:
    z=np.load(f'{D}/{s}.npz', allow_pickle=False)
    m=z['mmsi']; t=z['t0']; g=z['ship_group']
    sets[s]=set(np.unique(m).tolist())
    bad += sum(vessel_split(v,shares)!=s for v in sets[s])
    print(s, len(m), len(sets[s]), np.datetime64(int(t.min()),'ns'), np.datetime64(int(t.max()),'ns'))
    u,c=np.unique(g,return_counts=True)
    print('  ', {str(k):round(int(n)/len(m),4) for k,n in zip(u,c)})
for i,a in enumerate(names):
    for b in names[i+1:]: print('shared',a,b,len(sets[a]&sets[b]))
print('vessels hashing to a different split:', bad)
"
```

Its output on 2026-12-14 for build `773ce47f2150` gave train 800,052 windows and 1,808 vessels, val_es
47,085 and 106, calib 108,553 and 237, and test 157,924 and 417. Every split's first and last `t0`
is 2024-03-01 00:29 and 2024-03-28 23:29. Zero vessels are shared across the six pairs, and zero
vessels hash to a different split. These counts match section 5 and `meta.json`.

Derived percentages (for example, 41.3 % duplicates = 68,760,094 / 166,310,138) are arithmetic on the
counts above.

## 11. Open items

- Read the DMA conditions-of-use text and fill in section 2 (licence status unverified).
- The date-override command of the original two-run fetch was not recorded (checked 2026-12-16). The single config run in section 9 fetches the same 28 days.
- Measure the interpolation error on held-out fixes (ADR 0005).
- Check the timestamp time zone and the SOG and COG units against a known event (research note 01,
  section 5).
