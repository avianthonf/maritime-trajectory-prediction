# Data card: DMA AIS windows, main period (2024-03-01 to 2024-03-28)

- Dataset: processed AIS trajectory windows, config hash `b8df54efb1b3`, period `main`.
- Built from git commit `3934f5a583055f45cc1a5da2dc2a39ef31494b3b` (clean tree) on 2026-12-13 (`data/processed/b8df54efb1b3/main/meta.json`).
- Location: the files are git-ignored. They live in `data/processed/b8df54efb1b3/main/` of the main checkout, not in a worktree. Nothing in this card is committed as data.
- Every number below comes from `meta.json`, from the daily window logs in `data/interim/windows/b8df54efb1b3/`, from `data/raw/manifest.json`, or from a command listed in section 10. Numbers that no file records are marked as placeholders.

## 1. Summary

The dataset holds 542,065 fixed-length windows from 1,786 Class A vessels that were
inside a box south of Denmark (lat 55.0 to 58.0 N, lon 10.3 to 13.0 E) during the
28 days of March 2024. Each window has 30 minutes of 1-minute history and 30 minutes of
future positions. The split is by vessel and by date, so no vessel appears in two
splits. The data are one month of Class A traffic in one season. They are suitable for
short-horizon (10, 20 and 30 minute) research on this region, and not for other
regions, other seasons or navigation use.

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
They are the same as the sums of the per-day logs in `data/interim/windows/b8df54efb1b3/`.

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
   the median SOG over its history is below 1 kn. The number of windows dropped this way
   is not recorded in any file. The count of 1,113,614 windows
   below is after this filter.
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

Windows before the split: 1,113,614. Labelled as a split: 542,065 (48.7 %). Labelled
`none`: 571,549 (51.3 %). The `none` windows are windows whose vessel belongs to another vessel group, and windows
whose span does not lie inside the date range of their vessel's split. The files do not
record these two causes separately.

## 5. Splits

Rules (`src/aistraj/data/splits.py`; ADR 0008):

- Vessels are assigned by a SHA-256 hash of the MMSI with salt `aistraj`: 70 % train,
  15 % validation, 15 % test.
- Validation vessels are split again, by a second hash, into `val_es` (early stopping)
  and `calib` (conformal calibration). A vessel is in one of these only.
- Dates (UTC): train 2024-03-01 to 03-18; validation 03-19 to 03-22; test 03-23 to 03-28.
  A window is kept only when its whole span (history start to future end) is inside the
  date range of its split.

| Split | Days | Vessels | Windows | Share of windows | First t0 (UTC) | Last t0 (UTC) |
|---|---|---|---|---|---|---|
| train | 03-01 to 03-18 (18) | 1,440 | 475,991 | 87.8 % | 2024-03-01 00:29 | 2024-03-18 23:29 |
| val_es | 03-19 to 03-22 (4) | 93 | 13,417 | 2.5 % | 2024-03-19 00:29 | 2024-03-22 23:29 |
| calib | 03-19 to 03-22 (4) | 78 | 15,558 | 2.9 % | 2024-03-19 00:29 | 2024-03-22 23:29 |
| test | 03-23 to 03-28 (6) | 175 | 37,099 | 6.8 % | 2024-03-23 00:29 | 2024-03-28 23:29 |
| **Total** | | **1,786** | **542,065** | 100 % | | |

Checks run on 2026-12-13 (section 10):

- Shared vessels: 0 for each of the 6 pairs of splits. The 1,786 vessel IDs in the four
  split files are distinct.
- Every vessel hashes to the split it is in (for `val_es` and `calib`, the second hash
  as well).
- The build calls `check_no_leakage` before it writes the split files, and `meta.json`
  records `"leakage_check": "passed"`.
- Window counts in the files equal the counts in `meta.json`.

Windows overlap: consecutive anchors are 5 minutes apart and each window spans 60
minutes. The windows are therefore not independent samples, and the window counts overstate
the number of independent observations.

## 6. Distributions per split

### 6.1 Ship groups (share of windows)

The group comes from the `Ship type` text of the anchor fix. Types outside the listed
groups, and missing values, are `other` (`src/aistraj/data/windows.py`, `SHIP_TYPE_GROUPS`).

| Ship group | train | val_es | calib | test |
|---|---|---|---|---|
| cargo | 39.9 % | 43.1 % | 27.8 % | 28.5 % |
| tanker | 20.0 % | 24.8 % | 16.7 % | 21.5 % |
| passenger | 9.9 % | 2.1 % | 16.1 % | 10.2 % |
| fishing | 14.4 % | 14.3 % | 26.6 % | 21.3 % |
| tug_service | 8.6 % | 8.5 % | 5.9 % | 12.7 % |
| hsc | 1.3 % | 3.0 % | 1.1 % | 0 % (no windows) |
| other | 5.9 % | 4.1 % | 5.8 % | 5.7 % |

Source: `meta.json`, `splits.<split>.ship_group_fraction`. The values were checked
against the split files. Rounded values may not sum to 100 %.

### 6.2 Speed and constant-velocity baseline error

The constant-velocity (CV) error is the distance in metres between `Y` and `Y_cv` at
each evaluation horizon. The baseline is a straight line at the anchor's speed. The stay-still
baseline is not computed in any file (placeholder: not recorded).

| Split | Median SOG at anchor (kn) | CV median error at 10 / 20 / 30 min (m) | CV mean error at 10 / 20 / 30 min (m) |
|---|---|---|---|
| train | 9.86 | 101.9 / 362.3 / 790.6 | 382.3 / 1,149.9 / 2,108.7 |
| val_es | 10.10 | 95.9 / 333.6 / 759.8 | 321.6 / 1,009.1 / 1,942.4 |
| calib | 9.00 | 88.4 / 303.9 / 653.7 | 283.3 / 882.7 / 1,700.1 |
| test | 9.73 | 100.9 / 370.8 / 822.2 | 418.9 / 1,255.6 / 2,267.7 |

Source: `meta.json`, `splits.<split>.median_sog0_kn`, `cv_error_median_m`,
`cv_error_mean_m`. The error grows with the horizon in every split (10 < 20 < 30 min),
as `CLAUDE.md` section h requires.

## 7. Known limitations and biases

- **One month, one season.** March 2024 only. The test split covers 23 to 28 March, so
  the test results reflect late-March traffic only (ADR 0008). Seasonal and weather
  effects are not sampled.
- **Class A only.** Class B, leisure craft and small vessels are not in the data. The
  traffic mix is therefore commercial-heavy.
- **Region.** The box cuts traffic at its edges. Only fixes inside the box are kept, so
  a vessel that leaves the box is cut off, and waters east of 13.0 E are outside the
  data. Reports of GPS jamming in the Baltic (research note 01, section 5) concern waters
  outside this box, and their effect on the data here has not been checked.
- **Split imbalance.** Vessels are split by hash, not by traffic. Train holds 80.6 % of
  vessels but 87.8 % of windows. Test holds 9.8 % of vessels and 6.8 % of windows. The
  `calib` and `test` splits differ in ship-group mix (for example, fishing 26.6 % in
  calib and 21.3 % in test, and no HSC windows in test) and in median speed and
  baseline error (section 6). Results on test should not be read as representative of
  calib, or of train.
- **Ship type is self-reported.** The `Ship type` text is taken from the transmitting
  ship. We have not checked it against any register. `Undefined` and `Unknown` are
  placed in `other` together with every other type not in the group list. `other` is
  4.1 to 5.9 % of windows in each split.
- **AIS gaps and interpolation.** Voyages are split at gaps above 10 minutes. Gaps below
  that are bridged by linear interpolation onto the 1-minute grid. The interpolation
  error has not been measured (ADR 0005, Consequences). Positions in the data are AIS
  reports, not ground truth.
- **Duplicates are common.** 41.3 % of the rows entering cleaning were removed as
  duplicates (section 4). ADR 0004 reported 27.3 % exact consecutive duplicates on a
  1.05 million row slice of one 2026 day. The definitions differ, so the two figures are
  not directly comparable, and the reason for the gap is not known.
- **Units and time zone are not verified.** The DMA README gives no units for SOG, COG
  and ROT. The code treats SOG as knots and COG as degrees (`KN_TO_MS` in
  `windows.py`). The timestamp is read as UTC (`ingest.py` docstring). Neither is checked
  against the DMA specification or a known event (research note 01, section 5, item 10).
  Day boundaries depend on the UTC assumption.
- **Stationary windows are dropped** (median SOG below 1 kn over the history). The count
  is not recorded, so the population of stopped vessels cannot be sized from the files.
- **Windows are not independent** (section 5).
- **Licence.** The terms are unverified (section 2).
- **Pilot build.** `data/processed/b8df54efb1b3/pilot/meta.json` was built from a dirty
  tree (`git_dirty: true`, commit `7cb6942c9fcdf48b097f64c516db3e08a0836285`). None of
  the numbers in this card come from the pilot.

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
uv run python scripts/download_ais.py --config configs/download.yaml          # daily zips to parquet
uv run python scripts/build_dataset.py --config configs/data.yaml --period main
```

`configs/download.yaml` covers the full study period, 2024-03-01 to 03-28. The data were
fetched in two runs: the pilot week (03-01 to 03-07) first, then 03-08 to 03-28 with
`--dates`. The downloader skips days already in the manifest, so the config alone
reproduces all 28 days. The build log is
`data/interim/build_main.log`. The download log is `data/raw/download_main.log`.

## 10. Where each number comes from

Run from the repository root of the main checkout, where the git-ignored data live.

| Numbers | Source | Command |
|---|---|---|
| Rows read and kept (ingest), days done | `data/raw/manifest.json` | `python3 -c "import json;d=json.load(open('data/raw/manifest.json'))['days'];print(len(d), sum(v['rows_read'] for v in d.values()), sum(v['rows_kept'] for v in d.values()))"` |
| Cleaning counts, output rows, voyages | `meta.json` `clean_totals` | `python3 -c "import json;print(json.load(open('data/processed/b8df54efb1b3/main/meta.json'))['clean_totals'])"` |
| Windows before split, per day | `data/interim/windows/b8df54efb1b3/<day>.json` | `python3 -c "import json,glob;print(sum(json.load(open(f))['windows'] for f in glob.glob('data/interim/windows/b8df54efb1b3/2024-03-*.json')))"` |
| Split counts, vessels, ship groups, median SOG, CV errors | `meta.json` `splits` | `python3 -c "import json;m=json.load(open('data/processed/b8df54efb1b3/main/meta.json'));[print(k,v['windows'],v['vessels'],v['median_sog0_kn'],v['cv_error_median_m']) for k,v in m['splits'].items()]"` |
| Shared vessels, first and last t0, ship-group shares, hash check | split `.npz` files (read-only) | see the command below |

The last row is one read-only command. It loads each split file, prints the window and
vessel counts, the first and last `t0` (UTC), the ship-group shares, the number of MMSIs
shared between each pair of splits, and the number of vessels whose hash does not match
their split. Run it after `uv sync`, with `D` set to the main checkout's data directory:

```bash
D=/home/user/maritime-trajectory-prediction/data/processed/b8df54efb1b3/main
uv run python -c "
import numpy as np
from aistraj.data.splits import vessel_group, calibration_half
D='$D'
names=['train','val_es','calib','test']
sets={}; bad=0
for s in names:
    z=np.load(f'{D}/{s}.npz', allow_pickle=False)
    m=z['mmsi']; t=z['t0']; g=z['ship_group']
    sets[s]=set(np.unique(m).tolist())
    for v in sets[s]:
        grp=vessel_group(v)
        ok = grp==s if s in ('train','test') else (grp=='val' and calibration_half(v)==s)
        bad += (not ok)
    print(s, len(m), len(sets[s]), np.datetime64(int(t.min()),'ns'), np.datetime64(int(t.max()),'ns'))
    u,c=np.unique(g,return_counts=True)
    print('  ', {str(k):round(int(n)/len(m),4) for k,n in zip(u,c)})
for i,a in enumerate(names):
    for b in names[i+1:]: print('shared',a,b,len(sets[a]&sets[b]))
print('vessels hashing to wrong split:', bad)
"
```

Its output on 2026-12-13 matched the split table in section 5 and the ship-group table
in section 6.1 (for example, train 475,991 windows and 1,440 vessels; zero shared
vessels in all six pairs; zero vessels hashing to the wrong split).

Derived percentages (for example, 41.3 % duplicates = 68,760,094 / 166,310,138) are
arithmetic on the counts above.

## 11. Open items

- Read the DMA conditions-of-use text and fill in section 2 (placeholder).
- Record the number of windows dropped by the 1 kn stationary filter (placeholder,
  section 4).
- Record the date-override command used for the main download (placeholder, section 9).
- Measure the interpolation error on held-out fixes (ADR 0005).
- Check the timestamp time zone and the SOG and COG units against a known event
  (research note 01, section 5).
