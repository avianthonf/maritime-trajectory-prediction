# DMA historical AIS dataset: research notes for the vessel trajectory project

Scope: where the Danish Maritime Authority (DMA) historical AIS data lives, how it is packaged and formatted, licence, how other projects filter it, known pitfalls, a candidate bounding box, and concrete pipeline numbers. Every claim is linked to a source, or marked **unverified**. "Observed" means measured by me on the bucket or a downloaded slice; "estimate" means arithmetic on observed numbers.

Research date: 2026-12-13 (environment date). The bucket listing reflects this date.

---

## 1. Download location and file layout

**Official page.** The DMA AIS page says "You can get access to continuously updated historical AIS data for free", with a "Get historical AIS data" link to `http://aisdata.ais.dk/`. Source: https://www.dma.dk/safety-at-sea/navigational-information/ais-data (fetched 2026-12-13 via WebFetch).

**Viewer vs. bucket.** `http://aisdata.ais.dk/` serves an HTML directory viewer (S3 bucket-listing JS). The viewer's own JavaScript points `BUCKET_URL` at the real S3 bucket `http://aisdata.ais.dk.s3.eu-central-1.amazonaws.com`. The XML listing is at that host. Observed with curl:
- `curl "http://aisdata.ais.dk.s3.eu-central-1.amazonaws.com/?list-type=2&max-keys=1000"` returns S3 ListBucketResult XML (paginate with `continuation-token`). `https://aisdata.ais.dk/` did not resolve for me over TLS (curl exit 35), so use the HTTP host or the S3 host directly.
- Listing and file sizes: observed, 2026-12-13. Full key list was 1,233 objects: 1 README, 1 index.html, 1 jquery.min.js, 1 list.js, 1,015 daily archives, 5 `all_sources_2017-*.zip`, and monthly archives.

**Naming pattern (observed):**

| Period | Key pattern | Notes |
|---|---|---|
| 2006-03 to 2024-02 | `YYYY/aisdk-YYYY-MM.zip` (monthly) | One zip per month. 2017 folder also has five `2017/all_sources_2017-0N.zip` files (N = 02–06, names differ, contents unverified). |
| 2024-03-01 to 2024-12-31 | `2024/aisdk-2024-MM-DD.zip` (daily, 306 files) | Daily from March 2024. |
| 2025-01-01 to 2025-02-26 | `2025/aisdk-2025-MM-DD.zip` (daily, 57 files) | |
| 2025-02-27 to 2026-12-10 | `aisdk-YYYY-MM-DD.zip` at bucket root (daily, 652 files) | Root-level from 2025-02-27. |

- Daily coverage 2024-03-01 to 2026-12-10: 1,015 files, **0 missing days** (observed by script).
- Monthly archives for 2024-01 and 2024-02 exist (`2024/aisdk-2024-01.zip` 17,869,864,903 bytes; `2024/aisdk-2024-02.zip` 16,384,402,685 bytes). They are much larger than the daily files.
- Each zip contains one CSV with the same stem, e.g. `aisdk-2026-06-26.zip` contains `aisdk-2026-06-26.csv` (observed from zip local header).
- The bucket README is `!_README_information_CSV_files.txt` (2,296 bytes). Its column table is the source for section 2. Source: `http://aisdata.ais.dk.s3.eu-central-1.amazonaws.com/!_README_information_CSV_files.txt` (observed).

**Yearly totals, compressed (observed, sum of listing sizes):**

| Year | Files | Total compressed |
|---|---|---|
| 2006–2023 | 10–12 per year (monthly) | 65.9 GB (2006) to 313 GB (2013); ~200–220 GB/yr for 2018–2023 |
| 2024 | 308 | 239.1 GB |
| 2025 | 365 | 234.5 GB |
| 2026 (to 12-10) | 344 | 227.0 GB |

**Compressed sizes, 10 consecutive recent daily files (observed, bytes from `<Size>`):**

| File | Bytes |
|---|---|
| aisdk-2026-12-01.zip | 628,685,196 |
| aisdk-2026-12-02.zip | 629,233,918 |
| aisdk-2026-12-03.zip | 634,947,913 |
| aisdk-2026-12-04.zip | 650,014,247 |
| aisdk-2026-12-05.zip | 678,910,173 |
| aisdk-2026-12-06.zip | 608,465,715 |
| aisdk-2026-12-07.zip | 602,650,375 |
| aisdk-2026-12-08.zip | 622,688,359 |
| aisdk-2026-12-09.zip | 613,255,647 |
| aisdk-2026-12-10.zip | 590,869,018 |

Across all 2024–2026 daily files: median ~641 MB, min ~414 MB (2024), max ~1.08 GB (2024). Root-level 2025–2026 median 641,014,672 bytes.

**Uncompressed size, one daily file (observed via HTTP Range peek, not a full download).** I read the zip directory from the last 64 KB of `aisdk-2026-06-26.zip`:
- Compressed: 921,314,278 bytes. Uncompressed (from the zip64 extra field, the standard field is the 0xFFFFFFFF sentinel): **6,536,813,019 bytes (6.54 GB)**. Compression ratio ~7.1 (observed).
- Estimate, from the same file: first 20 MB of the compressed stream gave 187.8 MB of text and 1,050,487 data rows, about 179 bytes/row. Scaling to 6.54 GB gives **~36–37 million rows/day** for this day (estimate, from a slice covering ~3% of the day; the slice was all timestamps `26/06/2026 00:xx`, so the hourly rate is roughly uniform only if the file is time-sorted, which I did not verify).
- Estimate for the typical day: median compressed ~641 MB, so ~4.5 GB uncompressed (same ratio assumed, unverified for other days).
- 2019 comparison: TrAISformer reports "approximately 712 million AIS messages" in the raw DMA dataset for 2019-01-01 to 2019-03-31 (~90 days), i.e. ~7.9 M/day on average (arithmetic from the paper). Source: https://arxiv.org/html/2109.03958v4. The 2026 sample is roughly 4–5× higher. I did not find the reason (unverified; plausibly more receivers/base stations or duplicates).

---

## 2. File format

**Header (observed, exact, from the first line of `aisdk-2026-06-26.csv`):**

```
# Timestamp,Type of mobile,MMSI,Latitude,Longitude,Navigational status,ROT,SOG,COG,Heading,IMO,Callsign,Name,Ship type,Cargo type,Width,Length,Type of position fixing device,Draught,Destination,ETA,Data source type,A,B,C,D
```

The column list and descriptions are in the bucket README: `http://aisdata.ais.dk.s3.eu-central-1.amazonaws.com/!_README_information_CSV_files.txt`. It describes 26 columns. Note the README says "Lenght", "Draugth" and "Rot of turn" (typos in the source).

**Timestamp (observed).** Format `DD/MM/YYYY HH:MM:SS`, e.g. `26/06/2026 00:00:00`. The README gives the same format (`31/12/2015 23:59:59`). The header's first field is `# Timestamp` (with a leading `#`), which will trip naive CSV readers. The JSON-ish parquet conversion in the SODAS sprint README uses `# Timestamp` as the name and parses it as a datetime. Source: https://raw.githubusercontent.com/jsr-p/sodas-data-sprint/main/README.md (observed in fetched README).

**Decimal separator.** The README example shows `57,8794` (comma), but the observed CSV uses a dot (`56.701555`). Use `.` (observed).

**Units.**
- SOG: knots (per AIS spec; the DMA README only says "Speed over ground from AIS message if available"; units **unverified** from the DMA source, but TrAISformer thresholds are in knots, see section 4).
- COG: degrees (README "Course over ground"; unit unstated in the README, **unverified** from DMA).
- ROT: units **not stated** in the DMA README (**unverified**). The ITU-R M.1371 ROT encoding is in degrees per minute with a square-root transform; I did not verify this against a primary source.
- Heading: degrees (README; unit not stated, **unverified**).

**Sentinels (observed).** In the 1,050,487-row slice, the fields `ROT`, `SOG`, `COG`, `Heading` are **blank** for unavailable values (e.g. base station rows `...,Unknown value,,,,...`). I found zero occurrences of the textual sentinels `102.3`, `360`, `511`, `-128` in those columns. So the DMA export blanks the field rather than passing AIS sentinel codes through. Keep a numeric check anyway in case other periods differ (**unverified** for other days).

**Type of mobile (observed values in the slice):** `Class A` (914,978), `Base Station` (70,667), `Class B` (40,171), `AtoN` (24,658), `Search and Rescue Transponder` (13). The README does not enumerate values. Sources for the AIS message classes: ITU-R M.1371 (see section 5).

**Ship type (observed values, most common in the slice):** `Undefined` (289,272), `Cargo` (277,833), `Fishing` (111,354), `Passenger` (92,191), `Tanker` (84,244), `Other` (62,325), `Tug` (25,757), `Pilot` (20,685). `Unknown` also appears. The README gives only a description. Values are text names, not AIS numeric type codes. Source for the Ship-type column semantics: the DMA README (see above). Unknown mapping details: **unverified**.

**Navigational status (observed):** `Under way using engine`, `Unknown value`, `Engaged in fishing`, `Restricted maneuverability`, `Moored`, `Under way sailing`, and others.

**Position fixing device (observed):** `GPS`, `Undefined`, `Internal`, `Combined GPS/GLONASS`, `Surveyed`.

**Example rows (observed, first rows of the day):**
```
26/06/2026 00:00:00,Class A,219000775,56.701555,8.220983,Under way using engine,0.0,0.0,325.3,227,Unknown,Unknown,,Undefined,,,,Undefined,,Unknown,,AIS,,,,
26/06/2026 00:00:00,Base Station,2190064,56.716570,11.519052,Unknown value,,,,,Unknown,Unknown,,Undefined,,,,GPS,,Unknown,,AIS,,,,
```

---

## 3. Licence and terms of use

**What I could verify.**
- The DMA AIS page: "You can get access to continuously updated historical AIS data for free." The page also says the data are CSV files packed in zips and that "a specialised application is needed to process and convert the data". It gives no licence text. Source: https://www.dma.dk/safety-at-sea/navigational-information/ais-data (WebFetch, 2026-12-13).
- The DMA "conditions for the use of data" page is listed by search at `https://dma.dk/safety-at-sea/navigational-information/download-data/conditions-for-the-use-of-data` and `https://www.dma.dk/...`. Both returned **HTTP 404** when I fetched them (curl and WebFetch). I could not read the primary text. The following comes only from a search-engine summary of that page: **unverified**.
  - Source credit is required: users must state that the data comes from the Danish Maritime Authority and is used under the conditions for the use of Danish public data.
  - No warranty: DMA supplies the data "as is", does not guarantee correctness of AIS data and is not liable for resulting damage.
  - Legal basis: Danish public-sector reuse law (Act no. 596 of 24 June 2005 on further use of public sector information). Search result snippet, unverified.
  - DMA may revoke access without notice if conditions are violated, and may change the data flow (update frequency, coverage) at any time.
- Search result for the DMA conditions page: https://dma.dk/safety-at-sea/navigational-information/download-data/conditions-for-the-use-of-data (URL seen in search, page itself 404 at fetch time).
- Search result for the AIS data management policy: https://www.dma.dk/safety-at-sea/navigational-information/ais-data/ais-data-management-policy- (fetched: HTTP 404, so **unverified**).

**How to cite (proposed, to confirm against the primary conditions text).** "Danish Maritime Authority, historical AIS data, http://aisdata.ais.dk/, accessed YYYY-MM-DD." Include the source-credit sentence the conditions require once the primary page is read. TrAISformer cites the DMA AIS page as the data source (https://github.com/CIA-Oceanix/TrAISformer README).

**Practical point.** Do not redistribute the raw CSVs or processed trajectories outside the course without checking the conditions. Processed derivatives (our own pipeline outputs) are a grey area until the primary text is read. **Unverified.**

---

## 4. How other projects filter the data

### 4a. TrAISformer (Nguyen & Fablet). Primary, verified from paper and code.

Paper: "TrAISformer — A Transformer Network with Sparse Augmented Data Representation and Cross Entropy Loss for AIS-based Vessel Trajectory Prediction", arXiv:2109.03958 (v4, Jan 2024). Source: https://arxiv.org/abs/2109.03958 and HTML https://arxiv.org/html/2109.03958v4. Code: https://github.com/CIA-Oceanix/TrAISformer.

Data (paper, section IV-A, verbatim fragments):
- DMA data from **January 1, 2019 to March 31, 2019**; "AIS observations of cargo and tanker vessels".
- **Region of Interest (ROI): rectangle from (55.5°, 10.3°) to (58.0°, 13.0°)**.
- "Prior to preprocessing, the raw dataset contained approximately 712 million AIS messages."
- Split: train Jan 1–Mar 10, 2019; validation Mar 11–20; test Mar 21–31.

Pre-processing (paper, verbatim list):
1. Remove AIS messages with unrealistic speed values (**SOG ≥ 30 knots**).
2. Remove moored or at-anchor vessels.
3. Remove AIS observations within **1 nautical mile** of the coastline.
4. Split non-contiguous voyages into contiguous ones. A voyage is contiguous if the maximum interval between two consecutive messages is below **2 hours**.
5. Remove AIS voyages whose length is smaller than **20** (points) or that last less than **4 h**.
6. Remove abnormal messages: empirical speed (distance / time gap between consecutive messages) above **40 knots**.
7. Down-sample to a **10-minute** sampling rate (equal time steps, interpolation).
8. Split long voyages into shorter ones with a **maximum sequence length of 20 hours**.

Code (`config_trAISformer.py`, `dataset_name = "ct_dma"`, verified from GitHub raw):
- `lat_min = 55.5`, `lat_max = 58.0`, `lon_min = 10.3`, `lon_max = 13`.
- `max_seqlen = 120` (×10 min = 20 h), `min_seqlen = 36` (= 6 h), `init_seqlen = 18` (= 3 h).
- `lat_size = 250`, `lon_size = 270`, `sog_size = 30` (grid bins).
- Data files: `./data/ct_dma/` with the format `[lat, lon, sog, cog, unix_timestamp, mmsi]` (README). Processed data is distributed with the repo, but the README says the preprocessing script is `csv2pkl.py` in GeoTrackNet (see 4b). The raw CSV loader and file list are **not** in the TrAISformer repo. Source: https://github.com/CIA-Oceanix/TrAISformer (README, fetched).

Note: the README says the code works in km while the paper converts to nautical miles.

### 4b. GeoTrackNet (Jiang, Fablet et al.). Checked, not DMA.

- Paper: arXiv:1912.00682 (v4 and v5). Source: https://arxiv.org/abs/1912.00682v4. Preprocessing details were not in the abstract/search snippet; I did not read the full text.
- The GeoTrackNet repo's `data/csv2pkl.py` uses Aruba and Bretagne (France) datasets, with lat/lon boxes such as Aruba `LAT_MIN = 9.0 ... LON_MAX = -66.0`, and a time split (train/valid/test) per dataset. I found **no DMA section** in that script (grep for dma/danish/denmark returned nothing). Source: https://raw.githubusercontent.com/CIA-Oceanix/GeoTrackNet/master/data/csv2pkl.py (fetched, 15 KB).
- So GeoTrackNet is a useful methodological reference (bbox + time-split conventions) but not a DMA filter reference. The TrAISformer README links to this script for the DMA CSV→pkl conversion, which I could not confirm against the code: **unverified** (the fetched script only contains Aruba/Bretagne configurations).

### 4c. Paulig et al., "α-method" trajectory extraction framework, arXiv:2407.04402. Literature review of thresholds plus a method.

Source: https://arxiv.org/html/2407.04402v3 (fetched). This paper summarises thresholds from earlier work, with citations to the original authors. Relevant thresholds, as quoted from the paper:
- SOG bounds: exclude messages outside **2 kn < SOG < 20 kn** (Yuan et al., 2019); **30 kn** exclusion for velocity-based removal (Chen et al., 2020).
- Minimum observations per track: **20** (one source), **100** (Zhao et al., 2018), **500** for tracks with SOG ≠ 0 (Mao et al., 2018).
- Trajectory splitting on a **time interval > 10 minutes** between messages, plus **speed change > 15 kn** between consecutive messages (Zhao et al., 2018).
- Their own data: they consider a gap only if the two messages are less than the **95th percentile of temporal gaps, 391 s**, apart (their data-driven choice).
- Expected report intervals: Class A "every 2–10 seconds" underway, "every three minutes or less" at anchor/moored; Class B "2–30 seconds" (paper's text, quoting ITU-R M.1371). Anchored Class B/A split point about **180 s** in their analysis.

### 4d. Other repos and papers that preprocess aisdk files.

- **gma2th/aisdk** (GitHub). Demo on DMA data for illegal-fishing prediction. Steps (README, verified): remove incorrect coordinates; **keep one position every 30 minutes** (TimescaleDB); compute a fishing score (Global Fishing Watch heuristic); distance to land via PostGIS; DBSCAN fishing zones. Source: https://github.com/gma2th/aisdk (raw README fetched). No speed/gap thresholds in README.
- **jsr-p/sodas-data-sprint** (GitHub). SODAS Data Sprint, Feb 2025. Provides DMA data as **Parquet** with schema `MMSI, # Timestamp (Datetime), Type of mobile, Latitude, Longitude, Navigational status, ROT, SOG, COG, Heading, IMO, Callsign, Name, Ship type, Cargo type, Width, Length, Type of position fixing device, Draught, Destination, ETA, ...`. Notes say the zipped CSV form is much larger than Parquet. Source: https://raw.githubusercontent.com/jsr-p/sodas-data-sprint/main/README.md (fetched). Useful for reading a schema, not for thresholds.
- **arXiv:2509.18109**, "Machine Learning-Based Classification of Vessel Types in Straits Using AIS Tracks". Uses DMA **January 2025** data. Preprocessing (verified from fetched text): drops points outside a **bounding box around Denmark** (values "possibly caused by GPS jamming in the Baltic"); filters **stops longer than 1 hour** to keep moving vessels; reports "duplicate rows … there were none (since the timestamp of each AIS transmission is always unique to each MMSI)". **Conflict:** my sample found ~27% consecutive exact duplicates (section 6). Source: https://arxiv.org/html/2509.18109v1.
- **Other DMA-based DL papers.** Not checked in depth. Search did not return a second paper with explicit voyage thresholds beyond the above.

---

## 5. Known pitfalls (with sources)

Each item lists a source. Items marked "observed" were measured in my 1.05M-row slice of `aisdk-2026-06-26.csv` (~41 minutes of data, first bytes of the day; representativeness **unverified**).

1. **Duplicate messages.** Observed: **286,856 exact consecutive duplicate rows out of 1,050,487 (27.3%)** (adjacent-row check only, so this is a lower bound). The 2025 vessel-type paper says it found no duplicates (arXiv:2509.18109). Treat duplicates as present and remove exact duplicates on all columns, and check whether duplicates come from multiple base stations/receivers. Sources: observed; arXiv:2509.18109.
2. **Invalid MMSIs.** An MMSI is nine digits. Ship stations have the form `MIDXXXXXX` (3-digit MID then 6 digits). Coast/base stations use `00MIDXXXX`; navigation aids `99MIDXXXX`; craft `98MIDXXXX`; SAR aircraft `111MIDXXX` (ITU-R M.585, via https://www.itu.int/en/ITU-R/terrestrial/Pages/by-categories-faq.aspx?categorizedby=17 and https://en.wikipedia.org/wiki/Maritime_Mobile_Service_Identity). MID range: "2 to 7 first digit", per Wikipedia (the exact 201–775 bound I could not confirm; the ITU MID table is the authority: **unverified**). Observed: **74,251 rows (7.1%) have MMSI with ≠ 9 digits**: 70,647 base stations (all base station rows, 7-digit MMSIs like `2190064`), 3,396 Class A, 208 Class B. Sources: observed; ITU-R M.585 (secondary via search).
3. **Default / invalid positions.** Observed: **10,406** rows with lat = 91, lon = 181 or (0,0) (Class A 4,548; Base Station 3,292; Class B 2,566). Plausible GPS-jamming outliers, see the Baltic note in arXiv:2509.18109 (which mentions "faulty readings, possibly caused by GPS jamming in the Baltic Sea"). Drop them and apply a bounding box.
4. **Heading 511, SOG 102.3, COG 360, ROT -128 (AIS "not available" sentinels).** In the raw AIS message: Heading 511 = not available, SOG 102.3 = not available (1023 raw), COG 360.0 = not available (3600 raw), ROT -128 = unknown. Sources: spire FAQ on SOG 102.3 (https://faq.spire.com/migration/why-does-ais-report-speed-over-ground-sog-as-102.3, search result, content **unverified** by fetch); USCG NAVCEN ais material (https://www.navcen.uscg.gov/node/84, search result). **In the DMA CSV these come out blank** (observed). Still check for literal sentinel values in other periods.
5. **Position jumps and speed.** Remove implausible speeds from consecutive messages (TrAISformer: empirical speed above **40 knots** is abnormal; SOG ≥ 30 kn removed). Sources: https://arxiv.org/html/2109.03958v4; Paulig et al. (2 < SOG < 20 kn, and 30 kn) https://arxiv.org/html/2407.04402v3.
6. **Base stations and AtoNs.** They are not vessels. Observed: Base Station 70,667 rows and AtoN 24,658 rows in the slice; their MMSIs are not vessel MMSIs. Filter on `Type of mobile in {Class A, Class B}` (the README does not say this, so the choice is ours).
7. **Class A vs Class B reporting rates.** Class A: every 2–10 s underway, every 3 min when at anchor or moored, and static data every 6 min (ITU-R M.1371 via Paulig et al.). The ITU-R M.1371-4 table lists "Ship at anchor or moored and not moving faster than 3 knots: 3 min" (search snippet of https://www.itu.int/dms_pubrec/itu-r/rec/m/R-REC-M.1371-4-201004-S!!PDF-E.pdf). Class B: 2–30 s (Paulig et al.). **The ITU Class B table itself was not verified**: the ITU PDF URL I tried returned an HTML error page, so the Class B row is **unverified** from the primary. Current version: ITU-R M.1371-6 (02/2026) per search.
8. **Spoofing and clock issues.** The 2025 vessel-type paper attributes faulty positions to GPS jamming in the Baltic (arXiv:2509.18109). Clock errors: not checked (**unverified**).
9. **Static data errors.** Observed: `Ship type` `Undefined` for 289,272 of 1.05M rows and `Unknown` for many others; `Width`, `Length`, `Draught` are often blank for Class B and base stations. Do not trust static fields for vessels that lack them; a gap in static data often means the static message was not yet received (**general AIS behaviour, unverified source**). Static fields change in a voyage; keep the most recent per MMSI.
10. **Timestamp in Danish local time or UTC?** Not stated in the DMA README (**unverified**). The SODAS README converts to Danish time (https://raw.githubusercontent.com/jsr-p/sodas-data-sprint/main/README.md). Check against a known event before using day boundaries.
11. **Decimal comma in the README example.** Observed CSV uses `.` decimal (section 2).

---

## 6. Busy regions in Danish waters, and a candidate bounding box

**Candidate box (justified):** `lat 55.5–58.0 N, lon 10.3–13.0 E` (rectangle from (55.5, 10.3) to (58.0, 13.0), as used in TrAISformer; config `lat_min=55.5, lat_max=58.0, lon_min=10.3, lon_max=13`).
- Why: it is the box every TrAISformer experiment used on DMA data (sources above), so results are comparable. It covers the Øresund, the Kattegat (south), Copenhagen and the Sjælland/Zealand approaches, the Great Belt approaches, and the Kattegat–Øresund traffic corridor (geography from general knowledge, **unverified** against a source).
- Note: the box is large (~2.5° by ~2.7°, roughly 260 km × 180 km). Coastline filtering (1 nm, TrAISformer) needs a land polygon (e.g. OpenStreetMap, which gma2th/aisdk uses via pgosmdata: https://github.com/gma2th/pgosmdata).

**Volume in the box (estimate, low confidence):** 32.3% of rows in the first 41 minutes of `aisdk-2026-06-26.csv` fall inside `55.5–58.0 N, 10.3–13.0 E` (observed, one slice). Scaling to the full day gives ~12 M messages/day in the box (estimate: 37 M/day × 0.32), but the slice is one 41-minute window at the start of the day and the share is unverified for other times. For 2019 the raw DMA file averaged ~7.9 M messages/day for the whole country (arithmetic from TrAISformer's 712 M / 90 days), and the in-box share was not stated.

**Other traffic hotspots (qualitative, unverified figures):** Øresund (Copenhagen–Helsingborg ferry lanes), the Great Belt, the Kattegat shipping lanes towards Skagen. No message counts found for these.

---

## 7. Recommendations for our pipeline

Each line has a source or is labelled as my proposal.

**Data window (CPU-sized).**
- Pilot: **2024-03-01 to 2024-03-07** (7 daily files, ~4.5 GB compressed, ~45 GB uncompressed estimate) to check the pipeline and loader.
- Main study: **2024-03-01 to 2024-03-31** (31 daily files, ~19–20 GB compressed; ~200 GB uncompressed estimate), with split: train 03-01 to 03-21, valid 03-22 to 03-24, test 03-25 to 03-31 (proposal, modelled on TrAISformer's ~70/15/15 splits: https://arxiv.org/html/2109.03958v4). Avoid the 2024-01 and 2024-02 monthly archives (~17 GB each).
- Stream each zip (unzip to stdout or Python `zipfile` iterator) and filter per chunk; do not load a whole day into RAM (6.5 GB uncompressed for a 2026 day; 15 GB RAM total).

**Spatial filter.** `lat 55.5–58.0, lon 10.3–13.0` (TrAISformer ROI, above).

**Message-level filter (apply in this order).**
1. Keep `Type of mobile` ∈ {`Class A`, `Class B`} (proposal; excludes base stations, AtoN, SAR).
2. MMSI is 9 digits (ITU-R M.585 structure, above).
3. Lat/lon valid: not (91, 181), not (0,0), inside the box (observed invalid rows are 10,406 per 1.05M, so ~1%).
4. Drop exact duplicate rows (observed 27% of adjacent rows; arXiv:2509.18109 found none, so check ours).
5. SOG < 30 kn (TrAISformer). Blank SOG handled as missing, not as 0.

**Trajectory construction.**
6. Drop moored/at-anchor messages (nav status `Moored`, `At anchor`) (TrAISformer step 2; Paulig et al. also drops at-anchor/stationary periods).
7. Split voyages where the gap between consecutive messages of one MMSI exceeds **2 h**; drop voyages with < **20** points or duration < **4 h** (TrAISformer, https://arxiv.org/html/2109.03958v4).
8. Remove messages whose empirical speed (distance / time gap) > **40 kn** (TrAISformer).
9. Resample to a **10-minute** grid (TrAISformer). Cut sequences to **max 120 steps (20 h)** (TrAISformer config `max_seqlen=120`), min 36 steps (6 h).
10. Coast filter: drop points within **1 nm** of land (TrAISformer). Needs a land mask (not in the DMA data).

**Model/evaluation parameters tied to horizons (proposal).** 10/20/30 min horizons = 1, 2, 3 steps at 10-minute resampling. The TrAISformer init length 3 h (18 steps) is much longer than our 30-min horizon, so use a shorter history (proposal: 30–60 min history).

**Output columns.** Keep `MMSI, timestamp (UTC or Danish local, decide and document), lat, lon, sog, cog, heading, nav_status, ship_type` after filtering.

---

## Could not verify (explicit list)

- DMA "conditions for the use of data" text: both URLs returned 404 at fetch time. Licence wording above is from a search-engine summary only.
- DMA AIS data management policy page: 404 at fetch time.
- Whether the DMA-specific CSV units (SOG knots, COG degrees, ROT unit) match the AIS spec: DMA README gives no units.
- Timestamp time zone (UTC vs Danish local) in the DMA CSV.
- ITU-R M.1371 Class A and Class B reporting-interval tables: the PDF URL I tried returned an error page. Class A 2–10 s and anchor 3 min are from secondary sources. Class B 30 s is from memory in one search result and from Paulig et al.'s 2–30 s claim; the primary Class B row is **unverified**.
- ITU MID range "201–775" for ship MMSIs: the ITU table was not read; only Wikipedia's "2 to 7 first digit" statement.
- Full text of GeoTrackNet's preprocessing (only the Aruba/Bretagne script was read). Whether GeoTrackNet's `csv2pkl.py` converts DMA CSVs: the fetched script has no DMA config.
- Representativeness of the 2026-06-26 slice (first 41 min of the day): row count, duplicate rate, invalid-position rate and in-box share are one-slice observations.
- Total daily message count for 2024–2026 (only the uncompressed size of one 2026 day was measured, via the zip64 field; the 37 M rows/day figure is an estimate).
- Reason the 2026 message volume is ~4–5× the 2019 volume (TrAISformer: 712 M for Q1 2019).
- Whether 2024-03 daily files are complete and time-sorted (not checked beyond the bucket listing and 0 missing days).
- Vessel-type paper's claim of no duplicates (arXiv:2509.18109) against our 27% consecutive-duplicate observation.
- Other DMA preprocessing repos/papers with explicit thresholds: only TrAISformer has DMA-specific numeric thresholds that I verified. gma2th/aisdk and jsr-p/sodas-data-sprint have no numeric thresholds in their READMEs.
- Exact bounding-box geographic claims (Øresund, Great Belt, Kattegat coverage): from general geography, not a source.
- Whether DMA live AIS prices or reuse terms affect student use: not checked.
