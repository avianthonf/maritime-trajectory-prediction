# EDA 01: the raw AIS signal, DMA March 2024

Adversarial exploratory analysis of the daily AIS files behind the project. Run on 2026-12-15 in worktree `.claude/worktrees/agent-a64934363f7bc4bd4`, branch `worktree-agent-a64934363f7bc4bd4`. Pipeline code, data, tests, the report, ADRs and CLAUDE.md were not changed. Every number below comes from a script that was run; the scripts are listed in the appendix.

## What was analysed

- **Input.** 28 files, `data/interim/daily/2024-03-01.parquet` to `2024-03-28.parquet` in the main checkout. They hold 166,310,138 rows and 14 columns.
- **What the files are.** They are the output of `src/aistraj/data/ingest.py`: a bounding-box filter, a Class A filter and typed columns. They are not the cleaned data. The raw DMA CSVs were deleted after ingest (`configs/download.yaml`, `delete_zip_after_ingest: true`), so the raw feed cannot be inspected. In this document "ingest" means these daily files.
- **"Clean".** The output of the project's own `clean_pipeline` (`src/aistraj/data/clean.py`), run on the same files. Every cleaning rule works per vessel, so running it on MMSI shards gives the same result as a whole-day run. This was checked: day 2024-03-01 gives identical counts with 1 and 4 shards, and 2024-03-08 gives identical counts with 8 and 16 shards.
- **Memory and time.** The ingest profile peaked at 3,203 MB RSS (2024-03-08, 9,987,445 rows); a typical day peaks at 2.0 to 2.4 GB. The clean stage peaked at 3,486 MB on 2024-03-08 with 8 shards, so the six heaviest days were rerun with 16 shards (2,473 MB on 2024-03-08). The other 22 days stayed below 2.9 GB at 8 shards. The brief asked for under about 3 GB; the ingest profile is about 0.2 GB above that on the largest day. Wall time: 171 s for the ingest profile over 28 days and 333 s for the clean stage (8 shards).

## TL;DR

1. **Exact duplicates are the largest removal.** 68,741,197 ingest rows (41.3 %) are exact copies of another row with the same MMSI, timestamp and content. Adjacent rows in file order are identical in 31.8 % of pairs (52,898,374 of 166,310,110). The cleaning step removes 68,760,094 rows (41.3 % of its input), which is about 96 times the next largest removal (712,801 short-voyage rows).
2. **One day is a feed anomaly.** 2024-03-08 has 9,987,445 rows, against a median of 5,716,790, and 60.8 % exact duplicates against 37 to 43 % on the other days. The 4.3 M extra rows are about 2.6 % of the month. No check in the pipeline detects this.
3. **Midnight cuts voyages.** The pipeline cleans and windows one UTC day at a time. For 14,438 of the 16,951 vessel-day boundaries with data on both days (85.2 %), the vessel was transmitting across midnight and its voyage is split. About 52.8 % of vessel-days begin within 60 s of 00:00 UTC. The estimate is about 173,000 candidate anchors lost, which is 4.1 % of the 4,215,215 anchors that a 5-minute stride over voyages of at least 60 min would give.
4. **The MMSI rule removes 637,447 rows, but not for the reason the documentation gives.** 408,601 rows are SAR-aircraft MMSIs (prefix 111) that DMA labels `Class A`, and 225,009 rows carry the placeholder MMSI 5322. The `Class A` filter does not remove them. Base stations and AtoN (prefixes 00 and 99) are absent from the feed (0 rows).
5. **SOG of 0.0 kn is common, and it disagrees with navigation status.** 36.3 % of SOG-valid ingest rows have SOG exactly 0.0. After cleaning, 34.5 % of "Under way using engine" rows report 0.0 kn (21,750,449 rows). "Moored" rows report more than 1 kn 5.3 % of the time.
6. **Position jumps are real and rare.** 0.39 % of consecutive same-vessel pairs imply more than 40 kn. Of those, 61.4 % report a SOG of 30 kn or less, so the position is the bad value. The implied-speed rule removes 439,514 rows.
7. **Traffic is concentrated.** Messages per vessel have a Gini of 0.63. The top 10 % of vessels (285) produce 52.4 % of rows. The top 1 % of occupied 0.01-degree cells hold 49.9 % of rows, and the single busiest cell (57.71 N, 10.58 E, near Skagen) holds 3.3 %. The median vessel appears on only 4 of the 28 days.
8. **Ship type is a placeholder for most vessels.** 2,414 of 2,844 MMSIs have an `Undefined` static record at some point. Once `Undefined` is excluded, only 13 MMSIs change type. `other` holds 11.3 % of cleaned rows. Fishing and tug/pilot/service vessels together hold 44.6 % of cleaned rows, against 44.1 % for cargo, tanker, passenger and HSC. The report's description of the traffic as "commercial-heavy" is therefore refuted.
9. **Several sentinel rules never fire.** No SOG of 102.3, COG of 360 or heading of 511 occurs in this feed. The 102.2 "not available or above" value (303,156 rows) is handled only by the 50 kn threshold, and on 1 and 8 March 99.2 % and 99.6 % of the rows above 50 kn are removed by the MMSI and position rules before the threshold. Every cleaning-stage count that the data card lists in section 4 reproduces exactly.

## 1. Schema, dtypes and nulls

Schema (`pyarrow`, read from the first file): `ts` timestamp[ns, UTC]; `mmsi` int64; `lat`, `lon` float64; `sog`, `cog`, `heading`, `width`, `length` float32; `nav_status`, `ship_type`, `mobile_type`, `imo`, `name` string.

| Column | Null rows | Null share | Notes |
|---|---:|---:|---|
| ts, mmsi, lat, lon, nav_status, ship_type, mobile_type, imo | 0 | 0 % | `ship_type` holds `Undefined` as text, not null |
| sog | 1,717,623 | 1.03 % | |
| cog | 8,289,065 | 4.98 % | |
| heading | 19,454,406 | 11.70 % | |
| length, width | 3,793,739 / 3,793,437 | 2.28 % | static fields, present only in static messages |
| name | 1,303,092 | 0.78 % | |

- **Rows per day.** Median 5,716,790 (the mean of the 14th and 15th days); range 5,057,614 (10 March) to 9,987,445 (8 March). Distinct MMSIs per day range from 783 to 930.
- **Timestamps.** Range 2024-03-01 00:00:00 to 2024-03-28 23:59:58 UTC. Every row falls inside the UTC day of its file (0 rows outside). Rows within each file are in time order (0 out-of-order rows in file order).
- **Box and class.** 100 % of rows lie inside the box (55.0 to 58.0 N, 10.3 to 13.0 E). 100 % are `Class A`.

### Per-day table

| Day (2024) | Rows | Exact-duplicate share | SOG = 0 share | Clean rows | Clean voyages |
|---|---:|---:|---:|---:|---:|
| 03-01 | 5,678,896 | 39.8 % | 41.4 % | 3,363,608 | 995 |
| 03-02 | 5,634,817 | 40.2 % | 39.3 % | 3,311,465 | 949 |
| 03-03 | 5,610,171 | 39.4 % | 37.4 % | 3,337,170 | 955 |
| 03-04 | 5,795,697 | 40.9 % | 35.3 % | 3,345,250 | 1,076 |
| 03-05 | 5,561,174 | 39.0 % | 36.8 % | 3,331,158 | 1,006 |
| 03-06 | 5,665,632 | 39.8 % | 35.8 % | 3,347,389 | 1,077 |
| 03-07 | 6,968,324 | 48.2 % | 33.2 % | 3,528,898 | 1,280 |
| **03-08** | **9,987,445** | **60.8 %** | 34.4 % | 3,834,084 | 1,297 |
| 03-09 | 5,919,258 | 42.1 % | 34.2 % | 3,366,753 | 1,042 |
| 03-10 | 5,057,614 | 37.4 % | 39.2 % | 3,107,747 | 917 |
| 03-11 | 5,490,514 | 38.6 % | 37.3 % | 3,305,754 | 1,008 |
| 03-12 | 5,486,567 | 38.1 % | 35.7 % | 3,337,505 | 1,044 |
| 03-13 | 5,754,683 | 38.1 % | 36.9 % | 3,489,972 | 1,011 |
| 03-14 | 5,521,955 | 36.7 % | 37.4 % | 3,437,524 | 986 |
| 03-15 | 5,406,266 | 38.2 % | 41.2 % | 3,278,100 | 954 |
| 03-16 | 5,545,476 | 38.6 % | 38.2 % | 3,347,743 | 889 |
| 03-17 | 5,894,116 | 40.8 % | 35.5 % | 3,429,057 | 993 |
| 03-18 | 5,841,441 | 40.0 % | 31.6 % | 3,438,506 | 1,125 |
| 03-19 | 5,939,683 | 39.5 % | 32.7 % | 3,525,739 | 1,024 |
| 03-20 | 6,164,089 | 41.3 % | 30.3 % | 3,549,884 | 1,123 |
| 03-21 | 6,193,169 | 42.2 % | 32.4 % | 3,511,044 | 1,133 |
| 03-22 | 5,848,628 | 38.8 % | 37.3 % | 3,511,238 | 971 |
| 03-23 | 5,660,956 | 38.9 % | 39.5 % | 3,402,577 | 999 |
| 03-24 | 5,565,964 | 39.2 % | 37.3 % | 3,330,924 | 983 |
| 03-25 | 5,476,869 | 37.9 % | 37.0 % | 3,333,844 | 1,028 |
| 03-26 | 6,266,770 | 42.4 % | 36.1 % | 3,545,113 | 1,106 |
| 03-27 | 6,482,241 | 43.4 % | 36.7 % | 3,603,777 | 1,109 |
| 03-28 | 5,891,723 | 39.5 % | 39.1 % | 3,508,459 | 1,034 |

Source: `out/extra.json` (`per_day`), built from `out/ingest/*.json` and `out/clean/*.json`. Clean rows rise on 8 March even though duplicates are removed, so the anomaly is not only duplicated copies. The 102.2 count is also high on 4 March (37,520 rows) and 8 March (39,591 rows), the two highest days.

## 2. MMSI validity

| MMSI pattern | Rows | Share of rows | Notes |
|---|---:|---:|---|
| 9 digits, first digit 2 to 7 | 165,672,691 | 99.6 % | the rule's keep set |
| 9 digits, first digit 1 | 408,617 | 0.25 % | 408,601 rows with prefix 111 (SAR aircraft, 11 MMSIs), labelled `Class A` |
| 4 digits (MMSI 5322 placeholder) | 225,009 | 0.14 % | one MMSI |
| 1 digit (MMSI 5) | 3,818 | 0.002 % | named "SKANTI UAIS 2000", Class A |
| 8 digits | 3 | 0.000 % | |
| 9 digits, prefix 00 or 99 (coast stations, AtoN) | 0 | 0 % | absent from the feed |

The four invalid groups sum to 637,447 rows, which is exactly the cleaning step's `filter_valid_mmsi` count.

Most frequent MIDs (first three digits of 9-digit MMSIs, share of the 166,081,308 rows with 9-digit MMSIs), with the country from the ITU MID list:

| MID | Rows | Share | Country |
|---:|---:|---:|---|
| 219 | 67,053,504 | 40.4 % | Denmark |
| 265 | 13,229,972 | 8.0 % | Sweden |
| 220 | 9,827,334 | 5.9 % | Denmark |
| 636 | 6,080,855 | 3.7 % | Liberia |
| 266 | 5,552,107 | 3.3 % | Sweden |
| 244 | 5,531,443 | 3.3 % | Netherlands |
| 538 | 4,989,684 | 3.0 % | Marshall Islands |
| 257 | 4,662,692 | 2.8 % | Norway |

`IMO` is `Unknown` (text) for 2,563 MMSIs at some point. Only 2 MMSIs carry two different real IMO numbers, so IMO changes are not a problem.

## 3. Time

### Inter-message gaps per vessel (ingest, 97,197,347 consecutive pairs with a positive gap)

| Quantile | Seconds |
|---|---:|
| p50 | 10 |
| p75 | 11 |
| p90 | 19 |
| p95 | 29 |
| p99 | 180 |
| p99.9 | 361 |

- 70.9 % of gaps are 1 to 10 s. 3.0 % are exactly 1 s. 0.048 % exceed 600 s and 0.0081 % exceed 3,600 s. No gap exceeds 2 days.
- Within clean voyages the largest gap is 600 s, so no voyage crosses the 10-minute split by construction (`clean_gap_gt600s = 0`).
- The log-binned distribution is in Figure 1 (`reports/figures/eda/01/01_gap_distribution.png`).

![Inter-message gaps per vessel](../../reports/figures/eda/01/01_gap_distribution.png)

### Duplicates and out-of-order rows

| Measure | Rows | Share of ingest rows |
|---|---:|---:|
| Same (MMSI, ts) as an earlier row, extra rows | 69,088,665 | 41.5 % |
| Exact duplicates over all 14 columns | 68,741,197 | 41.3 % |
| Adjacent in file order and identical | 52,898,374 | 31.8 % of adjacent pairs |
| Same key but different content (not exact) | about 347,000 | 0.2 % |
| Same key and different position (pairs) | 252,424 | 0.15 % |
| Same key, positions more than 100 m apart (pairs) | 2,019 | 0.001 % |

The cleaning step keeps the first row in file order for each (MMSI, ts). That is arbitrary when the content differs (Q2 below).

Out-of-order rows in file order: 0. Duplicate pairs with the same position, sog and cog are the typical case.

### Hour of day and day of week (UTC)

- Hour of day (ingest, all rows): lowest at 02 UTC (6,558,825 rows), highest at 17 UTC (7,318,318). The ratio is 1.12. The clean output follows the same shape (Figure 6).
- Day of week (ingest, Monday = 0): Mon 22.6 M, Tue 23.3 M, Wed 24.1 M, Thu 24.6 M, Fri 26.9 M, Sat 22.8 M, Sun 22.1 M. Friday is high mainly because of 8 March.

![Hour-of-day volume](../../reports/figures/eda/01/06_hour_of_day.png)

## 4. Kinematics

### SOG (ingest, 164,592,515 non-null rows)

| Value | Rows | Share of non-null SOG | Note |
|---|---:|---:|---|
| 0.0 kn | 59,666,099 | 36.3 % | stopped, moored, or not reporting motion |
| 0.1 to 1.0 kn | 10,030,645 | 6.1 % | |
| 10.5 to 11.8 kn | 1.02 to 1.19 M per 0.1-kn bin | | the mode of underway traffic |
| 102.2 kn | 303,156 | 0.18 % | "102.2 or more"; 0 rows at 102.3 |
| 50.1 to 102.1 kn | 68,215 | 0.04 % | |
| above 102.3 kn | 218 | 0.0001 % | maximum finite value 241.0 kn |

Sentinel checks on the 0.1-kn histogram: 102.3 (the "not available" code the cleaning rule names) occurs 0 times. 102.2 occurs 303,156 times. The cleaning rule `sog > 50` (`clean.py:111`) therefore covers all of them, and the explicit `abs(sog - 102.3) < 1e-3` branch is inert.

![SOG distribution](../../reports/figures/eda/01/02_sog_distribution.png)

### COG and heading

- **COG.** Null in 4.98 % of rows. Exactly 0.0 in 2,652,936 rows (1.68 % of non-null). 2,448,257 of these (92 %) are stopped vessels (SOG below 0.1 kn), and only 79,750 are moving (SOG of 3 kn or more). So COG = 0.0 is mostly "not meaningful when stopped", not a separate sentinel. COG of 360 or more occurs 0 times.
- **Heading.** Null in 11.70 % of rows. Heading 511 occurs 0 times: DMA writes missing heading as blank, so the rule at `clean.py:116` is inert for 511. Heading above 359 (other than 511) occurs 14 times. Heading exactly 0 occurs 525,100 times (0.36 % of non-null), of which 456,412 are on moving rows. The 1-degree bin at 0 has about 1.4 times the median bin count, so 0 is probably a default for some transponders, but this was not verified against the device types.
- **COG against heading.** For 87,164,053 rows with both valid, SOG of 3 kn or more: 0.37 % differ by more than 30 degrees and 0.13 % by more than 90 degrees.

### Implied speed between consecutive fixes (ingest, 97,197,347 pairs)

| Implied speed | Pairs | Share | Note |
|---|---:|---:|---|
| above 40 kn | 382,124 | 0.39 % | 234,712 (61.4 %) of these report SOG of 30 kn or less |
| above 100 kn | 94,310 | 0.10 % | |
| above 200 kn | 11,949 | 0.01 % | |

Of the pairs where both implied speed and SOG are valid, 2.08 % disagree by more than 10 kn. The cleaning step removes 439,514 rows with the rule "implied speed above 40 kn from the last kept fix" (`clean.py:129-182`). Its count differs from the 382,124 raw pairs because it judges each fix against the last kept fix.

In the clean output, consecutive kept fixes never exceed 40 kn (`clean_implied_gt_40kn = 0`), as designed. 783,165 pairs (0.82 %) are above 30 kn. The median absolute difference between implied speed and SOG is 0.25 kn, and 1.73 % of pairs differ by more than 10 kn.

### Acceleration and turn-rate tails (clean, 1-s to 600-s pairs)

The raw tails are dominated by sampling noise. Pairs 1 to 2 s apart with SOG rounded to 0.1 kn give accelerations above 6 kn/min, and COG changes of 6 degrees in 1 s give turn rates above 360 deg/min. The quantiles are therefore not usable as manoeuvre measures. The 99th percentile of |dCOG/dt| is 360 deg/min; the median is 2 deg/min. These numbers are kept in `out/summary.json` (`clean_kinematics`) and need resampling before use (Q12).

## 5. Space

- **Extent.** Occupied 0.01-degree cells span the full box (55.00 to 58.00 N, 10.30 to 13.00 E). Ingest has 46,372 occupied cells and the clean output has 41,273.
- **Concentration.** The top 1 % of occupied cells (464 cells) hold 49.9 % of ingest rows. The top 10 % hold 78.7 %. The busiest cell (57.71 N, 10.58 E, at Skagen) holds 5,491,814 rows, 3.3 % of the month. The other nine cells of the top ten lie at 55.0 to 57.7 N and 10.5 to 12.3 E (`space.top_cells_0p01` in `out/summary.json`).

![Message density](../../reports/figures/eda/01/03_density_heatmap.png)

- **Box edge.** 3.4 % of all rows lie in the outer 0.05-degree ring of the box. Vessels leaving the box are cut off, as the data card says (section 7), and this ring is where those cuts occur.
- **Land (proxy only).** The repository's vendored coastline is a set of simplified polylines, not polygons, so a true land test was not possible. On a 1-in-10 sample of 9,576,140 clean fixes, 0.61 % lie within 50 m of the polyline, 4.2 % within 200 m, and 33 % within 1 km. Most of the 50 m fixes are presumably in harbours. This is not a land test (Q11).

## 6. Ship type and navigation status

### Ship type (ingest rows)

| Ship type | Rows | Share |
|---|---:|---:|
| Cargo | 44,702,196 | 26.9 % |
| Fishing | 32,157,100 | 19.3 % |
| Tanker | 21,301,112 | 12.8 % |
| Passenger | 19,567,048 | 11.8 % |
| Pilot | 9,118,265 | 5.5 % |
| Tug | 6,110,608 | 3.7 % |
| Dredging | 5,749,207 | 3.5 % |
| Other | 5,455,482 | 3.3 % |
| Military | 5,223,516 | 3.1 % |
| HSC | 4,545,844 | 2.7 % |
| SAR | 4,025,863 | 2.4 % |
| Undefined | 3,253,357 | 2.0 % |

### Ship group after cleaning (`windows.py` mapping, 95,760,282 rows)

| Group | Rows | Share |
|---|---:|---:|
| fishing | 24,744,038 | 25.8 % |
| cargo | 20,233,504 | 21.1 % |
| tug_service | 17,936,072 | 18.7 % |
| other | 10,828,879 | 11.3 % |
| passenger | 10,498,040 | 11.0 % |
| tanker | 9,260,242 | 9.7 % |
| hsc | 2,259,507 | 2.4 % |

### Navigation status and speed

| Status | Ingest rows | Clean rows | Clean rows with SOG above 1 kn | Clean rows with SOG 0.0 kn |
|---|---:|---:|---:|---:|
| Under way using engine | 118,804,091 | 63,082,208 | 36,808,830 (58 %) | 21,750,449 (34.5 %) |
| Moored | 5,379,561 | 3,268,813 | 174,459 (5.3 %) | 2,814,035 (86 %) |
| At anchor | 1,532,259 | 794,070 | 22,124 (2.8 %) | 502,525 (63 %) |
| Engaged in fishing | 19,376,563 | 15,303,705 | 3,862,244 (25 %) | 10,538,436 (69 %) |
| Unknown value | 9,125,204 | 6,918,344 | 1,104,358 (16 %) | 4,460,869 (64 %) |

Ingest counts for "Moored" with SOG above 1 kn: 301,197 (5.6 %); "At anchor": 42,196 (2.8 %). Aground: 214 ingest rows, 122 clean rows.

## 7. Vessel concentration

| Measure | Ingest (2,844 MMSIs) | Clean (2,700 MMSIs) |
|---|---:|---:|
| Gini of messages per vessel | 0.63 | 0.66 |
| Top 1 % of vessels (29 ingest, 27 clean), share of rows | 11.5 % | 9.6 % |
| Top 10 % of vessels (285 ingest, 270 clean), share of rows | 52.4 % | 58.3 % |
| Bottom 50 % of vessels, share of rows | 11.3 % | not computed |
| Median messages per vessel | 26,640 | not computed |
| Median days on which a vessel appears | 4 of 28 | |

Ingest totals include the invalid MMSIs (the 5322 placeholder, MMSI 5 and the 11 prefix-111 MMSIs).

![Lorenz curve](../../reports/figures/eda/01/04_vessel_lorenz.png)

The busiest vessels are ferries, HSC craft and pilot boats. Ferry `M.F. OMOE` (MMSI 219005068) produces 1,094,755 ingest rows (38,563 on 2024-03-01 and 45,632 on its busiest day), against 11,336 clean rows on the same day. The busiest ferry keeps about 30 % of its rows after cleaning (month ratio 0.30), so cleaning removes most of its repeated messages.

### Static attributes within the month

| Attribute | MMSIs with more than one value | Comment |
|---|---:|---|
| ship_type (ignoring `Undefined`) | 13 | examples: 219000158 (SAR 81,507 rows, Military 1,168); 219000179 (Military 147,751 rows, Dredging 1) |
| ship_type (including `Undefined`) | 2,414 of 2,844 | `Undefined` is a placeholder present in static-less rows |
| length | 30 | examples: 132 vs 133 m, 169 vs 171 m, 24, 25 and 50 m, and 25 vs 177 m (219000179) |
| width | 28 | |
| name | 24 | |
| IMO (real numbers only) | 2 | `Unknown` is excluded |

## 8. Cleaning stage: what the project code removes

Counts from `clean_pipeline` summed over the 28 days (`out/summary.json`, `clean_report_sum`). The rules are at `src/aistraj/data/clean.py` (cited by function).

| Step | Rule | Rows removed | Share of input |
|---|---|---:|---:|
| `filter_mobile_type` | Class A only | 0 | 0 % |
| `filter_valid_mmsi` (`clean.py:53-65`) | 9 digits, first digit 2 to 7 | 637,447 | 0.38 % |
| `filter_valid_positions` (`clean.py:68`) | finite, in box, not (0, 0) | 0 | 0 % |
| `deduplicate` (`clean.py:89-97`) | exact copies, then first per (MMSI, ts) | 68,760,094 | 41.34 % |
| `nan_invalid_kinematics` (`clean.py:100-117`) | values nulled: SOG 326, heading 10, COG 0 | 0 rows (values only) | n/a |
| `drop_implied_speed_outliers` (`clean.py:129-182`) | implied speed above 40 kn | 439,514 | 0.26 % |
| `filter_short_voyages` (`clean.py:203-211`) | voyage span below 60 min | 712,801 | 0.43 % |
| **Output** | | **95,760,282** | **57.58 %** |

Voyages: 70,646 before the duration filter, 29,114 kept (median 689 minutes long; 1,818 fixes per voyage).

The check in the data card (637,447 + 68,760,094 + 439,514 + 712,801 = 70,549,856; 166,310,138 − 70,549,856 = 95,760,282) holds exactly.

![Cleaning removals](../../reports/figures/eda/01/05_cleaning_removals.png)

## 9. Day-level processing and the midnight boundary

`build_day` (`src/aistraj/data/pipeline.py:180-220`) reads one day file at a time, and cleaning splits voyages within that file (`clean.py:185-197`). A vessel that is transmitting across midnight therefore has two day-level voyages.

| Measure | Value |
|---|---:|
| Vessel-days (vessel with cleaned fixes on a day) | 21,880 |
| Vessel-days whose first fix is within 60 s of 00:00 UTC | 11,543 (52.8 %) |
| Vessel-days whose last fix is within 60 s of 24:00 UTC | 12,039 (55.0 %) |
| Consecutive day pairs for the same vessel | 16,951 |
| Pairs with a gap of 600 s or less across midnight | 14,438 (85.2 %) |
| Pairs with a gap of 120 s or less | 9,695 (57.2 %) |
| Gap across midnight, median / p90 | 22 s / 28,004 s |
| Candidate anchors (5-minute stride, voyage span of 60 min or more) | 4,215,215 |
| Anchors lost, estimate (12 per crossing: 6 history, 6 future) | 173,256 (4.1 %) |

The estimate is an upper bound: it assumes each crossing costs 12 anchors, but some of those anchors would fail the stationary filter anyway. The data card's window count of 1,113,614 is 26.4 % of the candidate anchors. The card says the stationary-window count is not recorded (section 7), so the split between that filter and the day cut cannot be checked from the files.

## 10. Split check (vessel hash)

Applying `vessel_split` (`src/aistraj/data/splits.py:127`, shares 0.70, 0.05, 0.10, 0.15) to the 2,700 distinct MMSIs in the clean output:

| Split | MMSIs in clean output | Vessels in the data card (windows) | Difference |
|---|---:|---:|---:|
| train | 1,908 | 1,808 | 100 |
| val_es | 112 | 106 | 6 |
| calib | 250 | 237 | 13 |
| test | 430 | 417 | 13 |
| total | 2,700 | 2,568 | 132 |

The windowed count is 94.6 to 97.0 % of the clean count in each split. This is consistent with the data card's count, although the windowed vessel list is not in the files, so the match is not exact. Shared vessels are zero by construction: each MMSI has one hash and so one split.

## Claims checked

| # | Claim (source) | Result | Evidence |
|---|---|---|---|
| 1 | Ingest kept 166,310,138 rows (data card §4) | CONFIRMED | sum of daily ingest row counts = 166,310,138 |
| 2 | Ingest read 451,740,487 rows (data card §4) | NOT TESTABLE | raw zips were deleted after ingest (`configs/download.yaml`); the CSVs were streamed from them and never stored |
| 3 | MMSI rule removes 637,447 rows (data card §4) | CONFIRMED | clean report sum = 637,447; equals the four invalid MMSI groups in section 2 |
| 4 | Positions: 0 rows removed (data card §4) | CONFIRMED | `filter_valid_positions` = 0; 100 % of ingest rows inside the box |
| 5 | Duplicates removed 68,760,094 = 41.3 % (data card §4) | CONFIRMED | report sum; 68,760,094 / 166,310,138 = 41.34 % |
| 6 | Implied-speed rule removes 439,514 rows (data card §4) | CONFIRMED | report sum |
| 7 | Short voyages 712,801; output 95,760,282; voyages 70,646 before and 29,114 after (data card §4) | CONFIRMED | report sums |
| 8 | Kinematic nulls: SOG 326, heading 10, COG 0 (data card §4) | CONFIRMED | `kinematics_nulled` sums |
| 9 | Check sum 70,549,856 (data card §4) | CONFIRMED | arithmetic on the report |
| 10 | "SOG equal to 102.3 set to NaN" (data card §4, `clean.py:111`) | REFUTED as a description of the feed | 0 rows at 102.3; 303,156 rows at 102.2 are removed by the 50 kn rule instead |
| 11 | COG ≥ 360 and heading 511 set to NaN (data card §4) | CONFIRMED that the rules are correct, but they are inert here | 0 rows with COG ≥ 360; 0 rows with heading 511 |
| 12 | "Base stations, AtoN and SAR transponders are dropped" by the Class A filter (report §4.2, ADR 0004) | PARTLY REFUTED | base stations and AtoN are absent (0 rows, prefixes 00 and 99). SAR-aircraft rows (prefix 111, 408,601 rows) are labelled Class A and are removed by the MMSI digit rule, not by the Class A filter |
| 13 | Vessels are Class A only (data card §3) | CONFIRMED | `mobile_type` = `Class A` for 166,310,138 of 166,310,138 rows |
| 14 | MMSI is nine digits, first digit 2 to 7 (data card §3) | CONFIRMED for the rule | the rule removes exactly the 637,447 rows outside the pattern; 9-digit MMSIs with first digit 8 or 9 occur 0 times |
| 15 | Traffic mix is commercial-heavy (report §2.3, §4.2; data card §7) | REFUTED in the strict sense | cargo + tanker + passenger + HSC = 44.1 % of clean rows; fishing + tug_service = 44.6 %; fishing is the largest group (25.8 %) |
| 16 | Timestamps are UTC; day boundaries depend on it (data card §7) | NOT TESTABLE against the DMA spec | 100 % of rows fall in the UTC day of their file, consistent with a UTC partition, but a local clock would also be consistent (Q13, open question 1) |
| 17 | ADR 0004: 27.3 % exact consecutive duplicates, "a lower bound" (ADR 0004, data card §7) | CONSISTENT, not refuted | 31.8 % of adjacent pairs are exact copies in March 2024; the all-column rate is 41.3 %. The 27.3 % was measured on another slice and is described as a lower bound |
| 18 | Stationary windows dropped, count not recorded (data card §7) | NOT TESTABLE at window level | 4,215,215 candidate anchors vs 1,113,614 windows (26.4 % kept); the split between the stationary rule and the day cut is unknown |
| 19 | 2,568 vessels, zero shared between splits (data card §5, report §4.5) | PARTLY CONFIRMED | 2,700 clean MMSIs; hash split gives 1,908 / 112 / 250 / 430 against the card's 1,808 / 106 / 237 / 417; zero shared by construction |
| 20 | "other" is 3.0 to 8.1 % of windows (data card §7) | NOT TESTABLE at window level | `other` is 11.3 % of clean rows; it groups `Undefined`, `Military`, `Pleasure`, `Sailing`, `Reserved` and others |
| 21 | Dup rate 41.3 % differs from ADR 0004's 27.3 % "for reasons not known" (report §4.3) | EXPLAINED in part | adjacent-only exact rate 31.8 %; non-adjacent exact duplicates make up the remaining 9.5 points |

## Quirks not handled by the pipeline (ranked by impact)

Impact is judged on rows or vessels touched and on what the models would learn. Each entry has a concrete fix.

**Q1. Voyages and windows are cut at 00:00 UTC (high).** 85 % of consecutive day pairs for the same vessel (14,438 of 16,951) are one voyage split in two. About 173,000 anchors (4.1 %) are lost, and the first and last 30 minutes of each day have truncated history or future. The implied-speed reference also resets at midnight.
- Where: `src/aistraj/data/pipeline.py:206-220` (one day at a time) and `src/aistraj/data/clean.py:185-197` (voyages split within the file).
- Fix: build voyages over the whole period, sorting by MMSI across day files, or read each day with a 30-minute overlap from its neighbours and drop the overlap after windowing.

**Q2. Same-timestamp conflicts are resolved by file order (high for position, low for volume).** About 347,000 rows share (MMSI, ts) with different content, and 2,019 pairs are more than 100 m apart. `clean.py:96-97` keeps the first row in file order, which is arbitrary.
- Fix: keep the row whose position is closest to the vessel's predicted position (or the median of the group), and count these conflicts per day.

**Q3. The 8 March burst is not detected (high for that day).** The day has 9,987,445 rows (median 5,716,790), 60.8 % exact duplicates (median 39.5 %), and 4.3 M excess rows. Nothing in `build_period` or `clean_pipeline` flags it.
- Fix: add a per-day check of row count and duplicate share to `build_period`, and quarantine any day outside a 3-sigma band, or record the day as a known anomaly in the data card.

**Q4. SOG 0.0 while under way, and SOG above 1 kn while moored (high).** 34.5 % of clean "Under way using engine" rows report 0.0 kn (21.75 M rows), and 5.3 % of clean "Moored" rows report more than 1 kn. Windows keep only anchors whose history has median SOG at least 1 kn (`windows.py:154`), so SOG errors decide which windows exist.
- Fix: derive a motion flag from the positions (implied speed over the history), use SOG only as a feature, and add a disagreement flag for nav status against SOG and position.

**Q5. Ship type is a per-row placeholder (medium-high).** 85 % of MMSIs have an `Undefined` record at some time, and `Undefined` is 2.0 % of ingest rows. The window's ship group comes from the anchor row (`windows.py:64`, `ship_group`), so a window can be labelled `other` for an otherwise identifiable vessel. `other` is 11.3 % of clean rows. The Mondrian conditional-coverage groups (ADR 0029) use these labels.
- Fix: assign each MMSI one modal ship type over the month, ignoring `Undefined`, and use the per-row value only as a fallback.

**Q6. Concentration of messages (medium).** The top 10 % of vessels produce 52.4 % of raw rows (58.3 % after cleaning), and the busiest ferry produces 1.09 M rows. Training is not weighted by vessel, so ferries and HSC craft dominate the loss.
- Fix: weight training windows by 1 over the number of windows per vessel, or cap windows per vessel, and report per-vessel results alongside the window-level ones.

**Q7. The 50-kn rule and the 102.3 branch are inert, and the MMSI rule does the work (medium, documentation).** `clean.py:111` names 102.3, which never occurs. 102.2 values (303,156 rows) are removed by the 50 kn threshold, but on 1 and 8 March 99.2 % and 99.6 % of the rows above 50 kn are removed by the MMSI and position rules before the threshold runs (1,390 to 11 rows on 2024-03-01; 46,662 to 196 rows on 2024-03-08). Similarly, the COG-360 and heading-511 rules (`clean.py:114`, `116`) never fire.
- Fix: replace the 102.3 branch with an explicit 102.2 rule, document that the MMSI rule removes most of these rows, and correct the data card's cleaning description.

**Q8. Invalid MMSIs are described as a Class A issue (medium, documentation).** 408,601 rows of SAR aircraft (prefix 111, plus 16 other rows with first digit 1) and the 225,009-row placeholder MMSI 5322 are labelled Class A. The report and ADR 0004 attribute their removal to the Class A filter. This is a documentation error with no effect on the data, since the MMSI rule removes them.
- Fix: correct report §4.2 and ADR 0004 to name the MMSI rule.

**Q9. Heading 0 and heading nulls (medium, only if heading is used).** Heading is null in 11.7 % of rows. Heading exactly 0 occurs 525,100 times, 456,412 of them on moving rows, about 1.4 times the median 1-degree bin. `clean.py:116` keeps 0. The model currently uses COG, so this matters only for heading features.
- Fix: before using heading, measure the agreement between heading 0 and COG on the same rows. If it is poor, treat heading 0 as missing.

**Q10. Box-edge truncation (medium).** 3.4 % of rows lie within 0.05 degrees of the box edge. Crossing vessels get artificial endpoints there, so their windows have truncated futures or histories. The data card states this as a limitation (section 7) but nothing removes such windows.
- Fix: keep a buffer ring of about 0.1 degrees when filtering, and drop windows whose history or future leaves the box.

**Q11. Land is not tested (unknown).** 0.61 % of sampled clean fixes are within 50 m of the vendored coastline polyline, and 4.2 % within 200 m. A polyline cannot say whether a fix is on land, and the repository has no land polygon.
- Fix: add a land mask (Natural Earth 10 m or GSHHG polygons) to the audit, flag fixes on land and in harbours, and report the counts.

**Q12. Acceleration and turn-rate tails are noise at short gaps (low for the pipeline, high if used as features).** Pairs 1 to 2 s apart give accelerations above 6 kn/min and turn rates above 360 deg/min because of SOG and COG rounding.
- Fix: compute acceleration and turn rate only on pairs at least 10 s apart, or on the 1-minute grid after resampling.

**Q13. Clock and time zone (open, high if wrong).** Every row falls in the UTC day of its file, so the partition is on the same clock as the timestamps, but the clock might be local time. An offset of one hour would move about 4 % of rows (one hour of traffic is 1/24 of the month) across each day boundary.
- Fix: confirm the timestamp clock against the DMA specification or a known event (research note 01, section 5, item 10).

## Open questions

1. Are DMA timestamps UTC or local time (Q13)? The answer decides where the day boundaries fall.
2. What caused the 8 March burst, and the elevated duplicate rates on 7 March (48 %), 26 to 27 March (42 to 43 %) and 4 March? Receiver network changes or a feed fault would explain them, but the files do not say.
3. Is the 27.3 % of ADR 0004 a lower bound of the adjacent duplicate rate on the full feed? Our March value is 31.8 %, which is consistent with a lower bound on another slice.
4. How many candidate anchors does the 1-kn median-SOG rule drop? The card does not record it. Our candidate count (4,215,215) against 1,113,614 windows implies 74 % are dropped in total, but the split between the rules is unknown.
5. Does a land-polygon test change the picture for the 50 m coastline fixes (Q11)? The polyline gives only a proxy.
6. The raw CSV row count (451,740,487) and the non-Class-A removal count cannot be checked because the raw files are deleted.

## Appendix: scripts and outputs

Scratch scripts (not committed; they are the exact code behind the numbers), in `/tmp/claude-0/s/214614274004/scratchpad/eda1/`:

- `common.py`: paths, memory helper, Haversine.
- `s1_ingest_profile.py`: per-day profile of the ingest files (nulls, MMSI structure, SOG and COG/heading histograms, gaps, implied speed, exact duplicates, grid). Writes `out/ingest/<day>.json`, `.npz` and `_attr.parquet`. Run one day per process: `uv run python s1_ingest_profile.py 2024-03-08`.
- `s2_clean_stage.py` and `run_s2.sh`: runs the project's `clean_pipeline` on MMSI shards and profiles the output (nav status, ship group, voyages, day-boundary first and last fixes, coastline proxy, conflicting duplicates). Writes `out/clean/<day>.json` and `.npz`.
- `s3_aggregate.py`: month-level aggregation, the cleaning report sums, the vessel-split check and the boundary effect. Writes `out/summary.json`.
- `s5_extra.py`: per-day table, COG and heading checks while moving, top vessels, candidate-anchor count. Writes `out/extra.json`.
- `s6_extra2.py`: consecutive exact duplicates, IMO, MID totals and box-edge share. Writes `out/extra2.json`.
- `s4_figures.py`: the six figures in `reports/figures/eda/01/`.

Figures (all under 300 KB):

- `reports/figures/eda/01/01_gap_distribution.png` (48 KB)
- `reports/figures/eda/01/02_sog_distribution.png` (39 KB)
- `reports/figures/eda/01/03_density_heatmap.png` (174 KB)
- `reports/figures/eda/01/04_vessel_lorenz.png` (41 KB)
- `reports/figures/eda/01/05_cleaning_removals.png` (50 KB)
- `reports/figures/eda/01/06_hour_of_day.png` (48 KB)

Not run: no window build, no model code, no Modal or other paid service, no land polygon test, and no check of the DMA specification or of timestamp units.
