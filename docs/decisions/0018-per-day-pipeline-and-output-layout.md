# 0018. Per-day pipeline and output layout

- Status: Accepted
- Date: 2026-12-13

## Context

A DMA day has between 5.6 and 10 million fixes after the ingest filter (pilot days 5.6 to
7.0 M, 2024-03-08 10.0 M). `docs/environment.md` budgets peak RAM for processing at about
4 GB, with no swap. ADR 0004 cleaning, ADR 0005 resampling, ADR 0006 windowing and ADR 0008
splits each exist as separate functions, but nothing turned a day of parquet into the four
split datasets. A 28-day period cannot be held in memory at once. The pipeline must also be
re-runnable, so that a finished day is never recomputed.

Measured in this session with `scripts/build_dataset.py` and direct runs of the day function:

- 2024-03-01 (5.7 M fixes), whole day in one step: peak RSS 2.7 GB. Reading the day costs
  1.2 GB at peak. The implied-speed filter takes about 2 s, so it needs no vectorisation.
  Clean, resample and windows together take about 15 s per day.
- 2024-03-08 (10.0 M fixes), whole day in one step: peak RSS 4.37 GB, above the 4 GB budget.

## Options considered

Splitting a day:

1. **Whole period in memory.** Simple, but the 28-day main period would need well over the
   4 GB budget. Rejected.
2. **Per-day processing with a per-day cache** (chosen as the unit of work). Bounded memory,
   resumable, and each day is one unit. Voyages crossing midnight are cut at the day boundary.
3. **Per-voyage streaming across days.** Keeps voyages whole across midnight, but it needs a
   carry-over state between days and a more complicated resume. The gain is small because
   every window must lie inside one split's day range anyway.
4. **Shards of MMSIs within a day** (chosen for memory). Cleaning, resampling and windowing
   all work per vessel (dedup on `(mmsi, ts)`, the implied-speed walk, voyage splits), so a
   day split by `mmsi % SHARDS` gives the same windows. Measured on 2024-03-07: four shards
   reproduce the unsharded arrays exactly after sorting both by `(mmsi, t0)`. Changing the
   deduplication step in `clean.py` to shrink memory was considered and rejected, because that
   module is not part of this change and sharding gives a larger saving.

Shard count. Peak RSS on 2024-03-08 was 4.37 GB unsharded, 3.54 GB with 4 shards and 3.16 GB
with 8 shards. The remaining peak is mostly the Arrow read of the whole day (1.27 GB at 10 M
fixes). Eight shards were chosen.

Worker process model:

- **Fresh spawned process per day** (chosen). Within one process the peak grew by about 0.9 GB
  over seven days, because the allocator keeps memory between days. A fresh process per day
  keeps each day near its own peak.
- **One long-lived process.** Smaller start-up cost, but the peak grows with each day.

Parallel days: the default is **one worker**. Two workers at the measured per-day peak would
reach about 5 to 6 GB, above the 4 GB budget. A day takes about 15 s, so the 28-day main
period takes about 8 minutes serially, which does not justify the memory.

Output layout: pilot and main share a config hash (the day ranges are part of the config, but
the windows of a day are not), so each period writes to its own directory.

## Decision

- Process one day at a time. Read the needed columns as Arrow, with the three text columns
  dictionary-encoded. Split the day into `SHARDS = 8` MMSI groups (`mmsi % SHARDS`). For each
  shard run `clean_pipeline`, `resample_all` and `make_windows`. Merge the shards and order the
  windows by `(mmsi, t0)`, so the output does not depend on the shard count. Then run
  `assign_split` for each period.
- Cache each day under `data/interim/windows/<config_hash>/<day>.npz`, with one split label
  array per period, plus `<day>.json` (clean report, window counts, timings, peak RSS, shard
  count). The JSON is written last and is the completion marker.
- Run every day in a fresh spawned process (`maxtasksperchild=1`).
- Default to one worker. `--workers` allows more.
- Write the split files under `data/processed/<config_hash>/<period>/{train,val_es,calib,test}.npz`
  with `meta.json`. Each split is a zip of `.npy` members written one array at a time, so the
  split files never sit whole in memory.
- Prefix voyage ids with the day (`2024-03-01/<mmsi>_<k>`), because the per-day counter
  restarts at 0.
- Run `check_no_leakage` over every window before any split file is written.
- Publish sanity numbers in `meta.json`: window and vessel counts, median SOG, ship-group
  shares, and the constant-velocity error at +10, +20 and +30 min as mean and median.

## Why

- Bounded memory is the only way the main period fits the budget. Sharding by vessel is exact,
  because no step crosses a vessel boundary, and it caps the peak at about one shard plus the
  day's Arrow buffers.
- Caching by config hash gives resumability and invalidates the cache when the config changes
  (`CLAUDE.md`, section g). A code change that keeps the config but changes the output does not
  invalidate it. The window ordering change made after the first pilot run was handled by
  deleting the pilot cache once. Such changes need the same care.
- The midnight cut is a small, measurable loss: a window lies inside one split's day range, so
  only windows that would have crossed midnight are affected. The clean report records the
  voyages.
- The constant-velocity mean is dominated by manoeuvring windows. Reporting the median next to
  it shows that the typical error (about 100 m at +10 min on the pilot, median) is in line with
  expectation, and that the tail is in the data. The frame was checked against a lat/lon
  constant-velocity calculation: the two agree to within 1 m.

## Consequences

- Measured peak RSS per day (one fresh process per day, 8 shards): 1.95 to 2.49 GB on the
  pilot days 2024-03-01 to 03-07, and 3.16 GB on 2024-03-08 (10.0 M fixes). The budget is
  4 GB, so 2024-03-08 is the closest day measured. A day well above 10 M fixes would need a
  batch-wise read of the Parquet file or more shards. Neither is needed for the measured days.
- The main build runs one day at a time, so it stays under the budget. Two workers would not.
- Voyages crossing midnight UTC become two voyages. Any change to this rule needs a new ADR.
- The cache is 30 to 43 MB per pilot day (243 MB for the seven days). The pilot split files
  are 113 MB in total.
- A split file is identified by its config hash and period, so a result must cite both.
- The DMA day boundary assumes UTC (ADR 0003). The pilot checks it: every fix of the nine
  downloaded days falls inside its UTC day.
