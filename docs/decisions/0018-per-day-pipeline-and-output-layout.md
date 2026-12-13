# 0018. Per-day pipeline and output layout

- Status: Accepted
- Date: 2026-12-13

## Context

A DMA day has about 5.7 million fixes after the ingest filter (`docs/environment.md`
budgets peak RAM for processing at about 4 GB, with no swap). ADR 0004 cleaning,
ADR 0005 resampling, ADR 0006 windowing and ADR 0008 splits had each been merged as separate
functions, but nothing turned a day of parquet into the four split datasets. A period of 28
days cannot be held in memory at once. The pipeline must also be re-runnable, so that a
finished day is never recomputed.

Measured on 2024-03-01 (one process, 12 columns read): peak RSS 2.7 GB, almost all of it in
`deduplicate`. Reading the day costs 1.2 GB at peak. The implied-speed filter takes about 2 s,
so it needs no vectorisation. Clean, resample and windows together take about 15 s per day.

## Options considered

1. **Whole period in memory.** Simple, but the 28-day main period would need well over
   the 4 GB budget. Rejected.
2. **Per-day processing with a per-day cache** (chosen). Bounded memory, resumable, and each
   day is one unit of work. Voyages crossing midnight are cut at the day boundary.
3. **Per-voyage streaming across days.** Keeps voyages whole across midnight, but it needs
   a carry-over state between days and a more complicated resume. The gain is small because
   every window must lie inside one split's day range anyway.
4. **Parallel days in one process (threads).** Shares memory, but the peak of several days at
   once exceeds the budget.

Worker process model:

- **Fresh spawned process per day** (chosen). Measured: within one process the peak grew by
  about 0.9 GB over seven days because the allocator keeps memory between days. A fresh
  process per day keeps each day near its own peak.
- **One long-lived process.** Smaller start-up cost, but the peak grows with each day.

Parallel days: the default is **one worker**. Two workers would reach about 5.4 GB at the
measured per-day peak, above the 4 GB budget. A day takes about 15 s, so the 28-day main
period takes about 8 minutes serially, which does not justify the memory.

Output layout: pilot and main share a config hash (their day ranges are part of the
config, but the windows are not), so each period writes to its own directory.

- Cache: `data/interim/windows/<config_hash>/<day>.npz` plus `<day>.json`, where the JSON
  holds the clean report, window counts and timings, and is written last as the completion
  marker. The npz carries one split label array per period.
- Output: `data/processed/<config_hash>/<period>/{train,val_es,calib,test}.npz` and
  `meta.json`.

## Decision

- Process one day at a time: read the needed columns, `clean_pipeline`, `resample_all`,
  `make_windows`, then `assign_split` for each period. Each day is cached by config hash.
- Read the three text columns as dictionary-encoded (categorical). The per-day text cost
  falls, though the peak is set by `deduplicate` and not by the reader.
- Run every day in a fresh spawned process (`maxtasksperchild=1`).
- Default to one worker. Flag `--workers` allows more, and the measured peak is recorded.
- Write each split as a zip of `.npy` members, one array at a time, so the split files never
  sit whole in memory.
- Prefix voyage ids with the day (`2024-03-01/<mmsi>_<k>`), because the per-day counter
  restarts at 0.
- Run `check_no_leakage` over every window before any split file is written.
- Publish sanity numbers in `meta.json`: window and vessel counts, median SOG, ship-group
  shares, and the constant-velocity error at +10, +20 and +30 min, as mean and median.

## Why

- Bounded memory is the only way the main period fits the budget. Caching by config hash
  gives resumability and makes a config change invalidate the cache automatically (`CLAUDE.md`,
  section g).
- The midnight cut is a small, measurable loss: a window lies inside one split's day range,
  so only windows that would have crossed midnight are affected. Each day's clean report
  records the voyages.
- The constant-velocity mean is dominated by manoeuvring windows. Reporting the median next
  to it shows that the typical error (about 100 m at +10 min on the pilot) matches the
  expectation, and that the tail is data, not a frame error. The frame was checked against a
  lat/lon constant-velocity calculation: the two agree to within 1 m.

## Consequences

- Peak RAM is about 2.6 to 3.2 GB per day process (measured on pilot days 2024-03-02 to
  03-07). The main build runs one day at a time, so it stays under the 4 GB budget. Two
  workers would not.
- Voyages crossing midnight UTC become two voyages. Any change to this rule needs a new ADR.
- The cache is about 30 MB per day, and the split files for the pilot are about 115 MB. The
  main period is expected to take about 0.85 GB of cache and about 0.45 GB of split
  files (scaled from the pilot).
- A split file is identified by its config hash and period, so a result must cite both.
- The DMA day boundary assumes UTC (ADR 0003). That is still unverified, and the pilot
  checks it only indirectly through the window counts per day.
