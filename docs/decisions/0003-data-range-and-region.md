# 0003. Data range and region

- Status: Accepted
- Date: 2026-12-13

## Context

The container has 4 vCPU, 15 GiB RAM, no swap and about 58 GB of free disk
(`docs/environment.md`). The raw AIS budget is at most 20 GB on disk, and data
processing must stay under about 4 GB peak RAM. A full year of DMA data is far
beyond that: the daily archives are about 641 MB compressed (median, 2024-2026) and
expand to about 6.5 GB of CSV per day (observed for 2026-06-26), with roughly
36-37 million rows per day (estimate). Research note 01 (sections 1 and 7) records
that daily files exist from 2024-03-01, while the 2024-01 and 2024-02 monthly archives
are about 17 GB each. The direct HTTPS host fails TLS from this container, so downloads
use the plain-HTTP S3 listing (`docs/environment.md`).

The TrAISformer paper used DMA data from 2019 Q1 in the box 55.5-58.0 N, 10.3-13.0 E
(research note 02, section 1; research note 01, section 4a). Using the same box keeps
our numbers comparable with that work. That box does not reach the southern part of the
Øresund, which is one of the busiest Danish straits.

## Options considered

1. **Whole country, one month or more.** Full coverage of Danish waters. About
   36-37 million rows per day before filtering (estimate) on 4 vCPU. Processing the
   whole country was not budgeted in `docs/environment.md`. Source: <https://www.dma.dk/safety-at-sea/navigational-information/ais-data>
2. **TrAISformer box exactly (55.5-58.0 N, 10.3-13.0 E).** Comparable with the published
   TrAISformer region. Misses the southern Øresund. Source:
   <https://arxiv.org/html/2109.03958v4>
3. **Extended TrAISformer box (55.0-58.0 N, 10.3-13.0 E).** Same as option 2 with the
   southern edge moved south to 55.0 N, so the whole Øresund is inside.
4. **Denmark-wide box that includes the Baltic.** Used by arXiv 2509.18109 for DMA
   data. That paper reports position errors it attributes to GPS jamming in the Baltic
   (research note 01, section 5). Source: <https://arxiv.org/html/2509.18109v1>

Date options: 2019 Q1 (the TrAISformer period) exists only as monthly archives, which
are large to stream. January 2025 has daily files and is used by arXiv 2509.18109. March
2024 is the first month with daily files.

## Decision

Region: **lat 55.0-58.0 N, lon 10.3-13.0 E** (option 3). Dates: **pilot 2024-03-01 to
2024-03-07** for pipeline development; **main 2024-03-01 to 2024-03-28** (28 days).

Each day is streamed from its zip. A bounding-box filter is applied early, the result
is written as a per-day filtered parquet file, and the zip is deleted after the day
succeeds (disk budget 20 GB). Runs are resumable: a done-marker per day, and the
SHA-256 of each zip recorded in `data/raw/manifest.json`.

## Why

- The box extension costs little and covers the whole Øresund. Every position in the
  TrAISformer box is also in our region.
- March 2024 is the first month with daily files. Streaming one day at a time keeps peak
  RAM and disk inside the budgets, and avoids the 17 GB monthly archives.
- Four full weeks give 28 days for the day-based splits in ADR 0008.
- We trade comparability in time for feasibility. Our results are for 2024, not 2019,
  and the 2026 message volume is about 4-5 times the 2019 volume (research note 01,
  section 1; the reason is unknown).

## Consequences

- Our numbers are not directly comparable with TrAISformer's published numbers. The
  report must say so, and must cite the 2019 period as the source of the box, not of the
  data.
- Day files are the unit of processing. Day boundaries depend on the timestamp time zone,
  which is **unverified**. The pipeline assumes UTC until a known event shows otherwise
  (research note 01, section 5, item 10). This is checked in the pilot.
- Before the main run, check that the 2024-03 daily files are complete and time-sorted.
  Research note 01 checked only the bucket listing.
- The DMA conditions-of-use page returned HTTP 404 when fetched (research note 01,
  section 3). Read the licence text before any redistribution. Raw data and processed
  tracks are never committed (`CLAUDE.md`, section c).
- Re-probe both HTTP and HTTPS at the start of the data phase (`docs/environment.md`).
