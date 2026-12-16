# 0043. No voyage stitching across day boundaries

- Status: Accepted
- Date: 2026-12-16

## Context

The pipeline builds one day at a time ([ADR 0018](0018-per-day-pipeline-and-output-layout.md)). `build_day` in `src/aistraj/data/pipeline.py`
reads one daily parquet, runs `clean_pipeline`, `resample_all` and `make_windows_and_drops`,
and caches the result. Nothing carries state from one day to the next, so a voyage that crosses
midnight UTC is cut into two voyages at the boundary. The pipeline docstring states this as a
simplification.

The cut has a cost. A window that would span midnight is not built, and the fragments on either
side are shorter, so some are removed by the 60-minute short-voyage rule (`filter_short_voyages`).
This ADR records whether the cost is large enough to change the build, and what we do instead.

Measured on 2024-03-01 and 2024-03-02 with the real cleaning, resampling and windowing code:

- Built day by day: 70,260 windows from 1,944 voyage IDs (the two days added).
- Built as one joined input: 71,728 windows from 1,430 voyages.
- About 547 of the 1,430 joined voyages on 1-2 March span midnight (median span 2,877 min). The day-wise build cuts all of them.
- The joined build gives 1,468 more windows (2.1 %). The same comparison for 2024-03-02 and
  2024-03-03 gives 1,502 more (2.0 %), from 76,629 to 78,131.
- The per-day voyage IDs are not comparable with the joined count, because a voyage that
  continues across midnight is one ID in the joined build and two in the day-wise build.

Voyage IDs stay per-day under the cut, so a window is never built across the boundary and no
window spans two days.

## Options considered

Links are to the code and docs that each option touches.

1. **Stitch voyages across midnight.** Carry a voyage's state into the next day's build. This
   needs a carry-over file per vessel, a more complicated resume (a finished day depends on the
   previous one), and a change to the cache key. It gains about 2 % windows.
2. **Keep the per-day cut and document it** (chosen). No change to the build, the cache or the
   results already produced. The cost is quantified here.
3. **Build the whole period in memory.** Rejected in ADR 0018 on memory grounds.

## Decision

Keep the per-day cut. Do not stitch voyages across day boundaries. State the cut in the data
card (section 7) and in the report's data section (4.3 / 4.4), with the measured 2 % figure.

## Why

The gain (about 2 % of windows) is small and mostly comes from fragments that the short-voyage
rule would also discard. The stitched build would need carry-over state and a new resume path,
which adds risk to a build that is already reproducible from the cache. Every window must lie
inside one split's day range anyway ([ADR 0018](0018-per-day-pipeline-and-output-layout.md)), so the splits are unaffected.

## Consequences

- Windows that would cross midnight UTC are absent from the data. Their share is about 2 % of
  windows in the two days measured (2.0-2.1 %). The effect on the test results has not been
  measured. The
  headline results are not reported as stitched.
- The cut point depends on the UTC day, so the day boundary assumption (data card, section 7,
  time zone) also governs where the cut falls.
- If a later result depends on whole voyages, this ADR must be superseded, and the build changed
  with a new cache key.
