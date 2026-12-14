# 0030. Traffic density: neighbouring vessels around each window anchor

- Status: Accepted
- Date: 2026-12-14

## Context

Audit item 5 asks for a "busy waters" breakdown. Errors should be reported by how many other
vessels were near the window's anchor when it was made, so a model's skill in dense traffic
can be compared with its skill in open water. The count must use the same raw data as the
windows. It must not depend on which vessels happen to have windows, because a window is only
made for a vessel that is moving at least 1 kn over its history (`min_median_sog_kn`, ADR 0006).
Counting only window-holding vessels would drop the stationary ships that make a harbour busy.

The inputs are the daily cleaned fixes in `data/interim/daily/YYYY-MM-DD.parquet` (Class A,
bounding box 55-58 N, 10.3-13 E, ADR 0004) and the split files written from them. Timestamps
are UTC. Window anchors `t0` are int64 nanoseconds and fall on whole minutes (ADR 0005).

The study area is about 3 degrees of latitude by 2.7 degrees of longitude. The pipeline
measures distances on the sphere with `haversine_m` in `src/aistraj/geo.py`, with radius
6371008.8 m.

## Options considered

1. **Local equirectangular projection with one reference point for the whole box, then a 2-D
   tree.** Rejected. Measured on this box with `latlon_to_local`, the worst error for a pair of
   points 10 km apart is 4.5 %, because the east scale changes with latitude across the box.
   That fails the "under 1 % within 10 km" bar.
2. **Equirectangular projection re-centred on each query point.** Accurate (0.35 % worst case
   at 10 km, measured). It needs a new projection per query and a new tree for each one, which
   is slower and harder to read than option 3 for no gain.
3. **Unit-vector embedding and a chord-length `cKDTree`** (`scipy.spatial.cKDTree`, already a
   dependency in `pyproject.toml`: <https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html>).
   Each position is mapped to the unit sphere. A great-circle distance `d` on the sphere of
   radius R is a chord `2 R sin(d / 2R)`. The tree therefore returns exactly the distances that
   `haversine_m` gives, with no projection error. Chosen.
4. **Haversine `BallTree`** (scikit-learn, <https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.BallTree.html>).
   Exact too, but scikit-learn is not in `uv.lock`. Adding a dependency for one query is not
   justified.
5. **Grid buckets in numpy.** Works, but means hand-written cell logic at the 5 km scale and at
   the edges of cells, which is easy to get wrong. Rejected in favour of a library tree.
6. **Brute-force pairwise distances.** About 10^6 windows times about 10^4 vessels per minute.
   Too slow for the full build.

Neighbour set and snapshot:

- **A. All vessels in the daily files** (chosen): every MMSI with a fix in the window counts,
  including ships that never produce a window.
- **B. Only vessels that have windows.** Rejected: stationary ships would be missing, and so
  would the count in a harbour approach.
- **C. Last fix in `[t0 - 2 min, t0]`, per vessel** (chosen, from the brief). A fix older than
  two minutes describes a position the vessel has since left, so it is stale. The window is
  closed on both ends, so a fix exactly two minutes old counts.

Density measure and bins:

- Default breakdown measure: `n_5km`, the number of other vessels within 5 km.
- Bins (chosen): **low** 0-2, **medium** 3-9, **high** 10 or more. These are the bins given in
  the brief.
- Alternative considered: bins from pilot quantiles. Not adopted; see Why.

## Decision

For each window, the neighbour snapshot at its anchor time `t0` is the last fix of every other
MMSI in `[t0 - 120 s, t0]` from the daily files. The window's own MMSI is excluded. Distances are
great-circle distances on the sphere (`haversine_m` model), computed with a chord-length
`cKDTree` over unit vectors. Outputs per window are `n_1km`, `n_2nm` (3704 m), `n_5km` and
`nn_dist_m` (NaN when no other vessel is within 20 km). The `density_bin` for breakdowns is
computed from `n_5km` with the bins low 0-2, medium 3-9 and high 10 or more.

Implementation: `src/aistraj/data/density.py`, run by `scripts/compute_density.py`. Snapshots are
built per distinct anchor time within each UTC day. The previous day's last 120 s are read for
anchors just after midnight.

## Why

- The chord-length tree is exact for the distance model the pipeline already uses, so there is
  no second definition of "near" to keep in step with `haversine_m`. Its results are checked
  against a brute-force `haversine_m` count on the committed sample in
  `tests/test_density.py::test_matches_brute_force_on_committed_sample`.
- Using all vessels in the daily files (not only those with windows) is what "traffic" means.
  It also means the count does not change when the windowing filter changes.
- The two-minute bound keeps the count to vessels that are where the fix says they are. The
  AIS reporting interval for a moving Class A vessel is seconds, so two minutes leaves room
  for missed messages without counting vessels that have left.
- The bins keep the traffic categories of the brief. On the pilot test split (15,394 windows,
  2024-03-06 and 2024-03-07):

  | Quantile of `n_5km` | 10 % | 25 % | 50 % | 75 % | 90 % | 99 % |
  |---|---|---|---|---|---|---|
  | value | 0 | 0 | 1 | 3 | 8 | 33 |

  Bin shares: low 68.9 % (10,605 windows), medium 22.1 % (3,407), high 9.0 % (1,382). The
  high bin is just under the 10 % guideline in the brief. It still has 1,382 windows, enough
  for stable error statistics. Moving its edge to 8 would tune the bins on the test split
  itself, so the edges stay as the brief set them. The full build must check the shares again.
- Peak memory was measured, so no split needs to be loaded whole. `compute_density` reads only
  the four arrays it uses from each `.npz` and processes one UTC day at a time.

## Consequences

- Measured on the pilot (this machine, 4 cores): `train` 105,904 windows in 5.3 s, `val_es`
  2,949 in 1.1 s, `calib` 3,767 in 1.0 s, `test` 15,394 in 2.7 s. Peak RSS for the whole pilot
  run is 1.4 GB.
- A synthetic split of 999,992 windows, with anchors sampled from real fixes across the 28
  daily files, took 42 s and 2.0 GB peak RSS. That run measures time and memory only. Its
  density distribution is not the real one.
- The daily files are cut to the bounding box, so vessels just outside it are invisible. On the
  pilot test split, 281 windows (1.8 %) lie within 5 km of the box edge, and their counts are
  biased low. Breakdowns should either exclude those or report them separately.
- The file for 2024-02-29 is absent, so anchors in the first two minutes of 2024-03-01 see a
  shorter snapshot. The script logs a warning for this. The pilot run shows the warning once.
- Counts are instantaneous. A vessel that enters the 5 km circle at the anchor minute is not
  counted until its first fix falls in the window. This is the intended definition.
- Changing the radii, the two-minute window, or the bin edges changes the breakdowns. Any such
  change needs a new ADR that marks this one as superseded.
- Outputs are written next to each split as `density_<split>.parquet`. They are derived files
  under `data/`, which is git-ignored, and are rebuilt from the daily files by
  `scripts/compute_density.py`.
