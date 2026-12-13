# 0007. Coordinate frame and features

- Status: Accepted
- Date: 2026-12-13

## Context

Models should not learn absolute latitude and longitude. A vessel crossing the Øresund
should look the same as one crossing it on another heading. Positions in degrees have
east-west scales that change with latitude. A grid of discrete bins, as in TrAISformer,
has cells of about 1.1 km in latitude (research note 02, section 7, item 6), which is
larger than the 10-30 min errors the project measures. Projection accuracy is checked
against pyproj's azimuthal-equidistant projection (research note 03, section 2).

## Options considered

1. **Raw degrees as inputs.** Simple, but not rotation invariant and not isotropic.
2. **Per-window azimuthal-equidistant projection with pyproj** (<https://pypi.org/project/pyproj/>).
   Exact. Slower to call per window. Research note 03, section 2, recommends it.
3. **Local equirectangular frame, validated against option 2** (chosen). Fast and
   vectorised, with WGS84 radii.
4. **Discrete four-hot grid (TrAISformer).** Rejected for the primary model. Research
   note 02, section 7, item 6, shows its grid is coarser than the target errors.
   Source: <https://arxiv.org/html/2109.03958v4>

## Decision

- Frame: a local tangent plane centred on the **last observed point** of each window,
  computed with a vectorised equirectangular approximation using WGS84 radii. The frame
  is rotated so that +x is the **last COG**.
- Validation: the approximation agrees with the pyproj azimuthal-equidistant result to
  **under 1 m within 30 km**. This is a unit test.
- Inputs per history step: x and y in metres divided by 1000; SOG in knots divided by 10;
  sin and cos of (COG minus last COG); time since the last fix in minutes.
- Static inputs: a ship-type group one-hot over cargo, tanker, passenger, HSC, fishing,
  tug/service and other. Length and width in metres divided by 100, with a missing-value
  flag (missing becomes 0).
- Targets: (x, y) offsets at 1 to 30 minutes. The deep models predict a **residual over
  constant velocity**. Predictions are converted back to lat/lon for haversine metrics.
- Static features can be switched off for an ablation.

## Why

- A frame centred on the last fix and rotated to the last COG makes the task rotation
  invariant. The model sees the same geometry for any heading.
- Equirectangular with WGS84 radii is cheap enough to run for every window. The 1 m check
  against pyproj, as a unit test, shows that its accuracy is adequate at track scale.
- A residual over constant velocity makes the constant-velocity baseline the starting
  point. This follows research note 02, section 7, item 6.

## Consequences

- Targets depend on the last COG, so a missing COG must be handled explicitly. The data
  card records how many windows are affected.
- The ship-type group mapping is written once and tested. The DMA ship-type strings are
  not all known (research note 01, section 2). The HSC group in particular must be
  checked against the data (see ADR 0016 and `docs/research/SUMMARY.md`).
- Inverse transforms must round-trip to lat/lon within the tolerance in the unit test.
- Measured in PR #3: the first-order equirectangular frame differs from a true
  azimuthal-equidistant projection by about 12 m at 10 km and 0.4 % at 30 km (56° N).
  Forward and inverse are exact inverses and every metric is computed in lat/lon, so
  this only slightly distorts the learning frame (about 3 m over a 30-minute straight
  track, against expected errors of about 100 m). Accepted.
