# 0004. Cleaning thresholds

- Status: Accepted
- Date: 2026-12-13

## Context

A 1.05 million row slice of `aisdk-2026-06-26.csv` shows what the raw data contains
(research note 01, section 5, observed):

- 27.3 % of rows are exact consecutive duplicates (a lower bound).
- 7.1 % of rows have an MMSI that is not nine digits, mostly base stations.
- 10,406 rows have lat 91 / lon 181 or (0, 0). These look like GPS-jamming outliers.
- Unavailable SOG, COG, heading and ROT are blank in the CSV, not sentinel codes.

Two published rule sets are the reference points (research note 02, section 1 and
research note 01, section 4). TrAISformer removes SOG of 30 kn or more, splits voyages
after a 2 h gap, and removes implied speeds above 40 kn (<https://arxiv.org/html/2109.03958v4>).
The alpha-method review keeps 2 kn < SOG < 20 kn, splits after a 10 min gap, and removes
speed changes above 15 kn (<https://arxiv.org/html/2407.04402v3>). The 20 kn ceiling in
the second set would remove fast passenger craft, which the transfer experiment in ADR
0016 needs.

## Options considered

1. **TrAISformer rules as published.** SOG of 30 kn or more removed, 2 h voyage gap,
   40 kn implied speed, moored vessels and a 1 nm coastline filter removed. The 2 h gap
   is too long for a 1-minute resample (ADR 0005), because interpolating over long gaps
   is unreliable. Source: <https://arxiv.org/html/2109.03958v4>
2. **Alpha-method rules.** 2 kn < SOG < 20 kn, 10 min gap, 15 kn speed-change limit.
   The 20 kn ceiling removes fast craft. Source: <https://arxiv.org/html/2407.04402v3>
3. **Validity checks only.** Remove invalid MMSI and positions and nothing else. Keeps
   duplicates and impossible jumps, which the forecasting models would then learn.

## Decision

Named values live in `configs/data.yaml`:

- Keep `Type of mobile == Class A` only. Class B, base stations, AtoN and SAR
  transponders are dropped.
- MMSI has nine digits and its first digit is 2-7 (the first digit of the MID).
- Latitude and longitude are valid and inside the region of ADR 0003. This drops
  91/181 and (0, 0).
- Drop exact duplicate rows, and duplicate (MMSI, timestamp) pairs after the first.
- SOG above 50 kn is set to NaN (the field, not the row).
- Drop a fix when the implied speed from the previous fix is above 40 kn.
- Split a voyage when the gap between fixes is above 10 min.
- Drop voyages shorter than 60 min (30 min history plus 30 min future).
- Heading 511, COG 360 and SOG 102.3 are set to NaN.

## Why

- Class A reports every 2-10 s when underway (research note 01, section 5, item 7), so
  it is the richest and most regular source. Class A also carries the commercial traffic
  the project is about.
- The 10 min gap is the published alpha-method value and suits a 1-minute grid. The
  2 h TrAISformer value is designed for a 10-minute grid.
- The 40 kn implied-speed rule is TrAISformer's, and it targets position jumps rather
  than the reported speed field.
- The SOG cut-off is 50 kn, not 30 kn, so that fast passenger craft survive. Implied-speed
  filtering handles position jumps. This is our choice, and it is recorded here as such.
- Sixty minutes is the shortest voyage that yields one full window (ADR 0006).

## Consequences

- Voyages split more often than under the 2 h rule. Each rule's drop count must be
  logged per day and reported in the data card.
- Two TrAISformer steps are not in this decision: the moored-vessel removal and the 1 nm
  coastline filter. The moored case is handled as a windowing rule in ADR 0006. The
  coastline filter needs a land mask that the project does not have. Both are open
  questions in `docs/research/SUMMARY.md`.
- The duplicate rate is measured on one slice (27 %). Research note 01 says another
  study found no duplicates, so the rate must be measured on the pilot days.
- Values are checked by unit tests on `data/sample/`, and by counts on the pilot days.
