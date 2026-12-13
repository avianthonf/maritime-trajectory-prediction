# 0013. Metrics and significance

- Status: Accepted
- Date: 2026-12-13

## Context

Published results use different units and conventions. TrAISformer reports mean error in
nautical miles, and its headline numbers are best-of-16 (<https://arxiv.org/html/2109.03958v4>).
EnvShip and DiffuTraj report ADE and FDE in metres or km (<https://arxiv.org/abs/2606.15240>,
<https://arxiv.org/abs/2410.09550>). A 2026 study found that a best-of-16 oracle lowers
TrAISformer's error by a factor of 2.1-3.2, and that about three fifths of that gain is
also obtained by a noise-perturbed constant-velocity predictor (<https://arxiv.org/abs/2609.25827>).
Research note 03 (section 9) recommends resampling vessels rather than windows for
confidence intervals, because windows from one vessel are dependent.

## Options considered

1. **Haversine metres, computed with geographiclib** (chosen). Exact geodesic on WGS84.
   The plain haversine formula is an alternative (research note 03, section 2), but it
   assumes a sphere.
2. **Nautical miles** as in TrAISformer and Capobianco et al. (<https://arxiv.org/html/2109.03958v4>).
   Reported only for comparability.
3. **ADE and FDE in metres** as in EnvShip and DiffuTraj (<https://arxiv.org/abs/2606.15240>,
   <https://arxiv.org/abs/2410.09550>). Chosen as the main summary.
4. **Best-of-N headline** as in TrAISformer. Rejected as the headline. Any best-of-N number
   is labelled and accompanied by the single-sample number (<https://arxiv.org/abs/2609.25827>).
5. **Window-level bootstrap.** Rejected, because windows from one vessel are dependent.
6. **Vessel cluster bootstrap** (chosen) with `scipy.stats.bootstrap` (research note 03,
   section 9).

## Decision

Per horizon (+10, +20, +30 min):

- Mean and median haversine error in metres (geographiclib).
- ADE (mean over the 1-30 min steps) and FDE (the +30 min error).
- Along-track and cross-track error relative to the true heading.
- Coverage at the 50 % and 90 % levels, after conformal calibration, with raw coverage too.
- Mean and median region area in km^2 at both levels.
- NLL, and the energy score where the model gives samples (scoringrules).
- Inference time in ms per sample.

Breakdowns: ship-type group, speed band (1-5, 5-10, 10-15 and above 15 kn), and straight
or manoeuvring (|change in COG| over the future 30 min above 20 degrees).

Significance: a paired bootstrap with 95 % confidence intervals, **1000 resamples over
vessels** (cluster bootstrap), on the error difference from the best baseline.

## Why

- Metres per horizon line up with the short-horizon tables in the literature. Nautical
  miles are kept only so the numbers can be compared with TrAISformer.
- Single-sample scores are the honest headline, because best-of-N hides the spread that a
  calibrated model should show.
- Resampling vessels respects the dependence between windows, and the confidence intervals
  then mean what the report says.

## Consequences

- The energy-score function signature in scoringrules is not confirmed (research note 04,
  section 6.4). It is checked against the documentation before it is coded.
- Several breakdowns and three horizons mean many comparisons. The report says which
  results are pre-specified and which are exploratory.
- Vessel-level intervals need enough vessels in each breakdown group. Groups with too few
  vessels are reported without intervals.
