# 0012. Conformal calibration

- Status: Accepted
- Date: 2026-12-13

## Context

A Gaussian head can be over- or under-confident (ADR 0011). Split conformal prediction
gives a finite-sample coverage guarantee under exchangeability, and it is cheap to compute
(Angelopoulos and Bates, <https://arxiv.org/abs/2107.07511>). Time-ordered AIS data breaks
exchangeability, so the calibration set must be vessel-disjoint from the test set (ADR 0008),
and the guarantee is marginal, not conditional (research note 04, section 5.4). Lindemann et
al. used conformal regions around LSTM trajectory predictions for planning
(<https://arxiv.org/abs/2210.10254>). `CLAUDE.md` (section h) requires coverage on the test
set to be within a few points of the nominal level.

## Options considered

1. **No calibration (raw Gaussian).** Reported as the uncalibrated comparison in every table.
2. **Split conformal on a Mahalanobis score under the predicted Gaussian** (chosen for
   probabilistic models and the Kalman filter). Region is a scaled ellipse. Score as in
   research note 04, section 5.2. Mahalanobis scores for split conformal regression:
   <https://arxiv.org/pdf/2507.20941>
3. **Euclidean radius (circle)** (chosen for stay-still, CV and CTRV, which have no
   covariance). Model-free. Less sharp when errors are anisotropic.
4. **Per-axis box.** Simple, but for the same coverage a box is wider than an ellipse
   (research note 04, section 5.2c). Rejected.
5. **Adaptive conformal inference** (<https://arxiv.org/abs/2106.00170>). Adapts the
   level online. Used only as a sensitivity check on the time-ordered test set.
6. **Monte Carlo dropout** (<https://arxiv.org/abs/1506.02142>) and a **5-member deep
   ensemble** (<https://arxiv.org/abs/1612.01474>), combined by moment matching. Optional.
   Run only if the compute budget allows (ADR 0015).
7. **Off-the-shelf conformal libraries** (MAPIE, crepes, puncc). Not used. The research note
   could not confirm multi-output support for MAPIE (research note 03, section 5), and the
   method is about 20 lines of numpy.

## Decision

- Split conformal, per horizon (+10, +20, +30 min), fitted on the **calibration half of the
  validation vessels** (ADR 0008).
- Score: Mahalanobis distance under the predicted Gaussian for probabilistic models and the
  Kalman filter. Euclidean radius for stay-still, CV and CTRV.
- Quantile index: ceil((n + 1) p) / n, with p in {0.5, 0.9}.
- Report both raw (uncalibrated) and conformal coverage.
- Optional: MC dropout with T = 20 passes, and the 5-member GRU ensemble with moment matching.

## Why

- The finite-sample guarantee is cheap and makes the coverage claim checkable on the test set.
- A vessel-disjoint calibration set keeps the guarantee relevant to unseen vessels.
- Mahalanobis regions keep the shape the model learned and change only its scale, so
  sharpness (area) is comparable across models.
- The Euclidean radius lets the baselines take part in the coverage comparison on equal
  terms.

## Consequences

- Coverage is a marginal guarantee. Per-vessel coverage is reported as a breakdown.
- If the calibration set is too small for the rank, the radius is infinite. The fix is a
  larger calibration set, not an infinite region in the report.
- The guarantee assumes exchangeability between calibration and test. Test days come after
  training days, so drift can break it. Adaptive conformal inference is the sensitivity
  check.
- A hand-written conformal step must be unit-tested against a known example.
