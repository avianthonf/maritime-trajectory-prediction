"""Split conformal calibration of position regions, per horizon step (ADR 0012).

Calibration uses a set of windows that is disjoint from the test vessels (ADR 0008). For each
step and each nominal level p, the threshold is the order statistic of rank

    k = ceil((n + 1) p),

counted over the n calibration scores. If k > n the threshold is +inf (the region is
unbounded), as ADR 0012 requires. The brief suggested clipping the quantile level to 1, but
that would return the largest score for an unattainable rank and break the finite-sample
guarantee, so it is not done.

Two score types are supported:

* ``euclidean``: the distance ||mu - Y|| in metres. The region is a circle. Used by point
  forecasters, which have no covariance.
* ``mahalanobis``: the Mahalanobis distance under the predicted Gaussian. The region is a
  scaled ellipse of the model's own shape.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from aistraj.eval.metrics import (
    LEVELS,
    _as_cov,
    _as_mu,
    circle_area_km2,
    mahalanobis,
    raw_radius,
    region_area_km2,
)

__all__ = [
    "ConformalCalibrator",
    "conformal_rank",
    "fit_conformal",
    "raw_gaussian_coverage",
    "raw_radius",
    "scores_euclidean",
    "scores_mahalanobis",
]


def conformal_rank(n: int, level: float) -> int:
    """The rank k = ceil((n + 1) * level), computed without float round-up errors."""
    if n < 1:
        raise ValueError("need at least one calibration score")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    return math.ceil(round((n + 1) * level, 9))


def fit_conformal(scores_calib, levels: Iterable[float] = LEVELS) -> dict[float, np.ndarray]:
    """Per-step thresholds from calibration scores of shape [Ncal, T] (or [Ncal]).

    Returns a dict from level to an array of shape [T]. Each entry is the k-th smallest
    score with k = ceil((n + 1) level), or +inf if k > n.
    """
    s = np.asarray(scores_calib, dtype=np.float64)
    if s.ndim == 1:
        s = s[:, None]
    if s.ndim != 2:
        raise ValueError(f"scores must have shape [Ncal, T], got {s.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError("calibration scores must be finite")
    n, T = s.shape
    ordered = np.sort(s, axis=0)
    out: dict[float, np.ndarray] = {}
    for level in levels:
        level = float(level)
        k = conformal_rank(n, level)
        out[level] = np.full(T, np.inf) if k > n else ordered[k - 1].copy()
    return out


def scores_euclidean(mu, Y) -> np.ndarray:
    """Euclidean error ||mu - Y|| in metres, shape [N, T]."""
    mu = _as_mu(mu)
    return np.linalg.norm(mu - np.asarray(Y, dtype=np.float64), axis=-1)


def scores_mahalanobis(mu, cov, Y) -> np.ndarray:
    """Mahalanobis distance of Y under N(mu, cov), shape [N, T]."""
    return mahalanobis(mu, _as_cov(cov), Y)


def raw_gaussian_coverage(mu, cov, Y, level: float) -> np.ndarray:
    """Uncalibrated coverage of the Gaussian p-region, one value per step, shape [T].

    The region radius is sqrt(-2 ln(1 - p)), the chi-square(2) quantile. This is the
    coverage the model claims before any calibration.
    """
    return np.mean(mahalanobis(mu, _as_cov(cov), Y) <= raw_radius(level), axis=0)


class ConformalCalibrator:
    """Split conformal regions for a set of levels, one threshold per horizon step.

    Usage: ``ConformalCalibrator().fit(mu_cal, cov_cal, Y_cal)``, then ``regions``,
    ``hits`` and ``areas_km2`` on the test set. Pass ``cov=None`` everywhere for a point
    forecaster (Euclidean score, circular regions).
    """

    def __init__(self, levels: Iterable[float] = LEVELS) -> None:
        self.levels: tuple[float, ...] = tuple(float(p) for p in levels)
        self.score: str | None = None
        self.n_cal: int | None = None
        self.thresholds: dict[float, np.ndarray] | None = None

    # -- fitting -----------------------------------------------------------

    def fit(self, mu, cov, Y) -> ConformalCalibrator:
        """Fit thresholds on calibration predictions. ``cov=None`` selects the Euclidean score."""
        mu = _as_mu(mu)
        if cov is None:
            scores = scores_euclidean(mu, Y)
            self.score = "euclidean"
        else:
            scores = scores_mahalanobis(mu, cov, Y)
            self.score = "mahalanobis"
        self.n_cal = int(scores.shape[0])
        self.thresholds = fit_conformal(scores, self.levels)
        return self

    def _check_fitted(self) -> dict[float, np.ndarray]:
        if self.thresholds is None or self.score is None:
            raise RuntimeError("ConformalCalibrator is not fitted")
        return self.thresholds

    def _scores(self, mu, cov, Y) -> np.ndarray:
        self._check_fitted()
        if self.score == "euclidean":
            return scores_euclidean(mu, Y)
        if cov is None:
            raise ValueError("this calibrator uses Mahalanobis scores, so cov is required")
        return scores_mahalanobis(mu, cov, Y)

    # -- applying ----------------------------------------------------------

    def regions(self, mu, cov) -> dict[float, np.ndarray]:
        """Per level, the region size per step, shape [T].

        This is the Euclidean radius in metres or the Mahalanobis threshold. It does not
        depend on ``mu`` or ``cov``. They are accepted so every forecaster has the same call.
        """
        thresholds = self._check_fitted()
        return {p: thr.copy() for p, thr in thresholds.items()}

    def hits(self, mu, cov, Y) -> dict[float, np.ndarray]:
        """Per level, a boolean [N, T] array: is Y inside the calibrated region?"""
        thresholds = self._check_fitted()
        scores = self._scores(mu, cov, Y)
        return {p: scores <= thr for p, thr in thresholds.items()}

    def coverage(self, mu, cov, Y) -> dict[float, np.ndarray]:
        """Per level, the empirical coverage per step, shape [T]."""
        return {p: h.mean(axis=0) for p, h in self.hits(mu, cov, Y).items()}

    def areas_km2(self, cov) -> dict[float, np.ndarray]:
        """Per level, the region area in km^2.

        With covariances the shape is [N, T] (one ellipse per window). Without them it is
        [T] (one circle per step).
        """
        thresholds = self._check_fitted()
        if self.score == "euclidean" or cov is None:
            return {p: circle_area_km2(thr) for p, thr in thresholds.items()}
        cov_arr = _as_cov(cov)
        return {p: region_area_km2(cov_arr, thr) for p, thr in thresholds.items()}

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict:
        """JSON-ready dict. Infinite thresholds are written as Infinity by ``json.dumps``."""
        thresholds = self._check_fitted()
        return {
            "score": self.score,
            "n_cal": self.n_cal,
            "levels": list(self.levels),
            "thresholds": {repr(p): [float(v) for v in thr] for p, thr in thresholds.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> ConformalCalibrator:
        """Rebuild a fitted calibrator from ``to_dict`` output."""
        obj = cls(levels=data["levels"])
        obj.score = data["score"]
        obj.n_cal = int(data["n_cal"])
        obj.thresholds = {
            float(k): np.asarray(v, dtype=np.float64) for k, v in data["thresholds"].items()
        }
        return obj
