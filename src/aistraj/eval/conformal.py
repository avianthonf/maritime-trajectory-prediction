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
    "AdaptiveConformal",
    "AdaptiveRun",
    "ConformalCalibrator",
    "MondrianCalibrator",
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


class MondrianCalibrator:
    """Mondrian (per-group) split conformal, with a global fallback (ADR 0029).

    One ``ConformalCalibrator`` is fitted per group label of the calibration windows, so each
    group gets its own threshold per horizon step and level. Marginal split conformal can
    hit the nominal level overall while a group is badly under- or over-covered. Per-group
    thresholds target each group directly. The labels are a function of the window, not of
    the outcome, so the groups are fixed before calibration.

    A group with fewer than ``min_count`` calibration windows, or a group absent from the
    calibration set, uses the global calibrator fitted on all calibration windows. Windows
    with no label (``None``) also use the global calibrator. ``fallback_groups`` lists the
    calibration groups that were too small, and ``counts`` gives the calibration window count
    per group.

    Usage: ``MondrianCalibrator(by="ship_group").fit(mu, cov, Y, labels)``, then ``hits`` and
    ``areas_km2`` with the labels of the windows to score.
    """

    def __init__(
        self,
        levels: Iterable[float] = LEVELS,
        by: str = "ship_group",
        min_count: int = 200,
    ) -> None:
        if min_count < 1:
            raise ValueError("min_count must be at least 1")
        self.levels: tuple[float, ...] = tuple(float(p) for p in levels)
        self.by = by
        self.min_count = int(min_count)
        self.global_: ConformalCalibrator | None = None
        self.groups: dict[str, ConformalCalibrator] = {}
        self.counts: dict[str, int] = {}
        self.fallback_groups: list[str] = []

    def fit(self, mu, cov, Y, labels) -> MondrianCalibrator:
        """Fit the global and per-group calibrators on calibration predictions.

        ``labels`` holds one group label per window, with ``None`` for an unlabelled window.
        ``cov=None`` selects the Euclidean score for every group, as in ConformalCalibrator.
        """
        mu = _as_mu(mu)
        Y = np.asarray(Y, dtype=np.float64)
        labels = _as_labels(labels, Y.shape[0])
        self.global_ = ConformalCalibrator(levels=self.levels).fit(mu, cov, Y)
        self.groups, self.counts, self.fallback_groups = {}, {}, []
        for group in sorted({lab for lab in labels if lab is not None}):
            member = labels == group
            n = int(member.sum())
            self.counts[group] = n
            if n < self.min_count:
                self.fallback_groups.append(group)
                continue
            sub_cov = None if cov is None else _as_cov(cov)[member]
            self.groups[group] = ConformalCalibrator(levels=self.levels).fit(
                mu[member], sub_cov, Y[member]
            )
        return self

    def _check_fitted(self) -> ConformalCalibrator:
        if self.global_ is None:
            raise RuntimeError("MondrianCalibrator is not fitted")
        return self.global_

    def fallback_for(self, labels) -> list[str]:
        """The groups in ``labels`` that are scored with the global calibrator."""
        self._check_fitted()
        present = {lab for lab in _as_labels(labels, len(labels)) if lab is not None}
        return sorted(g for g in present if g not in self.groups)

    def _partition(self, labels):
        """Yield (mask, calibrator) pairs that cover every window exactly once."""
        global_cal = self._check_fitted()
        labels = _as_labels(labels, len(labels))
        used = np.zeros(labels.shape[0], dtype=bool)
        for group, cal in self.groups.items():
            member = labels == group
            used |= member
            if member.any():
                yield member, cal
        rest = ~used
        if rest.any():
            yield rest, global_cal

    def hits(self, mu, cov, Y, labels) -> dict[float, np.ndarray]:
        """Per level, a boolean [N, T] array: is Y inside the calibrated region of its group?"""
        self._check_fitted()
        mu = _as_mu(mu)
        Y = np.asarray(Y, dtype=np.float64)
        cov_arr = None if cov is None else _as_cov(cov)
        out = {p: np.zeros(Y.shape[:2], dtype=bool) for p in self.levels}
        for member, cal in self._partition(labels):
            sub_cov = None if cov_arr is None else cov_arr[member]
            sub = cal.hits(mu[member], sub_cov, Y[member])
            for p in self.levels:
                out[p][member] = sub[p]
        return out

    def areas_km2(self, cov, labels, n_steps: int) -> dict[float, np.ndarray]:
        """Per level, the region area in km^2, shape [N, T], from each window's own calibrator.

        ``n_steps`` is T. It is needed because a circle area does not depend on the window.
        """
        self._check_fitted()
        cov_arr = None if cov is None else _as_cov(cov)
        n = len(labels)
        out = {p: np.empty((n, n_steps), dtype=np.float64) for p in self.levels}
        for member, cal in self._partition(labels):
            sub_cov = None if cov_arr is None else cov_arr[member]
            areas = cal.areas_km2(sub_cov)
            for p in self.levels:
                out[p][member] = np.broadcast_to(areas[p], (int(member.sum()), n_steps))
        return out


def _as_labels(labels, n: int) -> np.ndarray:
    """Group labels as an object array of length ``n``; ``None`` marks an unlabelled window."""
    arr = np.asarray(labels, dtype=object).reshape(-1)
    if arr.shape[0] != n:
        raise ValueError(f"labels must have one entry per window: {arr.shape[0]} != {n}")
    return arr


class AdaptiveConformal:
    """Adaptive conformal inference over a time-ordered test stream (ADR 0029).

    Follows Gibbs and Candes (2021, https://arxiv.org/abs/2106.00170). For each horizon step and
    level p, the miscoverage target is alpha = 1 - p. The region for window t uses the
    (1 - alpha_t) quantile of the calibration scores, with alpha_t starting at alpha. After
    each window the level is updated with the realised outcome:

        alpha_{t+1} = alpha_t + gamma * (alpha - err_t),   err_t = 1 if Y_t is outside its region.

    An error pushes alpha down, which widens the next region. A covered window pushes it up.
    A level of at least 1 gives an infinite threshold. A level of at most 0 gives an empty
    region. The thresholds use the calibration scores only. The update does not refit them.

    FEEDBACK DELAY: the outcome of a window anchored at t0 is only observed at
    t0 + (s + 1) * step_seconds for horizon step s (the 1-minute grid of ADR 0005). The update
    of window j is therefore applied only to windows decided at or after its outcome time. A
    window never uses an outcome it could not have seen in deployment.

    PROTOCOL: this is not split conformal. The update reads realised test outcomes as they
    arrive, in time order, as a deployed system would. Split conformal (``ConformalCalibrator``)
    fixes its thresholds before the test set and never looks at test outcomes. The two are
    different protocols and are reported as separate variants. Gibbs and Candes prove their
    long-run bound for immediate feedback. No bound is derived here for the delayed update;
    the tests check the long-run coverage empirically (ADR 0029).

    Usage: ``AdaptiveConformal(levels, gamma).fit(mu_cal, cov_cal, Y_cal)``, then
    ``run(mu, cov, Y, times)`` on the test windows. ``times`` are the window anchor times in
    integer nanoseconds (the ``t0`` array of the windows), and they set the stream order.
    """

    def __init__(
        self,
        levels: Iterable[float] = LEVELS,
        gamma: float = 0.005,
        step_seconds: float = 60.0,
    ) -> None:
        if not gamma > 0.0:
            raise ValueError(f"gamma must be positive, got {gamma}")
        if not step_seconds > 0.0:
            raise ValueError("step_seconds must be positive")
        self.levels: tuple[float, ...] = tuple(float(p) for p in levels)
        for p in self.levels:
            if not 0.0 < p < 1.0:
                raise ValueError(f"level must be in (0, 1), got {p}")
        self.gamma = float(gamma)
        self.step_seconds = float(step_seconds)
        self.score: str | None = None
        self._ordered: np.ndarray | None = None  # calibration scores, sorted per step, [n, T]

    def fit(self, mu, cov, Y) -> AdaptiveConformal:
        """Store the sorted calibration scores. ``cov=None`` selects the Euclidean score."""
        mu = _as_mu(mu)
        if cov is None:
            scores = scores_euclidean(mu, Y)
            self.score = "euclidean"
        else:
            scores = scores_mahalanobis(mu, cov, Y)
            self.score = "mahalanobis"
        if scores.ndim != 2 or scores.shape[0] < 1:
            raise ValueError("need at least one calibration window")
        if not np.all(np.isfinite(scores)):
            raise ValueError("calibration scores must be finite")
        self._ordered = np.sort(scores, axis=0)
        return self

    def run(self, mu, cov, Y, times) -> AdaptiveRun:
        """Walk the test windows in time order, updating alpha as outcomes are observed."""
        if self._ordered is None or self.score is None:
            raise RuntimeError("AdaptiveConformal is not fitted")
        mu = _as_mu(mu)
        Y = np.asarray(Y, dtype=np.float64)
        if self.score == "euclidean":
            scores = scores_euclidean(mu, Y)
        else:
            if cov is None:
                raise ValueError("this calibrator uses Mahalanobis scores, so cov is required")
            scores = scores_mahalanobis(mu, cov, Y)
        N, T = scores.shape
        times = np.asarray(times, dtype=np.int64).reshape(-1)
        if times.shape[0] != N:
            raise ValueError(f"times must have one entry per window: {times.shape[0]} != {N}")
        order = np.argsort(times, kind="stable")
        t_sorted = times[order]
        n_cal = self._ordered.shape[0]
        thresholds: dict[float, np.ndarray] = {}
        hits: dict[float, np.ndarray] = {}
        for p in self.levels:
            alpha = 1.0 - p
            thr_out = np.empty((N, T), dtype=np.float64)
            hit_out = np.empty((N, T), dtype=bool)
            for step in range(T):
                column = self._ordered[:, step]
                values = scores[:, step]
                # Window j's outcome is observed at t_j + lag. Windows are sorted by anchor time,
                # so the outcomes that are observed by time t_k form a prefix of the sorted order.
                lag = round((step + 1) * self.step_seconds * 1e9)
                observed_at = t_sorted + lag
                a = alpha
                applied = 0
                for k in range(N):
                    t_k = t_sorted[k]
                    while applied < k and observed_at[applied] <= t_k:
                        j = order[applied]
                        a += self.gamma * (alpha - (0.0 if hit_out[j, step] else 1.0))
                        applied += 1
                    i = order[k]
                    thr = _quantile_threshold(column, n_cal, 1.0 - a)
                    inside = bool(values[i] <= thr)
                    thr_out[i, step] = thr
                    hit_out[i, step] = inside
            thresholds[p] = thr_out
            hits[p] = hit_out
        return AdaptiveRun(score=self.score, thresholds=thresholds, hits_=hits)


class AdaptiveRun:
    """The result of ``AdaptiveConformal.run``: per window and step, the threshold and the hit.

    ``hits`` and ``areas_km2`` take the same arguments as ``ConformalCalibrator`` so that the
    evaluation can treat this result like any other calibrator. They return the stored arrays,
    which were computed from the test windows that were passed to ``run``.
    """

    def __init__(self, score: str, thresholds, hits_) -> None:
        self.score = score
        self.thresholds = thresholds
        self._hits = hits_

    def hits(self, mu, cov, Y) -> dict[float, np.ndarray]:
        """Per level, the stored [N, T] boolean hits of the adaptive run."""
        shape = np.asarray(Y).shape[:2]
        for h in self._hits.values():
            if h.shape != shape:
                raise ValueError(f"hits were computed on shape {h.shape}, not {shape}")
        return dict(self._hits)

    def areas_km2(self, cov) -> dict[float, np.ndarray]:
        """Per level, the region area in km^2, shape [N, T], from each window's threshold.

        A threshold of -inf is an empty region (see ``_quantile_threshold``) and has area 0.
        Without the clamp below, its squared radius is +inf, so an empty region would be
        counted as unbounded. Only +inf is unbounded. Nonnegative thresholds are unchanged.
        """
        radii = {p: np.maximum(thr, 0.0) for p, thr in self.thresholds.items()}
        if self.score == "euclidean" or cov is None:
            return {p: circle_area_km2(r) for p, r in radii.items()}
        cov_arr = _as_cov(cov)
        return {p: region_area_km2(cov_arr, r) for p, r in radii.items()}


def _quantile_threshold(sorted_column: np.ndarray, n: int, level: float) -> float:
    """The split-conformal threshold at ``level`` from sorted calibration scores of length n.

    Levels of at least 1 give +inf (the region is unbounded). Levels of at most 0 give -inf,
    an empty region, so the update can recover from a long run of misses.
    """
    if level >= 1.0:
        return math.inf
    if level <= 0.0:
        return -math.inf
    k = conformal_rank(n, level)
    return math.inf if k > n else float(sorted_column[k - 1])
