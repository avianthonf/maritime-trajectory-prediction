"""Conditional split conformal regions from past-only information (VES-7).

The global 90 % region (ADR 0012) is calibrated overall, but its coverage differs between
manoeuvring and straight windows. ``metrics.manoeuvre_labels`` uses the future course, so it
cannot pick the region at forecast time. This module holds two past-only remedies:

* Mondrian groups from the past course change (``past_turn_labels``), with one threshold per
  group (ADR 0029, via ``MondrianCalibrator``). The feature is the ADR 0035 gate feature.
* An isotropic covariance floor that grows with the horizon (``inflate_cov``). The region is
  then the global split conformal region of the inflated covariance.

``ConditionalRegion`` combines the two and reuses the existing calibrators. Every threshold is
fitted on calibration data only. The module holds no test data and no labels from the future.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from aistraj.eval.conformal import ConformalCalibrator, MondrianCalibrator
from aistraj.eval.hybrid import past_course_change_deg
from aistraj.eval.metrics import LEVELS, _as_cov

TURN_K = 10  # history steps of the past course change, as in the ADR 0035 gate
MIN_COUNT = 200  # fewer calibration windows in a bin: the global threshold (ADR 0029)


def validate_edges(edges: Iterable[float]) -> np.ndarray:
    """Bin edges in degrees: finite, non-empty and non-decreasing."""
    e = np.asarray(list(edges), dtype=np.float64).reshape(-1)
    if e.size == 0:
        raise ValueError("need at least one bin edge")
    if not np.all(np.isfinite(e)):
        raise ValueError("bin edges must be finite")
    if np.any(np.diff(e) < 0):
        raise ValueError(f"bin edges must be non-decreasing, got {e.tolist()}")
    return e


def tertile_edges(feature) -> np.ndarray:
    """The two tertiles of ``feature``: the edges of three bins with approximately equal
    calibration counts. Ties in the feature (for example many straight windows with a course
    change of exactly 0) can make the bins unequal, and a repeated edge leaves one bin empty."""
    f = np.asarray(feature, dtype=np.float64).reshape(-1)
    if f.size < 3 or not np.all(np.isfinite(f)):
        raise ValueError("tertile edges need at least three finite feature values")
    return np.quantile(f, [1.0 / 3.0, 2.0 / 3.0])


def past_turn_labels(feature, edges) -> np.ndarray:
    """Bin label per window from a past course change in degrees, as an object array.

    Bin ``i`` holds the values in ``[edges[i-1], edges[i])``, with the first bin open below and
    the last bin open above. Every finite value gets exactly one label. Labels are ``turn0``,
    ``turn1`` and so on, from the smallest course change.
    """
    e = validate_edges(edges)
    f = np.asarray(feature, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(f)):
        raise ValueError("past course change must be finite for every window")
    names = np.array([f"turn{i}" for i in range(e.size + 1)], dtype=object)
    return names[np.searchsorted(e, f, side="right")]


def past_turn_bins(hist_lat, hist_lon, edges, k: int = TURN_K) -> np.ndarray:
    """Bin label per window from the history alone: the past course change, then its bin."""
    return past_turn_labels(past_course_change_deg(hist_lat, hist_lon, k=k), edges)


def inflate_cov(cov, s: float) -> np.ndarray:
    """Covariance floor: cov' = cov + (s t)^2 I at each step, with t = 1..T minutes.

    ``cov`` has shape [N, T, 2, 2] in m^2 and ``s`` is in m/min. The added term is the same for
    every window, so the floor grows with the horizon. With ``s = 0`` the result equals ``cov``.
    """
    if not np.isfinite(s) or s < 0:
        raise ValueError(f"s must be a finite value >= 0, got {s}")
    c = _as_cov(cov)
    floor = (float(s) * np.arange(1, c.shape[1] + 1, dtype=np.float64)) ** 2
    out = c.copy()
    out[..., 0, 0] += floor
    out[..., 1, 1] += floor
    return out


def vessel_halves(mmsi, seed: int = 0) -> np.ndarray:
    """Boolean mask of the windows of the first half of the vessels, after a seeded shuffle.

    The vessels are split, not the windows, so no vessel is in both halves. The first half has
    ``ceil(n / 2)`` vessels.
    """
    ids = np.asarray(mmsi)
    vessels = np.unique(ids)
    perm = np.random.default_rng(seed).permutation(vessels)
    return np.isin(ids, perm[: (vessels.size + 1) // 2])


class ConditionalRegion:
    """Split conformal region with an optional covariance floor and optional past-turn bins.

    ``s`` is the floor in m/min (0 for none). ``edges`` is None for the global region, the string
    ``"tertiles"`` for bins at the tertiles of the fitting feature, or a sequence of edges in
    degrees. The tertiles are fitted on the windows given to ``fit``, so a held-out half never
    sets its own bins.

    Usage: ``ConditionalRegion(s, edges).fit(mu, cov, Y, feature)``, then ``hits`` and
    ``areas_km2`` with the same ``feature`` convention on the windows to score.
    """

    def __init__(
        self,
        s: float = 0.0,
        edges: str | Sequence[float] | None = None,
        levels: Iterable[float] = LEVELS,
        min_count: int = MIN_COUNT,
    ) -> None:
        if not np.isfinite(s) or s < 0:
            raise ValueError(f"s must be a finite value >= 0, got {s}")
        if isinstance(edges, str) and edges != "tertiles":
            raise ValueError(f"edges must be None, 'tertiles' or a sequence, got {edges!r}")
        self.s = float(s)
        self.edges = edges
        self.levels: tuple[float, ...] = tuple(float(p) for p in levels)
        self.min_count = int(min_count)
        self.fitted_edges_: np.ndarray | None = None
        self._cal: ConformalCalibrator | MondrianCalibrator | None = None

    def _check_fitted(self) -> ConformalCalibrator | MondrianCalibrator:
        if self._cal is None:
            raise RuntimeError("ConditionalRegion is not fitted")
        return self._cal

    def _labels(self, feature) -> np.ndarray | None:
        if self.fitted_edges_ is None:
            return None
        return past_turn_labels(feature, self.fitted_edges_)

    def fit(self, mu, cov, Y, feature) -> ConditionalRegion:
        """Fit the thresholds on calibration windows. ``cov`` is required."""
        if cov is None:
            raise ValueError("conditional regions need predicted covariances")
        cov_i = inflate_cov(cov, self.s)
        if self.edges is None:
            self.fitted_edges_ = None
        elif isinstance(self.edges, str):
            self.fitted_edges_ = tertile_edges(feature)
        else:
            self.fitted_edges_ = validate_edges(self.edges)
        if self.fitted_edges_ is None:
            self._cal = ConformalCalibrator(levels=self.levels).fit(mu, cov_i, Y)
        else:
            self._cal = MondrianCalibrator(
                levels=self.levels, by="past_turn", min_count=self.min_count
            ).fit(mu, cov_i, Y, past_turn_labels(feature, self.fitted_edges_))
        return self

    def hits(self, mu, cov, Y, feature) -> dict[float, np.ndarray]:
        """Per level, a boolean [N, T] array: is Y inside the region of its window?"""
        cal = self._check_fitted()
        cov_i = inflate_cov(cov, self.s)
        labels = self._labels(feature)
        if labels is None:
            return cal.hits(mu, cov_i, Y)
        return cal.hits(mu, cov_i, Y, labels)

    def areas_km2(self, cov, feature) -> dict[float, np.ndarray]:
        """Per level, the region area in km^2, shape [N, T]."""
        cal = self._check_fitted()
        cov_i = inflate_cov(cov, self.s)
        labels = self._labels(feature)
        if labels is None:
            return cal.areas_km2(cov_i)
        return cal.areas_km2(cov_i, labels, cov_i.shape[1])


def gap_to_nominal(coverage, nominal: float = 0.9) -> float:
    """The worst absolute gap |coverage - nominal| over an array of coverages."""
    arr = np.asarray(coverage, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("no coverage values")
    return float(np.max(np.abs(arr - nominal)))


def apply_selection_rule(
    candidates: Sequence[dict[str, Any]],
    marginal_tol: float = 0.02,
    tie_tol: float = 0.005,
) -> str | None:
    """The VES-7 choice rule, written and committed before the first test read, applied to
    held-out calibration results only.

    Each candidate is a dict with ``name``, ``gap`` (the worst conditional gap at 0.9 over the
    manoeuvre groups and horizons), ``marginal_gap`` (the worst gap of the overall 0.9 coverage
    over the horizons) and ``area30`` (the median 0.9 area at +30 min over all windows).

    1. Eligible: ``marginal_gap <= marginal_tol``. If none is eligible, return None.
    2. Minimise ``gap`` over the eligible candidates.
    3. Within ``tie_tol`` of that minimum, pick the smallest ``area30``. Ties on area are broken
       by name, so the result is deterministic.
    """
    eligible = [c for c in candidates if float(c["marginal_gap"]) <= marginal_tol]
    if not eligible:
        return None
    best = min(float(c["gap"]) for c in eligible)
    tied = [c for c in eligible if float(c["gap"]) <= best + tie_tol]
    return min(tied, key=lambda c: (float(c["area30"]), str(c["name"])))["name"]
