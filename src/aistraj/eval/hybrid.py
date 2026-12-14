"""Past-only gated hybrid: constant velocity on straight tracks, the deep model otherwise.

The gate uses only the history of a window (ADR 0035). It never reads ``Y``, the future
positions or the future-based manoeuvre label, so the routing decision is available at the
forecast time.

The hybrid is a point forecast. It has no covariance, so no interval is claimed for it.
"""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_M = 6_371_000.0


def past_course_change_deg(hist_lat, hist_lon, k: int = 10) -> np.ndarray:
    """Absolute course change in degrees over the last ``k`` history steps, shape (N,).

    The history is ordered oldest to newest, with the anchor at the last column. The first
    segment is the step from the oldest of the last ``k + 1`` points to the next one, and the
    last segment is the final step into the anchor. The angle between the two segments is the
    course change, in [0, 180]. A zero-length segment has no course, so the change is 0 degrees
    (the vessel is treated as straight; a stationary vessel is not routed by its course).
    """
    if k < 2:
        raise ValueError("k must be at least 2: a course change needs two segments")
    lat = np.asarray(hist_lat, dtype=np.float64)
    lon = np.asarray(hist_lon, dtype=np.float64)
    if lat.shape != lon.shape or lat.ndim != 2:
        raise ValueError("hist_lat and hist_lon must be the same 2-D shape (N, H)")
    if k + 1 > lat.shape[1]:
        raise ValueError(f"history has {lat.shape[1]} steps, fewer than k + 1 = {k + 1}")
    lat = lat[:, -(k + 1) :]
    lon = lon[:, -(k + 1) :]
    # Local metres about the anchor, equirectangular: accurate over the few km of a history.
    ref_lat = np.deg2rad(lat[:, -1:])
    x = np.deg2rad(lon - lon[:, -1:]) * np.cos(ref_lat) * EARTH_RADIUS_M
    y = np.deg2rad(lat - lat[:, -1:]) * EARTH_RADIUS_M
    dx = np.diff(x, axis=1)
    dy = np.diff(y, axis=1)
    ax, ay = dx[:, 0], dy[:, 0]
    bx, by = dx[:, -1], dy[:, -1]
    dot = ax * bx + ay * by
    cross = ax * by - ay * bx
    angle = np.degrees(np.abs(np.arctan2(cross, dot)))
    still = (np.hypot(ax, ay) == 0.0) | (np.hypot(bx, by) == 0.0)
    return np.where(still, 0.0, angle)


def gate_mask(feature, threshold: float) -> np.ndarray:
    """True where a window is routed to constant velocity: the feature is at most the threshold."""
    return np.asarray(feature, dtype=np.float64) <= float(threshold)


def gate_predictions(pred_cv, pred_deep, feature, threshold: float) -> np.ndarray:
    """Hybrid point forecast: CV where ``gate_mask`` is True, otherwise the deep forecast.

    ``pred_cv`` and ``pred_deep`` are (N, T, 2) in the heading frame, as ``Y`` is. ``feature``
    is one value per window. The routing is per window: all T steps come from the same source.
    """
    cv = np.asarray(pred_cv, dtype=np.float64)
    deep = np.asarray(pred_deep, dtype=np.float64)
    if cv.shape != deep.shape or cv.ndim != 3:
        raise ValueError("pred_cv and pred_deep must have the same shape (N, T, 2)")
    mask = gate_mask(feature, threshold)
    if mask.shape != (cv.shape[0],):
        raise ValueError("feature must have one value per window")
    return np.where(mask[:, None, None], cv, deep)


def select_threshold(
    rows: list[dict[str, float]],
    ensemble_mean_ade: float,
    tol: float = 0.01,
) -> dict[str, float] | None:
    """Pick the gate threshold on calibration rows, or None when no row qualifies.

    Each row has ``threshold``, ``mean_ade`` and ``median_ade`` of the hybrid on the calibration
    split. A row qualifies when its mean ADE is at most ``(1 + tol)`` times the deep ensemble's
    mean ADE on the same split. Among the qualifying rows the one with the smallest median ADE
    is chosen; a tie goes to the smaller threshold. Nothing here sees the test split.
    """
    if not np.isfinite(ensemble_mean_ade) or ensemble_mean_ade <= 0.0:
        raise ValueError("ensemble_mean_ade must be positive and finite")
    limit = (1.0 + tol) * float(ensemble_mean_ade)
    ok = [r for r in rows if float(r["mean_ade"]) <= limit]
    if not ok:
        return None
    return min(ok, key=lambda r: (float(r["median_ade"]), float(r["threshold"])))
