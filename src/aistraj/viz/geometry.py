"""Geodesic regions: ellipses, circles, cones and polygon areas in lat/lon.

Regions are built in a local tangent plane centred on the predicted point, using
``aistraj.geo``. Covariances are in heading-frame metres: x points along the anchor course
``cog0_deg`` and y points 90 degrees to port, the same convention as ``make_windows`` and the
models. The ellipse is therefore rotated by ``cog0_deg`` before it is placed on the map.

Each region is returned as an array of (lat, lon) vertices in degrees. Polygons are not
closed: the last vertex is not repeated. Folium and shapely accept this form.
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import MultiPoint

from aistraj.geo import from_heading_frame, latlon_to_local, local_to_latlon

__all__ = [
    "circle_latlon",
    "cone_polygon",
    "ellipse_latlon",
    "polygon_area_km2",
    "prediction_regions",
    "region_for",
]


def _check_cov(cov) -> np.ndarray:
    c = np.asarray(cov, dtype=np.float64)
    if c.shape != (2, 2):
        raise ValueError(f"covariance must be 2x2, got {c.shape}")
    if not np.allclose(c, c.T, rtol=1e-9, atol=1e-9):
        raise ValueError("covariance must be symmetric")
    return c


def ellipse_latlon(
    mu_lat: float,
    mu_lon: float,
    cov_heading_2x2,
    cog0_deg: float,
    scale: float,
    n: int = 72,
) -> np.ndarray:
    """Vertices (lat, lon) of the region {z : z^T Sigma^-1 z <= scale^2}, centred on mu.

    ``cov_heading_2x2`` is Sigma in heading-frame metres (x along ``cog0_deg``). The
    boundary is parametrised as z = scale * V sqrt(W) u with u on the unit circle, where
    Sigma = V W V^T from an eigendecomposition. This is exact and also works when Sigma is
    nearly singular. Returns an array of shape (n, 2).
    """
    if n < 3:
        raise ValueError("n must be at least 3")
    if scale < 0:
        raise ValueError("scale must be non-negative")
    cov = _check_cov(cov_heading_2x2)
    w, v = np.linalg.eigh(cov)
    if w.min() < -1e-9 * max(w.max(), 1.0):
        raise ValueError("covariance is not positive semi-definite")
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    unit = np.stack([np.cos(t), np.sin(t)])  # (2, n)
    z = scale * (v @ (np.sqrt(np.maximum(w, 0.0))[:, None] * unit))  # heading frame (2, n)
    east, north = from_heading_frame(z[0], z[1], cog0_deg)
    lat, lon = local_to_latlon(east, north, mu_lat, mu_lon)
    return np.column_stack([np.atleast_1d(lat), np.atleast_1d(lon)])


def circle_latlon(lat: float, lon: float, radius_m: float, n: int = 72) -> np.ndarray:
    """Vertices (lat, lon) of a circle of ``radius_m`` metres around (lat, lon)."""
    if n < 3:
        raise ValueError("n must be at least 3")
    if radius_m < 0:
        raise ValueError("radius must be non-negative")
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    east = radius_m * np.cos(t)
    north = radius_m * np.sin(t)
    out_lat, out_lon = local_to_latlon(east, north, lat, lon)
    return np.column_stack([out_lat, out_lon])


def polygon_area_km2(latlon) -> float:
    """Area in km^2 of a polygon given as (lat, lon) vertices.

    The vertices are projected to a local metric frame centred on their mean, then the
    shoelace formula is applied. The polygon is closed implicitly.
    """
    pts = np.asarray(latlon, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise ValueError("need at least three (lat, lon) vertices")
    lat0, lon0 = pts[:, 0].mean(), pts[:, 1].mean()
    east, north = latlon_to_local(pts[:, 0], pts[:, 1], lat0, lon0)
    x = np.asarray(east)
    y = np.asarray(north)
    area_m2 = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return float(area_m2 / 1e6)


def region_for(
    pred_mu_step,
    pred_cov_step,
    calibrator_threshold: float,
    kind: str,
    cog0_deg: float = 0.0,
    n: int = 72,
) -> np.ndarray:
    """Region polygon for one model, one horizon step and one level.

    Arguments:
        pred_mu_step: (lat, lon) of the predicted point, in degrees.
        pred_cov_step: 2x2 heading-frame covariance in m^2, or None.
        calibrator_threshold: the value from ``ConformalCalibrator.regions`` for this step
            and level. For ``kind="mahalanobis"`` it is a Mahalanobis distance (not squared),
            so the ellipse scale is the threshold itself. For ``kind="euclidean"`` it is a
            radius in metres.
        kind: ``"mahalanobis"`` (needs a covariance) or ``"euclidean"`` (circle).
        cog0_deg: the anchor course in degrees, which orients the heading frame.

    Raises ValueError for an infinite threshold, which means the calibration set was too
    small for that level (ADR 0012). Callers should skip such regions.
    """
    if not np.isfinite(calibrator_threshold):
        raise ValueError("threshold is infinite: the calibration set is too small")
    mu_lat, mu_lon = float(pred_mu_step[0]), float(pred_mu_step[1])
    if kind == "euclidean":
        return circle_latlon(mu_lat, mu_lon, float(calibrator_threshold), n=n)
    if kind == "mahalanobis":
        if pred_cov_step is None:
            raise ValueError("a Mahalanobis region needs a covariance")
        return ellipse_latlon(
            mu_lat, mu_lon, pred_cov_step, cog0_deg, float(calibrator_threshold), n=n
        )
    raise ValueError(f"kind must be 'mahalanobis' or 'euclidean', got {kind!r}")


def cone_polygon(polygons) -> np.ndarray:
    """Outer envelope of several regions: the convex hull of all their vertices.

    The hull is computed in a local metric frame centred on the mean vertex, then mapped
    back to (lat, lon). It is an outer envelope, not the union: it contains every input
    polygon, but it can cover area that no single horizon reaches. Returns an array (k, 2)
    of hull vertices in degrees.
    """
    if len(polygons) == 0:
        raise ValueError("need at least one polygon")
    pts = np.vstack([np.asarray(p, dtype=np.float64) for p in polygons])
    lat0, lon0 = pts[:, 0].mean(), pts[:, 1].mean()
    east, north = latlon_to_local(pts[:, 0], pts[:, 1], lat0, lon0)
    hull = MultiPoint(list(zip(np.asarray(east), np.asarray(north), strict=True))).convex_hull
    if hull.geom_type == "Polygon":
        xy = np.asarray(hull.exterior.coords)[:-1]
    else:  # a point or a line: degenerate, but still a valid envelope
        xy = np.asarray(hull.coords)
    lat, lon = local_to_latlon(xy[:, 0], xy[:, 1], lat0, lon0)
    return np.column_stack([np.atleast_1d(lat), np.atleast_1d(lon)])


def prediction_regions(
    lat,
    lon,
    cov,
    thresholds: dict[float, object],
    cog0_deg: float,
    steps: tuple[int, ...] = (9, 19, 29),
    n: int = 72,
) -> dict[float, dict[int, np.ndarray | None]]:
    """Region polygons for one forecast, per level and per step index.

    ``lat`` and ``lon`` have shape (T,) and are the predicted track. ``cov`` is (T, 2, 2) in
    heading-frame m^2, or None for a point forecaster (circles). ``thresholds`` maps each level
    to a (T,) array, as returned by ``ConformalCalibrator.regions``. ``steps`` are zero-based
    step indices: step k is the position at +(k+1) minutes, so the default (9, 19, 29) gives
    +10, +20 and +30 minutes. A region whose threshold is infinite is returned as None.
    """
    kind = "euclidean" if cov is None else "mahalanobis"
    out: dict[float, dict[int, np.ndarray | None]] = {}
    for level, thr in thresholds.items():
        thr_arr = np.asarray(thr, dtype=np.float64)
        per_step: dict[int, np.ndarray | None] = {}
        for s in steps:
            cov_s = None if cov is None else np.asarray(cov, dtype=np.float64)[s]
            try:
                per_step[s] = region_for(
                    (lat[s], lon[s]), cov_s, thr_arr[s], kind, cog0_deg=cog0_deg, n=n
                )
            except ValueError:
                per_step[s] = None
        out[float(level)] = per_step
    return out
