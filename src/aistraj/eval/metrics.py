"""Error and uncertainty metrics for position forecasts.

Contract. A model returns ``mu`` of shape [N, T, 2] in metres in the heading frame of each
window (x along the anchor course, y to port), and optionally ``cov`` of shape
[N, T, 2, 2] in the same frame. The ground truth is ``windows["Y"]`` in that frame, and
``windows["future_lat"]`` / ``windows["future_lon"]`` in degrees. Horizons 10, 20 and 30
minutes are steps with index 9, 19 and 29 (one step per minute).

Distances in metres between lat/lon points use ``aistraj.geo.haversine_m``. The ellipsoidal
check in ``aistraj.geo.geodesic_m`` is used in the tests of that module, not here.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import scoringrules as sr

from aistraj.data.clean import EARTH_RADIUS_M
from aistraj.data.windows import windows_to_latlon
from aistraj.geo import haversine_m

HORIZON_STEPS: dict[int, int] = {10: 9, 20: 19, 30: 29}
SPEED_BANDS: tuple[tuple[float, float, str], ...] = (
    (1.0, 5.0, "1-5"),
    (5.0, 10.0, "5-10"),
    (10.0, 15.0, "10-15"),
    (15.0, np.inf, "15+"),
)
MANOEUVRE_THRESHOLD_DEG = 20.0
LEVELS: tuple[float, ...] = (0.5, 0.9)

Windows = Mapping[str, np.ndarray]


def _as_mu(mu) -> np.ndarray:
    arr = np.asarray(mu, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[-1] != 2:
        raise ValueError(f"mu must have shape [N, T, 2], got {arr.shape}")
    return arr


def _as_cov(cov) -> np.ndarray:
    arr = np.asarray(cov, dtype=np.float64)
    if arr.ndim != 4 or arr.shape[-2:] != (2, 2):
        raise ValueError(f"cov must have shape [N, T, 2, 2], got {arr.shape}")
    return arr


def _det2(cov: np.ndarray) -> np.ndarray:
    return cov[..., 0, 0] * cov[..., 1, 1] - cov[..., 0, 1] * cov[..., 1, 0]


def _quad_form(cov: np.ndarray, d: np.ndarray) -> np.ndarray:
    """d^T cov^{-1} d for 2x2 covariances, closed form. ``d`` has shape [..., 2]."""
    a = cov[..., 0, 0]
    b = cov[..., 0, 1]
    c = cov[..., 1, 1]
    dx = d[..., 0]
    dy = d[..., 1]
    return (c * dx * dx - 2.0 * b * dx * dy + a * dy * dy) / _det2(cov)


# ---------------------------------------------------------------------------
# Position errors
# ---------------------------------------------------------------------------


def displacement_errors(mu, windows: Windows) -> np.ndarray:
    """Haversine error in metres between the predicted and true position, shape [N, T].

    ``mu`` is mapped back to lat/lon with the window anchor (``windows_to_latlon``), then
    compared with ``future_lat`` / ``future_lon``.
    """
    mu = _as_mu(mu)
    lat, lon = windows_to_latlon(mu, windows["lat0"], windows["lon0"], windows["cog0"])
    return haversine_m(
        lat,
        lon,
        np.asarray(windows["future_lat"], dtype=np.float64),
        np.asarray(windows["future_lon"], dtype=np.float64),
    )


def true_direction(Y) -> np.ndarray:
    """Unit direction of travel at each future step, shape [N, T, 2], heading frame.

    Central difference Y[k+1] - Y[k-1]; the first and last steps use one-sided differences
    inside the future (Y[1] - Y[0] and Y[T-1] - Y[T-2]). A step with no movement falls back
    to the +x axis, which is the anchor course.
    """
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim != 3 or Y.shape[1] < 2:
        raise ValueError("Y must have shape [N, T, 2] with T >= 2")
    d = np.empty_like(Y)
    d[:, 0] = Y[:, 1] - Y[:, 0]
    d[:, -1] = Y[:, -1] - Y[:, -2]
    d[:, 1:-1] = Y[:, 2:] - Y[:, :-2]
    norm = np.hypot(d[..., 0], d[..., 1])
    still = norm < 1e-9
    unit = d / np.where(still, 1.0, norm)[..., None]
    unit[still] = np.array([1.0, 0.0])
    return unit


def along_cross_track(mu, Y, windows: Windows | None = None) -> dict[str, np.ndarray]:
    """Split the error ``mu - Y`` into along-track and cross-track parts, each [N, T].

    The direction is the true local direction of travel (``true_direction``). ``along`` is
    positive when the prediction is ahead of the truth. ``cross`` is positive to port.
    ``windows`` is accepted so every metric takes the same arguments; it is not used.
    Returns keys ``along``, ``cross``, ``along_abs`` and ``cross_abs``.
    """
    mu = _as_mu(mu)
    Y = np.asarray(Y, dtype=np.float64)
    e = mu - Y
    u = true_direction(Y)
    along = e[..., 0] * u[..., 0] + e[..., 1] * u[..., 1]
    cross = -e[..., 0] * u[..., 1] + e[..., 1] * u[..., 0]
    return {
        "along": along,
        "cross": cross,
        "along_abs": np.abs(along),
        "cross_abs": np.abs(cross),
    }


def ade_fde(err) -> tuple[np.ndarray, np.ndarray]:
    """Average and final displacement error per window, from errors [N, T].

    ADE is the mean over all T steps. FDE is the error at the last step (30 min).
    """
    err = np.asarray(err, dtype=np.float64)
    return err.mean(axis=1), err[:, -1]


# ---------------------------------------------------------------------------
# Probabilistic metrics
# ---------------------------------------------------------------------------


def gaussian_nll(mu, cov, Y) -> np.ndarray:
    """Negative log-likelihood of Y under N(mu, cov), per window and step, shape [N, T].

    Closed form for 2x2 covariances: log(2 pi) + 0.5 log det + 0.5 d^T cov^{-1} d.
    """
    mu = _as_mu(mu)
    cov = _as_cov(cov)
    d = np.asarray(Y, dtype=np.float64) - mu
    return np.log(2.0 * np.pi) + 0.5 * np.log(_det2(cov)) + 0.5 * _quad_form(cov, d)


def mahalanobis(mu, cov, Y) -> np.ndarray:
    """Mahalanobis distance of Y from N(mu, cov), shape [N, T]. Not squared."""
    mu = _as_mu(mu)
    cov = _as_cov(cov)
    d = np.asarray(Y, dtype=np.float64) - mu
    return np.sqrt(np.maximum(_quad_form(cov, d), 0.0))


def raw_radius(level: float) -> float:
    """Mahalanobis radius of the uncalibrated Gaussian p-region: sqrt(-2 ln(1 - p))."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    return float(np.sqrt(-2.0 * np.log1p(-level)))


def region_area_km2(cov, radius) -> np.ndarray:
    """Area of the Mahalanobis ellipse {d : d^T cov^{-1} d <= radius^2}, in km^2.

    Area = pi * radius^2 * sqrt(det cov) with cov in m^2, divided by 1e6. ``radius`` is a
    dimensionless Mahalanobis threshold and broadcasts against the [N, T] grid.
    """
    cov = _as_cov(cov)
    r = np.asarray(radius, dtype=np.float64)
    return np.pi * r * r * np.sqrt(np.maximum(_det2(cov), 0.0)) / 1e6


def circle_area_km2(radius_m) -> np.ndarray:
    """Area of a circle of radius ``radius_m`` metres, in km^2."""
    r = np.asarray(radius_m, dtype=np.float64)
    return np.pi * r * r / 1e6


def coverage(scores, threshold) -> np.ndarray:
    """Fraction of ``scores`` that are at most ``threshold``, averaged over axis 0.

    ``scores`` of shape [N] gives a scalar. Shape [N, T] with a threshold of shape [T]
    gives one coverage per step.
    """
    return np.mean(np.asarray(scores) <= threshold, axis=0)


def _chol_like(cov: np.ndarray) -> np.ndarray:
    """A factor L with L L^T = cov, from an eigendecomposition (robust to near-singular cov)."""
    w, v = np.linalg.eigh(cov)
    return v * np.sqrt(np.maximum(w, 0.0))[..., None, :]


def energy_score_gaussian(mu, cov, Y, n_samples: int = 100, seed: int = 0) -> np.ndarray:
    """Energy score of N(mu, cov) against Y, per window and step, shape [N, T].

    Draws ``n_samples`` samples per (window, step) and uses ``scoringrules.energy_score``.
    Windows are processed in chunks so the pairwise term stays in memory.
    """
    mu = _as_mu(mu)
    cov = _as_cov(cov)
    Y = np.asarray(Y, dtype=np.float64)
    N, T = mu.shape[:2]
    L = _chol_like(cov)
    rng = np.random.default_rng(seed)
    out = np.empty((N, T), dtype=np.float64)
    # The pairwise term holds n * T * M * M * 2 floats; keep each chunk near 200 MB.
    chunk = max(1, int(2.0e8 // (T * n_samples * n_samples * 16)))
    for start in range(0, N, chunk):
        sl = slice(start, min(N, start + chunk))
        n = sl.stop - sl.start
        z = rng.standard_normal((n, T, n_samples, 2))
        fct = mu[sl][:, :, None, :] + np.einsum("ntij,ntmj->ntmi", L[sl], z)
        out[sl] = sr.es_ensemble(Y[sl], fct, m_axis=-2, v_axis=-1)
    return out


# ---------------------------------------------------------------------------
# Breakdowns
# ---------------------------------------------------------------------------


def speed_band_labels(sog_kn) -> np.ndarray:
    """Speed band label per window for speed over ground in knots.

    Bands are [1, 5), [5, 10), [10, 15) and [15, inf). Values below 1 kn, and missing
    values, get ``None`` and are dropped from the breakdown.
    """
    sog = np.asarray(sog_kn, dtype=np.float64)
    out = np.full(sog.shape, None, dtype=object)
    for lo, hi, label in SPEED_BANDS:
        out[(sog >= lo) & (sog < hi)] = label
    return out


def manoeuvre_angle_deg(Y) -> np.ndarray:
    """Absolute change of course in degrees over the future, from the first and last segment.

    The angle is between Y[1] - Y[0] and Y[T-1] - Y[T-2] (both in the heading frame). A
    zero-length segment gives 0 degrees.
    """
    Y = np.asarray(Y, dtype=np.float64)
    first = Y[:, 1] - Y[:, 0]
    last = Y[:, -1] - Y[:, -2]
    dot = first[:, 0] * last[:, 0] + first[:, 1] * last[:, 1]
    cross = first[:, 0] * last[:, 1] - first[:, 1] * last[:, 0]
    return np.degrees(np.abs(np.arctan2(cross, dot)))


def manoeuvre_labels(Y) -> np.ndarray:
    """Label "manoeuvring" when the course changes by more than 20 degrees, else "straight"."""
    angle = manoeuvre_angle_deg(Y)
    return np.where(angle > MANOEUVRE_THRESHOLD_DEG, "manoeuvring", "straight").astype(object)


PAST_SPAN_FIXES = 5
SLOW_SOG_KN = 3.0
PAST_LABELS = ("straight", "manoeuvring", "slow")


def past_heading_change_deg(hist_lat, hist_lon, span: int = PAST_SPAN_FIXES) -> np.ndarray:
    """Absolute course change in degrees between the first and last ``span`` history fixes, (N,).

    The history is ordered oldest to newest, one fix per minute, with the anchor last. The
    course over the first ``span`` fixes is the displacement from the first to the ``span``-th
    fix, and the course over the last ``span`` fixes is the displacement from the
    ``(H - span)``-th to the last fix. Each displacement covers ``span - 1`` minutes, so it
    averages out fix-to-fix GPS jitter. The result is the angle between the two, in [0, 180].
    A zero displacement has no course and gives 0 degrees. Uses only the history.
    """
    lat = np.asarray(hist_lat, dtype=np.float64)
    lon = np.asarray(hist_lon, dtype=np.float64)
    if lat.shape != lon.shape or lat.ndim != 2:
        raise ValueError("hist_lat and hist_lon must be the same 2-D shape (N, H)")
    if span < 2 or 2 * span > lat.shape[1]:
        raise ValueError("span must be at least 2 and the two spans must fit in the history")
    ref_lat = np.deg2rad(lat[:, -1:])
    x = np.deg2rad(lon - lon[:, -1:]) * np.cos(ref_lat) * EARTH_RADIUS_M
    y = np.deg2rad(lat - lat[:, -1:]) * EARTH_RADIUS_M
    ax, ay = x[:, span - 1] - x[:, 0], y[:, span - 1] - y[:, 0]
    bx, by = x[:, -1] - x[:, -span], y[:, -1] - y[:, -span]
    dot = ax * bx + ay * by
    cross = ax * by - ay * bx
    return np.degrees(np.abs(np.arctan2(cross, dot)))


def past_manoeuvre_labels(
    hist_lat,
    hist_lon,
    hist_sog_kn,
    threshold_deg: float = MANOEUVRE_THRESHOLD_DEG,
    slow_kn: float = SLOW_SOG_KN,
) -> np.ndarray:
    """Past-only label per window: "slow", "manoeuvring" or "straight".

    "slow" when the median history SOG is below ``slow_kn`` knots, whatever the course: at that
    speed GPS jitter, not steering, moves the fixes. Otherwise "manoeuvring" when the past course
    change (``past_heading_change_deg``) is above ``threshold_deg``, else "straight". The label
    uses only the history, so it does not select on the outcome.
    """
    sog = np.asarray(hist_sog_kn, dtype=np.float64)
    lat = np.asarray(hist_lat, dtype=np.float64)
    if sog.shape != lat.shape:
        raise ValueError("hist_sog_kn must have the shape of hist_lat")
    if not np.all(np.isfinite(sog)):
        raise ValueError("history SOG must be finite for every window")
    angle = past_heading_change_deg(hist_lat, hist_lon)
    labels = np.where(angle > threshold_deg, "manoeuvring", "straight").astype(object)
    labels[np.median(sog, axis=1) < slow_kn] = "slow"
    return labels


def breakdown(err, windows: Windows, by: str) -> pd.DataFrame:
    """Error summary per group, for ``by`` in {"ship_group", "speed_band", "manoeuvre",
    "density_bin"}.

    ``density_bin`` reads the ``density_bin`` array, which the runner joins from the density
    sidecar (ADR 0030). Returns one row per group with the window count, the vessel count
    (distinct MMSI), and the mean and median error at 10, 20 and 30 minutes. Windows with no
    group label are dropped.
    """
    err = np.asarray(err, dtype=np.float64)
    if err.ndim != 2 or err.shape[1] < 30:
        raise ValueError("err must have shape [N, T] with T >= 30")
    if by == "ship_group":
        labels = np.asarray(windows["ship_group"], dtype=object)
    elif by == "speed_band":
        labels = speed_band_labels(windows["sog0"])
    elif by == "manoeuvre":
        labels = manoeuvre_labels(windows["Y"])
    elif by == "density_bin":
        labels = np.asarray(windows["density_bin"], dtype=object)
    else:
        raise ValueError(f"unknown breakdown {by!r}")

    frame = pd.DataFrame(
        {
            "group": labels,
            "mmsi": np.asarray(windows["mmsi"]),
            "e10": err[:, HORIZON_STEPS[10]],
            "e20": err[:, HORIZON_STEPS[20]],
            "e30": err[:, HORIZON_STEPS[30]],
        }
    ).dropna(subset=["group"])
    grouped = frame.groupby("group", sort=True)
    out = pd.DataFrame(
        {
            "count": grouped.size(),
            "vessels": grouped["mmsi"].nunique(),
            "mean_err_10_m": grouped["e10"].mean(),
            "median_err_10_m": grouped["e10"].median(),
            "mean_err_20_m": grouped["e20"].mean(),
            "median_err_20_m": grouped["e20"].median(),
            "mean_err_30_m": grouped["e30"].mean(),
            "median_err_30_m": grouped["e30"].median(),
        }
    )
    out.index.name = by
    return out.reset_index()


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------


def _pct(level: float) -> str:
    return str(int(round(level * 100)))


def _row_specs(T: int) -> list[tuple[str, list[int]]]:
    """Horizon rows: 10, 20 and 30 minutes are single steps. ADE averages all steps."""
    return [
        ("10", [HORIZON_STEPS[10]]),
        ("20", [HORIZON_STEPS[20]]),
        ("30", [HORIZON_STEPS[30]]),
        ("ADE", list(range(T))),
        ("FDE", [T - 1]),
    ]


def summarize(
    model_name: str,
    mu,
    cov,
    windows: Windows,
    calib=None,
    inference_ms: float | None = None,
    energy_samples: int | None = None,
    inference_device: str | None = None,
) -> pd.DataFrame:
    """One row per horizon (10, 20, 30), plus ADE and FDE rows, for one model.

    Error columns are always present. Uncertainty columns appear when ``cov`` or ``calib``
    is given:

    * ``nll`` and ``raw_coverage_50`` / ``raw_coverage_90`` (uncalibrated Gaussian, needs
      ``cov``).
    * ``coverage_50`` / ``coverage_90`` and ``area_50_km2_*`` / ``area_90_km2_*`` from the
      fitted ``calib`` (``ConformalCalibrator``) when given. Without ``calib`` the areas
      are those of the raw Gaussian region, and the conformal coverage columns are NaN.
    * ``energy_score_m`` when ``energy_samples`` is given (needs ``cov``).

    Area columns end in ``_mean`` and ``_median``. The ADE and FDE rows use the mean over
    all steps and the final step respectively. Window-level areas are averaged over the
    steps in each row.
    """
    mu = _as_mu(mu)
    Y = np.asarray(windows["Y"], dtype=np.float64)
    cov_arr = None if cov is None else _as_cov(cov)
    err = displacement_errors(mu, windows)
    if err.shape[1] < max(HORIZON_STEPS.values()) + 1:
        raise ValueError("summarize needs windows with at least 30 future steps")
    ac = along_cross_track(mu, Y)
    n_windows = len(err)
    n_vessels = int(len(np.unique(np.asarray(windows["mmsi"]))))
    has_unc = cov_arr is not None or calib is not None

    nll = raw_hit = raw_area = conf_hit = conf_area = energy = None
    if cov_arr is not None:
        nll = gaussian_nll(mu, cov_arr, Y)
        maha = mahalanobis(mu, cov_arr, Y)
        raw_hit = {p: maha <= raw_radius(p) for p in LEVELS}
        raw_area = {p: region_area_km2(cov_arr, raw_radius(p)) for p in LEVELS}
        if energy_samples:
            energy = energy_score_gaussian(mu, cov_arr, Y, n_samples=energy_samples)
    if calib is not None:
        conf_hit = calib.hits(mu, cov_arr, Y)
        conf_area = calib.areas_km2(cov_arr)
    area_src = conf_area if calib is not None else raw_area
    hit_src = conf_hit if calib is not None else None

    rows: list[dict] = []
    for label, sel in _row_specs(err.shape[1]):
        e_win = err[:, sel].mean(axis=1)
        row: dict = {
            "model": model_name,
            "horizon": label,
            "n_windows": n_windows,
            "n_vessels": n_vessels,
            "mean_err_m": float(e_win.mean()),
            "median_err_m": float(np.median(e_win)),
            "p90_err_m": float(np.percentile(e_win, 90)),
            "mean_along_abs_m": float(ac["along_abs"][:, sel].mean()),
            "mean_cross_abs_m": float(ac["cross_abs"][:, sel].mean()),
        }
        if has_unc:
            for p in LEVELS:
                key = _pct(p)
                row[f"coverage_{key}"] = (
                    float(hit_src[p][:, sel].mean()) if hit_src is not None else np.nan
                )
                if raw_hit is not None:
                    row[f"raw_coverage_{key}"] = float(raw_hit[p][:, sel].mean())
                if area_src is not None:
                    a_win = np.broadcast_to(area_src[p], err.shape)[:, sel].mean(axis=1)
                    row[f"area_{key}_km2_mean"] = float(a_win.mean())
                    row[f"area_{key}_km2_median"] = float(np.median(a_win))
            row["nll"] = float(nll[:, sel].mean()) if nll is not None else np.nan
            if energy is not None:
                row["energy_score_m"] = float(energy[:, sel].mean())
        row["inference_ms_per_sample"] = np.nan if inference_ms is None else float(inference_ms)
        # "gpu" or "cpu": the times of GPU-precomputed predictions are not CPU times.
        row["inference_device"] = inference_device
        rows.append(row)
    return pd.DataFrame(rows)
