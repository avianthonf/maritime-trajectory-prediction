"""Regular resampling of cleaned AIS voyages onto a fixed time grid.

Each voyage is put on a grid of ``interval_s`` seconds, aligned to the epoch so that a
60-second grid falls on whole minutes. The first grid point is the first multiple of the
interval at or after the first fix, and the last is the last multiple at or before the final
fix. Positions are interpolated linearly in a local equirectangular frame centred on the
voyage's mean position. SOG and COG are interpolated over their valid values; a voyage with no
valid values gets them derived from consecutive positions. Static columns are carried forward.

With ``causal_anchor`` (ADR 0046) the frame also gets ``CAUSAL_COLUMNS``: at each grid time, the
position of the last fix at or before it, dead-reckoned to that time with its SOG and COG (held
when they are missing), and the last valid SOG and COG at or before it. The interpolated
columns are kept as the targets. Interpolation at a grid time uses the next raw fix, which a
forecaster at that time cannot see.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aistraj.config import ResampleConfig
from aistraj.data.clean import EARTH_RADIUS_M, KN_PER_M_S, haversine_m

STATIC_COLUMNS = ["voyage_id", "mmsi", "ship_type", "width", "length", "name"]
OUTPUT_COLUMNS = [
    "voyage_id",
    "mmsi",
    "ts",
    "lat",
    "lon",
    "sog",
    "cog",
    "ship_type",
    "width",
    "length",
    "name",
]
CAUSAL_COLUMNS = ["lat_c", "lon_c", "sog_c", "cog_c"]


def _epoch_seconds(ts: pd.Series) -> np.ndarray:
    return (ts - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy(dtype=float)


def _per_fix(segment_values: np.ndarray) -> np.ndarray:
    """Give each fix the value of the segment that ends at it; the first fix takes the first."""
    if len(segment_values) == 0:
        return np.array([np.nan])
    return np.concatenate([segment_values[:1], segment_values])


def _derived_sog_kn(lat: np.ndarray, lon: np.ndarray, t_s: np.ndarray) -> np.ndarray:
    """Speed in knots over each segment, from position differences, per fix."""
    if len(t_s) < 2:
        return _per_fix(np.array([]))
    dist = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    dt = np.diff(t_s)
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = np.where(dt > 0, dist / dt * KN_PER_M_S, np.nan)
    return _per_fix(speed)


def _derived_cog_deg(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Initial bearing in degrees over each segment, from positions, per fix (NaN if static)."""
    if len(lat) < 2:
        return _per_fix(np.array([]))
    phi1, phi2 = np.radians(lat[:-1]), np.radians(lat[1:])
    dlmb = np.radians(lon[1:] - lon[:-1])
    x = np.sin(dlmb) * np.cos(phi2)
    y = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlmb)
    bearing = np.mod(np.degrees(np.arctan2(x, y)), 360.0)
    moved = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:]) > 0
    return _per_fix(np.where(moved, bearing, np.nan))


def _interp_valid(t_src: np.ndarray, values: np.ndarray, t_grid: np.ndarray) -> np.ndarray | None:
    """Linear interpolation over the finite values only; None if there are none."""
    valid = np.isfinite(values)
    if not valid.any():
        return None
    return np.interp(t_grid, t_src[valid], values[valid])


def _interp_angle_deg(
    t_src: np.ndarray, angles: np.ndarray, t_grid: np.ndarray
) -> np.ndarray | None:
    """Interpolate headings via sin and cos, so 359 and 1 average to 0 and not 180."""
    valid = np.isfinite(angles)
    if not valid.any():
        return None
    rad = np.radians(angles[valid])
    s = np.interp(t_grid, t_src[valid], np.sin(rad))
    c = np.interp(t_grid, t_src[valid], np.cos(rad))
    return np.mod(np.degrees(np.arctan2(s, c)), 360.0)


def _destination(
    lat: np.ndarray, lon: np.ndarray, bearing_deg: np.ndarray, dist_m: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Point reached from (lat, lon) along a great circle; the spherical direct formula."""
    delta = dist_m / EARTH_RADIUS_M
    theta = np.radians(bearing_deg)
    phi1 = np.radians(lat)
    sin_phi2 = np.sin(phi1) * np.cos(delta) + np.cos(phi1) * np.sin(delta) * np.cos(theta)
    phi2 = np.arcsin(np.clip(sin_phi2, -1.0, 1.0))
    lam_step = np.arctan2(
        np.sin(theta) * np.sin(delta) * np.cos(phi1),
        np.cos(delta) - np.sin(phi1) * sin_phi2,
    )
    return np.degrees(phi2), lon + np.degrees(lam_step)


def _causal_kinematics(
    t: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    sog: np.ndarray,
    cog: np.ndarray,
    grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Position, SOG and COG at each grid time, from fixes at or before it only.

    ``t`` is sorted and ``grid[0] >= t[0]``, so every grid time has a last fix at or before it.
    The position is that fix dead-reckoned with its last valid SOG and COG, or held if none.
    """
    last = np.searchsorted(t, grid, side="right") - 1
    sog_last = pd.Series(sog).ffill().to_numpy()[last]
    cog_last = pd.Series(cog).ffill().to_numpy()[last]
    dt = grid - t[last]
    dist = np.where(np.isfinite(sog_last), sog_last / KN_PER_M_S * dt, 0.0)
    bearing = np.where(np.isfinite(cog_last), cog_last, 0.0)
    lat_c, lon_c = _destination(lat[last], lon[last], bearing, dist)
    return lat_c, lon_c, sog_last, cog_last


def _empty(causal: bool = False) -> pd.DataFrame:
    columns = OUTPUT_COLUMNS + (CAUSAL_COLUMNS if causal else [])
    return pd.DataFrame(columns=columns).astype(
        {"ts": "datetime64[ns, UTC]", "lat": float, "lon": float, "sog": float, "cog": float}
    )


def resample_voyage(
    df_voyage: pd.DataFrame, interval_s: int, causal_anchor: bool = False
) -> pd.DataFrame:
    """Resample one voyage (rows sharing a ``voyage_id``) onto a regular grid.

    Returns rows with ``OUTPUT_COLUMNS`` (and ``CAUSAL_COLUMNS`` when ``causal_anchor``). The
    grid is epoch-aligned, runs from the first multiple of ``interval_s`` at or after the first
    fix to the last at or before the final fix, and is empty if the voyage is shorter than one
    interval.
    """
    if df_voyage.empty:
        return _empty(causal_anchor)
    v = df_voyage.sort_values("ts", kind="stable")
    t = _epoch_seconds(v["ts"])
    t_start = np.ceil(t[0] / interval_s) * interval_s
    t_end = np.floor(t[-1] / interval_s) * interval_s
    if t_end < t_start:
        return _empty(causal_anchor)
    grid = np.arange(t_start, t_end + 0.5 * interval_s, interval_s)

    lat = v["lat"].to_numpy(dtype=float)
    lon = v["lon"].to_numpy(dtype=float)
    lat0 = lat.mean()
    lon0 = lon.mean()
    cos0 = np.cos(np.radians(lat0))
    x = EARTH_RADIUS_M * cos0 * np.radians(lon - lon0)
    y = EARTH_RADIUS_M * np.radians(lat - lat0)
    x_g = np.interp(grid, t, x)
    y_g = np.interp(grid, t, y)
    lat_g = lat0 + np.degrees(y_g / EARTH_RADIUS_M)
    lon_g = lon0 + np.degrees(x_g / (EARTH_RADIUS_M * cos0))

    sog_g = _interp_valid(t, v["sog"].to_numpy(dtype=float), grid)
    if sog_g is None:
        sog_g = _interp_valid(t, _derived_sog_kn(lat, lon, t), grid)
    cog_g = _interp_angle_deg(t, v["cog"].to_numpy(dtype=float), grid)
    if cog_g is None:
        cog_g = _interp_angle_deg(t, _derived_cog_deg(lat, lon), grid)

    static = v[STATIC_COLUMNS].ffill().bfill()
    last_fix_at_or_before = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(v) - 1)
    static_g = static.iloc[last_fix_at_or_before].reset_index(drop=True)

    kinematic = pd.DataFrame(
        {
            "ts": pd.to_datetime(grid, unit="s", utc=True).astype("datetime64[ns, UTC]"),
            "lat": lat_g,
            "lon": lon_g,
            "sog": sog_g if sog_g is not None else np.full(len(grid), np.nan),
            "cog": cog_g if cog_g is not None else np.full(len(grid), np.nan),
        }
    )
    columns = OUTPUT_COLUMNS
    if causal_anchor:
        sog_src = v["sog"].to_numpy(dtype=float)
        if not np.isfinite(sog_src).any():
            sog_src = _derived_sog_kn(lat, lon, t)
        cog_src = v["cog"].to_numpy(dtype=float)
        if not np.isfinite(cog_src).any():
            cog_src = _derived_cog_deg(lat, lon)
        lat_c, lon_c, sog_c, cog_c = _causal_kinematics(t, lat, lon, sog_src, cog_src, grid)
        kinematic = kinematic.assign(lat_c=lat_c, lon_c=lon_c, sog_c=sog_c, cog_c=cog_c)
        columns = OUTPUT_COLUMNS + CAUSAL_COLUMNS
    return pd.concat([static_g, kinematic], axis=1)[columns]


def resample_all(df_clean: pd.DataFrame, cfg: ResampleConfig) -> pd.DataFrame:
    """Resample every voyage in ``df_clean`` (which needs a ``voyage_id``) at ``cfg.interval_s``.

    Returns one frame with ``OUTPUT_COLUMNS`` (plus ``CAUSAL_COLUMNS`` if ``cfg.causal_anchor``),
    voyages in ``voyage_id`` order.
    """
    parts = [
        resample_voyage(group, cfg.interval_s, cfg.causal_anchor)
        for _, group in df_clean.groupby("voyage_id", sort=True)
    ]
    parts = [p for p in parts if len(p)]
    if not parts:
        return _empty(cfg.causal_anchor)
    return pd.concat(parts, ignore_index=True)
