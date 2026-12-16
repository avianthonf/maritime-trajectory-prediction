"""History/future windows for trajectory prediction, in a heading-aligned frame.

Each window is anchored at a point t0 of a voyage. Its history is the H points that end
at t0, and its targets are the next ``horizon`` points. Positions are expressed relative
to the anchor: centred on it (local tangent plane) and rotated so that +x points along
the anchor's course over ground and +y points to port. The model therefore learns
motion relative to the vessel's own heading, not compass direction.

Input is a resampled frame with one row per minute per voyage (see ``WindowConfig``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aistraj.config import WindowConfig
from aistraj.data.resample import CAUSAL_COLUMNS
from aistraj.geo import (
    from_heading_frame,
    haversine_m,
    latlon_to_local,
    local_to_latlon,
    to_heading_frame,
)

KN_TO_MS = 0.514444
# Per-window quality flags (ADR 0027). They mark a window and never drop one.
FLAG_KEYS: tuple[str, ...] = ("flag_jump", "flag_speed_mismatch", "flagged")

# DMA ship types grouped into the seven classes used as static model inputs.
# Any type not listed here (including Military, Pleasure, Sailing, Other, Undefined
# and missing values) falls into "other".
SHIP_TYPE_GROUPS: dict[str, str] = {
    "Cargo": "cargo",
    "Tanker": "tanker",
    "Passenger": "passenger",
    "HSC": "hsc",
    "Fishing": "fishing",
    "Tug": "tug_service",
    "Towing": "tug_service",
    "Towing long/wide": "tug_service",
    "Pilot": "tug_service",
    "Port tender": "tug_service",
    "SAR": "tug_service",
    "Law enforcement": "tug_service",
    "Dredging": "tug_service",
    "Diving": "tug_service",
    "Anti-pollution": "tug_service",
    "Medical": "tug_service",
}

GROUP_NAMES: tuple[str, ...] = (
    "cargo",
    "tanker",
    "passenger",
    "hsc",
    "fishing",
    "tug_service",
    "other",
)
_GROUP_INDEX = {name: i for i, name in enumerate(GROUP_NAMES)}


def ship_group(ship_type: object) -> str:
    """Map a DMA ship type to one of ``GROUP_NAMES``. Unknown or missing gives "other"."""
    if not isinstance(ship_type, str):
        return "other"
    return SHIP_TYPE_GROUPS.get(ship_type, "other")


def _steps(minutes: int, interval_s: int) -> int:
    return minutes * 60 // interval_s


def _static_features(length: np.ndarray, width: np.ndarray, groups: list[str]) -> np.ndarray:
    n = len(groups)
    one_hot = np.zeros((n, len(GROUP_NAMES)), dtype=np.float32)
    one_hot[np.arange(n), [_GROUP_INDEX[g] for g in groups]] = 1.0
    length_f = np.nan_to_num(length / 100.0, nan=0.0)
    width_f = np.nan_to_num(width / 100.0, nan=0.0)
    dims_missing = (np.isnan(length) | np.isnan(width)).astype(np.float32)
    return np.concatenate(
        [one_hot, length_f[:, None], width_f[:, None], dims_missing[:, None]], axis=1
    ).astype(np.float32)


def quality_flags(
    hist_lat: np.ndarray,
    hist_lon: np.ndarray,
    hist_sog: np.ndarray,
    fut_lat: np.ndarray,
    fut_lon: np.ndarray,
    *,
    interval_s: int,
    implied_speed_max_kn: float,
    speed_mismatch_kn: float,
) -> dict[str, np.ndarray]:
    """Quality flags of each window (ADR 0027), from positions and reported SOG.

    ``hist_*`` are (N, H) arrays whose last column is the anchor t0, ``fut_*`` are (N, Hz).
    ``flag_jump``: some step of the span (history, then target) implies a speed above
    ``implied_speed_max_kn``. ``flag_speed_mismatch``: the median over the history of
    |reported SOG - position-implied speed| is above ``speed_mismatch_kn``. The implied speed
    of a history point is that of the step ending at it, so the first point has no value.
    ``flagged`` is the OR of the two. Nothing is dropped here.
    """
    n = hist_lat.shape[0]
    lat = np.concatenate([hist_lat, fut_lat], axis=1)
    lon = np.concatenate([hist_lon, fut_lon], axis=1)
    if lat.shape[1] < 2:
        jump = np.zeros(n, dtype=bool)
        mismatch = np.zeros(n, dtype=bool)
    else:
        dist_m = haversine_m(lat[:, :-1], lon[:, :-1], lat[:, 1:], lon[:, 1:])
        implied_kn = dist_m / interval_s / KN_TO_MS
        jump = (implied_kn > implied_speed_max_kn).any(axis=1)
        h = hist_lat.shape[1]
        if h >= 2:
            gap = np.abs(hist_sog[:, 1:] - implied_kn[:, : h - 1])
            mismatch = np.median(gap, axis=1) > speed_mismatch_kn
        else:
            mismatch = np.zeros(n, dtype=bool)
    return {
        "flag_jump": jump,
        "flag_speed_mismatch": mismatch,
        "flagged": jump | mismatch,
    }


def _voyage_windows(
    seg: pd.DataFrame,
    t_ns: np.ndarray,
    cfg: WindowConfig,
    interval_s: int,
    H: int,
    Hz: int,
    stride: int,
    implied_speed_max_kn: float,
    causal: bool,
) -> tuple[dict[str, np.ndarray] | None, dict[str, np.ndarray]]:
    n = len(seg)
    if n < H + Hz:
        return None, _empty_drops()
    anchors = np.arange(H - 1, n - Hz, stride)

    hist_idx = anchors[:, None] - np.arange(H - 1, -1, -1)[None, :]  # (A, H), last col = t0
    fut_idx = anchors[:, None] + np.arange(1, Hz + 1)[None, :]  # (A, Hz)

    lat = seg["lat"].to_numpy(np.float64)
    lon = seg["lon"].to_numpy(np.float64)
    if causal:
        # History and anchor: fixes at or before each time (ADR 0045). Targets stay interpolated.
        pos_lat = seg["lat_c"].to_numpy(np.float64)
        pos_lon = seg["lon_c"].to_numpy(np.float64)
        sog = seg["sog_c"].to_numpy(np.float64)
        cog = seg["cog_c"].to_numpy(np.float64)
    else:
        pos_lat, pos_lon = lat, lon
        sog = seg["sog"].to_numpy(np.float64)
        cog = seg["cog"].to_numpy(np.float64)

    # Drop windows that are (almost) stationary over the history, or lack a causal heading.
    keep = np.median(sog[hist_idx], axis=1) >= cfg.min_median_sog_kn  # NaN compares False
    if causal:
        keep &= np.isfinite(cog[hist_idx]).all(axis=1)
    dropped_at = anchors[~keep]
    dropped = {"mmsi": seg["mmsi"].to_numpy(np.int64)[dropped_at], "t0": t_ns[dropped_at]}
    if not keep.any():
        return None, dropped
    anchors, hist_idx, fut_idx = anchors[keep], hist_idx[keep], fut_idx[keep]

    lat0 = pos_lat[anchors]
    lon0 = pos_lon[anchors]
    cog0 = cog[anchors]
    sog0 = sog[anchors]
    lat0_c, lon0_c, cog0_c = lat0[:, None], lon0[:, None], cog0[:, None]

    hist_lat, hist_lon = pos_lat[hist_idx], pos_lon[hist_idx]
    fut_lat, fut_lon = lat[fut_idx], lon[fut_idx]
    hist_sog = sog[hist_idx]
    hist_cog = cog[hist_idx]

    he, hn = latlon_to_local(hist_lat, hist_lon, lat0_c, lon0_c)
    hx, hy = to_heading_frame(he, hn, cog0_c)
    fe, fn = latlon_to_local(fut_lat, fut_lon, lat0_c, lon0_c)
    fx, fy = to_heading_frame(fe, fn, cog0_c)

    minutes_before = np.arange(H - 1, -1, -1) * interval_s / 60.0
    rel = np.radians(hist_cog - cog0_c)
    x_seq = np.stack(
        [
            hx / 1000.0,
            hy / 1000.0,
            hist_sog / 10.0,
            np.sin(rel),
            np.cos(rel),
            np.broadcast_to(minutes_before / 30.0, hx.shape),
        ],
        axis=-1,
    ).astype(np.float32)

    steps = np.arange(1, Hz + 1, dtype=np.float64)
    speed_ms = sog0 * KN_TO_MS
    y_cv = np.zeros((len(anchors), Hz, 2), dtype=np.float32)
    y_cv[:, :, 0] = speed_ms[:, None] * interval_s * steps[None, :]

    groups = [ship_group(seg["ship_type"].iat[i]) for i in anchors]
    length = seg["length"].to_numpy(np.float64)[anchors]
    width = seg["width"].to_numpy(np.float64)[anchors]

    flags = quality_flags(
        hist_lat,
        hist_lon,
        hist_sog,
        fut_lat,
        fut_lon,
        interval_s=interval_s,
        implied_speed_max_kn=implied_speed_max_kn,
        speed_mismatch_kn=cfg.speed_mismatch_kn,
    )
    return {
        "X_seq": x_seq,
        "X_static": _static_features(length, width, groups),
        "Y": np.stack([fx, fy], axis=-1).astype(np.float32),
        "Y_cv": y_cv,
        "mmsi": seg["mmsi"].to_numpy(np.int64)[anchors],
        "voyage_id": np.full(len(anchors), seg["voyage_id"].iat[0], dtype=object),
        "t0": t_ns[anchors],
        "lat0": lat0,
        "lon0": lon0,
        "cog0": cog0,
        "sog0": sog0,
        "ship_group": np.array(groups, dtype=object),
        "future_lat": fut_lat,
        "future_lon": fut_lon,
        "hist_lat": hist_lat,
        "hist_lon": hist_lon,
        **flags,
    }, dropped


def make_windows(
    df: pd.DataFrame,
    cfg: WindowConfig | None = None,
    *,
    interval_s: int = 60,
    implied_speed_max_kn: float = 40.0,
    causal_anchor: bool = False,
) -> dict[str, np.ndarray]:
    """Windows of every voyage in a resampled frame. See ``make_windows_and_drops``."""
    windows, _ = make_windows_and_drops(
        df,
        cfg,
        interval_s=interval_s,
        implied_speed_max_kn=implied_speed_max_kn,
        causal_anchor=causal_anchor,
    )
    return windows


def make_windows_and_drops(
    df: pd.DataFrame,
    cfg: WindowConfig | None = None,
    *,
    interval_s: int = 60,
    implied_speed_max_kn: float = 40.0,
    causal_anchor: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build history/future windows for every voyage in a resampled frame.

    ``df`` must have each voyage contiguous and ordered by ``ts``, with exactly
    ``interval_s`` seconds between rows (the resample step, ``ResampleConfig.interval_s``).
    ``cfg`` defaults to ``WindowConfig()``. ``implied_speed_max_kn`` is the cleaning limit
    (``CleanConfig.implied_speed_max_kn``) used by the ``flag_jump`` flag. Raises
    ``ValueError`` otherwise. The second value holds the anchors that the stationary filter
    dropped (``mmsi`` and ``t0``, one entry per window), so that they can be counted.
    """
    cfg = cfg or WindowConfig()
    H = _steps(cfg.history_min, interval_s)
    Hz = _steps(cfg.horizon_min, interval_s)
    stride = _steps(cfg.stride_min, interval_s)
    if min(H, Hz, stride) < 1:
        raise ValueError("history, horizon and stride must each span at least one step")
    if len(df) == 0:
        return _empty(H, Hz), _empty_drops()
    if causal_anchor and not set(CAUSAL_COLUMNS) <= set(df.columns):
        raise ValueError(f"causal_anchor needs the columns {CAUSAL_COLUMNS} from resample_all")

    vid = df["voyage_id"].to_numpy(object)
    bounds = np.flatnonzero(vid[1:] != vid[:-1]) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(df)]])
    if len(np.unique(vid[starts])) != len(starts):
        raise ValueError("voyages must be contiguous: a voyage_id appears in two blocks")

    # Normalise to ns: pandas 3 can keep datetimes in microseconds.
    t_all = pd.DatetimeIndex(df["ts"]).as_unit("ns").asi8
    expected_gap = interval_s * 1_000_000_000
    parts: list[dict[str, np.ndarray]] = []
    drops: list[dict[str, np.ndarray]] = []
    for s, e in zip(starts, ends, strict=True):
        t_seg = t_all[s:e]
        if len(t_seg) > 1 and not np.all(np.diff(t_seg) == expected_gap):
            raise ValueError(f"voyage {vid[s]!r} is not sampled every {interval_s} s")
        out, dropped = _voyage_windows(
            df.iloc[s:e], t_seg, cfg, interval_s, H, Hz, stride, implied_speed_max_kn, causal_anchor
        )
        drops.append(dropped)
        if out is not None:
            parts.append(out)
    dropped_all = concat_drops(drops)
    if not parts:
        return _empty(H, Hz), dropped_all
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}, dropped_all


def _empty(H: int, Hz: int) -> dict[str, np.ndarray]:
    shapes = {
        "X_seq": (H, 6),
        "X_static": (len(GROUP_NAMES) + 3,),
        "Y": (Hz, 2),
        "Y_cv": (Hz, 2),
        "future_lat": (Hz,),
        "future_lon": (Hz,),
        "hist_lat": (H,),
        "hist_lon": (H,),
    }
    dtypes = {"X_seq": np.float32, "Y": np.float32, "Y_cv": np.float32, "X_static": np.float32}
    out: dict[str, np.ndarray] = {}
    for key, tail in shapes.items():
        out[key] = np.empty((0, *tail), dtype=dtypes.get(key, np.float64))
    out["mmsi"] = np.empty(0, dtype=np.int64)
    out["t0"] = np.empty(0, dtype=np.int64)
    for key in ("lat0", "lon0", "cog0", "sog0"):
        out[key] = np.empty(0, dtype=np.float64)
    out["voyage_id"] = np.empty(0, dtype=object)
    out["ship_group"] = np.empty(0, dtype=object)
    for key in FLAG_KEYS:
        out[key] = np.empty(0, dtype=bool)
    return out


def _empty_drops() -> dict[str, np.ndarray]:
    """A dropped-window record with no entries."""
    return {"mmsi": np.empty(0, dtype=np.int64), "t0": np.empty(0, dtype=np.int64)}


def concat_drops(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate the dropped-window records of several voyages or shards."""
    return {
        key: np.concatenate([_empty_drops()[key], *(p[key] for p in parts)])
        for key in ("mmsi", "t0")
    }


def windows_to_latlon(
    xy: np.ndarray, lat0: np.ndarray, lon0: np.ndarray, cog0: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map heading-frame offsets ``xy`` of shape (N, T, 2) back to lat/lon degrees.

    ``lat0``, ``lon0`` and ``cog0`` are per-window arrays of shape (N,), taken from the
    window metadata. This is the exact inverse of how ``make_windows`` built ``Y``.
    """
    xy = np.asarray(xy, dtype=np.float64)
    lat0_c = np.asarray(lat0, dtype=np.float64)[:, None]
    lon0_c = np.asarray(lon0, dtype=np.float64)[:, None]
    cog0_c = np.asarray(cog0, dtype=np.float64)[:, None]
    east, north = from_heading_frame(xy[..., 0], xy[..., 1], cog0_c)
    return local_to_latlon(east, north, lat0_c, lon0_c)


def save_windows_npz(path: str, arrays: dict[str, np.ndarray]) -> None:
    """Save window arrays as a compressed .npz. String arrays are stored as unicode."""
    payload = {
        k: (np.asarray(v, dtype=str) if np.asarray(v).dtype == object else np.asarray(v))
        for k, v in arrays.items()
    }
    np.savez_compressed(path, **payload)


def load_windows_npz(path: str) -> dict[str, np.ndarray]:
    """Load arrays written by ``save_windows_npz``. No pickles are used.

    Files written before the quality flags (ADR 0027) have no flag arrays. They load with
    every flag False, so an old build still works, and its windows count as unflagged.
    """
    with np.load(path, allow_pickle=False) as npz:
        out = {k: npz[k] for k in npz.files}
    if "mmsi" in out:
        for key in FLAG_KEYS:
            out.setdefault(key, np.zeros(len(out["mmsi"]), dtype=bool))
    return out
