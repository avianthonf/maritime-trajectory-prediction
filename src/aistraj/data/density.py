"""Traffic density around each window anchor.

For every window the module counts the other vessels that were near the anchor point at the
anchor time. The neighbour snapshot at time ``t0`` holds, for every MMSI in the daily fix
files, its last fix in ``[t0 - 2 min, t0]``. The window's own vessel is excluded. Counts are
made at three great-circle radii (1 km, 2 nautical miles, 5 km) and the distance to the
nearest neighbour is reported up to 20 km. See ADR 0030 for the definition and the choices.

Distances use the spherical model of ``aistraj.geo`` (``haversine_m``). Each position is
embedded as a unit vector and the search is a chord-length query on a ``cKDTree``. A chord of
length ``2 R sin(d / 2R)`` corresponds exactly to a great-circle distance ``d``, so the tree
gives the same answer as ``haversine_m`` with no projection error.

Timestamps are int64 nanoseconds since the epoch (UTC), the same unit as ``t0`` in the window
files (see ``aistraj.data.windows``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from aistraj.geo import R_EARTH

logger = logging.getLogger(__name__)

NS_PER_S = 1_000_000_000
NS_PER_DAY = 86_400 * NS_PER_S
SNAPSHOT_WINDOW_NS = 120 * NS_PER_S  # neighbour fixes are at most 2 minutes old

NM_M = 1852.0
RADII_M: dict[str, float] = {
    "n_1km": 1000.0,
    "n_2nm": 2.0 * NM_M,  # 3704 m
    "n_5km": 5000.0,
}
NN_MAX_M = 20_000.0  # nearest-neighbour distance is NaN beyond this

# Density bins on the 5 km count (the default breakdown measure).
LOW_MAX = 2  # low: 0-2 vessels
MEDIUM_MAX = 9  # medium: 3-9 vessels; high: 10 or more

OUTPUT_COLUMNS = [
    "mmsi",
    "t0",
    "n_1km",
    "n_2nm",
    "n_5km",
    "nn_dist_m",
    "density_bin",
]


@dataclass(frozen=True)
class Fixes:
    """Raw fixes sorted by ``ts``. ``ts`` is int64 nanoseconds (UTC)."""

    ts: np.ndarray
    mmsi: np.ndarray
    lat: np.ndarray
    lon: np.ndarray

    def __len__(self) -> int:
        return len(self.ts)


def chord_for_metres(distance_m: float | np.ndarray) -> np.ndarray:
    """Chord length on the unit sphere for a great-circle distance in metres."""
    return 2.0 * np.sin(np.asarray(distance_m, dtype=np.float64) / (2.0 * R_EARTH))


def metres_for_chord(chord: np.ndarray) -> np.ndarray:
    """Great-circle distance in metres for a unit-sphere chord length (inverse of the above)."""
    c = np.clip(np.asarray(chord, dtype=np.float64) / 2.0, 0.0, 1.0)
    return 2.0 * R_EARTH * np.arcsin(c)


def unit_vectors(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Positions as unit vectors, shape (N, 3)."""
    phi = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lam = np.radians(np.asarray(lon_deg, dtype=np.float64))
    cos_phi = np.cos(phi)
    return np.stack([cos_phi * np.cos(lam), cos_phi * np.sin(lam), np.sin(phi)], axis=-1)


def latest_fixes(
    ts: np.ndarray,
    mmsi: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    t_anchor_ns: int,
    window_ns: int = SNAPSHOT_WINDOW_NS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Last fix per vessel in the closed interval ``[t_anchor - window, t_anchor]``.

    ``ts`` must be sorted ascending. Returns ``(mmsi, lat, lon)`` with one row per vessel,
    sorted by MMSI, so callers can look a vessel up with ``searchsorted``.
    """
    lo = np.searchsorted(ts, t_anchor_ns - window_ns, side="left")
    hi = np.searchsorted(ts, t_anchor_ns, side="right")
    m = mmsi[lo:hi]
    order = np.lexsort((ts[lo:hi], m))  # primary key MMSI, then time
    m = m[order]
    la = lat[lo:hi][order]
    lo_ = lon[lo:hi][order]
    last = np.ones(len(m), dtype=bool)
    last[:-1] = m[1:] != m[:-1]
    return m[last], la[last], lo_[last]


def count_neighbours(
    snap_mmsi: np.ndarray,
    snap_lat: np.ndarray,
    snap_lon: np.ndarray,
    query_mmsi: np.ndarray,
    query_lat: np.ndarray,
    query_lon: np.ndarray,
) -> dict[str, np.ndarray]:
    """Neighbour counts and nearest-neighbour distance for each query window.

    ``snap_mmsi`` must be sorted and unique (as returned by ``latest_fixes``). The query
    vessel's own snapshot fix is never counted. Returns ``n_1km``, ``n_2nm``, ``n_5km``
    (int64) and ``nn_dist_m`` (float64, NaN when no other vessel is within ``NN_MAX_M``).
    """
    n_query = len(query_mmsi)
    n_snap = len(snap_mmsi)
    if n_snap == 0:
        out = {name: np.zeros(n_query, dtype=np.int64) for name in RADII_M}
        out["nn_dist_m"] = np.full(n_query, np.nan)
        return out

    snap_xyz = unit_vectors(snap_lat, snap_lon)
    query_xyz = unit_vectors(query_lat, query_lon)
    tree = cKDTree(snap_xyz)

    # Locate the query vessel in the snapshot (if it reported) to subtract its own fix.
    own_pos = np.minimum(np.searchsorted(snap_mmsi, query_mmsi), n_snap - 1)
    has_own = snap_mmsi[own_pos] == query_mmsi
    own_chord = np.linalg.norm(snap_xyz[own_pos] - query_xyz, axis=1)

    out: dict[str, np.ndarray] = {}
    for name, radius in RADII_M.items():
        chord_r = float(chord_for_metres(radius))
        total = tree.query_ball_point(query_xyz, r=chord_r, return_length=True)
        own_inside = has_own & (own_chord <= chord_r)
        out[name] = (np.asarray(total, dtype=np.int64) - own_inside).astype(np.int64)

    # Two nearest snapshot vessels: the nearest one that is not the query vessel.
    dist, idx = tree.query(query_xyz, k=2, distance_upper_bound=float(chord_for_metres(NN_MAX_M)))
    dist = np.asarray(dist, dtype=np.float64).reshape(n_query, 2)
    idx = np.asarray(idx, dtype=np.int64).reshape(n_query, 2)
    first_is_own = snap_mmsi[np.minimum(idx[:, 0], n_snap - 1)] == query_mmsi
    nn_chord = np.where(first_is_own, dist[:, 1], dist[:, 0])
    found = np.isfinite(nn_chord)
    nn = np.full(n_query, np.nan)
    nn[found] = metres_for_chord(nn_chord[found])
    out["nn_dist_m"] = nn
    return out


def density_bin(n_5km: np.ndarray | int) -> np.ndarray:
    """Map a 5 km neighbour count to ``low`` (0-2), ``medium`` (3-9) or ``high`` (>=10)."""
    n = np.asarray(n_5km)
    return np.select([n <= LOW_MAX, n <= MEDIUM_MAX], ["low", "medium"], default="high")


def read_daily_fixes(path: Path, start_ns: int, end_ns: int) -> Fixes:
    """Read one daily fix file and keep rows with ``start_ns <= ts < end_ns``, sorted by ts."""
    df = pd.read_parquet(path, columns=["ts", "mmsi", "lat", "lon"])
    ts = pd.DatetimeIndex(df["ts"]).as_unit("ns").asi8
    keep = (ts >= start_ns) & (ts < end_ns)
    ts = ts[keep]
    order = np.argsort(ts, kind="stable")
    return Fixes(
        ts=ts[order],
        mmsi=df["mmsi"].to_numpy(np.int64)[keep][order],
        lat=df["lat"].to_numpy(np.float64)[keep][order],
        lon=df["lon"].to_numpy(np.float64)[keep][order],
    )


def _day_file(daily_dir: Path, day_start_ns: int) -> Path:
    day = pd.Timestamp(day_start_ns, unit="ns", tz="UTC").strftime("%Y-%m-%d")
    return daily_dir / f"{day}.parquet"


def load_fixes_for_day(daily_dir: Path, day_start_ns: int) -> Fixes:
    """Fixes that can matter for anchors in one UTC day.

    That is the day's own file plus the last ``SNAPSHOT_WINDOW_NS`` of the previous day. A
    missing previous-day file is logged and treated as empty: anchors in the first two minutes
    of the earliest day then see fewer neighbours. A missing current-day file is an error.
    """
    current = _day_file(daily_dir, day_start_ns)
    if not current.exists():
        raise FileNotFoundError(f"daily fix file missing: {current}")
    end_ns = day_start_ns + NS_PER_DAY
    parts = [read_daily_fixes(current, day_start_ns, end_ns)]
    previous = _day_file(daily_dir, day_start_ns - NS_PER_DAY)
    if previous.exists():
        parts.insert(0, read_daily_fixes(previous, day_start_ns - SNAPSHOT_WINDOW_NS, day_start_ns))
    else:
        logger.warning(
            "previous-day fix file missing, anchors near midnight undercounted: %s", previous
        )
    return Fixes(
        ts=np.concatenate([p.ts for p in parts]),
        mmsi=np.concatenate([p.mmsi for p in parts]),
        lat=np.concatenate([p.lat for p in parts]),
        lon=np.concatenate([p.lon for p in parts]),
    )


def compute_density(split_npz_path: str | Path, daily_dir: str | Path) -> pd.DataFrame:
    """Density features for every window of one split file, in the split file's row order.

    Reads only the ``mmsi``, ``t0``, ``lat0`` and ``lon0`` arrays from the ``.npz``. Windows
    are processed one UTC day at a time. Within a day, all windows that share an anchor
    time use one neighbour snapshot.
    """
    daily_dir = Path(daily_dir)
    with np.load(split_npz_path, allow_pickle=False) as z:
        mmsi = z["mmsi"].astype(np.int64)
        t0 = z["t0"].astype(np.int64)
        lat0 = z["lat0"].astype(np.float64)
        lon0 = z["lon0"].astype(np.float64)
    n = len(t0)
    result: dict[str, np.ndarray] = {
        "n_1km": np.zeros(n, dtype=np.int64),
        "n_2nm": np.zeros(n, dtype=np.int64),
        "n_5km": np.zeros(n, dtype=np.int64),
        "nn_dist_m": np.full(n, np.nan),
    }

    day_of_window = t0 // NS_PER_DAY
    for day in np.unique(day_of_window):
        rows = np.flatnonzero(day_of_window == day)
        fixes = load_fixes_for_day(daily_dir, int(day) * NS_PER_DAY)
        rows = rows[np.argsort(t0[rows], kind="stable")]
        anchors, starts = np.unique(t0[rows], return_index=True)
        ends = np.append(starts[1:], len(rows))
        for anchor, s, e in zip(anchors, starts, ends, strict=True):
            grp = rows[s:e]
            snap_m, snap_la, snap_lo = latest_fixes(
                fixes.ts, fixes.mmsi, fixes.lat, fixes.lon, int(anchor)
            )
            counts = count_neighbours(snap_m, snap_la, snap_lo, mmsi[grp], lat0[grp], lon0[grp])
            for key in result:
                result[key][grp] = counts[key]
        logger.debug("day %s: %d windows, %d anchors", day, len(rows), len(anchors))

    frame = pd.DataFrame(
        {
            "mmsi": mmsi,
            "t0": t0,
            "n_1km": result["n_1km"],
            "n_2nm": result["n_2nm"],
            "n_5km": result["n_5km"],
            "nn_dist_m": result["nn_dist_m"],
        }
    )
    frame["density_bin"] = density_bin(frame["n_5km"].to_numpy())
    return frame[OUTPUT_COLUMNS]
