"""Route novelty: flag test windows whose route is already covered by training windows (ADR 0045).

A test window is ``route_duplicated`` when some training window has its anchor within
``radius_m`` metres and its 30-minute track within ``track_rms_m`` RMS of this window's track.
Both tracks are compared as offsets from their own anchors, at the steps in ``TRACK_STEPS``,
so the anchor distance and the shape of the track are tested separately. Anchors are found by a
KD-tree in a local metric projection; candidates are then checked in chunks to bound memory.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.spatial import cKDTree

EARTH_RADIUS_M = 6_371_008.8
TRACK_STEPS: tuple[int, ...] = (0, 6, 12, 18, 24, 29)
# Any fixed origin works: distances are preserved by the local equirectangular projection.
ORIGIN_LAT = 56.5
ORIGIN_LON = 11.65


def to_metres(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Equirectangular metres about the fixed origin; ``lat`` and ``lon`` share a shape."""
    cos0 = np.cos(np.radians(ORIGIN_LAT))
    x = EARTH_RADIUS_M * cos0 * np.radians(np.asarray(lon, dtype=float) - ORIGIN_LON)
    y = EARTH_RADIUS_M * np.radians(np.asarray(lat, dtype=float) - ORIGIN_LAT)
    return np.stack([x, y], axis=-1)


def window_geometry(
    lat0: np.ndarray, lon0: np.ndarray, hist_lat: np.ndarray, hist_lon: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(anchor_xy (N, 2), offsets (N, len(TRACK_STEPS), 2))`` in metres.

    ``offsets`` are the track positions at ``TRACK_STEPS`` minus the anchor position.
    """
    anchor = to_metres(lat0, lon0)
    steps = list(TRACK_STEPS)
    track = to_metres(np.asarray(hist_lat)[:, steps], np.asarray(hist_lon)[:, steps])
    return anchor, track - anchor[:, None, :]


def route_duplicated(
    test_anchor: np.ndarray,
    test_offsets: np.ndarray,
    train_anchor: np.ndarray,
    train_offsets: np.ndarray,
    *,
    radius_m: float = 1000.0,
    track_rms_m: float = 300.0,
    chunk: int = 5000,
) -> np.ndarray:
    """Boolean per test window: a training window lies on the same route.

    A pair matches when the anchors are within ``radius_m`` and the RMS over steps of the
    distance between the two offset tracks is at most ``track_rms_m``.
    """
    test_anchor = np.asarray(test_anchor, dtype=float)
    train_anchor = np.asarray(train_anchor, dtype=float)
    if test_offsets.shape[1:] != train_offsets.shape[1:]:
        raise ValueError("test and train tracks must have the same steps")
    tree = cKDTree(train_anchor)
    flags = np.zeros(len(test_anchor), dtype=bool)
    for start in range(0, len(test_anchor), chunk):
        stop = min(start + chunk, len(test_anchor))
        neigh = tree.query_ball_point(test_anchor[start:stop], r=radius_m)
        counts = np.fromiter((len(n) for n in neigh), dtype=np.int64, count=stop - start)
        if counts.sum() == 0:
            continue
        i = np.repeat(np.arange(start, stop), counts)
        j = np.fromiter(itertools.chain.from_iterable(neigh), dtype=np.int64, count=counts.sum())
        diff = test_offsets[i] - train_offsets[j]
        rms = np.sqrt((diff**2).sum(axis=2).mean(axis=1))
        flags[i[rms <= track_rms_m]] = True
    return flags
