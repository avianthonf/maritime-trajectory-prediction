"""Harbour-approach and crossing-traffic case studies: deterministic selectors on the test set.

Both selectors return a ``CaseChoice`` (the window index, the rule text and the value the rule
looks at), like ``report.select_cases``. Windows must be plausible: finite values and a longest
1-minute step under 600 m over history and truth, as in ``report.select_cases``.

Harbour approach
    The future ends within ``HARBOUR_RADIUS_M`` of a port in ``PORTS``, the vessel was moving at
    least ``HARBOUR_MIN_SPEED_KN`` at the start of the history, and its speed over the last 10
    minutes of the truth is at most ``HARBOUR_SLOW_RATIO`` of the speed over the first 10 history
    minutes. The candidate with the smallest ratio is chosen (the sharpest slow-down).

Crossing traffic
    A window in the high-density bin (ADR 0030) whose anchor course differs from the dominant
    flow of its grid cell by at least ``CROSSING_MIN_COURSE_DIFF_DEG``, at a mean speed of at
    least 8 kn. The dominant flow of a cell is the circular mean course of its windows, used only
    if the cell has at least ``CROSSING_FLOW_MIN_WINDOWS`` windows and a mean resultant length of
    at least ``CROSSING_FLOW_MIN_RESULTANT`` (one direction of travel dominates). The largest
    difference is chosen. If no window qualifies, the fallback is a window within
    ``FERRY_RADIUS_M`` of the Helsingør to Helsingborg ferry line (the strait is two-way, so
    course is not used there).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

import numpy as np

from aistraj.geo import haversine_m
from aistraj.viz.report import CaseChoice
from aistraj.viz.spatial import GRID_DEG

KN_PER_M_MIN = 1.0 / (60.0 * 0.514444)  # metres per minute to knots
HARBOUR_RADIUS_M = 2000.0
HARBOUR_MIN_SPEED_KN = 6.0
HARBOUR_SLOW_RATIO = 0.5
CROSSING_MIN_COURSE_DIFF_DEG = 60.0
CROSSING_MIN_SPEED_KN = 8.0
CROSSING_FLOW_MIN_WINDOWS = 30
CROSSING_FLOW_MIN_RESULTANT = 0.7
FERRY_RADIUS_M = 3000.0
MAX_STEP_M_MIN = 600.0
HARBOUR_RULE = (
    "future ends within 2 km of a port, at least 6 kn over the first 10 history minutes, "
    "last 10 minutes of the truth at most half of that speed (value: last/first speed ratio)"
)
CROSSING_RULE = (
    "high-density bin, mean speed at least 8 kn, course at the anchor at least 60 deg from the "
    "dominant course of its 0.05 deg cell (value: course difference in deg)"
)
FERRY_RULE = (
    "fallback: anchor within 3 km of the Helsingør to Helsingborg ferry line, mean speed at least "
    "8 kn (value: mean speed in kn); no course rule, the strait is two-way"
)

# Approximate port positions (WGS 84, degrees), to about 1 km, from the public location of each
# harbour; they were not surveyed. Each lies inside the study box lat 55 to 58, lon 10.3 to 13.
# Aarhus (56.15 N, 10.21 E) is left out because its longitude is outside the box.
PORTS: dict[str, tuple[float, float]] = {
    "Copenhagen": (55.690, 12.600),  # Copenhagen harbour, central part
    "Helsingør": (56.039, 12.615),  # Helsingør ferry terminal (ferry to Helsingborg)
    "Helsingborg": (56.047, 12.695),  # Helsingborg ferry terminal
    "Malmö": (55.607, 12.995),  # Malmö harbour
    "Frederikshavn": (57.440, 10.550),  # Frederikshavn harbour
    "Göteborg": (57.690, 11.880),  # Göteborg harbour, Torskan area
}
FERRY_LINE = ("Helsingør", "Helsingborg")

__all__ = [
    "PORTS",
    "future_speed_kn",
    "dominant_flow",
    "select_crossing",
    "select_harbour",
]


def future_speed_kn(data: Mapping[str, np.ndarray], minutes: int = 10) -> np.ndarray:
    """Mean speed (kn) over the last ``minutes`` of the true future, from its 1-minute steps."""
    lat = np.concatenate(
        [np.asarray(data["hist_lat"])[:, -1:], np.asarray(data["future_lat"])], axis=1
    )
    lon = np.concatenate(
        [np.asarray(data["hist_lon"])[:, -1:], np.asarray(data["future_lon"])], axis=1
    )
    steps = _steps_m(lat, lon)
    return steps[:, -minutes:].mean(axis=1) * KN_PER_M_MIN


def _steps_m(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Metres between consecutive points of each row (equirectangular, local scale)."""
    lat0 = np.radians(lat[:, :1])
    x = np.radians(lon) * np.cos(lat0) * 6_371_000.0
    y = np.radians(lat) * 6_371_000.0
    return np.hypot(np.diff(x, axis=1), np.diff(y, axis=1))


def _wrap_abs_deg(a: np.ndarray) -> np.ndarray:
    return np.abs((a + 180.0) % 360.0 - 180.0)


def _pct_rank(err: np.ndarray) -> np.ndarray:
    out = np.full(err.shape, np.nan)
    finite = np.isfinite(err)
    if finite.any():
        order = np.argsort(err[finite])
        ranks = np.empty(order.size)
        ranks[order] = np.arange(order.size)
        out[finite] = 100.0 * ranks / max(order.size - 1, 1)
    return out


def _plausible(kin: Mapping[str, np.ndarray]) -> np.ndarray:
    """Windows whose longest 1-minute step is finite and under ``MAX_STEP_M_MIN``."""
    step = kin["max_step_m_min"]
    return np.isfinite(step) & (step < MAX_STEP_M_MIN)


def select_harbour(
    data: Mapping[str, np.ndarray],
    kin: Mapping[str, np.ndarray],
    error_30_m: np.ndarray,
    ports: Mapping[str, tuple[float, float]] = PORTS,
    exclude: Collection[int] = (),
) -> CaseChoice | None:
    """The sharpest slow-down into a port, or None if no window fits the harbour rule.

    Windows listed in ``exclude`` (already chosen for another panel) are not considered.
    """
    end_lat = np.asarray(data["future_lat"])[:, -1]
    end_lon = np.asarray(data["future_lon"])[:, -1]
    names = list(ports)
    dist = np.stack(
        [haversine_m(end_lat, end_lon, ports[n][0], ports[n][1]) for n in names], axis=1
    )
    nearest = dist.argmin(axis=1)
    near_m = dist.min(axis=1)
    speed_first = kin["speed_first_kn"]
    speed_end = future_speed_kn(data, 10)
    ratio = speed_end / np.maximum(speed_first, 1e-9)
    mask = (
        _plausible(kin)
        & (near_m <= HARBOUR_RADIUS_M)
        & (speed_first >= HARBOUR_MIN_SPEED_KN)
        & (ratio <= HARBOUR_SLOW_RATIO)
        & np.isfinite(error_30_m)
    )
    mask[list(exclude)] = False
    cand = np.flatnonzero(mask)
    if cand.size == 0:
        return None
    pick = int(cand[np.argmin(ratio[cand])])
    rank = _pct_rank(np.asarray(error_30_m, dtype=np.float64))
    rule = f"{HARBOUR_RULE}; nearest port {names[int(nearest[pick])]}"
    return CaseChoice(
        name="harbour",
        index=pick,
        rule=rule,
        value=float(ratio[pick]),
        error_30_m=float(error_30_m[pick]),
        error_pct=float(rank[pick]),
    )


def dominant_flow(
    lat0: np.ndarray,
    lon0: np.ndarray,
    cog0: np.ndarray,
    cell_deg: float = GRID_DEG,
    min_windows: int = CROSSING_FLOW_MIN_WINDOWS,
    min_resultant: float = CROSSING_FLOW_MIN_RESULTANT,
) -> np.ndarray:
    """Per-window dominant course (deg, 0 to 360) of its grid cell, NaN where none is dominant.

    A cell has a dominant flow if it holds at least ``min_windows`` windows and their circular
    mean has a resultant length of at least ``min_resultant``. Two-way traffic gives a short
    resultant and so no flow.
    """
    lat0 = np.asarray(lat0, dtype=np.float64)
    lon0 = np.asarray(lon0, dtype=np.float64)
    rad = np.radians(np.asarray(cog0, dtype=np.float64))
    iy = np.floor((lat0 - 55.0) / cell_deg).astype(np.int64)
    ix = np.floor((lon0 - 10.0) / cell_deg).astype(np.int64)
    key = iy * 100_000 + ix
    uniq, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    sin_sum = np.bincount(inverse, weights=np.sin(rad), minlength=uniq.size)
    cos_sum = np.bincount(inverse, weights=np.cos(rad), minlength=uniq.size)
    resultant = np.hypot(sin_sum, cos_sum) / np.maximum(counts, 1)
    flow = (np.degrees(np.arctan2(sin_sum, cos_sum)) + 360.0) % 360.0
    good = (counts >= min_windows) & (resultant >= min_resultant)
    per_window = np.where(good, flow, np.nan)
    return per_window[inverse]


def _distance_to_segment_m(lat, lon, a, b) -> np.ndarray:
    """Distance in metres from each point to the segment a-b, in a local flat frame at a."""
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    k = np.cos(np.radians(a[0]))
    px = (lon - a[1]) * k * 111_320.0
    py = (lat - a[0]) * 110_574.0
    bx = (b[1] - a[1]) * k * 111_320.0
    by = (b[0] - a[0]) * 110_574.0
    t = np.clip((px * bx + py * by) / max(bx * bx + by * by, 1e-9), 0.0, 1.0)
    return np.hypot(px - t * bx, py - t * by)


def select_crossing(
    data: Mapping[str, np.ndarray],
    kin: Mapping[str, np.ndarray],
    error_30_m: np.ndarray,
    density_bin: np.ndarray,
    ports: Mapping[str, tuple[float, float]] = PORTS,
    exclude: Collection[int] = (),
) -> CaseChoice | None:
    """A high-density window whose course crosses the dominant flow, else the ferry fallback.

    Windows listed in ``exclude`` are not considered.
    """
    rank = _pct_rank(np.asarray(error_30_m, dtype=np.float64))
    flow = dominant_flow(np.asarray(data["lat0"]), np.asarray(data["lon0"]), data["cog0"])
    diff = _wrap_abs_deg(np.asarray(data["cog0"], dtype=np.float64) - flow)
    dense = np.asarray(density_bin).astype(str) == "high"
    fast = kin["mean_speed_kn"] >= CROSSING_MIN_SPEED_KN
    base = _plausible(kin) & np.isfinite(error_30_m)
    base[list(exclude)] = False
    mask = base & dense & fast & np.isfinite(diff) & (diff >= CROSSING_MIN_COURSE_DIFF_DEG)
    cand = np.flatnonzero(mask)
    if cand.size:
        pick = int(cand[np.argmax(diff[cand])])
        return CaseChoice(
            name="crossing",
            index=pick,
            rule=CROSSING_RULE,
            value=float(diff[pick]),
            error_30_m=float(error_30_m[pick]),
            error_pct=float(rank[pick]),
        )
    a = ports[FERRY_LINE[0]]
    b = ports[FERRY_LINE[1]]
    near = _distance_to_segment_m(data["lat0"], data["lon0"], a, b) <= FERRY_RADIUS_M
    mask = base & near & fast
    cand = np.flatnonzero(mask)
    if cand.size == 0:
        return None
    pick = int(cand[np.argmax(kin["mean_speed_kn"][cand])])
    return CaseChoice(
        name="crossing",
        index=pick,
        rule=FERRY_RULE,
        value=float(kin["mean_speed_kn"][pick]),
        error_30_m=float(error_30_m[pick]),
        error_pct=float(rank[pick]),
    )
