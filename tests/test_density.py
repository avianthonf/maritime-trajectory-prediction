"""Tests for aistraj.data.density: neighbour counts around each window anchor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aistraj.data import density as d
from aistraj.geo import R_EARTH, haversine_m

NS = 1_000_000_000
T0 = pd.Timestamp("2024-03-01 12:00:00", tz="UTC").value  # ns, a whole minute
ANCHOR_LAT, ANCHOR_LON = 56.0, 10.5


def _dest(lat: float, lon: float, bearing_deg: float, dist_m: float) -> tuple[float, float]:
    """Point reached from (lat, lon) along a bearing, on the sphere used by haversine_m."""
    th = dist_m / R_EARTH
    b = np.radians(bearing_deg)
    p1, l1 = np.radians(lat), np.radians(lon)
    p2 = np.arcsin(np.sin(p1) * np.cos(th) + np.cos(p1) * np.sin(th) * np.cos(b))
    l2 = l1 + np.arctan2(np.sin(b) * np.sin(th) * np.cos(p1), np.cos(th) - np.sin(p1) * np.sin(p2))
    return float(np.degrees(p2)), float(np.degrees(l2))


def _at(dist_m: float, bearing_deg: float = 45.0) -> tuple[float, float]:
    return _dest(ANCHOR_LAT, ANCHOR_LON, bearing_deg, dist_m)


def _snapshot(vessels: list[tuple[int, float, float]]):
    """Snapshot arrays from (mmsi, lat, lon) rows, already one row per vessel."""
    rows = sorted(vessels)
    return (
        np.array([r[0] for r in rows], dtype=np.int64),
        np.array([r[1] for r in rows], dtype=np.float64),
        np.array([r[2] for r in rows], dtype=np.float64),
    )


def _count(vessels, own_mmsi=999_999):
    m, la, lo = _snapshot(vessels)
    return d.count_neighbours(
        m,
        la,
        lo,
        np.array([own_mmsi], dtype=np.int64),
        np.array([ANCHOR_LAT]),
        np.array([ANCHOR_LON]),
    )


def test_chord_round_trip_matches_haversine():
    rng = np.random.default_rng(0)
    lat = rng.uniform(55.0, 58.0, 200)
    lon = rng.uniform(10.3, 13.0, 200)
    lat2 = lat + rng.uniform(-0.1, 0.1, 200)
    lon2 = lon + rng.uniform(-0.1, 0.1, 200)
    unit_a = d.unit_vectors(lat, lon)
    unit_b = d.unit_vectors(lat2, lon2)
    chord = np.linalg.norm(unit_a - unit_b, axis=1)
    np.testing.assert_allclose(
        d.metres_for_chord(chord), haversine_m(lat, lon, lat2, lon2), rtol=0, atol=1e-6
    )


def test_counts_at_each_radius():
    # 500 m is inside 1 km; 3.6 km inside 2 nm (3704 m) only; 4.5 km inside 5 km only.
    # 6 km is outside every radius; 15 km is outside 5 km but inside the 20 km NN limit.
    vessels = [
        (1, *_at(500.0, 0.0)),
        (2, *_at(3600.0, 90.0)),
        (3, *_at(4500.0, 180.0)),
        (4, *_at(6000.0, 270.0)),
        (5, *_at(15000.0, 0.0)),
    ]
    out = _count(vessels)
    assert out["n_1km"].tolist() == [1]
    assert out["n_2nm"].tolist() == [2]
    assert out["n_5km"].tolist() == [3]
    assert out["nn_dist_m"][0] == pytest.approx(500.0, abs=0.01)


def test_nearest_neighbour_nan_beyond_20km():
    out = _count([(1, *_at(25_000.0))])
    assert out["n_5km"].tolist() == [0]
    assert out["n_1km"].tolist() == [0]
    assert np.isnan(out["nn_dist_m"][0])


def test_empty_snapshot_gives_zero_counts_and_nan():
    out = d.count_neighbours(
        np.empty(0, dtype=np.int64),
        np.empty(0),
        np.empty(0),
        np.array([7], dtype=np.int64),
        np.array([ANCHOR_LAT]),
        np.array([ANCHOR_LON]),
    )
    assert out["n_5km"].tolist() == [0]
    assert np.isnan(out["nn_dist_m"][0])


def test_own_vessel_excluded_from_counts_and_nn():
    # The window's own vessel (mmsi 7) reports 300 m from the anchor. It must not count.
    own = (7, *_at(300.0, 0.0))
    other = (8, *_at(800.0, 180.0))
    m, la, lo = _snapshot([own, other])
    out = d.count_neighbours(
        m,
        la,
        lo,
        np.array([7], dtype=np.int64),
        np.array([ANCHOR_LAT]),
        np.array([ANCHOR_LON]),
    )
    assert out["n_1km"].tolist() == [1]  # only vessel 8
    assert out["nn_dist_m"][0] == pytest.approx(800.0, abs=0.01)


def test_own_vessel_only_in_snapshot_gives_no_neighbours():
    m, la, lo = _snapshot([(7, *_at(100.0))])
    out = d.count_neighbours(
        m, la, lo, np.array([7], dtype=np.int64), np.array([ANCHOR_LAT]), np.array([ANCHOR_LON])
    )
    assert out["n_5km"].tolist() == [0]
    assert np.isnan(out["nn_dist_m"][0])


def test_latest_fixes_window_bounds_and_latest_per_vessel():
    # ts in seconds relative to T0; anchor at T0.
    rel = np.array([-300, -180, -121, -120, -60, -30, 10], dtype=np.int64)
    ts = T0 + rel * NS
    mmsi = np.array([1, 2, 3, 4, 5, 5, 6], dtype=np.int64)
    lat = np.array([56.0, 56.1, 56.2, 56.3, 56.4, 56.45, 56.5])
    lon = np.full(7, 10.5)
    order = np.argsort(ts, kind="stable")
    m, la, _ = d.latest_fixes(ts[order], mmsi[order], lat[order], lon[order], T0)
    # vessel 1 is 5 min old (stale), 2 is 3 min old (stale), 3 is 2 min 1 s old (stale),
    # 4 is exactly 2 min old (included, the window is closed), 5 has two fixes and keeps the
    # later one (30 s old), 6 reports 10 s after the anchor (excluded).
    assert m.tolist() == [4, 5]
    assert la[m == 5][0] == pytest.approx(56.45)


def test_stale_fix_excluded_and_exact_two_minutes_included():
    stale = (1, *_at(200.0, 0.0))
    edge = (2, *_at(300.0, 90.0))
    fresh = (3, *_at(400.0, 180.0))
    fixes = {
        1: (T0 - 180 * NS, *stale[1:]),
        2: (T0 - 120 * NS, *edge[1:]),
        3: (T0 - 60 * NS, *fresh[1:]),
    }
    ts = np.array([v[0] for v in fixes.values()], dtype=np.int64)
    mm = np.array(list(fixes.keys()), dtype=np.int64)
    la = np.array([v[1] for v in fixes.values()])
    lo = np.array([v[2] for v in fixes.values()])
    order = np.argsort(ts, kind="stable")
    m, la2, lo2 = d.latest_fixes(ts[order], mm[order], la[order], lo[order], T0)
    out = d.count_neighbours(
        m,
        la2,
        lo2,
        np.array([99], dtype=np.int64),
        np.array([ANCHOR_LAT]),
        np.array([ANCHOR_LON]),
    )
    assert m.tolist() == [2, 3]
    assert out["n_1km"].tolist() == [2]


def test_density_bin_edges():
    n = np.array([0, 1, 2, 3, 9, 10, 50])
    assert d.density_bin(n).tolist() == [
        "low",
        "low",
        "low",
        "medium",
        "medium",
        "high",
        "high",
    ]


def _write_daily(path, rows):
    """rows: (ts_ns, mmsi, lat, lon) -> daily parquet with the production column names."""
    frame = pd.DataFrame(rows, columns=["ts_ns", "mmsi", "lat", "lon"])
    frame["ts"] = pd.to_datetime(frame.pop("ts_ns"), unit="ns", utc=True)
    frame.to_parquet(path, index=False)


def _write_split(path, mmsi, t0, lat0, lon0):
    np.savez(
        path,
        mmsi=np.asarray(mmsi, dtype=np.int64),
        t0=np.asarray(t0, dtype=np.int64),
        lat0=np.asarray(lat0, dtype=np.float64),
        lon0=np.asarray(lon0, dtype=np.float64),
    )


def test_midnight_boundary_uses_previous_day_fixes(tmp_path):
    day1 = pd.Timestamp("2024-03-01", tz="UTC").value
    day2 = pd.Timestamp("2024-03-02", tz="UTC").value
    daily = tmp_path / "daily"
    daily.mkdir()
    near = _at(300.0, 0.0)
    # Vessel 11 reports 23:59:30 on day 1. Vessel 12 reports 00:00:10 on day 2.
    _write_daily(
        daily / "2024-03-01.parquet",
        [
            (day2 - 30 * NS, 11, *near),
            (day1 + 12 * 3600 * NS, 50, *_at(100.0, 0.0)),
        ],
    )
    _write_daily(
        daily / "2024-03-02.parquet",
        [(day2 + 10 * NS, 12, *_at(1500.0, 90.0))],
    )
    # Window A anchors at 00:00:30 (sees the 23:59:30 fix, 60 s old).
    # Window B anchors at 00:02:45 (the day-1 fix is 165 s old, so it is stale).
    split = tmp_path / "test.npz"
    _write_split(
        split,
        mmsi=[101, 102],
        t0=[day2 + 30 * NS, day2 + 165 * NS],
        lat0=[ANCHOR_LAT, ANCHOR_LAT],
        lon0=[ANCHOR_LON, ANCHOR_LON],
    )
    frame = d.compute_density(split, daily)
    assert frame["n_1km"].tolist()[0] == 1
    assert frame["nn_dist_m"].iloc[0] == pytest.approx(300.0, abs=0.01)
    assert frame["n_2nm"].tolist()[1] == 0
    assert frame["n_1km"].tolist()[1] == 0


def test_compute_density_row_order_and_columns(tmp_path):
    day = pd.Timestamp("2024-03-01", tz="UTC").value
    daily = tmp_path / "daily"
    daily.mkdir()
    # Vessels 1, 2 and 3 report at 900 s; vessel 1 also reports at 600 s.
    rows = [
        (day + 900 * NS, 1, *_at(200.0, 0.0)),
        (day + 900 * NS, 2, *_at(900.0, 90.0)),
        (day + 900 * NS, 3, *_at(400.0, 45.0)),
        (day + 600 * NS, 1, *_at(200.0, 0.0)),
    ]
    _write_daily(daily / "2024-03-01.parquet", rows)
    # Windows are deliberately out of time order and out of MMSI order.
    mmsi = [2, 1, 3]
    t0 = [day + 900 * NS, day + 600 * NS, day + 900 * NS]
    split = tmp_path / "val_es.npz"
    _write_split(split, mmsi, t0, [ANCHOR_LAT] * 3, [ANCHOR_LON] * 3)
    frame = d.compute_density(split, daily)
    assert list(frame.columns) == d.OUTPUT_COLUMNS
    assert frame["mmsi"].tolist() == mmsi
    assert frame["t0"].tolist() == t0
    # Window 0 (vessel 2, 900 s): neighbours 1 (200 m) and 3 (400 m) are both within 1 km.
    assert frame["n_1km"].tolist()[0] == 2
    assert frame["nn_dist_m"].iloc[0] == pytest.approx(200.0, abs=0.01)
    # Window 1 (vessel 1, 600 s): the snapshot holds only vessel 1 itself, so no neighbours.
    assert frame["n_5km"].tolist()[1] == 0
    assert np.isnan(frame["nn_dist_m"].iloc[1])
    # Window 2 (vessel 3, 900 s): vessel 1 (200 m) and vessel 2 (900 m) are within 1 km.
    assert frame["n_1km"].tolist()[2] == 2
    assert frame["density_bin"].tolist() == ["low", "low", "low"]


def test_compute_density_missing_current_day_raises(tmp_path):
    daily = tmp_path / "daily"
    daily.mkdir()
    day = pd.Timestamp("2024-03-01", tz="UTC").value
    split = tmp_path / "test.npz"
    _write_split(split, [1], [day + 60 * NS], [ANCHOR_LAT], [ANCHOR_LON])
    with pytest.raises(FileNotFoundError):
        d.compute_density(split, daily)


def test_matches_brute_force_on_committed_sample(sample_canonical):
    """KD-tree counts equal a direct haversine count on the real sample positions."""
    fixes = sample_canonical[sample_canonical["mobile_type"] == "Class A"]
    ts = pd.DatetimeIndex(fixes["ts"]).as_unit("ns").asi8
    order = np.argsort(ts, kind="stable")
    ts = ts[order]
    mm = fixes["mmsi"].to_numpy(np.int64)[order]
    la = fixes["lat"].to_numpy(np.float64)[order]
    lo = fixes["lon"].to_numpy(np.float64)[order]

    anchor_times = np.unique(ts)[:: max(1, len(np.unique(ts)) // 6)][:6]
    checked = 0
    for anchor in anchor_times:
        snap_m, snap_la, snap_lo = d.latest_fixes(ts, mm, la, lo, int(anchor))
        in_window = (ts >= anchor - 120 * NS) & (ts <= anchor)
        query = np.flatnonzero(in_window)
        if len(query) == 0:
            continue
        counts = d.count_neighbours(snap_m, snap_la, snap_lo, mm[query], la[query], lo[query])
        for k, i in enumerate(query):
            others = snap_m != mm[i]
            dist = haversine_m(la[i], lo[i], snap_la[others], snap_lo[others])
            assert counts["n_5km"][k] == int(np.sum(dist <= 5000.0))
            assert counts["n_1km"][k] == int(np.sum(dist <= 1000.0))
            assert counts["n_2nm"][k] == int(np.sum(dist <= 2 * 1852.0))
            if np.any(dist <= 20_000.0):
                assert counts["nn_dist_m"][k] == pytest.approx(dist.min(), abs=1e-3)
            else:
                assert np.isnan(counts["nn_dist_m"][k])
            checked += 1
    assert checked > 0
