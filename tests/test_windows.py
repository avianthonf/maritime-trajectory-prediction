"""Tests for aistraj.data.windows: window construction in the heading-aligned frame."""

import numpy as np
import pandas as pd
import pytest

from aistraj import geo
from aistraj.data import windows as w

LAT0, LON0 = 56.0, 10.0
N_MIN = 121  # minutes 0..120 inclusive
H = 30
HZ = 30
STRIDE = 5


def _frame(
    lat,
    lon,
    sog,
    cog,
    *,
    voyage_id="v1",
    mmsi=211_000_001,
    ship_type="Cargo",
    length=100.0,
    width=12.0,
    t_start="2026-01-01T00:00:00",
) -> pd.DataFrame:
    n = len(lat)
    return pd.DataFrame(
        {
            "voyage_id": voyage_id,
            "mmsi": np.full(n, mmsi, dtype=np.int64),
            "ts": pd.date_range(t_start, periods=n, freq="60s", tz="UTC"),
            "lat": np.asarray(lat, dtype=np.float64),
            "lon": np.asarray(lon, dtype=np.float64),
            "sog": np.asarray(sog, dtype=np.float64),
            "cog": np.asarray(cog, dtype=np.float64),
            "ship_type": ship_type,
            "width": width,
            "length": length,
            "name": "TEST",
        }
    )


def _straight_track(n: int = N_MIN, sog: float = 10.0, cog: float = 45.0):
    """Constant-course track built step by step, each step in the frame of the last point.

    Stepping keeps the track from drifting off a constant bearing as it would if every
    point were generated from one origin.
    """
    step_m = sog * 0.514444 * 60.0
    a = np.radians(cog)
    lat = np.empty(n)
    lon = np.empty(n)
    lat[0], lon[0] = LAT0, LON0
    for k in range(1, n):
        lat[k], lon[k] = geo.local_to_latlon(
            step_m * np.sin(a), step_m * np.cos(a), lat[k - 1], lon[k - 1]
        )
    return lat, lon


def _expected_anchor_count(n: int, h: int = H, hz: int = HZ, stride: int = STRIDE) -> int:
    return len(range(h - 1, n - hz, stride))


def test_steps_per_window_match_config() -> None:
    lat, lon = _straight_track()
    out = w.make_windows(_frame(lat, lon, np.full(N_MIN, 10.0), np.full(N_MIN, 45.0)))
    assert out["X_seq"].shape[1:] == (H, 6)
    assert out["Y"].shape[1:] == (HZ, 2)
    assert len(out["X_seq"]) == _expected_anchor_count(N_MIN) == 13


def test_straight_track_targets_close_to_constant_velocity() -> None:
    # Measured, not the 1 m target: the tangent-plane curvature of a 45 degree track at
    # 56 degrees latitude over 30 minutes is about 3.4 m, so the bound is 5 m.
    lat, lon = _straight_track()
    out = w.make_windows(_frame(lat, lon, np.full(N_MIN, 10.0), np.full(N_MIN, 45.0)))
    assert np.max(np.abs(out["Y"] - out["Y_cv"])) < 5.0


def test_track_along_parallel_matches_constant_velocity_exactly() -> None:
    # Along a parallel the latitude never changes, so the heading frame is exact.
    lat, lon = _straight_track(cog=90.0)
    out = w.make_windows(_frame(lat, lon, np.full(N_MIN, 10.0), np.full(N_MIN, 90.0)))
    np.testing.assert_allclose(out["Y"], out["Y_cv"], atol=0.01)


def test_anchor_row_of_history_is_exact() -> None:
    lat, lon = _straight_track()
    out = w.make_windows(_frame(lat, lon, np.full(N_MIN, 10.0), np.full(N_MIN, 45.0)))
    anchor = out["X_seq"][:, -1, :]
    np.testing.assert_allclose(anchor[:, 0:2], 0.0, atol=1e-6)
    np.testing.assert_allclose(anchor[:, 2], 1.0, atol=1e-6)  # sog0 / 10 at 10 kn
    np.testing.assert_allclose(anchor[:, 3], 0.0, atol=1e-6)
    np.testing.assert_allclose(anchor[:, 4], 1.0, atol=1e-6)
    np.testing.assert_allclose(anchor[:, 5], 0.0, atol=1e-6)


def test_history_minutes_feature_counts_down_to_anchor() -> None:
    lat, lon = _straight_track()
    out = w.make_windows(_frame(lat, lon, np.full(N_MIN, 10.0), np.full(N_MIN, 45.0)))
    minutes_before = out["X_seq"][0, :, 5] * 30.0
    np.testing.assert_allclose(
        minutes_before, np.arange(H - 1, -1, -1, dtype=np.float64), atol=1e-5
    )


def test_windows_to_latlon_reproduces_future_positions() -> None:
    lat, lon = _straight_track()
    out = w.make_windows(_frame(lat, lon, np.full(N_MIN, 10.0), np.full(N_MIN, 45.0)))
    fut_lat, fut_lon = w.windows_to_latlon(out["Y"], out["lat0"], out["lon0"], out["cog0"])
    dlat_m = (fut_lat - out["future_lat"]) * 111_000.0
    dlon_m = (fut_lon - out["future_lon"]) * 111_000.0 * np.cos(np.radians(LAT0))
    assert np.max(np.hypot(dlat_m, dlon_m)) < 1.0


def test_windows_to_latlon_maps_constant_velocity_forecast() -> None:
    lat, lon = _straight_track()
    out = w.make_windows(_frame(lat, lon, np.full(N_MIN, 10.0), np.full(N_MIN, 45.0)))
    cv_lat, cv_lon = w.windows_to_latlon(out["Y_cv"], out["lat0"], out["lon0"], out["cog0"])
    err_m = geo.haversine_m(cv_lat, cv_lon, out["future_lat"], out["future_lon"])
    # the CV forecast lands within the curvature bound of the true future position
    assert np.max(err_m) < 5.0


def test_turning_track_differs_from_constant_velocity() -> None:
    cog = 45.0 + 2.0 * np.arange(N_MIN)  # turns 2 degrees per minute
    lat = np.empty(N_MIN)
    lon = np.empty(N_MIN)
    lat[0], lon[0] = LAT0, LON0
    step_m = 10.0 * 0.514444 * 60.0
    for k in range(1, N_MIN):
        a = np.radians(cog[k])
        lat[k], lon[k] = geo.local_to_latlon(
            step_m * np.sin(a), step_m * np.cos(a), lat[k - 1], lon[k - 1]
        )
    out = w.make_windows(_frame(lat, lon, np.full(N_MIN, 10.0), cog))
    assert len(out["Y"]) > 0
    assert np.max(np.abs(out["Y"] - out["Y_cv"])) > 500.0


def test_stationary_track_yields_no_windows() -> None:
    lat = np.full(N_MIN, LAT0)
    lon = np.full(N_MIN, LON0)
    out = w.make_windows(_frame(lat, lon, np.zeros(N_MIN), np.zeros(N_MIN)))
    assert len(out["X_seq"]) == 0
    assert out["X_seq"].shape == (0, H, 6)
    assert out["Y"].shape == (0, HZ, 2)


def test_slow_track_below_median_threshold_is_dropped() -> None:
    lat, lon = _straight_track(sog=0.5)
    out = w.make_windows(_frame(lat, lon, np.full(N_MIN, 0.5), np.full(N_MIN, 45.0)))
    assert len(out["X_seq"]) == 0


def test_too_short_voyage_yields_no_windows() -> None:
    n = H + HZ - 1
    lat, lon = _straight_track(n=n)
    out = w.make_windows(_frame(lat, lon, np.full(n, 10.0), np.full(n, 45.0)))
    assert len(out["X_seq"]) == 0


def test_windows_do_not_cross_voyage_boundaries() -> None:
    lat_a, lon_a = _straight_track(n=100)
    lat_b, lon_b = _straight_track(n=100)
    df_a = _frame(lat_a, lon_a, np.full(100, 10.0), np.full(100, 45.0), voyage_id="A", mmsi=1)
    df_b = _frame(
        lat_b,
        lon_b,
        np.full(100, 10.0),
        np.full(100, 45.0),
        voyage_id="B",
        mmsi=2,
        t_start="2026-01-02T00:00:00",
    )
    out = w.make_windows(pd.concat([df_a, df_b], ignore_index=True))
    per_voyage = _expected_anchor_count(100)
    assert len(out["X_seq"]) == 2 * per_voyage
    assert list(out["voyage_id"][:per_voyage]) == ["A"] * per_voyage
    assert list(out["voyage_id"][per_voyage:]) == ["B"] * per_voyage
    assert set(out["mmsi"][:per_voyage]) == {1}


def test_time_gap_inside_voyage_raises() -> None:
    lat, lon = _straight_track()
    df = _frame(lat, lon, np.full(N_MIN, 10.0), np.full(N_MIN, 45.0))
    df = df.drop(index=50).reset_index(drop=True)
    with pytest.raises(ValueError, match="not sampled"):
        w.make_windows(df)


@pytest.mark.parametrize(
    ("ship_type", "group"),
    [
        ("Cargo", "cargo"),
        ("Tanker", "tanker"),
        ("Passenger", "passenger"),
        ("HSC", "hsc"),
        ("Fishing", "fishing"),
        ("Tug", "tug_service"),
        ("Towing long/wide", "tug_service"),
        ("Pilot", "tug_service"),
        ("Law enforcement", "tug_service"),
        ("Military", "other"),
        ("Pleasure", "other"),
        ("Undefined", "other"),
        ("Brand new type", "other"),
        (np.nan, "other"),
        (None, "other"),
    ],
)
def test_ship_group_mapping(ship_type, group) -> None:
    assert w.ship_group(ship_type) == group


def test_one_hot_groups_in_window_static_features() -> None:
    lat, lon = _straight_track()
    out = w.make_windows(
        _frame(lat, lon, np.full(N_MIN, 10.0), np.full(N_MIN, 45.0), ship_type="Fishing")
    )
    one_hot = out["X_static"][:, :7]
    expected = np.zeros(7)
    expected[w.GROUP_NAMES.index("fishing")] = 1.0
    np.testing.assert_array_equal(one_hot, np.tile(expected, (len(one_hot), 1)))
    assert set(out["ship_group"]) == {"fishing"}


def test_unknown_ship_type_is_other_group() -> None:
    lat, lon = _straight_track()
    out = w.make_windows(
        _frame(lat, lon, np.full(N_MIN, 10.0), np.full(N_MIN, 45.0), ship_type="Sailing")
    )
    assert np.all(out["X_static"][:, w.GROUP_NAMES.index("other")] == 1.0)
    assert set(out["ship_group"]) == {"other"}


def test_static_dimensions_and_missing_flag() -> None:
    lat, lon = _straight_track()
    out = w.make_windows(
        _frame(lat, lon, np.full(N_MIN, 10.0), np.full(N_MIN, 45.0), length=150.0, width=20.0)
    )
    np.testing.assert_allclose(out["X_static"][:, 7], 1.5)
    np.testing.assert_allclose(out["X_static"][:, 8], 0.2)
    assert np.all(out["X_static"][:, 9] == 0.0)

    out = w.make_windows(
        _frame(lat, lon, np.full(N_MIN, 10.0), np.full(N_MIN, 45.0), length=np.nan, width=20.0)
    )
    assert np.all(out["X_static"][:, 7] == 0.0)  # NaN length becomes 0
    assert np.all(out["X_static"][:, 9] == 1.0)  # dims_missing flag


def test_save_and_load_npz_round_trip(tmp_path) -> None:
    lat, lon = _straight_track()
    out = w.make_windows(_frame(lat, lon, np.full(N_MIN, 10.0), np.full(N_MIN, 45.0)))
    path = tmp_path / "windows.npz"
    w.save_windows_npz(str(path), out)
    back = w.load_windows_npz(str(path))
    assert set(back) == set(out)
    for key, value in out.items():
        if value.dtype == object:
            assert list(back[key]) == list(value), key
        else:
            np.testing.assert_array_equal(back[key], value, err_msg=key)
    assert back["voyage_id"].dtype.kind == "U"
