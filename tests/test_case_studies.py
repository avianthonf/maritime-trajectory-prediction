"""Tests for the harbour-approach and crossing-traffic selectors on synthetic windows."""

from __future__ import annotations

import numpy as np
import pytest

from aistraj.viz import case_studies as cs
from aistraj.viz.report import CaseChoice

KN = 0.514444
M_PER_DEG_LAT = 110_574.0


def _window(lat_end: float, lon_end: float, speed_kn: float, slow_to_kn: float | None = None):
    """History and future for one window that ends at (lat_end, lon_end) and heads north.

    Minute k of the 60 (history 0 to 29, future 30 to 59) moves at ``speed_kn``, and the
    future minutes at ``slow_to_kn`` if given. The track is walked back from the end point, so
    the future's last position is exactly (lat_end, lon_end). Returns (hist_lat, hist_lon,
    future_lat, future_lon).
    """
    speed = np.full(60, float(speed_kn))
    if slow_to_kn is not None:
        speed[30:] = slow_to_kn
    step_m = speed * KN * 60.0  # metres covered in minute k
    tail = np.cumsum(step_m[::-1])  # tail[i] = sum of steps 59 - i .. 59
    lat = np.empty(60)
    lat[59] = lat_end
    lat[:59] = lat_end - tail[:59][::-1] / M_PER_DEG_LAT
    lon = np.full(60, float(lon_end))
    return lat[:30], lon[:30], lat[30:], lon[30:]


def _data(windows):
    hist_lat, hist_lon, fut_lat, fut_lon = zip(*windows, strict=True)
    return {
        "hist_lat": np.array(hist_lat),
        "hist_lon": np.array(hist_lon),
        "future_lat": np.array(fut_lat),
        "future_lon": np.array(fut_lon),
        "lat0": np.array(hist_lat)[:, -1],
        "lon0": np.array(hist_lon)[:, -1],
    }


def _kin(data, speed_kn: np.ndarray, first_kn: np.ndarray | None = None):
    n = len(speed_kn)
    return {
        "speed_first_kn": np.full(n, 10.0) if first_kn is None else first_kn,
        "mean_speed_kn": np.asarray(speed_kn, dtype=np.float64),
        "max_step_m_min": np.full(n, 200.0),
    }


def test_port_list_lies_inside_the_study_box():
    for name, (lat, lon) in cs.PORTS.items():
        assert 55.0 <= lat <= 58.0, name
        assert 10.3 <= lon <= 13.0, name


def test_future_speed_matches_a_constant_track():
    data = _data([_window(56.0, 12.0, 10.0)])
    assert cs.future_speed_kn(data, 10)[0] == pytest.approx(10.0, rel=0.01)


def test_harbour_picks_the_sharpest_slowdown_into_a_port():
    port = cs.PORTS["Copenhagen"]
    windows = [
        _window(port[0] + 0.005, port[1], 12.0, slow_to_kn=3.0),  # into the port, slowing
        _window(port[0] + 0.005, port[1], 12.0, slow_to_kn=11.0),  # into the port, not slowing
        _window(56.5, 11.5, 12.0, slow_to_kn=2.0),  # slowing, but far from any port
    ]
    data = _data(windows)
    kin = _kin(data, np.full(3, 12.0), first_kn=np.full(3, 12.0))
    choice = cs.select_harbour(data, kin, np.array([100.0, 200.0, 300.0]))
    assert isinstance(choice, CaseChoice)
    assert choice.name == "harbour"
    assert choice.index == 0
    assert choice.value == pytest.approx(3.0 / 12.0, rel=0.05)
    assert "Copenhagen" in choice.rule


def test_harbour_respects_the_exclusion_list_and_returns_none_when_empty():
    port = cs.PORTS["Copenhagen"]
    windows = [_window(port[0], port[1], 12.0, slow_to_kn=2.0)]
    data = _data(windows)
    kin = _kin(data, np.full(1, 12.0), first_kn=np.full(1, 12.0))
    err = np.array([100.0])
    assert cs.select_harbour(data, kin, err, exclude=[0]) is None
    assert cs.select_harbour(data, kin, err) is not None


def test_dominant_flow_needs_one_direction_and_enough_windows():
    rng = np.random.default_rng(0)
    lat0 = np.full(60, 56.02)
    lon0 = np.full(60, 12.02)
    one_way = cs.dominant_flow(lat0, lon0, np.full(60, 45.0) + rng.normal(0, 3, 60))
    assert np.allclose(one_way, 45.0, atol=5.0)
    two_way_cog = np.where(np.arange(60) % 2 == 0, 0.0, 180.0)
    assert np.isnan(cs.dominant_flow(lat0, lon0, two_way_cog)).all()
    few = cs.dominant_flow(lat0[:10], lon0[:10], np.zeros(10))
    assert np.isnan(few).all()


def test_crossing_picks_the_largest_course_difference_in_dense_water():
    n_flow = 40
    windows = [_window(56.02, 12.02, 10.0) for _ in range(n_flow)]
    windows.append(_window(56.02, 12.02, 10.0))  # crossing, course set below
    windows.append(_window(56.02, 12.02, 10.0))  # crossing but low density
    data = _data(windows)
    data["cog0"] = np.concatenate([np.zeros(n_flow), [90.0, 80.0]])
    data["lat0"] = np.full(n_flow + 2, 56.02)
    data["lon0"] = np.full(n_flow + 2, 12.02)
    density = np.array(["high"] * n_flow + ["high", "low"])
    kin = _kin(data, np.full(n_flow + 2, 10.0))
    err = np.linspace(100.0, 900.0, n_flow + 2)
    choice = cs.select_crossing(data, kin, err, density)
    assert choice is not None and choice.name == "crossing"
    assert choice.index == n_flow  # course 90 deg, the largest difference from the flow of 0
    # The flow is the circular mean of all 42 windows (40 at 0 deg, 90 and 80 deg), about 2.9 deg,
    # so the 90 deg window differs from it by about 87 deg and the 80 deg one by about 77 deg.
    assert choice.value == pytest.approx(87.1, abs=0.5)


def test_crossing_falls_back_to_the_ferry_line():
    a = cs.PORTS["Helsingør"]
    b = cs.PORTS["Helsingborg"]
    mid = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
    windows = [_window(mid[0], mid[1], 10.0), _window(55.0 + 0.05, 10.4, 10.0)]
    data = _data(windows)
    data["cog0"] = np.array([0.0, 0.0])
    data["lat0"] = np.array([mid[0], 55.05])
    data["lon0"] = np.array([mid[1], 10.4])
    kin = _kin(data, np.full(2, 10.0))
    choice = cs.select_crossing(data, kin, np.array([10.0, 20.0]), np.array(["high", "high"]))
    assert choice is not None and choice.index == 0
    assert "fallback" in choice.rule


def test_crossing_is_none_without_candidates():
    windows = [_window(56.0, 12.0, 2.0)]
    data = _data(windows)
    data["cog0"] = np.array([0.0])
    kin = _kin(data, np.array([2.0]))
    assert cs.select_crossing(data, kin, np.array([5.0]), np.array(["low"])) is None
