"""Tests for the past-only manoeuvre label on small synthetic histories (no data files)."""

from __future__ import annotations

import numpy as np
import pytest

from aistraj.data.clean import EARTH_RADIUS_M
from aistraj.eval import metrics as M

H = 30  # history fixes per window, one per minute
STEP_M = 10.0 * 1852.0 / 60.0  # metres per minute at 10 knots
LAT0, LON0 = 56.0, 10.0


def _latlon(x, y):
    """Lat/lon arrays (N, H) from local metres x (east) and y (north) about (LAT0, LON0)."""
    lat = LAT0 + np.degrees(y / EARTH_RADIUS_M)
    lon = LON0 + np.degrees(x / (EARTH_RADIUS_M * np.cos(np.radians(LAT0))))
    return lat, lon


def _track(xy_one):
    """One track (H, 2) as a batch of one window."""
    return _latlon(xy_one[None, :, 0], xy_one[None, :, 1])


def _straight_east():
    k = np.arange(H, dtype=np.float64)
    return np.stack([STEP_M * k, np.zeros(H)], axis=1)


def _turn(theta_deg: float, corner: int = 15):
    """East for the first ``corner`` fixes, then a course of ``theta_deg`` from east."""
    k = np.arange(H, dtype=np.float64)
    steps = np.minimum(k, corner)  # eastward part, frozen after the corner
    after = np.maximum(k - corner, 0.0)  # fixes past the corner
    th = np.radians(theta_deg)
    x = STEP_M * (steps + after * np.cos(th))
    y = STEP_M * after * np.sin(th)
    return np.stack([x, y], axis=1)


def test_straight_track_has_no_past_course_change():
    lat, lon = _track(_straight_east())
    angle = M.past_heading_change_deg(lat, lon)
    assert angle.shape == (1,)
    assert angle[0] == pytest.approx(0.0, abs=1e-6)


def test_straight_fast_track_is_straight():
    lat, lon = _track(_straight_east())
    sog = np.full((1, H), 10.0)
    assert M.past_manoeuvre_labels(lat, lon, sog).tolist() == ["straight"]


def test_ninety_degree_past_turn_is_manoeuvring():
    lat, lon = _track(_turn(90.0))
    angle = M.past_heading_change_deg(lat, lon)
    assert angle[0] == pytest.approx(90.0, abs=0.5)
    labels = M.past_manoeuvre_labels(lat, lon, np.full((1, H), 10.0))
    assert labels.tolist() == ["manoeuvring"]


@pytest.mark.parametrize(("theta", "expected"), [(10.0, "straight"), (45.0, "manoeuvring")])
def test_threshold_separates_small_and_large_turns(theta, expected):
    lat, lon = _track(_turn(theta))
    labels = M.past_manoeuvre_labels(lat, lon, np.full((1, H), 10.0))
    assert labels.tolist() == [expected]


def test_jittery_slow_track_is_slow_whatever_its_course():
    rng = np.random.default_rng(0)
    n = 200
    xy = rng.normal(scale=30.0, size=(n, H, 2))  # GPS jitter about a fixed point, 30 m sd
    lat, lon = _latlon(xy[:, :, 0], xy[:, :, 1])
    sog = np.full((n, H), 1.0)
    labels = M.past_manoeuvre_labels(lat, lon, sog)
    assert set(labels.tolist()) == {"slow"}


def test_slow_turn_is_slow_not_manoeuvring():
    turn = _turn(90.0) * 0.1  # same path at a tenth of the speed
    lat, lon = _track(turn)
    labels = M.past_manoeuvre_labels(lat, lon, np.full((1, H), 1.5))
    assert labels.tolist() == ["slow"]


def test_slow_threshold_is_strict_at_three_knots():
    lat, lon = _track(_straight_east())
    at_3 = M.past_manoeuvre_labels(lat, lon, np.full((1, H), 3.0))
    below = M.past_manoeuvre_labels(lat, lon, np.full((1, H), 2.9))
    assert at_3.tolist() == ["straight"]
    assert below.tolist() == ["slow"]


def test_label_array_has_the_three_classes_and_object_dtype():
    lat = np.vstack([_track(_straight_east())[0], _track(_turn(90.0))[0]])
    lon = np.vstack([_track(_straight_east())[1], _track(_turn(90.0))[1]])
    sog = np.vstack([np.full((1, H), 10.0), np.full((1, H), 1.0)])
    labels = M.past_manoeuvre_labels(lat, lon, sog)
    assert labels.dtype == object
    assert labels.tolist() == ["straight", "slow"]
    assert set(M.PAST_LABELS) == {"straight", "manoeuvring", "slow"}


def test_non_finite_history_sog_is_rejected():
    lat, lon = _track(_straight_east())
    sog = np.full((1, H), 10.0)
    sog[0, 3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        M.past_manoeuvre_labels(lat, lon, sog)


def test_shape_mismatch_is_rejected():
    lat, lon = _track(_straight_east())
    with pytest.raises(ValueError):
        M.past_manoeuvre_labels(lat, lon, np.full((1, H - 1), 10.0))
