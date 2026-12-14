"""Unit tests for the past-only CV gate (ADR 0035). Synthetic arrays only."""

from __future__ import annotations

import numpy as np
import pytest

from aistraj.eval.hybrid import (
    gate_predictions,
    past_course_change_deg,
    select_threshold,
)

DEG_PER_M_LAT = 1.0 / 111_195.0  # approximate, for building tracks in metres


def _track_from_steps(steps_m: np.ndarray, anchor_lat: float = 56.0, anchor_lon: float = 10.0):
    """Lat/lon history from per-step (east, north) displacements in metres, ending at the anchor."""
    # steps_m has shape (H, 2); the cumulative sum ends at the anchor, placed last.
    xy = np.vstack([np.zeros((1, 2)), np.cumsum(steps_m, axis=0)])
    xy = xy - xy[-1]  # anchor at the origin
    lat = anchor_lat + xy[:, 1] * DEG_PER_M_LAT
    lon = anchor_lon + xy[:, 0] * DEG_PER_M_LAT / np.cos(np.deg2rad(anchor_lat))
    return lat, lon


def test_straight_track_has_zero_course_change():
    steps = np.tile([0.0, 300.0], (30, 1))  # due north, 5 m/s-ish per minute
    lat, lon = _track_from_steps(steps)
    change = past_course_change_deg(lat[None, :], lon[None, :], k=10)
    assert change.shape == (1,)
    assert change[0] == pytest.approx(0.0, abs=1e-6)


def test_ninety_degree_turn_in_window_gives_ninety():
    # 25 steps north, then 5 steps east: the turn is inside the last 10 steps.
    steps = np.vstack([np.tile([0.0, 300.0], (25, 1)), np.tile([300.0, 0.0], (5, 1))])
    lat, lon = _track_from_steps(steps)
    change = past_course_change_deg(lat[None, :], lon[None, :], k=10)
    assert change[0] == pytest.approx(90.0, abs=0.5)


def test_change_uses_only_the_last_k_steps():
    # The turn happened long ago (outside the last 10 steps): the course change is zero.
    steps = np.vstack([np.tile([300.0, 0.0], (10, 1)), np.tile([0.0, 300.0], (20, 1))])
    lat, lon = _track_from_steps(steps)
    change = past_course_change_deg(lat[None, :], lon[None, :], k=10)
    assert change[0] == pytest.approx(0.0, abs=1e-6)


def test_stationary_vessel_is_treated_as_straight():
    lat = np.full((1, 30), 56.0)
    lon = np.full((1, 30), 10.0)
    assert past_course_change_deg(lat, lon, k=10)[0] == 0.0


def test_course_change_rejects_short_history():
    lat = np.zeros((2, 5))
    with pytest.raises(ValueError):
        past_course_change_deg(lat, lat, k=10)


def test_gate_picks_the_right_source_per_window():
    n, t = 4, 3
    cv = np.zeros((n, t, 2))
    deep = np.ones((n, t, 2))
    feature = np.array([0.0, 4.9, 5.1, 90.0])
    out = gate_predictions(cv, deep, feature, threshold=5.0)
    assert np.all(out[0] == 0.0)  # straight: CV
    assert np.all(out[1] == 0.0)  # below threshold: CV
    assert np.all(out[2] == 1.0)  # above threshold: deep
    assert np.all(out[3] == 1.0)


def test_gate_is_per_window_not_per_step():
    cv = np.zeros((1, 4, 2))
    deep = np.ones((1, 4, 2))
    out = gate_predictions(cv, deep, np.array([0.0]), threshold=5.0)
    assert np.all(out == 0.0)


def test_gate_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        gate_predictions(np.zeros((2, 3, 2)), np.zeros((2, 4, 2)), np.zeros(2), 5.0)


def test_threshold_selection_respects_the_mean_constraint():
    # Threshold 30 has the lowest median but breaks the mean limit (1.01 * 100 = 101).
    rows = [
        {"threshold": 2.0, "mean_ade": 100.5, "median_ade": 80.0},
        {"threshold": 10.0, "mean_ade": 100.9, "median_ade": 70.0},
        {"threshold": 30.0, "mean_ade": 105.0, "median_ade": 50.0},
    ]
    chosen = select_threshold(rows, ensemble_mean_ade=100.0, tol=0.01)
    assert chosen is not None
    assert chosen["threshold"] == 10.0


def test_threshold_selection_returns_none_when_nothing_qualifies():
    rows = [{"threshold": 2.0, "mean_ade": 150.0, "median_ade": 80.0}]
    assert select_threshold(rows, ensemble_mean_ade=100.0, tol=0.01) is None


def test_threshold_selection_tie_goes_to_smaller_threshold():
    rows = [
        {"threshold": 20.0, "mean_ade": 99.0, "median_ade": 60.0},
        {"threshold": 5.0, "mean_ade": 99.0, "median_ade": 60.0},
    ]
    assert select_threshold(rows, ensemble_mean_ade=100.0)["threshold"] == 5.0
