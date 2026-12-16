"""Tests for aistraj.eval.route_novelty: the route-duplicate match on synthetic tracks."""

import numpy as np

from aistraj.eval.route_novelty import TRACK_STEPS, route_duplicated, to_metres, window_geometry


def _straight_offsets(n_steps: int = len(TRACK_STEPS)) -> np.ndarray:
    """One track: points moving 100 m east per step, as offsets from the anchor (first point)."""
    steps = np.arange(n_steps, dtype=float)
    return np.stack([steps * 100.0, np.zeros(n_steps)], axis=-1)[None]


def _anchors(x: float) -> np.ndarray:
    return np.array([[x, 0.0]])


def test_identical_track_within_radius_is_duplicated() -> None:
    track = _straight_offsets()
    flags = route_duplicated(_anchors(0.0), track, _anchors(500.0), track)
    assert flags.tolist() == [True]


def test_anchor_beyond_radius_is_not_duplicated_even_with_identical_track() -> None:
    track = _straight_offsets()
    flags = route_duplicated(_anchors(0.0), track, _anchors(1500.0), track)
    assert flags.tolist() == [False]


def test_track_offset_within_rms_threshold_is_duplicated() -> None:
    test = _straight_offsets()
    train = test + np.array([0.0, 100.0])  # every point 100 m to the north: RMS 100 m
    flags = route_duplicated(_anchors(0.0), test, _anchors(0.0), train)
    assert flags.tolist() == [True]


def test_track_offset_beyond_rms_threshold_is_not_duplicated() -> None:
    test = _straight_offsets()
    train = test + np.array([0.0, 400.0])  # RMS 400 m, above the 300 m threshold
    flags = route_duplicated(_anchors(0.0), test, _anchors(0.0), train)
    assert flags.tolist() == [False]


def test_one_matching_training_window_is_enough_among_many() -> None:
    test = _straight_offsets()
    far_track = test + np.array([0.0, 900.0])
    train_anchor = np.array([[0.0, 0.0], [200.0, 0.0]])
    train_offsets = np.concatenate([far_track, test])
    flags = route_duplicated(_anchors(0.0), test, train_anchor, train_offsets)
    assert flags.tolist() == [True]


def test_chunking_gives_the_same_flags_as_one_pass() -> None:
    rng = np.random.default_rng(0)
    test_anchor = rng.uniform(0, 5000, size=(40, 2))
    train_anchor = rng.uniform(0, 5000, size=(300, 2))
    base = _straight_offsets()
    test_offsets = np.repeat(base, 40, axis=0) + rng.normal(0, 60, size=(40, len(TRACK_STEPS), 2))
    train_offsets = np.repeat(base, 300, axis=0) + rng.normal(
        0, 60, size=(300, len(TRACK_STEPS), 2)
    )
    one = route_duplicated(test_anchor, test_offsets, train_anchor, train_offsets, chunk=1000)
    many = route_duplicated(test_anchor, test_offsets, train_anchor, train_offsets, chunk=7)
    assert np.array_equal(one, many)


def test_window_geometry_gives_offsets_from_the_anchor() -> None:
    lat0 = np.array([56.0])
    lon0 = np.array([11.0])
    hist_lat = np.full((1, 30), 56.0) + np.linspace(-0.01, 0.0, 30)[None]
    hist_lon = np.full((1, 30), 11.0)
    anchor, offsets = window_geometry(lat0, lon0, hist_lat, hist_lon)
    assert np.allclose(anchor[0], to_metres(lat0, lon0)[0])
    # the last sampled step is the anchor itself, so its offset is zero
    assert np.allclose(offsets[0, -1], 0.0, atol=1e-6)
    assert offsets.shape == (1, len(TRACK_STEPS), 2)
