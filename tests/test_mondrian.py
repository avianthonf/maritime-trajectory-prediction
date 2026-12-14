"""Tests for Mondrian (per-group) split conformal on synthetic groups (ADR 0029).

Two groups share one predicted covariance, but their true errors differ in scale. A single
global threshold then covers the small-error group too often and the large-error group too
rarely. Per-group thresholds should bring both to the nominal level.
"""

from __future__ import annotations

import numpy as np
import pytest

from aistraj.eval.conformal import ConformalCalibrator, MondrianCalibrator

T = 3
SIGMA = np.array([[900.0, 300.0], [300.0, 400.0]])  # m^2, the covariance the model claims


def _draw(rng: np.random.Generator, n: int, scale: float) -> np.ndarray:
    """Targets with true covariance scale^2 * SIGMA, per step, with mu = 0."""
    L = np.linalg.cholesky(SIGMA) * scale
    return rng.standard_normal((n, T, 2)) @ L.T


def _cov(n: int) -> np.ndarray:
    return np.broadcast_to(SIGMA, (n, T, 2, 2)).copy()


def _two_groups(rng, n_cal: int, n_test: int):
    """Calibration and test windows for groups "A" (scale 1) and "B" (scale 3)."""
    labels_c = np.array(["A"] * n_cal + ["B"] * n_cal, dtype=object)
    Y_c = np.concatenate([_draw(rng, n_cal, 1.0), _draw(rng, n_cal, 3.0)])
    labels_t = np.array(["A"] * n_test + ["B"] * n_test, dtype=object)
    Y_t = np.concatenate([_draw(rng, n_test, 1.0), _draw(rng, n_test, 3.0)])
    return labels_c, Y_c, labels_t, Y_t


def _group_coverage(hits: np.ndarray, labels: np.ndarray, group: str, step: int) -> float:
    return float(hits[labels == group, step].mean())


def test_mondrian_hits_per_group_coverage_where_global_does_not() -> None:
    rng = np.random.default_rng(11)
    labels_c, Y_c, labels_t, Y_t = _two_groups(rng, n_cal=4000, n_test=20000)
    mu_c = np.zeros_like(Y_c)
    mu_t = np.zeros_like(Y_t)
    cov_c = _cov(len(Y_c))
    cov_t = _cov(len(Y_t))

    global_cal = ConformalCalibrator(levels=(0.9,)).fit(mu_c, cov_c, Y_c)
    global_hits = global_cal.hits(mu_t, cov_t, Y_t)[0.9]
    mond = MondrianCalibrator(levels=(0.9,), by="ship_group", min_count=200).fit(
        mu_c, cov_c, Y_c, labels_c
    )
    mond_hits = mond.hits(mu_t, cov_t, Y_t, labels_t)[0.9]

    for step in range(T):
        # The global threshold is wrong for at least one group by a wide margin.
        g_gap = max(abs(_group_coverage(global_hits, labels_t, g, step) - 0.9) for g in ("A", "B"))
        assert g_gap > 0.05, (step, g_gap)
        # Per-group thresholds hit the nominal level in both groups.
        for group in ("A", "B"):
            assert abs(_group_coverage(mond_hits, labels_t, group, step) - 0.9) < 0.02, (
                group,
                step,
            )
    assert mond.fallback_groups == []
    assert mond.counts == {"A": 4000, "B": 4000}


def test_small_group_falls_back_to_global_and_is_recorded() -> None:
    rng = np.random.default_rng(3)
    n_big, n_small = 1000, 50
    Y_c = np.concatenate([_draw(rng, n_big, 1.0), _draw(rng, n_small, 3.0)])
    labels_c = np.array(["big"] * n_big + ["small"] * n_small, dtype=object)
    mu_c = np.zeros_like(Y_c)
    cov_c = _cov(len(Y_c))
    Y_t = _draw(rng, 500, 3.0)
    labels_t = np.array(["small"] * 250 + ["big"] * 250, dtype=object)
    mu_t, cov_t = np.zeros_like(Y_t), _cov(len(Y_t))

    mond = MondrianCalibrator(levels=(0.5, 0.9), by="speed_band", min_count=200).fit(
        mu_c, cov_c, Y_c, labels_c
    )
    assert mond.fallback_groups == ["small"]
    assert mond.counts == {"big": n_big, "small": n_small}
    assert mond.fallback_for(labels_t) == ["small"]

    global_hits = (
        ConformalCalibrator(levels=(0.5, 0.9)).fit(mu_c, cov_c, Y_c).hits(mu_t, cov_t, Y_t)
    )
    mond_hits = mond.hits(mu_t, cov_t, Y_t, labels_t)
    small = labels_t == "small"
    for p in (0.5, 0.9):
        np.testing.assert_array_equal(mond_hits[p][small], global_hits[p][small])


def test_unlabelled_and_unseen_windows_use_the_global_calibrator() -> None:
    rng = np.random.default_rng(4)
    n = 600
    Y_c = _draw(rng, n, 1.0)
    labels_c = np.array(["A"] * n, dtype=object)
    mu_c, cov_c = np.zeros_like(Y_c), _cov(n)
    mond = MondrianCalibrator(levels=(0.9,), min_count=200).fit(mu_c, cov_c, Y_c, labels_c)

    Y_t = _draw(rng, 40, 1.0)
    labels_t = np.array(["A"] * 10 + [None] * 10 + ["Z"] * 20, dtype=object)
    mu_t, cov_t = np.zeros_like(Y_t), _cov(40)
    assert mond.fallback_for(labels_t) == ["Z"]
    hits = mond.hits(mu_t, cov_t, Y_t, labels_t)[0.9]
    global_hits = (
        ConformalCalibrator(levels=(0.9,)).fit(mu_c, cov_c, Y_c).hits(mu_t, cov_t, Y_t)[0.9]
    )
    np.testing.assert_array_equal(hits[10:], global_hits[10:])


def test_single_group_with_min_count_one_equals_global() -> None:
    rng = np.random.default_rng(5)
    Y_c = _draw(rng, 500, 1.0)
    Y_t = _draw(rng, 300, 2.0)
    mu_c, cov_c = np.zeros_like(Y_c), _cov(500)
    mu_t, cov_t = np.zeros_like(Y_t), _cov(300)
    labels_c = np.array(["only"] * 500, dtype=object)
    labels_t = np.array(["only"] * 300, dtype=object)

    mond = MondrianCalibrator(levels=(0.5, 0.9), min_count=1).fit(mu_c, cov_c, Y_c, labels_c)
    global_cal = ConformalCalibrator(levels=(0.5, 0.9)).fit(mu_c, cov_c, Y_c)
    ours = mond.hits(mu_t, cov_t, Y_t, labels_t)
    ref = global_cal.hits(mu_t, cov_t, Y_t)
    for p in (0.5, 0.9):
        np.testing.assert_array_equal(ours[p], ref[p])
    areas = mond.areas_km2(cov_t, labels_t, n_steps=T)
    np.testing.assert_allclose(areas[0.9], global_cal.areas_km2(cov_t)[0.9])


def test_euclidean_mondrian_areas_are_circles_per_group() -> None:
    rng = np.random.default_rng(6)
    n = 20000
    Y_c = np.concatenate([_draw(rng, n, 1.0), _draw(rng, n, 3.0)])
    labels_c = np.array(["A"] * n + ["B"] * n, dtype=object)
    mu_c = np.zeros_like(Y_c)
    mond = MondrianCalibrator(levels=(0.9,), min_count=100).fit(mu_c, None, Y_c, labels_c)
    labels_t = np.array(["A", "B"], dtype=object)
    areas = mond.areas_km2(None, labels_t, n_steps=T)[0.9]
    assert areas.shape == (2, T)
    # The B threshold is about three times the A threshold, so its circle is about nine times
    # the area.
    assert areas[1, 0] / areas[0, 0] == pytest.approx(9.0, rel=0.1)


def test_mondrian_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        MondrianCalibrator(min_count=0)
    mond = MondrianCalibrator()
    with pytest.raises(RuntimeError):
        mond.hits(np.zeros((1, T, 2)), None, np.zeros((1, T, 2)), np.array(["A"], dtype=object))
    with pytest.raises(ValueError):
        MondrianCalibrator().fit(
            np.zeros((2, T, 2)), None, np.zeros((2, T, 2)), np.array(["A"], dtype=object)
        )
