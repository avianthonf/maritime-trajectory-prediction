"""Tests for adaptive conformal inference on synthetic streams (ADR 0029).

The shifted stream has a covariance that changes halfway. Split conformal, fitted before the
shift, under-covers after it. Adaptive conformal inference should bring the long-run coverage
back near the target.
"""

from __future__ import annotations

import numpy as np
import pytest

from aistraj.eval.conformal import AdaptiveConformal, ConformalCalibrator, conformal_rank
from aistraj.eval.metrics import region_area_km2

T = 2
SIGMA = np.array([[900.0, 300.0], [300.0, 400.0]])


def _draw(rng: np.random.Generator, n: int, scale: float) -> np.ndarray:
    L = np.linalg.cholesky(SIGMA) * scale
    return rng.standard_normal((n, T, 2)) @ L.T


def _cov(n: int) -> np.ndarray:
    return np.broadcast_to(SIGMA, (n, T, 2, 2)).copy()


def test_update_rule_matches_a_manual_walk() -> None:
    # Euclidean scores with known values: calibration norms 1..100, so the 0.9 rank is 91.
    n = 100
    Y_cal = np.zeros((n, 1, 2))
    Y_cal[:, 0, 0] = np.arange(1, n + 1)
    mu_cal = np.zeros_like(Y_cal)
    rng = np.random.default_rng(0)
    N = 300
    test_scores = rng.uniform(0.0, 120.0, size=N)
    Y_t = np.zeros((N, 1, 2))
    Y_t[:, 0, 0] = test_scores
    mu_t = np.zeros_like(Y_t)
    times = rng.permutation(N)  # the stream is in this time order, not the array order

    gamma = 0.02
    aci = AdaptiveConformal(levels=(0.9,), gamma=gamma).fit(mu_cal, None, Y_cal)
    run = aci.run(mu_t, None, Y_t, times=times)

    # Manual walk over the same order, using the same rank rule.
    alpha = 0.1
    ordered = np.arange(1, n + 1, dtype=float)
    expected_thr = np.empty(N)
    expected_hit = np.empty(N, dtype=bool)
    for i in np.argsort(times, kind="stable"):
        level = 1.0 - alpha
        if level >= 1.0:
            thr = np.inf
        elif level <= 0.0:
            thr = -np.inf
        else:
            k = conformal_rank(n, level)
            thr = np.inf if k > n else ordered[k - 1]
        expected_thr[i] = thr
        inside = test_scores[i] <= thr
        expected_hit[i] = inside
        alpha += gamma * (0.1 - (0.0 if inside else 1.0))

    np.testing.assert_array_equal(run.thresholds[0.9][:, 0], expected_thr)
    np.testing.assert_array_equal(run.hits(mu_t, None, Y_t)[0.9][:, 0], expected_hit)


def test_long_run_coverage_recovers_after_a_shift_where_split_does_not() -> None:
    rng = np.random.default_rng(21)
    n_cal, n_each = 4000, 10000
    cal = _draw(rng, n_cal, 1.0)
    first = _draw(rng, n_each, 1.0)
    second = _draw(rng, n_each, 2.0)  # covariance x4 after the shift
    Y_t = np.concatenate([first, second])
    times = np.arange(2 * n_each)  # time order is the array order
    mu_c, cov_c = np.zeros_like(cal), _cov(n_cal)
    mu_t, cov_t = np.zeros_like(Y_t), _cov(2 * n_each)

    split = ConformalCalibrator(levels=(0.9,)).fit(mu_c, cov_c, cal)
    split_hits = split.hits(mu_t, cov_t, Y_t)[0.9]
    split_after_shift = float(split_hits[n_each:].mean())
    assert split_after_shift < 0.7  # the shift breaks the fixed threshold

    aci = AdaptiveConformal(levels=(0.9,), gamma=0.005).fit(mu_c, cov_c, cal)
    hits = aci.run(mu_t, cov_t, Y_t, times=times).hits(mu_t, cov_t, Y_t)[0.9]
    overall = float(hits.mean())
    assert abs(overall - 0.9) < 0.02, overall
    # After a burn-in the coverage in the shifted half is also near target.
    after = float(hits[n_each + 2000 :].mean())
    assert abs(after - 0.9) < 0.03, after


def test_no_shift_stays_on_target() -> None:
    rng = np.random.default_rng(8)
    cal = _draw(rng, 3000, 1.0)
    Y_t = _draw(rng, 15000, 1.0)
    mu_c, cov_c = np.zeros_like(cal), _cov(3000)
    mu_t, cov_t = np.zeros_like(Y_t), _cov(15000)
    aci = AdaptiveConformal(levels=(0.5, 0.9), gamma=0.005).fit(mu_c, cov_c, cal)
    hits = aci.run(mu_t, cov_t, Y_t).hits(mu_t, cov_t, Y_t)
    for p in (0.5, 0.9):
        assert abs(float(hits[p].mean()) - p) < 0.015, (p, float(hits[p].mean()))


def test_small_calibration_gives_infinite_thresholds_at_first() -> None:
    rng = np.random.default_rng(2)
    cal = _draw(rng, 5, 1.0)  # rank ceil(6 * 0.9) = 6 > 5: the first threshold is infinite
    Y_t = _draw(rng, 50, 1.0)
    mu_c, cov_c = np.zeros_like(cal), _cov(5)
    mu_t, cov_t = np.zeros_like(Y_t), _cov(50)
    run = AdaptiveConformal(levels=(0.9,), gamma=0.01).fit(mu_c, cov_c, cal).run(mu_t, cov_t, Y_t)
    assert np.isinf(run.thresholds[0.9][0]).all()
    assert np.isfinite(run.hits(mu_t, cov_t, Y_t)[0.9]).all()


def test_areas_are_per_window_and_match_the_ellipse_formula() -> None:
    rng = np.random.default_rng(4)
    cal = _draw(rng, 400, 1.0)
    Y_t = _draw(rng, 60, 1.0)
    mu_c, cov_c = np.zeros_like(cal), _cov(400)
    mu_t, cov_t = np.zeros_like(Y_t), _cov(60)
    run = AdaptiveConformal(levels=(0.9,), gamma=0.01).fit(mu_c, cov_c, cal).run(mu_t, cov_t, Y_t)
    areas = run.areas_km2(cov_t)[0.9]
    assert areas.shape == (60, T)
    expected = region_area_km2(cov_t, run.thresholds[0.9])
    np.testing.assert_allclose(areas, expected)


def test_rejects_bad_arguments_and_unfitted_use() -> None:
    with pytest.raises(ValueError):
        AdaptiveConformal(gamma=0.0)
    with pytest.raises(ValueError):
        AdaptiveConformal(levels=(1.0,))
    rng = np.random.default_rng(1)
    Y = _draw(rng, 10, 1.0)
    with pytest.raises(RuntimeError):
        AdaptiveConformal().run(np.zeros_like(Y), _cov(10), Y)
