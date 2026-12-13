"""Tests for split conformal calibration on synthetic exchangeable Gaussian data."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy.stats import chi2

from aistraj.eval.conformal import (
    ConformalCalibrator,
    conformal_rank,
    fit_conformal,
    raw_gaussian_coverage,
    scores_euclidean,
    scores_mahalanobis,
)

T = 3
SIGMA = np.array([[900.0, 300.0], [300.0, 400.0]])  # m^2, true noise covariance


def _sample(rng: np.random.Generator, n: int, cov: np.ndarray = SIGMA):
    """Heading-frame truth Y ~ N(0, cov) per step, and the matching mu = 0 predictions."""
    L = np.linalg.cholesky(cov)
    Y = rng.standard_normal((n, T, 2)) @ L.T
    mu = np.zeros((n, T, 2))
    return mu, Y


def _model_cov(n: int, cov: np.ndarray = SIGMA) -> np.ndarray:
    return np.broadcast_to(cov, (n, T, 2, 2)).copy()


# ---------------------------------------------------------------------------
# Quantile arithmetic
# ---------------------------------------------------------------------------


def test_rank_is_ceil_n_plus_one_times_level() -> None:
    assert conformal_rank(5000, 0.9) == 4501  # 5001 * 0.9 = 4500.9
    assert conformal_rank(100, 0.5) == 51  # 101 * 0.5 = 50.5
    # An exact integer product gives that rank, not the next one.
    assert conformal_rank(9, 0.5) == 5  # 10 * 0.5 = 5.0
    assert conformal_rank(29, 0.1) == 3  # 30 * 0.1 = 3.0


def test_threshold_is_the_kth_order_statistic() -> None:
    scores = np.arange(1, 101, dtype=float)  # 1..100, already sorted
    thr = fit_conformal(scores, levels=(0.5, 0.9))
    # n = 100: rank for 0.5 is ceil(50.5) = 51, rank for 0.9 is ceil(90.9) = 91.
    assert thr[0.5][0] == 51.0
    assert thr[0.9][0] == 91.0


def test_threshold_is_infinite_when_rank_exceeds_n() -> None:
    # n = 5, p = 0.9: rank ceil(6 * 0.9) = 6 > 5, so the region must be unbounded.
    thr = fit_conformal(np.arange(5, dtype=float), levels=(0.9,))
    assert np.isinf(thr[0.9]).all()


def test_fit_conformal_is_per_step() -> None:
    scores = np.column_stack([np.arange(1, 11), 10 * np.arange(1, 11)]).astype(float)
    thr = fit_conformal(scores, levels=(0.5,))
    assert thr[0.5].shape == (2,)
    assert thr[0.5][1] == pytest.approx(10 * thr[0.5][0])


def test_fit_conformal_rejects_non_finite_scores() -> None:
    with pytest.raises(ValueError):
        fit_conformal(np.array([1.0, np.nan, 2.0]))


# ---------------------------------------------------------------------------
# Coverage on exchangeable data
# ---------------------------------------------------------------------------


def test_conformal_coverage_on_exchangeable_gaussian() -> None:
    rng = np.random.default_rng(42)
    mu_c, Y_c = _sample(rng, 5000)
    mu_t, Y_t = _sample(rng, 20000)
    cal = ConformalCalibrator().fit(mu_c, _model_cov(5000), Y_c)
    cov = cal.coverage(mu_t, _model_cov(20000), Y_t)
    for p in (0.5, 0.9):
        assert np.all(np.abs(cov[p] - p) < 0.02), (p, cov[p])


def test_mahalanobis_threshold_for_well_specified_gaussian() -> None:
    rng = np.random.default_rng(0)
    mu_c, Y_c = _sample(rng, 5000)
    thr = fit_conformal(scores_mahalanobis(mu_c, _model_cov(5000), Y_c), levels=(0.9,))
    target = math.sqrt(chi2.ppf(0.9, df=2))  # 2.146
    assert target == pytest.approx(2.146, abs=1e-3)
    assert np.all(np.abs(thr[0.9] / target - 1.0) < 0.05)


def test_misspecified_model_raw_coverage_low_but_conformal_nominal() -> None:
    rng = np.random.default_rng(5)
    n = 5000
    mu_c, Y_c = _sample(rng, n)
    mu_t, Y_t = _sample(rng, 20000)
    too_small = SIGMA * 0.25  # the model claims a covariance a quarter the true size
    raw = raw_gaussian_coverage(mu_t, _model_cov(20000, too_small), Y_t, 0.9)
    # Under this misspecification the true D^2 must be <= 1.151 to be covered: about 0.44.
    assert np.all(raw < 0.5)

    cal = ConformalCalibrator().fit(mu_c, _model_cov(n, too_small), Y_c)
    cov = cal.coverage(mu_t, _model_cov(20000, too_small), Y_t)
    assert np.all(np.abs(cov[0.9] - 0.9) < 0.02)
    assert np.all(np.abs(cov[0.5] - 0.5) < 0.02)


def test_raw_coverage_matches_nominal_when_well_specified() -> None:
    rng = np.random.default_rng(9)
    mu_t, Y_t = _sample(rng, 20000)
    raw = raw_gaussian_coverage(mu_t, _model_cov(20000), Y_t, 0.9)
    assert np.all(np.abs(raw - 0.9) < 0.02)


# ---------------------------------------------------------------------------
# Circles, areas and serialisation
# ---------------------------------------------------------------------------


def test_euclidean_calibrator_gives_circles_and_areas() -> None:
    rng = np.random.default_rng(1)
    mu_c, Y_c = _sample(rng, 2000)
    cal = ConformalCalibrator().fit(mu_c, None, Y_c)
    assert cal.score == "euclidean"
    radii = cal.regions(mu_c[:1], None)[0.9]
    assert radii.shape == (T,)
    areas = cal.areas_km2(None)[0.9]
    assert areas.shape == (T,)
    assert areas[0] == pytest.approx(math.pi * radii[0] ** 2 / 1e6)
    # Test coverage of the Euclidean region on fresh data.
    mu_t, Y_t = _sample(rng, 10000)
    assert np.all(np.abs(cal.coverage(mu_t, None, Y_t)[0.9] - 0.9) < 0.02)


def test_mahalanobis_calibrator_requires_cov() -> None:
    rng = np.random.default_rng(2)
    mu_c, Y_c = _sample(rng, 200)
    cal = ConformalCalibrator().fit(mu_c, _model_cov(200), Y_c)
    with pytest.raises(ValueError):
        cal.hits(mu_c, None, Y_c)


def test_unfitted_calibrator_raises() -> None:
    with pytest.raises(RuntimeError):
        ConformalCalibrator().regions(np.zeros((1, T, 2)), None)


def test_areas_km2_ellipse_shape_and_value() -> None:
    rng = np.random.default_rng(3)
    mu_c, Y_c = _sample(rng, 1000)
    cal = ConformalCalibrator().fit(mu_c, _model_cov(1000), Y_c)
    areas = cal.areas_km2(_model_cov(7))[0.5]
    assert areas.shape == (7, T)
    q = cal.regions(mu_c[:1], None)[0.5][0]
    expected = math.pi * q * q * math.sqrt(np.linalg.det(SIGMA)) / 1e6
    assert areas[0, 0] == pytest.approx(expected, rel=1e-9)


def test_to_dict_from_dict_round_trip_through_json() -> None:
    rng = np.random.default_rng(4)
    mu_c, Y_c = _sample(rng, 300)
    cal = ConformalCalibrator().fit(mu_c, _model_cov(300), Y_c)
    text = json.dumps(cal.to_dict())
    back = ConformalCalibrator.from_dict(json.loads(text))
    assert back.n_cal == 300
    assert back.score == "mahalanobis"
    for p in (0.5, 0.9):
        assert np.allclose(back.regions(None, None)[p], cal.regions(None, None)[p])


def test_scores_euclidean_is_norm_of_error() -> None:
    mu = np.zeros((1, T, 2))
    Y = np.zeros((1, T, 2))
    Y[..., 0] = 3.0
    Y[..., 1] = 4.0
    assert np.allclose(scores_euclidean(mu, Y), 5.0)


def test_summarize_reports_conformal_coverage_and_areas() -> None:
    from aistraj.data.windows import windows_to_latlon
    from aistraj.eval.metrics import summarize

    rng = np.random.default_rng(11)
    n_cal, n_test, steps = 3000, 3000, 30
    L = np.linalg.cholesky(SIGMA)
    Y_c = rng.standard_normal((n_cal, steps, 2)) @ L.T
    Y_t = rng.standard_normal((n_test, steps, 2)) @ L.T
    mu_c = np.zeros_like(Y_c)
    mu_t = np.zeros_like(Y_t)
    too_small = SIGMA * 0.25
    cal = ConformalCalibrator().fit(mu_c, np.broadcast_to(too_small, (n_cal, steps, 2, 2)), Y_c)

    lat0 = np.full(n_test, 56.0)
    lon0 = np.full(n_test, 10.0)
    cog0 = np.zeros(n_test)
    flat, flon = windows_to_latlon(Y_t, lat0, lon0, cog0)
    windows = {
        "Y": Y_t,
        "future_lat": flat,
        "future_lon": flon,
        "lat0": lat0,
        "lon0": lon0,
        "cog0": cog0,
        "sog0": np.full(n_test, 10.0),
        "mmsi": np.arange(n_test) % 40,
        "ship_group": np.array(["cargo"] * n_test, dtype=object),
    }
    cov_t = np.broadcast_to(too_small, (n_test, steps, 2, 2)).copy()
    df = summarize("misspecified", mu_t, cov_t, windows, calib=cal)
    row = df.set_index("horizon").loc["30"]
    assert abs(row["coverage_90"] - 0.9) < 0.02
    assert abs(row["coverage_50"] - 0.5) < 0.02
    assert row["raw_coverage_90"] < 0.5
    assert row["n_vessels"] == 40
    # Conformal ellipses are larger than the raw 0.9 ellipse here, because the model is too sharp.
    assert row["area_90_km2_mean"] > 0
