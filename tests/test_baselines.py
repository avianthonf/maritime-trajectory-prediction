"""Tests for aistraj.models.baselines on synthetic heading-frame windows.

Synthetic tracks are integrated numerically (1 s steps) in the heading frame, so the
truth does not reuse the closed forms that the models implement.
"""

import numpy as np
import pandas as pd

from aistraj import geo
from aistraj.data import windows as w
from aistraj.models import baselines as b

H = 30
T = 30
KN = 0.514444


def _synthetic(sog_kn: np.ndarray, omega_deg_min: np.ndarray) -> dict[str, np.ndarray]:
    """Windows for constant-speed, constant-turn-rate vessels, built in the heading frame.

    The anchor is at t = 0 with heading 0. History points are at -29..0 minutes and
    targets at +1..+30 minutes. Heading relative to the anchor at time t is omega * t.
    """
    sog_kn = np.asarray(sog_kn, dtype=np.float64)
    omega_deg_min = np.asarray(omega_deg_min, dtype=np.float64)
    n = sog_kn.shape[0]
    v = sog_kn * KN
    omega_s = np.radians(omega_deg_min) / 60.0

    k = np.arange(-1740, 1801)  # seconds relative to the anchor, 1 s grid
    i0 = 1740  # index of k == 0
    delta = omega_s[:, None] * k[None, :]
    vel = v[:, None, None] * np.stack([np.cos(delta), -np.sin(delta)], axis=-1)
    cum = np.cumsum(vel, axis=1) - vel  # exclusive cumulative sum, 1 s per step
    pos = cum - cum[:, i0 : i0 + 1, :]  # position relative to the anchor

    minutes = np.arange(-29, 31)  # 60 samples, index 29 is the anchor
    idx = minutes * 60 + i0
    samples = pos[:, idx, :]  # (N, 60, 2)
    hist = samples[:, :H]  # minutes -29..0
    fut = samples[:, H:]  # minutes +1..+30

    rel = np.radians(np.degrees(omega_s[:, None]) * 60.0 * minutes[None, :H])
    X = np.zeros((n, H, 6), dtype=np.float32)
    X[..., 0] = hist[..., 0] / 1000.0
    X[..., 1] = hist[..., 1] / 1000.0
    X[..., 2] = (sog_kn[:, None] / 10.0) * np.ones((1, H))
    X[..., 3] = np.sin(rel)
    X[..., 4] = np.cos(rel)
    X[..., 5] = (-minutes[None, :H] / 30.0) * np.ones((n, 1))  # minutes before anchor / 30
    Y_cv = np.zeros((n, T, 2), dtype=np.float32)
    Y_cv[..., 0] = v[:, None] * 60.0 * np.arange(1, T + 1)[None, :]
    return {
        "X_seq": X,
        "sog0": sog_kn,
        "Y": fut.astype(np.float32),
        "Y_cv": Y_cv,
    }


def _err_m(mu: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return np.linalg.norm(mu - Y.astype(np.float64), axis=-1)


def test_stay_still_is_zero_and_has_no_cov() -> None:
    d = _synthetic(np.full(4, 10.0), np.full(4, 2.0))
    pred = b.stay_still(d["X_seq"], T=T)
    assert pred.mu.shape == (4, T, 2)
    assert pred.cov is None
    assert np.all(pred.mu == 0.0)


def test_constant_velocity_matches_y_cv_from_make_windows() -> None:
    lat0, lon0 = 56.0, 10.0
    step_m = 12.0 * KN * 60.0
    a = np.radians(45.0)
    lat = np.empty(121)
    lon = np.empty(121)
    lat[0], lon[0] = lat0, lon0
    for kk in range(1, 121):
        lat[kk], lon[kk] = geo.local_to_latlon(
            step_m * np.sin(a), step_m * np.cos(a), lat[kk - 1], lon[kk - 1]
        )
    n = 121
    df = pd.DataFrame(
        {
            "voyage_id": "v1",
            "mmsi": np.full(n, 211_000_001, dtype=np.int64),
            "ts": pd.date_range("2026-01-01", periods=n, freq="60s", tz="UTC"),
            "lat": lat,
            "lon": lon,
            "sog": np.full(n, 12.0),
            "cog": np.full(n, 45.0),
            "ship_type": "Cargo",
            "width": 12.0,
            "length": 100.0,
            "name": "TEST",
        }
    )
    out = w.make_windows(df)
    pred = b.constant_velocity(out["X_seq"], out["sog0"], T=T)
    np.testing.assert_allclose(pred.mu, out["Y_cv"], atol=1e-3)
    assert pred.cov is None


def test_constant_velocity_formula_and_shape() -> None:
    d = _synthetic(np.array([10.0, 20.0]), np.zeros(2))
    pred = b.constant_velocity(d["X_seq"], d["sog0"], T=T)
    assert pred.mu.shape == (2, T, 2)
    np.testing.assert_allclose(pred.mu, d["Y_cv"], atol=1e-3)
    np.testing.assert_allclose(pred.mu[..., 1], 0.0)


def test_straight_track_cv_and_ctrv_are_exact() -> None:
    d = _synthetic(np.array([8.0, 12.0, 15.0]), np.zeros(3))
    cv = b.constant_velocity(d["X_seq"], d["sog0"], T=T)
    ctrv = b.constant_turn_rate(d["X_seq"], d["sog0"], T=T)
    assert np.max(_err_m(cv.mu, d["Y"])) < 5.0
    assert np.max(_err_m(ctrv.mu, d["Y"])) < 5.0
    np.testing.assert_allclose(ctrv.mu, cv.mu, atol=1e-9)


def test_turn_rate_estimate_recovers_rate_and_clips() -> None:
    d = _synthetic(np.array([12.0, 12.0, 12.0]), np.array([3.0, -3.0, 30.0]))
    rate = b.estimate_turn_rate(d["X_seq"])
    np.testing.assert_allclose(rate[:2], [3.0, -3.0], atol=1e-6)
    assert rate[2] == 10.0  # clipped to max_rate_deg_min


def test_ctrv_starboard_turn_beats_cv_and_bends_to_negative_y() -> None:
    d = _synthetic(np.array([12.0]), np.array([3.0]))  # 3 deg/min clockwise
    cv = b.constant_velocity(d["X_seq"], d["sog0"], T=T)
    ctrv = b.constant_turn_rate(d["X_seq"], d["sog0"], T=T)
    err_cv = _err_m(cv.mu, d["Y"])[0, -1]
    err_ctrv = _err_m(ctrv.mu, d["Y"])[0, -1]
    assert err_ctrv < 0.25 * err_cv
    assert ctrv.mu[0, -1, 1] < 0.0


def test_ctrv_port_turn_gives_positive_y() -> None:
    d = _synthetic(np.array([12.0]), np.array([-3.0]))  # 3 deg/min anticlockwise
    cv = b.constant_velocity(d["X_seq"], d["sog0"], T=T)
    ctrv = b.constant_turn_rate(d["X_seq"], d["sog0"], T=T)
    assert ctrv.mu[0, -1, 1] > 0.0
    assert _err_m(ctrv.mu, d["Y"])[0, -1] < 0.25 * _err_m(cv.mu, d["Y"])[0, -1]


def test_ctrv_closed_form_matches_numerical_arc() -> None:
    # Full turn-rate circle: a 3 deg/min turn for 30 min is a 90 degree heading change.
    d = _synthetic(np.array([12.0]), np.array([3.0]))
    ctrv = b.constant_turn_rate(d["X_seq"], d["sog0"], T=T)
    v = 12.0 * KN
    radius = v / np.radians(3.0 / 60.0)
    # At +30 min the heading change is 90 degrees: x = R, y = -R.
    np.testing.assert_allclose(ctrv.mu[0, -1], [radius, -radius], rtol=2e-3)


def test_gaussian_nll_matches_scipy_logpdf() -> None:
    from scipy.stats import multivariate_normal

    rng = np.random.default_rng(0)
    n, t = 7, 5
    mu = rng.normal(size=(n, t, 2))
    y = rng.normal(size=(n, t, 2))
    a = rng.normal(size=(n, t, 2, 2))
    cov = a @ np.swapaxes(a, -1, -2) + 0.1 * np.eye(2)
    expected = np.mean(
        [
            -multivariate_normal.logpdf(y[i, k], mean=mu[i, k], cov=cov[i, k])
            for i in range(n)
            for k in range(t)
        ]
    )
    assert abs(b.gaussian_nll(mu, cov, y) - expected) < 1e-9


def test_gaussian_nll_is_minimal_at_the_mean() -> None:
    cov = np.broadcast_to(np.diag([4.0, 9.0]), (3, 2, 2)).copy()
    mu = np.zeros((3, 2))
    at_mean = b.gaussian_nll(mu, cov, mu)
    off_mean = b.gaussian_nll(mu, cov, mu + 2.0)
    assert off_mean > at_mean


def _noisy_copy(X: np.ndarray, sigma_m: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = X.copy()
    out[..., 0:2] += (rng.normal(scale=sigma_m, size=out[..., 0:2].shape) / 1000.0).astype(
        np.float32
    )
    return out


def _random_windows(n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    sog = rng.uniform(6.0, 14.0, size=n)
    omega = rng.normal(scale=0.5, size=n)
    return _synthetic(sog, omega)


def test_kalman_predict_shapes_and_straight_track_error() -> None:
    d = _synthetic(np.array([10.0, 14.0]), np.zeros(2))
    kf = b.KalmanCV()
    pred = kf.predict(d["X_seq"], T=T)
    assert pred.mu.shape == (2, T, 2)
    assert pred.cov.shape == (2, T, 2, 2)
    assert np.max(_err_m(pred.mu, d["Y"])) < 5.0


def test_kalman_covariance_is_pd_and_trace_grows_with_horizon() -> None:
    d = _random_windows(50, seed=1)
    pred = b.KalmanCV(q=1e-2, r=100.0).predict(_noisy_copy(d["X_seq"], 30.0, seed=2), T=T)
    eig_min = np.linalg.eigvalsh(pred.cov).min()
    assert eig_min > 0.0
    trace = np.trace(pred.cov, axis1=-2, axis2=-1)  # (N, T)
    assert np.all(np.diff(trace, axis=1) >= -1e-6)
    assert np.all(trace[:, -1] > trace[:, 0])


def test_kalman_fit_prefers_smaller_r_on_clean_than_noisy_data() -> None:
    d = _random_windows(300, seed=3)
    q_grid = np.logspace(-4, 0, 5)
    r_grid = np.logspace(0, 4, 9)
    clean = b.KalmanCV().fit(d["X_seq"], d["Y"], q_grid, r_grid)
    noisy = b.KalmanCV().fit(_noisy_copy(d["X_seq"], 30.0, seed=4), d["Y"], q_grid, r_grid)
    assert clean.r < noisy.r
    assert np.isfinite(clean.nll_) and np.isfinite(noisy.nll_)


def test_kalman_params_round_trip_through_dict() -> None:
    kf = b.KalmanCV(q=0.03, r=250.0)
    kf.nll_ = 1.5
    restored = b.KalmanCV.from_dict(kf.to_dict())
    assert (restored.q, restored.r, restored.dt) == (0.03, 250.0, 60.0)
    d = _synthetic(np.array([12.0]), np.array([1.0]))
    np.testing.assert_allclose(
        restored.predict(d["X_seq"]).mu, kf.predict(d["X_seq"]).mu, rtol=1e-12
    )
