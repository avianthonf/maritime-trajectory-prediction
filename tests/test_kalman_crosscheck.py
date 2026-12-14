"""Cross-check of aistraj.models.baselines.KalmanCV against filterpy (test only).

filterpy 2.0.0 is a dev dependency. Both filters get the same constant-velocity model:
state [x, y, vx, vy] in metres and m/s, dt = 60 s, F and H as in the model, the white-noise
acceleration Q with spectral density q, R = r I2, and the same x0 and P0. The test builds
x0, P0, Q and R from the formulas in this file, not from the production helpers, so a bug in
the production initialisation or noise matrices would show up here.

KalmanCV does not expose its filtered state, only forecasts. The filtered mean is recovered
exactly from the 1- and 2-step forecasts: mu_1 = p + dt v and mu_2 = p + 2 dt v, so
v = (mu_2 - mu_1) / dt and p = mu_1 - dt v. The filtered position covariance is checked
through the position block of the one-step forecast covariance, which is F P F^T + Q with
the filtered P. The full 4x4 filtered covariance is therefore checked only through these
projections, and through the 30-step forecast covariances, which depend on all of P.
"""

import copy

import numpy as np
import pytest

KalmanFilter = pytest.importorskip("filterpy.kalman").KalmanFilter

from aistraj.models.baselines import KalmanCV  # noqa: E402

DT = 60.0
KN_TO_MS = 0.514444  # the knot-to-metre-per-second factor used by the model
Q_SPEC = 0.03  # process noise spectral density (m^2/s^3)
R_VAR = 250.0  # measurement noise variance (m^2)
H_STEPS = 30  # history length
T_STEPS = 30  # forecast length
RTOL = 1e-6
ATOL = 1e-6


def _matrices() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """F, H, Q, R written out from the constant-velocity model, state order [x, y, vx, vy]."""
    F = np.array(
        [
            [1.0, 0.0, DT, 0.0],
            [0.0, 1.0, 0.0, DT],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    # White-noise acceleration, per axis on (position, velocity), spectral density Q_SPEC.
    block = Q_SPEC * np.array([[DT**3 / 3.0, DT**2 / 2.0], [DT**2 / 2.0, DT]])
    Q = np.zeros((4, 4))
    for p, v in ((0, 2), (1, 3)):
        idx = [p, v]
        Q[np.ix_(idx, idx)] = block
    R = R_VAR * np.eye(2)
    return F, H, Q, R


def _synthetic_windows(n: int, seed: int) -> np.ndarray:
    """Noisy heading-frame histories (N, H, 6) in the layout of aistraj.data.windows.

    Columns: 0-1 position in km, 2 SOG/10, 3-4 sin and cos of the course relative to the
    anchor, 5 time before the anchor / 30. Positions are a slow turn plus 25 m noise.
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n, H_STEPS, 6))
    minutes = np.arange(-(H_STEPS - 1), 1)  # -29..0
    for w in range(n):
        sog_kn = rng.uniform(6.0, 18.0)
        v = sog_kn * KN_TO_MS
        omega = np.radians(rng.uniform(-1.0, 1.0))  # rad/min, small turn
        rel = omega * minutes  # course relative to the anchor course at each minute
        # Heading-frame velocity (v cos, -v sin) integrated over minutes, anchor at 0.
        vx = v * np.cos(rel) * DT
        vy = -v * np.sin(rel) * DT
        px = np.cumsum(vx)
        py = np.cumsum(vy)
        px -= px[-1]  # anchor (minute 0) at the origin
        py -= py[-1]
        px += rng.normal(0.0, 25.0, H_STEPS)
        py += rng.normal(0.0, 25.0, H_STEPS)
        X[w, :, 0] = px / 1000.0
        X[w, :, 1] = py / 1000.0
        X[w, :, 2] = sog_kn / 10.0
        X[w, :, 3] = np.sin(rel)
        X[w, :, 4] = np.cos(rel)
        X[w, :, 5] = minutes / 30.0
    return X


def _initial_state(X_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """x0 and P0 from the oldest history point, written out independently of the model."""
    speed = X_w[0, 2] * 10.0 * KN_TO_MS
    delta = np.arctan2(X_w[0, 3], X_w[0, 4])
    x0 = np.array(
        [
            X_w[0, 0] * 1000.0,
            X_w[0, 1] * 1000.0,
            speed * np.cos(delta),
            -speed * np.sin(delta),
        ]
    )
    P0 = np.diag([1e6, 1e6, 100.0, 100.0])
    return x0, P0


def _make_filter(X_w: np.ndarray) -> object:
    F, H, Q, R = _matrices()
    x0, P0 = _initial_state(X_w)
    kf = KalmanFilter(dim_x=4, dim_z=2)
    kf.F = F
    kf.H = H
    kf.Q = Q
    kf.R = R
    kf.x = x0.reshape(4, 1)
    kf.P = P0
    return kf


def test_filtered_state_and_covariance_match_filterpy() -> None:
    X = _synthetic_windows(n=4, seed=11)
    model = KalmanCV(q=Q_SPEC, r=R_VAR, dt=DT)
    for w in range(X.shape[0]):
        kf = _make_filter(X[w])
        for i in range(1, H_STEPS):
            kf.predict()
            kf.update(X[w, i, :2] * 1000.0)

            # Filtered state after update i, from the model's forecasts on the prefix 0..i.
            prefix = X[w : w + 1, : i + 1]
            two = model.predict(prefix, T=2).mu[0]
            v_ours = (two[1] - two[0]) / DT
            p_ours = two[0] - DT * v_ours
            np.testing.assert_allclose(p_ours, kf.x[:2, 0], rtol=RTOL, atol=ATOL)
            np.testing.assert_allclose(v_ours, kf.x[2:4, 0], rtol=RTOL, atol=ATOL)

            # Filtered position covariance, through the one-step forecast covariance.
            one_step = model.predict(prefix, T=1).cov[0, 0]
            after = copy.deepcopy(kf)
            after.predict()
            np.testing.assert_allclose(one_step, after.P[:2, :2], rtol=RTOL, atol=ATOL)


def test_multi_step_forecasts_match_filterpy() -> None:
    X = _synthetic_windows(n=4, seed=12)
    model = KalmanCV(q=Q_SPEC, r=R_VAR, dt=DT)
    pred = model.predict(X, T=T_STEPS)
    for w in range(X.shape[0]):
        kf = _make_filter(X[w])
        for i in range(1, H_STEPS):
            kf.predict()
            kf.update(X[w, i, :2] * 1000.0)
        for k in range(T_STEPS):
            kf.predict()
            np.testing.assert_allclose(pred.mu[w, k], kf.x[:2, 0], rtol=RTOL, atol=ATOL)
            np.testing.assert_allclose(pred.cov[w, k], kf.P[:2, :2], rtol=RTOL, atol=ATOL)
