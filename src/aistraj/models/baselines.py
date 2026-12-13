"""Baseline forecasters in the heading frame of ``aistraj.data.windows``.

Every forecaster takes the window history ``X_seq`` (N, H, 6) and returns a
``Prediction`` whose ``mu`` is (N, T, 2) in metres, one row per future minute
(step k is the position at +(k+1) minutes), in the heading frame: +x along the anchor
course, +y to port. Point forecasters return ``cov=None``.

Kinematics in the heading frame. A vessel with speed v (m/s) whose course relative to the
anchor course is delta (radians, clockwise positive) moves with velocity
(vx, vy) = v (cos delta, -sin delta). A starboard (clockwise) turn bends the track to -y.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KN_TO_MS = 0.514444
STEP_S = 60.0  # seconds between consecutive windows steps
SMALL_TURN_DEG_MIN = 1e-3


@dataclass
class Prediction:
    """Forecast in the heading frame. ``mu`` is (N, T, 2); ``cov`` is (N, T, 2, 2) or None."""

    mu: np.ndarray
    cov: np.ndarray | None = None


def _horizon_seconds(T: int) -> np.ndarray:
    return np.arange(1, T + 1, dtype=np.float64) * STEP_S


def _relative_course_deg(X_seq: np.ndarray) -> np.ndarray:
    """Course relative to the anchor course, degrees clockwise, shape (N, H)."""
    return np.degrees(np.arctan2(X_seq[..., 3], X_seq[..., 4]))


def _time_from_anchor(X_seq: np.ndarray) -> np.ndarray:
    """Minutes from the anchor (negative in the past), shape (N, H); the last column is 0.

    The feature is minutes-before-anchor / 30, so it is non-negative. Negate it here.
    """
    return -X_seq[..., 5] * 30.0


def stay_still(X_seq: np.ndarray, T: int = 30) -> Prediction:
    """Predict that the vessel stays at the anchor: all offsets are zero."""
    n = np.asarray(X_seq).shape[0]
    return Prediction(mu=np.zeros((n, T, 2), dtype=np.float64))


def constant_velocity(X_seq: np.ndarray, sog0: np.ndarray, T: int = 30) -> Prediction:
    """Straight line at the anchor speed along the anchor course.

    ``mu[:, k] = (sog0 * 0.514444 * 60 * (k + 1), 0)``. This matches the ``Y_cv`` field
    that ``make_windows`` stores.
    """
    speed = np.asarray(sog0, dtype=np.float64) * KN_TO_MS  # (N,)
    t = _horizon_seconds(T)  # (T,)
    mu = np.zeros((speed.shape[0], T, 2), dtype=np.float64)
    mu[..., 0] = speed[:, None] * t[None, :]
    return Prediction(mu=mu)


def estimate_turn_rate(
    X_seq: np.ndarray, window_min: int = 5, max_rate_deg_min: float = 10.0
) -> np.ndarray:
    """Turn rate in degrees per minute (clockwise positive), shape (N,).

    The relative course of the history is unwrapped in time. The turn rate is the
    least-squares slope of that course against time over the last ``window_min + 1``
    history points (so ``window_min`` minutes of motion). The slope is clipped to
    +/- ``max_rate_deg_min``.
    """
    if window_min < 1:
        raise ValueError("window_min must be at least 1 minute")
    X = np.asarray(X_seq, dtype=np.float64)
    delta = np.unwrap(np.radians(_relative_course_deg(X)), axis=1)
    m = window_min + 1
    t = _time_from_anchor(X)[:, -m:]  # (N, m)
    d = np.degrees(delta)[:, -m:]  # (N, m)
    t_c = t - t.mean(axis=1, keepdims=True)
    slope = np.sum(t_c * (d - d.mean(axis=1, keepdims=True)), axis=1) / np.sum(t_c**2, axis=1)
    return np.clip(slope, -max_rate_deg_min, max_rate_deg_min)


def constant_turn_rate(
    X_seq: np.ndarray,
    sog0: np.ndarray,
    T: int = 30,
    window_min: int = 5,
    max_rate_deg_min: float = 10.0,
) -> Prediction:
    """Constant turn rate and velocity (CTRV) in the heading frame.

    The turn rate w (rad/s) comes from ``estimate_turn_rate``. The heading relative to the
    anchor course at time t (s) is delta(t) = w t, with speed v = sog0 * 0.514444 m/s
    fixed. Integrating (vx, vy) = v (cos delta, -sin delta) from the anchor gives the closed
    form arc, for w != 0:

        x(t) = (v / w) sin(w t)
        y(t) = (v / w) (cos(w t) - 1) = -(2 v / w) sin^2(w t / 2)

    When |w| is below 1e-3 deg/min the arc is replaced by the straight line of
    ``constant_velocity`` (y = 0), which is the limit as w -> 0 to this accuracy.
    Positive w (starboard turn) gives y < 0. Negative w (port turn) gives y > 0.
    """
    X = np.asarray(X_seq, dtype=np.float64)
    rate_deg_min = estimate_turn_rate(X, window_min, max_rate_deg_min)  # (N,)
    omega = np.radians(rate_deg_min) / 60.0  # rad/s
    v = np.asarray(sog0, dtype=np.float64) * KN_TO_MS  # m/s, (N,)
    t = _horizon_seconds(T)  # (T,)

    small = np.abs(rate_deg_min) < SMALL_TURN_DEG_MIN
    safe_omega = np.where(small, 1.0, omega)  # avoid dividing by zero in the masked branch
    wt = safe_omega[:, None] * t[None, :]
    radius = (v / safe_omega)[:, None]
    x_arc = radius * np.sin(wt)
    y_arc = -2.0 * radius * np.sin(wt / 2.0) ** 2  # (v/w)(cos wt - 1), written stably
    x_line = v[:, None] * t[None, :]

    mu = np.zeros((X.shape[0], T, 2), dtype=np.float64)
    mu[..., 0] = np.where(small[:, None], x_line, x_arc)
    mu[..., 1] = np.where(small[:, None], 0.0, y_arc)
    return Prediction(mu=mu)


def gaussian_nll(mu: np.ndarray, cov: np.ndarray, y: np.ndarray) -> float:
    """Mean negative log-likelihood of ``y`` under bivariate Gaussians N(mu, cov).

    ``mu`` and ``y`` are (..., 2) and ``cov`` is (..., 2, 2). The result is the mean over
    every leading index. The log-density uses a Cholesky factor cov = L L^T, so
    -log N = 0.5 (|L^-1 (y - mu)|^2 + 2 sum log diag(L) + 2 log 2 pi). Raises
    ``numpy.linalg.LinAlgError`` if a covariance is not positive definite.
    """
    mu = np.asarray(mu, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    chol = np.linalg.cholesky(cov)
    z = np.linalg.solve(chol, (y - mu)[..., None])[..., 0]
    quad = np.sum(z * z, axis=-1)
    logdet = 2.0 * np.sum(np.log(np.diagonal(chol, axis1=-2, axis2=-1)), axis=-1)
    nll = 0.5 * (quad + logdet + 2.0 * np.log(2.0 * np.pi))
    return float(np.mean(nll))
