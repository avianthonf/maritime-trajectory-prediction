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


class KalmanCV:
    """Constant-velocity Kalman filter in the heading frame, vectorised over windows.

    State ``[x, y, vx, vy]`` in metres and m/s, one filter per window. Dynamics are
    constant velocity over ``dt`` = 60 s. The process noise is the white-noise-acceleration
    model with spectral density ``q`` (m^2/s^3), so per axis
    Q = q [[dt^3/3, dt^2/2], [dt^2/2, dt]] acting on (position, velocity). Measurements
    are the positions with isotropic noise variance ``r`` (m^2).

    Initialisation uses the oldest history point: its position, and its velocity from the
    SOG and relative COG. The covariance is large (``init_pos_var``, ``init_vel_var``).
    The filter then runs predict-update over the remaining history points, and forecasts
    by predicting forward without updates.

    ``fit`` grid-searches ``q`` and ``r`` for the highest mean Gaussian likelihood of the
    training targets over every forecast step (ADR 0009).
    """

    def __init__(
        self,
        q: float = 1e-2,
        r: float = 100.0,
        dt: float = STEP_S,
        init_pos_var: float = 1e6,
        init_vel_var: float = 100.0,
    ) -> None:
        if q <= 0 or r <= 0:
            raise ValueError("q and r must be positive")
        self.q = float(q)
        self.r = float(r)
        self.dt = float(dt)
        self.init_pos_var = float(init_pos_var)
        self.init_vel_var = float(init_vel_var)
        self.nll_: float | None = None
        self.grid_results_: list[tuple[float, float, float]] = []

    # Model matrices (4 states). Index order is [x, y, vx, vy].
    def _transition(self) -> np.ndarray:
        dt = self.dt
        return np.array(
            [[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        )

    def _process_noise(self) -> np.ndarray:
        dt = self.dt
        block = self.q * np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]])
        Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = block  # x with vx
        Q[np.ix_([1, 3], [1, 3])] = block  # y with vy
        return Q

    def _initial_state(self, X_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        first = X_seq[:, 0, :]
        speed = first[:, 2] * 10.0 * KN_TO_MS
        delta = np.arctan2(first[:, 3], first[:, 4])
        n = X_seq.shape[0]
        x = np.empty((n, 4))
        x[:, 0] = first[:, 0] * 1000.0
        x[:, 1] = first[:, 1] * 1000.0
        x[:, 2] = speed * np.cos(delta)
        x[:, 3] = -speed * np.sin(delta)
        P = np.zeros((n, 4, 4))
        P[:, [0, 1], [0, 1]] = self.init_pos_var
        P[:, [2, 3], [2, 3]] = self.init_vel_var
        return x, P

    def predict(self, X_seq: np.ndarray, T: int = 30) -> Prediction:
        """Filter the history of each window, then forecast ``T`` minutes ahead."""
        X = np.asarray(X_seq, dtype=np.float64)
        F = self._transition()
        Q = self._process_noise()
        R = self.r * np.eye(2)
        x, P = self._initial_state(X)

        def predict_step(x: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            x = x @ F.T
            P = F @ P @ F.T + Q
            return x, P

        for i in range(1, X.shape[1]):
            x, P = predict_step(x, P)
            z = X[:, i, 0:2] * 1000.0
            S = P[:, :2, :2] + R  # (N, 2, 2) innovation covariance
            K = P[:, :, :2] @ np.linalg.inv(S)  # (N, 4, 2) Kalman gain
            x = x + (K @ (z - x[:, :2])[..., None])[..., 0]
            P = P - K @ P[:, :2, :]
            P = 0.5 * (P + np.swapaxes(P, -1, -2))

        n = X.shape[0]
        mu = np.empty((n, T, 2))
        cov = np.empty((n, T, 2, 2))
        for k in range(T):
            x, P = predict_step(x, P)
            mu[:, k] = x[:, :2]
            cov[:, k] = P[:, :2, :2]
        return Prediction(mu=mu, cov=cov)

    def fit(
        self, X_seq: np.ndarray, Y: np.ndarray, q_grid: np.ndarray, r_grid: np.ndarray
    ) -> KalmanCV:
        """Set ``q`` and ``r`` to the grid point with the lowest mean NLL on ``Y``."""
        Y = np.asarray(Y, dtype=np.float64)
        T = Y.shape[1]
        results: list[tuple[float, float, float]] = []
        for q in np.asarray(q_grid, dtype=np.float64):
            for r in np.asarray(r_grid, dtype=np.float64):
                model = KalmanCV(
                    q=q,
                    r=r,
                    dt=self.dt,
                    init_pos_var=self.init_pos_var,
                    init_vel_var=self.init_vel_var,
                )
                pred = model.predict(X_seq, T=T)
                results.append((float(q), float(r), gaussian_nll(pred.mu, pred.cov, Y)))
        q_best, r_best, nll_best = min(results, key=lambda item: item[2])
        self.q, self.r, self.nll_ = q_best, r_best, nll_best
        self.grid_results_ = results
        return self

    def to_dict(self) -> dict[str, float | str]:
        return {
            "model": "kalman_cv",
            "q": self.q,
            "r": self.r,
            "dt_s": self.dt,
            "init_pos_var": self.init_pos_var,
            "init_vel_var": self.init_vel_var,
            "nll": self.nll_ if self.nll_ is not None else float("nan"),
        }

    @classmethod
    def from_dict(cls, params: dict[str, float | str]) -> KalmanCV:
        return cls(
            q=float(params["q"]),
            r=float(params["r"]),
            dt=float(params.get("dt_s", STEP_S)),
            init_pos_var=float(params.get("init_pos_var", 1e6)),
            init_vel_var=float(params.get("init_vel_var", 100.0)),
        )
