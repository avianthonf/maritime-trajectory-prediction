"""Point forecasts from a pooled Gaussian mixture, and past-only gates (VES-6).

The deep ensemble is a set of members, each a K-component Gaussian mixture per window and
minute (ADR 0028). The ensemble is pooled into one mixture with M = n_members * K components,
each with weight ``w / n_members``. Four point forecasts are defined on that pooled mixture:

- ``mean``: the mean of the pooled mixture. This is the current ensemble forecast, so it is
  the reference that must reproduce the existing ensemble errors.
- ``top_mode``: the mean of the component with the largest pooled weight.
- ``hd_mode``: the highest-density mode. The pooled density is evaluated at each component
  mean, the best one is kept, and fixed-point mean-shift iterations refine it (capped).
- ``geo_median``: the spatial (geometric) median of the pooled mixture, by Weiszfeld on a
  fixed-seed sample set drawn from the pooled mixture. This is a sample approximation, not an
  exact median, so its error is the sampling error of the samples used.

Gates decide per window whether to forecast with constant velocity (CV) or with the point
forecast above. Every gate feature is computed from the history of a window only. The
future positions ``Y`` are never read by a gate feature. The learned gate is fitted on the
train split only and its threshold is chosen on the calibration split only.

All functions work on numpy arrays in float64. Torch tensors are accepted where a mixture is
passed in and are converted once.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np

from aistraj.eval.hybrid import past_course_change_deg, select_threshold

POINT_VARIANTS = ("mean", "top_mode", "hd_mode", "geo_median")
N_SAMPLES = 256  # samples per window and minute for the geometric median (fixed seed)
MODE_MAX_ITER = 30  # cap on the mean-shift refinement of hd_mode
MODE_TOL_M = 1e-2  # stop the mean-shift when no point moves by more than this (metres)
GEO_MAX_ITER = 100  # cap on Weiszfeld iterations
GEO_TOL_M = 5e-2  # stop Weiszfeld when no point moves by more than this (metres)
_MIN_DIST_M = 1e-6  # Weiszfeld distance floor, so a point on a sample does not divide by zero
_SPEED_FLOOR_KN = 1.0  # reference speed floor in the relative speed change
COURSE_LAGS = (2, 5, 10, 20, 29)  # history lags, in steps, for the learned gate's course features


class Pooled(NamedTuple):
    """A pooled mixture in numpy: weights sum to one over the last axis.

    Shapes, with L the leading (window, minute) axes: ``weights`` (L, M), ``mu`` (L, M, 2) in
    metres, ``sigma`` (L, M, 2) in metres, ``rho`` (L, M).
    """

    weights: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    rho: np.ndarray


def _np(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def pool_members(members: Sequence[Any]) -> Pooled:
    """Pool mixtures of equal weight. Each member has ``logits``, ``mu``, ``sigma`` and ``rho``.

    A member is a ``Mixture`` (numpy or torch) or any object with those four fields. Member m
    contributes its K components with weight ``softmax(logits) / n_members``. The mean of the
    pooled mixture is then the mean of the member means, which is the moment-matched ensemble
    mean of ``aistraj.eval.run.combine_ensemble``.
    """
    if len(members) < 1:
        raise ValueError("pool_members needs at least one member")
    n = len(members)
    weights = [_softmax(_np(m.logits)) / n for m in members]
    mus = [_np(m.mu) for m in members]
    sigmas = [_np(m.sigma) for m in members]
    rhos = [_np(m.rho) for m in members]
    for w, mu, s, r in zip(weights, mus, sigmas, rhos, strict=True):
        if mu.shape[:-2] != w.shape[:-1] or s.shape != mu.shape or r.shape != w.shape:
            raise ValueError("member mixtures must share their leading shape and component count")
    return Pooled(
        weights=np.concatenate(weights, axis=-1),
        mu=np.concatenate(mus, axis=-2),
        sigma=np.concatenate(sigmas, axis=-2),
        rho=np.concatenate(rhos, axis=-1),
    )


def mean_point(p: Pooled) -> np.ndarray:
    """Mean of the pooled mixture, sum_m w_m mu_m, shape (L, 2)."""
    return (p.weights[..., None] * p.mu).sum(axis=-2)


def top_mode_point(p: Pooled) -> np.ndarray:
    """Mean of the single component with the largest pooled weight, shape (L, 2)."""
    idx = p.weights.argmax(axis=-1)
    return np.take_along_axis(p.mu, idx[..., None, None], axis=-2).squeeze(-2)


def _log_components(p: Pooled, x: np.ndarray) -> np.ndarray:
    """log(w_m N_m(x)) for candidate points ``x`` of shape (L, C, 2), returned as (L, C, M)."""
    dx = x[..., :, None, :] - p.mu[..., None, :, :]  # (L, C, M, 2)
    s0 = p.sigma[..., None, :, 0]
    s1 = p.sigma[..., None, :, 1]
    r = p.rho[..., None, :]
    z0 = dx[..., 0] / s0
    z1 = dx[..., 1] / s1
    q = (z0 * z0 - 2.0 * r * z0 * z1 + z1 * z1) / (1.0 - r * r)
    log_norm = -np.log(2.0 * np.pi * s0 * s1 * np.sqrt(1.0 - r * r))
    return np.log(np.maximum(p.weights[..., None, :], 1e-300)) + log_norm - 0.5 * q


def pooled_log_density(p: Pooled, x: np.ndarray) -> np.ndarray:
    """log of the pooled density at candidate points ``x`` (L, C, 2), returned as (L, C)."""
    comp = _log_components(p, np.asarray(x, dtype=np.float64))
    top = comp.max(axis=-1, keepdims=True)
    return (top + np.log(np.exp(comp - top).sum(axis=-1, keepdims=True)))[..., 0]


def hd_mode_point(
    p: Pooled, max_iter: int = MODE_MAX_ITER, tol: float = MODE_TOL_M
) -> tuple[np.ndarray, int, float]:
    """Highest-density mode of the pooled mixture, shape (L, 2), the iterations used, and the
    share of windows whose last step still moved by more than ``tol`` (not converged).

    Start: the component mean with the largest pooled density. Then the mean-shift fixed point
    of a Gaussian mixture, x <- (sum_m a_m P_m)^-1 sum_m a_m P_m mu_m, with a_m the posterior
    component weight at x and P_m the precision of component m. It is capped at ``max_iter``
    and stops early when no point moves by more than ``tol`` metres.
    """
    if max_iter < 0:
        raise ValueError("max_iter must be non-negative")
    dens = pooled_log_density(p, p.mu)  # (L, M): density at each component mean
    best = dens.argmax(axis=-1)
    x = np.take_along_axis(p.mu, best[..., None, None], axis=-2).squeeze(-2)

    s0, s1, r = p.sigma[..., 0], p.sigma[..., 1], p.rho
    c00, c11, c01 = s0 * s0, s1 * s1, r * s0 * s1
    det = c00 * c11 - c01 * c01
    p00, p11, p01 = c11 / det, c00 / det, -c01 / det  # precision entries, per component

    it = 0
    moved = np.zeros(x.shape[:-1], dtype=bool)
    for it in range(1, max_iter + 1):  # noqa: B007
        comp = _log_components(p, x[..., None, :])[..., 0, :]  # (L, M)
        a = _softmax(comp)
        a00 = (a * p00).sum(-1)
        a01 = (a * p01).sum(-1)
        a11 = (a * p11).sum(-1)
        b0 = (a * (p00 * p.mu[..., 0] + p01 * p.mu[..., 1])).sum(-1)
        b1 = (a * (p01 * p.mu[..., 0] + p11 * p.mu[..., 1])).sum(-1)
        d = a00 * a11 - a01 * a01
        new = np.stack([(a11 * b0 - a01 * b1) / d, (a00 * b1 - a01 * b0) / d], axis=-1)
        moved = np.abs(new - x).max(axis=-1) >= tol
        x = new
        if not moved.any():
            break
    return x, it, float(moved.mean())


def geo_median_point(
    samples: np.ndarray, max_iter: int = GEO_MAX_ITER, tol: float = GEO_TOL_M
) -> tuple[np.ndarray, int, float]:
    """Spatial median of a sample set (S, ..., 2) by Weiszfeld. Returns the median (..., 2), the
    iterations used and the share of points whose last step still moved by more than ``tol``.

    The start is the sample mean. Each step averages the samples with weights 1/distance. A
    point that lands on a sample uses a distance floor, so the step stays finite.
    """
    s = np.asarray(samples)
    if s.dtype not in (np.float32, np.float64):
        s = s.astype(np.float64)
    if s.ndim < 3 or s.shape[-1] != 2 or s.shape[0] < 1:
        raise ValueError("samples must have shape (S, ..., 2) with S >= 1")
    x = s.mean(axis=0)
    it = 0
    moved = np.zeros(x.shape[:-1], dtype=bool)
    for it in range(1, max_iter + 1):  # noqa: B007
        dist = np.sqrt(((s - x) ** 2).sum(axis=-1))
        w = 1.0 / np.maximum(dist, _MIN_DIST_M)
        new = (w[..., None] * s).sum(axis=0) / w.sum(axis=0)[..., None]
        moved = np.abs(new - x).max(axis=-1) >= tol
        x = new
        if not moved.any():
            break
    return x, it, float(moved.mean())


def sample_pooled(p: Pooled, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n`` samples per (window, minute) from the pooled mixture, shape (n, L, 2) in metres.

    A component is drawn from the pooled weights by inverse CDF on a uniform draw, then a
    correlated bivariate Gaussian from that component. The generator is the caller's, so the
    draws are fixed by its seed.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    cdf = np.cumsum(p.weights, axis=-1)
    u = rng.random((n,) + cdf.shape[:-1])
    idx = (u[..., None] > cdf[None]).sum(axis=-1)
    idx = np.minimum(idx, cdf.shape[-1] - 1)
    lead = (n,) + cdf.shape[:-1]
    mu = np.take_along_axis(
        np.broadcast_to(p.mu, lead + (p.mu.shape[-2], 2)),
        np.broadcast_to(idx[..., None, None], lead + (1, 2)),
        axis=-2,
    ).squeeze(-2)
    sig = np.take_along_axis(
        np.broadcast_to(p.sigma, lead + (p.sigma.shape[-2], 2)),
        np.broadcast_to(idx[..., None, None], lead + (1, 2)),
        axis=-2,
    ).squeeze(-2)
    rho = np.take_along_axis(np.broadcast_to(p.rho, lead + (p.rho.shape[-1],)), idx[..., None], -1)
    rho = rho.squeeze(-1)
    z = rng.standard_normal(lead + (2,))
    x0 = mu[..., 0] + sig[..., 0] * z[..., 0]
    x1 = mu[..., 1] + sig[..., 1] * (rho * z[..., 0] + np.sqrt(1.0 - rho * rho) * z[..., 1])
    return np.stack([x0, x1], axis=-1)


# ---------------------------------------------------------------------------
# Past-only gate features
# ---------------------------------------------------------------------------


def past_speed_change(sog_hist: np.ndarray, lag: int = 10) -> np.ndarray:
    """Relative SOG change over the last ``lag`` history steps, shape (N,).

    ``sog_hist`` is (N, H) in knots, oldest first, anchor last. The change is
    |sog_now - sog_{now - lag}| divided by the earlier speed (floored at 1 kn). It reads the
    history only.
    """
    sog = np.asarray(sog_hist, dtype=np.float64)
    if sog.ndim != 2 or sog.shape[1] < lag + 1:
        raise ValueError(f"sog_hist must be (N, H) with H >= {lag + 1}")
    ref = sog[:, -1 - lag]
    return np.abs(sog[:, -1] - ref) / np.maximum(ref, _SPEED_FLOOR_KN)


def past_features(
    x_seq: np.ndarray, x_static: np.ndarray, hist_lat: np.ndarray, hist_lon: np.ndarray
) -> np.ndarray:
    """Past-only features for the learned gate, shape (N, F). The future is never read.

    Course changes over the lags in ``COURSE_LAGS`` (degrees over 90), the mean, standard
    deviation and last value of the history SOG (knots), the relative SOG change over the last
    10 steps, and the static vessel features. ``x_seq`` columns are the windows' history
    features with SOG at column 2 in units of 10 knots (aistraj.data.windows).
    """
    xs = np.asarray(x_seq, dtype=np.float64)
    sog = xs[:, :, 2] * 10.0
    cols = [past_course_change_deg(hist_lat, hist_lon, k=k) / 90.0 for k in COURSE_LAGS]
    cols += [sog.mean(axis=1), sog.std(axis=1), sog[:, -1], past_speed_change(sog)]
    feats = np.column_stack(cols + [np.asarray(x_static, dtype=np.float64)])
    if not np.isfinite(feats).all():
        raise ValueError("past features are not finite: check the history for NaN")
    return feats


class LogisticGate:
    """L2-regularised logistic regression for P(future straight | past), fitted by Newton steps.

    Features are standardised with the fitted mean and standard deviation. The fit is numpy
    only, because scikit-learn is not in the lock file. Fitting uses only the arrays given.
    """

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.coef: np.ndarray | None = None
        self.n_iter = 0

    def fit(
        self, x: np.ndarray, y: np.ndarray, l2: float = 1e-3, max_iter: int = 50, tol: float = 1e-6
    ) -> LogisticGate:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.ndim != 2 or y.shape != (x.shape[0],):
            raise ValueError("x must be (N, F) and y (N,)")
        self.mean = x.mean(axis=0)
        self.scale = np.maximum(x.std(axis=0), 1e-12)
        z = self._design(x)
        w = np.zeros(z.shape[1])
        penalty = np.full(z.shape[1], l2)
        penalty[0] = 0.0  # no penalty on the intercept
        n = float(len(y))
        for it in range(1, max_iter + 1):
            p = 1.0 / (1.0 + np.exp(-np.clip(z @ w, -30.0, 30.0)))
            grad = z.T @ (p - y) / n + penalty * w
            hess = (z * (p * (1.0 - p))[:, None]).T @ z / n + np.diag(penalty)
            step = np.linalg.solve(hess, grad)
            w = w - step
            self.n_iter = it
            if np.abs(step).max() < tol:
                break
        self.coef = w
        return self

    def _design(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mean) / self.scale
        return np.column_stack([np.ones(len(z)), z])

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.coef is None:
            raise RuntimeError("the gate is not fitted")
        return 1.0 / (
            1.0 + np.exp(-np.clip(self._design(np.asarray(x, float)) @ self.coef, -30, 30))
        )


# ---------------------------------------------------------------------------
# Gates and the selection rule
# ---------------------------------------------------------------------------


def route_to_cv(mask: np.ndarray, cv: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Per-window routing: CV where ``mask`` is True, the point forecast elsewhere.

    ``cv`` and ``point`` are (N, T, 2). ``mask`` is (N,). All T steps of a window come from the
    same source.
    """
    m = np.asarray(mask, dtype=bool)
    if np.shape(cv) != np.shape(point) or m.shape != (np.shape(cv)[0],):
        raise ValueError("cv and point must match (N, T, 2) and mask must be (N,)")
    return np.where(m[:, None, None], cv, point)


def select_candidate(
    rows: Sequence[dict[str, float]], ensemble_mean_ade: float, tol: float = 0.01
) -> int | None:
    """Index of the chosen candidate, or None when no candidate qualifies (ADR 0035 rule).

    Each row has ``mean_ade`` and ``median_ade`` on the calibration split. A candidate
    qualifies when its mean ADE is at most ``(1 + tol)`` times the current ensemble's mean ADE
    on the same split. Among those the one with the smallest median ADE is chosen; a tie goes
    to the earlier row. It is ``select_threshold`` applied to row indices, so the rule is the
    same one that picked the gate threshold in ADR 0035. Nothing here reads the test split.
    """
    indexed = [{"threshold": float(i), **dict(r)} for i, r in enumerate(rows)]
    chosen = select_threshold(indexed, ensemble_mean_ade, tol=tol)
    return None if chosen is None else int(chosen["threshold"])
