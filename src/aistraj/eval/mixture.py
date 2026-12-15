"""Pooled mixture-density regions (VES-7 round 2, candidate M5).

The mixture heads (ADR 0028) give K Gaussians per window and minute. Moment matching, used by
the Gaussian regions, throws the mixture shape away. Here the members of several seeds are
pooled into one equal-weight mixture and the highest-density region is used:

    R(tau) = {y : p_mix(y) >= tau},  score s = -log p_mix(Y).

The threshold per step is the split conformal rank on the scores (``fit_conformal``). The
region area is not closed-form, so it is estimated by Monte Carlo from samples of the mixture:

    area(R) = E_{y ~ p}[ 1{p(y) >= tau} / p(y) ].

All arrays are float64. Shapes: windows N, scored steps S, pooled components C.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.special import logsumexp

M2_PER_KM2 = 1e6
LOG_2PI = float(np.log(2.0 * np.pi))


def cov_from_params(sigma, rho) -> np.ndarray:
    """Covariance (..., 2, 2) from standard deviations (..., 2) and correlation (...)."""
    sx = sigma[..., 0]
    sy = sigma[..., 1]
    cxy = rho * sx * sy
    row0 = np.stack([sx * sx, cxy], axis=-1)
    row1 = np.stack([cxy, sy * sy], axis=-1)
    return np.stack([row0, row1], axis=-2)


def pool_members(members: Sequence[tuple]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal-weight pool of member mixtures into one mixture of ``n * K`` components.

    Each member is ``(logits, mu, sigma, rho)`` with shapes (N, S, K), (N, S, K, 2),
    (N, S, K, 2) and (N, S, K). Each member gets weight 1 / n. Returns ``(w, mu, cov)`` with
    shapes (N, S, C), (N, S, C, 2) and (N, S, C, 2, 2), where C = n K and each row of ``w``
    sums to 1.
    """
    if not members:
        raise ValueError("need at least one member mixture")
    n = len(members)
    ws, mus, covs = [], [], []
    for logits, mu, sigma, rho in members:
        logits = np.asarray(logits, dtype=np.float64)
        shifted = logits - logits.max(axis=-1, keepdims=True)
        p = np.exp(shifted)
        p /= p.sum(axis=-1, keepdims=True)
        ws.append(p / n)
        mus.append(np.asarray(mu, dtype=np.float64))
        covs.append(cov_from_params(np.asarray(sigma, np.float64), np.asarray(rho, np.float64)))
    return np.concatenate(ws, axis=-1), np.concatenate(mus, axis=-2), np.concatenate(covs, axis=-3)


def mixture_logpdf(w, mu, cov, y) -> np.ndarray:
    """log p_mix(y) for y of shape (N, S, M, 2). Returns (N, S, M).

    The caller should chunk over N when M is large, since the work array is (N, S, M, C).
    """
    w = np.asarray(w, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    inv = np.linalg.inv(cov)  # (N, S, C, 2, 2)
    _, logdet = np.linalg.slogdet(cov)  # (N, S, C)
    d = y[:, :, :, None, :] - mu[:, :, None, :, :]  # (N, S, M, C, 2)
    q = np.einsum("nsmci,nscij,nsmcj->nsmc", d, inv, d, optimize=True)
    log_comp = -LOG_2PI - 0.5 * logdet[:, :, None, :] - 0.5 * q
    with np.errstate(divide="ignore"):
        log_w = np.log(w)
    return logsumexp(log_w[:, :, None, :] + log_comp, axis=-1)


def sample_mixture(w, mu, cov, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """``n_samples`` draws from each (window, step) mixture: shape (N, S, n_samples, 2)."""
    w = np.asarray(w, dtype=np.float64)
    n, s, c = w.shape
    cdf = np.cumsum(w, axis=-1)
    cdf[..., -1] = 1.0
    u = rng.random((n, s, n_samples))
    idx = np.minimum((u[..., None] > cdf[:, :, None, :]).sum(axis=-1), c - 1)
    chol = np.linalg.cholesky(np.asarray(cov, dtype=np.float64))  # (N, S, C, 2, 2)
    ni = np.arange(n)[:, None, None]
    si = np.arange(s)[None, :, None]
    mu_s = np.asarray(mu, dtype=np.float64)[ni, si, idx]  # (N, S, n, 2)
    chol_s = chol[ni, si, idx]  # (N, S, n, 2, 2)
    z = rng.standard_normal((n, s, n_samples, 2))
    return mu_s + np.einsum("nsrij,nsrj->nsri", chol_s, z)


def mc_area_km2(logp_samples, log_tau) -> np.ndarray:
    """Monte Carlo area of {p >= tau} in km^2, from samples drawn from p.

    ``logp_samples`` (N, S, n) holds log p_mix at samples y ~ p. ``log_tau`` (N, S) is the log
    density threshold. The estimator is the mean of 1{p(y) >= tau} / p(y), which is unbiased
    for the region's area in m^2.
    """
    logp = np.asarray(logp_samples, dtype=np.float64)
    inside = logp >= np.asarray(log_tau, dtype=np.float64)[..., None]
    contrib = np.where(inside, np.exp(-logp), 0.0)
    return contrib.mean(axis=-1) / M2_PER_KM2
