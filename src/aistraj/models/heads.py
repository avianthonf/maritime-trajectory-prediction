"""Bivariate Gaussian head and losses for the deep trajectory models (ADR 0011).

A model returns a raw tensor of shape (B, T, 5) per window, one row per forecast minute:

* ``raw[..., 0:2]``: position residual over constant velocity, in units of 100 m
  (``RESID_SCALE_M``).
* ``raw[..., 2:4]``: pre-activations of the two standard deviations.
* ``raw[..., 4]``: pre-activation of the correlation.

``gaussian_from_raw`` turns that into a mean in metres, standard deviations with a floor
of ``sigma_floor_m``, and a correlation bounded by ``RHO_BOUND`` so the covariance stays
positive definite. All losses are computed in float32.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

RESID_SCALE_M = 100.0
RHO_BOUND = 0.99
GAUSSIAN_OUT_DIM = 5
HEADS = ("gaussian", "mdn")
MDN_COMPONENTS = 3
# Initial spread of the component means, in units of 100 m: component k starts at
# MDN_SPREAD * (k - (K - 1) / 2) from constant velocity. Those offsets sum to zero, so the
# untrained mixture mean is still constant velocity, while the components can separate.
MDN_SPREAD = 0.5
_LOG_2PI = math.log(2.0 * math.pi)


def gaussian_from_raw(
    raw: Tensor,
    y_cv: Tensor,
    sigma_floor_m: float = 1.0,
    sigma_scale_m: float = 100.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Map raw outputs to ``(mu, sigma, rho)``.

    ``mu`` is (B, T, 2) in metres: ``y_cv + RESID_SCALE_M * raw[..., 0:2]``.
    ``sigma`` is (B, T, 2): ``sigma_floor_m + sigma_scale_m * softplus(raw[..., 2:4])``.
    ``rho`` is (B, T): ``0.99 * tanh(raw[..., 4])``.

    A zero raw output gives ``mu = y_cv``, ``sigma = sigma_floor_m + sigma_scale_m * ln 2``
    and ``rho = 0``.
    """
    raw = raw.to(torch.float32)
    y_cv = torch.as_tensor(y_cv, dtype=torch.float32, device=raw.device)
    mu = y_cv + RESID_SCALE_M * raw[..., 0:2]
    sigma = sigma_floor_m + sigma_scale_m * F.softplus(raw[..., 2:4])
    rho = RHO_BOUND * torch.tanh(raw[..., 4])
    return mu, sigma, rho


def cov_from(sigma: Tensor, rho: Tensor) -> Tensor:
    """Covariance matrices (..., 2, 2) from standard deviations (..., 2) and rho (...)."""
    sx = sigma[..., 0]
    sy = sigma[..., 1]
    cxy = rho * sx * sy
    row0 = torch.stack([sx * sx, cxy], dim=-1)
    row1 = torch.stack([cxy, sy * sy], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def _log_det(sigma: Tensor, rho: Tensor) -> Tensor:
    """log det Sigma = 2 log sx + 2 log sy + log(1 - rho^2), shape (...)."""
    one_minus = 1.0 - rho * rho
    return 2.0 * (torch.log(sigma[..., 0]) + torch.log(sigma[..., 1])) + torch.log(one_minus)


def _nll_elements(mu: Tensor, sigma: Tensor, rho: Tensor, y: Tensor) -> Tensor:
    """Per-element bivariate Gaussian negative log-likelihood, shape (B, T)."""
    dx = (y[..., 0] - mu[..., 0]) / sigma[..., 0]
    dy = (y[..., 1] - mu[..., 1]) / sigma[..., 1]
    quad = (dx * dx - 2.0 * rho * dx * dy + dy * dy) / (1.0 - rho * rho)
    return 0.5 * (quad + _log_det(sigma, rho) + 2.0 * _LOG_2PI)


def nll_loss(mu: Tensor, sigma: Tensor, rho: Tensor, y: Tensor) -> Tensor:
    """Mean bivariate Gaussian NLL over all windows and horizons (metres)."""
    mu = mu.to(torch.float32)
    sigma = sigma.to(torch.float32)
    rho = rho.to(torch.float32)
    y = y.to(torch.float32)
    return _nll_elements(mu, sigma, rho, y).mean()


def beta_nll_loss(mu: Tensor, sigma: Tensor, rho: Tensor, y: Tensor, beta: float = 0.5) -> Tensor:
    """Beta-NLL (Seitzer et al. 2022) for the bivariate head.

    Each element's NLL is weighted by ``stop_gradient(det Sigma) ** (beta / 2)``. The
    one-dimensional paper weights by ``sigma ** (2 beta)``. In two dimensions the variance
    term is the determinant of the covariance, and for an isotropic Gaussian
    ``det = sigma ** 4``, so ``det ** (beta / 2) = sigma ** (2 beta)``. This reduces to the
    paper's weight in that case (our extension, ADR 0011). ``beta = 0`` gives the plain NLL.
    The weight is computed in log space and is not normalised.
    """
    mu = mu.to(torch.float32)
    sigma = sigma.to(torch.float32)
    rho = rho.to(torch.float32)
    y = y.to(torch.float32)
    nll = _nll_elements(mu, sigma, rho, y)
    weight = torch.exp(0.5 * beta * _log_det(sigma, rho).detach())
    return (weight * nll).mean()


def mse_loss(mu: Tensor, y: Tensor) -> Tensor:
    """Mean squared error of the mean in units of 100 m (``RESID_SCALE_M``)."""
    diff = (mu.to(torch.float32) - y.to(torch.float32)) / RESID_SCALE_M
    return diff.pow(2).mean()


def ade_loss(mu: Tensor, y: Tensor, eps: float = 1e-3) -> Tensor:
    """Mean Euclidean distance between mean and target in units of 100 m (ADR 0021).

    This is the quantity the average displacement error (ADE) reports, so minimising it
    targets the geometric median of the predictive distribution. That is robust to the
    heavy tail of the residual over constant velocity, where MSE and the Gaussian NLL fit
    the mean and drift towards rare turns and stops. ``eps`` keeps the gradient finite at a
    perfect prediction (the norm is not differentiable at zero).
    """
    diff = (mu.to(torch.float32) - y.to(torch.float32)) / RESID_SCALE_M
    return torch.sqrt(diff.pow(2).sum(dim=-1) + eps * eps).mean()


def huber_loss(mu: Tensor, y: Tensor, delta_m: float = 500.0) -> Tensor:
    """Per-coordinate Huber loss of the mean in units of 100 m (ADR 0021).

    Quadratic inside ``delta_m`` metres, linear outside, so a window with a km-scale
    residual pulls the mean with a bounded gradient. Scaled by 100 m like ``mse_loss``.
    """
    diff = (mu.to(torch.float32) - y.to(torch.float32)) / RESID_SCALE_M
    return F.huber_loss(diff, torch.zeros_like(diff), delta=delta_m / RESID_SCALE_M)


# ---------------------------------------------------------------------------------------
# Mixture density head (ADR 0028)
#
# With ``head: mdn`` a model returns raw of shape (B, T, 6K) per window, for K components.
# Per forecast minute the layout is ``[logits (K) | means (2K) | sigma pre (2K) | rho pre
# (K)]``, with the means and sigma pre-activations stored component-major, so component k
# owns ``means[2k:2k+2]`` and ``sigma_pre[2k:2k+2]``. Each component is the bivariate
# Gaussian of the single-head case, with the same residual-over-CV mean, sigma floor and rho
# bound. The mixture weights are the softmax of the logits.
# ---------------------------------------------------------------------------------------


class Mixture(NamedTuple):
    """Mixture parameters per window and minute: weights as logits, and K Gaussians."""

    logits: Tensor  # (..., K)
    mu: Tensor  # (..., K, 2) in metres
    sigma: Tensor  # (..., K, 2) in metres, floored
    rho: Tensor  # (..., K)


def mdn_out_dim(components: int) -> int:
    """Raw outputs per forecast minute for a K-component mixture."""
    if components < 1:
        raise ValueError(f"mdn components must be at least 1, got {components}")
    return 6 * components


def mdn_mean_rows(components: int) -> slice:
    """Output rows of the component means within one forecast minute."""
    return slice(components, 3 * components)


def mdn_untrained_rows(components: int) -> slice:
    """Output rows zeroed at initialisation: the logits and the means.

    Zero logits give uniform weights and zero means give the symmetric offsets of
    ``mdn_mean_bias``, so the untrained mixture mean is exactly constant velocity.
    """
    return slice(0, 3 * components)


def mdn_mean_bias(components: int) -> Tensor:
    """Initial bias of the 2K mean rows: the symmetric component offsets (see MDN_SPREAD)."""
    k = torch.arange(components, dtype=torch.float32)
    spread = MDN_SPREAD * (k - (components - 1) / 2.0)
    return spread.repeat_interleave(2)


def mdn_from_raw(
    raw: Tensor,
    y_cv: Tensor,
    components: int,
    sigma_floor_m: float = 1.0,
    sigma_scale_m: float = 100.0,
) -> Mixture:
    """Map mixture raw outputs (..., 6K) and ``y_cv`` (..., 2) to ``Mixture`` parameters."""
    k = components
    if raw.shape[-1] != mdn_out_dim(k):
        raise ValueError(f"mixture raw output must have {mdn_out_dim(k)} rows, got {raw.shape[-1]}")
    raw = raw.to(torch.float32)
    y_cv = torch.as_tensor(y_cv, dtype=torch.float32, device=raw.device)
    logits = raw[..., 0:k]
    means = raw[..., k : 3 * k].reshape(*raw.shape[:-1], k, 2)
    sig_pre = raw[..., 3 * k : 5 * k].reshape(*raw.shape[:-1], k, 2)
    rho_pre = raw[..., 5 * k : 6 * k]
    mu = y_cv.unsqueeze(-2) + RESID_SCALE_M * means
    sigma = sigma_floor_m + sigma_scale_m * F.softplus(sig_pre)
    rho = RHO_BOUND * torch.tanh(rho_pre)
    return Mixture(logits, mu, sigma, rho)


def mdn_mean_residual(raw: Tensor, components: int) -> Tensor:
    """Mixture mean of the residual over CV, in units of 100 m, shape (..., 2).

    The seq2seq decoder feeds this back as its previous step, in place of the single-head
    mean residual ``raw[..., 0:2]``.
    """
    k = components
    weights = torch.softmax(raw[..., 0:k].to(torch.float32), dim=-1)
    means = raw[..., k : 3 * k].to(torch.float32).reshape(*raw.shape[:-1], k, 2)
    return (weights.unsqueeze(-1) * means).sum(dim=-2)


def _component_nll(params: Mixture, y: Tensor) -> Tensor:
    """Per-component bivariate NLL of ``y`` (..., 2), shape (..., K)."""
    return _nll_elements(params.mu, params.sigma, params.rho, y.unsqueeze(-2))


def mixture_nll_elements(params: Mixture, y: Tensor) -> Tensor:
    """Per-minute mixture NLL, -log sum_k w_k N_k(y), shape (B, T)."""
    log_w = F.log_softmax(params.logits, dim=-1)
    return -torch.logsumexp(log_w - _component_nll(params, y), dim=-1)


def mixture_nll_loss(params: Mixture, y: Tensor) -> Tensor:
    """Mean mixture NLL over all windows and horizons (metres), the MDN training term."""
    y = y.to(torch.float32)
    return mixture_nll_elements(params, y).mean()


def mixture_weights(params: Mixture) -> Tensor:
    """Mixture weights, softmax of the logits, shape (..., K). They sum to one."""
    return torch.softmax(params.logits, dim=-1)


def mixture_mean(params: Mixture) -> Tensor:
    """Mean of the mixture, sum_k w_k mu_k, shape (..., 2). This is the MDN point forecast."""
    w = mixture_weights(params)
    return (w.unsqueeze(-1) * params.mu).sum(dim=-2)


def mixture_mode(params: Mixture) -> Tensor:
    """Mean of the most likely component (largest weight), shape (..., 2)."""
    idx = params.logits.argmax(dim=-1)
    index = idx[..., None, None].expand(*idx.shape, 1, 2)
    return params.mu.gather(-2, index).squeeze(-2)


def point_forecast(params: Mixture, kind: str = "mean") -> Tensor:
    """Point forecast of the mixture: ``mean`` (default) or ``mode``."""
    if kind == "mean":
        return mixture_mean(params)
    if kind == "mode":
        return mixture_mode(params)
    raise ValueError(f"point forecast must be 'mean' or 'mode', got {kind!r}")


def mixture_moments(params: Mixture) -> tuple[Tensor, Tensor]:
    """Moment-matched single Gaussian: ``(mu, cov)`` of shapes (..., 2) and (..., 2, 2).

    The mean is the mixture mean. The covariance is sum_k w_k (Sigma_k + d_k d_k^T) with
    d_k = mu_k - mean, so it includes the spread between components. Each Sigma_k is
    positive definite and the weights are positive, so the sum is positive definite. The
    result feeds the Mahalanobis conformal score unchanged.
    """
    w = mixture_weights(params)
    mean = mixture_mean(params)
    sigma_k = cov_from(params.sigma, params.rho)  # (..., K, 2, 2)
    d = params.mu - mean.unsqueeze(-2)  # (..., K, 2)
    outer = d.unsqueeze(-1) * d.unsqueeze(-2)
    cov = ((sigma_k + outer) * w[..., None, None]).sum(dim=-3)
    return mean, cov


def mixture_samples(params: Mixture, n: int, generator: torch.Generator | None = None) -> Tensor:
    """Draw ``n`` samples per window and minute: shape (n, B, T, 2) in metres.

    A component is drawn from the mixture weights, then a correlated bivariate Gaussian from
    that component. The samples are for a sample-based conformal score, and they are not
    used in training.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    w = mixture_weights(params)
    k = w.shape[-1]
    flat = w.reshape(-1, k)
    idx = torch.multinomial(flat, n, replacement=True, generator=generator)  # (N, n)
    pick = F.one_hot(idx.transpose(0, 1), k).to(torch.float32)  # (n, N, K)
    pick = pick.reshape(n, *w.shape[:-1], k)
    mu = (pick.unsqueeze(-1) * params.mu.unsqueeze(0)).sum(dim=-2)  # (n, ..., 2)
    sigma = (pick.unsqueeze(-1) * params.sigma.unsqueeze(0)).sum(dim=-2)
    rho = (pick * params.rho.unsqueeze(0)).sum(dim=-1)  # (n, ...)
    z = torch.randn((n, *mu.shape[1:]), generator=generator, dtype=torch.float32)
    z0, z1 = z[..., 0], z[..., 1]
    x0 = mu[..., 0] + sigma[..., 0] * z0
    x1 = mu[..., 1] + sigma[..., 1] * (rho * z0 + torch.sqrt(1.0 - rho * rho) * z1)
    return torch.stack([x0, x1], dim=-1)
