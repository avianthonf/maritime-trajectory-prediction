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

import torch
import torch.nn.functional as F
from torch import Tensor

RESID_SCALE_M = 100.0
RHO_BOUND = 0.99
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
