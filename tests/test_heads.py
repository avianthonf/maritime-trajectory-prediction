"""Tests for the bivariate Gaussian head and its losses (aistraj.models.heads)."""

import math

import numpy as np
import pytest
import torch
from scipy.stats import multivariate_normal

from aistraj.models import heads


def _random_case(seed: int, n: int = 4, t: int = 5):
    gen = np.random.default_rng(seed)
    raw = torch.tensor(gen.normal(size=(n, t, 5)), dtype=torch.float32)
    y_cv = torch.tensor(gen.normal(scale=500.0, size=(n, t, 2)), dtype=torch.float32)
    y = y_cv + torch.tensor(gen.normal(scale=80.0, size=(n, t, 2)), dtype=torch.float32)
    mu, sigma, rho = heads.gaussian_from_raw(raw, y_cv)
    return mu, sigma, rho, y


def test_zero_raw_gives_constant_velocity_mean_and_default_sigma() -> None:
    y_cv = torch.arange(2 * 30 * 2, dtype=torch.float32).reshape(2, 30, 2)
    mu, sigma, rho = heads.gaussian_from_raw(torch.zeros(2, 30, 5), y_cv)
    assert torch.allclose(mu, y_cv)
    expected_sigma = 1.0 + 100.0 * math.log(2.0)
    assert torch.allclose(sigma, torch.full((2, 30, 2), expected_sigma), atol=1e-4)
    assert torch.allclose(rho, torch.zeros(2, 30))


def test_sigma_floor_and_rho_bound_hold_for_extreme_raw() -> None:
    raw = torch.full((1, 3, 5), -1e4)
    raw[..., 4] = 1e4
    _, sigma, rho = heads.gaussian_from_raw(raw, torch.zeros(1, 3, 2))
    assert torch.all(sigma >= 1.0)
    assert torch.all(rho.abs() <= heads.RHO_BOUND + 1e-7)


def test_covariance_is_positive_definite() -> None:
    _, sigma, rho, _ = _random_case(0)
    cov = heads.cov_from(sigma, rho)
    assert cov.shape == (4, 5, 2, 2)
    eig = torch.linalg.eigvalsh(cov.double())
    assert torch.all(eig > 0)


def test_nll_matches_scipy_multivariate_normal() -> None:
    mu, sigma, rho, y = _random_case(1)
    got = heads.nll_loss(mu, sigma, rho, y).item()

    cov = heads.cov_from(sigma, rho).double().numpy()
    mu_np = mu.double().numpy()
    y_np = y.double().numpy()
    values = []
    for i in range(mu_np.shape[0]):
        for k in range(mu_np.shape[1]):
            logp = multivariate_normal(mean=mu_np[i, k], cov=cov[i, k]).logpdf(y_np[i, k])
            values.append(-logp)
    assert got == pytest.approx(float(np.mean(values)), rel=1e-4)


def test_beta_zero_equals_plain_nll() -> None:
    mu, sigma, rho, y = _random_case(2)
    nll = heads.nll_loss(mu, sigma, rho, y)
    beta0 = heads.beta_nll_loss(mu, sigma, rho, y, beta=0.0)
    assert torch.allclose(nll, beta0, rtol=1e-6)


def test_beta_nll_differs_from_nll_when_beta_positive() -> None:
    mu, sigma, rho, y = _random_case(3)
    assert heads.beta_nll_loss(mu, sigma, rho, y, beta=0.5).item() != pytest.approx(
        heads.nll_loss(mu, sigma, rho, y).item()
    )


def test_beta_nll_weight_is_stop_gradient() -> None:
    raw = torch.zeros(1, 2, 5, requires_grad=True)
    y_cv = torch.zeros(1, 2, 2)
    y = torch.tensor([[[30.0, -20.0], [10.0, 5.0]]])
    mu, sigma, rho = heads.gaussian_from_raw(raw, y_cv)
    loss = heads.beta_nll_loss(mu, sigma, rho, y, beta=0.5)
    loss.backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()


def test_mse_loss_is_in_units_of_100_m() -> None:
    mu = torch.zeros(1, 1, 2)
    y = torch.tensor([[[300.0, 400.0]]])
    # squared errors (3, 4) in units of 100 m -> (9 + 16) / 2 elements = 12.5
    assert heads.mse_loss(mu, y).item() == pytest.approx(12.5)


def test_nll_is_finite_at_extreme_inputs() -> None:
    raw = torch.full((2, 4, 5), 50.0, requires_grad=True)
    y = torch.full((2, 4, 2), 1e5)
    mu, sigma, rho = heads.gaussian_from_raw(raw, torch.zeros(2, 4, 2))
    loss = heads.nll_loss(mu, sigma, rho, y)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(raw.grad).all()


def test_ade_loss_is_mean_euclidean_distance_in_100m_units() -> None:
    mu = torch.zeros(1, 2, 2)
    y = torch.tensor([[[300.0, 400.0], [0.0, 0.0]]])
    assert heads.ade_loss(mu, y).item() == pytest.approx((5.0 + 0.0) / 2, abs=1e-3)


def test_ade_loss_gradient_is_finite_at_zero_error_and_bounded() -> None:
    mu = torch.zeros(3, 4, 2, requires_grad=True)
    heads.ade_loss(mu, torch.zeros(3, 4, 2)).backward()
    assert torch.isfinite(mu.grad).all()
    far = torch.zeros(3, 4, 2, requires_grad=True)
    heads.ade_loss(far, torch.full((3, 4, 2), 1e6)).backward()
    # The per-element gradient norm is at most 1 / (B*T), however far the target is.
    assert far.grad.reshape(-1, 2).norm(dim=-1).max().item() <= 1.0 / 12 + 1e-6


def test_huber_loss_matches_mse_inside_delta_and_is_linear_outside() -> None:
    delta_m = 500.0
    mu = torch.zeros(1, 1, 2)
    small = torch.tensor([[[100.0, 0.0]]])
    # Inside delta: 0.5 * d^2 per coordinate, d in 100 m units, averaged over 2 coordinates.
    assert heads.huber_loss(mu, small, delta_m).item() == pytest.approx(0.5 * 1.0 / 2)
    big = torch.tensor([[[10_000.0, 0.0]]])
    expected = 5.0 * (100.0 - 0.5 * 5.0) / 2  # delta * (|d| - delta / 2), averaged
    assert heads.huber_loss(mu, big, delta_m).item() == pytest.approx(expected)


def test_robust_losses_ignore_a_far_outlier_more_than_mse() -> None:
    y = torch.zeros(10, 1, 2)
    y[0, 0, 0] = 50_000.0  # one 50 km outlier
    grads = {}
    for name, fn in (("mse", heads.mse_loss), ("ade", heads.ade_loss), ("huber", heads.huber_loss)):
        mu = torch.zeros(10, 1, 2, requires_grad=True)
        fn(mu, y).backward()
        grads[name] = mu.grad[0].abs().max().item()
    assert grads["ade"] < grads["mse"] / 100
    assert grads["huber"] < grads["mse"] / 100
