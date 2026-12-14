"""Fast CPU tests for the mixture density head (ADR 0028): maths, shapes and the loss."""

from __future__ import annotations

import math

import pytest
import torch

from aistraj.models import heads
from aistraj.models.registry import build_model, count_parameters
from aistraj.models.seq2seq import RNNSeq2Seq
from aistraj.models.tcn import TCNForecaster
from aistraj.models.transformer import TransformerForecaster
from aistraj.train import loop as L

torch.set_num_threads(1)

B = 4
T = 30
K = 3
MDN_NAMES = ("gru_seq2seq", "lstm_seq2seq", "transformer", "tcn")


def _mdn_raw(batch: int = B, steps: int = T, k: int = K, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(batch, steps, heads.mdn_out_dim(k), generator=gen)


def _mixture(seed: int = 0, batch: int = B, k: int = K) -> heads.Mixture:
    gen = torch.Generator().manual_seed(seed + 1)
    y_cv = torch.randn(batch, T, 2, generator=gen) * 500.0
    return heads.mdn_from_raw(_mdn_raw(batch=batch, k=k, seed=seed), y_cv, k)


def _mdn_model(name: str, **kwargs):
    torch.manual_seed(0)
    if name == "gru_seq2seq":
        return RNNSeq2Seq(cell="gru", head="mdn", mdn_components=K, dropout=0.0, **kwargs)
    if name == "lstm_seq2seq":
        return RNNSeq2Seq(cell="lstm", head="mdn", mdn_components=K, dropout=0.0, **kwargs)
    if name == "transformer":
        return TransformerForecaster(head="mdn", mdn_components=K, dropout=0.0, **kwargs)
    return TCNForecaster(head="mdn", mdn_components=K, dropout=0.0, **kwargs)


def _inputs(batch: int = B, hist: int = 30, seed: int = 1):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(batch, hist, 6, generator=gen), torch.randn(batch, 10, generator=gen)


# --- head maths --------------------------------------------------------------------------


def test_out_dim_is_six_per_component() -> None:
    assert heads.mdn_out_dim(3) == 18
    with pytest.raises(ValueError):
        heads.mdn_out_dim(0)


def test_mixture_shapes() -> None:
    params = _mixture()
    assert params.logits.shape == (B, T, K)
    assert params.mu.shape == (B, T, K, 2)
    assert params.sigma.shape == (B, T, K, 2)
    assert params.rho.shape == (B, T, K)


def test_mixture_raw_width_must_match_components() -> None:
    with pytest.raises(ValueError, match="rows"):
        heads.mdn_from_raw(_mdn_raw(k=2), torch.zeros(B, T, 2), K)


def test_mixture_weights_sum_to_one() -> None:
    weights = heads.mixture_weights(_mixture())
    assert torch.allclose(weights.sum(dim=-1), torch.ones(B, T), atol=1e-6)
    assert bool((weights > 0).all())


def test_mixture_sigma_floor_and_rho_bound() -> None:
    params = _mixture()
    assert bool((params.sigma >= 1.0).all())
    assert bool((params.rho.abs() <= heads.RHO_BOUND).all())


def test_moment_matched_covariance_is_positive_definite() -> None:
    mu, cov = heads.mixture_moments(_mixture(seed=3))
    assert mu.shape == (B, T, 2)
    assert cov.shape == (B, T, 2, 2)
    assert torch.allclose(cov, cov.transpose(-1, -2), atol=1e-3)
    eig = torch.linalg.eigvalsh(cov.double())
    assert bool((eig > 0).all())


def test_moment_matched_mean_is_mixture_mean() -> None:
    params = _mixture(seed=4)
    mu, _ = heads.mixture_moments(params)
    assert torch.allclose(mu, heads.mixture_mean(params), atol=1e-4)


def test_moment_matched_covariance_matches_sampling() -> None:
    params = _mixture(seed=5, batch=1)
    mu, cov = heads.mixture_moments(params)
    gen = torch.Generator().manual_seed(0)
    samples = heads.mixture_samples(params, 60000, generator=gen)  # (n, 1, T, 2)
    centred = samples - mu
    empirical = (centred.unsqueeze(-1) * centred.unsqueeze(-2)).mean(dim=0)
    scale = cov.abs().amax(dim=(-1, -2), keepdim=True)
    assert bool(((empirical - cov).abs() / scale).amax() < 0.05)


def test_mixture_samples_have_expected_shape() -> None:
    samples = heads.mixture_samples(_mixture(), 5)
    assert samples.shape == (5, B, T, 2)


def test_point_forecasts_mean_and_mode() -> None:
    params = _mixture(seed=6)
    mean = heads.point_forecast(params, "mean")
    mode = heads.point_forecast(params, "mode")
    assert torch.allclose(mean, heads.mixture_mean(params))
    idx = params.logits.argmax(dim=-1)
    expected = torch.gather(params.mu, 2, idx[..., None, None].expand(B, T, 1, 2)).squeeze(2)
    assert torch.allclose(mode, expected)
    with pytest.raises(ValueError):
        heads.point_forecast(params, "median")


def _elem(mu, sigma, rho, y):
    dx = (y[..., 0] - mu[..., 0]) / sigma[..., 0]
    dy = (y[..., 1] - mu[..., 1]) / sigma[..., 1]
    quad = (dx * dx - 2 * rho * dx * dy + dy * dy) / (1 - rho * rho)
    logdet = 2 * (torch.log(sigma[..., 0]) + torch.log(sigma[..., 1])) + torch.log(1 - rho * rho)
    return 0.5 * (quad + logdet + 2 * math.log(2 * math.pi))


def test_single_component_mixture_nll_equals_gaussian_nll() -> None:
    gen = torch.Generator().manual_seed(7)
    y_cv = torch.randn(B, T, 2, generator=gen) * 300.0
    y = y_cv + torch.randn(B, T, 2, generator=gen) * 80.0
    raw = _mdn_raw(k=1, seed=7)
    params = heads.mdn_from_raw(raw, y_cv, 1)
    # With one component the mixture raw is [logit | mean | sigma pre | rho pre], which is
    # the single-Gaussian raw layout after the logit.
    mu, sigma, rho = heads.gaussian_from_raw(raw[..., 1:6], y_cv)
    mixture = heads.mixture_nll_loss(params, y)
    gaussian = heads.nll_loss(mu, sigma, rho, y)
    assert torch.allclose(mixture, gaussian, atol=1e-4)


def test_mixture_nll_matches_log_sum_exp_of_components() -> None:
    params = _mixture(seed=8)
    y = params.mu[..., 0, :] + 50.0
    got = heads.mixture_nll_elements(params, y)
    log_w = torch.log_softmax(params.logits, dim=-1)
    comps = []
    for k in range(K):
        mu = params.mu[..., k, :]
        sigma = params.sigma[..., k, :]
        rho = params.rho[..., k]
        comps.append(_elem(mu, sigma, rho, y))
    comp_nll = torch.stack(comps, dim=-1)
    expected = -torch.logsumexp(log_w - comp_nll, dim=-1)
    assert torch.allclose(got, expected, atol=1e-4)
    assert math.isfinite(float(got.mean()))


def test_mdn_mean_residual_is_weighted_component_mean() -> None:
    raw = _mdn_raw(batch=2, steps=1, seed=9)
    residual = heads.mdn_mean_residual(raw, K)
    weights = torch.softmax(raw[..., 0:K], dim=-1)
    means = raw[..., K : 3 * K].reshape(2, 1, K, 2)
    expected = (weights.unsqueeze(-1) * means).sum(dim=-2)
    assert torch.allclose(residual, expected, atol=1e-6)


# --- models ------------------------------------------------------------------------------


@pytest.mark.parametrize("name", MDN_NAMES)
@pytest.mark.parametrize("hist", [10, 30])
def test_mdn_model_output_shape(name: str, hist: int) -> None:
    model = _mdn_model(name)
    model.eval()
    x_seq, x_static = _inputs(hist=hist)
    raw = model(x_seq, x_static)
    assert raw.shape == (B, T, heads.mdn_out_dim(K))
    assert raw.dtype == torch.float32


@pytest.mark.parametrize("name", MDN_NAMES)
def test_mdn_untrained_mixture_is_constant_velocity(name: str) -> None:
    model = _mdn_model(name)
    model.eval()
    x_seq, x_static = _inputs()
    raw = model(x_seq, x_static)
    y_cv = torch.randn(B, T, 2) * 1000.0
    params = heads.mdn_from_raw(raw, y_cv, K)
    weights = heads.mixture_weights(params)
    assert torch.allclose(weights, torch.full_like(weights, 1.0 / K), atol=1e-6)
    assert torch.allclose(heads.mixture_mean(params), y_cv, atol=1e-3)
    # The components start apart, so the mixture can learn more than one mode.
    assert float((params.mu[..., 0, :] - params.mu[..., -1, :]).detach().abs().max()) > 50.0


@pytest.mark.parametrize("name", MDN_NAMES)
def test_mdn_model_default_budget(name: str) -> None:
    model = build_model(name, head="mdn", mdn_components=K)
    assert count_parameters(model) <= 500_000


def test_mdn_seq2seq_feeds_back_the_mixture_mean() -> None:
    # The decoder input depends on the mixture mean, so changing the mixture mean at the
    # first step changes later outputs when teacher forcing is off.
    model = _mdn_model("gru_seq2seq")
    model.eval()
    x_seq, x_static = _inputs()
    a = model(x_seq, x_static)
    model.head[-1].bias.data[heads.mdn_mean_rows(K)] += 0.5
    b = model(x_seq, x_static)
    assert not torch.allclose(a[:, 1:], b[:, 1:])


# --- loss and config ---------------------------------------------------------------------


def _cfg(**overrides) -> dict:
    base = {
        "data_dir": "d",
        "model": {"name": "tcn", "kwargs": {"head": "mdn", "mdn_components": K}},
        "loss": "huber",
    }
    base.update(overrides)
    return L.resolve_config(base)


def test_batch_loss_mdn_is_finite_and_trains_the_mean_rows() -> None:
    cfg = _cfg()
    model = _mdn_model("tcn")
    model.train()
    x_seq, x_static = _inputs()
    y_cv = torch.zeros(B, T, 2)
    y = torch.randn(B, T, 2) * 300.0
    raw = model(x_seq, x_static)
    loss = L.batch_loss(raw, y_cv, y, "huber", cfg)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    grad = model.head[-1].weight.grad
    assert grad is not None
    assert float(grad[:, heads.mdn_mean_rows(K)].abs().sum()) > 0.0


def test_batch_loss_mdn_huber_adds_mean_term_to_nll() -> None:
    cfg = _cfg(sigma_weight=1.0)
    raw = _mdn_raw(seed=11)
    y_cv = torch.zeros(B, T, 2)
    y = torch.randn(B, T, 2, generator=torch.Generator().manual_seed(2)) * 200.0
    params = L._mixture(raw, y_cv, cfg)
    nll = heads.mixture_nll_loss(params, y)
    mean_term = heads.huber_loss(heads.mixture_mean(params), y, cfg["huber_delta_m"])
    combined = L.batch_loss(raw, y_cv, y, "huber", cfg)
    assert torch.allclose(combined, nll + mean_term, atol=1e-5)
    assert torch.allclose(L.batch_loss(raw, y_cv, y, "nll", cfg), nll, atol=1e-6)


def test_mdn_rejects_losses_it_does_not_define() -> None:
    with pytest.raises(ValueError, match="not defined for the mdn head"):
        _cfg(loss="ade")


def test_mdn_rejects_mse_as_final_loss() -> None:
    with pytest.raises(ValueError, match="cannot be the final loss of the mdn head"):
        _cfg(loss="mse")


def test_mdn_allows_mse_only_as_warmup() -> None:
    cfg = _cfg(loss="huber", warmup_mse_epochs=2)
    assert [L.loss_kind_for_epoch(cfg, e) for e in range(3)] == ["mse", "mse", "huber"]


def test_mse_final_loss_is_still_allowed_without_mdn_head() -> None:
    cfg = L.resolve_config({"data_dir": "d", "model": {"name": "gru_seq2seq"}, "loss": "mse"})
    assert cfg["loss"] == "mse"


def test_mdn_point_needs_mdn_head() -> None:
    with pytest.raises(ValueError, match="mdn_point"):
        L.resolve_config({"data_dir": "d", "model": {"name": "gru_seq2seq"}, "mdn_point": "mode"})
    assert _cfg(mdn_point="mode")["mdn_point"] == "mode"


def test_head_must_be_known() -> None:
    with pytest.raises(ValueError, match="head"):
        RNNSeq2Seq(head="flow")
    with pytest.raises(ValueError, match="head"):
        TCNForecaster(head="flow")


def test_mdn_hash_is_unchanged_for_unset_point_key() -> None:
    base = L.resolve_config({"data_dir": "d", "model": {"name": "m"}})
    assert L.run_config_hash(dict(base, mdn_point="mode")) != L.run_config_hash(base)
    assert L.run_config_hash(dict(base, mdn_point=None)) == L.run_config_hash(base)
