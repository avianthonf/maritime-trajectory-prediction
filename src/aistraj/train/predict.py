"""Batched prediction in the heading frame, with optional MC dropout (ADR 0011, 0012).

``predict`` returns a ``Prediction`` whose ``mu`` is (N, T, 2) in metres and ``cov`` is
(N, T, 2, 2), both float64, in the same frame as ``aistraj.data.windows``. It also returns
the mean inference time per window in milliseconds, so the report can state the cost.

With ``mc_samples > 0`` the dropout layers stay active and the samples are combined by
moment matching. The mean is the mean of the sample means. The covariance is the mean of
the sample covariances plus the covariance of the sample means. That sum includes the spread
between samples, so its trace is never below the mean per-sample trace.
"""

from __future__ import annotations

import contextlib
import time
import warnings
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from aistraj.models import heads
from aistraj.models.baselines import Prediction
from aistraj.models.traisformer import covariance_floor
from aistraj.train.data import WindowDataset
from aistraj.train.loop import load_model, resolve_device

__all__ = ["load_model", "predict", "predict_with_samples"]

# Samples per window for the TrAISformer token model in ``predict`` (see predict_with_samples).
TRAISFORMER_N_SAMPLES = 16


def _tensors(data: WindowDataset | Mapping[str, Any]) -> tuple[Tensor, Tensor, Tensor]:
    """``(x_seq, x_static, y_cv)`` as float32 tensors from a dataset or a dict of arrays."""
    if isinstance(data, WindowDataset):
        return data.x_seq, data.x_static, data.y_cv
    if isinstance(data, Mapping):
        return (
            torch.as_tensor(np.asarray(data["X_seq"]), dtype=torch.float32),
            torch.as_tensor(np.asarray(data["X_static"]), dtype=torch.float32),
            torch.as_tensor(np.asarray(data["Y_cv"]), dtype=torch.float32),
        )
    raise TypeError("data must be a WindowDataset or a mapping with X_seq, X_static and Y_cv")


def _targets(data: WindowDataset | Mapping[str, Any]) -> Tensor:
    """True future positions ``Y`` (N, T, 2) as float32, from a dataset or a dict of arrays."""
    if isinstance(data, WindowDataset):
        return data.y
    if isinstance(data, Mapping):
        return torch.as_tensor(np.asarray(data["Y"]), dtype=torch.float32)
    raise TypeError("data must be a WindowDataset or a mapping with Y")


def predict_with_samples(
    model: nn.Module,
    data: WindowDataset | Mapping[str, Any],
    n_samples: int = TRAISFORMER_N_SAMPLES,
    batch_size: int = 512,
    point: str = "mean",
    device: str | torch.device | None = None,
    seed: int = 0,
    jitter: bool = True,
) -> tuple[Prediction, float, np.ndarray, np.ndarray]:
    """Sample forecasts from a TrAISformer and score them against the truth.

    Returns ``(Prediction, ms_per_window, best_step_err, best_traj_err)``. ``Prediction`` holds
    ``mu`` (mean or median of the samples, see ``point``) and the sample covariance plus
    ``covariance_floor(xy_widths, jitter)``, both float64 (N, T, 2) and (N, T, 2, 2). With
    jitter on (the default) the quantisation variance is already in the samples, so the floor
    is only an epsilon; the w^2/12 floor applies only when jitter is off.

    ``best_step_err`` (N, T) float32 is the per-step oracle of the TrAISformer code: for each
    window and step, the minimum over the ``n_samples`` samples of the Euclidean error to the
    true ``Y`` at that step. ``best_traj_err`` (N, T) float32 is less optimistic: the per-step
    errors of the one sample whose mean error over all T steps is smallest. So the first is
    never above the second.

    ``torch.manual_seed(seed)`` is called once before sampling, so the output is repeatable.
    That reseeds the global torch RNG. On CUDA the sampling forward passes run under fp16
    autocast. The covariance is formed in float64 outside autocast, because squared residuals
    in metres overflow float16.
    """
    if getattr(model, "head_kind", None) != "traisformer":
        raise ValueError("predict_with_samples needs a traisformer (token) model")
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if point not in ("mean", "median"):
        raise ValueError(f"point must be 'mean' or 'median', got {point!r}")
    if device is not None:
        model.to(resolve_device(device))
    dev = next(model.parameters()).device
    x_seq, _, _ = _tensors(data)
    y = _targets(data)
    n, horizon = y.shape[0], y.shape[1]
    autocast = (
        torch.autocast("cuda", dtype=torch.float16)
        if dev.type == "cuda"
        else contextlib.nullcontext()
    )
    model.eval()
    torch.manual_seed(seed)
    mu_out: list[np.ndarray] = []
    cov_out: list[np.ndarray] = []
    step_out: list[np.ndarray] = []
    traj_out: list[np.ndarray] = []
    elapsed = 0.0
    for start in range(0, n, batch_size):
        sl = slice(start, start + batch_size)
        xs, yb = x_seq[sl].to(dev), y[sl].to(dev)
        t0 = time.perf_counter()
        with torch.no_grad(), autocast:
            samples = model.sample(xs, n_samples=n_samples, jitter=jitter).double()  # (S,B,T,2)
        elapsed += time.perf_counter() - t0
        with torch.no_grad():
            mu = samples.mean(dim=0) if point == "mean" else torch.quantile(samples, 0.5, dim=0)
            diff = samples - mu
            dof = max(n_samples - 1, 1)
            cov = torch.einsum("nbti,nbtj->btij", diff, diff) / dof
            floor = covariance_floor(model.xy_widths, jitter)
            cov = cov + torch.diag(torch.tensor(floor, dtype=cov.dtype, device=dev))
            err = torch.linalg.norm(samples - yb.double().unsqueeze(0), dim=-1)  # (S, B, T)
            best_step = err.min(dim=0).values  # (B, T)
            pick = err.mean(dim=-1).argmin(dim=0)  # (B,): the sample with least mean error
            best_traj = err.gather(0, pick.view(1, -1, 1).expand(1, -1, horizon)).squeeze(0)
        mu_out.append(mu.cpu().numpy())
        cov_out.append(cov.cpu().numpy())
        step_out.append(best_step.cpu().numpy().astype(np.float32))
        traj_out.append(best_traj.cpu().numpy().astype(np.float32))
    model.eval()

    if mu_out:
        mu = np.concatenate(mu_out, axis=0)
        cov = np.concatenate(cov_out, axis=0)
        best_step_err = np.concatenate(step_out, axis=0)
        best_traj_err = np.concatenate(traj_out, axis=0)
    else:
        mu = np.zeros((0, horizon, 2))
        cov = np.zeros((0, horizon, 2, 2))
        best_step_err = np.zeros((0, horizon), dtype=np.float32)
        best_traj_err = np.zeros((0, horizon), dtype=np.float32)
    ms_per_window = 1000.0 * elapsed / max(n, 1)
    return Prediction(mu=mu, cov=cov), ms_per_window, best_step_err, best_traj_err


def _moments(model: nn.Module, xs: Tensor, xst: Tensor, ycv: Tensor) -> tuple[Tensor, Tensor]:
    """Gaussian ``(mu, cov)`` for one batch, in float64.

    For a mixture head (ADR 0028) this is the moment-matched single Gaussian, so the
    conformal calibration sees the same ``(mu, cov)`` shapes as for the single-Gaussian head.
    """
    raw = model(xs, xst)
    if getattr(model, "head_kind", "gaussian") == "mdn":
        params = heads.mdn_from_raw(raw, ycv, model.mdn_components)
        mu, cov = heads.mixture_moments(params)
        return mu.double(), cov.double()
    mu, sigma, rho = heads.gaussian_from_raw(raw, ycv)
    return mu.double(), heads.cov_from(sigma, rho).double()


def predict(
    model: nn.Module,
    data: WindowDataset | Mapping[str, Any],
    batch_size: int = 1024,
    mc_samples: int = 0,
    device: str | torch.device | None = None,
) -> tuple[Prediction, float]:
    """Forecast every window. Returns ``(Prediction, ms_per_window)``.

    ``device`` moves the model before predicting (``auto``, ``cpu``, ``cuda``, ...). Left as
    ``None``, the batches go to the device the model already lives on. The returned arrays
    are always NumPy on the CPU.

    For a traisformer (token) model the forecast is ``predict_with_samples`` with
    ``TRAISFORMER_N_SAMPLES`` samples, and ``mc_samples`` must be 0 (MC dropout does not apply
    on top of sampling).

    The model is left in eval mode. With ``mc_samples > 0`` the model is put in train mode,
    which only changes dropout here: the architectures use LayerNorm, not BatchNorm. The
    dropout masks come from the global torch RNG, so seed before calling for a repeatable
    result.
    """
    if mc_samples < 0:
        raise ValueError("mc_samples must be 0 or positive")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if getattr(model, "head_kind", None) == "traisformer":
        if mc_samples > 0:
            raise ValueError(
                "mc_samples must be 0 for the traisformer: it already forecasts by sampling, and "
                "MC dropout on top of that is not defined"
            )
        if device is not None:
            model.to(resolve_device(device))
        if next(model.parameters()).device.type == "cpu":
            warnings.warn(
                "predict() is sampling a TrAISformer on the CPU, which is slow for a large split "
                f"({TRAISFORMER_N_SAMPLES} samples x 30 steps per window). Use a GPU device, or "
                "precompute the samples with scripts/modal_predict.py.",
                stacklevel=2,
            )
        pred, ms, _, _ = predict_with_samples(
            model, data, n_samples=TRAISFORMER_N_SAMPLES, device=device
        )
        return pred, ms
    if device is not None:
        model.to(resolve_device(device))
    dev = next(model.parameters()).device
    x_seq, x_static, y_cv = _tensors(data)
    n = x_seq.shape[0]
    horizon = y_cv.shape[1]

    if mc_samples > 0:
        model.train()
    else:
        model.eval()
    mu_out: list[np.ndarray] = []
    cov_out: list[np.ndarray] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            sl = slice(start, start + batch_size)
            xs, xst, ycv = x_seq[sl].to(dev), x_static[sl].to(dev), y_cv[sl].to(dev)
            if mc_samples == 0:
                mu_b, cov_b = _moments(model, xs, xst, ycv)
            else:
                mus, covs = [], []
                for _ in range(mc_samples):
                    mu, cov = _moments(model, xs, xst, ycv)
                    mus.append(mu)
                    covs.append(cov)
                mu_stack = torch.stack(mus)  # (S, B, T, 2)
                mu_b = mu_stack.mean(dim=0)
                deviation = mu_stack - mu_b
                spread = (deviation.unsqueeze(-1) * deviation.unsqueeze(-2)).mean(dim=0)
                cov_b = torch.stack(covs).mean(dim=0) + spread
            mu_out.append(mu_b.cpu().numpy())
            cov_out.append(cov_b.cpu().numpy())
    elapsed = time.perf_counter() - t0
    model.eval()

    if mu_out:
        mu = np.concatenate(mu_out, axis=0)
        cov = np.concatenate(cov_out, axis=0)
    else:
        mu = np.zeros((0, horizon, 2))
        cov = np.zeros((0, horizon, 2, 2))
    ms_per_window = 1000.0 * elapsed / max(n, 1)
    return Prediction(mu=mu, cov=cov), ms_per_window


def iter_mixtures(
    model: nn.Module,
    data: WindowDataset | Mapping[str, Any],
    batch_size: int = 1024,
) -> Iterator[tuple[slice, heads.Mixture]]:
    """Yield ``(rows, Mixture)`` per batch for a mixture-head model, in eval mode, no dropout.

    ``Mixture`` holds the per-member parameters of each window and minute (logits, mu, sigma,
    rho), on the CPU. It is the same forward pass as ``_moments``, before the moment matching,
    so a caller can pool several members. The windows are not kept after the batch is yielded.
    """
    if getattr(model, "head_kind", "gaussian") != "mdn":
        raise ValueError("iter_mixtures needs a mixture-head (mdn) model")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    x_seq, x_static, y_cv = _tensors(data)
    dev = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        for start in range(0, x_seq.shape[0], batch_size):
            rows = slice(start, start + batch_size)
            raw = model(x_seq[rows].to(dev), x_static[rows].to(dev))
            params = heads.mdn_from_raw(raw, y_cv[rows].to(dev), model.mdn_components)
            yield rows, heads.Mixture(*(t.cpu() for t in params))
