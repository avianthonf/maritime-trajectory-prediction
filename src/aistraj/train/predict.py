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

import time
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from aistraj.models import heads
from aistraj.models.baselines import Prediction
from aistraj.train.data import WindowDataset
from aistraj.train.loop import load_model, resolve_device

__all__ = ["load_model", "predict"]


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

    The model is left in eval mode. With ``mc_samples > 0`` the model is put in train mode,
    which only changes dropout here: the architectures use LayerNorm, not BatchNorm. The
    dropout masks come from the global torch RNG, so seed before calling for a repeatable
    result.
    """
    if mc_samples < 0:
        raise ValueError("mc_samples must be 0 or positive")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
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
