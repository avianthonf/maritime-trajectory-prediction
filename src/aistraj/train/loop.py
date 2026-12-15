"""Resumable training loop for the deep trajectory models (ADR 0010, 0011, 0015).

One call to ``train(cfg, out_dir)`` runs a whole experiment. It writes to ``out_dir``:

* ``last.pt``: model, optimiser, loop state, RNG states, config hash. Written atomically
  after every epoch. A later call with the same ``out_dir`` resumes from it.
* ``best.pt``: the model at the best validation epoch, with its config and metrics.
* ``metrics.csv``: one row per epoch.
* ``summary.json``: parameter count, epochs, best epoch, timing and the stop reason.

Device. ``device`` is ``auto`` (CUDA when visible, else CPU), ``cpu``, ``cuda`` or ``cuda:N``.
It only chooses where the arithmetic runs, so it is a run control field and is not part of the
config hash: a checkpoint written on CPU resumes on a GPU and the other way round. Checkpoints
are always loaded with ``map_location="cpu"``.

Resume rules. The config hash (``run_config_hash``) covers every field except the run
control fields ``name``, ``epochs``, ``max_minutes``, ``threads`` and ``device``. So a run can be
extended by raising ``epochs``. The cosine schedule is then recomputed over the new total.
A checkpoint whose hash differs from the config raises an error rather than being mixed in.
Rows at or after the checkpoint's epoch are dropped from ``metrics.csv`` before resuming,
so an interrupted epoch never leaves duplicate rows.

Loss schedule. The first ``warmup_mse_epochs`` epochs train on MSE of the mean. After
that the configured loss is used: ``nll``, ``beta_nll``, ``mse``, ``ade`` or ``huber``. The
last two are robust mean losses (ADR 0021): the mean follows a Euclidean-distance or Huber loss
and sigma and rho follow the NLL of the detached mean, weighted by ``sigma_weight``. Validation
always reports the exact NLL, and ``val_ade`` (mean Euclidean error in metres). Early stopping
and the choice of ``best.pt`` watch ``select_metric``, which is ``val_ade`` by default (ADR 0020) or
``val_nll``. For the probabilistic losses tracking only starts after the warm-up, since the
variance head is untrained before then.

The TrAISformer token model (``head_kind == "traisformer"``) is the exception. Its loss is
``model.loss`` from the first epoch (no warm-up, no ``set_input_stats``), and its validation
is ``evaluate_tokens``. Its ``select_metric`` defaults to ``val_nll`` and ``val_ade`` is refused.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
import random
import re
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import Subset

from aistraj.models import heads
from aistraj.train.data import WindowDataset, make_loader, split_path

LOSSES = ("nll", "beta_nll", "mse", "ade", "huber")
ROBUST_LOSSES = ("ade", "huber")
# A mixture head (ADR 0028) trains on its mixture NLL. "huber" adds a Huber term on the mixture
# mean, so the point forecast does not collapse. "nll" is the pure mixture NLL. "mse" is not a
# final loss for this head: it gives no gradient to the weights, sigmas or rho. It is allowed
# only as warmup_mse_epochs.
MDN_LOSSES = ("huber", "nll")
POINT_FORECASTS = ("mean", "mode")
SELECT_METRICS = ("val_ade", "val_nll")
RUN_CONTROL_KEYS = frozenset({"name", "epochs", "max_minutes", "threads", "device"})
# Keys added after runs existed. They leave the hash when unset, so the hash of every
# earlier config stays the same. Once set, they are hashed like any other key.
HASH_OPTIONAL_UNSET = frozenset({"train_fraction", "init_from", "mdn_point", "val_ade_windows"})
# TrAISformer (head_kind "traisformer", registered as "traisformer") is a token classifier.
# Its validation ADE is greedy decoding on the first val_ade_windows windows only (see
# evaluate_tokens); sampling every window each epoch is too slow on the CPU.
TOKEN_VAL_ADE_WINDOWS = 4096
TOKEN_MODEL_NAME = "traisformer"
# Read with cfg.get and kept out of DEFAULTS, so existing resolved configs (and their hashes)
# are untouched. It is hashed only when a config sets it (null counts as unset).
OPTIONAL_CONFIG_KEYS = frozenset({"val_ade_windows"})
_DEVICE_SPEC = re.compile(r"auto|cpu|cuda(:\d+)?")
EVAL_HORIZONS_MIN = (10, 20, 30)

DEFAULTS: dict[str, Any] = {
    "name": "run",
    "seed": 0,
    "threads": None,  # None: use os.cpu_count() (ADR 0010 reads nproc)
    "device": "auto",  # auto | cpu | cuda | cuda:N (auto picks CUDA when it is visible)
    "data_dir": None,  # required: directory holding <split>.npz files
    "train_split": "train",
    "val_split": "val_es",
    "history_min": None,
    "max_windows": None,
    "ship_groups": None,
    "train_fraction": None,  # seeded subsample of the filtered train windows (ADR 0016)
    "init_from": None,  # best.pt of another run: start weights for a fresh run (ADR 0016)
    "mdn_point": None,  # mixture point forecast for ADE: mean | mode (None = mean; ADR 0028)
    "model": {"name": None, "kwargs": {}},
    "batch_size": 256,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "lr_warmup_epochs": 1,
    "grad_clip": 1.0,
    "epochs": 30,
    "patience": 5,
    "loss": "nll",
    "select_metric": "val_ade",
    "standardize_inputs": True,
    "beta": 0.5,
    "huber_delta_m": 500.0,
    "sigma_weight": 1.0,  # robust losses: weight of the detached-mean NLL that trains sigma, rho
    "warmup_mse_epochs": 2,
    "tf_start": 0.5,
    "tf_decay_epochs": 10,
    "sigma_floor_m": 1.0,
    "sigma_scale_m": 100.0,
    "max_minutes": 60,
}


def resolve_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Fill defaults into ``cfg`` and validate it. Unknown keys raise ``ValueError``."""
    unknown = set(cfg) - set(DEFAULTS) - OPTIONAL_CONFIG_KEYS
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    out = copy.deepcopy(DEFAULTS)
    for key, value in cfg.items():
        if key == "model":
            model = dict(value or {})
            out["model"] = {
                "name": model.get("name"),
                "kwargs": dict(model.get("kwargs") or {}),
            }
        else:
            out[key] = value
    if not out["model"]["name"]:
        raise ValueError("config needs model.name")
    if out["data_dir"] is None:
        raise ValueError("config needs data_dir (the directory with <split>.npz files)")
    if out["loss"] not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}, got {out['loss']!r}")
    head = head_of(out)
    if head not in heads.HEADS:
        raise ValueError(f"model head must be one of {heads.HEADS}, got {head!r}")
    if head == "mdn" and out["loss"] == "mse":
        raise ValueError(
            "loss 'mse' cannot be the final loss of the mdn head: it gives no gradient to the "
            "mixture weights, sigmas or rho, so conformal would use untrained scales. Use loss "
            "huber or nll, and keep mse only as warmup_mse_epochs"
        )
    if head == "mdn" and out["loss"] not in MDN_LOSSES:
        raise ValueError(f"loss {out['loss']!r} is not defined for the mdn head: use {MDN_LOSSES}")
    if out["mdn_point"] is not None and out["mdn_point"] not in POINT_FORECASTS:
        raise ValueError(f"mdn_point must be one of {POINT_FORECASTS} or null")
    if out["mdn_point"] is not None and head != "mdn":
        raise ValueError("mdn_point is only used with model.kwargs.head: mdn")
    if out["select_metric"] not in SELECT_METRICS:
        raise ValueError(f"select_metric must be one of {SELECT_METRICS}")
    if out["model"]["name"] == TOKEN_MODEL_NAME:
        # Val ADE of greedy decoding on a 4096-window subset is a noisy selector for the token
        # model, so the best epoch is chosen by the token cross entropy unless the config says so.
        if "select_metric" not in cfg:
            out["select_metric"] = "val_nll"
        if out["select_metric"] == "val_ade":
            raise ValueError(
                "select_metric val_ade is not allowed for the traisformer: its val ADE is greedy "
                "decoding on a val_ade_windows subset, a noisy selector. Use select_metric: val_nll"
            )
    if out.get("val_ade_windows") is not None and int(out["val_ade_windows"]) < 1:
        raise ValueError("val_ade_windows must be at least 1 or null")
    if out["train_fraction"] is not None and not 0.0 < float(out["train_fraction"]) <= 1.0:
        raise ValueError("train_fraction must be in (0, 1] or null")
    if out["patience"] < 1 or out["batch_size"] < 1:
        raise ValueError("patience and batch_size must be at least 1")
    if not isinstance(out["device"], str) or not _DEVICE_SPEC.fullmatch(out["device"]):
        raise ValueError(f"device must be auto, cpu, cuda or cuda:N, got {out['device']!r}")
    return out


def head_of(cfg: Mapping[str, Any]) -> str:
    """The output head named by ``model.kwargs.head``: ``gaussian`` (default) or ``mdn``."""
    return str((cfg.get("model") or {}).get("kwargs", {}).get("head") or "gaussian")


def mdn_components_of(cfg: Mapping[str, Any]) -> int:
    """Number of mixture components named by ``model.kwargs.mdn_components`` (default 3)."""
    kwargs = (cfg.get("model") or {}).get("kwargs") or {}
    return int(kwargs.get("mdn_components", heads.MDN_COMPONENTS))


def resolve_device(spec: str | torch.device) -> torch.device:
    """Map a device spec to a torch device.

    ``auto`` gives CUDA when ``torch.cuda.is_available()`` and CPU otherwise. Asking for
    ``cuda`` or ``cuda:N`` when CUDA is not visible raises ``RuntimeError`` rather than
    silently running on the CPU.
    """
    text = str(spec).strip().lower()
    if not _DEVICE_SPEC.fullmatch(text):
        raise ValueError(f"device must be auto, cpu, cuda or cuda:N, got {spec!r}")
    if text == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if text == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError(f"device {text!r} was requested but torch.cuda.is_available() is false")
    return torch.device(text)


def run_config_hash(cfg: Mapping[str, Any]) -> str:
    """12-character sha256 of the config without the run control fields."""
    key = {
        k: v
        for k, v in cfg.items()
        if k not in RUN_CONTROL_KEYS and not (k in HASH_OPTIONAL_UNSET and v is None)
    }
    return hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model_from_cfg(model_cfg: Mapping[str, Any]) -> nn.Module:
    """Build a model from ``{"name": ..., "kwargs": {...}}`` via the model registry."""
    # Imported lazily: the registry is written alongside the architectures.
    from aistraj.models.registry import build_model

    return build_model(model_cfg["name"], **dict(model_cfg.get("kwargs") or {}))


def lr_at(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    """Linear warm-up to ``base_lr`` over ``warmup_steps``, then cosine decay to zero."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if total_steps <= warmup_steps:
        return base_lr
    progress = min(1.0, (step - warmup_steps) / (total_steps - warmup_steps))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def teacher_forcing_ratio(cfg: Mapping[str, Any], epoch: int) -> float:
    """Linear decay from ``tf_start`` at epoch 0 to 0 at epoch ``tf_decay_epochs``."""
    decay = cfg["tf_decay_epochs"]
    if decay <= 0:
        return 0.0
    return float(cfg["tf_start"]) * max(0.0, 1.0 - epoch / decay)


def loss_kind_for_epoch(cfg: Mapping[str, Any], epoch: int) -> str:
    if cfg["loss"] == "mse" or epoch < cfg["warmup_mse_epochs"]:
        return "mse"
    return str(cfg["loss"])


def _mixture(raw: torch.Tensor, y_cv: torch.Tensor, cfg: Mapping[str, Any]) -> heads.Mixture:
    return heads.mdn_from_raw(
        raw, y_cv, mdn_components_of(cfg), cfg["sigma_floor_m"], cfg["sigma_scale_m"]
    )


def batch_loss(
    raw: torch.Tensor, y_cv: torch.Tensor, y: torch.Tensor, kind: str, cfg: Mapping[str, Any]
) -> torch.Tensor:
    if head_of(cfg) == "mdn":
        params = _mixture(raw, y_cv, cfg)
        mean = heads.mixture_mean(params)
        if kind == "mse":
            return heads.mse_loss(mean, y)
        nll = heads.mixture_nll_loss(params, y)
        if kind == "nll":
            return nll
        # Huber on the mixture mean keeps the point forecast from collapsing (ADR 0028).
        return cfg["sigma_weight"] * nll + heads.huber_loss(mean, y, cfg["huber_delta_m"])
    mu, sigma, rho = heads.gaussian_from_raw(raw, y_cv, cfg["sigma_floor_m"], cfg["sigma_scale_m"])
    if kind == "mse":
        return heads.mse_loss(mu, y)
    if kind in ROBUST_LOSSES:
        # The mean follows a robust loss. sigma and rho are trained by the Gaussian NLL of
        # the detached mean, so they cannot pull the mean back towards the tail (ADR 0021).
        mean_loss = (
            heads.ade_loss(mu, y)
            if kind == "ade"
            else heads.huber_loss(mu, y, cfg["huber_delta_m"])
        )
        sig = heads.nll_loss(mu.detach(), sigma, rho, y)
        return mean_loss + cfg["sigma_weight"] * sig
    if kind == "nll":
        return heads.nll_loss(mu, sigma, rho, y)
    return heads.beta_nll_loss(mu, sigma, rho, y, beta=cfg["beta"])


def _validation_terms(
    raw: torch.Tensor, y_cv: torch.Tensor, y: torch.Tensor, cfg: Mapping[str, Any]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(mean, point, nll)`` for one batch: the mean used for MSE, the point forecast for ADE
    and the mean NLL over the batch (a scalar tensor)."""
    if head_of(cfg) == "mdn":
        params = _mixture(raw, y_cv, cfg)
        mean = heads.mixture_mean(params)
        point = heads.point_forecast(params, cfg["mdn_point"] or "mean")
        return mean, point, heads.mixture_nll_loss(params, y)
    mu, sigma, rho = heads.gaussian_from_raw(raw, y_cv, cfg["sigma_floor_m"], cfg["sigma_scale_m"])
    return mu, mu, heads.nll_loss(mu, sigma, rho, y)


@torch.no_grad()
def evaluate(model: nn.Module, loader, cfg: Mapping[str, Any]) -> dict[str, float]:
    """Validation metrics. NLL and MSE are per element, ADE is in metres."""
    model.eval()
    device = next(model.parameters()).device
    nll_sum = mse_sum = 0.0
    horizon_err: np.ndarray | None = None
    n_windows = n_steps = 0
    for batch in loader:
        x_seq, x_static, y, y_cv, _ = (t.to(device) for t in batch)
        raw = model(x_seq, x_static)
        mean, point, nll = _validation_terms(raw, y_cv, y, cfg)
        b, t = y.shape[0], y.shape[1]
        nll_sum += nll.item() * b * t
        mse_sum += heads.mse_loss(mean, y).item() * b * t
        err = torch.linalg.norm(point - y, dim=-1).double().sum(dim=0).cpu().numpy()
        horizon_err = err if horizon_err is None else horizon_err + err
        n_windows += b
        n_steps = t
    if n_windows == 0 or horizon_err is None:
        raise ValueError("validation split is empty")
    per_step = horizon_err / n_windows
    metrics = {
        "val_nll": nll_sum / (n_windows * n_steps),
        "val_mse": mse_sum / (n_windows * n_steps),
        "val_ade": float(per_step.mean()),
    }
    for m in EVAL_HORIZONS_MIN:
        if m <= n_steps:
            metrics[f"ade{m}"] = float(per_step[m - 1])
    return metrics


@torch.no_grad()
def evaluate_tokens(model: nn.Module, loader, subset_loader) -> dict[str, float]:
    """Validation metrics for the TrAISformer token model (``head_kind == "traisformer"``).

    * ``val_nll``: the token loss of ``model.loss``, in nats per step: the cross entropy summed
      over the four attributes, averaged over the 59 predicted positions. The positions include
      the history tokens, as in the paper's teacher-forced loss (ADR 0039). It is averaged over
      **all** validation windows, weighted by batch size.
    * ``val_mse``: per-element mean squared error (m^2) of the greedy forecast, on the subset.
    * ``val_ade``, ``ade10``, ``ade20``, ``ade30``: ADE (m) of the greedy forecast (argmax bins,
      no jitter, one sample), on ``subset_loader``: the first ``val_ade_windows`` windows in
      order, so the value is deterministic. ``val_mse`` uses the same subset.
    """
    model.eval()
    device = next(model.parameters()).device
    nll_sum = 0.0
    n_windows = 0
    for batch in loader:
        x_seq, _, y, _, _ = (t.to(device) for t in batch)
        nll_sum += model.loss(x_seq, y).item() * y.shape[0]
        n_windows += y.shape[0]
    if n_windows == 0:
        raise ValueError("validation split is empty")

    horizon_err: np.ndarray | None = None
    sq_sum = 0.0
    n_sub = n_steps = 0
    for batch in subset_loader:
        x_seq, _, y, _, _ = (t.to(device) for t in batch)
        greedy = model.sample(x_seq, n_samples=1, temperature=0.0, jitter=False)[0]
        diff = greedy.double() - y.double()
        err = torch.linalg.norm(diff, dim=-1).sum(dim=0).cpu().numpy()
        horizon_err = err if horizon_err is None else horizon_err + err
        sq_sum += float((diff**2).sum().item())
        n_sub += y.shape[0]
        n_steps = y.shape[1]
    if n_sub == 0 or horizon_err is None:
        raise ValueError("validation subset is empty")
    per_step = horizon_err / n_sub
    metrics = {
        "val_nll": nll_sum / n_windows,
        "val_mse": sq_sum / (n_sub * n_steps * 2),
        "val_ade": float(per_step.mean()),
    }
    for m in EVAL_HORIZONS_MIN:
        if m <= n_steps:
            metrics[f"ade{m}"] = float(per_step[m - 1])
    return metrics


def _metric_columns() -> list[str]:
    return [
        "epoch",
        "global_step",
        "loss_kind",
        "lr",
        "teacher_forcing",
        "train_loss",
        "val_nll",
        "val_mse",
        "val_ade",
        *[f"ade{m}" for m in EVAL_HORIZONS_MIN],
        "epoch_seconds",
        "partial",
        "best",
    ]


def _save_atomic(payload: Mapping[str, Any], path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(dict(payload), tmp)
    os.replace(tmp, path)


def _append_metrics(path: Path, row: Mapping[str, Any]) -> None:
    columns = _metric_columns()
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        if new_file:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in columns})


def _read_metrics(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _truncate_metrics(path: Path, keep_below_epoch: int) -> None:
    """Drop rows for epochs at or after ``keep_below_epoch`` (left over from a killed run)."""
    rows = [r for r in _read_metrics(path) if int(r["epoch"]) < keep_below_epoch]
    columns = _metric_columns()
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in columns})
    os.replace(tmp, path)


def _rng_state() -> dict[str, Any]:
    return {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def _restore_rng(state: Mapping[str, Any]) -> None:
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def input_stats(ds: WindowDataset) -> tuple[torch.Tensor, ...]:
    """Per-channel mean and std of the sequence and static inputs over a training dataset.

    A channel with (near) zero spread keeps std 1, so a constant channel maps to zero.
    """
    x_seq = ds.x_seq.reshape(-1, ds.x_seq.shape[-1]).double()
    x_static = ds.x_static.double()

    def _stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = x.mean(dim=0)
        std = x.std(dim=0, unbiased=False)
        std = torch.where(std > 1e-6, std, torch.ones_like(std))
        return mean.float(), std.float()

    seq_mean, seq_std = _stats(x_seq)
    static_mean, static_std = _stats(x_static)
    return seq_mean, seq_std, static_mean, static_std


def _load_init_weights(model: nn.Module, path: str | Path) -> None:
    """Load the weights of a ``best.pt`` (or any checkpoint with a ``model`` entry) strictly.

    Missing, unexpected or mis-shaped tensors raise, so a model that does not match the
    pretrained architecture cannot start from partly random weights.
    """
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, Mapping) or "model" not in ckpt:
        raise ValueError(f"{path} is not a run checkpoint: it has no 'model' entry")
    model.load_state_dict(ckpt["model"], strict=True)


def train(
    cfg: Mapping[str, Any],
    out_dir: str | Path,
    build_fn: Callable[[Mapping[str, Any]], nn.Module] | None = None,
) -> dict[str, Any]:
    """Train (or resume) one run and return the summary written to ``summary.json``.

    ``build_fn`` maps the ``model`` config to a module. It defaults to the model registry
    and exists so that tests can pass a small model.
    """
    cfg = resolve_config(cfg)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    chash = run_config_hash(cfg)
    torch.set_num_threads(int(cfg["threads"] or os.cpu_count() or 4))
    seed_all(cfg["seed"])

    data_dir = cfg["data_dir"]
    train_ds = WindowDataset(
        split_path(data_dir, cfg["train_split"]),
        history_min=cfg["history_min"],
        max_windows=cfg["max_windows"],
        seed=cfg["seed"],
        ship_groups=cfg["ship_groups"],
        train_fraction=cfg["train_fraction"],
    )
    val_ds = WindowDataset(
        split_path(data_dir, cfg["val_split"]),
        history_min=cfg["history_min"],
        ship_groups=cfg["ship_groups"],
    )
    if len(train_ds) == 0:
        raise ValueError("training split is empty after filters")
    train_gen = torch.Generator()
    train_loader = make_loader(train_ds, cfg["batch_size"], shuffle=True, generator=train_gen)
    val_loader = make_loader(val_ds, cfg["batch_size"])

    device = resolve_device(cfg["device"])
    model = (build_fn or build_model_from_cfg)(cfg["model"]).to(device)
    # Token models (TrAISformer) have their own loss and validation; see evaluate_tokens.
    is_tokens = getattr(model, "head_kind", None) == "traisformer"
    val_subset_loader = None
    if is_tokens:
        n_sub = min(len(val_ds), cfg.get("val_ade_windows") or TOKEN_VAL_ADE_WINDOWS)
        val_subset_loader = make_loader(Subset(val_ds, list(range(n_sub))), cfg["batch_size"])
    if cfg["standardize_inputs"] and hasattr(model, "set_input_stats"):
        # Statistics come from the training split only, so validation and test never
        # influence them. They are stored as model buffers and saved with every checkpoint.
        model.set_input_stats(*input_stats(train_ds))
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(train_loader)
    total_steps = cfg["epochs"] * steps_per_epoch
    warmup_steps = cfg["lr_warmup_epochs"] * steps_per_epoch
    metric_name = cfg["select_metric"]

    state: dict[str, Any] = {
        "epoch": 0,
        "global_step": 0,
        "best_metric": None,
        "best_epoch": None,
        "bad_epochs": 0,
        "stopped_early": False,
    }
    last_path, best_path = out / "last.pt", out / "best.pt"
    csv_path, summary_path = out / "metrics.csv", out / "summary.json"
    resumed_from: int | None = None
    if last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        if ckpt["config_hash"] != chash:
            raise RuntimeError(
                f"{last_path} was written with config {ckpt['config_hash']}, not {chash}. "
                "Use a new name or delete the run directory."
            )
        model.load_state_dict(ckpt["model"])
        optim.load_state_dict(ckpt["optimizer"])
        state = dict(ckpt["state"])
        _restore_rng(ckpt["rng"])
        resumed_from = int(state["epoch"])
        _truncate_metrics(csv_path, keep_below_epoch=resumed_from)
    elif cfg["init_from"] is not None:
        # Fresh start from another run's weights. The checkpoint's input statistics come with
        # the weights, so the pretrained model keeps the normalisation it was trained with.
        _load_init_weights(model, cfg["init_from"])

    t_start = time.monotonic()
    budget_s = float(cfg["max_minutes"]) * 60.0
    stop_reason: str | None = None

    for epoch in range(state["epoch"], cfg["epochs"]):
        if state["stopped_early"]:
            break
        if time.monotonic() - t_start >= budget_s:
            stop_reason = "time_budget"
            break

        kind = "token_ce" if is_tokens else loss_kind_for_epoch(cfg, epoch)
        tf = 0.0 if is_tokens else teacher_forcing_ratio(cfg, epoch)
        train_gen.manual_seed(cfg["seed"] + 1000 * epoch)
        model.train()
        t0 = time.monotonic()
        loss_total, n_batches, partial = 0.0, 0, False
        lr_now = optim.param_groups[0]["lr"]
        for batch in train_loader:
            if time.monotonic() - t_start >= budget_s:
                partial = True
                break
            x_seq, x_static, y, y_cv, tr = (t.to(device) for t in batch)
            lr_now = lr_at(state["global_step"], total_steps, warmup_steps, cfg["lr"])
            for group in optim.param_groups:
                group["lr"] = lr_now
            if is_tokens:
                loss = model.loss(x_seq, y)
            else:
                raw = model(x_seq, x_static, target_resid=tr, teacher_forcing=tf)
                loss = batch_loss(raw, y_cv, y, kind, cfg)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optim.step()
            state["global_step"] += 1
            loss_total += loss.item()
            n_batches += 1
        epoch_seconds = time.monotonic() - t0

        if is_tokens:
            val = evaluate_tokens(model, val_loader, val_subset_loader)
        else:
            val = evaluate(model, val_loader, cfg)
        # The token model has no warm-up: its loss trains from the first epoch.
        tracking = is_tokens or cfg["loss"] == "mse" or epoch >= cfg["warmup_mse_epochs"]
        metric = val[metric_name]
        improved = tracking and (state["best_metric"] is None or metric < state["best_metric"])
        if improved:
            state["best_metric"] = metric
            state["best_epoch"] = epoch
            state["bad_epochs"] = 0
        elif tracking:
            state["bad_epochs"] += 1
        if tracking and state["bad_epochs"] >= cfg["patience"]:
            state["stopped_early"] = True
        state["epoch"] = epoch + 1

        row = {
            "epoch": epoch,
            "global_step": state["global_step"],
            "loss_kind": kind,
            "lr": lr_now,
            "teacher_forcing": tf,
            "train_loss": loss_total / n_batches if n_batches else "",
            **val,
            "epoch_seconds": epoch_seconds,
            "partial": int(partial),
            "best": int(improved),
        }
        # Order matters: the CSV row goes first, so an interrupted save leaves a row that the
        # resume step truncates again.
        _append_metrics(csv_path, row)
        if improved:
            _save_atomic(
                {
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "epoch": epoch,
                    "metrics": val,
                    "config_hash": chash,
                },
                best_path,
            )
        _save_atomic(
            {
                "model": model.state_dict(),
                "optimizer": optim.state_dict(),
                "state": state,
                "rng": _rng_state(),
                "cfg": cfg,
                "config_hash": chash,
            },
            last_path,
        )
        if partial:
            stop_reason = "time_budget"
            break

    if stop_reason is None:
        stop_reason = "patience" if state["stopped_early"] else "completed"

    rows = _read_metrics(csv_path)
    val_keys = ("val_nll", "val_mse", "val_ade", *[f"ade{m}" for m in EVAL_HORIZONS_MIN])
    best_val = None
    for r in rows:
        if state["best_epoch"] is not None and int(r["epoch"]) == state["best_epoch"]:
            best_val = {k: float(r[k]) for k in val_keys if k in r and r[k] != ""}
    epoch_times = [float(r["epoch_seconds"]) for r in rows if r["epoch_seconds"] != ""]
    summary = {
        "name": cfg["name"],
        "config_hash": chash,
        "params": params,
        "model": cfg["model"],
        "seed": cfg["seed"],
        "threads": torch.get_num_threads(),
        "device": str(device),
        "train_windows": len(train_ds),
        "init_from": cfg["init_from"],
        "val_windows": len(val_ds),
        "epochs_completed": state["epoch"],
        "resumed_from_epoch": resumed_from,
        "stop_reason": stop_reason,
        "best_epoch": state["best_epoch"],
        "best_metric_name": metric_name,
        "best_metric": state["best_metric"],
        "best_val": best_val,
        "seconds_per_epoch_mean": float(np.mean(epoch_times)) if epoch_times else None,
        "wall_seconds_this_invocation": time.monotonic() - t_start,
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def load_model(
    run_dir: str | Path,
    which: str = "best",
    build_fn: Callable[[Mapping[str, Any]], nn.Module] | None = None,
    device: str | torch.device | None = None,
) -> nn.Module:
    """Rebuild the model from a run directory's ``best.pt`` or ``last.pt``, in eval mode.

    The model stays on the CPU unless ``device`` is given (``auto``, ``cpu``, ``cuda``, ...).
    """
    if which not in ("best", "last"):
        raise ValueError("which must be 'best' or 'last'")
    ckpt = torch.load(Path(run_dir) / f"{which}.pt", map_location="cpu", weights_only=False)
    model = (build_fn or build_model_from_cfg)(ckpt["cfg"]["model"])
    model.load_state_dict(ckpt["model"])
    if device is not None:
        model.to(resolve_device(device))
    model.eval()
    return model
