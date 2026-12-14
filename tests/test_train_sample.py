"""Two-epoch training runs on windows built from the committed sample (no network).

The sample yields 12 windows, too few for a result. These tests only check that the loss
decreases for the TCN and for the GRU mixture model, and that a run resumes from its
checkpoint with the same config hash.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aistraj.config import load_data_config
from aistraj.data.clean import clean_pipeline
from aistraj.data.ingest import canonicalize
from aistraj.data.resample import resample_all
from aistraj.data.windows import make_windows, save_windows_npz
from aistraj.train import loop as L

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "ais_sample.csv"


@pytest.fixture(scope="module")
def sample_windows() -> dict[str, np.ndarray]:
    cfg = load_data_config()
    canonical = canonicalize(pd.read_csv(SAMPLE, dtype=str))
    clean, _ = clean_pipeline(canonical, cfg.clean)
    resampled = resample_all(clean, cfg.resample)
    arrays = make_windows(resampled, cfg.windows, interval_s=cfg.resample.interval_s)
    assert len(arrays["X_seq"]) >= 8
    return arrays


@pytest.fixture
def data_dir(tmp_path: Path, sample_windows) -> Path:
    out = tmp_path / "data"
    out.mkdir()
    save_windows_npz(str(out / "train.npz"), sample_windows)
    save_windows_npz(str(out / "val_es.npz"), sample_windows)
    return out


def _cfg(data_dir: Path, model: dict, **overrides) -> dict:
    cfg = {
        "name": "sample",
        "data_dir": str(data_dir),
        "seed": 0,
        "threads": 1,
        "device": "cpu",
        "model": model,
        "batch_size": 4,
        "lr": 3e-3,
        "epochs": 2,
        "patience": 5,
        "loss": "huber",
        "warmup_mse_epochs": 0,
        "lr_warmup_epochs": 0,
        "tf_start": 0.0,
        "tf_decay_epochs": 0,
        "max_minutes": 5,
    }
    cfg.update(overrides)
    return cfg


TCN = {"name": "tcn", "kwargs": {"channels": 16, "dropout": 0.0}}
GRU_MDN = {
    "name": "gru_seq2seq",
    "kwargs": {"hidden": 16, "layers": 1, "dropout": 0.0, "head": "mdn", "mdn_components": 2},
}


def _train_losses(run_dir: Path) -> list[float]:
    with (run_dir / "metrics.csv").open(newline="", encoding="utf-8") as fh:
        return [float(row["train_loss"]) for row in csv.DictReader(fh)]


@pytest.mark.parametrize("model", [TCN, GRU_MDN], ids=["tcn", "gru_mdn"])
def test_two_epoch_run_reduces_train_loss(tmp_path: Path, data_dir: Path, model) -> None:
    run = tmp_path / "run"
    summary = L.train(_cfg(data_dir, model), run)
    losses = _train_losses(run)
    assert summary["epochs_completed"] == 2
    assert len(losses) == 2
    assert all(np.isfinite(losses))
    assert losses[1] < losses[0]


@pytest.mark.parametrize("model", [TCN, GRU_MDN], ids=["tcn", "gru_mdn"])
def test_run_resumes_from_checkpoint_with_same_hash(tmp_path: Path, data_dir: Path, model) -> None:
    run = tmp_path / "run"
    first = L.train(_cfg(data_dir, model, epochs=1), run)
    second = L.train(_cfg(data_dir, model, epochs=2), run)
    assert second["resumed_from_epoch"] == 1
    assert second["config_hash"] == first["config_hash"]
    assert second["epochs_completed"] == 2
    assert len(_train_losses(run)) == 2


def test_load_model_reproduces_mixture_predictions(tmp_path: Path, data_dir: Path) -> None:
    from aistraj.train.predict import predict

    run = tmp_path / "run"
    L.train(_cfg(data_dir, GRU_MDN, epochs=1), run)
    model = L.load_model(run, which="best")
    arrays = {k: np.load(data_dir / "val_es.npz")[k] for k in ("X_seq", "X_static", "Y_cv")}
    pred, _ = predict(model, arrays)
    assert pred.mu.shape == (len(arrays["X_seq"]), 30, 2)
    assert pred.cov.shape == (len(arrays["X_seq"]), 30, 2, 2)
    eig = np.linalg.eigvalsh(pred.cov)
    assert bool((eig > 0).all())


@pytest.mark.parametrize("name", ["tcn", "gru_mdn"])
def test_shipped_model_configs_resolve(name: str) -> None:
    import yaml

    path = Path(__file__).resolve().parents[1] / "configs" / "models" / f"{name}.yaml"
    cfg = L.resolve_config(yaml.safe_load(path.read_text(encoding="utf-8")))
    assert cfg["model"]["name"] in ("tcn", "gru_seq2seq")
