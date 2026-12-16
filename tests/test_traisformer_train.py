"""Training and prediction for the TrAISformer token model, plus config-hash regressions.

The smoke run builds windows from the committed sample (no network) and trains a tiny
TrAISformer for two epochs. The other tests use small synthetic arrays. Everything is CPU and
fast; none is marked slow.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch.utils.data import TensorDataset

from aistraj.config import load_data_config
from aistraj.data.clean import clean_pipeline
from aistraj.data.ingest import canonicalize
from aistraj.data.resample import resample_all
from aistraj.data.windows import make_windows, save_windows_npz
from aistraj.models.traisformer import TrAISformer
from aistraj.train import loop as L
from aistraj.train.predict import predict, predict_with_samples

REPO = Path(__file__).resolve().parents[1]
SAMPLE = REPO / "data" / "sample" / "ais_sample.csv"
CONFIG_DIR = REPO / "configs" / "models"

TINY = {
    "name": "traisformer",
    "kwargs": {"emb_dims": [16, 16, 8, 8], "n_layer": 1, "n_head": 2, "dropout": 0.0},
}


def _cfg(data_dir: Path | None = None, **overrides) -> dict:
    cfg = {
        "name": "traisformer_test",
        "data_dir": str(data_dir) if data_dir is not None else "unused",
        "seed": 0,
        "threads": 1,
        "device": "cpu",
        "model": TINY,
        "batch_size": 4,
        "lr": 1e-3,
        "weight_decay": 0.1,
        "lr_warmup_epochs": 0,
        "grad_clip": 1.0,
        "epochs": 2,
        "patience": 5,
        "standardize_inputs": False,
        "val_ade_windows": 4,
        "max_minutes": 5,
    }
    cfg.update(overrides)
    return cfg


def _synthetic(n: int = 6, seed: int = 0) -> dict[str, np.ndarray]:
    gen = np.random.default_rng(seed)
    x_seq = gen.normal(size=(n, 30, 6)).astype(np.float32)
    x_static = np.zeros((n, 10), dtype=np.float32)
    steps = np.cumsum(gen.normal(loc=300.0, scale=30.0, size=(n, 30, 2)), axis=1)
    y_cv = np.zeros((n, 30, 2), dtype=np.float32)
    y_cv[:, :, 0] = 300.0 * np.arange(1, 31)
    y = steps.astype(np.float32)
    return {"X_seq": x_seq, "X_static": x_static, "Y": y, "Y_cv": y_cv}


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> Path:
    cfg = load_data_config()
    canonical = canonicalize(pd.read_csv(SAMPLE, dtype=str))
    clean, _ = clean_pipeline(canonical, cfg.clean)
    resampled = resample_all(clean, cfg.resample)
    arrays = make_windows(resampled, cfg.windows, interval_s=cfg.resample.interval_s)
    assert len(arrays["X_seq"]) >= 8
    out = tmp_path_factory.mktemp("sample_windows")
    save_windows_npz(str(out / "train.npz"), arrays)
    save_windows_npz(str(out / "val_es.npz"), arrays)
    return out


def _train_losses(run_dir: Path) -> list[float]:
    with (run_dir / "metrics.csv").open(newline="", encoding="utf-8") as fh:
        return [float(row["train_loss"]) for row in csv.DictReader(fh)]


# Config and hash regressions


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("gru", "8c449a1f92b2"),
        ("gru_mdn", "ce24cd6804cb"),
        ("lstm", "67dcad0e9a4f"),
        ("quickstart", "f0c17030af08"),
        ("smoke", "306a3039c215"),
        ("tcn", "bf6c574942a7"),
        ("transformer", "830cd9681313"),
    ],
)
def test_existing_config_hashes_are_unchanged(name: str, expected: str) -> None:
    # Hashes measured on the unmodified code before the traisformer edits. Adding a default
    # key must not move them, so these values are hard-coded on purpose.
    cfg = yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    assert L.run_config_hash(L.resolve_config(cfg)) == expected


def test_shipped_traisformer_config_uses_token_selection() -> None:
    cfg = yaml.safe_load((CONFIG_DIR / "traisformer.yaml").read_text(encoding="utf-8"))
    resolved = L.resolve_config(cfg)
    assert resolved["model"]["name"] == "traisformer"
    assert resolved["select_metric"] == "val_nll"
    assert resolved["val_ade_windows"] == 4096
    assert resolved["lr"] == pytest.approx(6.0e-4)
    assert resolved["weight_decay"] == pytest.approx(0.1)


def test_traisformer_refuses_val_ade_selection() -> None:
    with pytest.raises(ValueError, match="val_ade is not allowed"):
        L.resolve_config(_cfg(select_metric="val_ade"))


def test_traisformer_defaults_selection_to_val_nll() -> None:
    cfg = _cfg()
    cfg.pop("select_metric", None)
    assert L.resolve_config(cfg)["select_metric"] == "val_nll"


def test_other_models_keep_val_ade_default() -> None:
    cfg = _cfg(model={"name": "gru_seq2seq", "kwargs": {}})
    assert L.resolve_config(cfg)["select_metric"] == "val_ade"


def test_token_loss_is_a_finite_scalar() -> None:
    torch.manual_seed(0)
    model = TrAISformer(emb_dims=(16, 16, 8, 8), n_layer=1, n_head=2, dropout=0.0)
    arrays = _synthetic()
    loss = model.loss(torch.as_tensor(arrays["X_seq"]), torch.as_tensor(arrays["Y"]))
    assert loss.dim() == 0
    assert bool(torch.isfinite(loss))
    loss.backward()


# Training


def test_smoke_train_reduces_loss_and_writes_outputs(tmp_path: Path, data_dir: Path) -> None:
    from aistraj.train.predict import load_model

    run = tmp_path / "run"
    summary = L.train(_cfg(data_dir, epochs=2), run)
    assert (run / "best.pt").exists()
    assert (run / "last.pt").exists()
    assert summary["epochs_completed"] == 2
    assert summary["best_metric_name"] == "val_nll"
    assert summary["params"] > 0
    losses = _train_losses(run)
    assert len(losses) == 2
    assert all(np.isfinite(losses))
    assert losses[1] < losses[0]

    model = load_model(run, which="best")
    arrays = {k: np.load(data_dir / "val_es.npz")[k] for k in ("X_seq", "X_static", "Y", "Y_cv")}
    with pytest.warns(UserWarning, match="sampling a TrAISformer on the CPU"):
        pred, ms = predict(model, arrays)
    n = len(arrays["X_seq"])
    assert pred.mu.shape == (n, 30, 2)
    assert pred.cov.shape == (n, 30, 2, 2)
    assert np.isfinite(pred.mu).all()
    assert np.isfinite(pred.cov).all()
    assert bool((np.linalg.eigvalsh(pred.cov) > 0).all())
    assert ms >= 0.0


def test_run_resumes_from_checkpoint_with_same_hash(tmp_path: Path, data_dir: Path) -> None:
    run = tmp_path / "run"
    first = L.train(_cfg(data_dir, epochs=1), run)
    second = L.train(_cfg(data_dir, epochs=2), run)
    assert second["resumed_from_epoch"] == 1
    assert second["config_hash"] == first["config_hash"]
    assert second["epochs_completed"] == 2
    assert len(_train_losses(run)) == 2


# Token validation and early stopping


def _tiny_token_model() -> TrAISformer:
    torch.manual_seed(0)
    return TrAISformer(emb_dims=(16, 16, 8, 8), n_layer=1, n_head=2, dropout=0.0)


def _token_loader(arrays: dict[str, np.ndarray], rows, batch_size: int):
    """A loader with the five fields the token trainer reads: x_seq, x_static, y, y_cv, tr."""
    fields = [torch.as_tensor(arrays[k][rows]) for k in ("X_seq", "X_static", "Y", "Y_cv")]
    fields.append(torch.zeros(fields[2].shape))  # target residual, unused by the token model
    return L.make_loader(TensorDataset(*fields), batch_size)


def test_evaluate_tokens_val_nll_is_the_mean_over_every_window() -> None:
    model = _tiny_token_model()
    arrays = _synthetic(n=7, seed=3)
    loader = _token_loader(arrays, slice(None), batch_size=3)  # batches of 3, 3 and 1
    subset = _token_loader(arrays, slice(0, 2), batch_size=3)
    metrics = L.evaluate_tokens(model, loader, subset)
    # Weighting each batch by its size gives the mean over all windows, not the mean of the
    # three batch means (which would weight the single last window as much as a full batch).
    with torch.no_grad():
        full = model.loss(torch.as_tensor(arrays["X_seq"]), torch.as_tensor(arrays["Y"])).item()
    assert metrics["val_nll"] == pytest.approx(full, rel=1e-5)


def test_evaluate_tokens_ade_is_greedy_on_the_subset_and_repeatable() -> None:
    model = _tiny_token_model()
    arrays = _synthetic(n=6, seed=4)
    loader = _token_loader(arrays, slice(None), batch_size=4)
    subset = _token_loader(arrays, slice(0, 2), batch_size=2)  # the first two windows only
    first = L.evaluate_tokens(model, loader, subset)
    second = L.evaluate_tokens(model, loader, subset)
    assert first == second  # argmax decoding without jitter: no randomness to differ

    x = torch.as_tensor(arrays["X_seq"][:2])
    y = torch.as_tensor(arrays["Y"][:2]).double()
    greedy = model.sample(x, n_samples=1, temperature=0.0, jitter=False)[0].double()
    err = torch.linalg.norm(greedy - y, dim=-1)  # (2 windows, 30 steps)
    assert first["val_ade"] == pytest.approx(float(err.mean()), rel=1e-5)
    assert first["ade10"] == pytest.approx(float(err[:, 9].mean()), rel=1e-5)
    assert first["ade30"] == pytest.approx(float(err[:, 29].mean()), rel=1e-5)


def test_early_stopping_stops_after_patience_and_keeps_the_min_val_nll_epoch(
    tmp_path: Path, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Scripted validation: the NLL improves, then worsens once. With patience 1 the run stops
    # after the first worse epoch, and best.pt must be the epoch with the lowest NLL (epoch 1).
    scripted = iter([3.0, 2.0, 2.5, 1.9, 1.0])
    subsets: list[list[int]] = []

    def fake_evaluate(model, loader, subset_loader):
        subsets.append(list(subset_loader.dataset.indices))
        nll = next(scripted)
        flat = {"val_mse": 1.0, "ade10": 1.0, "ade20": 1.0, "ade30": 1.0}
        return {"val_nll": nll, "val_ade": 100.0 * nll, **flat}

    monkeypatch.setattr(L, "evaluate_tokens", fake_evaluate)
    run = tmp_path / "run"
    summary = L.train(_cfg(data_dir, epochs=10, patience=1, val_ade_windows=2), run)

    assert summary["epochs_completed"] == 3
    assert summary["stop_reason"] == "patience"
    assert summary["best_epoch"] == 1
    assert summary["best_metric"] == pytest.approx(2.0)
    best = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    assert best["epoch"] == 1
    assert best["metrics"]["val_nll"] == pytest.approx(2.0)
    # The ADE subset is the first val_ade_windows validation windows, in the same order each epoch.
    assert subsets == [[0, 1]] * 3


# Prediction


def test_predict_warns_when_the_token_model_samples_on_cpu() -> None:
    model = _tiny_token_model()
    with pytest.warns(UserWarning, match="sampling a TrAISformer on the CPU"):
        pred, _ = predict(model, _synthetic(n=2))
    assert pred.mu.shape == (2, 30, 2)


def test_predict_refuses_mc_dropout_for_token_model() -> None:
    torch.manual_seed(0)
    model = TrAISformer(emb_dims=(16, 16, 8, 8), n_layer=1, n_head=2, dropout=0.0)
    with pytest.raises(ValueError, match="mc_samples must be 0"):
        predict(model, _synthetic(), mc_samples=2)


def test_predict_with_samples_orders_oracle_errors() -> None:
    torch.manual_seed(0)
    model = TrAISformer(emb_dims=(16, 16, 8, 8), n_layer=1, n_head=2, dropout=0.0)
    arrays = _synthetic()
    pred, ms, best_step, best_traj = predict_with_samples(model, arrays, n_samples=8, seed=3)
    n = len(arrays["X_seq"])
    assert pred.mu.shape == (n, 30, 2)
    assert pred.cov.shape == (n, 30, 2, 2)
    assert best_step.shape == (n, 30)
    assert best_traj.shape == (n, 30)
    assert best_step.dtype == np.float32
    assert np.isfinite(best_step).all()
    assert np.isfinite(best_traj).all()
    assert ms >= 0.0
    # The per-step oracle takes the minimum over samples, so it can never exceed the error of
    # any single sample, including the one chosen for the whole-trajectory measure.
    assert (best_step <= best_traj + 1e-6).all()


def test_predict_with_samples_is_repeatable_for_a_seed() -> None:
    torch.manual_seed(0)
    model = TrAISformer(emb_dims=(16, 16, 8, 8), n_layer=1, n_head=2, dropout=0.0)
    arrays = _synthetic()
    first = predict_with_samples(model, arrays, n_samples=4, seed=11)
    second = predict_with_samples(model, arrays, n_samples=4, seed=11)
    np.testing.assert_array_equal(first[0].mu, second[0].mu)
    np.testing.assert_array_equal(first[0].cov, second[0].cov)
    np.testing.assert_array_equal(first[2], second[2])
    np.testing.assert_array_equal(first[3], second[3])


def test_predict_delegates_to_sampling_for_token_model() -> None:
    torch.manual_seed(0)
    model = TrAISformer(emb_dims=(16, 16, 8, 8), n_layer=1, n_head=2, dropout=0.0)
    with pytest.warns(UserWarning, match="sampling a TrAISformer on the CPU"):
        pred, ms = predict(model, _synthetic())
    assert pred.mu.shape == (6, 30, 2)
    assert np.isfinite(pred.mu).all()
    assert ms >= 0.0
