"""Tests for the training framework: datasets, the resumable loop and prediction."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from aistraj.data.windows import save_windows_npz
from aistraj.models import heads
from aistraj.models.seq2seq import RNNSeq2Seq
from aistraj.train import loop as L
from aistraj.train.data import WindowDataset, make_loader
from aistraj.train.predict import load_model, predict


def _synthetic_arrays(n: int = 64, seed: int = 0, h: int = 30, t: int = 30) -> dict:
    gen = np.random.default_rng(seed)
    x_seq = gen.normal(size=(n, h, 6)).astype(np.float32)
    x_static = gen.normal(size=(n, 10)).astype(np.float32)
    y_cv = np.zeros((n, t, 2), dtype=np.float32)
    y_cv[:, :, 0] = gen.uniform(0, 3000, size=(n, 1)) * np.arange(1, t + 1)
    y = y_cv + gen.normal(scale=20.0, size=(n, t, 2)).astype(np.float32)
    groups = np.array(["cargo", "tanker", "fishing", "cargo"] * (n // 4), dtype=object)
    return {
        "X_seq": x_seq,
        "X_static": x_static,
        "Y": y.astype(np.float32),
        "Y_cv": y_cv,
        "ship_group": groups,
    }


def test_dataset_shapes_and_target_residual() -> None:
    arrays = _synthetic_arrays()
    ds = WindowDataset(arrays)
    assert len(ds) == 64
    x_seq, x_static, y, y_cv, resid = ds[0]
    assert x_seq.shape == (30, 6)
    assert x_static.shape == (10,)
    assert y.shape == y_cv.shape == resid.shape == (30, 2)
    assert torch.allclose(resid, (y - y_cv) / 100.0)


def test_history_min_keeps_last_steps() -> None:
    arrays = _synthetic_arrays()
    ds = WindowDataset(arrays, history_min=10)
    assert ds.x_seq.shape == (64, 10, 6)
    assert torch.allclose(ds.x_seq[0], torch.as_tensor(arrays["X_seq"][0, -10:]))
    with pytest.raises(ValueError):
        WindowDataset(arrays, history_min=31)


def test_max_windows_is_seeded_and_sorted() -> None:
    arrays = _synthetic_arrays()
    a = WindowDataset(arrays, max_windows=10, seed=3)
    b = WindowDataset(arrays, max_windows=10, seed=3)
    c = WindowDataset(arrays, max_windows=10, seed=4)
    assert len(a) == 10
    assert torch.equal(a.x_seq, b.x_seq)
    assert not torch.equal(a.x_seq, c.x_seq)


def test_ship_groups_filter() -> None:
    ds = WindowDataset(_synthetic_arrays(), ship_groups=["tanker"])
    assert len(ds) == 16
    with pytest.raises(ValueError):
        WindowDataset(
            {k: v for k, v in _synthetic_arrays().items() if k != "ship_group"},
            ship_groups=["tanker"],
        )


def test_train_fraction_is_seeded_and_applied_after_ship_groups() -> None:
    arrays = _synthetic_arrays()  # 32 cargo, 16 tanker, 16 fishing: 48 cargo+tanker
    a = WindowDataset(arrays, ship_groups=["cargo", "tanker"], train_fraction=0.5, seed=3)
    b = WindowDataset(arrays, ship_groups=["cargo", "tanker"], train_fraction=0.5, seed=3)
    c = WindowDataset(arrays, ship_groups=["cargo", "tanker"], train_fraction=0.5, seed=4)
    assert len(a) == 24
    assert torch.equal(a.x_seq, b.x_seq)
    assert not torch.equal(a.x_seq, c.x_seq)
    assert len(WindowDataset(arrays, train_fraction=1.0)) == 64
    with pytest.raises(ValueError, match="train_fraction"):
        WindowDataset(arrays, train_fraction=0.0)


def test_train_fraction_is_hashed_only_once_set() -> None:
    base = {"name": "a", "data_dir": "d", "model": {"name": "m"}}
    unset = L.run_config_hash(L.resolve_config(base))
    # An earlier config (no train_fraction key) keeps the hash it had before the key existed.
    legacy = {
        k: v
        for k, v in L.resolve_config(base).items()
        if k not in ("train_fraction", "init_from", "mdn_point")
    }
    legacy_hash = hashlib.sha256(
        json.dumps(
            {k: v for k, v in legacy.items() if k not in L.RUN_CONTROL_KEYS}, sort_keys=True
        ).encode()
    ).hexdigest()[:12]
    assert unset == legacy_hash
    assert L.run_config_hash(L.resolve_config(dict(base, train_fraction=0.1))) != unset


def test_init_from_starts_from_checkpoint_weights(tmp_path) -> None:
    data = _write_splits(tmp_path / "data")
    pre = tmp_path / "runs" / "pre"
    L.train(_cfg(data, name="pre", epochs=1), pre, build_fn=build_dummy)
    pretrained = torch.load(pre / "best.pt", weights_only=False)["model"]
    built: list[nn.Module] = []

    def build(model_cfg):
        model = build_dummy(model_cfg)
        built.append(model)
        return model

    # lr 0 keeps the weights at their starting values, so the final weights show the start.
    summary = L.train(
        _cfg(data, name="ft", epochs=1, lr=0.0, init_from=str(pre / "best.pt")),
        tmp_path / "runs" / "ft",
        build_fn=build,
    )
    for key, value in built[0].state_dict().items():
        assert torch.equal(value, pretrained[key]), key
    assert summary["init_from"] == str(pre / "best.pt")


def test_init_from_rejects_a_mismatched_architecture(tmp_path) -> None:
    data = _write_splits(tmp_path / "data")
    L.train(
        _cfg(data, name="pre", model={"name": "dummy", "kwargs": {"hidden": 8}}),
        tmp_path / "runs" / "pre",
        build_fn=build_dummy,
    )
    with pytest.raises(RuntimeError, match="size mismatch"):
        L.train(
            _cfg(data, name="ft", init_from=str(tmp_path / "runs" / "pre" / "best.pt")),
            tmp_path / "runs" / "ft",
            build_fn=build_dummy,
        )


def test_init_from_is_hashed_only_once_set() -> None:
    base = L.resolve_config({"data_dir": "d", "model": {"name": "m"}})
    assert L.run_config_hash(dict(base, init_from="runs/a/best.pt")) != L.run_config_hash(base)


def test_dataset_loads_from_npz(tmp_path) -> None:
    path = tmp_path / "train.npz"
    save_windows_npz(str(path), _synthetic_arrays())
    ds = WindowDataset(path)
    assert len(ds) == 64


def test_loader_batches_and_generator_controls_order() -> None:
    ds = WindowDataset(_synthetic_arrays())
    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    first = [b[0] for b in make_loader(ds, 16, shuffle=True, generator=g1)]
    second = [b[0] for b in make_loader(ds, 16, shuffle=True, generator=g2)]
    assert [b.shape[0] for b in first] == [16, 16, 16, 16]
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


# --- training loop -----------------------------------------------------------------------


class DummySeq(nn.Module):
    """Small model that satisfies the architecture contract: GRU encoder, Linear head."""

    def __init__(self, hidden: int = 16, horizon: int = 30, dropout: float = 0.1) -> None:
        super().__init__()
        self.horizon = horizon
        self.gru = nn.GRU(6, hidden, batch_first=True)
        self.static = nn.Linear(10, hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, horizon * 5)

    def forward(self, x_seq, x_static, target_resid=None, teacher_forcing=0.0):
        _, h = self.gru(x_seq)
        z = self.drop(torch.tanh(h[-1] + self.static(x_static)))
        return self.head(z).view(-1, self.horizon, 5)


def build_dummy(model_cfg):
    return DummySeq(**model_cfg["kwargs"])


def _with_offset(n: int, seed: int, offset_m: float) -> dict:
    """Synthetic split whose targets sit a constant ``offset_m`` metres from constant velocity."""
    arrays = _synthetic_arrays(n=n, seed=seed)
    arrays["Y"] = arrays["Y_cv"] + np.array([offset_m, 0.0], dtype=np.float32)
    return arrays


def _write_splits(root: Path, offset_m: float = 0.0, n: int = 64) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    save_windows_npz(str(root / "train.npz"), _with_offset(n, 0, offset_m))
    save_windows_npz(str(root / "val_es.npz"), _with_offset(n, 1, offset_m))
    return root


def _cfg(data_dir: Path, **overrides) -> dict:
    cfg = {
        "name": "tiny",
        "seed": 0,
        "threads": 1,
        "data_dir": str(data_dir),
        "model": {"name": "dummy", "kwargs": {"hidden": 16}},
        "batch_size": 16,
        "lr": 1e-2,
        "epochs": 2,
        "patience": 50,
        "warmup_mse_epochs": 0,
        "loss": "nll",
        "tf_start": 0.5,
        "tf_decay_epochs": 2,
        "max_minutes": 5,
    }
    cfg.update(overrides)
    return cfg


def _rows(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def test_train_writes_all_outputs(tmp_path) -> None:
    data = _write_splits(tmp_path / "data")
    out = tmp_path / "runs" / "tiny"
    summary = L.train(_cfg(data), out, build_fn=build_dummy)
    assert len(_rows(out / "metrics.csv")) == 2
    for name in ("best.pt", "last.pt", "summary.json"):
        assert (out / name).exists()
    saved = json.loads((out / "summary.json").read_text())
    assert saved["params"] == summary["params"] > 0
    assert saved["stop_reason"] == "completed"
    assert saved["epochs_completed"] == 2
    ckpt = torch.load(out / "best.pt", weights_only=False)
    assert ckpt["config_hash"] == L.run_config_hash(L.resolve_config(_cfg(data)))
    assert set(ckpt) >= {"model", "cfg", "epoch", "metrics", "config_hash"}


def test_val_loss_decreases_on_easy_task(tmp_path) -> None:
    data = _write_splits(tmp_path / "data", offset_m=30.0, n=128)
    out = tmp_path / "runs" / "easy"
    L.train(_cfg(data, epochs=6, lr=2e-2), out, build_fn=build_dummy)
    rows = _rows(out / "metrics.csv")
    first, last = float(rows[0]["val_nll"]), float(rows[-1]["val_nll"])
    assert last < first
    assert float(rows[-1]["val_ade"]) < float(rows[0]["val_ade"])


def test_resume_continues_from_last_checkpoint(tmp_path) -> None:
    data = _write_splits(tmp_path / "data")
    out = tmp_path / "runs" / "tiny"
    L.train(_cfg(data, epochs=1), out, build_fn=build_dummy)
    first_row = _rows(out / "metrics.csv")[0]
    summary = L.train(_cfg(data, epochs=2), out, build_fn=build_dummy)
    rows = _rows(out / "metrics.csv")
    assert [int(r["epoch"]) for r in rows] == [0, 1]
    assert rows[0] == first_row  # epoch 0 was not re-run
    assert summary["resumed_from_epoch"] == 1


def test_resume_drops_rows_of_an_interrupted_epoch(tmp_path) -> None:
    data = _write_splits(tmp_path / "data")
    out = tmp_path / "runs" / "tiny"
    L.train(_cfg(data, epochs=1), out, build_fn=build_dummy)
    stray = _rows(out / "metrics.csv")[0] | {"epoch": "1", "train_loss": "999"}
    with (out / "metrics.csv").open("a", newline="") as fh:
        csv.DictWriter(fh, fieldnames=list(stray)).writerow(stray)
    L.train(_cfg(data, epochs=2), out, build_fn=build_dummy)
    rows = _rows(out / "metrics.csv")
    assert [int(r["epoch"]) for r in rows] == [0, 1]
    assert rows[1]["train_loss"] != "999"


def test_resume_refuses_a_changed_config(tmp_path) -> None:
    data = _write_splits(tmp_path / "data")
    out = tmp_path / "runs" / "tiny"
    L.train(_cfg(data, epochs=1), out, build_fn=build_dummy)
    with pytest.raises(RuntimeError, match="config"):
        L.train(_cfg(data, epochs=2, lr=3e-3), out, build_fn=build_dummy)


def test_time_budget_zero_stops_before_any_epoch(tmp_path) -> None:
    data = _write_splits(tmp_path / "data")
    summary = L.train(_cfg(data, max_minutes=0), tmp_path / "r", build_fn=build_dummy)
    assert summary["stop_reason"] == "time_budget"
    assert summary["epochs_completed"] == 0


def test_run_config_hash_ignores_run_control_keys() -> None:
    base = L.resolve_config({"name": "a", "data_dir": "d", "model": {"name": "m"}})
    other = L.resolve_config(
        {
            "name": "b",
            "epochs": 99,
            "max_minutes": 1,
            "threads": 2,
            "data_dir": "d",
            "model": {"name": "m"},
        }
    )
    assert L.run_config_hash(base) == L.run_config_hash(other)
    changed = L.resolve_config({"data_dir": "d", "model": {"name": "m", "kwargs": {"h": 1}}})
    assert L.run_config_hash(base) != L.run_config_hash(changed)


def test_resolve_config_rejects_unknown_keys_and_bad_loss() -> None:
    with pytest.raises(ValueError):
        L.resolve_config({"data_dir": "d", "model": {"name": "m"}, "lrr": 1})
    with pytest.raises(ValueError):
        L.resolve_config({"data_dir": "d", "model": {"name": "m"}, "loss": "l3"})


def test_select_metric_defaults_to_val_ade_and_rejects_unknown() -> None:
    cfg = L.resolve_config({"data_dir": "d", "model": {"name": "m"}})
    assert cfg["select_metric"] == "val_ade"
    with pytest.raises(ValueError):
        L.resolve_config({"data_dir": "d", "model": {"name": "m"}, "select_metric": "val_mse"})


def test_best_epoch_follows_select_metric(tmp_path) -> None:
    # With the NLL loss the default selection is val_ade, so the best epoch is the one with
    # the lowest ADE in metrics.csv, not the lowest NLL.
    data = _write_splits(tmp_path / "data")
    out = tmp_path / "runs" / "select"
    summary = L.train(_cfg(data, epochs=3), out, build_fn=build_dummy)
    assert summary["best_metric_name"] == "val_ade"
    ades = [float(r["val_ade"]) for r in _rows(out / "metrics.csv")]
    assert summary["best_metric"] == pytest.approx(min(ades))
    assert summary["best_epoch"] == ades.index(min(ades))


def test_input_stats_come_from_train_split_only(tmp_path) -> None:
    # Validation inputs are shifted far from train. The stored statistics must match the
    # train split exactly and must not move towards validation.
    data = tmp_path / "data"
    data.mkdir()
    train_arr = _with_offset(64, 0, 0.0)
    val_arr = _with_offset(64, 1, 0.0)
    val_arr["X_seq"] = val_arr["X_seq"] + 50.0
    save_windows_npz(str(data / "train.npz"), train_arr)
    save_windows_npz(str(data / "val_es.npz"), val_arr)
    out = tmp_path / "runs" / "stats"
    L.train(
        _cfg(data, epochs=1),
        out,
        build_fn=lambda mc: RNNSeq2Seq(hidden=8, layers=1),
    )
    model = L.load_model(out, "best", build_fn=lambda mc: RNNSeq2Seq(hidden=8, layers=1))
    seq = train_arr["X_seq"].reshape(-1, 6).astype(np.float64)
    assert torch.allclose(model.seq_mean, torch.tensor(seq.mean(0), dtype=torch.float32), atol=1e-5)
    assert torch.allclose(model.seq_std, torch.tensor(seq.std(0), dtype=torch.float32), atol=1e-5)
    assert float(model.seq_mean.abs().max()) < 1.0  # would be near 50 if val leaked in


def test_standardisation_is_applied_identically_at_predict() -> None:
    torch.manual_seed(0)
    model = RNNSeq2Seq(hidden=8, layers=1, dropout=0.0)
    model.set_input_stats(
        torch.full((6,), 3.0),
        torch.full((6,), 2.0),
        torch.full((10,), -1.0),
        torch.full((10,), 4.0),
    )
    model.eval()
    x_seq, x_static = torch.randn(4, 30, 6) * 2 + 3, torch.randn(4, 10) * 4 - 1
    raw_out = model(x_seq, x_static)
    # Feeding already-standardised inputs into an identity-stats model gives the same output.
    twin = RNNSeq2Seq(hidden=8, layers=1, dropout=0.0)
    twin.load_state_dict(model.state_dict())
    twin.set_input_stats(torch.zeros(6), torch.ones(6), torch.zeros(10), torch.ones(10))
    z_seq, z_static = (x_seq - 3.0) / 2.0, (x_static + 1.0) / 4.0
    assert torch.allclose(raw_out, twin(z_seq, z_static), atol=1e-5)


def test_schedules() -> None:
    assert L.lr_at(0, 100, 10, 1.0) == pytest.approx(0.1)
    assert L.lr_at(9, 100, 10, 1.0) == pytest.approx(1.0)
    assert L.lr_at(55, 100, 10, 1.0) == pytest.approx(0.5, abs=0.02)
    assert L.lr_at(100, 100, 10, 1.0) == pytest.approx(0.0, abs=1e-9)
    cfg = {"tf_start": 0.5, "tf_decay_epochs": 10, "warmup_mse_epochs": 2, "loss": "nll"}
    assert L.teacher_forcing_ratio(cfg, 0) == pytest.approx(0.5)
    assert L.teacher_forcing_ratio(cfg, 5) == pytest.approx(0.25)
    assert L.teacher_forcing_ratio(cfg, 10) == 0.0
    assert [L.loss_kind_for_epoch(cfg, e) for e in range(3)] == ["mse", "mse", "nll"]


# --- device ---------------------------------------------------------------------------------


def _no_cuda(monkeypatch) -> None:
    """Pretend CUDA is absent, so ``auto`` resolves to CPU on any host."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_resolve_device_maps_specs(monkeypatch) -> None:
    _no_cuda(monkeypatch)
    assert L.resolve_device("auto") == torch.device("cpu")
    assert L.resolve_device("cpu") == torch.device("cpu")
    with pytest.raises(RuntimeError, match="cuda"):
        L.resolve_device("cuda")
    with pytest.raises(RuntimeError, match="cuda"):
        L.resolve_device("cuda:0")
    with pytest.raises(ValueError):
        L.resolve_device("mps")


def test_resolve_config_validates_device_spelling() -> None:
    base = {"data_dir": "d", "model": {"name": "m"}}
    assert L.resolve_config(base)["device"] == "auto"
    assert L.resolve_config(base | {"device": "cuda:1"})["device"] == "cuda:1"
    with pytest.raises(ValueError, match="device"):
        L.resolve_config(base | {"device": "gpu"})


def test_device_is_not_part_of_the_config_hash() -> None:
    base = L.resolve_config({"data_dir": "d", "model": {"name": "m"}})
    on_gpu = L.resolve_config({"data_dir": "d", "model": {"name": "m"}, "device": "cuda"})
    assert L.run_config_hash(base) == L.run_config_hash(on_gpu)


def test_cuda_request_fails_loudly_without_cuda(tmp_path, monkeypatch) -> None:
    _no_cuda(monkeypatch)
    data = _write_splits(tmp_path / "data")
    with pytest.raises(RuntimeError, match="cuda"):
        L.train(_cfg(data, device="cuda"), tmp_path / "runs" / "nocuda", build_fn=build_dummy)


def test_cpu_and_auto_train_to_the_same_loss(tmp_path, monkeypatch) -> None:
    _no_cuda(monkeypatch)
    data = _write_splits(tmp_path / "data", n=64)
    runs = {}
    for spec in ("cpu", "auto"):
        out = tmp_path / "runs" / spec
        summary = L.train(_cfg(data, device=spec, epochs=1), out, build_fn=build_dummy)
        assert summary["device"] == "cpu"
        runs[spec] = _rows(out / "metrics.csv")[0]
    for column in ("train_loss", "val_nll", "val_mse", "val_ade"):
        assert runs["cpu"][column] == runs["auto"][column], column


def test_checkpoints_are_loaded_with_map_location_cpu(tmp_path, monkeypatch) -> None:
    data = _write_splits(tmp_path / "data")
    out = tmp_path / "runs" / "tiny"
    L.train(_cfg(data, epochs=1), out, build_fn=build_dummy)
    seen: list[object] = []
    real_load = torch.load

    def spy(*args, **kwargs):
        seen.append(kwargs.get("map_location"))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy)
    L.train(_cfg(data, epochs=2), out, build_fn=build_dummy)  # resumes from last.pt
    loaded = load_model(out, "last", build_fn=build_dummy)
    assert seen and all(m == "cpu" for m in seen)
    assert all(p.device.type == "cpu" for p in loaded.parameters())


def test_mc_dropout_works_across_several_batches() -> None:
    """Regression: the second and later MC batches used to be cast to float64 and crashed."""
    arrays = _synthetic_arrays(n=20)
    model = _dummy_model(dropout=0.3)
    pred, _ = predict(model, arrays, batch_size=7, mc_samples=3)
    assert pred.mu.shape == (20, 30, 2)
    assert np.isfinite(pred.cov).all()


def test_predict_and_load_model_device_argument(tmp_path, monkeypatch) -> None:
    _no_cuda(monkeypatch)
    arrays = _synthetic_arrays(n=20)
    model = _dummy_model(dropout=0.3)
    default, _ = predict(model, arrays)
    on_auto, _ = predict(model, arrays, batch_size=7, device="auto")
    # Batch size changes the float32 reduction order (BLAS), so allow 1e-3 m of noise.
    np.testing.assert_allclose(default.mu, on_auto.mu, rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(default.cov, on_auto.cov, rtol=1e-5, atol=1e-3)
    with pytest.raises(RuntimeError, match="cuda"):
        predict(model, arrays, device="cuda")

    data = _write_splits(tmp_path / "data")
    out = tmp_path / "runs" / "tiny"
    L.train(_cfg(data, epochs=1), out, build_fn=build_dummy)
    loaded = load_model(out, "best", build_fn=build_dummy, device="auto")
    assert all(p.device.type == "cpu" for p in loaded.parameters())


# --- prediction ----------------------------------------------------------------------------


def _dummy_model(dropout: float = 0.0, seed: int = 0) -> DummySeq:
    torch.manual_seed(seed)
    return DummySeq(hidden=8, dropout=dropout)


def test_predict_shapes_and_positive_definite_cov() -> None:
    data = WindowDataset(_synthetic_arrays(n=50))
    pred, ms = predict(_dummy_model(), data, batch_size=16)
    assert pred.mu.shape == (50, 30, 2) and pred.mu.dtype == np.float64
    assert pred.cov.shape == (50, 30, 2, 2)
    assert np.all(np.linalg.eigvalsh(pred.cov) > 0)
    assert ms >= 0.0


def test_predict_accepts_arrays_and_is_deterministic_in_eval() -> None:
    arrays = _synthetic_arrays(n=20)
    model = _dummy_model(dropout=0.3)
    a, _ = predict(model, arrays)
    b, _ = predict(model, arrays, batch_size=7)
    # Batch size changes the float32 reduction order (BLAS), so allow 1e-3 m of noise.
    np.testing.assert_allclose(a.mu, b.mu, rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(a.cov, b.cov, rtol=1e-5, atol=1e-3)


def test_mc_dropout_matches_moment_matching_reference() -> None:
    arrays = _synthetic_arrays(n=12)
    data = WindowDataset(arrays)
    model = _dummy_model(dropout=0.3)
    samples = 8

    torch.manual_seed(5)
    model.train()
    mus, covs = [], []
    with torch.no_grad():
        for _ in range(samples):
            mu, sigma, rho = heads.gaussian_from_raw(model(data.x_seq, data.x_static), data.y_cv)
            mus.append(mu.double())
            covs.append(heads.cov_from(sigma, rho).double())
    mu_stack = torch.stack(mus)
    mu_ref = mu_stack.mean(0)
    dev = mu_stack - mu_ref
    cov_ref = torch.stack(covs).mean(0) + (dev.unsqueeze(-1) * dev.unsqueeze(-2)).mean(0)

    torch.manual_seed(5)
    pred, _ = predict(model, data, mc_samples=samples)
    assert np.allclose(pred.mu, mu_ref.numpy())
    assert np.allclose(pred.cov, cov_ref.numpy())
    assert np.all(np.linalg.eigvalsh(pred.cov) > 0)
    # The spread term is non-negative, so the trace is at least the mean per-sample trace.
    mean_sample_trace = torch.stack(covs).mean(0).diagonal(dim1=-2, dim2=-1).sum(-1)
    assert torch.all(
        torch.as_tensor(np.trace(pred.cov, axis1=-2, axis2=-1)) >= mean_sample_trace - 1e-9
    )


def test_load_model_roundtrip(tmp_path) -> None:
    data = _write_splits(tmp_path / "data")
    out = tmp_path / "runs" / "tiny"
    L.train(_cfg(data, epochs=1), out, build_fn=build_dummy)
    loaded = load_model(out, "last", build_fn=build_dummy)
    ckpt = torch.load(out / "last.pt", weights_only=False)
    for name, tensor in loaded.state_dict().items():
        assert torch.equal(tensor, ckpt["model"][name])
    assert not loaded.training


# --- real model configs --------------------------------------------------------------------

REPO = Path(__file__).resolve().parents[1]
MODEL_CONFIGS = ("gru", "lstm", "transformer", "smoke")


@pytest.mark.parametrize("config_name", MODEL_CONFIGS)
def test_model_config_trains_one_epoch_with_real_model(tmp_path, config_name) -> None:
    """Each shipped config builds its registered model and completes one training epoch."""
    data = _write_splits(tmp_path / "data", n=128)
    cfg = yaml.safe_load((REPO / "configs" / "models" / f"{config_name}.yaml").read_text())
    cfg.update(
        {
            "name": f"cfg_{config_name}",
            "data_dir": str(data),
            "threads": 1,
            "epochs": 1,
            "max_windows": 64,
            "batch_size": 16,
            "warmup_mse_epochs": 0,
            "max_minutes": 5,
        }
    )
    summary = L.train(cfg, tmp_path / "runs" / config_name)
    assert summary["epochs_completed"] == 1
    assert summary["params"] > 0
    assert summary["train_windows"] == 64
    assert summary["best_epoch"] == 0
    assert np.isfinite(summary["best_metric"])
    print(
        f"{config_name}: params={summary['params']} "
        f"sec_per_epoch={summary['seconds_per_epoch_mean']:.3f}"
    )


# --- robust losses (ADR 0021) -----------------------------------------------------------------


def test_batch_loss_robust_kinds_do_not_move_mean_through_sigma() -> None:
    gen = torch.Generator().manual_seed(0)
    raw = torch.randn(4, 5, 5, generator=gen, requires_grad=True)
    y_cv = torch.zeros(4, 5, 2)
    y = torch.randn(4, 5, 2, generator=gen) * 300.0
    cfg = L.resolve_config({"data_dir": "d", "model": {"name": "m"}})
    for kind in L.ROBUST_LOSSES:
        # With sigma_weight 0 only the mean loss remains, so sigma and rho get no gradient.
        mean_only = dict(cfg, sigma_weight=0.0)
        raw.grad = None
        L.batch_loss(raw, y_cv, y, kind, mean_only).backward()
        assert raw.grad[..., :2].abs().sum() > 0
        assert raw.grad[..., 2:].abs().sum() == 0
        # With the default weight sigma and rho are trained, and the mean gradient is unchanged
        # because the NLL term sees a detached mean.
        mean_grad = raw.grad[..., :2].clone()
        raw.grad = None
        L.batch_loss(raw, y_cv, y, kind, cfg).backward()
        assert raw.grad[..., 2:].abs().sum() > 0
        assert torch.allclose(raw.grad[..., :2], mean_grad)


def test_robust_loss_names_are_valid_and_train(tmp_path) -> None:
    data = _write_splits(tmp_path / "data")
    for kind in L.ROBUST_LOSSES:
        out = tmp_path / "runs" / kind
        summary = L.train(_cfg(data, name=kind, loss=kind), out, build_fn=build_dummy)
        assert summary["epochs_completed"] == 2
        rows = _rows(out / "metrics.csv")
        assert {r["loss_kind"] for r in rows} == {kind}


@pytest.mark.parametrize("config_name", ["gru", "lstm", "transformer"])
def test_default_model_configs_use_a_robust_loss(config_name) -> None:
    raw = yaml.safe_load((REPO / "configs" / "models" / f"{config_name}.yaml").read_text())
    cfg = L.resolve_config(raw)
    assert cfg["loss"] in L.ROBUST_LOSSES
    assert cfg["warmup_mse_epochs"] == 0
    assert cfg["tf_start"] == 0.0
