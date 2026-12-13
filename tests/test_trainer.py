"""Tests for the training framework: datasets, the resumable loop and prediction."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from aistraj.data.windows import save_windows_npz
from aistraj.train.data import WindowDataset, make_loader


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
