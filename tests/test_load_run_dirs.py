"""Run directories with a TCN and a GRU mixture head load into the plots and predict.

The checkpoints are small models with random weights, written in the format of ``train.loop``:
``{"cfg": {"model": {"name", "kwargs"}}, "model": state_dict}`` in ``best.pt``. Loading goes
through ``load_model`` and the model registry, as it does for real runs.
"""

from __future__ import annotations

import numpy as np
import torch

from aistraj.models.registry import build_model
from aistraj.train.predict import predict
from aistraj.viz.demo import load_run_dirs, model_family

HORIZON = 30
HISTORY = 30
N = 4


def _write_run(run_dir, name: str, kwargs: dict) -> None:
    run_dir.mkdir(parents=True)
    torch.manual_seed(0)
    model = build_model(name, **kwargs)
    torch.save(
        {"cfg": {"model": {"name": name, "kwargs": kwargs}}, "model": model.state_dict()},
        run_dir / "best.pt",
    )


def _data() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {
        "X_seq": rng.normal(size=(N, HISTORY, 6)).astype(np.float32),
        "X_static": rng.normal(size=(N, 10)).astype(np.float32),
        "Y_cv": rng.normal(size=(N, HORIZON, 2)).astype(np.float32),
    }


def test_tcn_and_gru_mdn_run_dirs_load_and_predict(tmp_path):
    _write_run(tmp_path / "tcn_s0", "tcn", {"channels": 8, "horizon": HORIZON})
    _write_run(
        tmp_path / "gru_mdn_s0",
        "gru_seq2seq",
        {"hidden": 8, "layers": 1, "horizon": HORIZON, "head": "mdn"},
    )

    report = load_run_dirs([tmp_path / "tcn_s0", tmp_path / "gru_mdn_s0"])

    assert report.messages == []
    assert set(report.run_models) == {"tcn", "gru_mdn"}
    data = _data()
    for key in ("tcn", "gru_mdn"):
        model = report.run_models[key]
        assert model_family(model) == key
        pred, ms = predict(model, data)
        assert pred.mu.shape == (N, HORIZON, 2)
        assert pred.cov.shape == (N, HORIZON, 2, 2)
        assert np.all(np.isfinite(pred.mu))
        assert ms >= 0.0


def test_lstm_with_mixture_head_is_reported_not_drawn(tmp_path):
    _write_run(
        tmp_path / "lstm_mdn",
        "lstm_seq2seq",
        {"hidden": 8, "layers": 1, "horizon": HORIZON, "head": "mdn"},
    )
    report = load_run_dirs([tmp_path / "lstm_mdn"])
    assert report.run_models == {}
    assert any("unknown architecture" in m for m in report.messages)
