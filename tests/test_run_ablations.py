"""Tests for the ablation runner: run order, skipping finished runs and failure handling.

The trainer itself is replaced by a fake ``execute`` that writes the summary a finished run
would have, so these tests run in milliseconds and write only under ``tmp_path``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_ablations.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_ablations", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = _load_runner()


def _write(directory: Path, file_name: str, cfg: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / file_name
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


@pytest.fixture
def configs(tmp_path) -> list[Path]:
    """Three configs. The transfer fine-tune sorts first but must run after its pretraining."""
    d = tmp_path / "configs"
    _write(
        d,
        "a_transfer_finetune.yaml",
        {"name": "abl_transfer_finetune", "init_from": "runs/abl_transfer_pretrain/best.pt"},
    )
    _write(d, "b_reference.yaml", {"name": "abl_reference"})
    _write(d, "z_transfer_pretrain.yaml", {"name": "abl_transfer_pretrain"})
    return sorted(d.glob("*.yaml"))


def test_load_config_requires_the_abl_prefix(tmp_path) -> None:
    path = _write(tmp_path, "x.yaml", {"name": "reference"})
    with pytest.raises(ValueError, match="abl_"):
        runner.load_config(path)


def test_dependencies_run_first_and_only_pulls_them_in(configs) -> None:
    names = [runner.load_config(p)["name"] for p in runner.ordered_configs(configs)]
    assert names.index("abl_transfer_pretrain") < names.index("abl_transfer_finetune")
    only = [
        runner.load_config(p)["name"]
        for p in runner.ordered_configs(configs, ["transfer_finetune"])
    ]
    assert only == ["abl_transfer_pretrain", "abl_transfer_finetune"]
    with pytest.raises(ValueError, match="no ablation config"):
        runner.ordered_configs(configs, ["missing"])


def test_run_all_trains_then_skips_finished_runs(configs, tmp_path) -> None:
    runs = tmp_path / "runs"
    calls: list[str] = []

    def fake_execute(config_path, run_dir, data_dir, log_path):
        calls.append(run_dir.name)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "summary.json").write_text("{}", encoding="utf-8")
        return 0

    original = runner.execute
    runner.execute = fake_execute
    try:
        order = runner.ordered_configs(configs)
        first = runner.run_all(order, data_dir=tmp_path, runs_dir=runs)
        assert set(first.values()) == {"trained"}
        second = runner.run_all(order, data_dir=tmp_path, runs_dir=runs)
        assert set(second.values()) == {"done"}
    finally:
        runner.execute = original
    assert calls == ["abl_transfer_pretrain", "abl_transfer_finetune", "abl_reference"]


def test_a_failed_run_stops_the_sequence(configs, tmp_path) -> None:
    runs = tmp_path / "runs"
    calls: list[str] = []

    def failing_execute(config_path, run_dir, data_dir, log_path):
        calls.append(run_dir.name)
        return 3

    original = runner.execute
    runner.execute = failing_execute
    try:
        status = runner.run_all(runner.ordered_configs(configs), data_dir=tmp_path, runs_dir=runs)
    finally:
        runner.execute = original
    assert status == {"abl_transfer_pretrain": "failed"}
    assert calls == ["abl_transfer_pretrain"]


def test_dry_run_trains_nothing(configs, tmp_path) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("dry run must not train")

    original = runner.execute
    runner.execute = boom
    try:
        status = runner.run_all(
            runner.ordered_configs(configs),
            data_dir=tmp_path,
            runs_dir=tmp_path / "runs",
            dry_run=True,
        )
    finally:
        runner.execute = original
    assert set(status.values()) == {"planned"}
