"""Unit tests for the pure logic of scripts/modal_train.py. Nothing here contacts Modal."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("modal")

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "modal_train.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("modal_train_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


m = _load_module()


def test_parse_sets_splits_on_semicolons_and_skips_blanks():
    assert m.parse_sets("name=gru_s0;seed=0") == ["name=gru_s0", "seed=0"]
    assert m.parse_sets(" name=a ; ;seed=0; ") == ["name=a", "seed=0"]
    assert m.parse_sets("") == []


@pytest.mark.parametrize("bad", ["seed", "=3", "seed=0;novalue", "name"])
def test_parse_sets_refuses_items_without_key_value(bad):
    with pytest.raises(ValueError):
        m.parse_sets(bad)


def test_with_max_minutes_adds_timeout_minus_margin():
    assert m.with_max_minutes(["seed=0"], 60) == ["seed=0", "max_minutes=55"]


def test_with_max_minutes_keeps_user_value():
    assert m.with_max_minutes(["max_minutes=20"], 60) == ["max_minutes=20"]


def test_with_max_minutes_refuses_timeout_without_room():
    with pytest.raises(ValueError):
        m.with_max_minutes([], 5)


@pytest.mark.parametrize("gpu", ["T4", "L4", "A10G"])
def test_validate_gpu_accepts_allowed_types(gpu):
    assert m.validate_gpu(gpu) == gpu


@pytest.mark.parametrize("gpu", ["H100", "t4", "", "A100"])
def test_validate_gpu_refuses_others(gpu):
    with pytest.raises(ValueError):
        m.validate_gpu(gpu)


@pytest.mark.parametrize("minutes", [1, 60, 240])
def test_validate_timeout_accepts_range(minutes):
    assert m.validate_timeout(minutes) == minutes


@pytest.mark.parametrize("minutes", [0, -5, 241, 600])
def test_validate_timeout_refuses_out_of_range(minutes):
    with pytest.raises(ValueError):
        m.validate_timeout(minutes)


def test_estimate_is_price_times_hours_summed_over_jobs():
    jobs = [
        m.make_job("configs/models/gru.yaml", "abc", [], "T4", 60),
        m.make_job("configs/models/lstm.yaml", "abc", [], "L4", 30),
    ]
    assert m.estimate_cost_usd(jobs) == pytest.approx(0.59 + 0.80 / 2)


def test_check_budget_refuses_launch_above_cap():
    m.check_budget(25.0)
    with pytest.raises(ValueError):
        m.check_budget(25.01)


def test_compute_run_name_prefers_override_then_config():
    assert m.compute_run_name("gru", ["name=gru_s0"]) == "gru_s0"
    assert m.compute_run_name("gru", ["seed=0"]) == "gru"
    assert m.compute_run_name("gru", ["name=a", "name=b"]) == "b"
    assert m.compute_run_name(None, []) == "run"


@pytest.mark.parametrize("bad", ["../x", "a/b", "a b"])
def test_compute_run_name_refuses_unsafe_names(bad):
    with pytest.raises(ValueError):
        m.compute_run_name("gru", [f"name={bad}"])


def test_validate_config_rel_refuses_absolute_parent_and_non_yaml():
    assert m.validate_config_rel("configs/models/gru.yaml") == "configs/models/gru.yaml"
    for bad in ["/etc/x.yaml", "../x.yaml", "configs/gru.json", ""]:
        with pytest.raises(ValueError):
            m.validate_config_rel(bad)


def test_validate_data_subdir_refuses_paths():
    assert m.validate_data_subdir("3f2a9c") == "3f2a9c"
    with pytest.raises(ValueError):
        m.validate_data_subdir("../etc")


def test_make_job_adds_max_minutes_and_validates():
    job = m.make_job("configs/models/gru.yaml", "abc", ["seed=0"], "L4", 90)
    assert job.overrides == ("seed=0", "max_minutes=85")
    assert job.gpu == "L4"
    assert job.timeout_min == 90
    with pytest.raises(ValueError):
        m.make_job("configs/models/gru.yaml", "abc", [], "H100", 60)


def test_parse_jobs_uses_defaults_and_per_job_values():
    text = """
- config: configs/models/gru.yaml
  data_subdir: abc
  sets: ["name=gru_s0", "seed=0"]
- config: configs/models/lstm.yaml
  data_subdir: abc
  gpu: A10G
  timeout_min: 30
"""
    jobs = m.parse_jobs(text, default_gpu="T4", default_timeout_min=60)
    assert [j.gpu for j in jobs] == ["T4", "A10G"]
    assert [j.timeout_min for j in jobs] == [60, 30]
    assert jobs[0].overrides == ("name=gru_s0", "seed=0", "max_minutes=55")
    assert jobs[1].overrides == ("max_minutes=25",)


@pytest.mark.parametrize(
    "text",
    [
        "{config: a.yaml}",
        "[]",
        "- config: configs/models/gru.yaml",
        "- data_subdir: abc",
        "- config: configs/models/gru.yaml\n  data_subdir: abc\n  extra: 1",
        "- config: configs/models/gru.yaml\n  data_subdir: abc\n  sets: seed=0",
        "- config: configs/models/gru.yaml\n  data_subdir: abc\n  gpu: H100",
    ],
)
def test_parse_jobs_refuses_malformed_input(text):
    with pytest.raises(ValueError):
        m.parse_jobs(text)


def test_select_artifacts_never_picks_last_checkpoint():
    names = ["runs/x/last.pt", "runs/x/best.pt", "runs/x/summary.json", "runs/x/metrics.csv"]
    names += ["runs/x/config.yaml", "runs/x/extra.json", "runs/x/notes.txt"]
    assert m.select_artifacts(names) == [
        "best.pt",
        "config.yaml",
        "extra.json",
        "metrics.csv",
        "summary.json",
    ]


def test_trainer_args_force_cuda_and_keep_overrides_in_order():
    args = m.trainer_args("/root/repo/configs/m.yaml", "/vol/processed/abc", ["seed=0", "epochs=3"])
    assert args == [
        "--config",
        "/root/repo/configs/m.yaml",
        "--data-dir",
        "/vol/processed/abc",
        "--set",
        "device=cuda",
        "--set",
        "seed=0",
        "--set",
        "epochs=3",
    ]


def test_read_config_name_reads_name_field(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("name: gru\nepochs: 2\n", encoding="utf-8")
    assert m.read_config_name(cfg) == "gru"
    other = tmp_path / "d.yaml"
    other.write_text("epochs: 2\n", encoding="utf-8")
    assert m.read_config_name(other) is None


def test_app_and_volume_names():
    assert m.app.name == "aistraj-train"
    assert m.VOLUME_NAME == "aistraj-data"
    assert m.GPU_PRICE_PER_HOUR == {"T4": 0.59, "L4": 0.80, "A10G": 1.10}
