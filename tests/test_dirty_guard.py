"""Tests for the dirty-tree guard on evaluation results (VES-12).

ablations_v2 meta.json was written from a dirty tree, so its numbers could not be tied to a
commit. These tests check that results refuse a dirty tree unless --allow-dirty is passed.
``git_commit`` is stubbed in every test, so the outcome does not depend on the checkout the
tests run in.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from test_evaluate import _config, _write_splits

from aistraj.eval import run

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
SHA = "3f9c2a1b0d4e5f6a7b8c9d0e1f2a3b4c5d6e7f80"


def _load_script(name: str) -> Any:
    # Registered in sys.modules first: dataclasses in the script look up their own module.
    module_name = f"{name}_dirty_guard"
    spec = importlib.util.spec_from_file_location(module_name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _stub_git(monkeypatch, result: tuple[str, bool]) -> None:
    monkeypatch.setattr(run, "git_commit", lambda: result)


def test_dirty_tree_is_refused_without_allow_dirty(monkeypatch) -> None:
    _stub_git(monkeypatch, (SHA, True))
    with pytest.raises(run.DirtyTreeError) as info:
        run.require_clean_tree(False)
    message = str(info.value)
    assert "uncommitted changes" in message
    assert "--allow-dirty" in message
    assert "clean commit" in message


def test_dirty_tree_with_allow_dirty_returns_dirty_flag(monkeypatch) -> None:
    _stub_git(monkeypatch, (SHA, True))
    assert run.require_clean_tree(True) == (SHA, True)


def test_clean_tree_returns_commit_and_not_dirty(monkeypatch) -> None:
    _stub_git(monkeypatch, (SHA, False))
    assert run.require_clean_tree(False) == (SHA, False)
    assert run.require_clean_tree(True) == (SHA, False)


def test_git_failure_counts_as_dirty(monkeypatch) -> None:
    _stub_git(monkeypatch, ("unknown", True))
    with pytest.raises(run.DirtyTreeError):
        run.require_clean_tree(False)
    assert run.require_clean_tree(True) == ("unknown", True)


def test_evaluate_refuses_dirty_tree_before_any_work(tmp_path, monkeypatch) -> None:
    # The config points at data that does not exist: a refusal that came after data loading
    # would raise a different error, so this checks that the guard runs first.
    _stub_git(monkeypatch, (SHA, True))
    cfg = {"data_dir": str(tmp_path / "missing"), "out_dir": str(tmp_path / "out")}
    with pytest.raises(run.DirtyTreeError):
        run.evaluate(cfg)
    assert not (tmp_path / "out").exists()


def test_tree_dirtied_during_the_run_is_refused_before_meta(tmp_path, monkeypatch) -> None:
    data = _write_splits(tmp_path)
    states = iter([(SHA, False), (SHA, True)])
    monkeypatch.setattr(run, "git_commit", lambda: next(states))
    with pytest.raises(run.DirtyTreeError):
        run.evaluate(_config(tmp_path, data))
    assert not (tmp_path / "out" / "meta.json").exists()


def test_dirty_run_with_allow_dirty_still_records_git_dirty(tmp_path, monkeypatch) -> None:
    data = _write_splits(tmp_path)
    _stub_git(monkeypatch, (SHA, True))
    result = run.evaluate(_config(tmp_path, data), allow_dirty=True)
    meta = json.loads((Path(result["out_dir"]) / "meta.json").read_text(encoding="utf-8"))
    assert meta["git_commit"] == SHA
    assert meta["git_dirty"] is True


def test_evaluate_script_refuses_dirty_tree_without_flag(tmp_path, monkeypatch) -> None:
    script = _load_script("evaluate")
    _stub_git(monkeypatch, (SHA, True))
    config = tmp_path / "eval.yaml"
    config.write_text(f"data_dir: {tmp_path / 'missing'}\nout_dir: {tmp_path / 'out'}\n")
    with pytest.raises(SystemExit) as info:
        script.main(["--config", str(config)])
    assert "--allow-dirty" in str(info.value.code)
    assert not (tmp_path / "out").exists()


def test_evaluate_script_passes_allow_dirty_through(tmp_path, monkeypatch, capsys) -> None:
    script = _load_script("evaluate")
    _stub_git(monkeypatch, (SHA, True))
    seen: dict[str, Any] = {}

    def fake_evaluate(cfg, *, allow_dirty=False):
        seen["allow_dirty"] = allow_dirty
        meta = {
            "elapsed_s": 0.0,
            "bootstrap_s": 0.0,
            "n_test_windows": 0,
            "n_test_vessels": 0,
            "data_hash": "x",
            "git_commit": SHA,
        }
        sanity = {"checks": [], "notes": [], "all_pass": True}
        return {"out_dir": str(tmp_path), "meta": meta, "sanity": sanity}

    monkeypatch.setattr(script, "evaluate", fake_evaluate)
    config = tmp_path / "eval.yaml"
    config.write_text("data_dir: x\nout_dir: y\n")
    script.main(["--config", str(config), "--allow-dirty"])
    assert seen["allow_dirty"] is True
    assert "Wrote" in capsys.readouterr().out


def test_conditional_coverage_refuses_dirty_tree_before_loading_data(tmp_path, monkeypatch) -> None:
    script = _load_script("conditional_coverage")
    _stub_git(monkeypatch, (SHA, True))
    with pytest.raises(SystemExit) as info:
        script.main(["--data-dir", str(tmp_path / "missing"), "--out-dir", str(tmp_path / "out")])
    assert "--allow-dirty" in str(info.value.code)
    assert not (tmp_path / "out").exists()
