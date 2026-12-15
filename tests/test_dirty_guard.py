"""Tests for the dirty-tree guard on evaluation results (VES-12).

ablations_v2 meta.json was written from a dirty tree, so its numbers could not be tied to a
commit. These tests check that results refuse a dirty tree unless --allow-dirty is passed.
``git_commit`` is stubbed in every test, so the outcome does not depend on the checkout the
tests run in.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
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
    monkeypatch.setattr(run, "git_commit", lambda exclude=(): result)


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
    out_dir = (tmp_path / "out").resolve()
    stray = (tmp_path / "stray.txt").resolve()  # an edit outside out_dir, made during the run
    dirty_paths: set[Path] = set()
    calls: list[list[Path]] = []

    def fake_git(exclude=()):
        excluded = [Path(p).resolve() for p in exclude]
        calls.append(excluded)
        if len(calls) == 2:
            dirty_paths.add(stray)
        remaining = [p for p in dirty_paths if not any(p == e or e in p.parents for e in excluded)]
        return SHA, bool(remaining)

    monkeypatch.setattr(run, "git_commit", fake_git)
    with pytest.raises(run.DirtyTreeError):
        run.evaluate(_config(tmp_path, data))
    # The meta-time check excludes the run's own output folder and nothing else.
    assert calls[0] == []
    assert calls[1] == [out_dir]
    assert not (out_dir / "meta.json").exists()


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


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def _init_repo(repo: Path) -> None:
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Dirty Guard Test")
    _git(repo, "config", "user.email", "dirty-guard@example.invalid")
    _git(repo, "config", "commit.gpgsign", "false")


def test_run_outputs_in_a_tracked_folder_do_not_dirty_the_tree(tmp_path, monkeypatch) -> None:
    # Real git, no stub: a tracked out/ folder that a run rewrites must not make the tree dirty.
    repo = tmp_path / "repo"
    _init_repo(repo)
    out = repo / "out"
    out.mkdir()
    (out / "meta.json").write_text("{}\n", encoding="utf-8")
    (repo / "src.txt").write_text("a\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    monkeypatch.setattr(run, "REPO_ROOT", repo)

    assert run.git_commit()[1] is False
    (out / "meta.json").write_text('{"rewritten": 1}\n', encoding="utf-8")
    (out / "new.csv").write_text("x\n", encoding="utf-8")
    assert run.git_commit()[1] is True
    sha, dirty = run.git_commit(exclude=[out])
    assert dirty is False
    assert len(sha) == 40

    (repo / "src.txt").write_text("b\n", encoding="utf-8")  # an edit outside out/
    assert run.git_commit(exclude=[out])[1] is True
    # A path outside the repo cannot dirty it, so excluding it changes nothing.
    assert run.git_commit(exclude=[tmp_path / "elsewhere"])[1] is True


def test_clean_rerun_into_a_tracked_out_dir_does_not_refuse_itself(tmp_path, monkeypatch) -> None:
    # The VES-12 case: out_dir is a tracked folder. The first run writes it, it is committed,
    # and a second clean run rewrites those tracked files. That run must succeed, clean.
    data = _write_splits(tmp_path)  # inputs live outside the repo
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "README.md").write_text("x\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    monkeypatch.setattr(run, "REPO_ROOT", repo)
    cfg = _config(tmp_path, data)
    cfg["out_dir"] = str(repo / "out")

    run.evaluate(cfg)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "results")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()

    result = run.evaluate(cfg)
    meta = json.loads((Path(result["out_dir"]) / "meta.json").read_text(encoding="utf-8"))
    assert meta["git_commit"] == head
    assert meta["git_dirty"] is False


def test_head_moving_during_the_run_is_refused(monkeypatch) -> None:
    shas = iter(["a" * 40, "b" * 40])
    monkeypatch.setattr(run, "git_commit", lambda exclude=(): (next(shas), False))
    start, _ = run.require_clean_tree(False)
    with pytest.raises(run.DirtyTreeError, match="HEAD changed during the run"):
        run.require_clean_tree(False, expected_sha=start)


def test_head_moving_during_the_run_is_recorded_dirty_when_allowed(monkeypatch) -> None:
    shas = iter(["a" * 40, "b" * 40])
    monkeypatch.setattr(run, "git_commit", lambda exclude=(): (next(shas), False))
    start, _ = run.require_clean_tree(True)
    assert run.require_clean_tree(True, expected_sha=start) == ("b" * 40, True)


def test_untracked_file_is_dirty_even_when_git_hides_untracked_by_config(
    tmp_path, monkeypatch
) -> None:
    # A user config with status.showUntrackedFiles=no hides untracked files from a plain
    # `git status --porcelain`, so a dirty tree would pass as clean. The guard must not.
    repo = tmp_path / "repo"
    _init_repo(repo)
    _git(repo, "config", "status.showUntrackedFiles", "no")
    (repo / "src.txt").write_text("a\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    monkeypatch.setattr(run, "REPO_ROOT", repo)
    assert run.git_commit()[1] is False
    (repo / "stray.txt").write_text("untracked\n", encoding="utf-8")
    assert run.git_commit()[1] is True


def test_git_failure_is_reported_as_a_failure_not_as_a_moved_head(monkeypatch) -> None:
    def git_missing(*args, **kwargs):
        raise OSError("git is not installed")

    monkeypatch.setattr(run.subprocess, "run", git_missing)
    assert run.git_commit() == ("unknown", True)
    with pytest.raises(run.DirtyTreeError, match="git could not report the repository state"):
        run.require_clean_tree(False)
    with pytest.raises(run.DirtyTreeError) as info:
        run.require_clean_tree(False, expected_sha=SHA)
    assert "git could not report the repository state" in str(info.value)
    assert "HEAD changed" not in str(info.value)
    assert run.require_clean_tree(True, expected_sha=SHA) == ("unknown", True)


@pytest.mark.parametrize("which", ["repo_root", "ancestor"])
def test_out_dir_that_contains_the_repo_is_refused_before_any_write(
    tmp_path, monkeypatch, which
) -> None:
    # The run's own outputs are excluded from the dirty check by folder. An out_dir that holds
    # the whole repo would hide every file, so the run must refuse it before writing anything.
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(run, "REPO_ROOT", repo)
    _stub_git(monkeypatch, (SHA, False))
    target = repo if which == "repo_root" else tmp_path
    models = [{"name": "cv", "kind": "baseline", "baseline": "cv"}]
    cfg = {
        "models": models,
        "reference_model": "cv",
        "data_dir": str(tmp_path / "missing"),
        "out_dir": str(target),
    }
    with pytest.raises(ValueError, match="repository root or contains it"):
        run.evaluate(cfg)
    assert list(repo.iterdir()) == []


def test_refusal_names_dirt_under_the_output_folder(tmp_path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    out = repo / "out"
    out.mkdir()
    (out / "meta.json").write_text("{}\n", encoding="utf-8")
    (repo / "src.txt").write_text("a\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    monkeypatch.setattr(run, "REPO_ROOT", repo)

    (out / "meta.json").write_text('{"left": 1}\n', encoding="utf-8")
    with pytest.raises(run.DirtyTreeError) as info:
        run.require_clean_tree(False, watch_dir=out)
    message = str(info.value)
    assert "uncommitted changes include files under out" in message
    assert "git checkout -- out" in message

    _git(repo, "checkout", "--", "out")
    (repo / "src.txt").write_text("b\n", encoding="utf-8")  # dirt elsewhere, out/ is clean
    with pytest.raises(run.DirtyTreeError) as info:
        run.require_clean_tree(False, watch_dir=out)
    assert "include files under" not in str(info.value)


def test_hybrid_gate_script_refuses_dirty_tree_before_loading_data(tmp_path, monkeypatch) -> None:
    script = _load_script("hybrid_gate")
    _stub_git(monkeypatch, (SHA, True))
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as info:
        script.main(
            [
                "--data-dir",
                str(tmp_path / "missing"),
                "--runs",
                "a",
                "b",
                "c",
                "--out",
                str(out),
            ]
        )
    assert "--allow-dirty" in str(info.value.code)
    assert not out.exists()


def test_point_forecast_script_refuses_dirty_tree_before_loading_data(
    tmp_path, monkeypatch
) -> None:
    script = _load_script("point_forecast")
    _stub_git(monkeypatch, (SHA, True))
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as info:
        script.main(
            [
                "--data-dir",
                str(tmp_path / "missing"),
                "--runs",
                "a",
                "b",
                "c",
                "--out",
                str(out),
            ]
        )
    assert "--allow-dirty" in str(info.value.code)
    assert not out.exists()
