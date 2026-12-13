"""Train every ablation run in ``configs/ablations/``, one after another, and skip finished ones.

Usage::

    uv run python scripts/run_ablations.py --data-dir data/processed/<hash>/main
    uv run python scripts/run_ablations.py --data-dir data/processed/<hash>/main --only seed_1
    uv run python scripts/run_ablations.py --data-dir data/processed/<hash>/main --dry-run

Each config names its run ``abl_<name>``. The run writes to ``runs/abl_<name>/`` through
``scripts/train.py``, and its output goes to ``runs/abl_<name>/train.log``. A run is finished
when its ``summary.json`` exists, and finished runs are skipped. An unfinished run is resumed
from its ``last.pt`` by the trainer, so re-running this command after an interruption
continues where it stopped.

A run whose ``init_from`` points at another ablation's ``best.pt`` runs after that ablation,
even when it sorts earlier. The script does not evaluate anything: run
``scripts/evaluate.py --config configs/eval_ablations.yaml`` afterwards (and
``configs/eval_transfer.yaml`` for the passenger and HSC transfer runs).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIGS = REPO_ROOT / "configs" / "ablations"
DEFAULT_RUNS = REPO_ROOT / "runs"
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train.py"
PREFIX = "abl_"


def load_config(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    name = str(cfg.get("name", ""))
    if not name.startswith(PREFIX):
        raise ValueError(f"{path}: name must start with {PREFIX!r}, got {name!r}")
    return cfg


def dependency(cfg: dict[str, Any], by_name: dict[str, Path]) -> Path | None:
    """The ablation config whose ``best.pt`` this config starts from, if it is one of ours."""
    init = cfg.get("init_from")
    if not init:
        return None
    parent = Path(str(init)).parent.name
    return by_name.get(parent)


def ordered_configs(paths: Sequence[Path], only: Sequence[str] = ()) -> list[Path]:
    """Config paths in run order: sorted by name, dependencies first, ``only`` filtered.

    ``only`` takes run names with or without the ``abl_`` prefix. Its dependencies are added.
    """
    configs = {p: load_config(p) for p in paths}
    by_name = {str(cfg["name"]): p for p, cfg in configs.items()}
    if len(by_name) != len(configs):
        raise ValueError("two ablation configs share a run name")
    wanted = set(paths)
    if only:
        wanted_names = {n if n.startswith(PREFIX) else PREFIX + n for n in only}
        unknown = wanted_names - set(by_name)
        if unknown:
            raise ValueError(f"no ablation config for {sorted(unknown)}")
        wanted = {by_name[n] for n in wanted_names}
    order: list[Path] = []
    seen: set[Path] = set()

    def visit(path: Path, stack: tuple[Path, ...] = ()) -> None:
        if path in stack:
            raise ValueError(f"init_from cycle through {path}")
        if path in seen:
            return
        dep = dependency(configs[path], by_name)
        if dep is not None:
            visit(dep, (*stack, path))
        seen.add(path)
        order.append(path)

    for path in sorted(p for p in paths if p in wanted):
        visit(path)
    return order


def is_finished(run_dir: Path) -> bool:
    return (run_dir / "summary.json").exists()


def execute(config_path: Path, run_dir: Path, data_dir: Path, log_path: Path) -> int:
    """Run ``scripts/train.py`` for one config, appending its output to ``log_path``."""
    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--config",
        str(config_path),
        "--data-dir",
        str(data_dir),
    ]
    run_dir.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"$ {' '.join(cmd)}\n")
        log.flush()
        return subprocess.run(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT).returncode


def run_all(
    paths: Sequence[Path],
    *,
    data_dir: Path,
    runs_dir: Path,
    dry_run: bool = False,
) -> dict[str, str]:
    """Run or skip each config in order. Returns the status of each run name.

    Statuses are ``done`` (finished before this call), ``trained``, ``planned`` (dry run) or
    ``failed``. A failed run stops the sequence, because later runs may depend on it.
    """
    status: dict[str, str] = {}
    for path in paths:
        name = str(load_config(path)["name"])
        run_dir = runs_dir / name
        if is_finished(run_dir):
            status[name] = "done"
            print(f"[done] {name}: summary.json exists, skipping", flush=True)
            continue
        if dry_run:
            status[name] = "planned"
            print(f"[plan] {name}: {path}", flush=True)
            continue
        print(f"[run ] {name}: {path}", flush=True)
        t0 = time.monotonic()
        code = execute(path, run_dir, data_dir, run_dir / "train.log")
        if code != 0 or not is_finished(run_dir):
            status[name] = "failed"
            print(f"[fail] {name}: exit {code}, see {run_dir / 'train.log'}", flush=True)
            break
        status[name] = "trained"
        print(f"[ok  ] {name}: {time.monotonic() - t0:.0f} s", flush=True)
    return status


def _absolute(path: Path) -> Path:
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True, help="dir with split .npz files")
    parser.add_argument("--configs-dir", type=Path, default=DEFAULT_CONFIGS)
    parser.add_argument("--only", nargs="+", default=[], metavar="NAME")
    parser.add_argument("--dry-run", action="store_true", help="list the runs without training")
    args = parser.parse_args(argv)

    # The trainer always writes to <repo>/runs/<name>, so the runner does too. Paths are made
    # absolute because the trainer runs with the repository root as its working directory.
    data_dir = args.data_dir.resolve()
    configs_dir = _absolute(args.configs_dir)
    runs_dir = DEFAULT_RUNS
    paths = sorted(configs_dir.glob("*.yaml"))
    if not paths:
        raise SystemExit(f"no ablation configs in {configs_dir}")
    order = ordered_configs(paths, args.only)
    status = run_all(order, data_dir=data_dir, runs_dir=runs_dir, dry_run=args.dry_run)
    return 1 if "failed" in status.values() else 0


if __name__ == "__main__":
    raise SystemExit(main())
