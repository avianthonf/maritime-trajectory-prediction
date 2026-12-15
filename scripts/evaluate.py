"""Evaluate every model on the test split, with conformal calibration on the calib split.

Usage::

    uv run python scripts/evaluate.py --config configs/eval.yaml
    uv run python scripts/evaluate.py --config configs/eval.yaml \\
        --set data_dir=data/processed/<hash>/main --set energy_samples=0

``--set key=value`` takes dotted keys (``bootstrap.n_boot=100``). Values are parsed as YAML.
The results go to ``out_dir``: summary, coverage, breakdowns, bootstrap CIs, per-window
errors, calibrators, sanity.json and meta.json. Then run ``scripts/make_results_md.py``.
Results refuse to run from a dirty git tree (meta.json must name a commit); ``--allow-dirty``
overrides that and records ``git_dirty: true``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from aistraj.eval.run import DirtyTreeError, evaluate

REPO_ROOT = Path(__file__).resolve().parents[1]


def apply_override(cfg: dict[str, Any], item: str) -> None:
    """Set one dotted key from a ``key=value`` string. Intermediate dicts must exist."""
    if "=" not in item:
        raise SystemExit(f"--set needs key=value, got {item!r}")
    key, raw = item.split("=", 1)
    value = yaml.safe_load(raw)
    parts = key.split(".")
    node = cfg
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            raise SystemExit(f"--set {key}: {part!r} is not a mapping in the config")
        node = node[part]
    node[parts[-1]] = value


def print_sanity(sanity: dict[str, Any]) -> None:
    print("Sanity checks (CLAUDE.md section h):")
    for check in sanity["checks"]:
        print(f"  [{check['status']}] {check['id']}. {check['name']}: {check['detail']}")
    for note in sanity["notes"]:
        print(f"  NOTE: {note}")
    if not sanity["all_pass"]:
        print("  At least one check did not pass. See sanity.json before reporting results.")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="YAML config")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="write meta.json even if the git tree has uncommitted changes (git_dirty: true)",
    )
    args = parser.parse_args(argv)

    config_path = args.config if args.config.is_absolute() else REPO_ROOT / args.config
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    for item in args.overrides:
        apply_override(cfg, item)

    try:
        result = evaluate(cfg, allow_dirty=args.allow_dirty)
    except DirtyTreeError as exc:
        raise SystemExit(str(exc)) from None
    meta = result["meta"]
    print(f"Wrote {result['out_dir']}")
    print(
        f"Elapsed {meta['elapsed_s']} s (bootstrap {meta['bootstrap_s']} s); "
        f"test {meta['n_test_windows']} windows, {meta['n_test_vessels']} vessels; "
        f"data {meta['data_hash']}; commit {meta['git_commit'][:12]}"
    )
    print_sanity(result["sanity"])


if __name__ == "__main__":
    main()
