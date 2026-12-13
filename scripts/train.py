"""Train or resume one model from a YAML config.

Usage::

    uv run python scripts/train.py --config configs/models/gru.yaml
    uv run python scripts/train.py --config configs/models/gru.yaml \\
        --data-dir data/processed/<hash> --set model.kwargs.use_static=false \\
        --set name=gru_nostatic

``--set key=value`` takes dotted keys (``model.kwargs.hidden=64``). Values are parsed as
YAML, so ``false``, ``null`` and numbers keep their types. The run writes to
``runs/<name>/`` (git-ignored). Re-running the same command resumes from ``last.pt``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from aistraj.train.loop import train

REPO_ROOT = Path(__file__).resolve().parents[1]


def apply_override(cfg: dict[str, Any], item: str) -> None:
    """Set a dotted ``key=value`` override in ``cfg``, creating intermediate mappings."""
    key, sep, raw = item.partition("=")
    if not sep or not key:
        raise SystemExit(f"--set expects key=value, got {item!r}")
    node = cfg
    parts = key.split(".")
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[parts[-1]] = yaml.safe_load(raw)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True, help="YAML config")
    parser.add_argument("--data-dir", type=Path, help="override data_dir (split .npz files)")
    parser.add_argument(
        "--set",
        dest="overrides",
        nargs="+",
        action="extend",
        default=[],
        metavar="KEY=VALUE",
        help="dotted overrides, e.g. model.kwargs.use_static=false",
    )
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    for item in args.overrides:
        apply_override(cfg, item)
    if args.data_dir is not None:
        cfg["data_dir"] = str(args.data_dir)

    out_dir = REPO_ROOT / "runs" / str(cfg.get("name", "run"))
    summary = train(cfg, out_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


if __name__ == "__main__":
    main()
