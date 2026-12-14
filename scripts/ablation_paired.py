"""Write paired.csv: each ablation arm against the reference arm, seed-averaged.

Reads ``per_window_errors.npz`` from an evaluation output directory (written by
``scripts/evaluate.py``) and writes ``paired.csv`` next to it. Each arm is the mean over its
three seeds; each row is the arm minus the reference (negative means the arm is better).

Usage::

    uv run python scripts/ablation_paired.py --eval-dir reports/results/ablations_v2
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from aistraj.eval.ablation import ablation_paired_table, group_arms, read_per_window

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--reference", default="reference", help="the reference arm")
    parser.add_argument("--seeds", type=int, default=3, help="seeds expected per arm")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    args = parser.parse_args(argv)

    eval_dir = args.eval_dir if args.eval_dir.is_absolute() else REPO_ROOT / args.eval_dir
    per_window, mmsi = read_per_window(eval_dir / "per_window_errors.npz")
    arms = group_arms(list(per_window))
    for arm, members in arms.items():
        if len(members) != args.seeds:
            raise SystemExit(f"arm {arm!r} has {len(members)} seeds, expected {args.seeds}")

    table = ablation_paired_table(
        per_window, mmsi, arms, args.reference, n_boot=args.n_boot, seed=args.seed
    )
    out = eval_dir / "paired.csv"
    table.to_csv(out, index=False, float_format="%.3f")
    print(f"Wrote {out} ({len(table)} rows; arms {sorted(set(table['arm']))})")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
