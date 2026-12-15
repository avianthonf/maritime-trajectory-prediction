"""Split-integrity sensitivities for build 773ce47f2150 (VES-26). Thin CLI over aistraj.eval.

Writes, under ``--out-dir``:

- ``imo_twins.csv``: per model and horizon, the median and mean error on the full test set and
  without windows of test MMSIs that share an IMO with a train, val_es or calib MMSI.
- ``imo_twin_mmsi.csv``: the twin MMSIs, their IMO and the reference MMSIs they share it with.
- ``shared_routes.csv``: per model and horizon, errors with and without a train window that
  shares the route (anchor within 1 km, 30-minute future track within 300 m RMS), and the
  mean ratios to CV.
- ``causal_anchor_baselines.csv``: stay-still and CV with the pipeline anchor and with a causal
  anchor (last cleaned fix at or before t0). Deep models are not re-scored.
- ``meta.json``: commits, build hash, sample sizes, seeds and runtimes.

Nothing is rebuilt and no deep model is re-run. The daily cleaned parquet files are read from
``--daily-dir``. They live outside the worktree (git-ignored), so pass the main checkout's path
when running from a worktree.

Usage::

    uv run python scripts/split_sensitivity.py \\
        --daily-dir /home/user/maritime-trajectory-prediction/data/interim/daily

See docs/decisions/0045-split-integrity-sensitivity.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aistraj.eval.split_sensitivity import run

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed/773ce47f2150/main")
    p.add_argument("--run-dir", type=Path, default=ROOT / "runs/eval_vessel_v5")
    p.add_argument("--daily-dir", type=Path, default=ROOT / "data/interim/daily")
    p.add_argument("--out-dir", type=Path, default=ROOT / "reports/results/split_sensitivity")
    p.add_argument(
        "--route-sample",
        type=int,
        default=0,
        help="query this many test windows for shared routes (fixed seed); 0 means all of them",
    )
    p.add_argument("--seed", type=int, default=0, help="seed for the route-query sample")
    p.add_argument("--workers", type=int, default=1, help="KD-tree query workers")
    args = p.parse_args(argv)
    meta = run(
        processed_dir=args.processed_dir,
        run_dir=args.run_dir,
        daily_dir=args.daily_dir,
        out_dir=args.out_dir,
        route_sample=args.route_sample,
        seed=args.seed,
        workers=args.workers,
    )
    print(json.dumps(meta, indent=2, sort_keys=True, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
