"""Build the split window datasets for one period, one day at a time, resumably.

For each day of the period the daily parquet (``scripts/download_ais.py`` output) is cleaned,
resampled, windowed and labelled with the split of each window. Finished days are cached under
``<interim-root>/windows/<config_hash>/``. When every day of the period is cached, one ``.npz``
per split and a ``meta.json`` are written to ``<out-root>/<config_hash>/<period>/``.

Re-running is a no-op for finished days and for a finished period. A period with missing daily
parquet files exits with status 1 and writes no split files; the cached days are kept.

Usage::

    uv run python scripts/build_dataset.py --config configs/data.yaml --period pilot
    uv run python scripts/build_dataset.py --config configs/data.yaml --period main --workers 1

Peak RAM is about 2.7 GB per worker for a 5.7 M-fix day (measured, see docs/environment.md),
so the default is one worker. Two workers exceed the 4 GB processing budget.
"""

from __future__ import annotations

import argparse
import logging
import resource
import sys
import time
from pathlib import Path

from aistraj.config import load_data_config
from aistraj.data import pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "data.yaml")
    parser.add_argument("--period", choices=pipeline.PERIODS, required=True)
    parser.add_argument(
        "--daily-dir",
        type=Path,
        default=REPO_ROOT / "data" / "interim" / "daily",
        help="directory of YYYY-MM-DD.parquet files from scripts/download_ais.py",
    )
    parser.add_argument(
        "--interim-root",
        type=Path,
        default=REPO_ROOT / "data" / "interim",
        help="root of the per-day window cache (windows/<config_hash>/)",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=REPO_ROOT / "data" / "processed",
        help="root of the split files (<config_hash>/<period>/)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel day workers (default 1; each needs about 2.7 GB)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    cfg = load_data_config(args.config)
    # Every log line is also appended to build.log in the period's hashed folder, so the log
    # sits next to the split files it describes.
    out_dir = pipeline.period_out_dir(args.out_root, cfg, args.period)
    out_dir.mkdir(parents=True, exist_ok=True)
    build_log = logging.FileHandler(out_dir / "build.log", mode="a")
    build_log.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(build_log)
    started = time.perf_counter()
    result = pipeline.build_period(
        args.daily_dir,
        cfg,
        args.period,
        args.interim_root,
        args.out_root,
        workers=args.workers,
    )
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    logging.getLogger("build_dataset").info(
        "period %s: status %s in %.1f s; parent peak RSS %.0f MB",
        args.period,
        result["status"],
        time.perf_counter() - started,
        peak_mb,
    )
    return 1 if result["status"] == "incomplete" else 0


if __name__ == "__main__":
    raise SystemExit(main())
