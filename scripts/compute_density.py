"""Write traffic-density features next to each split file of one processed build.

For every split present in ``--data-dir`` (train, val_es, calib, test) this writes
``density_<split>.parquet`` with the columns of ``aistraj.data.density.OUTPUT_COLUMNS``, in the
row order of the split file. A split whose output already exists is skipped unless ``--force``
is given, so an interrupted run can be resumed. Each file is written under a temporary name and
renamed when complete.

Example:
    uv run python scripts/compute_density.py \
        --data-dir data/processed/b8df54efb1b3/pilot --daily-dir data/interim/daily
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from aistraj.data.density import compute_density

SPLITS = ("train", "val_es", "calib", "test")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True, help="split directory")
    parser.add_argument(
        "--daily-dir", type=Path, default=Path("data/interim/daily"), help="daily fix files"
    )
    parser.add_argument("--force", action="store_true", help="recompute existing outputs")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger("compute_density")

    if not args.daily_dir.is_dir():
        log.error("daily directory not found: %s", args.daily_dir)
        return 1

    status = 0
    for split in SPLITS:
        npz = args.data_dir / f"{split}.npz"
        out = args.data_dir / f"density_{split}.parquet"
        if not npz.exists():
            log.info("%s: no %s, skipped", split, npz.name)
            continue
        if out.exists() and not args.force:
            log.info("%s: %s exists, skipped (use --force to recompute)", split, out.name)
            continue
        started = time.perf_counter()
        try:
            frame = compute_density(npz, args.daily_dir)
        except FileNotFoundError as exc:
            log.error("%s: %s", split, exc)
            status = 1
            continue
        tmp = out.with_name(out.name + ".tmp")
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, out)
        elapsed = time.perf_counter() - started
        log.info("%s: %d windows in %.1f s -> %s", split, len(frame), elapsed, out)
    return status


if __name__ == "__main__":
    sys.exit(main())
