"""One-command end-to-end run on the committed sample: windows, a tiny model, evaluation.

Usage::

    uv run python scripts/quickstart.py            # or: make quickstart

The run uses only ``data/sample/ais_sample.csv`` (no network, CPU only, a few seconds). It

1. cleans, resamples and windows the sample with the production code, and writes
   ``train``, ``val_es``, ``calib`` and ``test`` ``.npz`` files to ``data/processed/sample/``;
2. trains ``configs/models/quickstart.yaml`` (a tiny GRU, two epochs) into ``runs/quickstart/``;
3. evaluates stay still, constant velocity, CTRV and that GRU into ``runs/eval_quickstart/``
   and prints the summary table;
4. prints the command that starts the demo app.

The sample has three vessels and twelve windows. The vessel split (ADR 0026) can leave a split
empty, and then the normal pipeline cannot train or evaluate. In that case every split reuses
the same windows and the output is marked ``DEMO ONLY``: it is not a valid evaluation. See
ADR 0033. The real pipeline (``scripts/build_dataset.py``) is not changed by this script.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from aistraj.config import SplitConfig, load_data_config
from aistraj.data.clean import clean_pipeline
from aistraj.data.ingest import canonicalize
from aistraj.data.resample import resample_all
from aistraj.data.splits import assign_split_by_vessel
from aistraj.data.windows import make_windows, save_windows_npz
from aistraj.eval.run import evaluate
from aistraj.train.loop import train

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = REPO_ROOT / "data" / "sample" / "ais_sample.csv"
MODEL_CONFIG = REPO_ROOT / "configs" / "models" / "quickstart.yaml"
PROCESSED_SAMPLE = REPO_ROOT / "data" / "processed" / "sample"
RUNS_ROOT = REPO_ROOT / "runs"
SPLITS = ("train", "val_es", "calib", "test")
BASELINE_MODELS = ("stay_still", "cv", "ctrv")
DEMO_BANNER = "DEMO ONLY, NOT A VALID EVALUATION: the splits share the same windows (see ADR 0033)."

log = logging.getLogger("quickstart")


def sample_windows(csv_path: Path, cfg=None) -> dict[str, np.ndarray]:
    """Clean, resample and window a raw DMA CSV with the production steps."""
    cfg = cfg or load_data_config()
    raw = pd.read_csv(csv_path, dtype=str)
    clean, _ = clean_pipeline(canonicalize(raw), cfg.clean)
    resampled = resample_all(clean, cfg.resample)
    return make_windows(
        resampled,
        cfg.windows,
        interval_s=cfg.resample.interval_s,
        implied_speed_max_kn=cfg.clean.implied_speed_max_kn,
    )


def _take(arrays: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    """Keep the windows where ``mask`` is true, in every per-window array."""
    n = len(mask)
    return {k: (v[mask] if np.ndim(v) > 0 and len(v) == n else v) for k, v in arrays.items()}


def assign_sample_splits(
    arrays: dict[str, np.ndarray], split: SplitConfig
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Return the four split arrays and a meta dict that says whether the run is demo only.

    The normal vessel split is used when every split gets at least one window. Otherwise every
    split gets all the windows (``demo_only``). Nothing else changes.
    """
    sh = split.vessel_shares
    shares = (sh.train, sh.val_es, sh.calib, sh.test)
    labels = assign_split_by_vessel(arrays["mmsi"], shares, salt=split.hash_salt)
    counts = {s: int(np.count_nonzero(labels == s)) for s in SPLITS}
    n_vessels = int(len(np.unique(arrays["mmsi"])))
    if all(counts.values()):
        splits = {s: _take(arrays, labels == s) for s in SPLITS}
        meta = {"demo_only": False, "split_rule": "vessel"}
    else:
        splits = {s: arrays for s in SPLITS}
        meta = {
            "demo_only": True,
            "split_rule": "shared-windows",
            "reason": (
                f"the vessel split of {n_vessels} sample vessels gives {counts}; a split "
                "with no window cannot be trained, calibrated or tested"
            ),
        }
    meta.update(
        {
            "n_vessels": n_vessels,
            "n_windows": int(len(arrays["Y"])),
            "windows_per_split": {s: int(len(splits[s]["Y"])) for s in SPLITS},
            "vessel_split_counts": counts,
        }
    )
    return splits, meta


def write_splits(splits: dict[str, dict[str, np.ndarray]], meta: dict[str, Any], out: Path) -> None:
    """Write the four split files and ``meta.json``, replacing only those files."""
    out.mkdir(parents=True, exist_ok=True)
    for name, arrays in splits.items():
        save_windows_npz(str(out / f"{name}.npz"), arrays)
    (out / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


def load_model_config(data_dir: Path, run_name: str = "quickstart") -> dict[str, Any]:
    cfg = yaml.safe_load(MODEL_CONFIG.read_text(encoding="utf-8"))
    cfg["data_dir"] = str(data_dir)
    cfg["name"] = run_name
    return cfg


def train_quickstart(data_dir: Path, run_dir: Path) -> dict[str, Any]:
    return train(load_model_config(data_dir), run_dir)


def evaluate_quickstart(data_dir: Path, run_dir: Path, out_dir: Path) -> dict[str, Any]:
    cfg = {
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "models": [{"name": name, "kind": "baseline", "baseline": name} for name in BASELINE_MODELS]
        + [{"name": "gru", "kind": "run", "run_dir": str(run_dir), "mc_samples": 0}],
        "reference_model": "cv",
        "threads": 2,
    }
    # A smoke run into runs/ on the sample data, not a reported result: a fresh clone or a
    # developer tree may be dirty, so the clean-tree guard does not apply here.
    return evaluate(cfg, allow_dirty=True)


def print_table(out_dir: Path) -> None:
    """Mean and median displacement error (m) and 50 % and 90 % coverage, per model and horizon."""
    summary = pd.read_csv(out_dir / "summary.csv", dtype={"horizon": str})
    rows = summary[summary["horizon"].isin(["10", "20", "30"])]
    table = rows[
        ["model", "horizon", "mean_err_m", "median_err_m", "coverage_50", "coverage_90"]
    ].copy()
    table["horizon"] = table["horizon"].astype(int).astype(str) + " min"
    table = table.rename(
        columns={
            "mean_err_m": "mean err (m)",
            "median_err_m": "median err (m)",
            "coverage_50": "cov 50%",
            "coverage_90": "cov 90%",
        }
    )
    table[["mean err (m)", "median err (m)"]] = table[["mean err (m)", "median err (m)"]].round(0)
    table[["cov 50%", "cov 90%"]] = table[["cov 50%", "cov 90%"]].round(2)
    print(table.to_string(index=False))


def failed_sanity_checks(out_dir: Path) -> list[str]:
    sanity = json.loads((out_dir / "sanity.json").read_text(encoding="utf-8"))
    return [f"{c['name']}: {c['detail']}" for c in sanity["checks"] if c["status"] != "PASS"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sample", type=Path, default=SAMPLE_CSV, help="raw DMA CSV")
    parser.add_argument(
        "--processed-dir", type=Path, default=PROCESSED_SAMPLE, help="split .npz output"
    )
    parser.add_argument(
        "--runs-root", type=Path, default=RUNS_ROOT, help="runs/quickstart and eval go here"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout)
    logging.getLogger("quickstart").setLevel(logging.INFO)
    cfg = load_data_config()
    run_dir = args.runs_root / "quickstart"
    eval_dir = args.runs_root / "eval_quickstart"
    t0 = time.perf_counter()

    print(f"[1/4] Windows from {args.sample}")
    arrays = sample_windows(args.sample, cfg)
    splits, meta = assign_sample_splits(arrays, cfg.split)
    write_splits(splits, meta, args.processed_dir)
    print(
        f"      {meta['n_windows']} windows, {meta['n_vessels']} vessels; per split "
        f"{meta['windows_per_split']} -> {args.processed_dir}"
    )
    if meta["demo_only"]:
        print(f"      {DEMO_BANNER}")
        print(f"      Reason: {meta['reason']}")

    print("[2/4] Train the tiny GRU (2 epochs, CPU)")
    for stale in (run_dir, eval_dir):
        if stale.exists():
            shutil.rmtree(stale)
    summary = train_quickstart(args.processed_dir, run_dir)
    print(
        f"      epochs {summary['epochs_completed']}, best epoch {summary['best_epoch']}, "
        f"stop {summary['stop_reason']} -> {run_dir / 'best.pt'}"
    )

    print("[3/4] Evaluate against the baselines on the test split")
    evaluate_quickstart(args.processed_dir, run_dir, eval_dir)
    print_table(eval_dir)
    if meta["demo_only"]:
        print(DEMO_BANNER)
    print(f"      results in {eval_dir}")

    print("[4/4] Start the demo app")
    print("      uv run streamlit run app/streamlit_app.py --server.headless true")
    print("      then open http://localhost:8501/ (the app shows the GRU and the baselines)")
    failed = failed_sanity_checks(eval_dir)
    if failed:
        print("Sanity checks not passing (expected with shared windows, see ADR 0033):")
        for line in failed:
            print(f"  - {line}")
    print(f"done in {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
