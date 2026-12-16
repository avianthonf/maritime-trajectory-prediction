"""Route novelty on the full test set and headline results on its subsets (ADR 0045).

For every test window, is there a training window on the same route (anchor within 1 km and
30-minute track within 300 m RMS)? The flags go to a scratch file under ``runs/`` (per-window
files are not committed). The summaries go to ``reports/results/route_novelty``:

* ``subset_summary.csv``: mean and median error per model and horizon with vessel-cluster 95%
  intervals, for four subsets: all test windows, route-duplicated, not route-duplicated, and all
  windows with the two IMO-twin test MMSIs dropped (ADR 0045).
* ``mean_diff_vs_cv.csv``: mean error minus CV's, paired per window, with vessel-cluster CIs.
* ``route_share.csv``: windows and vessels that are route-duplicated.
* ``meta.json``: inputs, thresholds, git commit and whether the tree was dirty.

Usage::

    uv run python scripts/route_novelty.py --build-dir data/processed/773ce47f2150/main \\
        --errors runs/eval_vessel_v5/per_window_errors.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from aistraj.eval.bootstrap import cluster_bootstrap_ci
from aistraj.eval.route_novelty import route_duplicated, window_geometry
from aistraj.eval.run import git_commit

MODELS = (
    "stay_still",
    "cv",
    "ctrv",
    "kalman",
    "gru",
    "lstm",
    "transformer",
    "tcn",
    "gru_mdn",
    "ensemble",
)
HORIZONS = (10, 20, 30)
# The two physical vessels that carry two MMSIs each, one in test (ADR 0045).
IMO_TWIN_TEST_MMSIS = (314843000, 255805937)
_KEYS = ("mmsi", "lat0", "lon0", "hist_lat", "hist_lon")


def summarise(values: np.ndarray, vessels: np.ndarray, n_boot: int, seed: int) -> dict:
    mean, mean_lo, mean_hi = cluster_bootstrap_ci(values, vessels, n_boot, seed=seed)
    med, med_lo, med_hi = cluster_bootstrap_ci(values, vessels, n_boot, seed=seed, stat=np.median)
    return {
        "n_windows": int(values.size),
        "n_vessels": int(np.unique(vessels).size),
        "mean_m": mean,
        "mean_lo": mean_lo,
        "mean_hi": mean_hi,
        "median_m": med,
        "median_lo": med_lo,
        "median_hi": med_hi,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build-dir", type=Path, default=Path("data/processed/773ce47f2150/main"))
    parser.add_argument(
        "--errors", type=Path, default=Path("runs/eval_vessel_v5/per_window_errors.npz")
    )
    parser.add_argument("--out-dir", type=Path, default=Path("reports/results/route_novelty"))
    parser.add_argument("--scratch", type=Path, default=Path("runs/ves26_route"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--chunk", type=int, default=5000)
    args = parser.parse_args(argv)

    with np.load(args.build_dir / "train.npz") as d:
        train = {k: d[k] for k in _KEYS}
    with np.load(args.build_dir / "test.npz") as d:
        test = {k: d[k] for k in _KEYS}
    err = np.load(args.errors)
    if not np.array_equal(err["mmsi"], test["mmsi"]):
        raise SystemExit("per_window_errors.npz rows do not match test.npz (mmsi order)")

    tr_anchor, tr_offsets = window_geometry(
        train["lat0"], train["lon0"], train["hist_lat"], train["hist_lon"]
    )
    te_anchor, te_offsets = window_geometry(
        test["lat0"], test["lon0"], test["hist_lat"], test["hist_lon"]
    )
    flags = route_duplicated(te_anchor, te_offsets, tr_anchor, tr_offsets, chunk=args.chunk)

    args.scratch.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.scratch / "route_duplicated.npz", mmsi=test["mmsi"], route_duplicated=flags
    )

    vessels = test["mmsi"]
    twin = np.isin(vessels, IMO_TWIN_TEST_MMSIS)
    subsets = {
        "all": np.ones(len(vessels), dtype=bool),
        "route_duplicated": flags,
        "not_route_duplicated": ~flags,
        "all_minus_imo_twins": ~twin,
    }

    rows: list[dict] = []
    diff_rows: list[dict] = []
    for name, mask in subsets.items():
        for model in MODELS:
            for col, h in enumerate(HORIZONS):
                values = err[model][mask, col]
                rows.append(
                    {
                        "subset": name,
                        "model": model,
                        "horizon_min": h,
                        **summarise(values, vessels[mask], args.n_boot, seed=h),
                    }
                )
                if model == "cv":
                    continue
                paired = values - err["cv"][mask, col]
                est, lo, hi = cluster_bootstrap_ci(paired, vessels[mask], args.n_boot, seed=h)
                diff_rows.append(
                    {
                        "subset": name,
                        "model": model,
                        "horizon_min": h,
                        "mean_diff_vs_cv_m": est,
                        "lo": lo,
                        "hi": hi,
                    }
                )

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "subset_summary.csv", index=False, float_format="%.4f")
    pd.DataFrame(diff_rows).to_csv(out / "mean_diff_vs_cv.csv", index=False, float_format="%.4f")

    share = pd.DataFrame(
        [
            {
                "subset": "all_test_windows",
                "n_windows": len(flags),
                "n_vessels": np.unique(vessels).size,
            },
            {
                "subset": "route_duplicated",
                "n_windows": int(flags.sum()),
                "n_vessels": np.unique(vessels[flags]).size,
            },
            {
                "subset": "imo_twin_test_mmsis",
                "n_windows": int(twin.sum()),
                "n_vessels": np.unique(vessels[twin]).size,
            },
        ]
    )
    share["share_of_windows"] = share["n_windows"] / len(flags)
    share.to_csv(out / "route_share.csv", index=False, float_format="%.4f")

    sha, dirty = git_commit(exclude=[out.resolve()])
    meta = {
        "build_dir": str(args.build_dir),
        "errors": str(args.errors),
        "radius_m": 1000.0,
        "track_rms_m": 300.0,
        "track_steps": [0, 6, 12, 18, 24, 29],
        "reference_set": "train windows only",
        "n_boot": args.n_boot,
        "imo_twin_test_mmsis": list(IMO_TWIN_TEST_MMSIS),
        "git_commit": sha,
        "git_dirty": dirty,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
