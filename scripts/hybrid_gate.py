"""Evaluate the past-only gated hybrid (CV on straight tracks) against CV and the ensemble.

The threshold is chosen on the calibration split only (median ADE, subject to the mean ADE being at
most 1 % above the deep ensemble's mean ADE). The chosen gate is applied once to the test split.
The hybrid is a point forecast: no interval is reported for it (ADR 0035).

Usage::

    uv run python scripts/hybrid_gate.py --data-dir <dir with calib.npz and test.npz> \\
        --runs <run_s0> <run_s1> <run_s2> [--out reports/results/hybrid] [--threads 2] \\
        [--max-windows 5000]

Only the summary CSVs and meta.json are written. No predictions or npz files are written.
The run refuses a dirty git tree, so meta.json always names a commit; ``--allow-dirty``
overrides that and records ``git_dirty: true``.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aistraj.eval.bootstrap import paired_difference_ci, paired_median_difference_ci
from aistraj.eval.hybrid import gate_predictions, past_course_change_deg, select_threshold
from aistraj.eval.metrics import HORIZON_STEPS, displacement_errors, manoeuvre_labels
from aistraj.eval.run import (
    DirtyTreeError,
    load_split,
    predict_model,
    require_clean_tree,
    subsample,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS_DEG = (0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0)  # 0 routes only exactly straight tracks
HISTORY_K = 10  # history steps used for the course change (past only)
HORIZONS = {10: HORIZON_STEPS[10], 20: HORIZON_STEPS[20], 30: HORIZON_STEPS[30]}
N_BOOT = 1000
SEED = 0
TOL = 0.01  # mean ADE may exceed the ensemble's by at most 1 %


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def ade(err: np.ndarray) -> np.ndarray:
    """Per-window average displacement error over all future steps, shape (N,)."""
    return err.mean(axis=1)


def horizon_col(err: np.ndarray, step: int) -> np.ndarray:
    return err[:, step]


def describe(x: np.ndarray) -> tuple[float, float, float]:
    return float(np.mean(x)), float(np.median(x)), float(np.percentile(x, 90))


def predict_all(split: dict, runs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (CV, ensemble mean) predictions in the heading frame, both (N, T, 2)."""
    entry = {"name": "ensemble", "kind": "ensemble", "run_dirs": runs}
    pred, _ = predict_model(entry, split)
    cv = np.asarray(split["Y_cv"], dtype=np.float64)
    return cv, np.asarray(pred.mu, dtype=np.float64)


def calibrate(calib: dict, runs: list[str]) -> tuple[pd.DataFrame, dict | None, float]:
    cv_mu, ens_mu = predict_all(calib, runs)
    w = calib
    feat = past_course_change_deg(calib["hist_lat"], calib["hist_lon"], k=HISTORY_K)
    ens_ade = ade(displacement_errors(ens_mu, w))
    cv_ade = ade(displacement_errors(cv_mu, w))
    ens_mean = float(ens_ade.mean())
    rows: list[dict] = []
    for t in THRESHOLDS_DEG:
        mu = gate_predictions(cv_mu, ens_mu, feat, t)
        h_ade = ade(displacement_errors(mu, w))
        rows.append(
            {
                "threshold_deg": t,
                "share_routed_cv": float(np.mean(feat <= t)),
                "mean_ade_m": float(h_ade.mean()),
                "median_ade_m": float(np.median(h_ade)),
                "mean_ade_limit_m": (1.0 + TOL) * ens_mean,
                "mean_ok": bool(h_ade.mean() <= (1.0 + TOL) * ens_mean),
            }
        )
    rows.append(
        {
            "threshold_deg": np.nan,
            "share_routed_cv": 0.0,
            "mean_ade_m": ens_mean,
            "median_ade_m": float(np.median(ens_ade)),
            "mean_ade_limit_m": (1.0 + TOL) * ens_mean,
            "mean_ok": True,
        }
    )
    rows.append(
        {
            "threshold_deg": np.inf,
            "share_routed_cv": 1.0,
            "mean_ade_m": float(cv_ade.mean()),
            "median_ade_m": float(np.median(cv_ade)),
            "mean_ade_limit_m": (1.0 + TOL) * ens_mean,
            "mean_ok": bool(cv_ade.mean() <= (1.0 + TOL) * ens_mean),
        }
    )
    grid = pd.DataFrame(rows)
    grid_rows = [
        {
            "threshold": r["threshold_deg"],
            "mean_ade": r["mean_ade_m"],
            "median_ade": r["median_ade_m"],
        }
        for r in rows[: len(THRESHOLDS_DEG)]
    ]
    chosen = select_threshold(grid_rows, ens_mean, tol=TOL)
    grid["selected"] = False
    if chosen is not None:
        grid.loc[grid["threshold_deg"] == chosen["threshold"], "selected"] = True
    return grid, chosen, ens_mean


def test_tables(
    test: dict, runs: list[str], threshold: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    cv_mu, ens_mu = predict_all(test, runs)
    feat = past_course_change_deg(test["hist_lat"], test["hist_lon"], k=HISTORY_K)
    hyb_mu = gate_predictions(cv_mu, ens_mu, feat, threshold)
    err = {
        "cv": displacement_errors(cv_mu, test),
        "ensemble": displacement_errors(ens_mu, test),
        "hybrid": displacement_errors(hyb_mu, test),
    }
    routed = feat <= threshold
    mmsi = np.asarray(test["mmsi"])
    n_vessels = len(np.unique(mmsi))

    series = {m: {h: horizon_col(e, s) for h, s in HORIZONS.items()} for m, e in err.items()}
    for m, e in err.items():
        series[m]["ade"] = ade(e)

    summary_rows = []
    for m in ("cv", "ensemble", "hybrid"):
        share = float(routed.mean()) if m == "hybrid" else (1.0 if m == "cv" else 0.0)
        for name in (10, 20, 30, "ade"):
            mean, med, p90 = describe(series[m][name])
            summary_rows.append(
                {
                    "model": m,
                    "horizon_min": name,
                    "n_windows": len(mmsi),
                    "n_vessels": n_vessels,
                    "mean_m": mean,
                    "median_m": med,
                    "p90_m": p90,
                    "share_routed_cv": share,
                }
            )
    summary = pd.DataFrame(summary_rows)

    paired_rows = []
    for ref in ("cv", "ensemble"):
        for name in (10, 20, 30, "ade"):
            a = series["hybrid"][name]
            b = series[ref][name]
            est, lo, hi = paired_difference_ci(a, b, mmsi, n_boot=N_BOOT, seed=SEED)
            paired_rows.append(
                _pair_row(f"hybrid_minus_{ref}", name, "mean", est, lo, hi, len(mmsi), n_vessels)
            )
            est, lo, hi = paired_median_difference_ci(a, b, mmsi, n_boot=N_BOOT, seed=SEED)
            paired_rows.append(
                _pair_row(f"hybrid_minus_{ref}", name, "median", est, lo, hi, len(mmsi), n_vessels)
            )
    paired = pd.DataFrame(paired_rows)

    labels = manoeuvre_labels(np.asarray(test["Y"], dtype=np.float64))
    man_rows = []
    for lab in ("straight", "manoeuvring"):
        sel = labels == lab
        if not sel.any():
            continue
        sel_mmsi = mmsi[sel]
        nv = len(np.unique(sel_mmsi))
        for name in (10, 20, 30, "ade"):
            for m in ("cv", "ensemble", "hybrid"):
                x = series[m][name][sel]
                mean, med, p90 = describe(x)
                man_rows.append(
                    _man_row(lab, name, m, "mean", mean, np.nan, np.nan, int(sel.sum()), nv)
                )
                man_rows.append(
                    _man_row(lab, name, m, "median", med, np.nan, np.nan, int(sel.sum()), nv)
                )
                man_rows.append(
                    _man_row(lab, name, m, "p90", p90, np.nan, np.nan, int(sel.sum()), nv)
                )
            share = float(routed[sel].mean())
            man_rows.append(
                _man_row(
                    lab,
                    name,
                    "hybrid",
                    "share_routed_cv",
                    share,
                    np.nan,
                    np.nan,
                    int(sel.sum()),
                    nv,
                )
            )
            for ref in ("cv", "ensemble"):
                a = series["hybrid"][name][sel]
                b = series[ref][name][sel]
                est, lo, hi = paired_median_difference_ci(a, b, sel_mmsi, n_boot=N_BOOT, seed=SEED)
                man_rows.append(
                    _man_row(
                        lab,
                        name,
                        f"hybrid_minus_{ref}",
                        "paired_median_diff",
                        est,
                        lo,
                        hi,
                        int(sel.sum()),
                        nv,
                    )
                )
    by_man = pd.DataFrame(man_rows)

    sanity = {
        "test_10min_mean_m": {m: float(series[m][10].mean()) for m in ("cv", "ensemble", "hybrid")},
        "test_share_routed_cv": float(routed.mean()),
    }
    return summary, paired, by_man, sanity


def _pair_row(comparison, horizon, stat, est, lo, hi, n, nv) -> dict:
    return {
        "comparison": comparison,
        "horizon_min": horizon,
        "stat": stat,
        "estimate_m": est,
        "ci95_lo_m": lo,
        "ci95_hi_m": hi,
        "n_boot": N_BOOT,
        "n_windows": n,
        "n_vessels": nv,
    }


def _man_row(label, horizon, comparison, stat, est, lo, hi, n, nv) -> dict:
    return {
        "manoeuvre_future_label": label,
        "horizon_min": horizon,
        "comparison": comparison,
        "stat": stat,
        "estimate": est,
        "ci95_lo": lo,
        "ci95_hi": hi,
        "n_windows": n,
        "n_vessels": nv,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--runs", nargs=3, required=True, help="the three seed run directories")
    parser.add_argument("--out", default="reports/results/hybrid")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="write meta.json even if the git tree has uncommitted changes (git_dirty: true)",
    )
    args = parser.parse_args(argv)

    out_dir = _resolve(args.out)
    try:
        start_sha, _ = require_clean_tree(args.allow_dirty, watch_dir=out_dir)
    except DirtyTreeError as exc:
        raise SystemExit(str(exc)) from None

    torch.set_num_threads(args.threads)
    t_start = time.perf_counter()
    data_dir = _resolve(args.data_dir)
    runs = [str(_resolve(r)) for r in args.runs]
    out = _resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)

    calib = load_split(data_dir / "calib.npz")
    test = load_split(data_dir / "test.npz")
    if args.max_windows:
        calib = subsample(calib, args.max_windows, SEED)
        test = subsample(test, args.max_windows, SEED)

    grid, chosen, ens_mean = calibrate(calib, runs)
    grid.to_csv(out / "grid_calib.csv", index=False)
    if chosen is None:
        raise SystemExit("no threshold on the grid meets the mean-ADE constraint on calib")
    threshold = float(chosen["threshold"])

    summary, paired, by_man, sanity = test_tables(test, runs, threshold)
    summary.to_csv(out / "summary_test.csv", index=False)
    paired.to_csv(out / "paired_test.csv", index=False)
    by_man.to_csv(out / "by_manoeuvre_test.csv", index=False)

    # Only the files this run writes are excluded from the dirty check. HEAD must still be the
    # commit the run started from.
    own_outputs = [
        out / name
        for name in (
            "grid_calib.csv",
            "summary_test.csv",
            "paired_test.csv",
            "by_manoeuvre_test.csv",
            "meta.json",
        )
    ]
    try:
        commit, dirty = require_clean_tree(
            args.allow_dirty, exclude=own_outputs, expected_sha=start_sha
        )
    except DirtyTreeError as exc:
        raise SystemExit(str(exc)) from None

    meta = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "data_dir": str(data_dir),
        "runs": runs,
        "max_windows": args.max_windows,
        "n_calib_windows": int(len(calib["Y"])),
        "n_test_windows": int(len(test["Y"])),
        "n_test_vessels": int(len(np.unique(test["mmsi"]))),
        "gate": {
            "feature": "absolute course change (deg) over the last history_k steps, past only",
            "history_k": HISTORY_K,
            "route_to_cv_when": "feature <= threshold",
            "threshold_grid_deg": list(THRESHOLDS_DEG),
        },
        "selection": {
            "rule": "min median ADE on calib, s.t. mean ADE <= (1 + tol) * ensemble mean ADE",
            "tol": TOL,
            "ensemble_calib_mean_ade_m": ens_mean,
            "chosen_threshold_deg": threshold,
            "chosen_calib_mean_ade_m": chosen["mean_ade"],
            "chosen_calib_median_ade_m": chosen["median_ade"],
        },
        "metric": "ADE = mean over the 30 steps of the haversine error; horizon = step 9/19/29",
        "bootstrap": {"n_boot": N_BOOT, "seed": SEED, "unit": "mmsi (vessel cluster)"},
        "threads": args.threads,
        "sanity": sanity,
        "wall_seconds": round(time.perf_counter() - t_start, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")
    print(json.dumps({"threshold_deg": threshold, "out": str(out)}, indent=2))


if __name__ == "__main__":
    main()
