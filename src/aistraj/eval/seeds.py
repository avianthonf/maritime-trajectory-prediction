"""Seed statistics of the deep models, from an evaluate ``summary.csv`` (VES-14).

Each deep model is trained at several seeds, named ``<arm>_s<seed>``. The spread over seeds is
the sample standard deviation (ddof 1) of the per-seed mean and median errors. Models without a
seed suffix, such as ``stay_still`` and ``cv``, have no seeds and are skipped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aistraj.eval.ablation import group_arms

HORIZONS = ("10", "20", "30")
COLUMNS = [
    "arm",
    "horizon_min",
    "n_seeds",
    "mean_err_m",
    "mean_err_sd_m",
    "median_err_m",
    "median_err_sd_m",
]


def _sd(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1)) if values.size > 1 else float("nan")


def seed_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD over seeds of the per-seed mean and median error, per arm and horizon.

    ``summary`` has one row per model and horizon, as ``scripts/evaluate.py`` writes it.
    Only the 10, 20 and 30 minute rows are used. An arm with one seed has SD NaN.
    """
    rows_in = summary[summary["horizon"].astype(str).isin(HORIZONS)]
    arms = group_arms(sorted(set(rows_in["model"].astype(str))))
    rows: list[dict[str, object]] = []
    for arm, members in arms.items():
        for horizon in HORIZONS:
            sel = rows_in[
                rows_in["model"].astype(str).isin(members)
                & (rows_in["horizon"].astype(str) == horizon)
            ]
            mean = sel["mean_err_m"].to_numpy(dtype=np.float64)
            median = sel["median_err_m"].to_numpy(dtype=np.float64)
            rows.append(
                {
                    "arm": arm,
                    "horizon_min": int(horizon),
                    "n_seeds": int(mean.size),
                    "mean_err_m": float(mean.mean()),
                    "mean_err_sd_m": _sd(mean),
                    "median_err_m": float(median.mean()),
                    "median_err_sd_m": _sd(median),
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS)
