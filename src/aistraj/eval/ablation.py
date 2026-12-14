"""Paired differences of the ablation arms against the reference arm (ADR 0025, ADR 0032).

Each arm is trained at three seeds. The error of an arm is the mean over its seeds, window by
window, so an arm is one averaged predictor. Its difference from the reference arm is taken
per window on the same test windows. The confidence intervals resample vessels, not windows
(ADR 0013), because the windows of one vessel are correlated.

``per_window_errors.npz`` (written by ``scripts/evaluate.py``) holds, for every model name, an
[N, 3] array of displacement errors in metres at 10, 20 and 30 minutes, and the ``mmsi`` of each
window. Model names of the ablation runs are ``<arm>_s<seed>``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from aistraj.eval.bootstrap import paired_difference_ci, paired_median_difference_ci

HORIZONS = (10, 20, 30)  # minutes: the columns of each per-window error array, in this order
COLUMNS = [
    "arm",
    "horizon_min",
    "mean_diff_m",
    "mean_ci_lo",
    "mean_ci_hi",
    "median_diff_m",
    "median_ci_lo",
    "median_ci_hi",
    "seed_sd_m",
    "n_windows",
    "n_vessels",
]
_SEED_NAME = re.compile(r"^(?P<arm>[a-z0-9_]+)_s(?P<seed>\d+)$")


def group_arms(model_names: Sequence[str]) -> dict[str, list[str]]:
    """Group ``<arm>_s<seed>`` model names by arm, with the seeds sorted by name.

    Names without a seed suffix (the baselines, for example ``cv``) are left out.
    """
    arms: dict[str, list[str]] = {}
    for name in model_names:
        match = _SEED_NAME.match(name)
        if match:
            arms.setdefault(match.group("arm"), []).append(name)
    return {arm: sorted(members) for arm, members in sorted(arms.items())}


def read_per_window(path: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Read ``per_window_errors.npz``. Returns the errors by model name and the window MMSI."""
    with np.load(path, allow_pickle=False) as npz:
        mmsi = np.asarray(npz["mmsi"])
        per_window = {
            key: np.asarray(npz[key], dtype=np.float64) for key in npz.files if key != "mmsi"
        }
    return per_window, mmsi


def seed_averaged(per_window: Mapping[str, np.ndarray], members: Sequence[str]) -> np.ndarray:
    """Mean over seeds of the per-window errors. Returns an [N, 3] array."""
    return np.mean([np.asarray(per_window[m], dtype=np.float64) for m in members], axis=0)


def ablation_paired_table(
    per_window: Mapping[str, np.ndarray],
    mmsi,
    arms: Mapping[str, Sequence[str]],
    reference: str,
    n_boot: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """Each arm against the reference arm, at 10, 20 and 30 minutes.

    ``arms`` maps an arm name to the model names of its seeds. The reference arm is not a row.
    A difference is arm minus reference, so a negative value means the arm has the smaller
    error. ``mean_diff_m`` is the mean of the per-window difference. ``median_diff_m`` is the
    median of the arm's errors minus the median of the reference's errors (the two medians are
    not paired window by window). Both intervals are vessel-cluster bootstrap intervals with
    ``n_boot`` resamples and ``seed``.

    ``seed_sd_m`` is the sample standard deviation (ddof 1) over the arm's seeds of its per-seed
    mean error. It is NaN for an arm with one seed.
    """
    if reference not in arms:
        raise ValueError(f"reference arm {reference!r} is not among the arms")
    labels = np.asarray(mmsi)
    if labels.ndim != 1:
        raise ValueError("mmsi must be one-dimensional: one vessel per window")
    n_windows = labels.shape[0]
    for arm, members in arms.items():
        if not members:
            raise ValueError(f"arm {arm!r} has no models")
        for name in members:
            if name not in per_window:
                raise ValueError(f"model {name!r} has no per-window errors")
            shape = np.shape(per_window[name])
            if shape != (n_windows, len(HORIZONS)):
                raise ValueError(
                    f"{name}: expected shape {(n_windows, len(HORIZONS))}, got {shape}"
                )

    ref_err = seed_averaged(per_window, arms[reference])
    n_vessels = int(len(np.unique(labels)))
    rows: list[dict[str, object]] = []
    for arm, members in arms.items():
        if arm == reference:
            continue
        arm_err = seed_averaged(per_window, members)
        # Per-seed mean error at each horizon, shape [seeds, 3]; its spread over seeds.
        seed_means = np.array(
            [np.asarray(per_window[m], dtype=np.float64).mean(axis=0) for m in members]
        )
        seed_sd = np.std(seed_means, axis=0, ddof=1) if len(members) > 1 else np.full(3, np.nan)
        for j, horizon in enumerate(HORIZONS):
            mean_d, mean_lo, mean_hi = paired_difference_ci(
                arm_err[:, j], ref_err[:, j], labels, n_boot=n_boot, seed=seed
            )
            med_d, med_lo, med_hi = paired_median_difference_ci(
                arm_err[:, j], ref_err[:, j], labels, n_boot=n_boot, seed=seed
            )
            rows.append(
                {
                    "arm": arm,
                    "horizon_min": horizon,
                    "mean_diff_m": mean_d,
                    "mean_ci_lo": mean_lo,
                    "mean_ci_hi": mean_hi,
                    "median_diff_m": med_d,
                    "median_ci_lo": med_lo,
                    "median_ci_hi": med_hi,
                    "seed_sd_m": float(seed_sd[j]),
                    "n_windows": n_windows,
                    "n_vessels": n_vessels,
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS)
