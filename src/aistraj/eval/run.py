"""Evaluate every model on the test split, with split conformal calibration on the calib split.

Pipeline (ADR 0009, 0012, 0013):

1. Load ``calib.npz`` and ``test.npz`` from ``data_dir``.
2. For each model entry, predict the calib and the test windows (``predict_model``).
3. Fit a ``ConformalCalibrator`` on the calib predictions. The score is Mahalanobis when the
   model gives covariances and Euclidean otherwise.
4. Summarise the test predictions and write the CSV files, the per-window errors and the
   vessel-cluster bootstrap intervals (ADR 0013).
5. Run the sanity checks of CLAUDE.md section (h) and write ``sanity.json``.

Nothing is fitted on the test split. The Kalman noise terms are fitted on train only.
Raw predictions are not written to disk: only summaries and per-window errors are.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from aistraj.data.windows import load_windows_npz
from aistraj.eval.conformal import ConformalCalibrator, raw_gaussian_coverage
from aistraj.eval.metrics import HORIZON_STEPS, LEVELS, displacement_errors, summarize
from aistraj.models.baselines import (
    KalmanCV,
    Prediction,
    constant_turn_rate,
    constant_velocity,
    stay_still,
)
from aistraj.train.data import WindowDataset
from aistraj.train.loop import load_model
from aistraj.train.predict import predict

REPO_ROOT = Path(__file__).resolve().parents[3]
BASELINES = ("stay_still", "cv", "ctrv", "kalman")
KALMAN_Q_GRID = np.logspace(-4, 0, 8)  # m^2/s^3, as scripts/fit_kalman.py
KALMAN_R_GRID = np.logspace(-2, 4, 9)  # m^2; extended below 1 m^2 for this evaluation (ADR 0009)
STEPS = (HORIZON_STEPS[10], HORIZON_STEPS[20], HORIZON_STEPS[30])
NAME_RE = re.compile(r"^[a-z0-9_]+$")

DEFAULTS: dict[str, Any] = {
    "data_dir": "data/processed/b8df54efb1b3/pilot",
    "out_dir": "reports/results",
    "models": None,  # required
    "kalman_params": "runs/kalman/kalman.json",
    "kalman_train": None,  # defaults to <data_dir>/train.npz
    "kalman_max_windows": 20000,
    "kalman_seed": 0,
    "levels": [0.5, 0.9],
    "coverage_curve_levels": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
    "bootstrap": {"n_boot": 1000, "seed": 0},
    "reference_model": "cv",
    "max_test_windows": None,
    "energy_samples": 100,
    "threads": 2,
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def resolve_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Fill defaults into ``cfg``, validate it, and return a new dict."""
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown evaluation keys: {sorted(unknown)}")
    out = {**DEFAULTS, **dict(cfg)}
    if not out["models"]:
        raise ValueError("config needs at least one entry under models")
    names: set[str] = set()
    for entry in out["models"]:
        name = entry.get("name", "")
        if not NAME_RE.match(name):
            raise ValueError(f"model name {name!r} must match [a-z0-9_]+")
        if name in names:
            raise ValueError(f"duplicate model name {name!r}")
        names.add(name)
        kind = entry.get("kind")
        if kind == "baseline":
            if entry.get("baseline") not in BASELINES:
                raise ValueError(f"{name}: baseline must be one of {BASELINES}")
        elif kind == "run":
            if not entry.get("run_dir"):
                raise ValueError(f"{name}: run entries need run_dir")
        else:
            raise ValueError(f"{name}: kind must be 'baseline' or 'run'")
        if int(entry.get("mc_samples", 0)) < 0:
            raise ValueError(f"{name}: mc_samples must be 0 or positive")
    if tuple(out["levels"]) != LEVELS:
        raise ValueError(f"levels must be {LEVELS}: summarize() fixes these levels")
    if out["reference_model"] not in names:
        raise ValueError(f"reference_model {out['reference_model']!r} is not in models")
    return out


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_split(path: Path) -> dict[str, np.ndarray]:
    return load_windows_npz(str(path))


def subsample(arrays: Mapping[str, np.ndarray], n: int, seed: int) -> dict[str, np.ndarray]:
    """A seeded, sorted subset of ``n`` windows, applied to every per-window array."""
    total = len(arrays["Y"])
    if n >= total:
        return dict(arrays)
    idx = np.sort(np.random.default_rng(seed).choice(total, size=n, replace=False))
    return {k: (v[idx] if np.ndim(v) > 0 and len(v) == total else v) for k, v in arrays.items()}


def data_hash(data_dir: Path) -> str:
    """Short SHA-256 over the calib and test files, so the report names the exact inputs."""
    digest = hashlib.sha256()
    for name in ("calib.npz", "test.npz"):
        digest.update((data_dir / name).read_bytes())
    return digest.hexdigest()[:12]


def git_commit() -> tuple[str, bool]:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        return head, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


# ---------------------------------------------------------------------------
# Kalman noise terms
# ---------------------------------------------------------------------------


def ensure_kalman_params(
    path: Path, train_path: Path, max_windows: int, seed: int
) -> dict[str, Any]:
    """Load the Kalman parameters, or fit them on train windows and save them to ``path``.

    The fit mirrors ``scripts/fit_kalman.py`` (same JSON layout, same q grid) but uses the
    wider r grid of ``KALMAN_R_GRID``. Only the train split is used (ADR 0009).
    """
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    arrays = load_windows_npz(str(train_path))
    X_seq, Y = arrays["X_seq"], arrays["Y"]
    n_total = int(X_seq.shape[0])
    if n_total == 0:
        raise ValueError(f"no windows in {train_path}")
    if n_total > max_windows:
        idx = np.sort(np.random.default_rng(seed).choice(n_total, size=max_windows, replace=False))
        X_seq, Y = X_seq[idx], Y[idx]
    t0 = time.perf_counter()
    model = KalmanCV().fit(X_seq, Y, KALMAN_Q_GRID, KALMAN_R_GRID)
    result = {
        **model.to_dict(),
        "nll": model.nll_,
        "n_windows_used": int(X_seq.shape[0]),
        "n_windows_total": n_total,
        "seed": seed,
        "q_grid": KALMAN_Q_GRID.tolist(),
        "r_grid": KALMAN_R_GRID.tolist(),
        "fit_seconds": round(time.perf_counter() - t0, 3),
        "train_path": str(train_path),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------


def _run_history_min(run_dir: Path) -> int | None:
    """The history length the run was trained with, from its saved config."""
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    value = ckpt["cfg"].get("history_min")
    return None if value is None else int(value)


def _predict_baseline(
    entry: Mapping[str, Any], split: Mapping[str, np.ndarray], kalman: Mapping[str, Any] | None
) -> Prediction:
    X_seq = np.asarray(split["X_seq"])
    sog0 = np.asarray(split["sog0"])
    T = int(np.asarray(split["Y"]).shape[1])
    kind = entry["baseline"]
    if kind == "stay_still":
        return stay_still(X_seq, T=T)
    if kind == "cv":
        return constant_velocity(X_seq, sog0, T=T)
    if kind == "ctrv":
        return constant_turn_rate(X_seq, sog0, T=T)
    if kalman is None:
        raise ValueError("kalman parameters are required for the kalman baseline")
    return KalmanCV.from_dict(kalman).predict(X_seq, T=T)


def predict_model(
    entry: Mapping[str, Any],
    split: Mapping[str, np.ndarray],
    *,
    kalman: Mapping[str, Any] | None = None,
    batch_size: int = 1024,
) -> tuple[Prediction, float]:
    """Predict every window of ``split``. Returns ``(Prediction, ms_per_window)``.

    Baselines are timed the same way as run models: the wall time of the prediction call,
    divided by the number of windows. Run models use the ``history_min`` stored in their
    checkpoint config, so a history-length ablation is scored on the history it was trained on.
    """
    n = len(split["Y"])
    if entry["kind"] == "baseline":
        t0 = time.perf_counter()
        pred = _predict_baseline(entry, split, kalman)
        return pred, 1000.0 * (time.perf_counter() - t0) / max(n, 1)
    run_dir = _resolve(entry["run_dir"])
    model = load_model(run_dir, which="best")
    dataset = WindowDataset(dict(split), history_min=_run_history_min(run_dir))
    return predict(
        model, dataset, batch_size=batch_size, mc_samples=int(entry.get("mc_samples", 0))
    )


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------


def coverage_rows(
    name: str,
    pred: Prediction,
    windows: Mapping[str, np.ndarray],
    calibrator: ConformalCalibrator,
    levels: tuple[float, ...],
) -> list[dict[str, Any]]:
    """Raw and conformal coverage and region area per horizon and level."""
    Y = np.asarray(windows["Y"], dtype=np.float64)
    N, T = Y.shape[:2]
    hits = calibrator.hits(pred.mu, pred.cov, Y)
    areas = calibrator.areas_km2(pred.cov)
    rows: list[dict[str, Any]] = []
    for horizon, step in HORIZON_STEPS.items():
        for p in levels:
            raw = (
                float(raw_gaussian_coverage(pred.mu, pred.cov, Y, p)[step])
                if pred.cov is not None
                else np.nan
            )
            area = np.broadcast_to(areas[p], (N, T))[:, step]
            rows.append(
                {
                    "model": name,
                    "horizon": horizon,
                    "level": p,
                    "raw_cov": raw,
                    "conformal_cov": float(hits[p][:, step].mean()),
                    "area_km2": float(area.mean()),
                    "area_km2_median": float(np.median(area)),
                }
            )
    return rows


def curve_rows(
    name: str,
    pred: Prediction,
    windows: Mapping[str, np.ndarray],
    calibrator: ConformalCalibrator,
    levels: tuple[float, ...],
) -> list[dict[str, Any]]:
    """Coverage against nominal level over the whole curve, raw and conformal, per horizon."""
    Y = np.asarray(windows["Y"], dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for p in levels:
        raw_all = (
            raw_gaussian_coverage(pred.mu, pred.cov, Y, p)
            if pred.cov is not None
            else np.full(Y.shape[1], np.nan)
        )
        conf_all = calibrator.hits(pred.mu, pred.cov, Y)[p].mean(axis=0)
        for horizon, step in HORIZON_STEPS.items():
            rows.append(
                {
                    "model": name,
                    "horizon": horizon,
                    "level": p,
                    "raw_cov": float(raw_all[step]),
                    "conformal_cov": float(conf_all[step]),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def evaluate(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Run every model and write the results. Returns a summary of what was written."""
    cfg = resolve_config(cfg)
    torch.set_num_threads(int(cfg["threads"]))
    t_start = time.perf_counter()
    data_dir = _resolve(cfg["data_dir"])
    out_dir = _resolve(cfg["out_dir"])
    (out_dir / "calibrators").mkdir(parents=True, exist_ok=True)

    calib = load_split(data_dir / "calib.npz")
    test = load_split(data_dir / "test.npz")
    if cfg["max_test_windows"]:
        test = subsample(test, int(cfg["max_test_windows"]), seed=0)

    kalman = None
    if any(m.get("baseline") == "kalman" for m in cfg["models"]):
        train_path = Path(cfg["kalman_train"]) if cfg["kalman_train"] else data_dir / "train.npz"
        kalman = ensure_kalman_params(
            _resolve(cfg["kalman_params"]),
            train_path,
            int(cfg["kalman_max_windows"]),
            int(cfg["kalman_seed"]),
        )

    levels = tuple(float(p) for p in cfg["levels"])
    curve = tuple(float(p) for p in cfg["coverage_curve_levels"])
    cal_levels = tuple(sorted(set(levels) | set(curve)))
    energy = int(cfg["energy_samples"]) or None
    timings: dict[str, dict[str, float]] = {}

    summaries: list[pd.DataFrame] = []
    coverage: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    per_window: dict[str, np.ndarray] = {}
    for entry in cfg["models"]:
        name = entry["name"]
        t0 = time.perf_counter()
        pred_cal, _ = predict_model(entry, calib, kalman=kalman)
        pred_test, ms_per_window = predict_model(entry, test, kalman=kalman)
        t_pred = time.perf_counter() - t0

        t1 = time.perf_counter()
        calibrator = ConformalCalibrator(levels=cal_levels).fit(
            pred_cal.mu, pred_cal.cov, calib["Y"]
        )
        summaries.append(
            summarize(
                name,
                pred_test.mu,
                pred_test.cov,
                test,
                calib=calibrator,
                inference_ms=ms_per_window,
                energy_samples=energy if pred_test.cov is not None else None,
            )
        )
        coverage += coverage_rows(name, pred_test, test, calibrator, levels)
        curves += curve_rows(name, pred_test, test, calibrator, curve)
        err = displacement_errors(pred_test.mu, test)
        per_window[name] = err[:, list(STEPS)]
        (out_dir / "calibrators" / f"{name}.json").write_text(
            json.dumps(calibrator.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        timings[name] = {
            "predict_s": round(t_pred, 3),
            "summarise_s": round(time.perf_counter() - t1, 3),
            "ms_per_window": round(ms_per_window, 4),
        }

    pd.concat(summaries, ignore_index=True).to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(coverage).to_csv(out_dir / "coverage.csv", index=False)
    pd.DataFrame(curves).to_csv(out_dir / "coverage_curve.csv", index=False)
    np.savez_compressed(out_dir / "per_window_errors.npz", mmsi=test["mmsi"], **per_window)

    return {
        "out_dir": str(out_dir),
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "timings": timings,
        "data_dir": str(data_dir),
        "kalman": kalman,
    }
