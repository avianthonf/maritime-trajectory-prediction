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
import warnings
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import trim_mean

from aistraj.data.splits import WINDOW_SPLITS, check_no_leakage
from aistraj.data.windows import load_windows_npz
from aistraj.eval.bootstrap import (
    cluster_bootstrap_ci,
    paired_difference_ci,
    paired_median_difference_ci,
)
from aistraj.eval.conformal import (
    AdaptiveConformal,
    AdaptiveRun,
    ConformalCalibrator,
    MondrianCalibrator,
    raw_gaussian_coverage,
)
from aistraj.eval.metrics import (
    HORIZON_STEPS,
    LEVELS,
    breakdown,
    displacement_errors,
    manoeuvre_labels,
    speed_band_labels,
    summarize,
)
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
BREAKDOWNS = ("ship_group", "speed_band", "manoeuvre")
MONDRIAN_BY = ("ship_group", "speed_band")  # the group kinds a Mondrian calibrator may use
DENSITY_BINS = ("low", "medium", "high")  # ADR 0030: 0-2, 3-9 and 10+ vessels within 5 km
BREAKDOWN_FILE_STEM = {"density_bin": "density"}  # breakdown_density.csv (ADR 0030)
NAME_RE = re.compile(r"^[a-z0-9_]+$")
COVERAGE_TOLERANCE_PTS = 5.0  # CLAUDE.md (h): "within a few points"; fixed at 5 for the check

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
    "ship_groups": None,  # restrict calib and test to these ship groups (transfer subset)
    "source_ship_groups": None,  # train groups checked against ship_groups (ADR 0040)
    "calib_ship_groups": None,  # calibration groups when they differ from ship_groups (ADR 0040)
    "coverage_by_group": False,  # write coverage_by_group.csv (ADR 0029); off keeps old outputs
    "mondrian_by": None,  # null, "ship_group" or "speed_band": per-group thresholds (ADR 0029)
    "mondrian_min_count": 200,  # fewer calibration windows in a group: global fallback
    "aci": False,  # adaptive variant <model>_aci, time-ordered test set (ADR 0029)
    "aci_gamma": 0.005,  # step size of the online miscoverage update (Gibbs and Candes 2021)
    "density_breakdown": False,  # breakdown_density.csv from density_test.parquet (ADR 0030)
    "flag_variants": False,  # summary_unflagged.csv and flags.json (ADR 0027)
    "robust_summary": False,  # summary_robust.csv: quantiles and trimmed mean of the error
    "skill_vs": None,  # skill.csv: per-window skill against this model (null = off)
    "energy_samples": 100,
    "threads": 2,
    "test_dir": None,  # build folder of the test splits; null = data_dir (ADR 0041)
    "test_splits": ["test"],  # windows evaluated as test, concatenated in this order (ADR 0041)
    "test_exclude_vessels_in": None,  # drop test vessels that appear in this npz (ADR 0041)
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
        elif kind == "ensemble":
            if len(entry.get("run_dirs") or []) < 2:
                raise ValueError(f"{name}: ensemble entries need at least two run_dirs")
        elif kind == "predictions":
            if not entry.get("path"):
                raise ValueError(
                    f"{name}: predictions entries need path (a predictions.npz, or a run "
                    "directory with predictions_<split>.npz files)"
                )
        else:
            raise ValueError(f"{name}: kind must be 'baseline', 'run', 'ensemble' or 'predictions'")
        if int(entry.get("mc_samples", 0)) < 0:
            raise ValueError(f"{name}: mc_samples must be 0 or positive")
    if out["mondrian_by"] not in (None, *MONDRIAN_BY):
        raise ValueError(f"mondrian_by must be null or one of {MONDRIAN_BY}")
    if int(out["mondrian_min_count"]) < 1:
        raise ValueError("mondrian_min_count must be at least 1")
    if not float(out["aci_gamma"]) > 0.0:
        raise ValueError("aci_gamma must be positive")
    if tuple(out["levels"]) != LEVELS:
        raise ValueError(f"levels must be {LEVELS}: summarize() fixes these levels")
    if out["reference_model"] not in names:
        raise ValueError(f"reference_model {out['reference_model']!r} is not in models")
    if out["skill_vs"] is not None and out["skill_vs"] not in names:
        raise ValueError(f"skill_vs {out['skill_vs']!r} is not in models")
    if out["source_ship_groups"] and not out["ship_groups"]:
        raise ValueError("source_ship_groups needs ship_groups (the target subset)")
    if out["calib_ship_groups"] and not out["ship_groups"]:
        raise ValueError("calib_ship_groups needs ship_groups (the target subset)")
    if not out["test_splits"] or not set(out["test_splits"]) <= set(WINDOW_SPLITS):
        raise ValueError(f"test_splits must be a non-empty subset of {WINDOW_SPLITS}")
    return out


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_split(path: Path) -> dict[str, np.ndarray]:
    return load_windows_npz(str(path))


def concat_windows(parts: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Stack several split dicts window by window. Every part must hold the same arrays."""
    keys = set(parts[0])
    for part in parts[1:]:
        if set(part) != keys:
            raise ValueError("split files hold different arrays and cannot be concatenated")
    return {k: np.concatenate([np.asarray(p[k]) for p in parts]) for k in parts[0]}


def load_test(
    test_dir: Path, splits: Sequence[str], exclude_vessels_in: Path | None
) -> dict[str, np.ndarray]:
    """The test windows: the listed splits of ``test_dir``, concatenated (ADR 0041).

    With ``exclude_vessels_in``, every window whose MMSI appears in that split file is dropped,
    so the result holds only vessels that the file's split never saw.
    """
    test = concat_windows([load_split(test_dir / f"{s}.npz") for s in splits])
    if exclude_vessels_in is not None:
        seen = np.unique(split_vessels(exclude_vessels_in))
        keep = ~np.isin(np.asarray(test["mmsi"]), seen)
        if not keep.any():
            raise ValueError(f"every test window belongs to a vessel in {exclude_vessels_in}")
        test = take_windows(test, keep)
    return test


def restrict_to_groups(arrays: Mapping[str, np.ndarray], groups: list[str]) -> dict[str, Any]:
    """Keep only the windows whose ``ship_group`` is in ``groups``, in every per-window array."""
    if "ship_group" not in arrays:
        raise ValueError("ship_groups needs the ship_group array in the windows")
    total = len(arrays["Y"])
    keep = np.isin(np.asarray(arrays["ship_group"]).astype(str), list(groups))
    if not keep.any():
        raise ValueError(f"no windows in ship groups {groups}")
    return {k: (v[keep] if np.ndim(v) > 0 and len(v) == total else v) for k, v in arrays.items()}


def assert_no_transfer_vessel_overlap(
    train_path: Path,
    test: Mapping[str, np.ndarray],
    source_groups: list[str],
    target_groups: list[str],
) -> None:
    """Raise if a vessel has train windows and target-test windows (ADR 0040).

    Train windows of the source and target groups are labelled "train" and target-test windows
    "test", so ``check_no_leakage`` flags any vessel that appears in both. Only the ``mmsi`` and
    ``ship_group`` arrays of ``train_path`` are read.
    """
    with np.load(train_path) as z:
        train_mmsi = z["mmsi"]
        train_groups = z["ship_group"].astype(str)
    train_keep = np.isin(train_groups, [*source_groups, *target_groups])
    test_keep = np.isin(np.asarray(test["ship_group"]).astype(str), target_groups)
    labels = np.concatenate(
        [np.full(int(train_keep.sum()), "train"), np.full(int(test_keep.sum()), "test")]
    )
    vessels = np.concatenate([train_mmsi[train_keep], np.asarray(test["mmsi"])[test_keep]])
    check_no_leakage(labels, vessels)


def subsample(arrays: Mapping[str, np.ndarray], n: int, seed: int) -> dict[str, np.ndarray]:
    """A seeded, sorted subset of ``n`` windows, applied to every per-window array."""
    total = len(arrays["Y"])
    if n >= total:
        return dict(arrays)
    idx = np.sort(np.random.default_rng(seed).choice(total, size=n, replace=False))
    return {k: (v[idx] if np.ndim(v) > 0 and len(v) == total else v) for k, v in arrays.items()}


def load_density(data_dir: Path, windows: Mapping[str, np.ndarray]) -> np.ndarray:
    """The density bin of each test window, read from ``density_test.parquet`` (ADR 0030).

    The sidecar has the same row order as the split file. Its ``mmsi`` and ``t0`` must equal
    the split's row for row, so a sidecar built from another split raises here rather than
    giving bins for the wrong windows. Call this on the full test split, before any subsample
    or group restriction.
    """
    path = data_dir / "density_test.parquet"
    if not path.exists():
        raise FileNotFoundError(f"density_breakdown needs {path} (ADR 0030)")
    frame = pd.read_parquet(path, columns=["mmsi", "t0", "density_bin"])
    n = len(windows["Y"])
    if len(frame) != n:
        raise ValueError(f"{path.name} has {len(frame)} rows, the test split has {n} windows")
    if not np.array_equal(frame["mmsi"].to_numpy(np.int64), np.asarray(windows["mmsi"], np.int64)):
        raise ValueError(f"{path.name}: mmsi does not match the test split row for row")
    if not np.array_equal(frame["t0"].to_numpy(np.int64), np.asarray(windows["t0"], np.int64)):
        raise ValueError(f"{path.name}: t0 does not match the test split row for row")
    bins = frame["density_bin"].astype(object).to_numpy()
    if not np.isin(bins, DENSITY_BINS).all():
        raise ValueError(f"{path.name}: density_bin must be one of {DENSITY_BINS}")
    return bins


FLAG_NAMES = ("flag_jump", "flag_speed_mismatch", "flagged")  # ADR 0027
ROBUST_TRIM = 0.05  # each tail of the errors is cut by this share for the trimmed mean
ROBUST_HORIZONS = (10, 20, 30)  # the columns of per_window_errors, in minutes


def robust_stats(err) -> dict[str, float]:
    """Count, mean, median, p90, p95, p99 and the trimmed mean of 1-D errors in metres.

    The trimmed mean drops ``int(ROBUST_TRIM * n)`` of the smallest and of the largest errors
    (``scipy.stats.trim_mean``) before averaging. The quantiles use numpy's default linear
    interpolation.
    """
    x = np.asarray(err, dtype=np.float64)
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p90": float(np.percentile(x, 90)),
        "p95": float(np.percentile(x, 95)),
        "p99": float(np.percentile(x, 99)),
        "trimmed_mean_5pct": float(trim_mean(x, ROBUST_TRIM)),
    }


SKILL_MIN_REF_M = 1.0  # windows whose reference error is below this have no defined skill


def skill_rows(
    per_window: Mapping[str, np.ndarray],
    reference: str,
    labels_by_kind: Mapping[str, np.ndarray],
    mmsi: np.ndarray,
    n_boot: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Skill of each model against ``reference``, per horizon and segment (audit item 9).

    Per window, skill = 1 - err_model / err_ref. Windows whose reference error is below
    ``SKILL_MIN_REF_M`` are dropped, because the ratio is unstable there; the count dropped is
    reported. Segments are the whole test set, each manoeuvre label, each density bin (when
    ``density_bin`` is in ``labels_by_kind``) and each ship group. ``share_better`` is the share
    of windows where the model's error is below the reference's, with a vessel-cluster 95 %
    interval. ``median_diff_m`` is the median model error minus the median reference error,
    with a vessel-cluster interval from ``paired_median_difference_ci``.
    """
    ref = np.asarray(per_window[reference], dtype=np.float64)
    mmsi = np.asarray(mmsi)
    segments: list[tuple[str, str, np.ndarray]] = [("all", "all", np.ones(len(mmsi), bool))]
    for kind in ("manoeuvre", "density_bin", "ship_group"):
        if kind not in labels_by_kind:
            continue
        labels = labels_by_kind[kind]
        for label in sorted({str(lab) for lab in labels if lab is not None}):
            segments.append((kind, label, np.asarray(labels == label, dtype=bool)))
    rows: list[dict[str, Any]] = []
    for name, err in per_window.items():
        if name == reference:
            continue
        err = np.asarray(err, dtype=np.float64)
        for j, horizon in enumerate(ROBUST_HORIZONS):
            for kind, label, mask in segments:
                er_all = ref[:, j]
                keep = mask & (er_all >= SKILL_MIN_REF_M)
                row: dict[str, Any] = {
                    "model": name,
                    "reference": reference,
                    "horizon": horizon,
                    "segment_kind": kind,
                    "segment": label,
                    "n_windows": int(keep.sum()),
                    "n_vessels": int(len(np.unique(mmsi[keep]))),
                    "n_dropped_ref_below_1m": int((mask & ~keep).sum()),
                }
                if row["n_windows"] == 0:
                    row.update(
                        median_skill=np.nan,
                        share_better=np.nan,
                        share_better_lo=np.nan,
                        share_better_hi=np.nan,
                        median_err_model_m=np.nan,
                        median_err_ref_m=np.nan,
                        median_diff_m=np.nan,
                        median_diff_lo=np.nan,
                        median_diff_hi=np.nan,
                    )
                    rows.append(row)
                    continue
                em, er = err[keep, j], er_all[keep]
                share, s_lo, s_hi = cluster_bootstrap_ci(
                    (em < er).astype(np.float64), mmsi[keep], n_boot=n_boot, seed=seed
                )
                _, d_lo, d_hi = paired_median_difference_ci(
                    em, er, mmsi[keep], n_boot=n_boot, seed=seed
                )
                row.update(
                    median_skill=float(np.median(1.0 - em / er)),
                    share_better=share,
                    share_better_lo=s_lo,
                    share_better_hi=s_hi,
                    median_err_model_m=float(np.median(em)),
                    median_err_ref_m=float(np.median(er)),
                    median_diff_m=float(np.median(em) - np.median(er)),
                    median_diff_lo=d_lo,
                    median_diff_hi=d_hi,
                )
                rows.append(row)
    return rows


def robust_rows(per_window: Mapping[str, np.ndarray], flagged: np.ndarray) -> list[dict[str, Any]]:
    """Robust error statistics per model and horizon, on all windows and on unflagged ones.

    ``per_window[name]`` is [N, 3] with the errors at 10, 20 and 30 minutes, and ``flagged``
    is the [N] quality flag of each window (ADR 0027).
    """
    flagged = np.asarray(flagged, dtype=bool)
    rows: list[dict[str, Any]] = []
    for name, err in per_window.items():
        for j, horizon in enumerate(ROBUST_HORIZONS):
            for subset, keep in (("all", np.ones_like(flagged)), ("unflagged", ~flagged)):
                rows.append(
                    {
                        "model": name,
                        "horizon": horizon,
                        "subset": subset,
                        **robust_stats(err[keep, j]),
                    }
                )
    return rows


def take_windows(arrays: Mapping[str, np.ndarray], keep: np.ndarray) -> dict[str, Any]:
    """The windows where ``keep`` is True, in every per-window array."""
    total = len(arrays["Y"])
    return {k: (v[keep] if np.ndim(v) > 0 and len(v) == total else v) for k, v in arrays.items()}


def flag_rates(windows: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Counts and rates of each quality flag over the evaluated test windows (ADR 0027)."""
    n = len(windows["Y"])
    flagged = np.asarray(windows["flagged"], dtype=bool)
    out: dict[str, Any] = {"n_test_windows": n, "n_unflagged_windows": int((~flagged).sum())}
    for name in FLAG_NAMES:
        flag = np.asarray(windows[name], dtype=bool)
        out[name] = {"count": int(flag.sum()), "rate": float(flag.mean()) if n else float("nan")}
    return out


def data_hash(data_dir: Path, test_dir: Path, test_splits: Sequence[str]) -> str:
    """Short SHA-256 over the calib and test files, so the report names the exact inputs."""
    digest = hashlib.sha256()
    digest.update((data_dir / "calib.npz").read_bytes())
    for name in test_splits:
        digest.update((test_dir / f"{name}.npz").read_bytes())
    return digest.hexdigest()[:12]


def _status_lines(exclude: Sequence[Path] = ()) -> list[str]:
    """The ``git status --porcelain`` entries, all untracked files listed, minus ``exclude``."""
    pathspecs = ["."]
    for path in exclude:
        try:
            rel = Path(path).resolve().relative_to(REPO_ROOT.resolve())
        except ValueError:
            continue
        if rel != Path("."):
            pathspecs.append(f":(exclude,literal){rel.as_posix()}")
    out = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", *pathspecs],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [line for line in out.splitlines() if line.strip()]


def git_commit(exclude: Sequence[Path] = ()) -> tuple[str, bool]:
    """Return ``(HEAD sha, dirty)``. ``dirty`` is True if any tracked or untracked change exists.

    Paths in ``exclude`` are left out of the dirty check, so a run may write its own outputs
    into a tracked folder without making its own tree dirty. A path outside REPO_ROOT cannot
    dirty the tree, so it is skipped. A git failure returns ``("unknown", True)``.
    """
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        return head, bool(_status_lines(exclude))
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


class DirtyTreeError(RuntimeError):
    """Results were about to be written from a tree with uncommitted changes."""


def _dirt_under_hint(watch_dir: Path) -> str:
    """A sentence naming the uncommitted files under ``watch_dir``, or "" if there are none."""
    root = REPO_ROOT.resolve()
    watched = watch_dir.resolve()
    try:
        rel_dir = watched.relative_to(root).as_posix()
    except ValueError:
        return ""
    under = []
    for line in _status_lines():
        entry = line[3:].split(" -> ")[-1].strip().strip('"')
        if (root / entry).resolve().is_relative_to(watched):
            under.append(entry)
    if not under:
        return ""
    return (
        f"The uncommitted changes include files under {rel_dir} (perhaps left by a refused run); "
        f"restore them with `git checkout -- {rel_dir}`. "
    )


def require_clean_tree(
    allow_dirty: bool,
    exclude: Sequence[Path] = (),
    expected_sha: str | None = None,
    watch_dir: Path | None = None,
) -> tuple[str, bool]:
    """Return ``(sha, dirty)`` from ``git_commit``, refusing a dirty tree unless ``allow_dirty``.

    meta.json must tie the numbers to a commit. A dirty tree, or a git failure (reported as
    dirty by ``git_commit``), gives numbers no commit reproduces, so it raises
    ``DirtyTreeError`` unless the caller passes ``allow_dirty``. The dirty flag is still
    recorded in that case.

    ``exclude`` is passed to ``git_commit``: the run's own outputs are not dirt. If
    ``expected_sha`` is given and HEAD differs from it, the commit moved during the run; that
    counts as dirty.

    ``watch_dir`` is the run's output folder. When the refusal is about dirt inside it, the
    message says so: an earlier refused run may have left files there.
    """
    sha, dirty = git_commit(exclude)
    if sha == "unknown":
        # git could not answer, so there is no commit to compare with expected_sha.
        if not allow_dirty:
            raise DirtyTreeError(
                "git could not report the repository state, so meta.json cannot tie the results "
                "to a commit. Check that git works in this checkout, or pass --allow-dirty to "
                "write meta.json with git_dirty: true."
            )
        return sha, True
    moved = expected_sha is not None and sha != expected_sha
    if moved:
        dirty = True
    if dirty and not allow_dirty:
        if moved:
            raise DirtyTreeError(
                f"HEAD changed during the run (from {expected_sha[:12]} to {sha[:12]}). "
                "Results must come from one clean commit, so meta.json cannot tie them to one. "
                "Do not commit or check out while a run is writing; rerun, or pass "
                "--allow-dirty to write meta.json with git_dirty: true."
            )
        hint = _dirt_under_hint(watch_dir) if watch_dir is not None else ""
        raise DirtyTreeError(
            hint + "The git tree has uncommitted changes (or git could not report its state). "
            "Results must come from a clean commit, so meta.json cannot tie them to one. "
            "Commit or stash your changes and rerun, or pass --allow-dirty to write "
            "meta.json with git_dirty: true."
        )
    return sha, dirty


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


def _predict_run(
    run_dir: str, split: Mapping[str, np.ndarray], mc_samples: int, batch_size: int
) -> tuple[Prediction, float]:
    path = _resolve(run_dir)
    model = load_model(path, which="best", device="auto")
    # MC dropout draws from the global torch RNG, so seed it for a repeatable result.
    torch.manual_seed(0)
    dataset = WindowDataset(dict(split), history_min=_run_history_min(path))
    return predict(model, dataset, batch_size=batch_size, mc_samples=mc_samples)


def combine_ensemble(preds: list[Prediction]) -> Prediction:
    """Moment-match equally weighted members into one Gaussian per step.

    The mean is the mean of the member means. The covariance is the mean of the member
    covariances plus the covariance of the member means, as in the MC dropout combination
    of ``aistraj.train.predict``.
    """
    mus = np.stack([p.mu for p in preds])
    mu = mus.mean(axis=0)
    spread = np.mean([(m - mu)[..., :, None] * (m - mu)[..., None, :] for m in mus], axis=0)
    cov = np.mean([p.cov for p in preds], axis=0) + spread
    return Prediction(mu=mu, cov=cov)


# ---------------------------------------------------------------------------
# Precomputed predictions (kind "predictions")
# ---------------------------------------------------------------------------
# Some models are too slow to run on 158k windows on this CPU: the TrAISformer samples 16
# trajectories per window. Their predictions are made once on a GPU (scripts/modal_predict.py),
# saved to predictions.npz, and read here. A split is matched by the SHA-1 of its targets, so a
# file made from one split cannot be scored on another.

PREDICTION_SPLIT_SUFFIX = "_y_sha1"
BESTOFN_VARIANTS = ("best_step", "best_traj")  # oracle best-of-N errors, see bestofn_rows
# One file per split, as scripts/modal_predict.py writes them. Benchmark files (_limitN) do not
# match, so they are never read as predictions of the full split.
PREDICTIONS_SPLIT_FILE_RE = re.compile(r"predictions_(calib|test)\.npz")
_STORE_CACHE: dict[tuple[str, tuple[tuple[str, int, int], ...]], dict[str, np.ndarray]] = {}


def y_sha1(Y) -> str:
    """SHA-1 of the targets as float32. ``scripts/modal_predict.py`` stores this per split."""
    return hashlib.sha1(np.ascontiguousarray(Y, dtype=np.float32).tobytes()).hexdigest()


def prediction_files(path: Path) -> list[Path]:
    """The files behind a predictions entry.

    ``path`` is either one predictions.npz that holds every split, or a run directory that holds
    ``predictions_<split>.npz`` per split. The directory's split files are read in name order.
    """
    if not path.is_dir():
        return [path]
    files = sorted(p for p in path.iterdir() if PREDICTIONS_SPLIT_FILE_RE.fullmatch(p.name))
    if not files:
        raise FileNotFoundError(f"no predictions_<split>.npz files in {path}")
    return files


def _load_store(path: Path) -> dict[str, np.ndarray]:
    """Every array of a predictions entry, read once per set of files (keyed by path and stats).

    Split files from one run carry the same ``config_hash``. Files that disagree are refused,
    because their splits would then come from different models.
    """
    files = prediction_files(path)
    stats = tuple((str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in files)
    key = (str(path), stats)
    if key not in _STORE_CACHE:
        _STORE_CACHE.clear()  # one set of files at a time keeps the memory bounded
        store: dict[str, np.ndarray] = {}
        for f in files:
            with np.load(f, allow_pickle=False) as npz:
                for k in npz.files:
                    if k == "config_hash" and str(store.get(k, npz[k])) != str(npz[k]):
                        raise ValueError(f"{path}: split files come from different models")
                    store[k] = npz[k]
        _STORE_CACHE[key] = store
    return _STORE_CACHE[key]


def _matching_split(store: Mapping[str, np.ndarray], split: Mapping[str, np.ndarray]) -> str:
    """The stored split whose targets hash to the same value as ``split["Y"]``."""
    digest = y_sha1(split["Y"])
    names = sorted(
        k[: -len(PREDICTION_SPLIT_SUFFIX)] for k in store if k.endswith(PREDICTION_SPLIT_SUFFIX)
    )
    for name in names:
        if str(store[f"{name}{PREDICTION_SPLIT_SUFFIX}"]) == digest:
            n = int(store[f"{name}_n"])
            if n != len(split["Y"]):
                raise ValueError(
                    f"predictions for split {name!r} hold {n} windows, not {len(split['Y'])}"
                )
            return name
    raise ValueError(
        f"precomputed predictions do not match this split (stored splits: {names}). They only "
        "work on the full, unmodified split they were made from: no ship_groups restriction, no "
        "max_test_windows subsample, and the same data_dir. Regenerate them with "
        "scripts/modal_predict.py for this split, or evaluate on the full split."
    )


def _check_predictions_config(entry: Mapping[str, Any], store: Mapping[str, np.ndarray]) -> None:
    """Refuse predictions whose ``config_hash`` is not the one the entry names.

    The entry may name the model with ``config_hash`` (the hash itself) or ``run`` (a run
    directory, whose summary.json holds its hash). The stored hash is the checkpoint's
    (scripts/modal_predict.py). With neither key the predictions are used and a warning says
    the hash was not checked.
    """
    expected: dict[str, str] = {}
    if entry.get("config_hash"):
        expected["config_hash"] = str(entry["config_hash"])
    if entry.get("run"):
        summary_path = _resolve(entry["run"]) / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected["run"] = str(summary["config_hash"])
    if not expected:
        warnings.warn(
            f"{entry['name']}: no run or config_hash given, so the predictions' config hash "
            "is not checked",
            stacklevel=3,
        )
        return
    stored = str(store["config_hash"]) if "config_hash" in store else None
    for source, value in expected.items():
        if stored is None:
            raise ValueError(
                f"{entry['name']}: the predictions files hold no config_hash, so {source} "
                "cannot be checked; regenerate them with scripts/modal_predict.py"
            )
        if stored != value:
            raise ValueError(
                f"{entry['name']}: the predictions were made from config {stored}, "
                f"not {source} {value}"
            )


def _predict_precomputed(
    entry: Mapping[str, Any], split: Mapping[str, np.ndarray]
) -> tuple[Prediction, float]:
    store = _load_store(_resolve(entry["path"]))
    _check_predictions_config(entry, store)
    name = _matching_split(store, split)
    mu = np.asarray(store[f"{name}_mu"], dtype=np.float64)
    if mu.shape[0] != len(split["Y"]):
        raise ValueError(
            f"{entry['name']}: stored mu has {mu.shape[0]} windows, the split has {len(split['Y'])}"
        )
    cov = np.asarray(store[f"{name}_cov"], dtype=np.float64) if f"{name}_cov" in store else None
    ms = float(store.get(f"ms_per_window_{name}", np.nan))
    return Prediction(mu=mu, cov=cov), ms


def bestofn_rows(
    name: str, entry: Mapping[str, Any], test: Mapping[str, np.ndarray]
) -> list[dict[str, Any]]:
    """Best-of-N oracle errors of a predictions entry on the test split, in metres.

    ``best_step`` is the smallest of the N samples' errors at each step. ``best_traj`` is the
    error of the sample whose whole trajectory is closest to the target. Both use the true
    target to pick the sample, so they bound what a perfect selector could reach. They are not
    forecasts and must not be read as one. The horizon column follows ``HORIZON_STEPS``. Returns
    no rows when the file has no best-of-N arrays.
    """
    store = _load_store(_resolve(entry["path"]))
    _check_predictions_config(entry, store)
    split = _matching_split(store, test)
    keys = {v: f"{split}_{v}_err" for v in BESTOFN_VARIANTS}
    if not all(k in store for k in keys.values()):
        return []
    rows: list[dict[str, Any]] = []
    for variant, key in keys.items():
        err = np.asarray(store[key], dtype=np.float64)
        for horizon, step in HORIZON_STEPS.items():
            x = err[:, step]
            rows.append(
                {
                    "model": name,
                    "variant": variant,
                    "horizon_min": horizon,
                    "mean_m": float(x.mean()),
                    "median_m": float(np.median(x)),
                    "n": int(x.size),
                }
            )
    return rows


def inference_device(entry: Mapping[str, Any]) -> str:
    """Where the entry's ``inference_ms_per_sample`` was measured: "gpu" or "cpu".

    Precomputed predictions were sampled on a Modal GPU (scripts/modal_predict.py). Baselines
    run in NumPy on the CPU. Run and ensemble entries use the device torch sees here, as
    ``device="auto"`` does, so they are "gpu" only when CUDA is visible.
    """
    if entry["kind"] == "predictions":
        return "gpu"
    if entry["kind"] == "baseline":
        return "cpu"
    return "gpu" if torch.cuda.is_available() else "cpu"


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
    An ensemble entry predicts each member (``run_dirs``) and moment-matches them.
    """
    n = len(split["Y"])
    if entry["kind"] == "baseline":
        t0 = time.perf_counter()
        pred = _predict_baseline(entry, split, kalman)
        return pred, 1000.0 * (time.perf_counter() - t0) / max(n, 1)
    if entry["kind"] == "predictions":
        return _predict_precomputed(entry, split)
    if entry["kind"] == "ensemble":
        results = [
            _predict_run(d, split, int(entry.get("mc_samples", 0)), batch_size)
            for d in entry["run_dirs"]
        ]
        return combine_ensemble([p for p, _ in results]), sum(ms for _, ms in results)
    return _predict_run(entry["run_dir"], split, int(entry.get("mc_samples", 0)), batch_size)


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------


def _region_hits(calibrator, pred: Prediction, Y, labels) -> dict[float, np.ndarray]:
    """Hits of a global or a Mondrian calibrator. ``labels`` is None for the global one."""
    if labels is None:
        return calibrator.hits(pred.mu, pred.cov, Y)
    return calibrator.hits(pred.mu, pred.cov, Y, labels)


def _region_areas(calibrator, pred: Prediction, labels, n_steps: int) -> dict[float, np.ndarray]:
    if labels is None:
        return calibrator.areas_km2(pred.cov)
    return calibrator.areas_km2(pred.cov, labels, n_steps)


def coverage_rows(
    name: str,
    pred: Prediction,
    windows: Mapping[str, np.ndarray],
    calibrator: ConformalCalibrator | MondrianCalibrator | AdaptiveRun,
    levels: tuple[float, ...],
    labels: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Raw and conformal coverage and region area per horizon and level.

    ``labels`` gives the group of each window for a ``MondrianCalibrator``; leave it None
    for the global calibrator.

    An adaptive region can be unbounded: its threshold is +inf when the level reaches 1
    (Gibbs and Candes 2021, ADR 0029), and its area is then infinite. ``inf_share`` is the
    fraction of windows with such a region at that horizon and level. It is 0.0 when every
    region is bounded, as it is for split conformal and Mondrian in the v5 evaluation. The
    area is the mean over the windows with a finite region only (``area_km2``), so a few
    unbounded windows do not turn the mean into inf. If every region is unbounded,
    ``area_km2`` is NaN. ``area_km2_median`` is taken over all windows, so it is inf only when
    ``inf_share`` is at least 0.5. Coverage counts an unbounded region as covering, as it does
    in the stream. Nothing else changes: the thresholds and the update are the ones in
    ``AdaptiveConformal``.
    """
    Y = np.asarray(windows["Y"], dtype=np.float64)
    N, T = Y.shape[:2]
    hits = _region_hits(calibrator, pred, Y, labels)
    areas = _region_areas(calibrator, pred, labels, T)
    rows: list[dict[str, Any]] = []
    for horizon, step in HORIZON_STEPS.items():
        for p in levels:
            raw = (
                float(raw_gaussian_coverage(pred.mu, pred.cov, Y, p)[step])
                if pred.cov is not None
                else np.nan
            )
            area = np.broadcast_to(areas[p], (N, T))[:, step]
            unbounded = np.isposinf(area)
            finite_area = area[~unbounded]
            rows.append(
                {
                    "model": name,
                    "horizon": horizon,
                    "level": p,
                    "raw_cov": raw,
                    "conformal_cov": float(hits[p][:, step].mean()),
                    "area_km2": float(finite_area.mean()) if finite_area.size else np.nan,
                    "area_km2_median": float(np.median(area)),
                    "inf_share": float(unbounded.mean()),
                }
            )
    return rows


def window_groups(windows: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The breakdown label of every window, per group kind, as ``breakdown`` labels them.

    Labels are object arrays. A window with no label (speed below 1 kn) holds ``None``.
    """
    labels = {
        "ship_group": np.asarray(windows["ship_group"], dtype=object),
        "speed_band": speed_band_labels(windows["sog0"]),
        "manoeuvre": manoeuvre_labels(windows["Y"]),
    }
    if "density_bin" in windows:  # present only when density_breakdown joined it
        labels["density_bin"] = np.asarray(windows["density_bin"], dtype=object)
    return labels


def coverage_by_group_rows(
    name: str,
    pred: Prediction,
    windows: Mapping[str, np.ndarray],
    calibrator: ConformalCalibrator,
    levels: tuple[float, ...],
    n_boot: int,
    seed: int,
    labels: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Conformal coverage and median region area per group, horizon and level (ADR 0029).

    A group's coverage is the share of its windows whose target lies in the calibrated
    region. Its 95 % interval is a vessel-cluster bootstrap (ADR 0013), so windows from one
    vessel are not counted as independent. Windows with no label are left out, as in
    ``breakdown``.
    """
    Y = np.asarray(windows["Y"], dtype=np.float64)
    N, T = Y.shape[:2]
    mmsi = np.asarray(windows["mmsi"])
    hits = _region_hits(calibrator, pred, Y, labels)
    areas = _region_areas(calibrator, pred, labels, T)
    labels_by_kind = window_groups(windows)
    # density_bin is a group kind only when the density join ran (density_breakdown on).
    kinds = [*BREAKDOWNS, *(["density_bin"] if "density_bin" in labels_by_kind else [])]
    rows: list[dict[str, Any]] = []
    # "all" is the pooled test set: its vessel-cluster CI is the overall coverage CI.
    for kind in ["all", *kinds]:
        labels = np.full(N, "all") if kind == "all" else labels_by_kind[kind]
        present = sorted({lab for lab in labels if lab is not None})
        for group in present:
            idx = np.flatnonzero(np.asarray(labels == group, dtype=bool))
            for horizon, step in HORIZON_STEPS.items():
                for p in levels:
                    inside = hits[p][idx, step].astype(np.float64)
                    cov, lo, hi = cluster_bootstrap_ci(inside, mmsi[idx], n_boot=n_boot, seed=seed)
                    area = np.broadcast_to(areas[p], (N, T))[idx, step]
                    rows.append(
                        {
                            "model": name,
                            "level": p,
                            "horizon": horizon,
                            "group_kind": kind,
                            "group": group,
                            "n_windows": int(idx.size),
                            "n_vessels": int(len(np.unique(mmsi[idx]))),
                            "coverage": cov,
                            "coverage_lo": lo,
                            "coverage_hi": hi,
                            "area_median_km2": float(np.median(area)),
                        }
                    )
    return rows


def mondrian_rows(
    name: str, calibrator: MondrianCalibrator, test_labels: np.ndarray
) -> list[dict[str, Any]]:
    """Per group: calibration and test window counts, and whether it used the global threshold."""
    test_counts = pd.Series(test_labels).dropna().value_counts()
    groups = sorted(set(calibrator.counts) | set(test_counts.index))
    return [
        {
            "model": name,
            "group_kind": calibrator.by,
            "group": g,
            "n_cal_windows": int(calibrator.counts.get(g, 0)),
            "n_test_windows": int(test_counts.get(g, 0)),
            "global_fallback": g not in calibrator.groups,
        }
        for g in groups
    ]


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


def bootstrap_rows(
    per_window: Mapping[str, np.ndarray],
    mmsi: np.ndarray,
    reference: str,
    n_boot: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Vessel-cluster bootstrap CIs for each model's mean and median error, and for its
    paired difference from ``reference``. Resampling is over vessels (ADR 0013).

    ``per_window[name]`` is [N, 3] with the errors at 10, 20 and 30 minutes. The same seed is
    used for every model, so the resamples are shared and the differences are paired.
    The reference row has no difference, so its difference columns are NaN.
    """
    rows: list[dict[str, Any]] = []
    for name, err in per_window.items():
        for j, horizon in enumerate(HORIZON_STEPS):
            x = err[:, j]
            mean, mean_lo, mean_hi = cluster_bootstrap_ci(x, mmsi, n_boot=n_boot, seed=seed)
            median, med_lo, med_hi = cluster_bootstrap_ci(
                x, mmsi, n_boot=n_boot, seed=seed, stat=np.median
            )
            if name == reference:
                diff, diff_lo, diff_hi = np.nan, np.nan, np.nan
            else:
                diff, diff_lo, diff_hi = paired_difference_ci(
                    x, per_window[reference][:, j], mmsi, n_boot=n_boot, seed=seed
                )
            rows.append(
                {
                    "model": name,
                    "horizon": horizon,
                    "mean": mean,
                    "lo": mean_lo,
                    "hi": mean_hi,
                    "median": median,
                    "median_lo": med_lo,
                    "median_hi": med_hi,
                    "diff_vs_ref": diff,
                    "diff_lo": diff_lo,
                    "diff_hi": diff_hi,
                    "n_vessels": int(len(np.unique(mmsi))),
                }
            )
    return rows


def split_vessels(path: Path) -> np.ndarray:
    """The MMSI of every window in a split, read without loading the other arrays."""
    with np.load(path, allow_pickle=False) as npz:
        return np.asarray(npz["mmsi"])


def sanity_checks(
    summary: pd.DataFrame,
    coverage: pd.DataFrame,
    kinds: Mapping[str, str],
    split_mmsi: Mapping[str, np.ndarray],
    kalman: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """The checks of CLAUDE.md section (h), each as PASS, FAIL or SKIP with its numbers.

    ``kinds`` maps each model name to its baseline name (run models map to ``"run"``).
    Nothing is skipped silently: a check that cannot run says why.
    """
    horizons = ["10", "20", "30"]
    summary = summary.assign(horizon=summary["horizon"].astype(str))
    mean = summary[summary["horizon"].isin(horizons)].pivot(
        index="model", columns="horizon", values="mean_err_m"
    )
    checks: list[dict[str, Any]] = []
    notes: list[str] = []

    # 1. Every non-trivial baseline beats stay still at 10, 20 and 30 minutes.
    stay = [m for m, k in kinds.items() if k == "stay_still"]
    nontrivial = [m for m, k in kinds.items() if k in ("cv", "ctrv", "kalman")]
    if not stay or not nontrivial:
        checks.append(
            _check(
                1,
                "baselines beat stay_still",
                "SKIP",
                "needs stay_still and a non-trivial baseline",
            )
        )
    else:
        s = stay[0]
        losses = [
            f"{m} {h}min {mean.loc[m, h]:.1f} >= {s} {mean.loc[s, h]:.1f}"
            for m in nontrivial
            for h in horizons
            if not mean.loc[m, h] < mean.loc[s, h]
        ]
        checks.append(
            _check(
                1,
                "baselines beat stay_still",
                "FAIL" if losses else "PASS",
                "; ".join(losses)
                if losses
                else f"all {len(nontrivial)} baselines beat {s} at 10/20/30",
                {m: {h: float(mean.loc[m, h]) for h in horizons} for m in [s, *nontrivial]},
            )
        )

    # 2. Mean error grows strictly with the horizon, for every model.
    growth_fail = [
        m for m in mean.index if not (mean.loc[m, "10"] < mean.loc[m, "20"] < mean.loc[m, "30"])
    ]
    checks.append(
        _check(
            2,
            "error grows with horizon (10 < 20 < 30)",
            "FAIL" if growth_fail else "PASS",
            f"not increasing: {growth_fail}"
            if growth_fail
            else f"holds for all {len(mean.index)} models",
            {m: [float(mean.loc[m, h]) for h in horizons] for m in mean.index},
        )
    )

    # 3. Conformal coverage on the test set within 5 points of nominal, every model.
    cov = coverage.assign(horizon=coverage["horizon"].astype(str))
    cov = cov.assign(dev_pts=(cov["conformal_cov"] - cov["level"]).abs() * 100.0)
    per_model = cov.groupby("model")["dev_pts"].max()
    worst_model = str(per_model.idxmax())
    worst = float(per_model.max())
    checks.append(
        _check(
            3,
            "conformal coverage within 5 points of nominal",
            "PASS" if worst <= COVERAGE_TOLERANCE_PTS else "FAIL",
            f"max deviation {worst:.2f} points ({worst_model}); per model "
            + ", ".join(f"{m} {v:.2f}" for m, v in per_model.items()),
            {m: float(v) for m, v in per_model.items()},
        )
    )

    # 4. No vessel in more than one split.
    names = list(split_mmsi)
    overlaps: dict[str, int] = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlaps[f"{a}&{b}"] = len(np.intersect1d(split_mmsi[a], split_mmsi[b]))
    shared = {k: v for k, v in overlaps.items() if v > 0}
    checks.append(
        _check(
            4,
            "no vessel shared between splits",
            "FAIL" if shared else "PASS",
            f"shared MMSI: {shared}" if shared else "0 shared MMSI across " + ", ".join(names),
            {k: int(v) for k, v in overlaps.items()},
        )
    )

    # Notes that do not change pass or fail, but point at results that need a look.
    if kalman is not None:
        r_min = min(kalman["r_grid"])
        if float(kalman["r"]) <= r_min:
            notes.append(
                f"Kalman r={kalman['r']:.4g} m^2 is at the lower edge of the r grid ({r_min:g}): "
                "the likelihood optimum may lie below the grid."
            )
    if "cv" in mean.index:
        for m in mean.index:
            if (
                m != "cv"
                and kinds.get(m) != "cv"
                and mean.loc[m, "10"] < 0.5 * mean.loc["cv", "10"]
            ):
                notes.append(f"{m}: 10-min mean error below half of cv; check for leakage.")

    return {
        "checks": checks,
        "all_pass": all(c["status"] == "PASS" for c in checks),
        "notes": notes,
    }


def _check(
    check_id: int, name: str, status: str, detail: str, numbers: Any = None
) -> dict[str, Any]:
    return {"id": check_id, "name": name, "status": status, "detail": detail, "numbers": numbers}


def _data_meta(data_dir: Path) -> dict[str, Any]:
    path = data_dir / "meta.json"
    if not path.exists():
        return {}
    meta = json.loads(path.read_text(encoding="utf-8"))
    return {"period": meta.get("period"), "config_hash": meta.get("config_hash")}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _refuse_out_dir_around_repo(out_dir: Path) -> None:
    """Refuse an out_dir that is the repo root or one of its ancestors.

    The run's own outputs are excluded from the dirty check by folder. If that folder held the
    repo, the exclusion would hide every file in the checkout, so the run would never see dirt.
    """
    root = REPO_ROOT.resolve()
    target = out_dir.resolve()
    if target == root or target in root.parents:
        raise ValueError(
            f"out_dir {out_dir} is the repository root or contains it; choose a folder inside "
            "the repository for the results."
        )


def evaluate(cfg: Mapping[str, Any], *, allow_dirty: bool = False) -> dict[str, Any]:
    """Run every model and write the results. Returns a summary of what was written.

    Raises ``DirtyTreeError`` before any work if the git tree is dirty, and again before
    meta.json is written if it became dirty during the run, unless ``allow_dirty``.
    """
    watch = _resolve(cfg["out_dir"]) if "out_dir" in cfg else None
    start_sha, _ = require_clean_tree(allow_dirty, watch_dir=watch)
    cfg = resolve_config(cfg)
    torch.set_num_threads(int(cfg["threads"]))
    t_start = time.perf_counter()
    data_dir = _resolve(cfg["data_dir"])
    test_dir = _resolve(cfg["test_dir"]) if cfg["test_dir"] else data_dir
    exclude_path = cfg["test_exclude_vessels_in"]
    exclude_path = _resolve(exclude_path) if exclude_path else None
    out_dir = _resolve(cfg["out_dir"])
    _refuse_out_dir_around_repo(out_dir)
    (out_dir / "calibrators").mkdir(parents=True, exist_ok=True)

    calib = load_split(data_dir / "calib.npz")
    test = load_test(test_dir, cfg["test_splits"], exclude_path)
    if cfg["density_breakdown"]:
        # Joined on the full test split, before any restriction or subsample changes the rows.
        test["density_bin"] = load_density(test_dir, test)
    if cfg["ship_groups"]:
        # Test is restricted to the target subset. Calibration uses ``calib_ship_groups`` when
        # set (ADR 0040 addendum), else the same subset, so the radius is fitted on the group it
        # is applied to. The train split is not restricted here.
        if cfg["source_ship_groups"]:
            # ADR 0040: no vessel may have train windows and target-test windows.
            assert_no_transfer_vessel_overlap(
                data_dir / "train.npz",
                test,
                source_groups=list(cfg["source_ship_groups"]),
                target_groups=list(cfg["ship_groups"]),
            )
        calib_groups = cfg["calib_ship_groups"] or cfg["ship_groups"]
        calib = restrict_to_groups(calib, list(calib_groups))
        test = restrict_to_groups(test, list(cfg["ship_groups"]))
    if cfg["max_test_windows"]:
        test = subsample(test, int(cfg["max_test_windows"]), seed=0)
    calib_mmsi = np.asarray(calib["mmsi"])
    test_mmsi = np.asarray(test["mmsi"])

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
    unflagged: list[pd.DataFrame] = []
    coverage: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    group_coverage: list[dict[str, Any]] = []
    mondrian_groups: list[dict[str, Any]] = []
    per_window: dict[str, np.ndarray] = {}
    best_of: list[dict[str, Any]] = []
    breakdown_kinds = [*BREAKDOWNS, *(["density_bin"] if cfg["density_breakdown"] else [])]
    breakdowns: dict[str, list[pd.DataFrame]] = {by: [] for by in breakdown_kinds}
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
                inference_device=inference_device(entry),
            )
        )
        if cfg["flag_variants"]:
            # The same table on the unflagged windows. The calibrator stays the one fitted on
            # the full calib split: flagged test windows are not used to refit it.
            keep = ~np.asarray(test["flagged"], dtype=bool)
            if not keep.any():
                raise ValueError("flag_variants: every test window is flagged")
            cov_u = None if pred_test.cov is None else pred_test.cov[keep]
            unflagged.append(
                summarize(
                    name,
                    pred_test.mu[keep],
                    cov_u,
                    take_windows(test, keep),
                    calib=calibrator,
                    inference_ms=ms_per_window,
                    energy_samples=energy if cov_u is not None else None,
                    inference_device=inference_device(entry),
                )
            )
        coverage += coverage_rows(name, pred_test, test, calibrator, levels)
        curves += curve_rows(name, pred_test, test, calibrator, curve)
        if cfg["coverage_by_group"]:
            group_coverage += coverage_by_group_rows(
                name,
                pred_test,
                test,
                calibrator,
                levels,
                n_boot=int(cfg["bootstrap"]["n_boot"]),
                seed=int(cfg["bootstrap"]["seed"]),
            )
        if cfg["aci"]:
            # Adaptive variant: the level moves with the realised outcomes, in time order. It is
            # a different protocol from split conformal (see AdaptiveConformal).
            stream = (
                AdaptiveConformal(levels=levels, gamma=float(cfg["aci_gamma"]))
                .fit(pred_cal.mu, pred_cal.cov, calib["Y"])
                .run(pred_test.mu, pred_test.cov, test["Y"], times=test["t0"])
            )
            vname = f"{name}_aci"
            coverage += coverage_rows(vname, pred_test, test, stream, levels)
            if cfg["coverage_by_group"]:
                group_coverage += coverage_by_group_rows(
                    vname,
                    pred_test,
                    test,
                    stream,
                    levels,
                    n_boot=int(cfg["bootstrap"]["n_boot"]),
                    seed=int(cfg["bootstrap"]["seed"]),
                )
        if cfg["mondrian_by"]:
            # The Mondrian variant shares the global calibrator's levels and the same test
            # predictions. Its coverage rows are written; its curve and error summaries are not.
            by = cfg["mondrian_by"]
            vname = f"{name}_mondrian"
            test_labels = window_groups(test)[by]
            mond = MondrianCalibrator(
                levels=cal_levels, by=by, min_count=int(cfg["mondrian_min_count"])
            ).fit(pred_cal.mu, pred_cal.cov, calib["Y"], window_groups(calib)[by])
            coverage += coverage_rows(vname, pred_test, test, mond, levels, labels=test_labels)
            mondrian_groups += mondrian_rows(vname, mond, test_labels)
            if cfg["coverage_by_group"]:
                group_coverage += coverage_by_group_rows(
                    vname,
                    pred_test,
                    test,
                    mond,
                    levels,
                    n_boot=int(cfg["bootstrap"]["n_boot"]),
                    seed=int(cfg["bootstrap"]["seed"]),
                    labels=test_labels,
                )
        err = displacement_errors(pred_test.mu, test)
        per_window[name] = err[:, list(STEPS)]
        if entry["kind"] == "predictions":
            best_of += bestofn_rows(name, entry, test)
        for by in breakdown_kinds:
            frame = breakdown(err, test, by)
            frame.insert(0, "model", name)
            breakdowns[by].append(frame)
        (out_dir / "calibrators" / f"{name}.json").write_text(
            json.dumps(calibrator.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        timings[name] = {
            "predict_s": round(t_pred, 3),
            "summarise_s": round(time.perf_counter() - t1, 3),
            "ms_per_window": round(ms_per_window, 4),
        }

    summary_df = pd.concat(summaries, ignore_index=True)
    coverage_df = pd.DataFrame(coverage)
    summary_df.to_csv(out_dir / "summary.csv", index=False)
    coverage_df.to_csv(out_dir / "coverage.csv", index=False)
    pd.DataFrame(curves).to_csv(out_dir / "coverage_curve.csv", index=False)
    if cfg["coverage_by_group"]:
        pd.DataFrame(group_coverage).to_csv(out_dir / "coverage_by_group.csv", index=False)
    if cfg["mondrian_by"]:
        pd.DataFrame(mondrian_groups).to_csv(out_dir / "mondrian_groups.csv", index=False)
    if cfg["flag_variants"]:
        pd.concat(unflagged, ignore_index=True).to_csv(
            out_dir / "summary_unflagged.csv", index=False
        )
        (out_dir / "flags.json").write_text(
            json.dumps(flag_rates(test), indent=2) + "\n", encoding="utf-8"
        )
    for by in breakdown_kinds:
        pd.concat(breakdowns[by], ignore_index=True).to_csv(
            out_dir / f"breakdown_{BREAKDOWN_FILE_STEM.get(by, by)}.csv", index=False
        )
    np.savez_compressed(out_dir / "per_window_errors.npz", mmsi=test["mmsi"], **per_window)
    bestofn_path = out_dir / "bestofn.csv"
    if best_of:
        pd.DataFrame(best_of).to_csv(bestofn_path, index=False)
    else:
        # Written only for predictions that carry best-of-N arrays. A file left by an earlier
        # run would describe models this run did not evaluate, so it is removed.
        bestofn_path.unlink(missing_ok=True)

    t_boot = time.perf_counter()
    boot = bootstrap_rows(
        per_window,
        np.asarray(test["mmsi"]),
        cfg["reference_model"],
        n_boot=int(cfg["bootstrap"]["n_boot"]),
        seed=int(cfg["bootstrap"]["seed"]),
    )
    pd.DataFrame(boot).to_csv(out_dir / "bootstrap.csv", index=False)
    bootstrap_s = round(time.perf_counter() - t_boot, 3)
    if cfg["robust_summary"]:
        robust = robust_rows(per_window, np.asarray(test["flagged"], dtype=bool))
        pd.DataFrame(robust).to_csv(out_dir / "summary_robust.csv", index=False)
    if cfg["skill_vs"]:
        skill = skill_rows(
            per_window,
            cfg["skill_vs"],
            window_groups(test),
            np.asarray(test["mmsi"]),
            n_boot=int(cfg["bootstrap"]["n_boot"]),
            seed=int(cfg["bootstrap"]["seed"]),
        )
        pd.DataFrame(skill).to_csv(out_dir / "skill.csv", index=False)

    if test_dir != data_dir:
        # Check 4 audits the calibration build's own splits. June test vessels shared with
        # March train are expected (the split is by MMSI, ADR 0041), so they are a note below.
        split_mmsi = {
            s: split_vessels(data_dir / f"{s}.npz")
            for s in ("train", "val_es", "calib", "test")
            if (data_dir / f"{s}.npz").exists()
        }
    else:
        split_mmsi = {
            "train": split_vessels(data_dir / "train.npz"),
            "calib": calib_mmsi,
            "test": test_mmsi,
        }
        if (data_dir / "val_es.npz").exists():
            split_mmsi["val_es"] = split_vessels(data_dir / "val_es.npz")
    sanity = sanity_checks(
        summary_df,
        coverage_df,
        kinds={m["name"]: m.get("baseline", "run") for m in cfg["models"]},
        split_mmsi=split_mmsi,
        kalman=kalman,
    )
    if test_dir != data_dir:
        overlap = np.intersect1d(test_mmsi, split_vessels(data_dir / "train.npz"))
        sanity["notes"].append(
            f"{len(overlap)} test vessels also appear in the March train split. The split is by "
            "MMSI, so a vessel keeps its group across months (ADR 0041). The unseen-vessel run "
            "drops them."
        )
    (out_dir / "sanity.json").write_text(json.dumps(sanity, indent=2) + "\n", encoding="utf-8")

    # The run's own outputs are excluded: out_dir may be a tracked folder, and a clean rerun
    # must not refuse itself. HEAD must still be the commit the run started from.
    commit, dirty = require_clean_tree(allow_dirty, exclude=[out_dir], expected_sha=start_sha)
    meta = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "data_dir": str(data_dir),
        "data_hash": data_hash(data_dir, test_dir, cfg["test_splits"]),
        **_data_meta(data_dir),
        "test_dir": str(test_dir),
        "test_splits": list(cfg["test_splits"]),
        "test_exclude_vessels_in": str(exclude_path) if exclude_path else None,
        **({"test_data": _data_meta(test_dir)} if test_dir != data_dir else {}),
        "n_calib_windows": int(len(calib["Y"])),
        "n_calib_vessels": int(len(np.unique(calib_mmsi))),
        "n_test_windows": int(len(test["Y"])),
        "n_test_vessels": int(len(np.unique(test_mmsi))),
        "max_test_windows": cfg["max_test_windows"],
        "ship_groups": cfg["ship_groups"],
        "calib_ship_groups": cfg["calib_ship_groups"],
        "models": [m["name"] for m in cfg["models"]],
        "reference_model": cfg["reference_model"],
        "levels": list(levels),
        "coverage_curve_levels": list(curve),
        "bootstrap": cfg["bootstrap"],
        "energy_samples": int(cfg["energy_samples"]),
        "mondrian_by": cfg["mondrian_by"],
        "mondrian_min_count": int(cfg["mondrian_min_count"]),
        "aci": bool(cfg["aci"]),
        "aci_gamma": float(cfg["aci_gamma"]),
        "kalman": kalman,
        "timings": timings,
        "bootstrap_s": bootstrap_s,
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "sanity_all_pass": sanity["all_pass"],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return {"out_dir": str(out_dir), "meta": meta, "sanity": sanity}
