"""Split-integrity sensitivities for build 773ce47f2150 (VES-26).

Three checks on the frozen vessel-only split and its evaluation, none of which rebuilds the
dataset or re-runs a deep model:

1. **IMO twins.** Two MMSIs that report the same IMO number are one physical vessel. A test
   MMSI that shares an IMO with a train, val_es or calib MMSI is a twin. The module reports the
   median and mean error on the full test set and without the twin windows.
2. **Shared routes.** A test window has a shared route when some train window has its anchor
   within ``anchor_m`` metres and a 30-minute future track within ``rms_m`` metres RMS. The
   module reports per-model errors with and without shared routes, and the mean-error ratios
   against constant velocity (CV).
3. **Causal anchor.** The pipeline anchor is interpolated across the next raw fix (ADR 0005).
   A causal anchor is the last cleaned fix at or before t0, dead-reckoned to t0 with that fix's
   SOG and COG. Only CV and stay-still are re-scored here. The deep models are not.

Errors come from ``runs/eval_vessel_v5/per_window_errors.npz`` for the first two checks. The
causal check recomputes CV and stay-still with the project's own functions. Before any causal
number is reported, the recomputed pipeline-anchor errors are checked against that file, and
they match exactly. The causal anchor is split into a position part and a course-and-speed part,
so the size of each can be read separately.

Known approximations and definitions:

- The shared-route match uses six track points per window (``ROUTE_KP``, or ``HISTORY_KP`` for the
  history basis), not all 30. The RMS over six points approximates the RMS over the track. The
  share with all 30 points is recomputed in ``run`` and recorded in ``meta.json``.
- "Valid IMO" means non-placeholder only. The module does not check the IMO check digit or that
  the IMO is registered. Matching is on the text after strip.
- The history basis uses indices 0 to 28 of the 30-step history. Index 29 is t0 itself.
- The causal fix is the cleaned daily fix, the input the resampler interpolates, not the original
  DMA record.

Usage: see ``scripts/split_sensitivity.py``. The module is pure: every function takes arrays or
paths and returns tables, so the unit tests can run on tiny synthetic inputs.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from aistraj.data.windows import windows_to_latlon
from aistraj.geo import cog_to_unit, haversine_m, latlon_to_local, local_to_latlon
from aistraj.models.baselines import KN_TO_MS, constant_velocity

BUILD_HASH = "773ce47f2150"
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
HORIZON_COLS = {10: 0, 20: 1, 30: 2}  # columns of per_window_errors.npz
FUTURE_IDX = {10: 9, 20: 19, 30: 29}  # index of +h minutes in future_lat / future_lon
REFERENCE_SPLITS = ("train", "val_es", "calib")
TARGET_SPLIT = "test"
# Placeholder IMO values, excluded before any matching (lower case). Matches the EDA (t1).
PLACEHOLDER_IMO = frozenset({"", "0", "none", "nan", "unknown", "null", "n/a", "na", "-"})
# Track points used for the route match. Future index k is k + 1 minutes ahead of t0, so
# ROUTE_KP is minutes 1, 7, 13, 19, 25 and 30 ahead. Index 29 of the history is t0 itself, so the
# history basis uses HISTORY_KP instead: index 28 is one minute before t0.
ROUTE_KP = (0, 6, 12, 18, 24, 29)
HISTORY_KP = (0, 6, 12, 18, 24, 28)
ALL_TRACK_POINTS = tuple(range(30))
ROUTE_ANCHOR_M = 1000.0
ROUTE_RMS_M = 300.0
DAILY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\.parquet$")


# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------


def load_split_mmsi(processed_dir: Path) -> dict[str, np.ndarray]:
    """MMSI array of each window split (train, val_es, calib, test), read from the npz files."""
    out = {}
    for split in (*REFERENCE_SPLITS, TARGET_SPLIT):
        with np.load(Path(processed_dir) / f"{split}.npz") as z:
            out[split] = np.asarray(z["mmsi"], dtype=np.int64)
    return out


def load_per_window(run_dir: Path, test_mmsi: np.ndarray) -> dict[str, np.ndarray]:
    """Per-window errors (metres) for each model, rows aligned to test.npz.

    Raises if the MMSI column does not match the test split row for row.
    """
    with np.load(Path(run_dir) / "per_window_errors.npz") as pw:
        if not np.array_equal(np.asarray(pw["mmsi"], dtype=np.int64), test_mmsi):
            raise ValueError("per_window_errors.npz rows do not match test.npz (mmsi order)")
        return {m: np.asarray(pw[m], dtype=np.float64) for m in MODELS}


def _daily_files(daily_dir: Path) -> list[Path]:
    files = sorted(p for p in Path(daily_dir).glob("*.parquet") if DAILY_RE.match(p.name))
    if not files:
        raise FileNotFoundError(
            f"no daily cleaned parquet files (YYYY-MM-DD.parquet) in {daily_dir}"
        )
    return files


def normalise_imo(values: pd.Series) -> pd.Series:
    """Strip whitespace, and map placeholder values to missing (NaN)."""
    s = values.astype("string").str.strip()
    keep = s.notna() & ~s.str.lower().isin(PLACEHOLDER_IMO)
    return s.where(keep)


def imo_pairs(daily_dir: Path) -> pd.DataFrame:
    """Distinct (mmsi, imo) pairs over all daily cleaned files, placeholders removed."""
    parts = []
    for f in _daily_files(daily_dir):
        df = pq.read_table(f, columns=["mmsi", "imo"]).to_pandas()
        df["imo"] = normalise_imo(df["imo"])
        df = df.dropna(subset=["imo"])
        parts.append(df[["mmsi", "imo"]].drop_duplicates())
    out = pd.concat(parts, ignore_index=True).drop_duplicates()
    out["mmsi"] = out["mmsi"].astype(np.int64)
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# 1. IMO twins
# ---------------------------------------------------------------------------------------------


def imo_twins(
    pairs: pd.DataFrame,
    split_mmsi: Mapping[str, np.ndarray],
    target: str = TARGET_SPLIT,
    reference: Sequence[str] = REFERENCE_SPLITS,
) -> pd.DataFrame:
    """Target-split MMSIs that share an IMO with an MMSI in a reference split.

    Returns one row per twin MMSI with its IMO list and the reference MMSIs it shares an IMO
    with. Placeholder IMOs must already be removed (see ``imo_pairs``). An IMO whose MMSIs all
    lie in the target split, or all in the reference splits, is not a cross-split twin.
    """
    mmsi_split: dict[int, str] = {}
    for split, arr in split_mmsi.items():
        for m in np.unique(arr):
            mmsi_split[int(m)] = split
    p = pairs.dropna(subset=["imo"]).copy()
    p = p[p["mmsi"].isin(list(mmsi_split))]
    rows: dict[int, dict] = {}
    for imo, grp in p.groupby("imo"):
        ms = sorted({int(m) for m in grp["mmsi"]})
        if len(ms) < 2:
            continue
        tgt = [m for m in ms if mmsi_split[m] == target]
        ref = [m for m in ms if mmsi_split[m] in reference]
        if not tgt or not ref:
            continue
        for m in tgt:
            r = rows.setdefault(m, {"mmsi": m, "imos": set(), "reference_mmsi": set()})
            r["imos"].add(str(imo))
            r["reference_mmsi"].update(ref)
    out = []
    for m in sorted(rows):
        r = rows[m]
        out.append(
            {
                "mmsi": m,
                "imo": ";".join(sorted(r["imos"])),
                "reference_mmsi": ";".join(str(x) for x in sorted(r["reference_mmsi"])),
            }
        )
    return pd.DataFrame(out, columns=["mmsi", "imo", "reference_mmsi"])


def model_summary(err: Mapping[str, np.ndarray], mask: np.ndarray, horizon: int) -> dict:
    """Median and mean error (m) for each model at one horizon, on the rows selected by mask."""
    j = HORIZON_COLS[horizon]
    return {
        m: {
            "n_windows": int(mask.sum()),
            "median_m": float(np.median(err[m][mask, j])),
            "mean_m": float(np.mean(err[m][mask, j])),
        }
        for m in MODELS
    }


def imo_twin_table(
    err: Mapping[str, np.ndarray], test_mmsi: np.ndarray, twin_mmsi: Sequence[int], twin_list: str
) -> pd.DataFrame:
    """Full-test and without-twin errors per model and horizon, with the change in the median."""
    full = np.ones(len(test_mmsi), dtype=bool)
    keep = ~np.isin(test_mmsi, np.asarray(list(twin_mmsi), dtype=np.int64))
    n_dropped = int((~keep).sum())
    rows = []
    for h in HORIZONS:
        s_full = model_summary(err, full, h)
        s_keep = model_summary(err, keep, h)
        for m in MODELS:
            rows.append(
                {
                    "horizon_min": h,
                    "model": m,
                    "subset": "full_test",
                    "n_windows": s_full[m]["n_windows"],
                    "median_m": s_full[m]["median_m"],
                    "mean_m": s_full[m]["mean_m"],
                    "median_change_m": 0.0,
                    "mean_change_m": 0.0,
                    "n_dropped_windows": 0,
                    "n_twin_mmsi": len(twin_mmsi),
                    "twin_mmsi": twin_list,
                }
            )
            rows.append(
                {
                    "horizon_min": h,
                    "model": m,
                    "subset": "without_imo_twins",
                    "n_windows": s_keep[m]["n_windows"],
                    "median_m": s_keep[m]["median_m"],
                    "mean_m": s_keep[m]["mean_m"],
                    "median_change_m": s_keep[m]["median_m"] - s_full[m]["median_m"],
                    "mean_change_m": s_keep[m]["mean_m"] - s_full[m]["mean_m"],
                    "n_dropped_windows": n_dropped,
                    "n_twin_mmsi": len(twin_mmsi),
                    "twin_mmsi": twin_list,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# 2. Shared routes
# ---------------------------------------------------------------------------------------------


def route_vectors(
    lat0: np.ndarray,
    lon0: np.ndarray,
    future_lat: np.ndarray,
    future_lon: np.ndarray,
    origin: tuple[float, float],
    kp: Sequence[int] = ROUTE_KP,
) -> np.ndarray:
    """Feature vector per window: anchor position and future offsets at ``kp``, in metres.

    The anchor is in a frame centred on ``origin`` (a fixed point, so train and test share it).
    The future offsets are relative to the anchor, so they describe the track shape and
    direction and not the place. Shape (n, 2 + 2 * len(kp)): anchor east and north, then the
    east offsets at each kp, then the north offsets.
    """
    lat0 = np.asarray(lat0, dtype=np.float64)
    lon0 = np.asarray(lon0, dtype=np.float64)
    ae, an = latlon_to_local(lat0, lon0, origin[0], origin[1])
    fe, fn = latlon_to_local(
        np.asarray(future_lat, dtype=np.float64)[:, list(kp)],
        np.asarray(future_lon, dtype=np.float64)[:, list(kp)],
        lat0[:, None],
        lon0[:, None],
    )
    return np.column_stack([ae, an, fe, fn])


def route_duplicate_flags(
    train_vec: np.ndarray,
    query_vec: np.ndarray,
    anchor_m: float = ROUTE_ANCHOR_M,
    rms_m: float = ROUTE_RMS_M,
    chunk: int = 20_000,
    workers: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """For each query window, whether a train window shares its route.

    A KD-tree over ``train_vec`` gives candidates within the radius that any pair satisfying
    both limits must lie in: sqrt(anchor_m^2 + n_kp * rms_m^2). Each candidate is then checked
    exactly: the anchor distance is at most ``anchor_m``, and the RMS over the ``n_kp`` track
    points is at most ``rms_m``. Returns (flag, n_candidates), each of length len(query_vec).
    """
    n_kp = (train_vec.shape[1] - 2) // 2  # east and north offsets at each track point
    if query_vec.shape[1] != train_vec.shape[1]:
        raise ValueError("train and query route vectors must have the same width")
    tree = cKDTree(train_vec)
    radius = float(np.sqrt(anchor_m**2 + n_kp * rms_m**2))
    flag = np.zeros(len(query_vec), dtype=bool)
    n_cand = np.zeros(len(query_vec), dtype=np.int64)
    for start in range(0, len(query_vec), chunk):
        block = query_vec[start : start + chunk]
        cands = tree.query_ball_point(block, r=radius, workers=workers)
        for j, c in enumerate(cands):
            if len(c) == 0:
                continue
            c = np.asarray(c, dtype=np.int64)
            d = train_vec[c] - block[j]
            anchor_d2 = d[:, 0] ** 2 + d[:, 1] ** 2
            track_msq = (d[:, 2 : 2 + n_kp] ** 2 + d[:, 2 + n_kp :] ** 2).mean(axis=1)
            ok = (anchor_d2 <= anchor_m**2) & (track_msq <= rms_m**2)
            n_cand[start + j] = int((anchor_d2 <= anchor_m**2).sum())
            flag[start + j] = bool(ok.any())
    return flag, n_cand


def shared_route_table(
    err: Mapping[str, np.ndarray], flags: Mapping[str, np.ndarray], scope: str
) -> pd.DataFrame:
    """Per-model errors with and without shared routes, with mean ratios to CV.

    ``flags`` maps a match basis name to a boolean per queried window. The basis is either the
    future track (the brief's definition, which conditions on the realised future) or the
    history track (observable at forecast time).
    """
    rows = []
    for basis, flag in flags.items():
        subsets = {
            "all_scored": np.ones(len(flag), dtype=bool),
            "with_shared_route": flag,
            "without_shared_route": ~flag,
        }
        for h in HORIZONS:
            for name, mask in subsets.items():
                summ = model_summary(err, mask, h)
                cv_mean = summ["cv"]["mean_m"]
                for m in MODELS:
                    rows.append(
                        {
                            "match_basis": basis,
                            "horizon_min": h,
                            "subset": name,
                            "model": m,
                            "n_windows": summ[m]["n_windows"],
                            "median_m": summ[m]["median_m"],
                            "mean_m": summ[m]["mean_m"],
                            "mean_ratio_to_cv": summ[m]["mean_m"] / cv_mean if cv_mean else np.nan,
                            "sample_scope": scope,
                        }
                    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# 3. Causal anchor
# ---------------------------------------------------------------------------------------------


def load_fixes(daily_dir: Path, mmsi: Sequence[int]) -> pd.DataFrame:
    """Cleaned fixes of the given MMSIs over all daily files, sorted by (mmsi, ts).

    Columns: mmsi, ts (int64 nanoseconds, UTC), lat, lon, sog, cog. These are the fixes that
    the resampler interpolates (ADR 0005), before the one-minute grid.
    """
    want = [int(m) for m in mmsi]
    parts = []
    for f in _daily_files(daily_dir):
        t = pq.read_table(
            f, columns=["ts", "mmsi", "lat", "lon", "sog", "cog"], filters=[("mmsi", "in", want)]
        ).to_pandas()
        if len(t) == 0:
            continue
        t["ts"] = pd.DatetimeIndex(t["ts"]).as_unit("ns").asi8
        parts.append(t)
    fixes = pd.concat(parts, ignore_index=True)
    fixes["mmsi"] = fixes["mmsi"].astype(np.int64)
    fixes["ts"] = fixes["ts"].astype(np.int64)
    fixes = fixes.drop_duplicates(["mmsi", "ts"]).sort_values(["ts", "mmsi"], kind="stable")
    return fixes.reset_index(drop=True)


def causal_anchor(fixes: pd.DataFrame, mmsi: np.ndarray, t0: np.ndarray) -> pd.DataFrame:
    """The last fix at or before t0 for each window, dead-reckoned to t0.

    A fix is used only when its timestamp is at most t0 (``merge_asof`` with
    ``direction="backward"``). The returned position is the fix position moved along the fix
    COG at the fix SOG for (t0 - ts_fix) seconds. The returned cog and sog are the fix's own.
    Windows with no earlier fix, or with a NaN SOG or COG on that fix, have NaN outputs.
    """
    left = pd.DataFrame(
        {
            "row": np.arange(len(t0), dtype=np.int64),
            "mmsi": np.asarray(mmsi, dtype=np.int64),
            "t0": np.asarray(t0, dtype=np.int64),
        }
    ).sort_values("t0", kind="stable")
    right = fixes[["ts", "mmsi", "lat", "lon", "sog", "cog"]].sort_values("ts", kind="stable")
    joined = pd.merge_asof(
        left, right, left_on="t0", right_on="ts", by="mmsi", direction="backward"
    ).sort_values("row")
    fix_lat = joined["lat"].to_numpy(np.float64)
    fix_lon = joined["lon"].to_numpy(np.float64)
    fix_sog = joined["sog"].to_numpy(np.float64)
    fix_cog = joined["cog"].to_numpy(np.float64)
    age_s = (joined["t0"].to_numpy(np.float64) - joined["ts"].to_numpy(np.float64)) / 1e9
    east, north = cog_to_unit(fix_cog)
    dist = fix_sog * KN_TO_MS * age_s
    lat_t0, lon_t0 = local_to_latlon(east * dist, north * dist, fix_lat, fix_lon)
    return pd.DataFrame(
        {
            "lat0": np.asarray(lat_t0, dtype=np.float64),
            "lon0": np.asarray(lon_t0, dtype=np.float64),
            "cog0": fix_cog,
            "sog0": fix_sog,
            "fix_age_s": age_s,
        }
    )


def predicted_positions(
    lat0: np.ndarray, lon0: np.ndarray, cog0: np.ndarray, sog0: np.ndarray, horizon_steps: int = 30
) -> tuple[np.ndarray, np.ndarray]:
    """Lat/lon of CV (straight along cog0 at sog0) for each future minute, shape (n, T).

    Uses the project's own baseline and frame functions, so the result matches the evaluation.
    """
    n = len(lat0)
    mu = constant_velocity(np.zeros((n, 1, 6)), sog0, T=horizon_steps).mu
    return windows_to_latlon(mu, lat0, lon0, cog0)


def stay_still_positions(lat0: np.ndarray, lon0: np.ndarray, horizon_steps: int = 30):
    """Lat/lon of the stay-still forecast (the anchor for every step), shape (n, T)."""
    lat = np.repeat(np.asarray(lat0, dtype=np.float64)[:, None], horizon_steps, axis=1)
    lon = np.repeat(np.asarray(lon0, dtype=np.float64)[:, None], horizon_steps, axis=1)
    return lat, lon


def anchor_errors(
    lat0: np.ndarray,
    lon0: np.ndarray,
    cog0: np.ndarray,
    sog0: np.ndarray,
    future_lat: np.ndarray,
    future_lon: np.ndarray,
) -> dict[str, np.ndarray]:
    """Stay-still and CV error (m) at 10, 20 and 30 minutes, shape (n, 3), for one anchor set."""
    cols = [FUTURE_IDX[h] for h in HORIZONS]
    la, lo = stay_still_positions(lat0, lon0)
    ss = haversine_m(la, lo, future_lat, future_lon)[:, cols]
    la, lo = predicted_positions(lat0, lon0, cog0, sog0)
    cv = haversine_m(la, lo, future_lat, future_lon)[:, cols]
    return {"stay_still": ss, "cv": cv}


def scored_mask(causal: pd.DataFrame, sog0: np.ndarray, cog0: np.ndarray) -> np.ndarray:
    """Windows scored on both anchors: a finite causal position, course and speed, and finite
    pipeline course and speed. Every other window is excluded from every causal row."""
    ok = np.all(np.isfinite(causal[["lat0", "lon0", "cog0", "sog0"]].to_numpy()), axis=1)
    return ok & np.isfinite(np.asarray(sog0)) & np.isfinite(np.asarray(cog0))


def excluded_summary(
    causal: pd.DataFrame,
    mmsi: np.ndarray,
    sog0: np.ndarray,
    pipe_cv30: np.ndarray,
    scored: np.ndarray,
) -> dict:
    """Who the excluded windows are, so the exclusion can be disclosed and judged."""
    bad = ~np.asarray(scored)
    n_bad = int(bad.sum())
    if n_bad == 0:
        return {"n_excluded": 0}
    sog_bad = np.asarray(sog0, dtype=np.float64)[bad]
    return {
        "n_excluded": n_bad,
        "n_mmsi": int(len(np.unique(np.asarray(mmsi)[bad]))),
        "share_no_prior_fix": float(causal["fix_age_s"].isna().to_numpy()[bad].mean()),
        "share_fix_cog_missing": float(causal["cog0"].isna().to_numpy()[bad].mean()),
        "share_fix_sog_missing": float(causal["sog0"].isna().to_numpy()[bad].mean()),
        "pipeline_sog0_median_kn": float(np.median(sog_bad)),
        "pipeline_sog0_share_exactly_zero": float(np.mean(sog_bad == 0)),
        "pipeline_sog0_share_below_1kn": float(np.mean(sog_bad < 1.0)),
        "pipeline_sog0_p95_kn": float(np.percentile(sog_bad, 95)),
        "cv30_median_m_pipeline_anchor_excluded": float(np.median(pipe_cv30[bad])),
        "cv30_median_m_pipeline_anchor_scored": float(np.median(pipe_cv30[scored])),
    }


def causal_anchor_table(
    pipeline: Mapping[str, np.ndarray],
    variants: Mapping[str, Mapping[str, np.ndarray]],
    eval_err: Mapping[str, np.ndarray],
    population: str,
) -> pd.DataFrame:
    """Stay-still and CV medians and means for the pipeline anchor and each causal variant.

    ``pipeline`` and every variant are errors on the same scored windows (``population``), so the
    shifts are paired. ``eval_per_window_full_test_median_m`` is the eval file's median over the
    full test set, given on the pipeline row only as a cross-check; it covers all 157,924
    windows, not the scored subset.
    """
    rows = []
    for m in ("stay_still", "cv"):
        for j, h in enumerate(HORIZONS):
            p = pipeline[m][:, j]
            base = {"model": m, "horizon_min": h, "population": population}
            rows.append(
                {
                    **base,
                    "anchor": "pipeline_interpolated",
                    "n_windows": int(len(p)),
                    "median_m": float(np.median(p)),
                    "mean_m": float(np.mean(p)),
                    "median_shift_m": 0.0,
                    "mean_shift_m": 0.0,
                    "eval_per_window_full_test_median_m": float(np.median(eval_err[m][:, j])),
                }
            )
            for name, v in variants.items():
                c = v[m][:, j]
                rows.append(
                    {
                        **base,
                        "anchor": name,
                        "n_windows": int(len(c)),
                        "median_m": float(np.median(c)),
                        "mean_m": float(np.mean(c)),
                        "median_shift_m": float(np.median(c) - np.median(p)),
                        "mean_shift_m": float(np.mean(c) - np.mean(p)),
                        "eval_per_window_full_test_median_m": np.nan,
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------------


def _git(args: list[str], cwd: Path) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def git_state(repo: Path) -> dict[str, object]:
    """HEAD commit, and whether the code this module runs from has uncommitted changes."""
    head = _git(["rev-parse", "HEAD"], repo)
    dirty = _git(["status", "--porcelain", "--", "src", "scripts", "tests"], repo)
    return {"git_commit": head, "git_code_dirty": bool(dirty)}


def run(
    processed_dir: Path,
    run_dir: Path,
    daily_dir: Path,
    out_dir: Path,
    route_sample: int = 0,
    seed: int = 0,
    workers: int = 1,
) -> dict:
    """Compute the three sensitivities and write the CSVs and meta.json. Returns the meta dict."""
    t_all = time.perf_counter()
    repo = Path(__file__).resolve().parents[3]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    processed_dir, run_dir, daily_dir = Path(processed_dir), Path(run_dir), Path(daily_dir)

    with np.load(processed_dir / "test.npz") as z:
        test = {
            k: np.asarray(z[k])
            for k in ("mmsi", "t0", "lat0", "lon0", "cog0", "sog0", "hist_lat", "hist_lon")
        }
        fut_lat = np.asarray(z["future_lat"], dtype=np.float64)
        fut_lon = np.asarray(z["future_lon"], dtype=np.float64)
    test_mmsi = test["mmsi"].astype(np.int64)
    n_test = len(test_mmsi)
    err = load_per_window(run_dir, test_mmsi)
    splits = load_split_mmsi(processed_dir)
    with (processed_dir / "meta.json").open() as fh:
        build_meta = json.load(fh)
    timings: dict[str, float] = {}

    # 1. IMO twins
    t = time.perf_counter()
    pairs = imo_pairs(daily_dir)
    twins = imo_twins(pairs, splits)
    twin_mmsi = [int(m) for m in twins["mmsi"]]
    twin_list = ";".join(str(m) for m in twin_mmsi)
    imo_df = imo_twin_table(err, test_mmsi, twin_mmsi, twin_list)
    imo_df.to_csv(out_dir / "imo_twins.csv", index=False)
    twins.to_csv(out_dir / "imo_twin_mmsi.csv", index=False)
    timings["imo_twins_s"] = time.perf_counter() - t

    # 2. Shared routes
    t = time.perf_counter()
    with np.load(processed_dir / "train.npz") as zt:
        tr_lat0 = np.asarray(zt["lat0"], dtype=np.float64)
        tr_lon0 = np.asarray(zt["lon0"], dtype=np.float64)
        tr_track = {
            "future_track": (np.asarray(zt["future_lat"]), np.asarray(zt["future_lon"])),
            "history_track": (np.asarray(zt["hist_lat"]), np.asarray(zt["hist_lon"])),
        }
        n_train = len(tr_lat0)
    te_track = {
        "future_track": (fut_lat, fut_lon),
        "history_track": (np.asarray(test["hist_lat"]), np.asarray(test["hist_lon"])),
    }
    origin = (float(np.median(tr_lat0)), float(np.median(tr_lon0)))
    if route_sample and route_sample < n_test:
        rng = np.random.default_rng(seed)
        q_idx = np.sort(rng.choice(n_test, size=route_sample, replace=False))
        scope = f"sample_n={route_sample}_seed={seed}"
    else:
        q_idx = np.arange(n_test)
        scope = "full_test"
    flags: dict[str, np.ndarray] = {}
    cand_share: dict[str, float] = {}
    bases = {
        "future_track": ROUTE_KP,
        "history_track": HISTORY_KP,
        # Check only: all 30 future points, to measure the six-point approximation.
        "future_track_all30": ALL_TRACK_POINTS,
    }
    for basis, kp in bases.items():
        src = "future_track" if basis.startswith("future") else "history_track"
        t_lat, t_lon = tr_track[src]
        q_lat, q_lon = te_track[src]
        train_vec = route_vectors(tr_lat0, tr_lon0, t_lat, t_lon, origin, kp=kp)
        query_vec = route_vectors(
            test["lat0"][q_idx], test["lon0"][q_idx], q_lat[q_idx], q_lon[q_idx], origin, kp=kp
        )
        flags[basis], n_cand = route_duplicate_flags(train_vec, query_vec, workers=workers)
        cand_share[basis] = float((n_cand > 0).mean())
        del train_vec, query_vec
    del tr_track
    # The table reports the two main bases only, not the 30-point check.
    main_flags = {b: flags[b] for b in ("future_track", "history_track")}
    routes_df = shared_route_table({m: err[m][q_idx] for m in MODELS}, main_flags, scope)
    routes_df.to_csv(out_dir / "shared_routes.csv", index=False)
    timings["shared_routes_s"] = time.perf_counter() - t

    # 3. Causal anchor (full test set)
    t = time.perf_counter()
    fixes = load_fixes(daily_dir, np.unique(test_mmsi))
    causal = causal_anchor(fixes, test_mmsi, test["t0"])
    pipe_err = anchor_errors(
        test["lat0"], test["lon0"], test["cog0"], test["sog0"], fut_lat, fut_lon
    )
    # Paired scoring: a window counts only if both anchors are finite.
    ok = scored_mask(causal, test["sog0"], test["cog0"])
    c_lat = causal["lat0"].to_numpy()[ok]
    c_lon = causal["lon0"].to_numpy()[ok]
    c_cog = causal["cog0"].to_numpy()[ok]
    c_sog = causal["sog0"].to_numpy()[ok]
    p_lat, p_lon = test["lat0"][ok], test["lon0"][ok]
    p_cog, p_sog = test["cog0"][ok], test["sog0"][ok]
    f_lat, f_lon = fut_lat[ok], fut_lon[ok]
    variants = {
        # Full causal anchor: causal position, course and speed.
        "causal_last_fix": anchor_errors(c_lat, c_lon, c_cog, c_sog, f_lat, f_lon),
        # Position only: causal position, pipeline course and speed.
        "causal_position_only": anchor_errors(c_lat, c_lon, p_cog, p_sog, f_lat, f_lon),
        # Course and speed only: pipeline position, causal course and speed.
        "causal_course_speed_only": anchor_errors(p_lat, p_lon, c_cog, c_sog, f_lat, f_lon),
    }
    pipe_ok = {m: pipe_err[m][ok] for m in ("stay_still", "cv")}
    population = f"scored_n={int(ok.sum())}"
    anchor_df = causal_anchor_table(pipe_ok, variants, err, population)
    anchor_df.to_csv(out_dir / "causal_anchor_baselines.csv", index=False)
    excluded = excluded_summary(causal, test_mmsi, test["sog0"], pipe_err["cv"][:, 2], ok)
    repro = {
        f"{m}_{h}min_max_abs_diff_m": float(np.max(np.abs(pipe_err[m][:, j] - err[m][:, j])))
        for m in ("stay_still", "cv")
        for j, h in enumerate(HORIZONS)
    }
    age = causal["fix_age_s"].to_numpy()[ok]
    sog_scored_zero = float(np.mean(test["sog0"][ok] == 0))
    timings["causal_anchor_s"] = time.perf_counter() - t

    meta = {
        "build_hash": BUILD_HASH,
        "build_git_commit": build_meta.get("git_commit"),
        **git_state(repo),
        "eval_git_commit": _eval_commit(run_dir),
        "inputs": {
            "processed_dir": str(processed_dir),
            "run_dir": str(run_dir),
            "daily_dir": str(daily_dir),
        },
        "sizes": {
            "n_test_windows": n_test,
            "n_test_vessels": int(len(np.unique(test_mmsi))),
            "n_train_windows": n_train,
            "n_daily_mmsi_pairs_with_imo": int(len(pairs)),
            "n_fixes_test_vessels": int(len(fixes)),
        },
        "imo_twins": {
            "n_twin_mmsi": len(twin_mmsi),
            "n_dropped_windows": int(np.isin(test_mmsi, twin_mmsi).sum()),
            "twin_mmsi": twin_mmsi,
        },
        "shared_routes": {
            "scope": scope,
            "n_queried": int(len(q_idx)),
            "anchor_m": ROUTE_ANCHOR_M,
            "rms_m": ROUTE_RMS_M,
            "future_track_indices": list(ROUTE_KP),
            "history_track_indices": list(HISTORY_KP),
            "future_track_all30_indices": list(ALL_TRACK_POINTS),
            "share_with_shared_route_by_basis": {b: float(f.mean()) for b, f in flags.items()},
            "share_with_train_within_anchor_m_by_basis": cand_share,
            "anchor_origin_lat_lon": list(origin),
            "note": (
                "future_track is the brief's definition and conditions on the realised future; "
                "history_track uses only the observed past and is the outcome-free check."
            ),
        },
        "causal_anchor": {
            "n_windows_scored": int(ok.sum()),
            "n_windows_excluded_nan": int((~ok).sum()),
            "excluded_windows": excluded,
            "share_scored_windows_with_sog0_exactly_zero": sog_scored_zero,
            "fix_age_s_median": float(np.median(age)),
            "fix_age_s_p90": float(np.percentile(age, 90)),
            "share_fix_older_than_10min": float((age > 600).mean()),
            "reproduction_max_abs_diff_m_pipeline_anchor": repro,
            "deep_models_rescored": False,
        },
        "seeds": {"route_sample_seed": seed, "route_sample_n": route_sample},
        "runtime_s": {**timings, "total_s": time.perf_counter() - t_all},
        "build_config_hash_check": build_meta.get("config_hash") == BUILD_HASH,
    }
    with (out_dir / "meta.json").open("w") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True, default=float)
        fh.write("\n")
    return meta


def _eval_commit(run_dir: Path) -> str:
    p = Path(run_dir) / "meta.json"
    if not p.exists():
        return "unknown"
    with p.open() as fh:
        return str(json.load(fh).get("git_commit", "unknown"))
