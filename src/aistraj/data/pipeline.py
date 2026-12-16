"""Per-day build of the split window datasets: daily parquet to ``train/val_es/calib/test``.

Each day of a period is processed on its own, and within a day in ``SHARDS`` groups of MMSIs,
so peak memory stays near one shard. For one day the steps are: read the columns the later
steps need, ``clean_pipeline``, ``resample_all``, ``make_windows`` (per shard, then merged and
ordered by (mmsi, t0)), and ``assign_split`` for every period (pilot and main), since a
window's split depends on the period's day ranges.

Simplification (ADR 0018): a voyage that crosses midnight UTC is cut at the day boundary and
becomes two voyages. Every window must lie inside one split's day range anyway, so only
windows that would have crossed the boundary are affected.

Caching. A finished day is written to ``<interim>/windows/<config_hash>/<day>.npz`` (the
windows plus one split label array per period) and its clean report, window counts and
timings to ``<day>.json`` beside it. The JSON is written last and is the completion marker,
so an interrupted day is recomputed. A re-run skips every finished day.

Concatenation. ``write_period`` joins the cached days into one ``.npz`` per split under
``<out>/<config_hash>/<period>/`` together with ``meta.json``. The split files are written one
array at a time as zip members, so memory stays near one day rather than the whole split.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import resource
import subprocess
import time
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from aistraj.config import DataConfig, config_hash
from aistraj.data.clean import clean_pipeline
from aistraj.data.resample import resample_all
from aistraj.data.splits import (
    WINDOW_SPLITS,
    assign_split,
    assign_split_by_vessel,
    check_no_leakage,
)
from aistraj.data.windows import FLAG_KEYS, concat_drops, make_windows_and_drops, save_windows_npz

log = logging.getLogger("build_dataset")

REPO_ROOT = Path(__file__).resolve().parents[3]
PERIODS: tuple[str, ...] = ("pilot", "main")
# Columns read from a day parquet: all that cleaning, resampling and windowing use.
READ_COLUMNS: tuple[str, ...] = (
    "ts",
    "mmsi",
    "lat",
    "lon",
    "sog",
    "cog",
    "heading",
    "mobile_type",
    "ship_type",
    "width",
    "length",
    "name",
)
# Text columns read as dictionary-encoded (pandas categorical). Read as Python strings they
# cost about 1 GB of objects per day; the categories are a few thousand distinct values.
DICTIONARY_COLUMNS: tuple[str, ...] = ("mobile_type", "ship_type", "name")
LABEL_PREFIX = "split__"
# MMSI shards per day. Cleaning, resampling and windowing are per vessel, so sharding by
# mmsi % SHARDS gives the same windows while bounding peak memory (ADR 0018).
SHARDS = 8


@dataclass(frozen=True)
class DayStatus:
    """What happened for one day: whether it came from cache, its sizes, timings and memory."""

    day: str
    cached: bool
    windows: int
    seconds: dict[str, float] = field(default_factory=dict)
    peak_rss_mb: float = 0.0
    clean_report: dict[str, Any] = field(default_factory=dict)
    labels: dict[str, dict[str, int]] = field(default_factory=dict)


def period_ranges(cfg: DataConfig, period: str) -> dict[str, tuple[str, str]]:
    """Inclusive ISO day ranges for "train", "val" and "test" in the given period."""
    if period not in PERIODS:
        raise ValueError(f"unknown period {period!r}; expected one of {PERIODS}")
    ranges = cfg.split.pilot_days if period == "pilot" else cfg.split.days
    return {"train": ranges.train, "val": ranges.val, "test": ranges.test}


def _days_between(first: str, last: str) -> list[str]:
    out = []
    current = date.fromisoformat(first)
    end = date.fromisoformat(last)
    while current <= end:
        out.append(current.isoformat())
        current += timedelta(days=1)
    return out


def period_days(cfg: DataConfig, period: str) -> list[str]:
    """Every day that belongs to a split in the period, sorted."""
    days: set[str] = set()
    for first, last in period_ranges(cfg, period).values():
        days.update(_days_between(first, last))
    return sorted(days)


def cache_dir(interim_root: Path, cfg: DataConfig) -> Path:
    """Per-day cache directory for this configuration."""
    return interim_root / "windows" / config_hash(cfg)


def period_out_dir(out_root: Path, cfg: DataConfig, period: str) -> Path:
    """Output directory of one period.

    Pilot and main share a config hash, so each period gets its own directory.
    """
    return out_root / config_hash(cfg) / period


def _peak_rss_mb() -> float:
    # ru_maxrss is in kilobytes on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _status_from_json(path: Path, day: str, *, cached: bool) -> DayStatus:
    data = json.loads(path.read_text())
    return DayStatus(
        day=day,
        cached=cached,
        windows=int(data["windows"]),
        seconds=data.get("seconds", {}),
        peak_rss_mb=float(data.get("peak_rss_mb", 0.0)),
        clean_report=data["clean_report"],
        labels=data["labels"],
    )


def _has_flags(npz_path: Path) -> bool:
    """True if a cached day has the quality flags. Days cached before ADR 0027 do not."""
    with np.load(npz_path, allow_pickle=False) as z:
        return set(FLAG_KEYS) <= set(z.files)


def _read_table(path: Path) -> pa.Table:
    return pq.read_table(path, columns=list(READ_COLUMNS), read_dictionary=list(DICTIONARY_COLUMNS))


def _merge_windows(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate the windows of several shards and order them by (mmsi, t0).

    The order does not depend on how the day was sharded, so the output of one shard and of
    many shards is identical (tested in ``tests/test_pipeline.py``).
    """
    merged = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    order = np.lexsort((merged["t0"], merged["mmsi"]))
    return {key: value[order] for key, value in merged.items()}


def build_day(
    day: str,
    daily_parquet: Path,
    cfg: DataConfig,
    cache: Path,
    *,
    shards: int = SHARDS,
) -> DayStatus:
    """Compute (or load from cache) the windows of one day, with split labels for each period.

    The day is cleaned, resampled and windowed in ``shards`` groups of MMSIs (``mmsi % shards``).
    Every step works per vessel, so the result equals processing the whole day at once; the
    sharding only bounds peak memory (ADR 0018).
    """
    if shards < 1:
        raise ValueError("shards must be at least 1")
    cache.mkdir(parents=True, exist_ok=True)
    npz_path = cache / f"{day}.npz"
    json_path = cache / f"{day}.json"
    if npz_path.exists() and json_path.exists() and _has_flags(npz_path):
        return _status_from_json(json_path, day, cached=True)

    seconds: dict[str, float] = {"read": 0.0, "clean": 0.0, "resample": 0.0, "windows": 0.0}
    interval_s = cfg.resample.interval_s
    t = time.perf_counter()
    table = _read_table(daily_parquet)
    shard_of = table["mmsi"].to_numpy() % shards
    seconds["read"] += time.perf_counter() - t

    parts: list[dict[str, np.ndarray]] = []
    drops: list[dict[str, np.ndarray]] = []
    reports: list[dict[str, Any]] = []
    for shard in range(shards):
        idx = np.flatnonzero(shard_of == shard)
        if idx.size == 0:
            continue
        t = time.perf_counter()
        raw = table.take(idx).to_pandas()
        seconds["read"] += time.perf_counter() - t

        t = time.perf_counter()
        clean, report = clean_pipeline(raw, cfg.clean)
        del raw
        seconds["clean"] += time.perf_counter() - t
        reports.append(report)

        t = time.perf_counter()
        resampled = resample_all(clean, cfg.resample)
        del clean
        seconds["resample"] += time.perf_counter() - t

        t = time.perf_counter()
        win_s, drop_s = make_windows_and_drops(
            resampled,
            cfg.windows,
            interval_s=interval_s,
            implied_speed_max_kn=cfg.clean.implied_speed_max_kn,
            causal_anchor=cfg.resample.causal_anchor,
        )
        parts.append(win_s)
        drops.append(drop_s)
        del resampled
        seconds["windows"] += time.perf_counter() - t
    del table, shard_of

    t = time.perf_counter()
    if parts:
        win = _merge_windows(parts)
        clean_report = _sum_clean_reports(reports)
        dropped = concat_drops(drops)
    else:  # a day with no rows: an empty window set with the usual keys
        win, dropped = make_windows_and_drops(
            pd.DataFrame(columns=["voyage_id"]),
            cfg.windows,
            interval_s=interval_s,
            implied_speed_max_kn=cfg.clean.implied_speed_max_kn,
            causal_anchor=cfg.resample.causal_anchor,
        )
        clean_report = {"input_rows": 0, "output_rows": 0}
    del parts

    arrays: dict[str, np.ndarray] = dict(win)
    # Voyage ids restart at 0 each day, so prefix the day to keep them unique across days.
    arrays["voyage_id"] = np.char.add(f"{day}/", np.asarray(win["voyage_id"]).astype(str))
    labels: dict[str, dict[str, int]] = {}
    for period in PERIODS:
        lab = window_split_labels(win, cfg, period)
        arrays[f"{LABEL_PREFIX}{period}"] = lab.astype("<U6")
        labels[period] = {s: int(np.count_nonzero(lab == s)) for s in WINDOW_SPLITS}
    seconds["windows"] += time.perf_counter() - t

    t = time.perf_counter()
    tmp = cache / f"{day}.tmp.npz"
    save_windows_npz(str(tmp), arrays)
    os.replace(tmp, npz_path)
    seconds["write"] = time.perf_counter() - t

    payload = {
        "day": day,
        "config_hash": config_hash(cfg),
        "shards": shards,
        "windows": len(win["mmsi"]),
        "dropped_stationary": len(dropped["mmsi"]),
        "clean_report": clean_report,
        "labels": labels,
        "seconds": {k: round(v, 3) for k, v in seconds.items()},
        "peak_rss_mb": round(_peak_rss_mb(), 1),
    }
    _write_json_atomic(json_path, payload)
    return _status_from_json(json_path, day, cached=False)


def window_split_labels(win: dict[str, np.ndarray], cfg: DataConfig, period: str) -> np.ndarray:
    """Split label of every window of one period, by ``cfg.split.mode`` (ADR 0026).

    ``vessel_date`` uses the vessel group and the date block of the period (ADR 0008).
    ``vessel`` labels by vessel alone and ignores the period's date ranges.
    """
    if cfg.split.mode == "vessel":
        sh = cfg.split.vessel_shares
        shares = (sh.train, sh.val_es, sh.calib, sh.test)
        return assign_split_by_vessel(win["mmsi"], shares, salt=cfg.split.hash_salt)
    fracs = (cfg.split.vessel_frac.train, cfg.split.vessel_frac.val, cfg.split.vessel_frac.test)
    return assign_split(
        win["t0"],
        win["mmsi"],
        period_ranges(cfg, period),
        cfg=cfg.windows,
        salt=cfg.split.hash_salt,
        fracs=fracs,
        interval_s=cfg.resample.interval_s,
    )


def _build_day_args(args: tuple[str, Path, DataConfig, Path]) -> DayStatus:
    return build_day(*args)


def _member(path: Path, key: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        return z[key]


def _day_keys(path: Path) -> list[str]:
    with np.load(path, allow_pickle=False) as z:
        return [k for k in z.files if not k.startswith(LABEL_PREFIX)]


def _write_member(zf: zipfile.ZipFile, key: str, arr: np.ndarray) -> None:
    with zf.open(f"{key}.npy", "w", force_zip64=True) as fh:
        np.lib.format.write_array(fh, np.ascontiguousarray(arr), allow_pickle=False)


def _write_split(out: Path, day_paths: list[Path], label_key: str, split: str) -> int:
    """Write one split as an .npz, one array at a time. Returns the window count.

    Numeric arrays are streamed day by day into the zip member, so only one day's array is
    in memory. String arrays are small and are concatenated in memory.
    """
    labels = [_member(p, label_key) == split for p in day_paths]
    total = int(sum(int(m.sum()) for m in labels))
    keys = _day_keys(day_paths[0])
    tmp = out.with_name(out.stem + ".tmp.npz")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for key in keys:
            first = _member(day_paths[0], key)
            if first.dtype.kind in "OUS":
                parts = [_member(p, key)[m] for p, m in zip(day_paths, labels, strict=True)]
                _write_member(zf, key, np.concatenate(parts))
                continue
            header = {
                "descr": np.lib.format.dtype_to_descr(first.dtype),
                "fortran_order": False,
                "shape": (total, *first.shape[1:]),
            }
            with zf.open(f"{key}.npy", "w", force_zip64=True) as fh:
                np.lib.format.write_array_header_1_0(fh, header)
                for p, m in zip(day_paths, labels, strict=True):
                    fh.write(np.ascontiguousarray(_member(p, key)[m]).tobytes())
    os.replace(tmp, out)
    return total


def _split_stats(
    day_paths: list[Path], label_key: str, split: str, horizon_idx: list[int], horizons: list[int]
) -> dict[str, Any]:
    """Sanity numbers for one split: vessels, median SOG, ship groups, CV error in metres.

    The constant-velocity error is the distance between the true future offset and the CV
    prediction, per horizon. Its mean is dominated by a tail of manoeuvring windows, so the
    median is reported next to it.
    """
    sog_parts: list[np.ndarray] = []
    err_parts: list[np.ndarray] = []
    groups: Counter[str] = Counter()
    vessels = np.empty(0, dtype=np.int64)
    for p in day_paths:
        with np.load(p, allow_pickle=False) as z:
            mask = z[label_key] == split
            if not mask.any():
                continue
            sog_parts.append(z["sog0"][mask])
            groups.update(z["ship_group"][mask].tolist())
            vessels = np.union1d(vessels, z["mmsi"][mask])
            err = np.linalg.norm(z["Y"][mask] - z["Y_cv"][mask], axis=-1)
        err_parts.append(err[:, horizon_idx])
    n = int(sum(len(s) for s in sog_parts))
    errors = np.concatenate(err_parts) if err_parts else np.empty((0, len(horizon_idx)))
    return {
        "vessels": int(len(vessels)),
        "median_sog0_kn": float(np.median(np.concatenate(sog_parts))) if n else None,
        "ship_group_fraction": {g: c / n for g, c in sorted(groups.items())} if n else {},
        "cv_error_mean_m": {
            f"{h}min": (float(errors[:, i].mean()) if n else None) for i, h in enumerate(horizons)
        },
        "cv_error_median_m": {
            f"{h}min": (float(np.median(errors[:, i])) if n else None)
            for i, h in enumerate(horizons)
        },
    }


def _sum_clean_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Add the per-day clean reports: integer counts and per-column counts are summed."""
    totals: dict[str, Any] = {}
    for report in reports:
        for key, value in report.items():
            if isinstance(value, dict):
                sub = totals.setdefault(key, {})
                for col, n in value.items():
                    sub[col] = sub.get(col, 0) + int(n)
            else:
                totals[key] = totals.get(key, 0) + int(value)
    return totals


def _git_state() -> tuple[str, bool]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False
    return commit, bool(status.strip())


def write_period(
    cache: Path, days: list[str], cfg: DataConfig, period: str, out_dir: Path
) -> dict[str, Any]:
    """Concatenate the cached days of a period into split files and ``meta.json``.

    Runs ``check_no_leakage`` over every window before any split file is written, and raises
    ``ValueError`` if a vessel appears in two splits.
    """
    day_paths = [cache / f"{d}.npz" for d in days]
    label_key = f"{LABEL_PREFIX}{period}"

    mmsi_all, labels_all = [], []
    for p in day_paths:
        with np.load(p, allow_pickle=False) as z:
            mmsi_all.append(z["mmsi"])
            labels_all.append(z[label_key])
    check_no_leakage(np.concatenate(labels_all), np.concatenate(mmsi_all))
    del mmsi_all, labels_all

    out_dir.mkdir(parents=True, exist_ok=True)
    horizons = list(cfg.windows.eval_horizons_min)
    horizon_idx = [m * 60 // cfg.resample.interval_s - 1 for m in horizons]
    splits: dict[str, Any] = {}
    for split in WINDOW_SPLITS:
        t = time.perf_counter()
        count = _write_split(out_dir / f"{split}.npz", day_paths, label_key, split)
        stats = _split_stats(day_paths, label_key, split, horizon_idx, horizons)
        splits[split] = {"windows": count, **stats}
        log.info(
            "%s/%s: %d windows, %d vessels (%.1f s)",
            period,
            split,
            count,
            stats["vessels"],
            time.perf_counter() - t,
        )

    day_reports = [json.loads((cache / f"{d}.json").read_text()) for d in days]
    commit, dirty = _git_state()
    meta = {
        "config_hash": config_hash(cfg),
        "period": period,
        "days": days,
        "git_commit": commit,
        "git_dirty": dirty,
        "config": asdict(cfg),
        "windows_total": sum(s["windows"] for s in splits.values()),
        "n_dropped_stationary": sum(d["dropped_stationary"] for d in day_reports),
        "splits": splits,
        "clean_totals": _sum_clean_reports([d["clean_report"] for d in day_reports]),
        "leakage_check": "passed",
    }
    _write_json_atomic(out_dir / "meta.json", meta)
    return meta


def _is_built(out_dir: Path) -> bool:
    return (out_dir / "meta.json").exists() and all(
        (out_dir / f"{s}.npz").exists() for s in WINDOW_SPLITS
    )


def build_period(
    daily_dir: Path,
    cfg: DataConfig,
    period: str,
    interim_root: Path,
    out_root: Path,
    workers: int = 1,
) -> dict[str, Any]:
    """Build one period: process every day that is not cached, then write the split files.

    Days whose daily parquet is missing and that are not cached are reported and block the
    split files (the run returns ``status == "incomplete"``); the finished days stay cached so a
    later run continues where this one stopped.
    """
    days = period_days(cfg, period)
    cache = cache_dir(interim_root, cfg)
    out_dir = period_out_dir(out_root, cfg, period)

    def cached(day: str) -> bool:
        return (cache / f"{day}.npz").exists() and (cache / f"{day}.json").exists()

    missing = [d for d in days if not cached(d) and not (daily_dir / f"{d}.parquet").exists()]
    todo = [
        (d, daily_dir / f"{d}.parquet", cfg, cache)
        for d in days
        if not cached(d) and d not in missing
    ]
    log.info(
        "period %s: %d days, %d cached, %d to compute, %d missing",
        period,
        len(days),
        len(days) - len(todo) - len(missing),
        len(todo),
        len(missing),
    )

    # Every day runs in a fresh spawned process. Within one process the allocator keeps the
    # memory of earlier days, so peak RSS grew by about 0.9 GB over seven days; a fresh process
    # per day keeps each day near its own peak (about 2.7 GB).
    done = 0
    if todo:
        with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
            for status in pool.imap_unordered(_build_day_args, todo):
                done += 1
                _log_day(done, len(todo), status)

    if missing:
        log.error("period %s incomplete: %d day(s) missing: %s", period, len(missing), missing)
        return {"status": "incomplete", "missing": missing, "days": len(days)}
    if _is_built(out_dir):
        log.info("period %s: split files already built in %s", period, out_dir)
        return {"status": "up-to-date", "out_dir": str(out_dir), "days": len(days)}

    meta = write_period(cache, days, cfg, period, out_dir)
    log.info("period %s: wrote %s", period, out_dir)
    return {"status": "built", "out_dir": str(out_dir), "days": len(days), "meta": meta}


def _log_day(done: int, total: int, status: DayStatus) -> None:
    stages = ", ".join(f"{k} {v:.1f}s" for k, v in status.seconds.items())
    log.info(
        "[%d/%d] %s: %d windows (%s); peak RSS %.0f MB",
        done,
        total,
        status.day,
        status.windows,
        stages or "cached",
        status.peak_rss_mb,
    )
