"""VES-24 gap flag: largest raw-fix gap in each window's span, and the headline with and without it.

For every test and calibration window of build 773ce47f2150, this finds the longest silence
between consecutive raw AIS fixes of the same vessel that overlaps the window's 59-minute span
(history t0-29 min to target t0+30 min). The raw fixes are the daily parquet files, de-duplicated
per (mmsi, ts) as the cleaning step does. Windows whose span holds a silence above 2 minutes are
the ones the resampler filled by straight-line interpolation (ADR 0047).

Outputs:

* ``reports/results/gap_flags/counts.csv``: window counts per split, by gap threshold, and their
  overlap with the existing quality flags;
* ``reports/results/gap_flags/sensitivity.csv``: ensemble and CV mean and median error at +10, +20
  and +30 minutes, with and without windows whose gap is above 2 minutes, with vessel-cluster
  95 % intervals (``aistraj.eval.bootstrap``);
* ``reports/results/gap_flags/meta.json``: commit, inputs and parameters.

The per-window gap values are written to ``runs/ves24_cache/gap_<split>.npz`` and are not committed.
The script refuses to run while a day of the build is missing from ``data/interim/daily``.

Usage::

    uv run python scripts/gap_flags.py --data-dir data/processed/773ce47f2150/main \\
        --daily-dir data/interim/daily --eval-dir runs/eval_vessel_v5
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from aistraj.data.gaps import RawFixIndex, dedupe_fixes
from aistraj.eval.bootstrap import (
    cluster_bootstrap_ci,
    paired_difference_ci,
    paired_median_difference_ci,
)
from aistraj.eval.run import git_commit

REPO_ROOT = Path(__file__).resolve().parents[1]
DAY_NS = 86_400 * 10**9
NEIGHBOUR_NS = 2 * 3_600 * 10**9  # fixes this far either side of a day can bound its windows
GAP_MIN = 2.0
GAP_MIN_LARGE = 5.0
SPLITS = ("test", "calib")
HORIZON_COL = {10: 0, 20: 1, 30: 2}  # columns of per_window_errors (N, 3)
MODELS = ("cv", "ensemble")
N_BOOT = 1000
SEED = 0


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def day_start_ns(day: str) -> int:
    return int(pd.Timestamp(day, tz="UTC").value)


def read_day_fixes(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Raw fixes of one daily file: (mmsi, ts in int64 ns UTC), de-duplicated per (mmsi, ts)."""
    df = dedupe_fixes(pq.read_table(path, columns=["mmsi", "ts"]).to_pandas())
    ts = pd.DatetimeIndex(df["ts"]).as_unit("ns").asi8
    return df["mmsi"].to_numpy(np.int64), np.asarray(ts, dtype=np.int64)


def day_index(day: str, days: list[str], daily_dir: Path) -> RawFixIndex:
    """Fix index for one day plus the neighbouring days' fixes that can bound its windows."""
    i = days.index(day)
    start = day_start_ns(day)
    end = start + DAY_NS
    mmsi, ts = read_day_fixes(daily_dir / f"{day}.parquet")
    parts_m, parts_t = [mmsi], [ts]
    if i > 0:
        m, t = read_day_fixes(daily_dir / f"{days[i - 1]}.parquet")
        keep = t >= start - NEIGHBOUR_NS
        parts_m.append(m[keep])
        parts_t.append(t[keep])
    if i + 1 < len(days):
        m, t = read_day_fixes(daily_dir / f"{days[i + 1]}.parquet")
        keep = t < end + NEIGHBOUR_NS
        parts_m.append(m[keep])
        parts_t.append(t[keep])
    return RawFixIndex(np.concatenate(parts_m), np.concatenate(parts_t))


def window_gaps(t0: np.ndarray, mmsi: np.ndarray, days: list[str], daily_dir: Path) -> np.ndarray:
    """Max raw-fix gap in minutes per window, computed one day at a time (NaN when undefined)."""
    t0 = np.asarray(t0, dtype=np.int64)
    out = np.full(t0.shape, np.nan)
    day_of = np.array([day_start_ns(d) for d in days], dtype=np.int64)
    which = np.searchsorted(day_of, t0, side="right") - 1
    for k, day in enumerate(days):
        sel = np.flatnonzero(which == k)
        if sel.size == 0:
            continue
        index = day_index(day, days, daily_dir)
        out[sel] = index.max_gap_min(mmsi[sel], t0[sel])
        print(f"  {day}: {sel.size} windows", flush=True)
    return out


def gaps_for_split(
    split: str, data_dir: Path, days: list[str], daily_dir: Path, cache_dir: Path
) -> dict[str, np.ndarray]:
    """Gap per window of one split, from the cache when it exists."""
    cache = cache_dir / f"gap_{split}.npz"
    if cache.exists():
        with np.load(cache) as npz:
            return {k: npz[k] for k in npz.files}
    with np.load(data_dir / f"{split}.npz") as npz:
        mmsi = npz["mmsi"].astype(np.int64)
        t0 = npz["t0"].astype(np.int64)
        flagged = npz["flagged"].astype(bool)
    print(f"{split}: {mmsi.size} windows", flush=True)
    gap = window_gaps(t0, mmsi, days, daily_dir)
    result = {"mmsi": mmsi, "t0": t0, "gap_min": gap, "flagged": flagged}
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **result)
    return result


def count_rows(split: str, arr: dict[str, np.ndarray]) -> dict[str, object]:
    gap = arr["gap_min"]
    gt2 = gap > GAP_MIN
    gt5 = gap > GAP_MIN_LARGE
    flagged = arr["flagged"]
    n = gap.size
    return {
        "split": split,
        "windows": n,
        "vessels": int(np.unique(arr["mmsi"]).size),
        "nan_gap": int(np.isnan(gap).sum()),
        "gap_gt_2min": int(gt2.sum()),
        "share_gap_gt_2min": float(gt2.mean()),
        "vessels_gap_gt_2min": int(np.unique(arr["mmsi"][gt2]).size),
        "gap_gt_5min": int(gt5.sum()),
        "share_gap_gt_5min": float(gt5.mean()),
        "quality_flagged": int(flagged.sum()),
        "flagged_and_gap_gt_2min": int((flagged & gt2).sum()),
        "gap_gt_2min_not_flagged": int((gt2 & ~flagged).sum()),
    }


def sensitivity_rows(gap: np.ndarray, mmsi: np.ndarray, errors: dict[str, np.ndarray]) -> list:
    """Headline mean and median per subset, model and horizon, with vessel-cluster 95 % CIs."""
    subsets = {
        "all": np.ones(gap.size, dtype=bool),
        "gap_le_2min": ~(gap > GAP_MIN),
        "gap_gt_2min": gap > GAP_MIN,
        "gap_le_5min": ~(gap > GAP_MIN_LARGE),
    }
    rows = []
    for name, keep in subsets.items():
        cl = mmsi[keep]
        for h, col in HORIZON_COL.items():
            cv = errors["cv"][keep, col]
            ens = errors["ensemble"][keep, col]
            for model, vals in (("cv", cv), ("ensemble", ens)):
                m, mlo, mhi = cluster_bootstrap_ci(vals, cl, N_BOOT, seed=SEED, stat=np.mean)
                d, dlo, dhi = cluster_bootstrap_ci(vals, cl, N_BOOT, seed=SEED, stat=np.median)
                rows.append(_row(name, model, h, keep.sum(), cl, m, mlo, mhi, d, dlo, dhi))
            dm, dmlo, dmhi = paired_difference_ci(ens, cv, cl, N_BOOT, seed=SEED)
            dd, ddlo, ddhi = paired_median_difference_ci(ens, cv, cl, N_BOOT, seed=SEED)
            rows.append(
                _row(name, "ensemble_minus_cv", h, keep.sum(), cl, dm, dmlo, dmhi, dd, ddlo, ddhi)
            )
    return rows


def _row(subset, model, h, n, cl, mean, mlo, mhi, med, dlo, dhi) -> dict[str, object]:
    return {
        "subset": subset,
        "model": model,
        "horizon_min": h,
        "windows": int(n),
        "vessels": int(np.unique(cl).size),
        "mean_m": mean,
        "mean_lo_m": mlo,
        "mean_hi_m": mhi,
        "median_m": med,
        "median_lo_m": dlo,
        "median_hi_m": dhi,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="VES-24 raw-fix gap flag and sensitivity.")
    ap.add_argument("--data-dir", default="data/processed/773ce47f2150/main")
    ap.add_argument("--daily-dir", default="data/interim/daily")
    ap.add_argument("--eval-dir", default="runs/eval_vessel_v5")
    ap.add_argument("--cache-dir", default="runs/ves24_cache")
    ap.add_argument("--out-dir", default="reports/results/gap_flags")
    args = ap.parse_args()

    data_dir = _resolve(args.data_dir)
    daily_dir = _resolve(args.daily_dir)
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    days = list(meta["days"])
    missing = [d for d in days if not (daily_dir / f"{d}.parquet").exists()]
    if missing:
        raise SystemExit(f"missing daily files, the gap flag needs every build day: {missing}")

    arrays = {
        s: gaps_for_split(s, data_dir, days, daily_dir, _resolve(args.cache_dir)) for s in SPLITS
    }
    counts = pd.DataFrame([count_rows(s, arrays[s]) for s in SPLITS])

    test = arrays["test"]
    with np.load(_resolve(args.eval_dir) / "per_window_errors.npz") as npz:
        if not np.array_equal(npz["mmsi"], test["mmsi"]):
            raise SystemExit("per_window_errors.npz rows do not align with test.npz (mmsi)")
        errors = {m: npz[m] for m in MODELS}
    sens = pd.DataFrame(sensitivity_rows(test["gap_min"], test["mmsi"], errors))

    out = _resolve(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts.to_csv(out / "counts.csv", index=False, float_format="%.6g")
    sens.to_csv(out / "sensitivity.csv", index=False, float_format="%.4f")
    commit, dirty = git_commit(exclude=[out.parent])
    info = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "data_dir": str(data_dir),
        "daily_dir": str(daily_dir),
        "days": days,
        "span_before_min": 29,
        "span_after_min": 30,
        "gap_thresholds_min": [GAP_MIN, GAP_MIN_LARGE],
        "dedupe": "first fix per (mmsi, ts) in file order, per daily file",
        "bootstrap": {"n_boot": N_BOOT, "seed": SEED, "resample": "vessel"},
    }
    (out / "meta.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(counts.to_string(index=False))
    print(sens.to_string(index=False))


if __name__ == "__main__":
    main()
