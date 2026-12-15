"""VES-24 / VES-25: straight, manoeuvring and slow breakdown with a past-only label.

The report's manoeuvre label (``manoeuvre_labels``) is set from the FUTURE track: the angle between
the first and last 1-minute segments of the target. It selects on the outcome, and at SOG below
3 kn GPS jitter alone gives it a large angle. This script recomputes, from the committed per-window
errors and the test windows, the breakdown under the old label and under the past-only label of
``aistraj.eval.metrics.past_manoeuvre_labels`` (straight, manoeuvring, slow). It writes:

* ``breakdown_by_label.csv``: per label and group, the window and vessel counts, the CV and
  ensemble mean and median error, and the ensemble-minus-CV paired differences at +10, +20 and
  +30 minutes, with vessel-cluster 95 % intervals (``aistraj.eval.bootstrap``);
* ``crosstab_labels.csv``: the old label against the new one, in windows;
* ``gain_concentration.csv``: the share of the ensemble's mean gain held by the top 5 vessels, by
  ship group, by label and by past-turn bin;
* ``tails.csv``: the share of each model's mean error carried by the worst 1 % and 10 % of windows;
* ``coverage_by_label.csv``: 90 % conformal coverage of the ensemble region, by label group, with
  vessel-cluster 95 % intervals, using the production calibrator (``runs/eval_vessel_v5``);
* ``meta.json``: commit, inputs and parameters.

The ensemble predictions it needs for coverage come from ``runs/ves24_cache/ensemble_test.npz``
(written by the same model call as ``eval.run.predict_model``). Usage::

    uv run python scripts/manoeuvre_breakdown.py --data-dir data/processed/773ce47f2150/main \\
        --eval-dir runs/eval_vessel_v5 --cache-dir runs/ves24_cache \\
        --out-dir reports/results/manoeuvre_v2
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from aistraj.eval.bootstrap import (
    cluster_bootstrap_ci,
    paired_difference_ci,
    paired_median_difference_ci,
)
from aistraj.eval.conformal import ConformalCalibrator
from aistraj.eval.metrics import (
    HORIZON_STEPS,
    manoeuvre_labels,
    past_heading_change_deg,
    past_manoeuvre_labels,
)
from aistraj.eval.run import git_commit

REPO_ROOT = Path(__file__).resolve().parents[1]
N_BOOT = 1000
SEED = 0
TURN_EDGES_DEG = (15.0, 45.0, 90.0)
TURN_NAMES = ("0-15", "15-45", "45-90", ">=90")
CV, ENS = "cv", "ensemble"
LABEL_GROUPS = {
    "old_future_label": ("straight", "manoeuvring"),
    "new_past_label": ("straight", "manoeuvring", "slow"),
}
HORIZON_COLS = {10: 0, 20: 1, 30: 2}  # columns of per_window_errors (N, 3)


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_inputs(data_dir: Path, eval_dir: Path) -> dict[str, np.ndarray]:
    """Test windows and per-window errors, checked to be in the same row order."""
    with np.load(data_dir / "test.npz") as npz:
        win = {
            "mmsi": npz["mmsi"].astype(np.int64),
            "Y": npz["Y"].astype(np.float64),
            "hist_lat": npz["hist_lat"],
            "hist_lon": npz["hist_lon"],
            "ship_group": npz["ship_group"],
            "hist_sog": npz["X_seq"][:, :, 2].astype(np.float64) * 10.0,  # X_seq sog is kn / 10
        }
    with np.load(eval_dir / "per_window_errors.npz") as npz:
        if not np.array_equal(npz["mmsi"], win["mmsi"]):
            raise SystemExit("per_window_errors.npz does not align with test.npz (mmsi order)")
        win["cv"] = npz[CV]
        win[ENS] = npz[ENS]
    return win


def group_stats(label_name: str, group: str, mask: np.ndarray, win: dict) -> list[dict]:
    """Per horizon: error summaries and vessel-cluster CIs for one group of windows."""
    cl = win["mmsi"][mask]
    rows = []
    for h, col in HORIZON_COLS.items():
        cv = win[CV][mask, col]
        ens = win[ENS][mask, col]
        row: dict[str, object] = {
            "label": label_name,
            "group": group,
            "horizon_min": h,
            "windows": int(mask.sum()),
            "vessels": int(np.unique(cl).size),
        }
        for tag, vals in (("cv", cv), ("ens", ens)):
            m, lo, hi = cluster_bootstrap_ci(vals, cl, N_BOOT, seed=SEED, stat=np.mean)
            med, mlo, mhi = cluster_bootstrap_ci(vals, cl, N_BOOT, seed=SEED, stat=np.median)
            row.update({f"{tag}_mean_m": m, f"{tag}_mean_lo_m": lo, f"{tag}_mean_hi_m": hi})
            row.update(
                {f"{tag}_median_m": med, f"{tag}_median_lo_m": mlo, f"{tag}_median_hi_m": mhi}
            )
        dm, dlo, dhi = paired_difference_ci(ens, cv, cl, N_BOOT, seed=SEED)
        dd, ddlo, ddhi = paired_median_difference_ci(ens, cv, cl, N_BOOT, seed=SEED)
        row.update({"diff_mean_m": dm, "diff_mean_lo_m": dlo, "diff_mean_hi_m": dhi})
        row.update({"diff_median_m": dd, "diff_median_lo_m": ddlo, "diff_median_hi_m": ddhi})
        row["ens_better_share"] = float(np.mean(ens < cv))
        rows.append(row)
    return rows


def breakdown_table(win: dict, labels: dict[str, np.ndarray]) -> pd.DataFrame:
    rows: list[dict] = []
    everyone = np.ones(win["mmsi"].size, dtype=bool)
    for name, lab in labels.items():
        rows += group_stats(name, "all", everyone, win)
        for group in LABEL_GROUPS[name]:
            rows += group_stats(name, group, lab == group, win)
    return pd.DataFrame(rows)


def crosstab(old: np.ndarray, new: np.ndarray) -> pd.DataFrame:
    ct = pd.crosstab(pd.Series(old, name="future_label"), pd.Series(new, name="past_label"))
    shares = ct.div(ct.sum(axis=1), axis=0).add_prefix("share_of_row_")
    return ct.join(shares).reset_index()


def gain_concentration(win: dict, labels: dict[str, np.ndarray]) -> pd.DataFrame:
    """Shares of the ensemble's mean gain (CV minus ensemble) by vessel, ship group, label and bin.

    A share is a sum over the group divided by the sum over all windows. Top-5 is the share of the
    five vessels with the largest net gain.
    """
    rows: list[dict[str, object]] = []
    mmsi = win["mmsi"]
    ships = win["ship_group"].astype(str)
    turn = past_heading_change_deg(win["hist_lat"], win["hist_lon"])
    turn_bin = np.array(TURN_NAMES, dtype=object)[
        np.searchsorted(TURN_EDGES_DEG, turn, side="right")
    ]
    for h, col in HORIZON_COLS.items():
        gain = win[CV][:, col] - win[ENS][:, col]
        total = gain.sum()
        rows.append(
            {"metric": "mean_gain_m", "group": "all", "horizon_min": h, "value": gain.mean()}
        )
        per_vessel = pd.Series(gain).groupby(mmsi).sum().sort_values(ascending=False)
        rows.append(
            {
                "metric": "vessels_favouring_ensemble",
                "group": "all",
                "horizon_min": h,
                "value": int((per_vessel > 0).sum()),
            }
        )
        rows.append(
            {
                "metric": "top5_vessel_gain_share",
                "group": "all",
                "horizon_min": h,
                "value": per_vessel.iloc[:5].sum() / total,
            }
        )
        rows.append(
            {
                "metric": "top10_vessel_gain_share",
                "group": "all",
                "horizon_min": h,
                "value": per_vessel.iloc[:10].sum() / total,
            }
        )
        for group, share in pd.Series(gain).groupby(ships).sum().items():
            rows.append(
                {
                    "metric": "ship_group_gain_share",
                    "group": group,
                    "horizon_min": h,
                    "value": share / total,
                }
            )
        for name, lab in labels.items():
            for group in LABEL_GROUPS[name]:
                sel = lab == group
                rows.append(
                    {
                        "metric": f"{name}_gain_share",
                        "group": group,
                        "horizon_min": h,
                        "value": gain[sel].sum() / total,
                    }
                )
                rows.append(
                    {
                        "metric": f"{name}_window_share",
                        "group": group,
                        "horizon_min": h,
                        "value": sel.mean(),
                    }
                )
        for name in TURN_NAMES:
            sel = turn_bin == name
            rows.append(
                {
                    "metric": "past_turn_gain_share",
                    "group": name,
                    "horizon_min": h,
                    "value": gain[sel].sum() / total,
                }
            )
            rows.append(
                {
                    "metric": "past_turn_window_share",
                    "group": name,
                    "horizon_min": h,
                    "value": sel.mean(),
                }
            )
    return pd.DataFrame(rows)


def tails(win: dict) -> pd.DataFrame:
    rows = []
    for model in (CV, ENS):
        for h, col in HORIZON_COLS.items():
            e = np.sort(win[model][:, col])[::-1]
            total = e.sum()
            for share in (0.01, 0.10):
                k = int(round(share * e.size))
                rows.append(
                    {
                        "model": model,
                        "horizon_min": h,
                        "top_share_of_windows": share,
                        "share_of_mean": e[:k].sum() / total,
                    }
                )
    return pd.DataFrame(rows)


def coverage(win: dict, labels: dict[str, np.ndarray], cache: Path, cal_dir: Path) -> pd.DataFrame:
    """Conditional 90 % coverage of the ensemble region, global split calibrator, by group."""
    cal = ConformalCalibrator.from_dict(
        json.loads((cal_dir / "calibrators" / "ensemble.json").read_text(encoding="utf-8"))
    )
    with np.load(cache / "ensemble_test.npz") as npz:
        mu, cov = npz["mu"], npz["cov"]
    hits = cal.hits(mu, cov, win["Y"])[0.9]
    cl = win["mmsi"]
    rows = []
    for name, lab in labels.items():
        groups = {"all": np.ones(lab.size, dtype=bool)}
        groups.update({g: lab == g for g in LABEL_GROUPS[name]})
        for group, sel in groups.items():
            for h, step in HORIZON_STEPS.items():
                vals = hits[sel, step].astype(np.float64)
                est, lo, hi = cluster_bootstrap_ci(vals, cl[sel], N_BOOT, seed=SEED)
                rows.append(
                    {
                        "label": name,
                        "group": group,
                        "horizon_min": h,
                        "windows": int(sel.sum()),
                        "coverage_90": est,
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Past-only manoeuvre breakdown (VES-24, VES-25).")
    ap.add_argument("--data-dir", default="data/processed/773ce47f2150/main")
    ap.add_argument("--eval-dir", default="runs/eval_vessel_v5")
    ap.add_argument("--cache-dir", default="runs/ves24_cache")
    ap.add_argument("--out-dir", default="reports/results/manoeuvre_v2")
    args = ap.parse_args()

    data_dir = _resolve(args.data_dir)
    eval_dir = _resolve(args.eval_dir)
    cache = _resolve(args.cache_dir)
    out = _resolve(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    win = load_inputs(data_dir, eval_dir)
    old = manoeuvre_labels(win["Y"])
    new = past_manoeuvre_labels(win["hist_lat"], win["hist_lon"], win["hist_sog"])
    labels = {"old_future_label": old, "new_past_label": new}

    breakdown_table(win, labels).to_csv(
        out / "breakdown_by_label.csv", index=False, float_format="%.4f"
    )
    crosstab(old, new).to_csv(out / "crosstab_labels.csv", index=False, float_format="%.4f")
    gain_concentration(win, labels).to_csv(
        out / "gain_concentration.csv", index=False, float_format="%.4f"
    )
    tails(win).to_csv(out / "tails.csv", index=False, float_format="%.4f")
    coverage(win, labels, cache, eval_dir).to_csv(
        out / "coverage_by_label.csv", index=False, float_format="%.4f"
    )

    commit, dirty = git_commit(exclude=[out.parent])
    info = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "data_dir": str(data_dir),
        "eval_dir": str(eval_dir),
        "ensemble_predictions": str(cache / "ensemble_test.npz"),
        "old_label": "future track: angle between the first and last 1-min segments, > 20 deg",
        "new_label": "past only: smoothed course change over the history (5-fix displacements), "
        "> 20 deg; median history SOG < 3 kn is 'slow'",
        "past_heading_span_fixes": 5,
        "slow_sog_kn": 3.0,
        "turn_edges_deg": list(TURN_EDGES_DEG),
        "bootstrap": {"n_boot": N_BOOT, "seed": SEED, "resample": "vessel"},
        "windows": int(win["mmsi"].size),
        "vessels": int(np.unique(win["mmsi"]).size),
    }
    (out / "meta.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
