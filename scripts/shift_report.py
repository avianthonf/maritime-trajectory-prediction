"""March-vs-June comparison for the distribution-shift test (VES-4, ADR 0041).

Reads the per-window errors of three evaluation runs, and writes ``shift_compare.csv``: the
mean and median error per model and horizon, each with a vessel-cluster bootstrap CI, and the
change from March to June (and to the unseen-vessel June subset) with its CI.

    uv run python scripts/shift_report.py \\
        --march runs/eval_vessel_v5 --june runs/eval_shift_june \\
        --unseen runs/eval_shift_june_unseen --out reports/results/shift/shift_compare.csv

The three runs are bootstrapped independently by vessel. March and June share 912 vessels, so
the CI of a change treats the two samples as independent. That ignores the shared vessels, and
the report says so.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("cv", "kalman", "gru_mdn", "ensemble")
HORIZONS = (10, 20, 30)
N_BOOT = 1000
SEED = 0
STATS = {"mean": np.mean, "median": np.median}


def boot_stats(
    values: np.ndarray, clusters: np.ndarray, stat: str, n_boot: int = N_BOOT, seed: int = SEED
) -> np.ndarray:
    """One bootstrap replicate of ``stat`` per resample of vessels (with replacement)."""
    uniq, codes = np.unique(clusters, return_inverse=True)
    codes = codes.reshape(-1)
    order = np.argsort(codes, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(codes, minlength=len(uniq)))])
    members = [order[bounds[c] : bounds[c + 1]] for c in range(len(uniq))]
    draws = np.random.default_rng(seed).integers(0, len(uniq), size=(n_boot, len(uniq)))
    fn = STATS[stat]
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([members[c] for c in draws[b]])
        out[b] = fn(values[idx])
    return out


def load_run(run_dir: Path) -> dict[str, np.ndarray]:
    return dict(np.load(run_dir / "per_window_errors.npz"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="March-vs-June error and CI comparison (ADR 0041)")
    parser.add_argument("--march", type=Path, required=True)
    parser.add_argument("--june", type=Path, required=True)
    parser.add_argument("--unseen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    runs = {
        "march": load_run(args.march),
        "june_all": load_run(args.june),
        "june_unseen": load_run(args.unseen),
    }
    rows = []
    for model in MODELS:
        for h_idx, horizon in enumerate(HORIZONS):
            # One bootstrap per (run, stat): the CIs and the change CIs share these replicates.
            per: dict[str, dict] = {}
            for name, d in runs.items():
                err = d[model][:, h_idx]
                clusters = d["mmsi"]
                per[name] = {"n": len(err), "vessels": len(np.unique(clusters))}
                for stat, fn in STATS.items():
                    boots = boot_stats(err, clusters, stat)
                    per[name][stat] = (float(fn(err)), boots)
                    lo, hi = np.quantile(boots, [0.025, 0.975])
                    rows.append(
                        {
                            "model": model,
                            "horizon_min": horizon,
                            "sample": name,
                            "stat": stat,
                            "estimate_m": per[name][stat][0],
                            "ci_lo_m": float(lo),
                            "ci_hi_m": float(hi),
                            "n_windows": per[name]["n"],
                            "n_vessels": per[name]["vessels"],
                        }
                    )
            for comp, (a, b) in {
                "june_all_minus_march": ("june_all", "march"),
                "june_unseen_minus_march": ("june_unseen", "march"),
            }.items():
                for stat in STATS:
                    est = per[a][stat][0] - per[b][stat][0]
                    lo, hi = np.quantile(per[a][stat][1] - per[b][stat][1], [0.025, 0.975])
                    rows.append(
                        {
                            "model": model,
                            "horizon_min": horizon,
                            "sample": comp,
                            "stat": stat,
                            "estimate_m": est,
                            "ci_lo_m": float(lo),
                            "ci_hi_m": float(hi),
                            "n_windows": np.nan,
                            "n_vessels": np.nan,
                        }
                    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False, float_format="%.6g")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
