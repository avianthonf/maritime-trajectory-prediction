"""Shift in test errors when the anchor is causal, with the same checkpoints (ADR 0046).

Both evaluations score the same vessels at the same anchor times, so windows are paired on
(mmsi, t0). The non-causal evaluation is ``runs/eval_vessel_v5``; the causal one is
``runs/eval_causal_anchor`` (causal build ``7d76105076dd``). The models were trained on
non-causal anchors and are not retrained, so the shift is the effect of the input change alone.

Outputs in ``reports/results/causal_anchor``:

* ``shift_summary.csv``: mean and median error for both settings, the paired difference of means
  (causal minus non-causal) with a vessel-cluster 95% interval, and the difference of medians with
  a paired vessel-cluster interval.
* ``ranking.csv``: rank of each model by mean error at each horizon, in both settings, and the
  Kendall tau between the two orders.
* ``meta.json``: inputs, matched window count, git commit and dirty flag.

Usage::

    uv run python scripts/causal_anchor_shift.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from aistraj.eval.bootstrap import cluster_bootstrap_ci
from aistraj.eval.run import git_commit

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


def paired_median_diff_ci(
    a: np.ndarray, b: np.ndarray, clusters: np.ndarray, n_boot: int, seed: int
) -> tuple[float, float, float]:
    """Median(b) - median(a) with a vessel-cluster bootstrap that resamples both together."""
    uniq, codes = np.unique(clusters, return_inverse=True)
    codes = codes.reshape(-1)
    order = np.argsort(codes, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(codes, minlength=len(uniq)))])
    members = [order[bounds[c] : bounds[c + 1]] for c in range(len(uniq))]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boots = np.empty(n_boot)
    for k in range(n_boot):
        idx = np.concatenate([members[c] for c in draws[k]])
        boots[k] = np.median(b[idx]) - np.median(a[idx])
    est = float(np.median(b) - np.median(a))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return est, float(lo), float(hi)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--noncausal-dir", type=Path, default=Path("data/processed/773ce47f2150/main")
    )
    parser.add_argument("--causal-dir", type=Path, default=Path("data/processed/7d76105076dd/main"))
    parser.add_argument(
        "--noncausal-errors", type=Path, default=Path("runs/eval_vessel_v5/per_window_errors.npz")
    )
    parser.add_argument(
        "--causal-errors", type=Path, default=Path("runs/eval_causal_anchor/per_window_errors.npz")
    )
    parser.add_argument("--out-dir", type=Path, default=Path("reports/results/causal_anchor"))
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args(argv)

    with np.load(args.noncausal_dir / "test.npz") as d:
        key_nc = pd.DataFrame({"mmsi": d["mmsi"], "t0": d["t0"]})
    with np.load(args.causal_dir / "test.npz") as d:
        key_c = pd.DataFrame({"mmsi": d["mmsi"], "t0": d["t0"]})
    err_nc = np.load(args.noncausal_errors)
    err_c = np.load(args.causal_errors)
    if not np.array_equal(err_nc["mmsi"], key_nc["mmsi"].to_numpy()):
        raise SystemExit("non-causal errors do not match its test.npz")
    if not np.array_equal(err_c["mmsi"], key_c["mmsi"].to_numpy()):
        raise SystemExit("causal errors do not match the causal test.npz")

    key_nc["i_nc"] = np.arange(len(key_nc))
    key_c["i_c"] = np.arange(len(key_c))
    pairs = key_nc.merge(key_c, on=["mmsi", "t0"], how="inner")
    i_nc = pairs["i_nc"].to_numpy()
    i_c = pairs["i_c"].to_numpy()
    clusters = pairs["mmsi"].to_numpy()

    rows: list[dict] = []
    rank_rows: list[dict] = []
    for col, h in enumerate(HORIZONS):
        means_nc, means_c = {}, {}
        for model in MODELS:
            a = err_nc[model][i_nc, col]
            b = err_c[model][i_c, col]
            means_nc[model] = a.mean()
            means_c[model] = b.mean()
            est_mean, lo_mean, hi_mean = cluster_bootstrap_ci(b - a, clusters, args.n_boot, seed=h)
            med_est, med_lo, med_hi = paired_median_diff_ci(a, b, clusters, args.n_boot, seed=h)
            rows.append(
                {
                    "model": model,
                    "horizon_min": h,
                    "n_windows": len(i_nc),
                    "n_vessels": int(np.unique(clusters).size),
                    "mean_noncausal_m": a.mean(),
                    "mean_causal_m": b.mean(),
                    "mean_diff_m": est_mean,
                    "mean_diff_lo": lo_mean,
                    "mean_diff_hi": hi_mean,
                    "median_noncausal_m": float(np.median(a)),
                    "median_causal_m": float(np.median(b)),
                    "median_diff_m": med_est,
                    "median_diff_lo": med_lo,
                    "median_diff_hi": med_hi,
                }
            )
        order_nc = sorted(MODELS, key=lambda m: means_nc[m])
        order_c = sorted(MODELS, key=lambda m: means_c[m])
        tau = kendalltau([order_nc.index(m) for m in MODELS], [order_c.index(m) for m in MODELS])
        for model in MODELS:
            rank_rows.append(
                {
                    "model": model,
                    "horizon_min": h,
                    "rank_noncausal": order_nc.index(model) + 1,
                    "rank_causal": order_c.index(model) + 1,
                    "kendall_tau_orders": float(tau.statistic),
                }
            )

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "shift_summary.csv", index=False, float_format="%.4f")
    pd.DataFrame(rank_rows).to_csv(out / "ranking.csv", index=False, float_format="%.4f")

    sha, dirty = git_commit(exclude=[out.resolve()])
    meta = {
        "noncausal_dir": str(args.noncausal_dir),
        "causal_dir": str(args.causal_dir),
        "noncausal_errors": str(args.noncausal_errors),
        "causal_errors": str(args.causal_errors),
        "pairing": "(mmsi, t0)",
        "matched_windows": int(len(i_nc)),
        "unmatched_noncausal": int(len(key_nc) - len(i_nc)),
        "unmatched_causal": int(len(key_c) - len(i_c)),
        "n_boot": args.n_boot,
        "git_commit": sha,
        "git_dirty": dirty,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
