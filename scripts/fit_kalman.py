"""Fit the Kalman filter noise terms (q, r) on training windows and save them as JSON.

Only the training split may be passed here. Validation and test windows must never
influence q or r (ADR 0009). The grid is log-spaced: q (process noise, m^2/s^3) over
1e-4..1e0 and r (measurement noise, m^2) over 1e-2..1e4, the grid of the reported fit.

Usage::

    uv run python scripts/fit_kalman.py --train <train.npz> --out <kalman.json> \\
        [--max-windows 20000 --seed 0]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from aistraj.data.windows import load_windows_npz
from aistraj.models.baselines import KalmanCV

Q_GRID = np.logspace(-4, 0, 8)
R_GRID = np.logspace(-2, 4, 9)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=Path, required=True, help="training windows .npz")
    parser.add_argument("--out", type=Path, required=True, help="output JSON path")
    parser.add_argument("--max-windows", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    arrays = load_windows_npz(str(args.train))
    X_seq, Y = arrays["X_seq"], arrays["Y"]
    n_total = int(X_seq.shape[0])
    if n_total == 0:
        raise SystemExit(f"no windows in {args.train}")
    if n_total > args.max_windows:
        rng = np.random.default_rng(args.seed)
        idx = np.sort(rng.choice(n_total, size=args.max_windows, replace=False))
        X_seq, Y = X_seq[idx], Y[idx]

    t_fit = time.perf_counter()
    model = KalmanCV().fit(X_seq, Y, Q_GRID, R_GRID)
    fit_seconds = time.perf_counter() - t_fit

    result = {
        **model.to_dict(),
        "nll": model.nll_,
        "n_windows_used": int(X_seq.shape[0]),
        "n_windows_total": n_total,
        "seed": args.seed,
        "q_grid": Q_GRID.tolist(),
        "r_grid": R_GRID.tolist(),
        "fit_seconds": round(fit_seconds, 3),
        "total_seconds": round(time.perf_counter() - t_start, 3),
        "train_path": str(args.train),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("q", "r", "nll", "fit_seconds")}, indent=2))


if __name__ == "__main__":
    main()
