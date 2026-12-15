"""Diagnose the infinite adaptive (ACI) thresholds of an evaluation config.

Usage::

    uv run python scripts/aci_diagnostics.py --config configs/eval_vessel_v5.yaml

No prediction cache exists for the evaluation, so this script calls ``predict_model`` from
``aistraj.eval.run`` for every model in the config, on the same calib and test splits and
with the same Kalman parameters as ``scripts/evaluate.py``. It then runs the adaptive stream
at level 0.9 (the update of each level is independent of the others) and reports, per model
and horizon:

- how many test windows have an infinite threshold (``n_inf``, ``inf_share``), and how many
  have a minus-infinite one (``n_neg_inf``, an empty region);
- the infinite windows in stream order: runs of consecutive windows (episodes), their
  median and maximum length, and the quantiles of their position in the stream;
- the share of infinite windows in the first 1 % of the stream (warm-up);
- the miss rate in the 200 stream windows before each episode, pooled over the distinct
  windows (the union of the lookbacks, so a window that lies in two lookbacks counts once),
  against the overall miss rate;
- coverage with every infinite threshold capped at the largest calibration score. This is a
  static recomputation: each capped window is counted as a hit if its score is at most the cap.
  The alpha update is not rerun, so the later thresholds are not changed by the cap.

The stream order is the one ``AdaptiveConformal.run`` uses: windows sorted by anchor time.
Raw predictions stay in memory. The output is ``reports/results/aci_diagnostics.csv``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from aistraj.eval.conformal import AdaptiveConformal, scores_euclidean, scores_mahalanobis
from aistraj.eval.metrics import HORIZON_STEPS
from aistraj.eval.run import (
    _resolve,
    ensure_kalman_params,
    load_split,
    predict_model,
    resolve_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path("configs/eval_vessel_v5.yaml")
DEFAULT_OUT = Path("reports/results/aci_diagnostics.csv")
LEVEL = 0.9
PRE_WINDOWS = 200
WARMUP_FRACTION = 0.01

# Column meanings: pre_episode_windows counts distinct stream windows in the 200-window
# lookbacks; capped_cov is a static recomputation with infinite thresholds set to cap_score
# (the alpha update is not rerun).
COLUMNS = [
    "model",
    "horizon",
    "level",
    "n_windows",
    "n_inf",
    "inf_share",
    "n_neg_inf",
    "n_episodes",
    "episode_len_median",
    "episode_len_max",
    "inf_pos_q10",
    "inf_pos_median",
    "inf_pos_q90",
    "warmup_share",
    "pre_episode_windows",
    "pre_episode_miss_rate",
    "overall_miss_rate",
    "conformal_cov",
    "capped_cov",
    "cap_score",
]


def _scores(pred, Y, score: str) -> np.ndarray:
    """The same score ``AdaptiveConformal`` uses for its calibration and test windows."""
    if score == "euclidean":
        return scores_euclidean(pred.mu, Y)
    return scores_mahalanobis(pred.mu, pred.cov, Y)


def episodes(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) index pairs, end exclusive, of the maximal runs of True in a 1-D mask."""
    padded = np.concatenate([[0], mask.astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def diagnose_step(
    thr: np.ndarray,
    hit: np.ndarray,
    values: np.ndarray,
    cap: float,
    t_order: np.ndarray,
) -> dict[str, Any]:
    """Diagnostics of one model, horizon and level. All arrays are in array order except
    ``t_order``, which sorts them into stream order.

    ``capped_cov`` is a static recomputation: infinite thresholds are replaced by ``cap`` and the
    hits are recomputed. It is not a rerun of the alpha update.
    """
    n = thr.shape[0]
    pos_inf = np.isposinf(thr)
    hit_s = hit[t_order]
    mask_s = pos_inf[t_order]
    eps = episodes(mask_s)
    lengths = np.array([e - s for s, e in eps], dtype=np.float64)
    inf_pos = np.flatnonzero(mask_s) / n
    # Union of the lookbacks: a stream position counts once even when two episodes share it.
    in_pre = np.zeros(n, dtype=bool)
    for s, _ in eps:
        in_pre[max(0, s - PRE_WINDOWS) : s] = True
    pre_windows = int(in_pre.sum())
    pre_misses = int((~hit_s[in_pre]).sum())
    capped_thr = np.where(pos_inf, cap, thr)
    capped_hit = values <= capped_thr
    nan = float("nan")
    q = (lambda p: float(np.quantile(inf_pos, p))) if inf_pos.size else (lambda p: nan)
    return {
        "n_windows": n,
        "n_inf": int(pos_inf.sum()),
        "inf_share": float(pos_inf.mean()),
        "n_neg_inf": int(np.isneginf(thr).sum()),
        "n_episodes": len(eps),
        "episode_len_median": float(np.median(lengths)) if eps else nan,
        "episode_len_max": float(lengths.max()) if eps else nan,
        "inf_pos_q10": q(0.1),
        "inf_pos_median": q(0.5),
        "inf_pos_q90": q(0.9),
        "warmup_share": float((inf_pos < WARMUP_FRACTION).mean()) if inf_pos.size else nan,
        "pre_episode_windows": pre_windows,
        "pre_episode_miss_rate": pre_misses / pre_windows if pre_windows else nan,
        "overall_miss_rate": float(1.0 - hit.mean()),
        "conformal_cov": float(hit.mean()),
        "capped_cov": float(capped_hit.mean()),
        "cap_score": float(cap),
    }


def run_diagnostics(cfg: dict[str, Any]) -> pd.DataFrame:
    torch.set_num_threads(int(cfg["threads"]))
    data_dir = _resolve(cfg["data_dir"])
    calib = load_split(data_dir / "calib.npz")
    test = load_split(data_dir / "test.npz")
    kalman = None
    if any(m.get("baseline") == "kalman" for m in cfg["models"]):
        kalman = ensure_kalman_params(
            _resolve(cfg["kalman_params"]),
            data_dir / "train.npz",
            int(cfg["kalman_max_windows"]),
            int(cfg["kalman_seed"]),
        )
    t_order = np.argsort(np.asarray(test["t0"], dtype=np.int64), kind="stable")
    rows: list[dict[str, Any]] = []
    for entry in cfg["models"]:
        t0 = time.perf_counter()
        pred_cal, _ = predict_model(entry, calib, kalman=kalman)
        pred_test, _ = predict_model(entry, test, kalman=kalman)
        aci = AdaptiveConformal(levels=(LEVEL,), gamma=float(cfg["aci_gamma"])).fit(
            pred_cal.mu, pred_cal.cov, calib["Y"]
        )
        stream = aci.run(pred_test.mu, pred_test.cov, test["Y"], times=test["t0"])
        thr = stream.thresholds[LEVEL]
        hit = stream.hits(None, None, test["Y"])[LEVEL]
        values = _scores(pred_test, test["Y"], aci.score)
        cal_scores = _scores(pred_cal, calib["Y"], aci.score)
        cap_all = cal_scores.max(axis=0)
        for horizon, step in HORIZON_STEPS.items():
            row = diagnose_step(
                thr[:, step],
                hit[:, step],
                values[:, step],
                float(cap_all[step]),
                t_order,
            )
            rows.append({"model": entry["name"], "horizon": horizon, "level": LEVEL, **row})
        print(f"{entry['name']}: {time.perf_counter() - t0:.1f} s", flush=True)
    return pd.DataFrame(rows, columns=COLUMNS)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    config_path = args.config if args.config.is_absolute() else REPO_ROOT / args.config
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    cfg = resolve_config(raw)
    t0 = time.perf_counter()
    df = run_diagnostics(cfg)
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"wrote {out} in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
