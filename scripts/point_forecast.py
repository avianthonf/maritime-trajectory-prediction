"""Choose a point forecast and a past-only gate for the GRU+MDN ensemble on the calib split (VES-6).

Candidates are the four point forecasts of the pooled ensemble mixture (mean, top_mode,
hd_mode, geo_median; see aistraj.eval.point), each combined with one gate setting from a
pre-declared grid. The gates are a past speed gate, a past course-and-speed gate and a learned
gate (logistic regression for P(future straight), fitted on train, threshold tuned on calib).
A gate routes a window to constant velocity (CV) when it fires; otherwise the point forecast
is used.

Selection (ADR 0035 rule, reused from aistraj.eval.hybrid.select_threshold): among the
candidates, keep those whose calib mean ADE is at most 1.01 times the current ensemble's calib
mean ADE. Pick the one with the smallest calib median ADE. The test split is not read until
that choice is made. The chosen candidate is then applied once to test.

Usage::

    uv run python scripts/point_forecast.py --data-dir data/processed/773ce47f2150 \\
        --runs runs/v_gru_mdn_s0 runs/v_gru_mdn_s1 runs/v_gru_mdn_s2 \\
        --out reports/results/point_forecast --threads 4

Only the summary CSVs and meta.json are written. No predictions, npz files or checkpoints.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aistraj.eval.bootstrap import paired_difference_ci, paired_median_difference_ci
from aistraj.eval.hybrid import past_course_change_deg
from aistraj.eval.metrics import HORIZON_STEPS, displacement_errors, manoeuvre_labels
from aistraj.eval.point import (
    GEO_MAX_ITER,
    GEO_TOL_M,
    MODE_MAX_ITER,
    MODE_TOL_M,
    N_SAMPLES,
    POINT_VARIANTS,
    LogisticGate,
    geo_median_point,
    hd_mode_point,
    mean_point,
    past_features,
    past_speed_change,
    pool_members,
    route_to_cv,
    sample_pooled,
    select_candidate,
    top_mode_point,
)
from aistraj.eval.run import (
    DirtyTreeError,
    _run_history_min,
    data_hash,
    load_split,
    require_clean_tree,
    subsample,
)
from aistraj.train.data import WindowDataset
from aistraj.train.loop import load_model
from aistraj.train.predict import iter_mixtures

REPO_ROOT = Path(__file__).resolve().parents[1]
HORIZONS = {10: HORIZON_STEPS[10], 20: HORIZON_STEPS[20], 30: HORIZON_STEPS[30]}
N_BOOT = 1000
SEED = 0  # bootstrap seed, member sampling seed and train subsample seed
TOL = 0.01  # mean ADE may exceed the ensemble's by at most 1 %
HISTORY_K = 10  # course-change lag of the course gate, as in ADR 0035
BATCH = 1024  # windows per forward pass and per geometric-median chunk

# Pre-declared gate grids. Each gate fires when its condition holds: a window is routed to CV.
SPEED_GRID = (0.05, 0.10, 0.20, 0.30)  # relative SOG change over 10 steps, at most this
COURSE_GRID = (5.0, 10.0, 20.0)  # past course change in degrees, at most this ...
COMBINED_SPEED_GRID = (0.10, 0.20)  # ... and the relative SOG change at most this
TAU_GRID = (0.5, 0.6, 0.7, 0.8, 0.9)  # learned gate: P(future straight) at least this
TRAIN_GATE_MAX_WINDOWS = 150_000  # subsample of train for the learned gate, fixed seed


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def resolve_data_dir(path: Path) -> Path:
    """The directory with calib.npz and test.npz, either given or its ``main`` subfolder."""
    if (path / "calib.npz").exists():
        return path
    if (path / "main" / "calib.npz").exists():
        return path / "main"
    raise FileNotFoundError(f"no calib.npz in {path} or {path / 'main'}")


def ade_and_horizons(err: np.ndarray) -> dict[str, np.ndarray]:
    """Per-window ADE and the errors at 10, 20 and 30 minutes, each shape (N,)."""
    out = {"ade": err.mean(axis=1)}
    for h, step in HORIZONS.items():
        out[h] = err[:, step]
    return out


def member_points(split: dict, runs: list[str], threads: int) -> dict:
    """Pooled-ensemble point forecasts for every window of ``split``, all four variants.

    Each member is streamed batch by batch, so the per-member mixture parameters are never held
    for the whole split. The geometric median uses N_SAMPLES draws per window and minute from
    the pooled mixture, with a generator seeded by the batch start, so it is repeatable.
    """
    torch.set_num_threads(threads)
    n, horizon = np.asarray(split["Y"]).shape[:2]
    models, datasets = [], []
    for run in runs:
        path = _resolve(run)
        model = load_model(path, which="best", device="auto")
        if getattr(model, "head_kind", "gaussian") != "mdn":
            raise ValueError(f"{run} is not a mixture-head model")
        models.append(model)
        datasets.append(WindowDataset(dict(split), history_min=_run_history_min(path)))

    out = {v: np.zeros((n, horizon, 2)) for v in POINT_VARIANTS}
    hd_iters: list[int] = []
    geo_iters: list[int] = []
    streams = [iter_mixtures(m, d, batch_size=BATCH) for m, d in zip(models, datasets, strict=True)]
    for batch in zip(*streams, strict=True):
        rows = batch[0][0]
        pooled = pool_members([mix for _, mix in batch])
        out["mean"][rows] = mean_point(pooled)
        out["top_mode"][rows] = top_mode_point(pooled)
        mode, it, hd_open = hd_mode_point(pooled)
        out["hd_mode"][rows] = mode
        hd_iters.append((it, hd_open))
        rng = np.random.default_rng((SEED, rows.start))
        samples = sample_pooled(pooled, N_SAMPLES, rng)
        geo, it, geo_open = geo_median_point(samples.astype(np.float32))
        out["geo_median"][rows] = geo
        geo_iters.append((it, geo_open))
    out["_hd_iters"] = np.asarray(hd_iters)
    out["_geo_iters"] = np.asarray(geo_iters)
    return out


def gate_features(split: dict) -> dict[str, np.ndarray]:
    """Past-only gate inputs for every window: speed change, course change, learned features."""
    x_seq = np.asarray(split["X_seq"], dtype=np.float64)
    sog = x_seq[:, :, 2] * 10.0  # knots, oldest first, anchor last
    hist_lat, hist_lon = split["hist_lat"], split["hist_lon"]
    return {
        "speed": past_speed_change(sog),
        "course": past_course_change_deg(hist_lat, hist_lon, k=HISTORY_K),
        "learned": past_features(split["X_seq"], split["X_static"], hist_lat, hist_lon),
    }


def gate_mask(gate: tuple[str, float | tuple[float, float]], feats: dict, prob: np.ndarray):
    """Routing mask for one gate setting: True where the window is sent to CV."""
    kind, setting = gate
    if kind == "none":
        return np.zeros(len(feats["speed"]), dtype=bool)
    if kind == "speed":
        return feats["speed"] <= setting
    if kind == "course_speed":
        c, s = setting
        return (feats["course"] <= c) & (feats["speed"] <= s)
    if kind == "learned":
        return prob >= setting
    raise ValueError(f"unknown gate {kind!r}")


def gate_specs() -> list[tuple[str, str, float | tuple[float, float]]]:
    """All gate settings as (kind, label, setting), with ``none`` first."""
    specs: list[tuple[str, str, float | tuple[float, float]]] = [("none", "none", 0.0)]
    specs += [("speed", f"speed<={t:g}", t) for t in SPEED_GRID]
    specs += [
        ("course_speed", f"course<={c:g}_and_speed<={s:g}", (c, s))
        for c in COURSE_GRID
        for s in COMBINED_SPEED_GRID
    ]
    specs += [("learned", f"p_straight>={t:g}", t) for t in TAU_GRID]
    return specs


def fit_learned_gate(train_path: Path, threads: int) -> tuple[LogisticGate, dict]:
    """Fit the learned gate on a fixed-seed subsample of train. The label is future-based."""
    train = load_split(train_path)
    train = subsample(train, TRAIN_GATE_MAX_WINDOWS, SEED)
    x = past_features(train["X_seq"], train["X_static"], train["hist_lat"], train["hist_lon"])
    y = (manoeuvre_labels(np.asarray(train["Y"], dtype=np.float64)) == "straight").astype(float)
    gate = LogisticGate().fit(x, y)
    acc = float(((gate.predict_proba(x) >= 0.5) == (y > 0.5)).mean())
    info = {
        "n_train_windows": int(len(y)),
        "share_straight_train": float(y.mean()),
        "train_accuracy": acc,
        "newton_iterations": int(gate.n_iter),
        "features": "course lags 2,5,10,20,29 (over 90 deg); SOG mean, std, last; "
        "relative SOG change over 10 steps; static features (group one-hot, length, width)",
    }
    return gate, info


def describe(x: np.ndarray) -> tuple[float, float, float]:
    return float(np.mean(x)), float(np.median(x)), float(np.percentile(x, 90))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--runs", nargs=3, required=True, help="the three seed run directories")
    parser.add_argument("--out", default="reports/results/point_forecast")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--calib-max-windows",
        type=int,
        default=None,
        help="grid only: a fixed-seed subsample of calib. The test split is always full.",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="smoke runs only: subsample calib and test. Recorded in meta.json.",
    )
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="write meta.json even if the git tree has uncommitted changes (git_dirty: true)",
    )
    args = parser.parse_args(argv)

    try:
        start_sha, _ = require_clean_tree(args.allow_dirty, watch_dir=_resolve(args.out))
    except DirtyTreeError as exc:
        raise SystemExit(str(exc)) from None

    torch.set_num_threads(args.threads)
    t_start = time.perf_counter()
    data_dir = resolve_data_dir(_resolve(args.data_dir))
    runs = [str(_resolve(r)) for r in args.runs]
    out = _resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    gate, gate_info = fit_learned_gate(data_dir / "train.npz", args.threads)
    timings["learned_gate_fit_s"] = round(time.perf_counter() - t0, 1)

    calib_full = load_split(data_dir / "calib.npz")
    test_full = load_split(data_dir / "test.npz")
    calib = calib_full
    if args.calib_max_windows:
        calib = subsample(calib_full, args.calib_max_windows, SEED)
    if args.max_windows:
        calib = subsample(calib, args.max_windows, SEED)
        test_full = subsample(test_full, args.max_windows, SEED)

    # ------------------------------------------------------------------ calib: grid and choice
    t0 = time.perf_counter()
    cv_cal = np.asarray(calib["Y_cv"], dtype=np.float64)
    pts_cal = member_points(calib, runs, args.threads)
    feats_cal = gate_features(calib)
    prob_cal = gate.predict_proba(feats_cal["learned"])
    timings["calib_points_s"] = round(time.perf_counter() - t0, 1)

    specs = gate_specs()
    rows: list[dict] = []
    settings: list[float | tuple[float, float]] = []  # numeric gate setting per row, same order
    cv_err = displacement_errors(cv_cal, calib)
    for variant in POINT_VARIANTS:
        for kind, label, setting in specs:
            mask = gate_mask((kind, setting), feats_cal, prob_cal)
            mu = route_to_cv(mask, cv_cal, pts_cal[variant])
            err = displacement_errors(mu, calib)
            parts = ade_and_horizons(err)
            settings.append(setting)
            row = {
                "candidate": f"{variant} | {label}",
                "point_variant": variant,
                "gate_family": kind,
                "gate_setting": label,
                "share_routed_cv": float(mask.mean()),
                "mean_ade_m": float(parts["ade"].mean()),
                "median_ade_m": float(np.median(parts["ade"])),
            }
            for h in HORIZONS:
                row[f"mean_{h}min_m"] = float(parts[h].mean())
                row[f"median_{h}min_m"] = float(np.median(parts[h]))
            rows.append(row)
    ens_row = next(r for r in rows if r["point_variant"] == "mean" and r["gate_family"] == "none")
    ens_mean = ens_row["mean_ade_m"]
    cv_ade = ade_and_horizons(cv_err)["ade"]
    chosen_idx = select_candidate(
        [{"mean_ade": r["mean_ade_m"], "median_ade": r["median_ade_m"]} for r in rows],
        ens_mean,
        tol=TOL,
    )
    if chosen_idx is None:
        raise SystemExit("no candidate meets the mean-ADE constraint on calib")
    for i, r in enumerate(rows):
        r["feasible"] = bool(r["mean_ade_m"] <= (1.0 + TOL) * ens_mean)
        r["selected"] = i == chosen_idx
    grid = pd.DataFrame(rows)
    grid["mean_ade_limit_m"] = (1.0 + TOL) * ens_mean
    grid.to_csv(out / "grid_calib.csv", index=False)
    chosen = rows[chosen_idx]
    chosen_setting = settings[chosen_idx]
    print(json.dumps({"chosen": chosen["candidate"], "calib_mean_ade": chosen["mean_ade_m"]}))

    # ----------------------------------------------------------- test: applied once, after choice
    t0 = time.perf_counter()
    cv_te = np.asarray(test_full["Y_cv"], dtype=np.float64)
    pts_te = member_points(test_full, runs, args.threads)
    feats_te = gate_features(test_full)
    prob_te = gate.predict_proba(feats_te["learned"])
    timings["test_points_s"] = round(time.perf_counter() - t0, 1)

    chosen_variant = chosen["point_variant"]
    chosen_mask = gate_mask((chosen["gate_family"], chosen_setting), feats_te, prob_te)
    mu_by_model: dict[str, np.ndarray] = {
        "chosen": route_to_cv(chosen_mask, cv_te, pts_te[chosen_variant]),
        "ensemble": pts_te["mean"],
        "cv": cv_te,
    }
    for v in POINT_VARIANTS:
        mu_by_model[f"point_{v}_no_gate"] = pts_te[v]
    mmsi = np.asarray(test_full["mmsi"])
    n_vessels = int(len(np.unique(mmsi)))

    series = {}
    err_test = {}
    for name, mu in mu_by_model.items():
        err_test[name] = displacement_errors(mu, test_full)
        series[name] = ade_and_horizons(err_test[name])

    summary_rows = []
    roles = {
        "chosen": "chosen",
        "ensemble": "ensemble_reference",
        "cv": "cv_reference",
    }
    for name in mu_by_model:
        if name.startswith("point_"):
            variant = name[len("point_") : -len("_no_gate")]
            role = (
                "chosen"
                if (chosen_variant == variant and chosen["gate_family"] == "none")
                else "descriptive_not_selected"
            )
            share = 0.0
        else:
            role = roles[name]
            share = (
                float(chosen_mask.mean()) if name == "chosen" else (1.0 if name == "cv" else 0.0)
            )
        for h in (10, 20, 30, "ade"):
            mean, med, p90 = describe(series[name][h])
            summary_rows.append(
                {
                    "model": name,
                    "role": role,
                    "horizon_min": h,
                    "n_windows": len(mmsi),
                    "n_vessels": n_vessels,
                    "mean_m": mean,
                    "median_m": med,
                    "p90_m": p90,
                    "share_routed_cv": share,
                }
            )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "summary_test.csv", index=False)

    paired_rows = []
    for ref in ("cv", "ensemble"):
        for h in (10, 20, 30, "ade"):
            a, b = series["chosen"][h], series[ref][h]
            for stat, fn in (
                ("mean", paired_difference_ci),
                ("median", paired_median_difference_ci),
            ):
                est, lo, hi = fn(a, b, mmsi, n_boot=args.n_boot, seed=SEED)
                paired_rows.append(
                    {
                        "comparison": f"chosen_minus_{ref}",
                        "horizon_min": h,
                        "stat": stat,
                        "estimate_m": est,
                        "ci95_lo_m": lo,
                        "ci95_hi_m": hi,
                        "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
                        "n_boot": args.n_boot,
                        "n_windows": len(mmsi),
                        "n_vessels": n_vessels,
                    }
                )
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(out / "paired_test.csv", index=False)

    labels = manoeuvre_labels(np.asarray(test_full["Y"], dtype=np.float64))
    man_rows = []
    for lab in ("straight", "manoeuvring"):
        sel = labels == lab
        if not sel.any():
            continue
        nv = int(len(np.unique(mmsi[sel])))
        base = {"manoeuvre_future_label": lab, "n_windows": int(sel.sum()), "n_vessels": nv}
        for name in ("chosen", "ensemble", "cv"):
            for h in (10, 20, 30):
                x = series[name][h][sel]
                for stat, val in (
                    ("mean", float(x.mean())),
                    ("median", float(np.median(x))),
                    ("p90", float(np.percentile(x, 90))),
                ):
                    man_rows.append(
                        {
                            **base,
                            "horizon_min": h,
                            "comparison": name,
                            "stat": stat,
                            "estimate_m": val,
                            "ci95_lo_m": np.nan,
                            "ci95_hi_m": np.nan,
                        }
                    )
        for ref in ("cv", "ensemble"):
            for h in (10, 20, 30):
                est, lo, hi = paired_median_difference_ci(
                    series["chosen"][h][sel],
                    series[ref][h][sel],
                    mmsi[sel],
                    n_boot=args.n_boot,
                    seed=SEED,
                )
                man_rows.append(
                    {
                        **base,
                        "horizon_min": h,
                        "comparison": f"chosen_minus_{ref}",
                        "stat": "paired_median_difference",
                        "estimate_m": est,
                        "ci95_lo_m": lo,
                        "ci95_hi_m": hi,
                    }
                )
    pd.DataFrame(man_rows).to_csv(out / "by_manoeuvre_test.csv", index=False)

    # ------------------------------------------------------------------------ sanity checks
    mean_variant_medians = {
        h: float(np.median(series["point_mean_no_gate"][h])) for h in (10, 20, 30)
    }
    brief_medians = {10: 104.7, 20: 342.1, 30: 707.4}
    reproduce = {
        h: {
            "mean_variant_median_m": mean_variant_medians[h],
            "brief_median_m": brief_medians[h],
            "abs_diff_m": abs(mean_variant_medians[h] - brief_medians[h]),
        }
        for h in (10, 20, 30)
    }
    med_ens = {h: float(np.median(series["ensemble"][h])) for h in (10, 20, 30)}
    med_cv = {h: float(np.median(series["cv"][h])) for h in (10, 20, 30)}
    means = {
        name: {h: float(series[name][h].mean()) for h in (10, 20, 30)}
        for name in ("chosen", "ensemble", "cv")
    }
    hybrid_meta = REPO_ROOT / "reports/results/hybrid/meta.json"
    prior_ens_calib = None
    if hybrid_meta.exists() and not args.max_windows and not args.calib_max_windows:
        prior_ens_calib = json.loads(hybrid_meta.read_text())["selection"][
            "ensemble_calib_mean_ade_m"
        ]
    sanity = {
        "calib_ensemble_mean_ade_matches_adr0035_run_m": None
        if prior_ens_calib is None
        else bool(abs(prior_ens_calib - ens_mean) < 1e-3),
        "mean_variant_reproduces_brief_medians_within_0.5m": bool(
            all(v["abs_diff_m"] <= 0.5 for v in reproduce.values())
        ),
        "mean_variant_vs_brief": reproduce,
        "error_grows_with_horizon_chosen": bool(
            np.median(series["chosen"][10])
            < np.median(series["chosen"][20])
            < np.median(series["chosen"][30])
        ),
        "error_grows_with_horizon_ensemble": bool(med_ens[10] < med_ens[20] < med_ens[30]),
        "median_ensemble_m": med_ens,
        "median_cv_m": med_cv,
        "mean_chosen_m": means["chosen"],
        "mean_ensemble_m": means["ensemble"],
        "mean_cv_m": means["cv"],
        "calib_ensemble_mean_ade_m": ens_mean,
        "calib_cv_mean_ade_m": float(cv_ade.mean()),
    }
    if sanity["calib_ensemble_mean_ade_matches_adr0035_run_m"] is False:
        raise SystemExit("the calib ensemble mean ADE does not match the ADR 0035 run; stop")
    full_run = not args.max_windows
    if full_run and not sanity["mean_variant_reproduces_brief_medians_within_0.5m"]:
        raise SystemExit("the mean variant does not reproduce the existing ensemble test medians")

    # ---------------------------------------------------------------------------- meta
    # Only the files this run writes are excluded from the dirty check. HEAD must still be the
    # commit the run started from.
    own_outputs = [
        out / name
        for name in (
            "grid_calib.csv",
            "summary_test.csv",
            "paired_test.csv",
            "by_manoeuvre_test.csv",
            "meta.json",
        )
    ]
    try:
        commit, dirty = require_clean_tree(
            args.allow_dirty, exclude=own_outputs, expected_sha=start_sha
        )
    except DirtyTreeError as exc:
        raise SystemExit(str(exc)) from None
    hd_it = pts_cal["_hd_iters"]
    geo_it = pts_cal["_geo_iters"]
    meta = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "data_dir": str(data_dir),
        "data_hash": data_hash(data_dir),
        "runs": runs,
        "seeds": {
            "bootstrap": SEED,
            "geometric_median_sampling": SEED,
            "learned_gate_train_subsample": SEED,
        },
        "n_boot": args.n_boot,
        "n_samples_geo_median": N_SAMPLES,
        "tol": TOL,
        "calib": {
            "windows_full": int(len(calib_full["Y"])),
            "windows_used_for_grid": int(len(calib["Y"])),
            "subsampled_for_grid": bool(args.calib_max_windows) or bool(args.max_windows),
            "calib_max_windows": args.calib_max_windows,
        },
        "test": {
            "windows_full": int(len(test_full["Y"])),
            "vessels": n_vessels,
            "subsampled": bool(args.max_windows),
        },
        "smoke_max_windows": args.max_windows,
        "candidates": len(rows),
        "grids": {
            "speed_relative_sog_change": list(SPEED_GRID),
            "course_deg_and_speed": [
                list(c) for c in [(c, s) for c in COURSE_GRID for s in COMBINED_SPEED_GRID]
            ],
            "learned_p_straight": list(TAU_GRID),
        },
        "selection": {
            "rule": "min calib median ADE among candidates with calib mean ADE <= (1 + tol) * "
            "ensemble calib mean ADE (ADR 0035 rule, aistraj.eval.point.select_candidate)",
            "selected_candidate": chosen["candidate"],
            "point_variant": chosen["point_variant"],
            "gate": chosen["gate_setting"],
            "gate_threshold": None
            if chosen_setting == 0.0 and chosen["gate_family"] == "none"
            else chosen_setting,
            "calib_mean_ade_m": chosen["mean_ade_m"],
            "calib_median_ade_m": chosen["median_ade_m"],
            "ensemble_calib_mean_ade_m": ens_mean,
        },
        "learned_gate": gate_info,
        "solver_iterations": {
            "hd_mode_mean_iterations": float(hd_it[:, 0].mean()),
            "hd_mode_max_iterations": int(hd_it[:, 0].max()),
            "hd_mode_cap": MODE_MAX_ITER,
            "hd_mode_tol_m": MODE_TOL_M,
            "hd_mode_unconverged_share_max_batch": float(hd_it[:, 1].max()),
            "geo_median_mean_iterations": float(geo_it[:, 0].mean()),
            "geo_median_max_iterations": int(geo_it[:, 0].max()),
            "geo_median_cap": GEO_MAX_ITER,
            "geo_median_tol_m": GEO_TOL_M,
            "geo_median_unconverged_share_max_batch": float(geo_it[:, 1].max()),
            "note": "unconverged share = windows whose last step still moved by at least tol; "
            "max over batches of the calib pass",
        },
        "metric": "ADE = mean over the 30 steps of the haversine error; horizon = step 9/19/29",
        "sanity": sanity,
        "threads": args.threads,
        "timings_s": timings,
        "wall_seconds": round(time.perf_counter() - t_start, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")
    print(json.dumps({"selected": chosen["candidate"], "out": str(out)}, indent=2))


if __name__ == "__main__":
    main()
