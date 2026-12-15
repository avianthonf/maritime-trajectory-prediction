"""VES-7: past-only conditional coverage of the 90 % ensemble region, selected on calibration only.

Round 1 candidates (Gaussian regions, fitted on calibration only):

* M0: the global split conformal region (the reference, ADR 0012);
* M1: Mondrian bins at the calibration tertiles of the past course change (ADR 0035 feature);
* M2: Mondrian bins at fixed edges 5, 20 deg (3 bins) and 2, 10, 30 deg (4 bins);
* M3: the global region on a covariance inflated by (s t)^2 I, s in m/min;
* M4: M3 at the s chosen for M3, with the M1 tertile bins on top.

Round 2 candidates (added after round 1's test result, see the meta file):

* M5: pooled mixture-density highest-density region over the three seeds (equal weights, 9
  components), score -log p(Y), with its Monte Carlo area. M5M1 adds the M1 past-turn bins;
* M6: locally weighted conformal. A HistGradientBoostingRegressor predicts log(Mahalanobis) from
  past-only features and the model outputs; the normalised score d / exp(pred) gets one threshold
  per step. M6b adds Mondrian bins at the tertiles of the predicted difficulty.

Selection (written and committed before the first test read, unchanged): calibration is split
into two vessel halves (seed 0). Each candidate is fitted on one half and scored on the other,
then the two results are averaged. The
criterion is the worst |coverage - 0.9| over {manoeuvring, straight} x {+10, +20, +30}. Ties
within 0.5 points go to the smaller median 0.9 area at +30 min. A candidate must keep the overall
0.9 coverage within 2 points at every horizon. The selected candidate is refitted on the full
calibration set and evaluated once on test. For M6, the regressor and the thresholds use
disjoint vessel halves of the fitting data (the held-out half is never used for either).

Usage::

    uv run python scripts/conditional_coverage.py --data-dir data/processed/773ce47f2150/main \\
        --out-dir reports/results --threads 4

Predictions are cached under ``runs/ves7_cache/`` (git-ignored, keyed by split and an input hash),
so the run can resume. No predictions are written to ``reports/``. Only the three summary files
are written. The run refuses a dirty git tree, so the meta file always names a commit;
``--allow-dirty`` overrides that and records ``git_dirty: true``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import stats

from aistraj.eval.bootstrap import cluster_bootstrap_ci
from aistraj.eval.conditional import (
    TURN_K,
    ConditionalRegion,
    apply_selection_rule,
    gap_to_nominal,
    past_turn_labels,
    tertile_edges,
    vessel_halves,
)
from aistraj.eval.difficulty import (
    GroupedThresholds,
    auc,
    fit_difficulty,
    group_codes,
    past_course_features,
    step_model_features,
)
from aistraj.eval.hybrid import past_course_change_deg
from aistraj.eval.metrics import (
    HORIZON_STEPS,
    mahalanobis,
    manoeuvre_labels,
    region_area_km2,
)
from aistraj.eval.mixture import mc_area_km2, mixture_logpdf, pool_members, sample_mixture
from aistraj.eval.run import (
    DirtyTreeError,
    _run_history_min,
    data_hash,
    load_split,
    predict_model,
    require_clean_tree,
)
from aistraj.models.baselines import Prediction
from aistraj.train.data import WindowDataset
from aistraj.train.loop import load_model
from aistraj.train.predict import iter_mixtures

REPO_ROOT = Path(__file__).resolve().parents[1]
ENSEMBLE = {
    "name": "ensemble",
    "kind": "ensemble",
    "run_dirs": ["runs/v_gru_mdn_s0", "runs/v_gru_mdn_s1", "runs/v_gru_mdn_s2"],
}
S_GRID = (0.0, 10.0, 20.0, 40.0, 80.0, 160.0)  # m/min, M3 and M4
M2_EDGES = {"M2a_turn_5_20": (5.0, 20.0), "M2b_turn_2_10_30": (2.0, 10.0, 30.0)}
LEVELS = (0.5, 0.9)
NOMINAL = 0.9
GROUPS = ("overall", "manoeuvring", "straight")
GROUP_KIND = "manoeuvre"
HORIZONS = tuple(HORIZON_STEPS)  # (10, 20, 30)
STEPS = tuple(HORIZON_STEPS[h] for h in HORIZONS)  # (9, 19, 29)
MARGINAL_TOL = 0.02  # overall 0.9 coverage within 2 points at every horizon
TIE_TOL = 0.005  # 0.5 points
REFERENCE_TOL = 0.002  # M0 must match the reference test numbers within 0.2 points
N_BOOT = 1000
SEED = 0
N_SAMPLES = 500  # Monte Carlo samples per window for the mixture area (at least 200)
N_AREA_SUB = 20000  # windows per split with a Monte Carlo area (a fixed random subsample)
SUB_SEED = 0
SAMPLE_SEED = 0
SAMPLE_CHUNK = 300
REFERENCE_CSV = "reports/results/coverage_by_group.csv"
ALL = "all"


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _input_key(prefix: str, split_name: str, data_dir: Path) -> str:
    """Hash of a cached quantity's inputs: split, data, runs and checkpoint sizes."""
    parts = [prefix, split_name, data_hash(data_dir), *ENSEMBLE["run_dirs"]]
    parts += [str(os.path.getsize(REPO_ROOT / r / "best.pt")) for r in ENSEMBLE["run_dirs"]]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def ensemble_predictions(
    split_name: str, split: dict[str, np.ndarray], data_dir: Path, cache_dir: Path
) -> Prediction:
    """Ensemble predictions for a split, from the cache when its key matches (resumable)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"ensemble_{split_name}.npz"
    key = _input_key("ensemble", split_name, data_dir)
    if path.exists():
        with np.load(path, allow_pickle=False) as npz:
            if str(npz["key"]) == key:
                return Prediction(mu=npz["mu"], cov=npz["cov"])
    pred, _ = predict_model(ENSEMBLE, split)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, mu=pred.mu, cov=pred.cov, key=np.array(key))
    tmp.replace(path)
    return pred


def mixture_members(
    split_name: str, split: dict[str, np.ndarray], data_dir: Path, cache_dir: Path
) -> list[tuple[np.ndarray, ...]]:
    """Per seed, the mixture parameters at the scored steps: (logits, mu, sigma, rho).

    Only steps 9, 19 and 29 are cached, since only those horizons are scored (memory).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"mdn_{split_name}.npz"
    key = _input_key("mdn", split_name, data_dir)
    if path.exists():
        with np.load(path, allow_pickle=False) as npz:
            if str(npz["key"]) == key:
                return [
                    tuple(npz[f"{name}{j}"] for name in ("logits", "mu", "sigma", "rho"))
                    for j in range(len(ENSEMBLE["run_dirs"]))
                ]
    n = len(split["Y"])
    members: list[tuple[np.ndarray, ...]] = []
    for run in ENSEMBLE["run_dirs"]:
        run_path = REPO_ROOT / run
        model = load_model(run_path, which="best", device="auto")
        dataset = WindowDataset(dict(split), history_min=_run_history_min(run_path))
        k = int(model.mdn_components)
        logits = np.empty((n, len(STEPS), k))
        mu = np.empty((n, len(STEPS), k, 2))
        sigma = np.empty((n, len(STEPS), k, 2))
        rho = np.empty((n, len(STEPS), k))
        for rows, mix in iter_mixtures(model, dataset, batch_size=1024):
            logits[rows] = mix.logits.numpy()[:, list(STEPS)]
            mu[rows] = mix.mu.numpy()[:, list(STEPS)]
            sigma[rows] = mix.sigma.numpy()[:, list(STEPS)]
            rho[rows] = mix.rho.numpy()[:, list(STEPS)]
        members.append((logits, mu, sigma, rho))
    arrays: dict[str, np.ndarray] = {"key": np.array(key)}
    for j, member in enumerate(members):
        for name, arr in zip(("logits", "mu", "sigma", "rho"), member, strict=True):
            arrays[f"{name}{j}"] = arr
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    return members


@dataclass
class Bundle:
    """Everything a candidate needs about one split. Arrays are indexed by window."""

    name: str
    Y: np.ndarray  # (N, 30, 2)
    mu: np.ndarray  # (N, 30, 2), ensemble mean
    cov: np.ndarray  # (N, 30, 2, 2), ensemble covariance
    feat10: np.ndarray  # (N,), past course change at k = 10 (degrees)
    man: np.ndarray  # (N,), manoeuvre label, used for scoring only
    mmsi: np.ndarray  # (N,)
    mahal: np.ndarray  # (N, S), Mahalanobis distance of Y under the ensemble
    logp_obs: np.ndarray  # (N, S), log p_mix(Y) of the pooled mixture
    xdiff: np.ndarray  # (N, S, F), regressor features (column 0: ship-group code)
    sub_pos: np.ndarray  # (N,), position in logp_sub, or -1 outside the area subsample
    logp_sub: np.ndarray  # (n_sub, S, N_SAMPLES), log p_mix at samples y ~ p


def _chunked(n: int, size: int):
    for start in range(0, n, size):
        yield slice(start, min(start + size, n))


def build_bundle(
    name: str,
    split: dict[str, np.ndarray],
    pred: Prediction,
    members: list[tuple[np.ndarray, ...]],
    vocabulary: Sequence[str],
) -> Bundle:
    w, mu_m, cov_m = pool_members(members)  # (N, S, C), (N, S, C, 2), (N, S, C, 2, 2)
    Y = np.asarray(split["Y"], dtype=np.float64)
    n = Y.shape[0]
    mahal = mahalanobis(pred.mu, pred.cov, Y)[:, list(STEPS)]
    hist_lat = np.asarray(split["hist_lat"])
    hist_lon = np.asarray(split["hist_lon"])
    past = past_course_features(
        hist_lat,
        hist_lon,
        split["sog0"],
        np.asarray(split["X_seq"])[:, :, 2] * 10.0,  # X_seq holds SOG / 10 (knots)
    )
    codes = group_codes(split["ship_group"], vocabulary)
    xdiff = np.stack(
        [
            np.column_stack([codes, past, step_model_features(pred.cov[:, s], w[:, t], mu_m[:, t])])
            for t, s in enumerate(STEPS)
        ],
        axis=1,
    )
    logp_obs = np.empty((n, len(STEPS)))
    y_s = Y[:, list(STEPS)]
    for sl in _chunked(n, 5000):
        logp_obs[sl] = mixture_logpdf(w[sl], mu_m[sl], cov_m[sl], y_s[sl][:, :, None, :])[:, :, 0]
    n_sub = min(N_AREA_SUB, n)
    sub_idx = np.sort(np.random.default_rng(SUB_SEED).choice(n, size=n_sub, replace=False))
    sub_pos = np.full(n, -1, dtype=np.int64)
    sub_pos[sub_idx] = np.arange(n_sub)
    logp_sub = np.empty((n_sub, len(STEPS), N_SAMPLES), dtype=np.float32)
    rng = np.random.default_rng(SAMPLE_SEED)
    for start in range(0, n_sub, SAMPLE_CHUNK):
        rows = sub_idx[start : start + SAMPLE_CHUNK]
        y = sample_mixture(w[rows], mu_m[rows], cov_m[rows], N_SAMPLES, rng)
        logp_sub[start : start + len(rows)] = mixture_logpdf(w[rows], mu_m[rows], cov_m[rows], y)
    return Bundle(
        name=name,
        Y=Y,
        mu=np.asarray(pred.mu, dtype=np.float64),
        cov=np.asarray(pred.cov, dtype=np.float64),
        feat10=past_course_change_deg(hist_lat, hist_lon, k=TURN_K),
        man=manoeuvre_labels(Y),
        mmsi=np.asarray(split["mmsi"]),
        mahal=mahal,
        logp_obs=logp_obs,
        xdiff=xdiff,
        sub_pos=sub_pos,
        logp_sub=logp_sub,
    )


def _masks(manoeuvre: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "overall": np.ones(manoeuvre.shape[0], dtype=bool),
        "manoeuvring": manoeuvre == "manoeuvring",
        "straight": manoeuvre == "straight",
    }


# -- candidates ----------------------------------------------------------------------


def candidate_specs() -> dict[str, list[dict[str, Any]]]:
    """Every candidate by family. M4 is added after M3 is selected."""
    return {
        "M0": [{"name": "M0_global", "family": "M0", "kind": "region", "s": 0.0, "edges": None}],
        "M1": [
            {
                "name": "M1_turn_tertiles",
                "family": "M1",
                "kind": "region",
                "s": 0.0,
                "edges": "tertiles",
            }
        ],
        "M2": [
            {"name": name, "family": "M2", "kind": "region", "s": 0.0, "edges": edges}
            for name, edges in M2_EDGES.items()
        ],
        "M3": [
            {
                "name": f"M3_inflate_s{int(s)}",
                "family": "M3",
                "kind": "region",
                "s": s,
                "edges": None,
            }
            for s in S_GRID
        ],
        "M5": [
            {"name": "M5_mdn_global", "family": "M5", "kind": "mdn", "bins": None},
            {
                "name": "M5M1_mdn_turn_tertiles",
                "family": "M5",
                "kind": "mdn",
                "bins": "past_turn",
            },
        ],
        "M6": [
            {"name": "M6_difficulty_global", "family": "M6", "kind": "difficulty", "bins": None},
            {
                "name": "M6b_difficulty_pred_tertiles",
                "family": "M6",
                "kind": "difficulty",
                "bins": "pred_tertiles",
            },
        ],
    }


def _spec_text(spec: dict[str, Any]) -> str:
    if spec["kind"] == "region":
        edges = spec["edges"]
        if edges is None:
            return ""
        if isinstance(edges, str):
            return edges
        return "|".join(f"{e:g}" for e in edges)
    return spec["bins"] or "global"


def run_candidate(
    spec: dict[str, Any],
    cal: Bundle,
    fit_idx: np.ndarray,
    ev: Bundle,
    eval_idx: np.ndarray,
) -> tuple[dict[float, np.ndarray], dict[float, np.ndarray], dict[str, Any] | None]:
    """Fit on ``cal[fit_idx]`` and score ``ev[eval_idx]``. Returns hits, areas and extras.

    ``hits[p]`` and ``areas[p]`` have shape (n_eval, S) for the scored steps. The area is NaN for
    mixture windows outside the Monte Carlo subsample.
    """
    if spec["kind"] == "region":
        region = ConditionalRegion(s=spec["s"], edges=spec["edges"]).fit(
            cal.mu[fit_idx], cal.cov[fit_idx], cal.Y[fit_idx], cal.feat10[fit_idx]
        )
        hits_all = region.hits(
            ev.mu[eval_idx], ev.cov[eval_idx], ev.Y[eval_idx], ev.feat10[eval_idx]
        )
        areas_all = region.areas_km2(ev.cov[eval_idx], ev.feat10[eval_idx])
        hits = {p: hits_all[p][:, list(STEPS)] for p in LEVELS}
        areas = {p: areas_all[p][:, list(STEPS)] for p in LEVELS}
        return hits, areas, None

    if spec["kind"] == "mdn":
        n_ev = len(eval_idx)
        if spec["bins"] == "past_turn":
            edges = tertile_edges(cal.feat10[fit_idx])
            lab_fit = np.repeat(
                past_turn_labels(cal.feat10[fit_idx], edges)[:, None], len(STEPS), 1
            )
            lab_ev = np.repeat(past_turn_labels(ev.feat10[eval_idx], edges)[:, None], len(STEPS), 1)
        else:
            lab_fit = np.full((len(fit_idx), len(STEPS)), ALL, dtype=object)
            lab_ev = np.full((n_ev, len(STEPS)), ALL, dtype=object)
        gt = GroupedThresholds(levels=LEVELS).fit(-cal.logp_obs[fit_idx], lab_fit)
        thr = gt.thresholds(lab_ev)
        hits = {p: -ev.logp_obs[eval_idx] <= thr[p] for p in LEVELS}
        pos = ev.sub_pos[eval_idx]
        have = pos >= 0
        areas = {}
        for p in LEVELS:
            a = np.full((n_ev, len(STEPS)), np.nan)
            if have.any():
                a[have] = mc_area_km2(ev.logp_sub[pos[have]], -thr[p][have])
            areas[p] = a
        return hits, areas, None

    # difficulty (M6, M6b): regressor on one vessel half of the fitting data, thresholds on the
    # other half. The held-out half (ev) is never used to fit either.
    reg_mask = vessel_halves(cal.mmsi[fit_idx], seed=SEED)
    reg_idx = fit_idx[reg_mask]
    thr_idx = fit_idx[~reg_mask]
    pred_thr = np.empty((len(thr_idx), len(STEPS)))
    pred_ev = np.empty((len(eval_idx), len(STEPS)))
    for t in range(len(STEPS)):
        model = fit_difficulty(cal.xdiff[reg_idx, t], np.log(cal.mahal[reg_idx, t] + 1e-12), SEED)
        pred_thr[:, t] = model.predict(cal.xdiff[thr_idx, t])
        pred_ev[:, t] = model.predict(ev.xdiff[eval_idx, t])
    score_thr = cal.mahal[thr_idx] / np.exp(pred_thr)
    if spec["bins"] == "pred_tertiles":
        lab_thr = np.empty(score_thr.shape, dtype=object)
        lab_ev = np.empty(pred_ev.shape, dtype=object)
        for t in range(len(STEPS)):
            edges = tertile_edges(pred_thr[:, t])
            lab_thr[:, t] = past_turn_labels(pred_thr[:, t], edges)
            lab_ev[:, t] = past_turn_labels(pred_ev[:, t], edges)
    else:
        lab_thr = np.full(score_thr.shape, ALL, dtype=object)
        lab_ev = np.full(pred_ev.shape, ALL, dtype=object)
    gt = GroupedThresholds(levels=LEVELS).fit(score_thr, lab_thr)
    q = gt.thresholds(lab_ev)
    radius = {p: q[p] * np.exp(pred_ev) for p in LEVELS}
    hits = {p: ev.mahal[eval_idx] <= radius[p] for p in LEVELS}
    cov_steps = ev.cov[eval_idx][:, list(STEPS)]
    areas = {p: region_area_km2(cov_steps, radius[p]) for p in LEVELS}
    return hits, areas, {"pred": pred_ev}


def cells_from(
    hits: dict[float, np.ndarray], areas: dict[float, np.ndarray], man_eval: np.ndarray
) -> dict[tuple[str, float, int], dict[str, float]]:
    """Coverage and median area per (group, level, horizon); NaN areas are left out."""
    cells: dict[tuple[str, float, int], dict[str, float]] = {}
    for group, gm in _masks(man_eval).items():
        for level in LEVELS:
            for j, horizon in enumerate(HORIZONS):
                inside = hits[level][gm, j]
                area = areas[level][gm, j]
                finite = area[np.isfinite(area)]
                cells[(group, level, horizon)] = {
                    "coverage": float(inside.mean()),
                    "area_median_km2": float(np.median(finite)) if finite.size else float("nan"),
                }
    return cells


def heldout(
    spec: dict[str, Any], cal: Bundle, halves: np.ndarray
) -> tuple[dict, dict[str, Any] | None]:
    """Held-out cells averaged over the two swaps, plus the held-out AUCs for difficulty specs."""
    idx_a = np.flatnonzero(halves)
    idx_b = np.flatnonzero(~halves)
    swaps = []
    aucs: list[dict[str, list[float]]] = []
    for fit_idx, eval_idx in ((idx_a, idx_b), (idx_b, idx_a)):
        hits, areas, extra = run_candidate(spec, cal, fit_idx, cal, eval_idx)
        man_ev = cal.man[eval_idx]
        swaps.append(cells_from(hits, areas, man_ev))
        if extra is not None:
            is_m = man_ev == "manoeuvring"
            aucs.append(
                {
                    "pred": [auc(extra["pred"][:, t], is_m) for t in range(len(STEPS))],
                    "course_k10": [auc(cal.feat10[eval_idx], is_m)] * len(STEPS),
                }
            )
    out = {
        key: {
            field: float(np.nanmean([s[key][field] for s in swaps]))
            for field in ("coverage", "area_median_km2")
        }
        for key in swaps[0]
    }
    diag = None
    if aucs:
        diag = {
            "pred_auc_heldout": np.mean([a["pred"] for a in aucs], axis=0).tolist(),
            "course_k10_auc_heldout": np.mean([a["course_k10"] for a in aucs], axis=0).tolist(),
        }
    return out, diag


def summarise(cells: dict[tuple[str, float, int], dict[str, float]]) -> dict[str, float]:
    """The criterion inputs of one candidate, from its held-out cells."""
    conditional = [
        cells[(g, NOMINAL, h)]["coverage"] for g in ("manoeuvring", "straight") for h in HORIZONS
    ]
    marginal = [cells[("overall", NOMINAL, h)]["coverage"] for h in HORIZONS]
    return {
        "gap": gap_to_nominal(conditional, NOMINAL),
        "marginal_gap": gap_to_nominal(marginal, NOMINAL),
        "area30": cells[("overall", NOMINAL, 30)]["area_median_km2"],
    }


def selection_rows(
    spec: dict[str, Any],
    cells: dict[tuple[str, float, int], dict[str, float]],
    summary: dict[str, float],
    eligible: bool,
    selected: bool,
    counts: dict[str, tuple[int, int]],
) -> list[dict[str, Any]]:
    rows = []
    for group in GROUPS:
        n_w, n_v = counts[group]
        for level in LEVELS:
            for horizon in HORIZONS:
                cell = cells[(group, level, horizon)]
                rows.append(
                    {
                        "candidate": spec["name"],
                        "method": spec["family"],
                        "s_m_per_min": spec.get("s"),
                        "edges_deg": _spec_text(spec),
                        "level": level,
                        "horizon": horizon,
                        "group": group,
                        "n_windows": n_w,
                        "n_vessels": n_v,
                        "coverage_heldout": cell["coverage"],
                        "area_median_km2_heldout": cell["area_median_km2"],
                        "criterion_gap": summary["gap"],
                        "marginal_gap": summary["marginal_gap"],
                        "eligible": eligible,
                        "selected": selected,
                    }
                )
    return rows


PAST_TURN_METHODS = ("M0_global", "M1_turn_tertiles", "M5M1_mdn_turn_tertiles")


def past_turn_names(edges) -> list[str]:
    """Readable names of the three past-turn bins, from the degree edges, e.g. "<1.1 deg"."""
    e = [float(x) for x in edges]
    if len(e) != 2:
        raise ValueError("the past-turn names are written for the three tertile bins")
    return [f"<{e[0]:.1f} deg", f"{e[0]:.1f}-{e[1]:.1f} deg", f">={e[1]:.1f} deg"]


def _group_rows(
    name: str,
    hits: dict[float, np.ndarray],
    areas: dict[float, np.ndarray],
    mmsi: np.ndarray,
    groups: dict[str, tuple[str, np.ndarray]],
) -> list[dict[str, Any]]:
    """One row per (group, level, horizon). ``groups`` maps a group name to (group_kind, mask)."""
    rows = []
    for group, (kind, gm) in groups.items():
        idx = np.flatnonzero(gm)
        for level in LEVELS:
            for j, horizon in enumerate(HORIZONS):
                inside = hits[level][idx, j].astype(np.float64)
                cov, lo, hi = cluster_bootstrap_ci(inside, mmsi[idx], n_boot=N_BOOT, seed=SEED)
                area = areas[level][idx, j]
                finite = area[np.isfinite(area)]
                rows.append(
                    {
                        "method": name,
                        "level": level,
                        "horizon": horizon,
                        "group": group,
                        "group_kind": kind,
                        "n_windows": int(idx.size),
                        "n_vessels": int(np.unique(mmsi[idx]).size),
                        "coverage": cov,
                        "coverage_lo": lo,
                        "coverage_hi": hi,
                        "area_median_km2": float(np.median(finite))
                        if finite.size
                        else float("nan"),
                    }
                )
    return rows


def candidate_test_rows(
    name: str,
    hits: dict[float, np.ndarray],
    areas: dict[float, np.ndarray],
    man: np.ndarray,
    mmsi: np.ndarray,
) -> list[dict[str, Any]]:
    """Overall and manoeuvre-group rows. The overall rows have group_kind "overall"."""
    groups = {}
    for group, gm in _masks(man).items():
        kind = "overall" if group == "overall" else GROUP_KIND
        groups[group] = (kind, gm)
    return _group_rows(name, hits, areas, mmsi, groups)


def past_turn_test_rows(
    name: str,
    hits: dict[float, np.ndarray],
    areas: dict[float, np.ndarray],
    labels: np.ndarray,
    mmsi: np.ndarray,
    names: list[str],
) -> list[dict[str, Any]]:
    """Rows per past-turn bin (group_kind "past_turn"). ``labels`` holds turn0..turn2 per window."""
    groups = {names[k]: ("past_turn", labels == f"turn{k}") for k in range(len(names))}
    return _group_rows(name, hits, areas, mmsi, groups)


def _rule_entries(
    specs: list[dict[str, Any]], summaries: dict[str, dict[str, float]]
) -> list[dict[str, Any]]:
    return [{"name": s["name"], **summaries[s["name"]]} for s in specs]


def run_selection(
    cal: Bundle, halves: np.ndarray, counts: dict[str, tuple[int, int]]
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]]]:
    """Held-out scoring of every candidate. Returns the rows, the outcome and all specs."""
    families = candidate_specs()
    cells: dict[str, dict] = {}
    summaries: dict[str, dict[str, float]] = {}
    diags: dict[str, dict[str, Any]] = {}
    specs_by_name: dict[str, dict[str, Any]] = {}

    def evaluate(spec: dict[str, Any]) -> None:
        specs_by_name[spec["name"]] = spec
        cells[spec["name"]], diag = heldout(spec, cal, halves)
        summaries[spec["name"]] = summarise(cells[spec["name"]])
        if diag is not None:
            diags[spec["name"]] = diag

    for family in ("M0", "M1", "M2", "M3"):
        for spec in families[family]:
            evaluate(spec)

    # M3: choose s by the same rule within the family. M4 reuses that s with the M1 bins.
    s_star_name = apply_selection_rule(_rule_entries(families["M3"], summaries))
    if s_star_name is None:
        raise SystemExit("no M3 candidate is within the marginal constraint: nothing to report")
    s_star = float(specs_by_name[s_star_name]["s"])
    m4 = {
        "name": f"M4_inflate_s{int(s_star)}_turn_tertiles",
        "family": "M4",
        "kind": "region",
        "s": s_star,
        "edges": "tertiles",
    }
    evaluate(m4)

    for family in ("M5", "M6"):
        for spec in families[family]:
            evaluate(spec)

    all_specs = [
        *families["M0"],
        *families["M1"],
        *families["M2"],
        *families["M3"],
        m4,
        *families["M5"],
        *families["M6"],
    ]
    entries = _rule_entries(all_specs, summaries)
    selected = apply_selection_rule(entries)
    if selected is None:
        raise SystemExit("no candidate meets the marginal constraint: nothing to report")
    eligible_names = {e["name"] for e in entries if e["marginal_gap"] <= MARGINAL_TOL}
    best_gap = min(summaries[n]["gap"] for n in eligible_names)
    tie_set = sorted(n for n in eligible_names if summaries[n]["gap"] <= best_gap + TIE_TOL)

    rows: list[dict[str, Any]] = []
    for spec in all_specs:
        name = spec["name"]
        rows += selection_rows(
            spec,
            cells[name],
            summaries[name],
            eligible=name in eligible_names,
            selected=name == selected,
            counts=counts,
        )

    family_best = {
        fam: apply_selection_rule(
            _rule_entries([s for s in all_specs if s["family"] == fam], summaries)
        )
        for fam in ("M2", "M3", "M5", "M6")
    }
    outcome = {
        "selected": selected,
        "criterion_gap": summaries[selected]["gap"],
        "marginal_gap": summaries[selected]["marginal_gap"],
        "area30_median_km2": summaries[selected]["area30"],
        "eligible": sorted(eligible_names),
        "tie_set": tie_set,
        "ranking": [
            {"name": n, **summaries[n]}
            for n in sorted(summaries, key=lambda n: (summaries[n]["gap"], n))
        ],
        "m3_selected_s": s_star,
        "m3_selected_name": s_star_name,
        "m4_name": m4["name"],
        "family_best": family_best,
        "difficulty_heldout_auc": {k: v for k, v in diags.items()},
    }
    return rows, outcome, specs_by_name


def reference_check(test_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """M0 on test against the reference table: rows model=ensemble, group_kind=manoeuvre."""
    ref = pd.read_csv(REPO_ROOT / REFERENCE_CSV)
    ref = ref[(ref["model"] == "ensemble") & (ref["group_kind"] == GROUP_KIND)]
    ours = pd.DataFrame(
        [r for r in test_rows if r["method"] == "M0_global" and r["group_kind"] == GROUP_KIND]
    )
    merged = ours.merge(ref, on=["level", "horizon", "group"], suffixes=("", "_ref"))
    merged = merged[merged["group"].isin(["manoeuvring", "straight"])]
    diffs = np.abs(merged["coverage"].to_numpy() - merged["coverage_ref"].to_numpy())
    area_diff = np.abs(
        merged["area_median_km2"].to_numpy() - merged["area_median_km2_ref"].to_numpy()
    )
    windows_match = bool((merged["n_windows"] == merged["n_windows_ref"]).all())
    max_diff = float(diffs.max())
    return {
        "reference_file": REFERENCE_CSV,
        "rows_compared": int(len(merged)),
        "max_abs_coverage_diff": max_diff,
        "max_abs_area_median_diff_km2": float(area_diff.max()),
        "n_windows_match": windows_match,
        "tolerance": REFERENCE_TOL,
        "passed": bool(max_diff <= REFERENCE_TOL and windows_match and len(merged) == 12),
    }


def round1_reproduction(test_df: pd.DataFrame, previous: pd.DataFrame | None) -> dict[str, Any]:
    """Round 1 evaluated its test candidates once. Re-running them must give the same numbers."""
    if previous is None:
        return {"available": False}
    shared = sorted(set(test_df["method"]) & set(previous["method"]))
    key = ["method", "level", "horizon", "group"]
    merged = test_df.merge(previous, on=key, suffixes=("", "_r1"))
    merged = merged[merged["method"].isin(shared)]
    return {
        "available": True,
        "methods": shared,
        "rows_compared": int(len(merged)),
        "max_abs_coverage_diff": float(np.abs(merged["coverage"] - merged["coverage_r1"]).max()),
        "max_abs_area_diff_km2": float(
            np.nanmax(np.abs(merged["area_median_km2"] - merged["area_median_km2_r1"]))
        ),
    }


def separation_diagnostics(
    feature: np.ndarray, manoeuvre: np.ndarray, edges: np.ndarray
) -> dict[str, Any]:
    """How well the past course change separates manoeuvring windows, on calibration only."""
    is_m = manoeuvre == "manoeuvring"
    n1, n0 = int(is_m.sum()), int((~is_m).sum())
    ranks = stats.rankdata(feature)
    auc_value = (float(ranks[is_m].sum()) - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    labels = past_turn_labels(feature, edges)
    share = {str(lab): float(is_m[labels == lab].mean()) for lab in sorted(set(labels))}
    return {"auc": auc_value, "base_rate": n1 / (n1 + n0), "manoeuvring_share_by_bin": share}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/773ce47f2150/main"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/results"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cache-dir", type=Path, default=Path("runs/ves7_cache"))
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="write meta.json even if the git tree has uncommitted changes (git_dirty: true)",
    )
    args = parser.parse_args(argv)

    try:
        start_sha, _ = require_clean_tree(args.allow_dirty, watch_dir=_resolve(args.out_dir))
    except DirtyTreeError as exc:
        raise SystemExit(str(exc)) from None

    t0 = time.perf_counter()
    torch.set_num_threads(int(args.threads))
    data_dir = _resolve(args.data_dir)
    out_dir = _resolve(args.out_dir)
    cache_dir = _resolve(args.cache_dir)
    previous_test = None
    prev_path = out_dir / "conditional_coverage.csv"
    if prev_path.exists():
        previous_test = pd.read_csv(prev_path)

    calib = load_split(data_dir / "calib.npz")
    test = load_split(data_dir / "test.npz")
    pred_c = ensemble_predictions("calib", calib, data_dir, cache_dir)
    pred_t = ensemble_predictions("test", test, data_dir, cache_dir)
    members_c = mixture_members("calib", calib, data_dir, cache_dir)
    members_t = mixture_members("test", test, data_dir, cache_dir)

    # The pooled mixture mean must equal the ensemble mean (same members, equal weights).
    w_c, mu_c_m, _ = pool_members(members_c)
    pooled_mean = np.einsum("nsc,nscj->nsj", w_c, mu_c_m)
    mean_check = float(np.max(np.abs(pooled_mean - pred_c.mu[:, list(STEPS)])))

    vocabulary = sorted(
        {str(g) for g in calib["ship_group"]} | {str(g) for g in test["ship_group"]}
    )
    cal = build_bundle("calib", calib, pred_c, members_c, vocabulary)
    ev_t = build_bundle("test", test, pred_t, members_t, vocabulary)

    halves = vessel_halves(cal.mmsi, seed=SEED)
    counts = {
        g: (int(m.sum()), int(np.unique(cal.mmsi[m]).size)) for g, m in _masks(cal.man).items()
    }
    sel_rows, outcome, specs = run_selection(cal, halves, counts)
    selected_name = outcome["selected"]

    # Test: M0, M1, the best of M2 and of M3, M4, the best of M5 and of M6, and the selected
    # candidate. Each is refitted on the full calibration set and evaluated once on test.
    test_names = ["M0_global", "M1_turn_tertiles"]
    test_names += [
        outcome["family_best"]["M2"],
        outcome["m3_selected_name"],
        outcome["m4_name"],
        outcome["family_best"]["M5"],
        outcome["family_best"]["M6"],
        selected_name,
    ]
    test_names = list(dict.fromkeys(test_names))
    all_idx_c = np.arange(len(cal.Y))
    all_idx_t = np.arange(len(ev_t.Y))
    # Past-turn bins: edges from the full calibration set, as M1 uses at test.
    turn_edges = tertile_edges(cal.feat10)
    turn_names = past_turn_names(turn_edges)
    turn_labels_t = past_turn_labels(ev_t.feat10, turn_edges)
    test_rows: list[dict[str, Any]] = []
    for name in test_names:
        spec = specs[name]
        hits, areas, _ = run_candidate(spec, cal, all_idx_c, ev_t, all_idx_t)
        test_rows += candidate_test_rows(name, hits, areas, ev_t.man, ev_t.mmsi)
        if name in PAST_TURN_METHODS:
            test_rows += past_turn_test_rows(
                name, hits, areas, turn_labels_t, ev_t.mmsi, turn_names
            )
    turn_share = {
        turn_names[k]: {
            "n_windows": int((turn_labels_t == f"turn{k}").sum()),
            "manoeuvring_share": float(
                (ev_t.man[turn_labels_t == f"turn{k}"] == "manoeuvring").mean()
            ),
        }
        for k in range(len(turn_names))
    }

    check = reference_check(test_rows)
    if not check["passed"]:
        raise SystemExit(
            "M0 does not reproduce the reference test numbers: "
            f"max |diff| {check['max_abs_coverage_diff']:.5f} > {REFERENCE_TOL}. "
            "Nothing was written. Report this and stop."
        )
    repro = round1_reproduction(pd.DataFrame(test_rows), previous_test)
    m3_zero = [r for r in sel_rows if r["candidate"] == "M3_inflate_s0"]
    m0_rows = [r for r in sel_rows if r["candidate"] == "M0_global"]
    m3_zero_matches = all(
        abs(a["coverage_heldout"] - b["coverage_heldout"]) < 1e-12
        for a, b in zip(m3_zero, m0_rows, strict=True)
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sel_rows).to_csv(out_dir / "conditional_coverage_selection.csv", index=False)
    pd.DataFrame(test_rows).to_csv(out_dir / "conditional_coverage.csv", index=False)

    # Only the files this run writes are excluded. reports/results holds other tracked results,
    # and they must still count as dirt.
    own_outputs = [
        out_dir / "conditional_coverage_selection.csv",
        out_dir / "conditional_coverage.csv",
        out_dir / "conditional_coverage_meta.json",
    ]
    try:
        commit, dirty = require_clean_tree(
            args.allow_dirty, exclude=own_outputs, expected_sha=start_sha
        )
    except DirtyTreeError as exc:
        raise SystemExit(str(exc)) from None
    selected = specs[selected_name]
    fitted_edges: dict[str, Any] = {}
    for name in test_names:
        spec = specs[name]
        uses_tertiles = spec["kind"] == "region" and spec["edges"] == "tertiles"
        if uses_tertiles or spec.get("bins") == "past_turn":
            fitted_edges[name] = tertile_edges(cal.feat10).tolist()
    meta = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "data_dir": str(data_dir),
        "data_hash": data_hash(data_dir),
        "ensemble_runs": ENSEMBLE["run_dirs"],
        "n_calib_windows": int(len(cal.mmsi)),
        "n_calib_vessels": int(np.unique(cal.mmsi).size),
        "n_test_windows": int(len(ev_t.mmsi)),
        "n_test_vessels": int(np.unique(ev_t.mmsi).size),
        "past_feature": {"name": "past_course_change_deg", "k": TURN_K, "units": "degrees"},
        "nominal": NOMINAL,
        "levels": list(LEVELS),
        "groups": list(GROUPS),
        "rule": {
            "split": f"vessel halves, seed {SEED}, each fitted on one half and scored on the other",
            "criterion": "worst |coverage - 0.9| over {manoeuvring, straight} x {10, 20, 30} min",
            "marginal_constraint_tol": MARGINAL_TOL,
            "tie_tol": TIE_TOL,
            "tie_break": "smaller median 0.9 area at +30 min over all windows",
        },
        "round": {
            "round": 2,
            "added_after_round1_test_result": True,
            "round1_selected": "M2b_turn_2_10_30",
            "round1_test_reads": 1,
            "round2_test_reads": 1,
            "round2_note": (
                "M5, M5M1, M6 and M6b were added after round 1's test result. Round 1's test "
                "candidates are evaluated again once in this run; the numbers reproduce round 1 "
                "(see round1_reproduction)."
            ),
            "round1_reproduction": repro,
        },
        "mixture": {
            "members": ENSEMBLE["run_dirs"],
            "components_per_member": int(members_c[0][0].shape[-1]),
            "pooled_components": int(3 * members_c[0][0].shape[-1]),
            "weights": "equal, 1 / number of seeds",
            "steps_cached": list(STEPS),
            "pooled_mean_vs_ensemble_mu_max_abs_m": mean_check,
            "score": "-log p_mix(Y)",
            "region": "{y : p_mix(y) >= tau}, tau = exp(-q) with q the split conformal rank",
            "area": {
                "method": "Monte Carlo, E_p[1{p >= tau} / p]",
                "samples_per_window": N_SAMPLES,
                "sample_seed": SAMPLE_SEED,
                "subsample_windows_calib": int((cal.sub_pos >= 0).sum()),
                "subsample_windows_test": int((ev_t.sub_pos >= 0).sum()),
                "subsample_seed": SUB_SEED,
                "subsample_note": (
                    "M5 areas use a fixed random subsample of up to 20,000 windows per split; "
                    "their coverage uses all windows"
                ),
            },
        },
        "difficulty": {
            "model": "HistGradientBoostingRegressor(random_state=0), defaults, one per step",
            "target": "log of the M0 ensemble Mahalanobis score at the step",
            "features": [
                "ship_group code (categorical)",
                "past course change at k = 3, 5, 10, 20, 29 (degrees)",
                "sog0 (knots) and its change over the history (knots)",
                "trace and log-determinant of the ensemble covariance at the step",
                "mixture weight entropy and RMS spread of the mixture means at the step",
            ],
            "normaliser": "s' = d / exp(pred); region {d <= q exp(pred)}",
            "area": "region_area_km2(cov, q exp(pred)): area scales with the squared radius",
            "split_choice": (
                "Selection: the fitting half is split again by vessel (seed 0) into a regressor "
                "part "
                "and a threshold part, so the held-out half is never used. Test: the regressor is "
                "fitted on one calibration vessel half and the thresholds on the other."
            ),
            "heldout_auc_manoeuvring": outcome["difficulty_heldout_auc"],
            "course_k10_auc_full_calib": float(auc(cal.feat10, cal.man == "manoeuvring")),
        },
        "bootstrap": {"n_boot": N_BOOT, "seed": SEED, "unit": "vessel"},
        "selected": {
            "name": selected_name,
            "family": selected["family"],
            "s_m_per_min": selected.get("s"),
            "edges_deg": fitted_edges.get(selected_name),
            "criterion_gap": outcome["criterion_gap"],
            "marginal_gap": outcome["marginal_gap"],
            "area30_median_km2_heldout": outcome["area30_median_km2"],
        },
        "selection_outcome": outcome,
        "test_candidates": {
            name: {
                "family": specs[name]["family"],
                "kind": specs[name]["kind"],
                "s_m_per_min": specs[name].get("s"),
                "bins": _spec_text(specs[name]),
                "edges_deg_full_calib": fitted_edges.get(name),
            }
            for name in test_names
        },
        "past_turn_bins": {
            "feature": "past_course_change_deg, k = 10, degrees",
            "edges_deg": [float(e) for e in turn_edges],
            "edges_source": "full calibration tertiles (the edges M1 uses at test)",
            "names": turn_names,
            "methods": [m for m in PAST_TURN_METHODS if m in test_names],
            "test_bins": turn_share,
            "note": (
                "Rows with group_kind past_turn are test coverage per bin, added in round 3 after "
                "the round-2 test read. No selection uses them."
            ),
        },
        "reference_check": check,
        "m3_s0_equals_m0_heldout": bool(m3_zero_matches),
        "separation_calib": separation_diagnostics(cal.feat10, cal.man, tertile_edges(cal.feat10)),
        "runtime_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "conditional_coverage_meta.json").write_text(
        json.dumps(meta, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )

    print(f"selected: {selected_name} (criterion gap {outcome['criterion_gap']:.4f})")
    print(
        f"M0 reproduction: max |diff| {check['max_abs_coverage_diff']:.6f}, "
        f"passed={check['passed']}"
    )
    print(f"round-1 reproduction: {repro}")
    print(f"wrote {out_dir}/conditional_coverage_selection.csv")
    print(f"wrote {out_dir}/conditional_coverage.csv")
    print(f"wrote {out_dir}/conditional_coverage_meta.json")
    print(f"runtime {meta['runtime_s']} s")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serialisable: {type(obj)}")


if __name__ == "__main__":
    main()
