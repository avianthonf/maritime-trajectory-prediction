"""VES-7: past-only conditional coverage of the 90 % ensemble region, selected on calibration only.

Candidates (all fitted on calibration data only):

* M0: the global split conformal region (the reference, ADR 0012);
* M1: Mondrian bins at the calibration tertiles of the past course change (ADR 0035 feature);
* M2: Mondrian bins at fixed edges 5, 20 deg (3 bins) and 2, 10, 30 deg (4 bins);
* M3: the global region on a covariance inflated by (s t)^2 I, s in m/min;
* M4: M3 at the s chosen for M3, with the M1 tertile bins on top.

Selection (pre-registered): calibration is split into two vessel halves (seed 0). Each candidate
is fitted on one half and scored on the other, then the two results are averaged. The criterion
is the worst |coverage - 0.9| over {manoeuvring, straight} x {+10, +20, +30}. Ties within 0.5
points go to the smaller median 0.9 area at +30 min. A candidate must also keep the overall 0.9
coverage within 2 points at every horizon. The selected candidate is refitted on the full
calibration set and evaluated once on test.

Usage::

    uv run python scripts/conditional_coverage.py --data-dir data/processed/773ce47f2150/main \\
        --out-dir reports/results --threads 4

Predictions are cached under ``runs/ves7_cache/`` (git-ignored, keyed by split name and a hash of
the inputs). No predictions are written to ``reports/``. Only the three summary files are written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Callable, Sequence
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
from aistraj.eval.hybrid import past_course_change_deg
from aistraj.eval.metrics import HORIZON_STEPS, manoeuvre_labels
from aistraj.eval.run import data_hash, git_commit, load_split, predict_model
from aistraj.models.baselines import Prediction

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
MARGINAL_TOL = 0.02  # overall 0.9 coverage within 2 points at every horizon
TIE_TOL = 0.005  # 0.5 points
REFERENCE_TOL = 0.002  # M0 must match the reference test numbers within 0.2 points
N_BOOT = 1000
SEED = 0
REFERENCE_CSV = "reports/results/coverage_by_group.csv"


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _cache_key(split_name: str, data_dir: Path) -> str:
    """Hash of the inputs of a cached prediction: split, data, runs and checkpoint sizes."""
    parts = [split_name, data_hash(data_dir), *ENSEMBLE["run_dirs"]]
    parts += [str(os.path.getsize(REPO_ROOT / r / "best.pt")) for r in ENSEMBLE["run_dirs"]]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def ensemble_predictions(
    split_name: str, split: dict[str, np.ndarray], data_dir: Path, cache_dir: Path
) -> Prediction:
    """Ensemble predictions for a split, from the cache when its key matches (resumable)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"ensemble_{split_name}.npz"
    key = _cache_key(split_name, data_dir)
    if path.exists():
        with np.load(path, allow_pickle=False) as npz:
            if str(npz["key"]) == key:
                return Prediction(mu=npz["mu"], cov=npz["cov"])
    pred, _ = predict_model(ENSEMBLE, split)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, mu=pred.mu, cov=pred.cov, key=np.array(key))
    tmp.replace(path)
    return pred


def _masks(manoeuvre: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "overall": np.ones(manoeuvre.shape[0], dtype=bool),
        "manoeuvring": manoeuvre == "manoeuvring",
        "straight": manoeuvre == "straight",
    }


def heldout_cells(
    make: Callable[[], ConditionalRegion],
    pred: Prediction,
    Y: np.ndarray,
    feature: np.ndarray,
    manoeuvre: np.ndarray,
    halves: np.ndarray,
) -> dict[tuple[str, float, int], dict[str, float]]:
    """Held-out coverage and median area per (group, level, horizon), averaged over two swaps.

    ``make`` is a factory for an unfitted region, so each swap fits its own thresholds (and, for
    tertile bins, its own bin edges) on the half it is fitted on.
    """
    swaps = []
    for fit_m, eval_m in ((halves, ~halves), (~halves, halves)):
        region = make().fit(pred.mu[fit_m], pred.cov[fit_m], Y[fit_m], feature[fit_m])
        hits = region.hits(pred.mu[eval_m], pred.cov[eval_m], Y[eval_m], feature[eval_m])
        areas = region.areas_km2(pred.cov[eval_m], feature[eval_m])
        masks = _masks(manoeuvre[eval_m])
        cells: dict[tuple[str, float, int], dict[str, float]] = {}
        for group, gm in masks.items():
            for level in LEVELS:
                for horizon, step in HORIZON_STEPS.items():
                    inside = hits[level][gm, step]
                    area = areas[level][gm, step]
                    cells[(group, level, horizon)] = {
                        "coverage": float(inside.mean()),
                        "area_median_km2": float(np.median(area)),
                    }
        swaps.append(cells)
    out: dict[tuple[str, float, int], dict[str, float]] = {}
    for key in swaps[0]:
        out[key] = {
            field: float(np.mean([s[key][field] for s in swaps]))
            for field in ("coverage", "area_median_km2")
        }
    return out


def summarise(cells: dict[tuple[str, float, int], dict[str, float]]) -> dict[str, float]:
    """The criterion inputs of one candidate, from its held-out cells."""
    horizons = tuple(HORIZON_STEPS)
    conditional = [
        cells[(g, NOMINAL, h)]["coverage"] for g in ("manoeuvring", "straight") for h in horizons
    ]
    marginal = [cells[("overall", NOMINAL, h)]["coverage"] for h in horizons]
    return {
        "gap": gap_to_nominal(conditional, NOMINAL),
        "marginal_gap": gap_to_nominal(marginal, NOMINAL),
        "area30": cells[("overall", NOMINAL, 30)]["area_median_km2"],
    }


def _edges_text(edges: str | Sequence[float] | None) -> str:
    if edges is None:
        return ""
    if isinstance(edges, str):
        return edges
    return "|".join(f"{e:g}" for e in edges)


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
            for horizon in HORIZON_STEPS:
                cell = cells[(group, level, horizon)]
                rows.append(
                    {
                        "candidate": spec["name"],
                        "method": spec["family"],
                        "s_m_per_min": spec["s"],
                        "edges_deg": _edges_text(spec["edges"]),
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


def candidate_test_rows(
    spec: dict[str, Any],
    region: ConditionalRegion,
    pred: Prediction,
    Y: np.ndarray,
    feature: np.ndarray,
    manoeuvre: np.ndarray,
    mmsi: np.ndarray,
) -> list[dict[str, Any]]:
    hits = region.hits(pred.mu, pred.cov, Y, feature)
    areas = region.areas_km2(pred.cov, feature)
    masks = _masks(manoeuvre)
    rows = []
    for group in GROUPS:
        idx = np.flatnonzero(masks[group])
        for level in LEVELS:
            for horizon, step in HORIZON_STEPS.items():
                inside = hits[level][idx, step].astype(np.float64)
                cov, lo, hi = cluster_bootstrap_ci(inside, mmsi[idx], n_boot=N_BOOT, seed=SEED)
                rows.append(
                    {
                        "method": spec["name"],
                        "level": level,
                        "horizon": horizon,
                        "group": group,
                        "n_windows": int(idx.size),
                        "n_vessels": int(np.unique(mmsi[idx]).size),
                        "coverage": cov,
                        "coverage_lo": lo,
                        "coverage_hi": hi,
                        "area_median_km2": float(np.median(areas[level][idx, step])),
                    }
                )
    return rows


def candidate_specs() -> dict[str, list[dict[str, Any]]]:
    """Every candidate by family. M4 is added after M3 is selected."""
    families: dict[str, list[dict[str, Any]]] = {
        "M0": [{"name": "M0_global", "family": "M0", "s": 0.0, "edges": None}],
        "M1": [{"name": "M1_turn_tertiles", "family": "M1", "s": 0.0, "edges": "tertiles"}],
        "M2": [
            {"name": name, "family": "M2", "s": 0.0, "edges": edges}
            for name, edges in M2_EDGES.items()
        ],
        "M3": [
            {"name": f"M3_inflate_s{int(s)}", "family": "M3", "s": s, "edges": None} for s in S_GRID
        ],
    }
    return families


def _candidate_from_spec(spec: dict[str, Any]) -> ConditionalRegion:
    return ConditionalRegion(s=spec["s"], edges=spec["edges"])


def _rule_entries(
    specs: list[dict[str, Any]], summaries: dict[str, dict[str, float]]
) -> list[dict[str, Any]]:
    return [{"name": s["name"], **summaries[s["name"]]} for s in specs]


def run_selection(
    calib: dict[str, np.ndarray],
    pred_c: Prediction,
    feat_c: np.ndarray,
    man_c: np.ndarray,
    halves: np.ndarray,
    counts: dict[str, tuple[int, int]],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]]]:
    """Held-out scoring of every candidate. Returns rows, the outcome and all specs by name."""
    Y_c = np.asarray(calib["Y"], dtype=np.float64)
    families = candidate_specs()
    cells: dict[str, dict] = {}
    summaries: dict[str, dict[str, float]] = {}
    specs_by_name: dict[str, dict[str, Any]] = {}
    for family in ("M0", "M1", "M2", "M3"):
        for spec in families[family]:
            specs_by_name[spec["name"]] = spec
            cells[spec["name"]] = heldout_cells(
                lambda spec=spec: _candidate_from_spec(spec),
                pred_c,
                Y_c,
                feat_c,
                man_c,
                halves,
            )
            summaries[spec["name"]] = summarise(cells[spec["name"]])

    # M3: choose s by the same rule within the family. M4 reuses that s with the M1 bins.
    m3_specs = families["M3"]
    s_star_name = apply_selection_rule(_rule_entries(m3_specs, summaries))
    if s_star_name is None:
        raise SystemExit("no M3 candidate is within the marginal constraint: nothing to report")
    s_star = float(specs_by_name[s_star_name]["s"])
    m4 = {
        "name": f"M4_inflate_s{int(s_star)}_turn_tertiles",
        "family": "M4",
        "s": s_star,
        "edges": "tertiles",
    }
    specs_by_name[m4["name"]] = m4
    cells[m4["name"]] = heldout_cells(
        lambda: _candidate_from_spec(m4), pred_c, Y_c, feat_c, man_c, halves
    )
    summaries[m4["name"]] = summarise(cells[m4["name"]])

    all_specs = [
        *families["M0"],
        *families["M1"],
        *families["M2"],
        *families["M3"],
        m4,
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
        for fam in ("M2", "M3")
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
        "family_best": family_best,
        "m4_name": m4["name"],
    }
    return rows, outcome, specs_by_name


def reference_check(test_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """M0 on test against the reference table: rows model=ensemble, group_kind=manoeuvre."""
    ref = pd.read_csv(REPO_ROOT / REFERENCE_CSV)
    ref = ref[(ref["model"] == "ensemble") & (ref["group_kind"] == GROUP_KIND)]
    ours = pd.DataFrame([r for r in test_rows if r["method"] == "M0_global"])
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


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/773ce47f2150/main"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/results"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cache-dir", type=Path, default=Path("runs/ves7_cache"))
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    torch.set_num_threads(int(args.threads))
    data_dir = _resolve(args.data_dir)
    out_dir = _resolve(args.out_dir)
    cache_dir = _resolve(args.cache_dir)

    calib = load_split(data_dir / "calib.npz")
    test = load_split(data_dir / "test.npz")
    pred_c = ensemble_predictions("calib", calib, data_dir, cache_dir)
    pred_t = ensemble_predictions("test", test, data_dir, cache_dir)

    feat_c = past_course_change_deg(calib["hist_lat"], calib["hist_lon"], k=TURN_K)
    feat_t = past_course_change_deg(test["hist_lat"], test["hist_lon"], k=TURN_K)
    man_c = manoeuvre_labels(calib["Y"])
    man_t = manoeuvre_labels(test["Y"])
    mmsi_c = np.asarray(calib["mmsi"])
    mmsi_t = np.asarray(test["mmsi"])
    halves = vessel_halves(mmsi_c, seed=SEED)
    counts = {g: (int(m.sum()), int(np.unique(mmsi_c[m]).size)) for g, m in _masks(man_c).items()}

    sel_rows, outcome, specs = run_selection(calib, pred_c, feat_c, man_c, halves, counts)
    selected_name = outcome["selected"]

    # Test: M0, M1, the best of M2 and of M3, M4, and the selected candidate. Each is refitted on
    # the full calibration set and evaluated once. Test was not used to pick any of them.
    test_names = ["M0_global", "M1_turn_tertiles"]
    test_names += [outcome["family_best"]["M2"], outcome["m3_selected_name"], outcome["m4_name"]]
    test_names += [selected_name]
    test_names = list(dict.fromkeys(test_names))  # keep the order, drop repeats
    test_specs = {name: specs[name] for name in test_names}

    test_rows: list[dict[str, Any]] = []
    fitted_edges: dict[str, list[float] | None] = {}
    for name, spec in test_specs.items():
        region = ConditionalRegion(s=spec["s"], edges=spec["edges"]).fit(
            pred_c.mu, pred_c.cov, calib["Y"], feat_c
        )
        fitted_edges[name] = (
            None if region.fitted_edges_ is None else [float(e) for e in region.fitted_edges_]
        )
        test_rows += candidate_test_rows(
            spec, region, pred_t, np.asarray(test["Y"], dtype=np.float64), feat_t, man_t, mmsi_t
        )

    check = reference_check(test_rows)
    if not check["passed"]:
        raise SystemExit(
            "M0 does not reproduce the reference test numbers: "
            f"max |diff| {check['max_abs_coverage_diff']:.5f} > {REFERENCE_TOL}. "
            "Nothing was written. Report this and stop."
        )
    m3_zero = [r for r in sel_rows if r["candidate"] == "M3_inflate_s0"]
    m0_rows = [r for r in sel_rows if r["candidate"] == "M0_global"]
    m3_zero_matches = all(
        abs(a["coverage_heldout"] - b["coverage_heldout"]) < 1e-12
        for a, b in zip(m3_zero, m0_rows, strict=True)
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    sel_df = pd.DataFrame(sel_rows)
    sel_df.to_csv(out_dir / "conditional_coverage_selection.csv", index=False)
    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(out_dir / "conditional_coverage.csv", index=False)

    commit, dirty = git_commit()
    selected = specs[selected_name]
    meta = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "data_dir": str(data_dir),
        "data_hash": data_hash(data_dir),
        "ensemble_runs": ENSEMBLE["run_dirs"],
        "n_calib_windows": int(len(mmsi_c)),
        "n_calib_vessels": int(np.unique(mmsi_c).size),
        "n_test_windows": int(len(mmsi_t)),
        "n_test_vessels": int(np.unique(mmsi_t).size),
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
            "tertile_edges": "fitted on the fitting half in selection, on the full calib at test",
        },
        "s_grid_m_per_min": list(S_GRID),
        "fixed_edges_deg": {k: list(v) for k, v in M2_EDGES.items()},
        "mondrian_min_count": 200,
        "bootstrap": {"n_boot": N_BOOT, "seed": SEED, "unit": "vessel"},
        "selected": {
            "name": selected_name,
            "family": selected["family"],
            "s_m_per_min": selected["s"],
            "edges_deg": fitted_edges.get(selected["name"]),
            "edges_source": "full calibration tertiles"
            if selected["edges"] == "tertiles"
            else "fixed",
            "criterion_gap": outcome["criterion_gap"],
            "marginal_gap": outcome["marginal_gap"],
            "area30_median_km2_heldout": outcome["area30_median_km2"],
        },
        "selection_outcome": outcome,
        "test_candidates": {
            name: {
                "family": spec["family"],
                "s_m_per_min": spec["s"],
                "edges_deg": fitted_edges[name],
            }
            for name, spec in test_specs.items()
        },
        "reference_check": check,
        "separation_calib": separation_diagnostics(feat_c, man_c, tertile_edges(feat_c)),
        "m3_s0_equals_m0_heldout": bool(m3_zero_matches),
        "runtime_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "conditional_coverage_meta.json").write_text(
        json.dumps(meta, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )

    print(f"selected: {selected['name']} (criterion gap {outcome['criterion_gap']:.4f})")
    diff = check["max_abs_coverage_diff"]
    print(f"M0 reproduction: max |diff| {diff:.6f}, passed={check['passed']}")
    print(f"wrote {out_dir / 'conditional_coverage_selection.csv'}")
    print(f"wrote {out_dir / 'conditional_coverage.csv'}")
    print(f"wrote {out_dir / 'conditional_coverage_meta.json'}")
    print(f"runtime {meta['runtime_s']} s")


def separation_diagnostics(
    feature: np.ndarray, manoeuvre: np.ndarray, edges: np.ndarray
) -> dict[str, Any]:
    """How well the past course change separates manoeuvring windows, on calibration only.

    ``auc`` is the probability that a manoeuvring window has a larger past course change than a
    straight one (0.5 means no separation). ``manoeuvring_share`` is the share of manoeuvring
    windows in each past-turn bin.
    """
    is_m = manoeuvre == "manoeuvring"
    n1, n0 = int(is_m.sum()), int((~is_m).sum())
    ranks = stats.rankdata(feature)
    auc = (float(ranks[is_m].sum()) - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    labels = past_turn_labels(feature, edges)
    share = {str(lab): float(is_m[labels == lab].mean()) for lab in sorted(set(labels))}
    return {"auc": auc, "base_rate": n1 / (n1 + n0), "manoeuvring_share_by_bin": share}


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serialisable: {type(obj)}")


if __name__ == "__main__":
    main()
