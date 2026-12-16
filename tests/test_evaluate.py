"""Tests for the evaluation runner: outputs, sanity checks and the RESULTS.md generator.

The splits are tiny synthetic tracks built with ``make_windows``, so the tests run in seconds
and do not need the processed data.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aistraj import geo
from aistraj.data import windows as w
from aistraj.eval import run

N_MIN = 121
BASELINE_MODELS = [
    {"name": "stay_still", "kind": "baseline", "baseline": "stay_still"},
    {"name": "cv", "kind": "baseline", "baseline": "cv"},
    {"name": "ctrv", "kind": "baseline", "baseline": "ctrv"},
    {"name": "kalman", "kind": "baseline", "baseline": "kalman"},
]
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name: str):
    # Scripts that import a sibling script (make_results_md -> make_report_tables) need scripts/
    # on the path, as they have when run from the command line.
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _track(lat0, lon0, sog_kn, cog0, turn_deg_min=0.0, n=N_MIN):
    """A track stepped minute by minute, each step in the frame of the last point."""
    step_m = sog_kn * 0.514444 * 60.0
    lat = np.empty(n)
    lon = np.empty(n)
    lat[0], lon[0] = lat0, lon0
    cog = cog0
    for k in range(1, n):
        cog += turn_deg_min
        a = np.radians(cog)
        lat[k], lon[k] = geo.local_to_latlon(
            step_m * np.sin(a), step_m * np.cos(a), lat[k - 1], lon[k - 1]
        )
    return lat, lon, np.full(n, cog0 + turn_deg_min * np.arange(n))


def _split_arrays(vessels: list[tuple]) -> dict[str, np.ndarray]:
    """Windows for a list of (mmsi, sog_kn, cog0, turn_deg_min, ship_type) vessels."""
    frames = []
    for i, (mmsi, sog, cog0, turn, ship_type) in enumerate(vessels):
        lat, lon, cog = _track(56.0 + 0.01 * i, 10.0 + 0.01 * i, sog, cog0, turn)
        frames.append(
            pd.DataFrame(
                {
                    "voyage_id": f"{mmsi}-v1",
                    "mmsi": np.full(N_MIN, mmsi, dtype=np.int64),
                    "ts": pd.date_range("2024-03-01", periods=N_MIN, freq="60s", tz="UTC"),
                    "lat": lat,
                    "lon": lon,
                    "sog": np.full(N_MIN, sog, dtype=np.float64),
                    "cog": cog % 360.0,
                    "ship_type": ship_type,
                    "width": 12.0,
                    "length": 100.0,
                    "name": "TEST",
                }
            )
        )
    arrays = w.make_windows(pd.concat(frames, ignore_index=True))
    assert len(arrays["Y"]) > 20
    return arrays


def _write_splits(root: Path) -> Path:
    data = root / "data"
    data.mkdir()
    splits = {
        "train": [
            (211000100 + i, 8.0 + i, 30.0 * i, 0.0 if i % 2 else 0.4, "Cargo") for i in range(6)
        ],
        "calib": [(211000200 + i, 10.0, 45.0 * i, 0.2, "Tanker") for i in range(5)],
        "test": [
            (211000300 + i, 12.0, 60.0 * i, -0.3 if i % 2 else 0.0, "Passenger") for i in range(5)
        ],
    }
    for name, vessels in splits.items():
        w.save_windows_npz(str(data / f"{name}.npz"), _split_arrays(vessels))
    return data


def _config(root: Path, data: Path) -> dict:
    return {
        "data_dir": str(data),
        "out_dir": str(root / "out"),
        "models": BASELINE_MODELS,
        "kalman_params": str(root / "kalman_fit.json"),
        "kalman_train": str(data / "train.npz"),
        "kalman_max_windows": 40,
        "bootstrap": {"n_boot": 50, "seed": 0},
        "reference_model": "cv",
        "energy_samples": 0,
        "threads": 1,
    }


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("eval")
    data = _write_splits(root)
    result = run.evaluate(_config(root, data), allow_dirty=True)
    return {"result": result, "out": Path(result["out_dir"]), "root": root}


def test_writes_every_output(evaluated) -> None:
    out = evaluated["out"]
    for name in (
        "summary.csv",
        "coverage.csv",
        "coverage_curve.csv",
        "breakdown_ship_group.csv",
        "breakdown_speed_band.csv",
        "breakdown_manoeuvre.csv",
        "bootstrap.csv",
        "per_window_errors.npz",
        "sanity.json",
        "meta.json",
    ):
        assert (out / name).exists(), name
    for model in BASELINE_MODELS:
        assert (out / "calibrators" / f"{model['name']}.json").exists()
    # The Kalman fit ran on train only and wrote its parameters beside the config.
    assert (evaluated["root"] / "kalman_fit.json").exists()


def test_summary_and_coverage_columns(evaluated) -> None:
    out = evaluated["out"]
    summary = pd.read_csv(out / "summary.csv")
    assert {"model", "horizon", "mean_err_m", "median_err_m", "coverage_90"} <= set(summary.columns)
    assert set(summary["model"]) == {m["name"] for m in BASELINE_MODELS}
    assert set(summary["horizon"].astype(str)) == {"10", "20", "30", "ADE", "FDE"}
    coverage = pd.read_csv(out / "coverage.csv")
    assert {"model", "horizon", "level", "raw_cov", "conformal_cov", "area_km2"} <= set(
        coverage.columns
    )
    assert len(coverage) == len(BASELINE_MODELS) * 3 * 2
    curve = pd.read_csv(out / "coverage_curve.csv")
    assert len(curve) == len(BASELINE_MODELS) * 3 * 10


def test_raw_coverage_only_for_models_with_covariance(evaluated) -> None:
    coverage = pd.read_csv(evaluated["out"] / "coverage.csv")
    raw = coverage.groupby("model")["raw_cov"].apply(lambda s: s.notna().all())
    assert raw["kalman"]
    assert not raw["cv"]


def test_bootstrap_has_intervals_and_reference_is_blank(evaluated) -> None:
    boot = pd.read_csv(evaluated["out"] / "bootstrap.csv")
    assert {"mean", "lo", "hi", "median_lo", "median_hi", "diff_vs_ref"} <= set(boot.columns)
    assert (boot["lo"] <= boot["mean"]).all() and (boot["mean"] <= boot["hi"]).all()
    ref = boot[boot["model"] == "cv"]
    assert ref["diff_vs_ref"].isna().all()
    stay = boot[boot["model"] == "stay_still"]
    assert (stay["diff_vs_ref"] > 0).all()


def test_sanity_json_has_four_checks(evaluated) -> None:
    sanity = json.loads((evaluated["out"] / "sanity.json").read_text(encoding="utf-8"))
    assert {"checks", "all_pass", "notes"} <= set(sanity)
    assert [c["id"] for c in sanity["checks"]] == [1, 2, 3, 4]
    for c in sanity["checks"]:
        assert c["status"] in {"PASS", "FAIL", "SKIP"}
        assert c["detail"]
    # Synthetic splits never share a vessel.
    assert sanity["checks"][3]["status"] == "PASS"


def test_meta_records_inputs(evaluated) -> None:
    meta = json.loads((evaluated["out"] / "meta.json").read_text(encoding="utf-8"))
    assert meta["n_test_vessels"] == 5
    assert meta["n_calib_vessels"] == 5
    assert len(meta["data_hash"]) == 12
    assert meta["models"] == [m["name"] for m in BASELINE_MODELS]


def test_sanity_flags_baseline_worse_than_stay_still() -> None:
    summary = pd.DataFrame(
        {
            "model": ["stay_still"] * 3 + ["cv"] * 3,
            "horizon": ["10", "20", "30"] * 2,
            "mean_err_m": [100.0, 200.0, 300.0, 150.0, 250.0, 350.0],
        }
    )
    coverage = pd.DataFrame(
        {
            "model": ["cv"] * 6,
            "horizon": ["10", "10", "20", "20", "30", "30"],
            "level": [0.5, 0.9] * 3,
            "conformal_cov": [0.5, 0.9] * 3,
        }
    )
    kinds = {"stay_still": "stay_still", "cv": "cv"}
    split_mmsi = {"train": np.array([1, 2]), "calib": np.array([3]), "test": np.array([4])}
    sanity = run.sanity_checks(summary, coverage, kinds, split_mmsi, kalman=None)
    status = {c["id"]: c["status"] for c in sanity["checks"]}
    assert status[1] == "FAIL"
    assert status[2] == "PASS"
    assert status[3] == "PASS"
    assert status[4] == "PASS"
    assert sanity["all_pass"] is False


def test_sanity_flags_shared_vessel_and_coverage_gap() -> None:
    # cv does not grow strictly from 10 to 20 minutes, so check 2 must fail.
    summary = pd.DataFrame(
        {
            "model": ["stay_still"] * 3 + ["cv"] * 3,
            "horizon": ["10", "20", "30"] * 2,
            "mean_err_m": [300.0, 400.0, 500.0, 100.0, 100.0, 200.0],
        }
    )
    coverage = pd.DataFrame(
        {
            "model": ["cv"] * 2,
            "horizon": ["10", "10"],
            "level": [0.5, 0.9],
            "conformal_cov": [0.30, 0.90],
        }
    )
    kinds = {"stay_still": "stay_still", "cv": "cv"}
    split_mmsi = {"train": np.array([1, 2]), "test": np.array([2, 4])}
    sanity = run.sanity_checks(summary, coverage, kinds, split_mmsi, kalman=None)
    status = {c["id"]: c["status"] for c in sanity["checks"]}
    assert status[2] == "FAIL"  # cv error does not grow with the horizon
    assert status[3] == "FAIL"  # 20 points off nominal at 50%
    assert status[4] == "FAIL"  # vessel 2 is in train and test


def test_resolve_config_rejects_bad_entries() -> None:
    with pytest.raises(ValueError):
        run.resolve_config({"models": [{"name": "Bad Name", "kind": "baseline", "baseline": "cv"}]})
    with pytest.raises(ValueError):
        run.resolve_config({"models": [{"name": "x", "kind": "run"}]})
    with pytest.raises(ValueError):
        run.resolve_config({"models": BASELINE_MODELS, "levels": [0.5, 0.8]})
    with pytest.raises(ValueError):
        run.resolve_config({"models": BASELINE_MODELS, "unknown_key": 1})


def test_coverage_table_keeps_the_aci_caveat_and_unbounded_share() -> None:
    make = _load_script("make_results_md")
    coverage = pd.DataFrame(
        {
            "model": ["cv_aci", "cv_aci"],
            "horizon": [10, 30],
            "level": [0.9, 0.9],
            "raw_cov": [np.nan, np.nan],
            "conformal_cov": [0.9, 0.9],
            "area_km2": [3.0, 100.0],
            "inf_share": [0.0, 0.0089],
        }
    )
    text = make.coverage_table(coverage)
    assert "For ACI rows, the area column is the mean over windows whose region is bounded" in text
    assert "It is at most 0.89% in every row" in text
    assert "ADR 0037" in text
    assert "Unbounded %" in text
    assert "| 0.89 |" in text


def test_results_markdown_is_generated_from_csvs(evaluated) -> None:
    make = _load_script("make_results_md")
    out_md = evaluated["root"] / "RESULTS.md"
    make.main(["--results", str(evaluated["out"]), "--out", str(out_md)])
    text = out_md.read_text(encoding="utf-8")
    assert "do not edit by hand" in text
    assert "## Headline" in text
    assert "## Coverage" in text
    assert "## Breakdown by ship group" in text
    assert "## Sanity checks" in text
    assert "`stay_still`" in text and "`kalman`" in text


def test_results_markdown_rerun_keeps_text_outside_the_blocks(evaluated) -> None:
    make = _load_script("make_results_md")
    out_md = evaluated["root"] / "RESULTS.md"
    args = ["--results", str(evaluated["out"]), "--out", str(out_md)]
    make.main(args)
    fresh = out_md.read_text(encoding="utf-8")
    ship = "<!-- BEGIN TABLE:results_breakdown_ship_group -->"
    with_note = fresh.replace(ship, "Hand note between blocks.\n\n" + ship)
    # Hand prose before the first block, between two blocks and after the last one is kept.
    # A generated section edited by hand is restored from the CSVs.
    edited = (
        "Hand intro.\n\n" + with_note.replace("## Coverage: raw Gaussian vs conformal", "STALE")
    ) + "Hand tail.\n"
    out_md.write_text(edited, encoding="utf-8")
    make.main(args)
    assert out_md.read_text(encoding="utf-8") == "Hand intro.\n\n" + with_note + "Hand tail.\n"


def test_evaluate_script_applies_overrides() -> None:
    script = _load_script("evaluate")
    cfg = {"bootstrap": {"n_boot": 1000, "seed": 0}, "energy_samples": 100}
    script.apply_override(cfg, "bootstrap.n_boot=10")
    script.apply_override(cfg, "energy_samples=0")
    script.apply_override(cfg, "out_dir=reports/results")
    assert cfg == {
        "bootstrap": {"n_boot": 10, "seed": 0},
        "energy_samples": 0,
        "out_dir": "reports/results",
    }
    with pytest.raises(SystemExit):
        script.apply_override(cfg, "missing.key=1")


def test_restrict_to_groups_keeps_matching_windows_in_every_array() -> None:
    arrays = {
        "Y": np.zeros((4, 3, 2)),
        "mmsi": np.array([1, 2, 3, 4]),
        "ship_group": np.array(["cargo", "passenger", "hsc", "passenger"], dtype=object),
        "horizon_m": np.arange(3),
    }
    out = run.restrict_to_groups(arrays, ["passenger", "hsc"])
    assert out["mmsi"].tolist() == [2, 3, 4]
    assert out["Y"].shape == (3, 3, 2)
    assert out["horizon_m"].tolist() == [0, 1, 2]  # not per-window: left as it is
    with pytest.raises(ValueError, match="no windows"):
        run.restrict_to_groups(arrays, ["fishing"])


def test_resolve_config_accepts_ship_groups_and_rejects_short_ensembles() -> None:
    cfg = run.resolve_config(
        {"models": BASELINE_MODELS, "ship_groups": ["passenger"], "reference_model": "cv"}
    )
    assert cfg["ship_groups"] == ["passenger"]
    with pytest.raises(ValueError, match="at least two run_dirs"):
        run.resolve_config(
            {
                "models": [{"name": "ens", "kind": "ensemble", "run_dirs": ["runs/a"]}],
                "reference_model": "ens",
            }
        )


def test_combine_ensemble_is_moment_matched_mixture() -> None:
    from aistraj.models.baselines import Prediction

    a = Prediction(mu=np.array([[[0.0, 0.0]]]), cov=np.array([[[[4.0, 0.0], [0.0, 4.0]]]]))
    b = Prediction(mu=np.array([[[2.0, 0.0]]]), cov=np.array([[[[4.0, 0.0], [0.0, 4.0]]]]))
    out = run.combine_ensemble([a, b])
    assert np.allclose(out.mu, [[[1.0, 0.0]]])
    # Mean member covariance 4 I plus the spread of the means: variance 1 along x, 0 along y.
    assert np.allclose(out.cov, [[[[5.0, 0.0], [0.0, 4.0]]]])
    assert np.allclose(run.combine_ensemble([a]).cov, a.cov)


@pytest.fixture(scope="module")
def evaluated_by_group(tmp_path_factory) -> dict:
    """The same synthetic run with ``coverage_by_group`` on (ADR 0029)."""
    root = tmp_path_factory.mktemp("eval_groups")
    data = _write_splits(root)
    cfg = _config(root, data)
    cfg["coverage_by_group"] = True
    result = run.evaluate(cfg, allow_dirty=True)
    return {"out": Path(result["out_dir"]), "meta": result["meta"]}


def test_coverage_by_group_is_written_only_when_enabled(evaluated, evaluated_by_group) -> None:
    assert not (evaluated["out"] / "coverage_by_group.csv").exists()
    assert (evaluated_by_group["out"] / "coverage_by_group.csv").exists()


def test_coverage_by_group_columns_and_interval_order(evaluated_by_group) -> None:
    frame = pd.read_csv(evaluated_by_group["out"] / "coverage_by_group.csv")
    assert list(frame.columns) == [
        "model",
        "level",
        "horizon",
        "group_kind",
        "group",
        "n_windows",
        "n_vessels",
        "coverage",
        "coverage_lo",
        "coverage_hi",
        "area_median_km2",
    ]
    assert set(frame["group_kind"]) == {"all", "ship_group", "speed_band", "manoeuvre"}
    assert set(frame["model"]) == {m["name"] for m in BASELINE_MODELS}
    assert (
        (frame["coverage_lo"] <= frame["coverage"]) & (frame["coverage"] <= frame["coverage_hi"])
    ).all()
    assert (frame["n_vessels"] <= frame["n_windows"]).all()
    assert (frame["area_median_km2"] > 0).all()


def test_group_sums_match_overall_coverage(evaluated, evaluated_by_group) -> None:
    """Windows in each group kind add up to the test set, and their weighted coverage
    reproduces the overall conformal coverage in coverage.csv."""
    groups = pd.read_csv(evaluated_by_group["out"] / "coverage_by_group.csv")
    overall = pd.read_csv(evaluated["out"] / "coverage.csv")
    n_test = evaluated_by_group["meta"]["n_test_windows"]
    for kind in ("ship_group", "manoeuvre"):
        # Every window has a label for these two kinds, so the groups must cover the test set.
        part = groups[groups["group_kind"] == kind]
        for (model, level, horizon), block in part.groupby(["model", "level", "horizon"]):
            assert block["n_windows"].sum() == n_test
            weighted = (block["n_windows"] * block["coverage"]).sum() / block["n_windows"].sum()
            row = overall[
                (overall["model"] == model)
                & (overall["level"] == level)
                & (overall["horizon"] == horizon)
            ]
            assert weighted == pytest.approx(float(row["conformal_cov"].iloc[0]), abs=1e-9)


def test_mondrian_variant_rows_and_fallback_table(tmp_path) -> None:
    data = _write_splits(tmp_path)
    cfg = _config(tmp_path, data)
    cfg["mondrian_by"] = "ship_group"
    cfg["mondrian_min_count"] = 3  # the synthetic calibration has 5 windows per vessel
    result = run.evaluate(cfg, allow_dirty=True)
    out = Path(result["out_dir"])
    coverage = pd.read_csv(out / "coverage.csv")
    names = set(coverage["model"])
    assert {f"{m['name']}_mondrian" for m in BASELINE_MODELS} <= names
    groups = pd.read_csv(out / "mondrian_groups.csv")
    assert set(groups["group_kind"]) == {"ship_group"}
    # Calibration has one ship group ("tanker") with many windows, so it is calibrated alone.
    tanker = groups[groups["group"] == "tanker"].iloc[0]
    assert not bool(tanker["global_fallback"])
    # Test windows are "passenger", which has no calibration windows: global fallback.
    passenger = groups[groups["group"] == "passenger"]
    assert passenger["global_fallback"].all() and (passenger["n_cal_windows"] == 0).all()
    # Sanity check 3 now covers the variants too.
    sanity = json.loads((out / "sanity.json").read_text(encoding="utf-8"))
    assert sanity["checks"][2]["id"] == 3


def test_aci_variant_rows_are_written(tmp_path) -> None:
    data = _write_splits(tmp_path)
    cfg = _config(tmp_path, data)
    cfg["aci"] = True
    cfg["aci_gamma"] = 0.01
    result = run.evaluate(cfg, allow_dirty=True)
    coverage = pd.read_csv(Path(result["out_dir"]) / "coverage.csv")
    aci = coverage[coverage["model"].str.endswith("_aci")]
    assert set(aci["model"]) == {f"{m['name']}_aci" for m in BASELINE_MODELS}
    # Two levels and three horizons per variant, as for the base models.
    assert len(aci) == len(BASELINE_MODELS) * 3 * 2
    assert aci["conformal_cov"].between(0.0, 1.0).all()
    assert result["meta"]["aci"] is True and result["meta"]["aci_gamma"] == 0.01


def test_eval_configs_resolve_and_flags_default_off() -> None:
    import yaml

    repo = Path(__file__).resolve().parents[1] / "configs"
    base = run.resolve_config(yaml.safe_load((repo / "eval.yaml").read_text(encoding="utf-8")))
    assert base["coverage_by_group"] is False
    assert base["mondrian_by"] is None
    assert base["aci"] is False

    v3 = run.resolve_config(
        yaml.safe_load((repo / "eval_main_v3.yaml").read_text(encoding="utf-8"))
    )
    assert v3["coverage_by_group"] is True
    assert v3["mondrian_by"] == "ship_group" and v3["mondrian_min_count"] == 200
    assert v3["aci"] is True and v3["aci_gamma"] == 0.005
    names = [m["name"] for m in v3["models"]]
    assert names == ["stay_still", "cv", "ctrv", "kalman", "gru", "lstm", "transformer"]


def _write_density(data: Path, shuffle: bool = False, drop_last: bool = False) -> None:
    """A density sidecar for the synthetic test split: one row per window, in split order.

    ``shuffle`` reverses the rows and ``drop_last`` removes one, to test the join's checks.
    """
    arrays = w.load_windows_npz(str(data / "test.npz"))
    n = len(arrays["Y"])
    bins = np.array(["low", "medium", "high"], dtype=object)[np.arange(n) % 3]
    frame = pd.DataFrame(
        {
            "mmsi": arrays["mmsi"],
            "t0": arrays["t0"],
            "n_1km": 0,
            "n_2nm": 0,
            "n_5km": np.arange(n) % 12,
            "nn_dist_m": 1000.0,
            "density_bin": bins,
        }
    )
    if shuffle:
        frame = frame.iloc[::-1]
    if drop_last:
        frame = frame.iloc[:-1]
    frame.to_parquet(data / "density_test.parquet", index=False)


@pytest.fixture(scope="module")
def evaluated_density(tmp_path_factory) -> dict:
    """The synthetic run with density_breakdown and coverage_by_group on (ADR 0030)."""
    root = tmp_path_factory.mktemp("eval_density")
    data = _write_splits(root)
    _write_density(data)
    cfg = _config(root, data)
    cfg["density_breakdown"] = True
    cfg["coverage_by_group"] = True
    result = run.evaluate(cfg, allow_dirty=True)
    return {"out": Path(result["out_dir"]), "meta": result["meta"]}


def test_density_breakdown_has_the_breakdown_columns(evaluated, evaluated_density) -> None:
    density = pd.read_csv(evaluated_density["out"] / "breakdown_density.csv")
    ship = pd.read_csv(evaluated["out"] / "breakdown_ship_group.csv")
    assert list(density.columns) == [c.replace("ship_group", "density_bin") for c in ship.columns]
    assert set(density["density_bin"]) == {"low", "medium", "high"}
    # Every test window has a bin, so each model's bins add up to the test set.
    n_test = evaluated_density["meta"]["n_test_windows"]
    assert (density.groupby("model")["count"].sum() == n_test).all()


def test_density_is_off_by_default(evaluated) -> None:
    assert not (evaluated["out"] / "breakdown_density.csv").exists()


def test_density_group_kind_in_coverage_by_group(evaluated_density) -> None:
    out = evaluated_density["out"]
    groups = pd.read_csv(out / "coverage_by_group.csv")
    assert set(groups["group_kind"]) == {
        "all",
        "ship_group",
        "speed_band",
        "manoeuvre",
        "density_bin",
    }
    part = groups[groups["group_kind"] == "density_bin"]
    n_test = evaluated_density["meta"]["n_test_windows"]
    for (_, _, _), block in part.groupby(["model", "level", "horizon"]):
        assert block["n_windows"].sum() == n_test
    everything = groups[groups["group_kind"] == "all"]
    assert (everything["n_windows"] == evaluated_density["meta"]["n_test_windows"]).all()


def test_density_join_raises_when_rows_are_reordered(tmp_path) -> None:
    data = _write_splits(tmp_path)
    _write_density(data, shuffle=True)
    cfg = _config(tmp_path, data)
    cfg["density_breakdown"] = True
    with pytest.raises(ValueError, match="row for row"):
        run.evaluate(cfg, allow_dirty=True)


def test_density_join_raises_when_row_counts_differ(tmp_path) -> None:
    data = _write_splits(tmp_path)
    _write_density(data, drop_last=True)
    test = w.load_windows_npz(str(data / "test.npz"))
    with pytest.raises(ValueError, match="rows"):
        run.load_density(data, test)


def test_density_join_raises_on_unknown_bin(tmp_path) -> None:
    data = _write_splits(tmp_path)
    _write_density(data)
    frame = pd.read_parquet(data / "density_test.parquet")
    frame.loc[0, "density_bin"] = "dense"
    frame.to_parquet(data / "density_test.parquet", index=False)
    test = w.load_windows_npz(str(data / "test.npz"))
    with pytest.raises(ValueError, match="density_bin must be one of"):
        run.load_density(data, test)


def test_default_config_writes_exactly_the_old_files(evaluated) -> None:
    """With the v4 keys absent, the outputs are the files of the v3 runner, nothing more."""
    out = evaluated["out"]
    actual = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    expected = {
        "summary.csv",
        "coverage.csv",
        "coverage_curve.csv",
        "breakdown_ship_group.csv",
        "breakdown_speed_band.csv",
        "breakdown_manoeuvre.csv",
        "bootstrap.csv",
        "per_window_errors.npz",
        "sanity.json",
        "meta.json",
    } | {f"calibrators/{m['name']}.json" for m in BASELINE_MODELS}
    assert actual == expected


def _flag_test_split(data: Path) -> np.ndarray:
    """Set the quality flags of the synthetic test split (ADR 0027). Returns ``flagged``."""
    arrays = w.load_windows_npz(str(data / "test.npz"))
    n = len(arrays["Y"])
    idx = np.arange(n)
    arrays["flag_jump"] = idx % 6 == 0
    arrays["flag_speed_mismatch"] = idx % 9 == 0
    arrays["flagged"] = arrays["flag_jump"] | arrays["flag_speed_mismatch"]
    w.save_windows_npz(str(data / "test.npz"), arrays)
    return np.asarray(arrays["flagged"], dtype=bool)


@pytest.fixture(scope="module")
def evaluated_flags(tmp_path_factory) -> dict:
    """A default run and a flag_variants run on the same splits (ADR 0027)."""
    root = tmp_path_factory.mktemp("eval_flags")
    data = _write_splits(root)
    flagged = _flag_test_split(data)
    base = run.evaluate(_config(root, data), allow_dirty=True)
    cfg = _config(root, data)
    cfg["out_dir"] = str(root / "out_flags")
    cfg["flag_variants"] = True
    result = run.evaluate(cfg, allow_dirty=True)
    return {
        "base": Path(base["out_dir"]),
        "out": Path(result["out_dir"]),
        "flagged": flagged,
    }


def test_flag_variant_outputs_only_when_enabled(evaluated_flags) -> None:
    assert not (evaluated_flags["base"] / "summary_unflagged.csv").exists()
    assert not (evaluated_flags["base"] / "flags.json").exists()
    assert (evaluated_flags["out"] / "summary_unflagged.csv").exists()
    assert (evaluated_flags["out"] / "flags.json").exists()


def test_unflagged_summary_counts_only_unflagged_windows(evaluated_flags) -> None:
    flagged = evaluated_flags["flagged"]
    assert 0 < flagged.sum() < flagged.size
    frame = pd.read_csv(evaluated_flags["out"] / "summary_unflagged.csv")
    assert set(frame["model"]) == {m["name"] for m in BASELINE_MODELS}
    assert (frame["n_windows"] == int((~flagged).sum())).all()
    assert list(frame.columns) == list(pd.read_csv(evaluated_flags["base"] / "summary.csv").columns)


def test_unflagged_mean_matches_per_window_errors(evaluated_flags) -> None:
    flagged = evaluated_flags["flagged"]
    errors = np.load(evaluated_flags["out"] / "per_window_errors.npz")
    frame = pd.read_csv(evaluated_flags["out"] / "summary_unflagged.csv")
    row = frame[(frame["model"] == "cv") & (frame["horizon"].astype(str) == "10")].iloc[0]
    assert row["mean_err_m"] == pytest.approx(float(errors["cv"][~flagged, 0].mean()))
    assert row["median_err_m"] == pytest.approx(float(np.median(errors["cv"][~flagged, 0])))


def test_calibration_is_not_refit_on_unflagged(evaluated_flags) -> None:
    """The conformal radii come from the full calib split, so they match the default run."""
    for model in BASELINE_MODELS:
        name = f"calibrators/{model['name']}.json"
        assert (evaluated_flags["out"] / name).read_text() == (
            evaluated_flags["base"] / name
        ).read_text()
    coverage_base = (evaluated_flags["base"] / "coverage.csv").read_text()
    assert (evaluated_flags["out"] / "coverage.csv").read_text() == coverage_base


def test_flags_json_counts_and_rates(evaluated_flags) -> None:
    flagged = evaluated_flags["flagged"]
    flags = json.loads((evaluated_flags["out"] / "flags.json").read_text(encoding="utf-8"))
    n = flagged.size
    assert flags["n_test_windows"] == n
    assert flags["n_unflagged_windows"] == int((~flagged).sum())
    assert flags["flagged"]["count"] == int(flagged.sum())
    assert flags["flagged"]["rate"] == pytest.approx(flagged.sum() / n)
    assert flags["flag_jump"]["count"] == int((np.arange(n) % 6 == 0).sum())
    assert flags["flag_speed_mismatch"]["rate"] == pytest.approx(
        int((np.arange(n) % 9 == 0).sum()) / n
    )


def test_robust_stats_match_numpy_and_a_hand_example() -> None:
    rng = np.random.default_rng(3)
    x = rng.gamma(2.0, 100.0, size=1000)
    stats = run.robust_stats(x)
    assert stats["n"] == 1000
    assert stats["mean"] == pytest.approx(x.mean())
    assert stats["median"] == pytest.approx(np.median(x))
    for key, q in (("p90", 90), ("p95", 95), ("p99", 99)):
        assert stats[key] == pytest.approx(np.percentile(x, q))
    # int(0.05 * 1000) = 50 values are cut from each tail.
    s = np.sort(x)
    assert stats["trimmed_mean_5pct"] == pytest.approx(s[50:-50].mean())
    # Hand example: 20 values, so one is cut from each end: the mean of 2..19 is 10.5.
    small = run.robust_stats(np.arange(1.0, 21.0))
    assert small["trimmed_mean_5pct"] == pytest.approx(10.5)
    assert small["median"] == pytest.approx(10.5) and small["p90"] == pytest.approx(18.1)


@pytest.fixture(scope="module")
def evaluated_robust(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("eval_robust")
    data = _write_splits(root)
    flagged = _flag_test_split(data)
    cfg = _config(root, data)
    cfg["robust_summary"] = True
    result = run.evaluate(cfg, allow_dirty=True)
    return {"out": Path(result["out_dir"]), "flagged": flagged}


def test_summary_robust_matches_per_window_errors(evaluated_robust) -> None:
    out = evaluated_robust["out"]
    flagged = evaluated_robust["flagged"]
    frame = pd.read_csv(out / "summary_robust.csv")
    assert list(frame.columns) == [
        "model",
        "horizon",
        "subset",
        "n",
        "mean",
        "median",
        "p90",
        "p95",
        "p99",
        "trimmed_mean_5pct",
    ]
    assert len(frame) == len(BASELINE_MODELS) * 3 * 2
    assert set(frame["subset"]) == {"all", "unflagged"}
    errors = np.load(out / "per_window_errors.npz")
    for model in BASELINE_MODELS:
        name = model["name"]
        for j, horizon in enumerate((10, 20, 30)):
            for subset, keep in (("all", np.ones_like(flagged)), ("unflagged", ~flagged)):
                row = frame[
                    (frame["model"] == name)
                    & (frame["horizon"] == horizon)
                    & (frame["subset"] == subset)
                ].iloc[0]
                x = errors[name][keep, j]
                assert row["n"] == x.size
                assert row["p95"] == pytest.approx(np.percentile(x, 95))
                assert row["median"] == pytest.approx(np.median(x))
                assert row["trimmed_mean_5pct"] == pytest.approx(
                    run.robust_stats(x)["trimmed_mean_5pct"]
                )


def test_skill_hand_example_and_reference_guard() -> None:
    # Four windows from three vessels. Window 1 has a reference error of 0.5 m, below the
    # 1 m guard, so it is dropped and counted.
    ref = np.array([10.0, 0.5, 20.0, 40.0])
    model = np.array([5.0, 0.2, 30.0, 20.0])
    per_window = {"cv": np.tile(ref[:, None], (1, 3)), "m": np.tile(model[:, None], (1, 3))}
    mmsi = np.array([1, 1, 2, 3])
    rows = run.skill_rows(per_window, "cv", {}, mmsi, n_boot=200, seed=0)
    assert {r["model"] for r in rows} == {"m"}
    first = next(r for r in rows if r["horizon"] == 10)
    assert first["segment_kind"] == "all" and first["segment"] == "all"
    assert first["n_windows"] == 3 and first["n_vessels"] == 3
    assert first["n_dropped_ref_below_1m"] == 1
    # Skill per kept window: 1 - 5/10 = 0.5, 1 - 30/20 = -0.5, 1 - 20/40 = 0.5.
    assert first["median_skill"] == pytest.approx(0.5)
    # Model error is better in 2 of the 3 kept windows.
    assert first["share_better"] == pytest.approx(2.0 / 3.0)
    assert first["share_better_lo"] <= first["share_better"] <= first["share_better_hi"]
    # Medians: model 20 m, reference 20 m.
    assert first["median_err_model_m"] == pytest.approx(20.0)
    assert first["median_err_ref_m"] == pytest.approx(20.0)
    assert first["median_diff_m"] == pytest.approx(0.0)
    assert set(rows[0]) >= {"model", "reference"} and rows[0]["reference"] == "cv"


def test_skill_empty_segment_is_nan_and_counted() -> None:
    ref = np.array([10.0, 20.0, 0.5, 0.2])
    model = np.array([5.0, 25.0, 1.0, 1.0])
    per_window = {"cv": np.tile(ref[:, None], (1, 3)), "m": np.tile(model[:, None], (1, 3))}
    labels = {"ship_group": np.array(["a", "a", "b", "b"], dtype=object)}
    rows = run.skill_rows(per_window, "cv", labels, np.array([1, 2, 3, 4]), n_boot=50, seed=0)
    b_rows = [r for r in rows if r["segment"] == "b" and r["horizon"] == 10]
    assert b_rows[0]["n_windows"] == 0 and b_rows[0]["n_dropped_ref_below_1m"] == 2
    assert np.isnan(b_rows[0]["median_skill"]) and np.isnan(b_rows[0]["share_better"])
    a_row = next(r for r in rows if r["segment"] == "a" and r["horizon"] == 10)
    assert a_row["n_windows"] == 2 and a_row["share_better"] == pytest.approx(0.5)


def test_skill_config_must_name_a_model() -> None:
    with pytest.raises(ValueError, match="skill_vs"):
        run.resolve_config({"models": BASELINE_MODELS, "skill_vs": "gru"})
    assert run.resolve_config({"models": BASELINE_MODELS, "skill_vs": "cv"})["skill_vs"] == "cv"


@pytest.fixture(scope="module")
def evaluated_skill(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("eval_skill")
    data = _write_splits(root)
    _write_density(data)
    cfg = _config(root, data)
    cfg["density_breakdown"] = True
    cfg["skill_vs"] = "cv"
    result = run.evaluate(cfg, allow_dirty=True)
    return {"out": Path(result["out_dir"]), "meta": result["meta"]}


def test_skill_csv_excludes_reference_and_covers_segments(evaluated_skill) -> None:
    frame = pd.read_csv(evaluated_skill["out"] / "skill.csv")
    assert set(frame["model"]) == {"stay_still", "ctrv", "kalman"}
    assert set(frame["reference"]) == {"cv"}
    assert set(frame["horizon"]) == {10, 20, 30}
    assert set(frame["segment_kind"]) == {"all", "manoeuvre", "density_bin", "ship_group"}
    # Each model and horizon has one "all" row, and its windows are the test windows less any
    # dropped for a reference error below 1 m.
    allrows = frame[frame["segment_kind"] == "all"]
    assert (allrows.groupby(["model", "horizon"]).size() == 1).all()
    n_test = evaluated_skill["meta"]["n_test_windows"]
    total = allrows["n_windows"] + allrows["n_dropped_ref_below_1m"]
    assert (total == n_test).all()
    assert (frame["share_better_lo"] <= frame["share_better"] + 1e-12).all()
    assert (frame["share_better"] <= frame["share_better_hi"] + 1e-12).all()


def test_vessel_v4_config_turns_on_every_new_key() -> None:
    import yaml

    repo = Path(__file__).resolve().parents[1] / "configs"
    cfg = run.resolve_config(
        yaml.safe_load((repo / "eval_vessel_v4.yaml").read_text(encoding="utf-8"))
    )
    assert cfg["data_dir"] == "data/processed/773ce47f2150/main"
    assert cfg["out_dir"] == "runs/eval_vessel_v4"
    assert cfg["kalman_params"] == "runs/kalman_vessel/kalman.json"
    assert cfg["threads"] == 4
    assert cfg["coverage_by_group"] is True and cfg["mondrian_by"] == "ship_group"
    assert cfg["aci"] is True and cfg["reference_model"] == "cv"
    assert cfg["density_breakdown"] is True
    assert cfg["flag_variants"] is True
    assert cfg["robust_summary"] is True
    assert cfg["skill_vs"] == "cv"
    names = [m["name"] for m in cfg["models"]]
    assert names == [
        "stay_still",
        "cv",
        "ctrv",
        "kalman",
        "gru",
        "lstm",
        "transformer",
        "tcn",
        "gru_mdn",
    ]
    run_dirs = [m["run_dir"] for m in cfg["models"] if m["kind"] == "run"]
    assert run_dirs == [
        "runs/v_gru_s0",
        "runs/v_lstm_s0",
        "runs/v_transformer_s0",
        "runs/v_tcn_s0",
        "runs/v_gru_mdn_s0",
    ]


def test_optional_report_sections_follow_the_csvs_present(
    evaluated, evaluated_skill, evaluated_robust
) -> None:
    make = _load_script("make_results_md")
    plain = make.build(evaluated["out"])
    assert "## Skill" not in plain
    assert "## Breakdown by density" not in plain
    assert "## Robust" not in plain and "## Quality flags" not in plain
    skill_text = make.build(evaluated_skill["out"])
    assert "## Skill against `cv` per segment" in skill_text
    assert "## Breakdown by density bin" in skill_text
    assert "## Sanity checks" in skill_text
    assert "## Robust" in make.build(evaluated_robust["out"])


def _transfer_train_npz(root: Path) -> Path:
    path = root / "train.npz"
    np.savez(
        path,
        mmsi=np.array([1, 1, 2, 3, 4]),
        ship_group=np.array(["cargo", "cargo", "tanker", "passenger", "hsc"]),
    )
    return path


def test_transfer_overlap_passes_on_disjoint_vessels(tmp_path) -> None:
    test = {"mmsi": np.array([5, 5]), "ship_group": np.array(["hsc", "hsc"])}
    run.assert_no_transfer_vessel_overlap(
        _transfer_train_npz(tmp_path), test, ["cargo", "tanker"], ["passenger", "hsc"]
    )


def test_transfer_overlap_raises_when_a_target_test_vessel_is_in_train(tmp_path) -> None:
    test = {"mmsi": np.array([3]), "ship_group": np.array(["passenger"])}
    with pytest.raises(ValueError, match="more than one split"):
        run.assert_no_transfer_vessel_overlap(
            _transfer_train_npz(tmp_path), test, ["cargo", "tanker"], ["passenger", "hsc"]
        )


def test_transfer_overlap_raises_when_a_source_train_vessel_is_in_target_test(tmp_path) -> None:
    test = {"mmsi": np.array([2]), "ship_group": np.array(["passenger"])}
    with pytest.raises(ValueError, match="more than one split"):
        run.assert_no_transfer_vessel_overlap(
            _transfer_train_npz(tmp_path), test, ["cargo", "tanker"], ["passenger", "hsc"]
        )


def test_resolve_config_rejects_source_groups_without_target_groups() -> None:
    with pytest.raises(ValueError, match="source_ship_groups needs ship_groups"):
        run.resolve_config(
            {
                "models": BASELINE_MODELS,
                "source_ship_groups": ["cargo", "tanker"],
                "reference_model": "cv",
            }
        )


def test_resolve_config_rejects_calib_groups_without_target_groups() -> None:
    with pytest.raises(ValueError, match="calib_ship_groups needs ship_groups"):
        run.resolve_config(
            {
                "models": BASELINE_MODELS,
                "calib_ship_groups": ["cargo", "passenger"],
                "reference_model": "cv",
            }
        )


def test_load_test_stacks_splits_and_drops_vessels_seen_in_train(tmp_path) -> None:
    # Shift test (ADR 0041): the listed splits are stacked, and a vessel that the train file
    # holds is dropped, so only vessels the train file never saw are evaluated.
    seen = [(211000100, 8.0, 30.0, 0.0, "Cargo"), (211000101, 9.0, 90.0, 0.1, "Cargo")]
    fresh = [(211000500, 10.0, 45.0, 0.0, "Tanker"), (211000501, 11.0, 200.0, 0.2, "Tanker")]
    calib = _split_arrays([fresh[0], seen[0]])
    test = _split_arrays([fresh[1], seen[1]])
    w.save_windows_npz(str(tmp_path / "train.npz"), _split_arrays(seen))
    w.save_windows_npz(str(tmp_path / "calib.npz"), calib)
    w.save_windows_npz(str(tmp_path / "test.npz"), test)
    unseen = run.load_test(tmp_path, ["calib", "test"], tmp_path / "train.npz")
    assert set(np.unique(unseen["mmsi"])) == {211000500, 211000501}
    expected = int((calib["mmsi"] == 211000500).sum() + (test["mmsi"] == 211000501).sum())
    assert len(unseen["Y"]) == expected
    everything = run.load_test(tmp_path, ["calib", "test"], None)
    assert len(everything["Y"]) == len(calib["Y"]) + len(test["Y"])


def test_resolve_config_rejects_unknown_test_split() -> None:
    with pytest.raises(ValueError, match="test_splits"):
        run.resolve_config({"models": BASELINE_MODELS, "test_splits": ["val"]})
