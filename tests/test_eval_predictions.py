"""Tests for precomputed predictions (eval kind ``predictions``) and scripts/modal_predict.py.

The splits are the tiny synthetic tracks of ``test_evaluate``, so nothing here needs the
processed data or a GPU. The fake predictions.npz is built from the constant-velocity baseline,
which is what the real file would hold if the model predicted the CV forecast.
Nothing here contacts Modal.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from test_evaluate import _config, _write_splits

from aistraj.eval import run
from aistraj.eval.metrics import displacement_errors

REPO = Path(__file__).resolve().parents[1]
CV = {"name": "cv", "kind": "baseline", "baseline": "cv"}
MODAL_PREDICT = REPO / "scripts" / "modal_predict.py"
LEDGER = REPO / "docs" / "modal_costs.md"


def _write_predictions(
    path: Path,
    data: Path,
    best_step: dict[str, np.ndarray] | None = None,
    best_traj: dict[str, np.ndarray] | None = None,
) -> Path:
    """A predictions.npz in the layout modal_predict writes, built from the CV predictions.

    ``best_step`` and ``best_traj`` optionally replace the best-of-N errors, per split.
    """
    out: dict[str, Any] = {"n_samples": np.int64(16), "config_hash": np.asarray("abc")}
    for split in ("calib", "test"):
        arrays = run.load_split(data / f"{split}.npz")
        pred, _ = run.predict_model(CV, arrays)
        err = displacement_errors(pred.mu, arrays)
        n, T = arrays["Y"].shape[:2]
        out[f"{split}_mu"] = pred.mu.astype(np.float32)
        out[f"{split}_cov"] = np.broadcast_to(np.eye(2) * 25.0**2, (n, T, 2, 2)).astype(np.float32)
        out[f"{split}_best_step_err"] = (
            best_step[split] if best_step else (0.6 * err).astype(np.float32)
        )
        out[f"{split}_best_traj_err"] = (
            best_traj[split] if best_traj else (0.8 * err).astype(np.float32)
        )
        out[f"{split}_n"] = np.int64(n)
        out[f"{split}_y_sha1"] = np.asarray(run.y_sha1(arrays["Y"]))
        out[f"ms_per_window_{split}"] = np.float64(0.25)
    np.savez_compressed(path, **out)
    return path


def _entry(path: Path) -> dict[str, Any]:
    return {"name": "traisformer", "kind": "predictions", "path": str(path)}


@pytest.fixture
def splits(tmp_path) -> Path:
    return _write_splits(tmp_path)


@pytest.fixture
def stored(tmp_path, splits) -> Path:
    return _write_predictions(tmp_path / "predictions.npz", splits)


# ---------------------------------------------------------------------------
# predict_model on the stored arrays
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split_name", ["calib", "test"])
def test_predict_model_returns_the_stored_arrays(splits, stored, split_name) -> None:
    arrays = run.load_split(splits / f"{split_name}.npz")
    with pytest.warns(UserWarning, match="no run or config_hash given"):
        pred, ms = run.predict_model(_entry(stored), arrays)
    cv_pred, _ = run.predict_model(CV, arrays)
    # The file stores float32; predict_model returns them as float64.
    assert pred.mu.dtype == np.float64 and pred.cov.dtype == np.float64
    np.testing.assert_array_equal(pred.mu, cv_pred.mu.astype(np.float32).astype(np.float64))
    np.testing.assert_array_equal(
        pred.cov, np.broadcast_to(np.eye(2) * 25.0**2, pred.cov.shape).astype(np.float32)
    )
    assert ms == pytest.approx(0.25)


def test_mismatched_split_raises(splits, stored) -> None:
    test = run.load_split(splits / "test.npz")
    keep = np.arange(len(test["Y"])) != 0  # one row dropped
    dropped = run.take_windows(test, keep)
    with (
        pytest.warns(UserWarning, match="no run or config_hash given"),
        pytest.raises(ValueError, match="full, unmodified split"),
    ):
        run.predict_model(_entry(stored), dropped)


def _write_split_files(directory: Path, data: Path, config_hash: str = "abc") -> Path:
    """A run directory with one predictions_<split>.npz per split, as modal_predict writes them.

    The arrays are cut from the single-file layout, so both layouts hold the same numbers.
    """
    directory.mkdir(parents=True, exist_ok=True)
    single = dict(np.load(_write_predictions(directory / "_single.npz", data)))
    (directory / "_single.npz").unlink()
    for split in ("calib", "test"):
        part = {
            k: v for k, v in single.items() if k.startswith((f"{split}_", f"ms_per_window_{split}"))
        }
        part["n_samples"] = single["n_samples"]
        part["config_hash"] = np.asarray(config_hash)
        np.savez_compressed(directory / f"predictions_{split}.npz", **part)
    # A benchmark file with 64 windows must be ignored, not read as the test split.
    bench = {k: v[:64] if k.startswith("test_") and v.ndim else v for k, v in single.items()}
    bench["test_n"] = np.int64(64)
    np.savez_compressed(directory / "predictions_test_limit64.npz", **bench)
    return directory


def test_run_directory_entry_matches_the_single_file(splits, stored, tmp_path) -> None:
    directory = _write_split_files(tmp_path / "run", splits)
    for split_name in ("calib", "test"):
        arrays = run.load_split(splits / f"{split_name}.npz")
        with pytest.warns(UserWarning, match="no run or config_hash given"):
            from_file, _ = run.predict_model(_entry(stored), arrays)
            from_dir, _ = run.predict_model(_entry(directory), arrays)
        np.testing.assert_array_equal(from_dir.mu, from_file.mu)
        np.testing.assert_array_equal(from_dir.cov, from_file.cov)


def test_run_directory_ignores_benchmark_files(splits, tmp_path) -> None:
    directory = _write_split_files(tmp_path / "run", splits)
    files = [p.name for p in run.prediction_files(directory)]
    assert files == ["predictions_calib.npz", "predictions_test.npz"]


def test_empty_run_directory_is_refused(tmp_path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="predictions_<split>.npz"):
        run.prediction_files(empty)


def test_split_files_from_different_models_are_refused(splits, tmp_path) -> None:
    directory = tmp_path / "mixed"
    _write_split_files(directory, splits, config_hash="abc")
    np.savez_compressed(
        directory / "predictions_test.npz",
        **{
            **dict(np.load(directory / "predictions_test.npz")),
            "config_hash": np.asarray("other"),
        },
    )
    test = run.load_split(splits / "test.npz")
    with pytest.raises(ValueError, match="different models"):
        run.predict_model(_entry(directory), test)


def test_matching_config_hash_is_accepted(splits, stored) -> None:
    test = run.load_split(splits / "test.npz")
    pred, _ = run.predict_model({**_entry(stored), "config_hash": "abc"}, test)
    assert pred.mu.shape[0] == len(test["Y"])


def test_mismatched_config_hash_is_refused(splits, stored) -> None:
    test = run.load_split(splits / "test.npz")
    with pytest.raises(ValueError, match="made from config abc, not config_hash other"):
        run.predict_model({**_entry(stored), "config_hash": "other"}, test)


def test_run_summary_hash_is_checked(splits, stored, tmp_path) -> None:
    test = run.load_split(splits / "test.npz")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "summary.json").write_text(json.dumps({"config_hash": "abc"}), encoding="utf-8")
    run.predict_model({**_entry(stored), "run": str(run_dir)}, test)
    (run_dir / "summary.json").write_text(json.dumps({"config_hash": "xyz"}), encoding="utf-8")
    with pytest.raises(ValueError, match="not run xyz"):
        run.predict_model({**_entry(stored), "run": str(run_dir)}, test)


def test_entry_without_a_hash_warns_and_still_predicts(splits, stored) -> None:
    test = run.load_split(splits / "test.npz")
    with pytest.warns(UserWarning, match="config hash is not checked"):
        pred, _ = run.predict_model(_entry(stored), test)
    assert pred.mu.shape[0] == len(test["Y"])


def test_hash_cannot_be_checked_when_the_files_store_none(splits, stored, tmp_path) -> None:
    test = run.load_split(splits / "test.npz")
    with np.load(stored) as npz:
        no_hash = {k: npz[k] for k in npz.files if k != "config_hash"}
    path = tmp_path / "no_hash.npz"
    np.savez_compressed(path, **no_hash)
    with pytest.raises(ValueError, match="hold no config_hash"):
        run.predict_model({**_entry(path), "config_hash": "abc"}, test)


def test_y_sha1_is_sha1_of_float32_bytes(splits) -> None:
    Y = run.load_split(splits / "test.npz")["Y"]
    expected = hashlib.sha1(np.ascontiguousarray(Y, dtype=np.float32).tobytes()).hexdigest()
    assert run.y_sha1(Y) == expected
    assert run.y_sha1(Y[1:]) != expected


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_resolve_config_rejects_a_predictions_entry_without_path() -> None:
    with pytest.raises(ValueError, match="predictions entries need path"):
        run.resolve_config({"models": [CV, {"name": "traisformer", "kind": "predictions"}]})


def test_resolve_config_lists_predictions_among_the_kinds() -> None:
    with pytest.raises(ValueError, match="'predictions'"):
        run.resolve_config({"models": [{"name": "x", "kind": "nope"}]})


def test_resolve_config_accepts_a_predictions_entry(stored) -> None:
    cfg = run.resolve_config({"models": [CV, _entry(stored)]})
    assert [m["kind"] for m in cfg["models"]] == ["baseline", "predictions"]


def test_traisformer_eval_config_resolves_and_names_the_predictions() -> None:
    import yaml

    raw = yaml.safe_load((REPO / "configs" / "eval_traisformer.yaml").read_text(encoding="utf-8"))
    cfg = run.resolve_config(raw)
    kinds = {m["name"]: m["kind"] for m in cfg["models"]}
    assert kinds["traisformer"] == "predictions"
    assert cfg["out_dir"] == "runs/eval_traisformer"
    assert cfg["reference_model"] == "cv"


# ---------------------------------------------------------------------------
# Best-of-N oracle errors
# ---------------------------------------------------------------------------


def test_bestofn_rows_map_horizon_minutes_to_steps(splits, tmp_path) -> None:
    # Step k holds the value k, so the mean at horizon m must be HORIZON_STEPS[m] = m - 1.
    n = len(run.load_split(splits / "test.npz")["Y"])
    ramp = np.tile(np.arange(30, dtype=np.float32), (n, 1))
    path = _write_predictions(
        tmp_path / "p.npz",
        splits,
        best_step={"test": ramp, "calib": ramp},
        best_traj={"test": ramp * 2, "calib": ramp * 2},
    )
    test = run.load_split(splits / "test.npz")
    with pytest.warns(UserWarning, match="no run or config_hash given"):
        rows = run.bestofn_rows("traisformer", _entry(path), test)
    assert len(rows) == 6
    frame = pd.DataFrame(rows)
    assert list(frame.columns) == ["model", "variant", "horizon_min", "mean_m", "median_m", "n"]
    step = frame[(frame["variant"] == "best_step") & (frame["horizon_min"] == 20)].iloc[0]
    assert step["mean_m"] == pytest.approx(19.0)  # step index 19 is minute 20
    assert step["median_m"] == pytest.approx(19.0)
    traj = frame[(frame["variant"] == "best_traj") & (frame["horizon_min"] == 30)].iloc[0]
    assert traj["mean_m"] == pytest.approx(58.0)
    assert set(frame["n"]) == {n}


def test_bestofn_rows_empty_without_best_of_n_arrays(splits, tmp_path) -> None:
    path = tmp_path / "bare.npz"
    base = _write_predictions(tmp_path / "full.npz", splits)
    with np.load(base) as npz:
        keep = {k: npz[k] for k in npz.files if "best_" not in k}
    np.savez_compressed(path, **keep)
    test = run.load_split(splits / "test.npz")
    with pytest.warns(UserWarning, match="no run or config_hash given"):
        assert run.bestofn_rows("traisformer", _entry(path), test) == []


# ---------------------------------------------------------------------------
# evaluate() on the precomputed model
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def evaluated_with_predictions(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("eval_predictions")
    data = _write_splits(root)
    path = _write_predictions(root / "predictions.npz", data)
    cfg = _config(root, data)
    cfg["models"] = [CV, _entry(path)]
    with pytest.warns(UserWarning, match="no run or config_hash given"):
        result = run.evaluate(cfg, allow_dirty=True)
    return {"out": Path(result["out_dir"]), "data": data, "path": path}


def test_evaluate_writes_summary_bootstrap_and_bestofn(evaluated_with_predictions) -> None:
    out = evaluated_with_predictions["out"]
    for name in ("summary.csv", "coverage.csv", "bootstrap.csv", "bestofn.csv", "sanity.json"):
        assert (out / name).exists(), name
    bestofn = pd.read_csv(out / "bestofn.csv")
    assert set(bestofn["model"]) == {"traisformer"}
    assert set(bestofn["variant"]) == {"best_step", "best_traj"}
    assert set(bestofn["horizon_min"]) == {10, 20, 30}


def test_summary_labels_the_device_of_each_timing(evaluated_with_predictions) -> None:
    summary = pd.read_csv(evaluated_with_predictions["out"] / "summary.csv")
    by_model = summary.groupby("model")["inference_device"].agg(lambda s: set(s.dropna()))
    assert by_model["traisformer"] == {"gpu"}  # sampled on a Modal GPU
    assert by_model["cv"] == {"cpu"}


def test_inference_device_follows_where_each_kind_ran() -> None:
    assert run.inference_device({"name": "t", "kind": "predictions"}) == "gpu"
    assert run.inference_device({"name": "c", "kind": "baseline"}) == "cpu"


def test_predictions_ade_equals_cv_ade(evaluated_with_predictions) -> None:
    summary = pd.read_csv(evaluated_with_predictions["out"] / "summary.csv")
    ade = summary[summary["horizon"].astype(str) == "ADE"].set_index("model")["mean_err_m"]
    # The file holds float32 copies of the CV predictions, so they agree to float32 rounding.
    assert ade["traisformer"] == pytest.approx(ade["cv"], rel=1e-5, abs=1e-3)


def test_predictions_model_is_bootstrapped_against_cv(evaluated_with_predictions) -> None:
    boot = pd.read_csv(evaluated_with_predictions["out"] / "bootstrap.csv")
    row = boot[(boot["model"] == "traisformer") & (boot["horizon"] == 10)].iloc[0]
    assert abs(row["diff_vs_ref"]) < 1e-3
    assert row["diff_lo"] <= row["diff_vs_ref"] <= row["diff_hi"]


def test_bestofn_is_absent_without_a_predictions_model(tmp_path) -> None:
    data = _write_splits(tmp_path)
    run.evaluate(_config(tmp_path, data), allow_dirty=True)
    assert not (tmp_path / "out" / "bestofn.csv").exists()


def test_stale_bestofn_is_removed_when_no_predictions_model_runs(tmp_path) -> None:
    data = _write_splits(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "bestofn.csv").write_text("stale\n", encoding="utf-8")
    run.evaluate(_config(tmp_path, data), allow_dirty=True)
    assert not (out / "bestofn.csv").exists()


# ---------------------------------------------------------------------------
# scripts/modal_predict.py: pure helpers only
# ---------------------------------------------------------------------------

pytest.importorskip("modal")


def _load_modal_predict():
    name = "modal_predict_under_test"
    spec = importlib.util.spec_from_file_location(name, MODAL_PREDICT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mp = _load_modal_predict()

LEDGER_SAMPLE = """# Modal cost ledger

| Date | Run | GPU | Timeout | Estimate ($) | Actual ($) | Running total ($) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-14 | Smoke | T4 ($0.59/h) | 2 min | 0.02 | <0.01 | <0.01 | x |
| 2026-12-14 | Runs | T4 ($0.59/h) | 5 x 20 min | 0.98 | 0.33 | 0.35 | y |
"""


def test_sha1_helper_is_the_evaluators_hash(splits) -> None:
    Y = run.load_split(splits / "calib.npz")["Y"]
    assert mp.target_sha1(Y) == run.y_sha1(Y)


def test_output_keys_follow_the_naming_the_evaluator_reads(stored) -> None:
    keys = mp.output_keys("test")
    assert keys == [
        "test_mu",
        "test_cov",
        "test_best_step_err",
        "test_best_traj_err",
        "test_n",
        "test_y_sha1",
        "ms_per_window_test",
    ]
    with np.load(stored) as npz:
        assert {"calib_mu", "test_y_sha1", "test_best_traj_err"} <= set(npz.files)


def test_spent_and_remaining_budget_read_the_last_running_total() -> None:
    assert mp.spent_usd(LEDGER_SAMPLE) == pytest.approx(0.35)
    assert mp.remaining_budget_usd(LEDGER_SAMPLE) == pytest.approx(25.0 - 0.35)


def test_real_ledger_leaves_a_positive_budget() -> None:
    remaining = mp.remaining_budget_usd(LEDGER.read_text(encoding="utf-8"))
    assert 0.0 < remaining < mp.HARD_CAP_USD


def test_check_budget_refuses_an_estimate_above_what_is_left() -> None:
    mp.check_budget(0.59, 8.0)  # passes
    with pytest.raises(ValueError, match="left in the budget"):
        mp.check_budget(9.0, 8.0)


def test_estimate_is_price_times_hours() -> None:
    assert mp.estimate_cost_usd("T4", 60) == pytest.approx(0.59)
    assert mp.estimate_cost_usd("L4", 30) == pytest.approx(0.40)


@pytest.mark.parametrize("gpu", ["H100", "t4", ""])
def test_validate_gpu_refuses_unknown_types(gpu) -> None:
    with pytest.raises(ValueError):
        mp.validate_gpu(gpu)


def test_parse_splits_keeps_order_and_refuses_other_names() -> None:
    assert mp.parse_splits("calib,test") == ["calib", "test"]
    assert mp.parse_splits(" test , calib , test") == ["test", "calib"]
    with pytest.raises(ValueError):
        mp.parse_splits("train")
    with pytest.raises(ValueError):
        mp.parse_splits(" , ")


def test_validate_data_subdir_refuses_a_nested_path() -> None:
    assert mp.validate_data_subdir("vessel_773ce47f2150") == "vessel_773ce47f2150"
    with pytest.raises(ValueError):
        mp.validate_data_subdir("773ce47f2150/main")


def test_validate_n_samples_bounds() -> None:
    assert mp.validate_n_samples(16) == 16
    for bad in (0, 65, True):
        with pytest.raises(ValueError):
            mp.validate_n_samples(bad)


def test_output_path_is_one_file_per_split_under_the_run_directory() -> None:
    assert mp.output_path("v_traisformer_s0", "calib") == (
        "/runs/v_traisformer_s0/predictions_calib.npz"
    )
    assert mp.output_path("v_traisformer_s0", "test", limit=512) == (
        "/runs/v_traisformer_s0/predictions_test_limit512.npz"
    )
    with pytest.raises(ValueError):
        mp.output_path("../escape", "test")


def test_part_and_split_file_names_keep_the_limit_apart() -> None:
    assert mp.part_file_name("test", 3) == "predictions_test.part003.npz"
    assert mp.part_file_name("test", 3, limit=64) == "predictions_test_limit64.part003.npz"
    assert mp.split_file_name("calib") == "predictions_calib.npz"


def test_plan_chunks_covers_every_window_once() -> None:
    assert mp.plan_chunks(10, chunk=4) == [(0, 4), (4, 8), (8, 10)]
    assert mp.plan_chunks(8, chunk=4) == [(0, 4), (4, 8)]
    assert mp.plan_chunks(0, chunk=4) == []
    assert mp.CHUNK_WINDOWS == 16384
    with pytest.raises(ValueError):
        mp.plan_chunks(5, chunk=0)


def test_done_parts_ignore_other_splits_limits_and_temporary_files() -> None:
    names = [
        "predictions_test.part000.npz",
        "predictions_test.part002.npz",
        "predictions_test.part001.tmp.npz",  # a write that never finished
        "predictions_test_limit64.part000.npz",  # the benchmark's parts
        "predictions_calib.part000.npz",
        "predictions_test.npz",
    ]
    assert mp.done_part_indices(names, "test") == {0, 2}
    assert mp.done_part_indices(names, "test", limit=64) == {0}
    assert mp.pending_part_indices(4, {0, 2}) == [1, 3]
    assert not mp.is_split_complete(3, {0, 2})
    assert mp.is_split_complete(3, {0, 1, 2})


def test_slice_arrays_cuts_window_arrays_and_keeps_the_rest() -> None:
    arrays = {
        "Y": np.arange(10 * 3 * 2, dtype=np.float32).reshape(10, 3, 2),
        "mmsi": np.arange(10),
        "period": np.asarray(7),
    }
    part = mp.slice_arrays(arrays, 4, 8, n_total=10)
    np.testing.assert_array_equal(part["Y"], arrays["Y"][4:8])
    np.testing.assert_array_equal(part["mmsi"], np.arange(4, 8))
    assert int(part["period"]) == 7


def _part(n: int, ms: float, *, n_samples: int = 16, config_hash: str = "abc") -> dict:
    rng = np.random.default_rng(n)
    return {
        "mu": rng.normal(size=(n, 30, 2)).astype(np.float32),
        "cov": np.ones((n, 30, 2, 2), dtype=np.float32),
        "best_step_err": np.ones((n, 30), dtype=np.float32),
        "best_traj_err": np.full((n, 30), 2.0, dtype=np.float32),
        "n": np.int64(n),
        "ms_per_window": np.float64(ms),
        "n_samples": np.int64(n_samples),
        "config_hash": np.asarray(config_hash),
    }


def test_merge_parts_concatenates_and_weights_the_timing_by_windows() -> None:
    parts = [_part(3, 10.0), _part(1, 2.0)]
    merged = mp.merge_parts(parts, "test", "sha", n_samples=16, config_hash="abc")
    assert set(mp.output_keys("test")) <= set(merged)
    assert merged["test_mu"].shape == (4, 30, 2)
    np.testing.assert_array_equal(merged["test_mu"][3:], parts[1]["mu"])
    assert int(merged["test_n"]) == 4
    assert str(merged["test_y_sha1"]) == "sha"
    assert float(merged["ms_per_window_test"]) == pytest.approx((3 * 10.0 + 1 * 2.0) / 4)
    assert int(merged["n_samples"]) == 16 and str(merged["config_hash"]) == "abc"


def test_merge_parts_refuses_parts_from_another_model() -> None:
    with pytest.raises(ValueError, match="another model"):
        mp.merge_parts(
            [_part(2, 1.0), _part(2, 1.0, config_hash="other")],
            "test",
            "sha",
            n_samples=16,
            config_hash="abc",
        )
    with pytest.raises(ValueError, match="another model"):
        mp.merge_parts([_part(2, 1.0, n_samples=8)], "test", "sha", 16, "abc")


def test_stop_margin_leaves_three_minutes_before_the_timeout() -> None:
    assert mp.stop_after_seconds(60) == 57 * 60
    assert mp.STOP_MARGIN_MIN == 3
    with pytest.raises(ValueError):
        mp.stop_after_seconds(3)


@pytest.mark.parametrize("limit", [-1, True, 1.5])
def test_validate_limit_refuses_bad_values(limit) -> None:
    with pytest.raises(ValueError):
        mp.validate_limit(limit)
    assert mp.validate_limit(0) == 0 and mp.validate_limit(512) == 512


LEDGER_WITH_PENDING = """# Modal cost ledger

| Date | Run | GPU | Timeout | Estimate ($) | Actual ($) | Running total ($) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-14 | Smoke | T4 ($0.59/h) | 2 min | 0.02 | <0.01 | 0.35 | x |
| 2026-12-15 | Seed 0 | T4 ($0.59/h) | 240 min | 2.36 | (pending) | 0.35 | y |
| 2026-12-15 | Predict | T4 ($0.59/h) | 60 min | 0.59 | (pending) | 0.35 | z |
| 2026-12-15 | Done | T4 ($0.59/h) | 10 min | 0.10 | 0.05 | 0.40 | w |
"""


def test_pending_rows_are_held_back_from_the_remaining_budget() -> None:
    assert mp.spent_usd(LEDGER_WITH_PENDING) == pytest.approx(0.40)
    assert mp.pending_estimate_usd(LEDGER_WITH_PENDING) == pytest.approx(2.36 + 0.59)
    assert mp.remaining_budget_usd(LEDGER_WITH_PENDING) == pytest.approx(25.0 - 0.40 - 2.95)


def test_ledger_without_pending_rows_is_unchanged() -> None:
    assert mp.pending_estimate_usd(LEDGER_SAMPLE) == pytest.approx(0.0)
    assert mp.remaining_budget_usd(LEDGER_SAMPLE) == pytest.approx(25.0 - 0.35)
