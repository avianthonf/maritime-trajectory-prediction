"""Tests for scripts/make_figures.py and aistraj.viz.report, on tiny synthetic results.

Nothing here reads the real runs or data. The synthetic results directory has a summary, a
coverage curve, breakdowns, bootstrap bounds, per-window errors, calibrators, a run's metrics.csv
and a small test.npz with straight, turning, slowing and random tracks.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aistraj.eval.conformal import ConformalCalibrator
from aistraj.models.baselines import constant_velocity
from aistraj.viz import report

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "make_figures.py"
N = 60
LAT0, LON0 = 56.0, 10.5
KN = 0.514444


def _track(heading0: float, speed_kn: float, rate_deg_min: float, ramp: float):
    """Local (x, y) metres for 30 history and 30 future minutes, anchor at the origin.

    ``ramp`` is the fraction of speed lost across the history (0 for steady speed).
    """
    t = np.arange(-29, 31)  # minutes from the anchor, 60 points
    j = np.arange(60)
    speed = speed_kn * KN * 60.0 * (1.0 - ramp * np.minimum(j, 29) / 29.0)  # metres per minute
    heading = np.radians(heading0 + rate_deg_min * t)
    dx = speed * np.sin(heading)
    dy = speed * np.cos(heading)
    x = np.cumsum(dx) - dx[0]
    y = np.cumsum(dy) - dy[0]
    x -= x[29]
    y -= y[29]
    return x, y


def _synthetic_test_set(n: int = N, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    hist_lat = np.zeros((n, 30))
    hist_lon = np.zeros((n, 30))
    fut_lat = np.zeros((n, 30))
    fut_lon = np.zeros((n, 30))
    sog0 = np.zeros(n)
    cog0 = np.zeros(n)
    for i in range(n):
        kind = i % 4
        speed = rng.uniform(10.0, 13.0)
        if kind == 0:  # straight, steady
            x, y = _track(45.0, speed, 0.0, 0.0)
        elif kind == 1:  # turning at 3 deg/min over the history
            x, y = _track(20.0, speed, 3.0, 0.0)
        elif kind == 2:  # slowing down over the history
            x, y = _track(120.0, speed, 0.0, 0.8)
        else:  # random small course drift
            x, y = _track(rng.uniform(0, 360), speed, rng.uniform(-0.3, 0.3), 0.0)
        sog0[i] = speed
        cog0[i] = 45.0
        hist_lat[i] = LAT0 + y[:30] / 110_574.0
        hist_lon[i] = LON0 + x[:30] / (111_320.0 * np.cos(np.radians(LAT0)))
        fut_lat[i] = LAT0 + y[30:] / 110_574.0
        fut_lon[i] = LON0 + x[30:] / (111_320.0 * np.cos(np.radians(LAT0)))
    lat0 = hist_lat[:, -1].copy()
    lon0 = hist_lon[:, -1].copy()
    X_seq = np.zeros((n, 30, 6), dtype=np.float32)
    X_seq[..., 2] = (sog0[:, None] / 10.0).astype(np.float32)
    X_seq[..., 4] = 1.0
    X_seq[..., 5] = ((29 - np.arange(30)) / 30.0).astype(np.float32)
    cv = constant_velocity(X_seq.astype(np.float64), sog0, T=30).mu
    Y = cv + rng.normal(0.0, 40.0, size=cv.shape)
    return {
        "X_seq": X_seq,
        "X_static": np.zeros((n, 10), dtype=np.float32),
        "Y": Y.astype(np.float32),
        "Y_cv": cv.astype(np.float32),
        "mmsi": np.repeat(np.arange(n // 2) + 219_000_000, 2),
        "voyage_id": np.array([f"219000{i // 20:03d}-{i // 20}" for i in range(n)]),
        "t0": (1_700_000_000_000_000_000 + np.arange(n) * 60_000_000_000).astype(np.int64),
        "lat0": lat0,
        "lon0": lon0,
        "cog0": cog0,
        "sog0": sog0,
        "ship_group": np.where(np.arange(n) % 2 == 0, "cargo", "fishing"),
        "future_lat": fut_lat,
        "future_lon": fut_lon,
        "hist_lat": hist_lat,
        "hist_lon": hist_lon,
    }


def _write_results(results: Path, data: dict[str, np.ndarray]) -> None:
    results.mkdir(parents=True)
    rng = np.random.default_rng(1)
    models = ["stay_still", "cv", "ctrv"]
    base = {"stay_still": 3000.0, "cv": 400.0, "ctrv": 500.0}
    rows, boot, cov = [], [], []
    for m in models:
        for h, mult in (("10", 1.0), ("20", 2.5), ("30", 4.0), ("ADE", 2.3)):
            mean = base[m] * mult
            rows.append({"model": m, "horizon": h, "n_windows": N, "mean_err_m": mean})
            boot.append(
                {"model": m, "horizon": h, "mean": mean, "lo": mean * 0.9, "hi": mean * 1.1}
            )
        for h in ("10", "20", "30"):
            for level in (0.1, 0.5, 0.9, 0.95):
                cov.append(
                    {
                        "model": m,
                        "horizon": h,
                        "level": level,
                        "raw_cov": np.nan,
                        "conformal_cov": level + rng.normal(0, 0.01),
                    }
                )
    pd.DataFrame(rows).to_csv(results / "summary.csv", index=False)
    pd.DataFrame(boot).to_csv(results / "bootstrap.csv", index=False)
    pd.DataFrame(cov).to_csv(results / "coverage_curve.csv", index=False)
    for key, col, values in (
        ("ship_group", "ship_group", ["cargo", "fishing"]),
        ("speed_band", "speed_band", ["10-15", "5-10"]),
        ("manoeuvre", "manoeuvre", ["straight", "manoeuvring"]),
    ):
        rows = []
        for m in models:
            for v in values:
                row = {"model": m, col: v, "count": 30, "vessels": 5}
                for h in (10, 20, 30):
                    row[f"mean_err_{h}_m"] = base[m] * h / 10.0
                    row[f"median_err_{h}_m"] = base[m] * h / 10.0
                rows.append(row)
        pd.DataFrame(rows).to_csv(results / f"breakdown_{key}.csv", index=False)
    errors = {
        m: np.abs(rng.normal(base[m], base[m] * 0.5, size=(N, 3))) + np.array([0, 0, 0.0])
        for m in models
    }
    np.savez_compressed(results / "per_window_errors.npz", mmsi=data["mmsi"], **errors)
    (results / "meta.json").write_text(json.dumps({"reference_model": "cv"}))

    cal_dir = results / "calibrators"
    cal_dir.mkdir()
    for m, cov_arg in (("stay_still", None), ("cv", None), ("ctrv", None)):
        mu = np.zeros((N, 30, 2)) if m == "stay_still" else data["Y_cv"].astype(float)
        cal = ConformalCalibrator(levels=(0.5, 0.9)).fit(mu, cov_arg, data["Y"].astype(float))
        (cal_dir / f"{m}.json").write_text(json.dumps(cal.to_dict()))


def _write_run(runs: Path) -> None:
    run = runs / "v_gru_s0"
    run.mkdir(parents=True)
    rows = []
    for epoch in range(5):
        rows.append(
            {
                "epoch": epoch,
                "train_loss": 30.0 - epoch,
                "val_nll": 15.0 - 0.1 * epoch,
                "val_ade": 900.0 - 60.0 * epoch,
                "best": int(epoch == 3),
            }
        )
    pd.DataFrame(rows).to_csv(run / "metrics.csv", index=False)
    (run / "summary.json").write_text("{}")
    # The VES-3 traisformer baseline is finished too, but the default glob must skip it.
    baseline = runs / "v_traisformer_s0"
    baseline.mkdir()
    pd.DataFrame(rows).to_csv(baseline / "metrics.csv", index=False)
    (baseline / "summary.json").write_text("{}")
    # A run that is still training has a metrics.csv but no summary.json: it must be skipped.
    still = runs / "v_transformer_s0"
    still.mkdir()
    pd.DataFrame(rows).to_csv(still / "metrics.csv", index=False)


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    base = tmp_path_factory.mktemp("figs")
    data = _synthetic_test_set()
    results = base / "results"
    _write_results(results, data)
    runs = base / "runs"
    runs.mkdir()
    _write_run(runs)
    data_dir = base / "data"
    data_dir.mkdir()
    np.savez(data_dir / "test.npz", **data)
    return {"base": base, "results": results, "runs": runs, "data_dir": data_dir, "data": data}


# -- unit tests -----------------------------------------------------------------------


def test_kinematics_recover_turn_and_slowdown():
    data = _synthetic_test_set()
    kin = report.window_kinematics(data)
    straight = np.arange(N) % 4 == 0
    turning = np.arange(N) % 4 == 1
    slowing = np.arange(N) % 4 == 2
    assert np.nanmax(np.abs(kin["turn_deg"][straight])) < 2.0
    assert np.all(np.abs(kin["turn_deg"][turning]) > 30.0)
    ratio = kin["speed_last_kn"] / kin["speed_first_kn"]
    assert np.all(ratio[slowing] < 0.5)
    assert np.all(np.abs(ratio[straight] - 1.0) < 0.05)


def test_select_cases_picks_each_rule_and_never_repeats():
    n = 8
    kin = {
        "turn_deg": np.array([0.0, 0.5, 0.0, 70.0, 1.0, 0.0, 0.2, 40.0]),
        "speed_first_kn": np.full(n, 10.0),
        "speed_last_kn": np.array([10.0, 10.0, 10.0, 10.0, 4.0, 9.8, 10.0, 10.0]),
        "mean_speed_kn": np.full(n, 10.0),
        "max_step_m_min": np.full(n, 200.0),
        "mean_speed_full_kn": np.full(n, 10.0),
        "net_disp_full_m": np.full(n, 900.0),
        "path_full_m": np.full(n, 1000.0),
        "sog_last_kn": np.full(n, 10.0),
        "pos_speed_last5_kn": np.full(n, 10.0),
    }
    kin["speed_last_kn"][6] = 10.2
    err = np.array([100.0, 400.0, 500.0, 300.0, 900.0, 200.0, 50.0, 800.0])
    chosen = report.select_cases(kin, err)
    # Straight candidates are 0, 1, 2, 5 and 6. Their 30-min error percentiles are 14, 57, 71,
    # 29 and 0, so the one closest to the median (57 %) is window 1.
    assert chosen["straight"].index == 1
    assert chosen["turn"].index == 3
    assert chosen["slowdown"].index == 4
    # Window 4 has the largest error but is taken by the slowdown rule, so the next one is 7.
    assert chosen["failure"].index == 7
    picked = [c.index for c in chosen.values() if c is not None]
    assert len(picked) == len(set(picked))


def test_select_cases_reports_none_when_no_window_fits():
    n = 3
    kin = {
        "turn_deg": np.zeros(n),
        "speed_first_kn": np.full(n, 2.0),
        "speed_last_kn": np.full(n, 2.0),
        "mean_speed_kn": np.full(n, 2.0),
        "max_step_m_min": np.full(n, 50.0),
        "mean_speed_full_kn": np.full(n, 2.0),
        "net_disp_full_m": np.full(n, 100.0),
        "path_full_m": np.full(n, 120.0),
        "sog_last_kn": np.full(n, 2.0),
        "pos_speed_last5_kn": np.full(n, 2.0),
    }
    chosen = report.select_cases(kin, np.array([1.0, 2.0, 3.0]))
    assert chosen["straight"] is None and chosen["turn"] is None
    assert chosen["slowdown"] is None
    assert chosen["failure"] is None


def test_coverage_table_averages_horizons_and_ci_merge():
    curve = pd.DataFrame(
        {
            "model": ["cv", "cv", "cv", "cv"],
            "horizon": ["10", "20", "10", "20"],
            "level": [0.5, 0.5, 0.9, 0.9],
            "conformal_cov": [0.4, 0.6, 0.8, 0.9],
        }
    )
    table = report.coverage_table(curve).sort_values("nominal")
    assert list(table["nominal"]) == [0.5, 0.9]
    assert np.allclose(table["empirical"], [0.5, 0.85])
    summary = pd.DataFrame({"model": ["cv"], "horizon": ["10"], "mean_err_m": [400.0]})
    boot = pd.DataFrame({"model": ["cv"], "horizon": ["10"], "lo": [380.0], "hi": [420.0]})
    merged = report.with_bootstrap_ci(summary, boot)
    assert merged["ci_lo_m"].iloc[0] == 380.0 and merged["ci_hi_m"].iloc[0] == 420.0


def test_pick_voyage_returns_time_ordered_subset():
    data = _synthetic_test_set()
    idx = report.pick_voyage(data, n_frames=5)
    assert len(idx) <= 5
    assert np.all(np.diff(data["t0"][idx]) > 0)


def _one_record() -> list[report.FigureRecord]:
    return [report.FigureRecord("error_vs_horizon.png", "Mean error at each horizon")]


def test_write_readme_keeps_hand_text_outside_the_markers(tmp_path):
    before = "# Report figures\n\nHand text, Göteborg included.\n\n"
    after = "\n## Notes\n\nA hand-written note that must survive.\n"
    stale = f"{report.AUTO_BEGIN}\n\nstale table\n{report.AUTO_END}"
    (tmp_path / "README.md").write_text(before + stale + after, encoding="utf-8")
    report.write_readme(tmp_path, _one_record(), [], "", None, "cmd", runs_line="Runs: 1.")
    text = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert text.startswith(before)
    assert text.endswith(after)
    assert "stale table" not in text
    assert "error_vs_horizon.png" in text and "Runs: 1." in text
    assert text.count(report.AUTO_BEGIN) == 1 and text.count(report.AUTO_END) == 1


def test_write_readme_appends_the_block_when_there_are_no_markers(tmp_path):
    hand = "# My figures\n\nNo markers in this file, Göteborg.\n"
    (tmp_path / "README.md").write_text(hand, encoding="utf-8")
    report.write_readme(tmp_path, _one_record(), [], "", None, "cmd")
    text = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert text.startswith(hand)
    appended = text[len(hand) :]
    assert appended.count(report.AUTO_BEGIN) == 1 and appended.count(report.AUTO_END) == 1
    assert "error_vs_horizon.png" in appended


def test_write_readme_refuses_a_file_with_one_marker(tmp_path):
    (tmp_path / "README.md").write_text(f"hand\n{report.AUTO_BEGIN}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        report.write_readme(tmp_path, _one_record(), [], "", None, "cmd")
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == f"hand\n{report.AUTO_BEGIN}\n"


HAND_TABLE = [
    "| File | Size (KB) | What it shows | Flags | Notes |",
    "|---|---:|---|---|---|",
    "| `skill_vs_cv.png` | 133 | Median skill against CV | `--skill` | hand note for skill |",
    "| `val_ade_curves.png` | 123 | Validation ADE per epoch | direct call (see above) "
    "| Legend shows run names, not model labels |",
]


def _hand_readme(out: Path) -> Path:
    text = (
        "# Report figures\n\nHand text.\n\n"
        + f"{report.AUTO_BEGIN}\n\nRuns: old line.\n\n"
        + "\n".join(HAND_TABLE)
        + f"\n{report.AUTO_END}\n\nTail text.\n"
    )
    (out / "README.md").write_text(text, encoding="utf-8")
    return out / "README.md"


def test_default_rebuild_keeps_rows_it_did_not_write_and_hand_notes(tmp_path):
    (tmp_path / "val_ade_curves.png").write_bytes(b"x" * 87_400)
    (tmp_path / "error_vs_horizon.png").write_bytes(b"x" * 75_900)
    readme = _hand_readme(tmp_path)
    records = [
        report.FigureRecord("error_vs_horizon.png", "Mean error", "none"),
        report.FigureRecord("val_ade_curves.png", "Validation ADE", "runs: v_gru_s0"),
    ]
    report.write_readme(tmp_path, records, [], "", None, "cmd", runs_line="Runs: new line.")
    lines = readme.read_text(encoding="utf-8").split("\n")
    assert HAND_TABLE[2] in lines  # a row this run did not write is kept byte for byte
    assert (
        "| `val_ade_curves.png` | 87 | Validation ADE per epoch | direct call (see above) "
        "| Legend shows run names, not model labels |" in lines
    )
    assert "Runs: new line." in lines and "Runs: old line." not in lines
    assert "Tail text." in readme.read_text(encoding="utf-8")
    assert "| File | Size (KB) | What it shows | Flags | Notes |" in lines
    # error_vs_horizon.png is not in the hand table yet, so it gets a row at the end of the table.
    end = lines.index(report.AUTO_END)
    assert lines[end - 1].startswith("| `error_vs_horizon.png` | 76 | Mean error |  | none |")


def test_rebuild_adds_a_row_for_a_new_file(tmp_path):
    (tmp_path / "new_figure.png").write_bytes(b"x" * 5_000)
    readme = _hand_readme(tmp_path)
    records = [report.FigureRecord("new_figure.png", "A new figure", "a note")]
    report.write_readme(tmp_path, records, [], "", None, "cmd", runs_line="Runs: 1.")
    lines = readme.read_text(encoding="utf-8").split("\n")
    end = lines.index(report.AUTO_END)
    assert lines[end - 1] == "| `new_figure.png` | 5 | A new figure |  | a note |"
    assert HAND_TABLE[3] in lines and HAND_TABLE[2] in lines


def test_rebuild_without_a_parseable_table_writes_the_generated_one(tmp_path):
    (tmp_path / "README.md").write_text(
        f"{report.AUTO_BEGIN}\n\nno table here\n{report.AUTO_END}\n", encoding="utf-8"
    )
    report.write_readme(tmp_path, _one_record(), [], "", None, "cmd")
    text = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "no table here" not in text
    assert "| File | Size (KB) | What it shows | Notes |" in text


# -- the script, end to end -----------------------------------------------------------


def _run_script(synthetic: dict, out: Path, extra: list[str] | None = None):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--results",
        str(synthetic["results"]),
        "--runs-glob",
        str(synthetic["runs"] / "v_*_s0"),
        "--curves-glob",
        str(synthetic["runs"] / "v_*_s*"),
        "--data-dir",
        str(synthetic["data_dir"]),
        "--out",
        str(out),
        "--map-out",
        str(out / "maps" / "cases.html"),
        "--space-time-out",
        str(out / "maps" / "trajectory_3d.html"),
        "--trips-out",
        str(out / "maps" / "trips.html"),
    ] + (extra or [])
    return subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT, timeout=600)


def test_script_writes_every_figure_under_the_size_limit(synthetic, tmp_path):
    out = tmp_path / "figures"
    proc = _run_script(synthetic, out)
    assert proc.returncode == 0, proc.stderr[-2000:]
    expected = [
        "error_vs_horizon.png",
        "coverage_vs_nominal.png",
        "error_cdf_10min.png",
        "error_cdf_20min.png",
        "error_cdf_30min.png",
        "error_by_ship_group.png",
        "error_by_speed_band.png",
        "error_by_manoeuvre.png",
        "val_ade_curves.png",
        "coverage_heatmap_test.png",
        "case_straight.png",
        "case_turn.png",
        "case_slowdown.png",
        "case_failure.png",
        "case_voyage.gif",
        "README.md",
    ]
    for name in expected:
        path = out / name
        assert path.is_file(), name
        if name.endswith((".png", ".gif")):
            assert path.stat().st_size < 1_000_000, name
    assert (out / "maps" / "cases.html").is_file()
    readme = (out / "README.md").read_text()
    for name in expected[:-1]:
        assert name in readme
    assert "scripts/make_figures.py" in readme
    assert "Case windows" in readme
    assert "attention_map.png" not in (out / "README.md").read_text()


def test_script_reports_skipped_attention_and_records_case_indices(synthetic, tmp_path):
    out = tmp_path / "figures2"
    proc = _run_script(synthetic, out, extra=["--no-map"])
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "no Transformer run model loaded: attention map skipped" in proc.stdout
    assert not (out / "attention_map.png").exists()
    assert not (out / "maps" / "cases.html").exists()
    readme = (out / "README.md").read_text()
    assert "| straight |" in readme and "| failure |" in readme


def test_script_runs_without_data_dir(synthetic, tmp_path):
    out = tmp_path / "figures3"
    env = dict(os.environ, OMP_NUM_THREADS="1")
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--results",
        str(synthetic["results"]),
        "--runs-glob",
        str(synthetic["runs"] / "v_*_s0"),
        "--curves-glob",
        str(synthetic["runs"] / "v_*_s*"),
        "--data-dir",
        str(tmp_path / "missing"),
        "--out",
        str(out),
        "--no-map",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert (out / "error_vs_horizon.png").is_file()
    assert not (out / "case_straight.png").exists()
    assert "data-based figures will be skipped" in proc.stdout


def test_unfinished_run_is_reported_and_not_plotted(synthetic, tmp_path):
    out = tmp_path / "figures4"
    proc = _run_script(synthetic, out, extra=["--no-map"])
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "v_transformer_s0 has no summary.json" in proc.stdout
    assert "v_traisformer_s0 skipped" in proc.stdout
    assert "runs (" in proc.stdout and "v_gru_s0" in proc.stdout
    assert "no Transformer run model loaded" in proc.stdout


def test_run_glob_picks_only_the_finished_v_runs(tmp_path):
    for name in ("v_gru_s0", "v_traisformer_s0", "main_gru"):
        run = tmp_path / name
        run.mkdir()
        (run / "metrics.csv").write_text("epoch,val_ade\n0,1.0\n")
        (run / "summary.json").write_text("{}")
    lines: list[str] = []
    picked = report.resolve_run_dirs(str(tmp_path / "v_*_s0"), log=lines.append)
    assert picked == [tmp_path / "v_gru_s0"]
    assert any("v_traisformer_s0 skipped" in line for line in lines)


def test_run_glob_orders_runs_by_figure_model_order(tmp_path):
    for model in ("gru_mdn", "tcn", "transformer", "lstm", "gru"):
        run = tmp_path / f"v_{model}_s0"
        run.mkdir()
        (run / "metrics.csv").write_text("epoch,val_ade\n0,1.0\n")
        (run / "summary.json").write_text("{}")
    names = [d.name for d in report.resolve_run_dirs(str(tmp_path / "v_*_s0"), log=lambda _: None)]
    assert names == ["v_gru_s0", "v_lstm_s0", "v_transformer_s0", "v_tcn_s0", "v_gru_mdn_s0"]


def test_turn_rule_skips_a_vessel_turning_on_the_spot():
    n = 3
    kin = {
        "turn_deg": np.array([80.0, 60.0, 0.0]),
        "speed_first_kn": np.full(n, 10.0),
        "speed_last_kn": np.full(n, 10.0),
        "mean_speed_kn": np.full(n, 10.0),
        "mean_speed_full_kn": np.full(n, 10.0),
        "max_step_m_min": np.full(n, 200.0),
        "net_disp_full_m": np.array([10.0, 900.0, 900.0]),
        "path_full_m": np.array([5000.0, 1000.0, 1000.0]),
        "sog_last_kn": np.full(n, 10.0),
        "pos_speed_last5_kn": np.full(n, 10.0),
    }
    chosen = report.select_cases(kin, np.array([1.0, 2.0, 3.0]))
    assert chosen["turn"].index == 1  # window 0 turns in place: large course change, no progress


def test_sog_mismatch_picks_fastest_window_with_stopped_report():
    n = 4
    kin = {
        "turn_deg": np.zeros(n),
        "speed_first_kn": np.full(n, 10.0),
        "speed_last_kn": np.full(n, 10.0),
        "mean_speed_kn": np.full(n, 10.0),
        "mean_speed_full_kn": np.full(n, 10.0),
        "max_step_m_min": np.full(n, 200.0),
        "net_disp_full_m": np.full(n, 900.0),
        "path_full_m": np.full(n, 1000.0),
        "sog_last_kn": np.array([0.5, 0.5, 9.0, 0.4]),
        "pos_speed_last5_kn": np.array([6.0, 9.0, 9.0, 0.2]),
    }
    mask = report.sog_mismatch_mask(kin)
    assert list(mask) == [True, True, False, False]
    choice = report.select_mismatch(kin, np.array([1.0, 2.0, 3.0, 4.0]))
    assert choice is not None and choice.index == 1 and choice.name == "sog_mismatch"


# -- defaults and the README table ----------------------------------------------------


def _load_script():
    spec = importlib.util.spec_from_file_location("make_figures", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _finished_run(run: Path) -> None:
    run.mkdir(parents=True)
    (run / "metrics.csv").write_text("epoch,val_ade\n0,1.0\n")
    (run / "summary.json").write_text("{}")


def test_no_arguments_selects_the_v5_runs_and_every_optional_figure(tmp_path, monkeypatch):
    for model in ("gru", "lstm", "transformer", "tcn", "gru_mdn"):
        _finished_run(tmp_path / "runs" / f"v_{model}_s0")
    _finished_run(tmp_path / "runs" / "v_traisformer_s0")
    monkeypatch.chdir(tmp_path)
    calls: list[dict] = []
    script = _load_script()
    monkeypatch.setattr(script, "build_report", lambda **kwargs: calls.append(kwargs) or [])

    assert script.main([]) == 0

    (kwargs,) = calls
    assert report.DEFAULT_RUNS_GLOB == "runs/v_*_s0" == kwargs["runs_glob"]
    assert [d.name for d in kwargs["run_dirs"]] == [
        "v_gru_s0",
        "v_lstm_s0",
        "v_transformer_s0",
        "v_tcn_s0",
        "v_gru_mdn_s0",
    ]
    assert kwargs["model_runs"] is None
    assert kwargs["extras"] == report.Extras(
        skill=True, density=True, spatial=True, case_studies=True, space_time=True, trips=True
    )


def test_no_flags_skip_their_figures(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls: list[dict] = []
    script = _load_script()
    monkeypatch.setattr(script, "build_report", lambda **kwargs: calls.append(kwargs) or [])

    script.main(["--no-skill", "--no-trips", "--no-case-studies"])

    (kwargs,) = calls
    assert kwargs["run_dirs"] == []
    assert kwargs["extras"].skill is False
    assert kwargs["extras"].trips is False
    assert kwargs["extras"].case_studies is False
    assert kwargs["extras"].density is True


def test_rebuild_matches_a_bare_file_cell_without_duplicating_the_row(tmp_path):
    (tmp_path / "error_vs_horizon.png").write_bytes(b"x" * 75_900)
    readme = tmp_path / "README.md"
    readme.write_text(
        f"{report.AUTO_BEGIN}\n\nRuns: old.\n\n"
        "| File | Size (KB) | What it shows | Notes |\n"
        "|---|---:|---|---|\n"
        "| error_vs_horizon.png | 1 | Hand title | keep me |\n"
        f"{report.AUTO_END}\n",
        encoding="utf-8",
    )
    records = [report.FigureRecord("error_vs_horizon.png", "Mean error", "none")]

    report.write_readme(tmp_path, records, [], "", None, "cmd", runs_line="Runs: new.")

    lines = readme.read_text(encoding="utf-8").split("\n")
    rows = [line for line in lines if "error_vs_horizon.png" in line]
    assert rows == ["| error_vs_horizon.png | 76 | Hand title | keep me |"]


def test_rebuild_refuses_a_row_with_the_wrong_cell_count(tmp_path):
    (tmp_path / "error_vs_horizon.png").write_bytes(b"x" * 75_900)
    (tmp_path / "README.md").write_text(
        f"{report.AUTO_BEGIN}\n\n"
        "| File | Size (KB) | What it shows | Notes |\n"
        "|---|---:|---|---|\n"
        "| `error_vs_horizon.png` | 1 | Hand title |\n"
        f"{report.AUTO_END}\n",
        encoding="utf-8",
    )
    records = [report.FigureRecord("error_vs_horizon.png", "Mean error", "none")]

    with pytest.raises(ValueError, match="has 3 cells, the header has 4"):
        report.write_readme(tmp_path, records, [], "", None, "cmd", runs_line="Runs: new.")
