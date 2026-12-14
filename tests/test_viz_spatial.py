"""Tests for the spatial error and skill maps on synthetic windows (Agg backend, tmp_path)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from aistraj.viz import report, spatial, style  # noqa: E402

N = 240


def test_grid_summary_takes_cell_medians_and_applies_min_count():
    bbox = (10.0, 11.0, 55.0, 56.0)
    # 60 windows in the cell at (55.00, 10.00) with values 1..60, 5 windows in another cell.
    lat = np.concatenate([np.full(60, 55.01), np.full(5, 55.51)])
    lon = np.concatenate([np.full(60, 10.01), np.full(5, 10.51)])
    vals = np.concatenate([np.arange(1.0, 61.0), np.full(5, 9.0)])
    grid = spatial.grid_summary(lat, lon, vals, bbox, cell_deg=0.5, min_count=50)
    assert grid.value.shape == (2, 2)
    assert grid.value[0, 0] == pytest.approx(30.5)  # median of 1..60
    assert grid.count[0, 0] == 60
    assert np.isnan(grid.value[1, 1])  # 5 windows, below the minimum count
    assert grid.count[1, 1] == 5


def test_grid_summary_drops_points_outside_the_box_and_nonfinite_values():
    bbox = (10.0, 11.0, 55.0, 56.0)
    lat = np.array([55.2, 60.0, 55.2, 55.2])
    lon = np.array([10.2, 10.2, 10.2, 10.2])
    vals = np.array([5.0, 7.0, np.nan, 9.0])
    grid = spatial.grid_summary(lat, lon, vals, bbox, cell_deg=0.5, min_count=1)
    assert grid.count.sum() == 2
    assert grid.value[0, 0] == pytest.approx(7.0)


def test_spatial_maps_save_small_pngs(tmp_path):
    style.apply_style()
    rng = np.random.default_rng(3)
    lat = rng.uniform(55.1, 57.9, 4000)
    lon = rng.uniform(10.4, 12.9, 4000)
    err = rng.lognormal(np.log(800.0), 0.5, 4000)
    import matplotlib.pyplot as plt

    fig = spatial.error_map(lat, lon, err, min_count=20)
    assert style.savefig(fig, tmp_path / "e.png").stat().st_size < style.MAX_FIGURE_BYTES
    plt.close(fig)
    fig = spatial.skill_map(lat, lon, rng.normal(0.0, 0.2, 4000), min_count=20)
    assert style.savefig(fig, tmp_path / "s.png").stat().st_size < style.MAX_FIGURE_BYTES
    plt.close(fig)


def _synthetic_eval():
    rng = np.random.default_rng(0)
    cv = np.abs(rng.lognormal(np.log(300.0), 0.6, size=(N, 3)))
    per_window = {"cv": cv, "gru": cv * rng.uniform(0.6, 1.1, size=(N, 1))}
    mmsi = np.repeat(np.arange(24) + 219_000_000, N // 24)
    data = {
        "mmsi": mmsi,
        "Y": rng.normal(size=(N, 30, 2)),
        "sog0": rng.uniform(0, 15, N),
        "ship_group": np.where(np.arange(N) % 2 == 0, "cargo", "fishing"),
    }
    return {"per_window": per_window, "mmsi": mmsi, "data": data}


def test_spatial_figures_in_report_need_the_best_and_cv_errors(tmp_path):
    ev = _synthetic_eval()
    rng = np.random.default_rng(4)
    lat = rng.uniform(55.1, 57.9, N)
    lon = rng.uniform(10.4, 12.9, N)
    data = dict(ev["data"], lat0=lat, lon0=lon)
    outputs = report.EvalOutputs(
        summary=pd.DataFrame(),
        coverage_curve=pd.DataFrame(),
        breakdowns={},
        bootstrap=None,
        errors=ev["per_window"],
        mmsi=ev["mmsi"],
    )
    records: list[report.FigureRecord] = []
    report._spatial_figures(outputs, data, tmp_path, records, "gru", lambda m: None)
    assert sorted(r.file for r in records) == ["error_map_30min.png", "skill_map_30min.png"]
    messages: list[str] = []
    report._spatial_figures(outputs, data, tmp_path, [], None, messages.append)
    assert any("spatial maps skipped" in m for m in messages)
