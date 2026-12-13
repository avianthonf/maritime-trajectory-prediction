"""CI-safe tests for the demo app's helpers (aistraj.viz.demo). No browser, no real data.

Everything runs on synthetic windows and a tiny untrained checkpoint written to ``tmp_path``.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from aistraj.eval.conformal import ConformalCalibrator
from aistraj.geo import geodesic_m
from aistraj.train.loop import build_model_from_cfg
from aistraj.viz import demo

N_WINDOWS = 40
HORIZON = 30
GROUPS = ("cargo", "tanker")


def synthetic_set(n: int = N_WINDOWS) -> dict[str, np.ndarray]:
    """Windows that move at a speed from 1 to 20 kn on a fixed course (north, 0 degrees).

    The truth is the constant-velocity track, so the constant-velocity baseline is exact.
    """
    sog = np.linspace(1.0, 20.0, n)
    speed_ms = sog * 0.514444
    steps = np.arange(1, HORIZON + 1, dtype=np.float64) * 60.0
    Y = np.zeros((n, HORIZON, 2))
    Y[..., 0] = speed_ms[:, None] * steps[None, :]
    X_seq = np.zeros((n, 30, 6), dtype=np.float32)
    X_seq[..., 2] = sog[:, None] / 10.0  # SOG, scaled as in make_windows
    X_seq[..., 4] = 1.0  # relative course 0 degrees
    X_seq[..., 5] = np.linspace(1.0, 0.0, 30)[None, :]  # minutes before anchor / 30
    lat0 = np.full(n, 56.0)
    lon0 = np.full(n, 11.0)
    cog0 = np.zeros(n)
    future_lat = np.zeros((n, HORIZON))
    future_lon = np.zeros((n, HORIZON))
    for i in range(n):
        lat, lon = demo.to_latlon(Y[i], lat0[i], lon0[i], cog0[i])
        future_lat[i], future_lon[i] = lat, lon
    return {
        "X_seq": X_seq,
        "X_static": np.zeros((n, 10), dtype=np.float32),
        "Y": Y.astype(np.float32),
        "Y_cv": Y.astype(np.float32),
        "sog0": sog,
        "ship_group": np.array([GROUPS[i % 2] for i in range(n)]),
        "mmsi": np.arange(n, dtype=np.int64) + 200000000,
        "t0": np.full(n, 1711153800000000000, dtype=np.int64),
        "voyage_id": np.array([f"v{i}" for i in range(n)]),
        "lat0": lat0,
        "lon0": lon0,
        "cog0": cog0,
        "future_lat": future_lat,
        "future_lon": future_lon,
        "hist_lat": np.full((n, 30), 56.0),
        "hist_lon": np.full((n, 30), 11.0),
    }


def write_tiny_gru(run_dir) -> None:
    """Save an untrained two-layer GRU in the same layout as the trainer's best.pt."""
    cfg = {"model": {"name": "gru_seq2seq", "kwargs": {"hidden": 8, "layers": 1}}}
    model = build_model_from_cfg(cfg["model"])
    run_dir.mkdir(parents=True)
    torch.save({"cfg": cfg, "model": model.state_dict()}, run_dir / "best.pt")


# -- window selection ------------------------------------------------------------


@pytest.mark.parametrize(
    ("sog_kn", "band"),
    [(0.0, "slow"), (4.99, "slow"), (5.0, "medium"), (11.9, "medium"), (12.0, "fast")],
)
def test_speed_band_boundaries(sog_kn, band):
    assert demo.speed_band(sog_kn) == band


def test_speed_band_rejects_negative_speed():
    with pytest.raises(ValueError):
        demo.speed_band(-1.0)


def test_candidate_windows_filters_by_group_and_band():
    data = synthetic_set()
    got = demo.candidate_windows(data, ship_group="cargo", speed_band_name="fast")
    sog = data["sog0"]
    expected = np.flatnonzero((data["ship_group"] == "cargo") & (sog >= 12.0))
    np.testing.assert_array_equal(got, expected)
    assert got.size > 0


def test_candidate_windows_none_means_any():
    data = synthetic_set()
    np.testing.assert_array_equal(demo.candidate_windows(data), np.arange(N_WINDOWS))


def test_candidate_windows_rejects_unknown_band():
    with pytest.raises(ValueError):
        demo.candidate_windows(synthetic_set(), speed_band_name="warp")


def test_pick_window_by_index_and_range_check():
    data = synthetic_set()
    assert demo.pick_window(data, index=7) == 7
    with pytest.raises(IndexError):
        demo.pick_window(data, index=N_WINDOWS)
    with pytest.raises(IndexError):
        demo.pick_window(data, index=-1)


def test_pick_window_random_is_seeded_and_inside_the_filter():
    data = synthetic_set()
    first = demo.pick_window(data, seed=3, ship_group="tanker", speed_band_name="medium")
    again = demo.pick_window(data, seed=3, ship_group="tanker", speed_band_name="medium")
    assert first == again
    assert first in demo.candidate_windows(data, "tanker", "medium")


def test_pick_window_with_no_match_raises():
    data = synthetic_set()
    data["sog0"] = np.full(N_WINDOWS, 3.0)  # every window is slow
    with pytest.raises(ValueError):
        demo.pick_window(data, speed_band_name="fast")


def test_window_label_names_mmsi_group_and_utc_time():
    data = synthetic_set()
    label = demo.window_label(data, 0)
    assert "MMSI 200000000" in label
    assert "cargo" in label
    assert "2024-03-23T00:30" in label


# -- model loading and fallback --------------------------------------------------


def test_parse_run_dirs_splits_and_drops_blanks():
    assert demo.parse_run_dirs(" runs/a, runs/b,,runs/c ") == ["runs/a", "runs/b", "runs/c"]
    assert demo.parse_run_dirs("") == []
    assert demo.parse_run_dirs(None) == []


def test_missing_run_dirs_fall_back_to_baselines(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    report = demo.load_run_dirs([tmp_path / "does_not_exist", empty])
    assert report.run_models == {}
    assert report.kalman is None
    assert len(report.messages) == 2
    fc = demo.Forecasters(report.run_models, report.kalman)
    assert fc.keys == demo.BASELINE_KEYS


def test_corrupt_checkpoint_is_reported_not_raised(tmp_path):
    run_dir = tmp_path / "broken"
    run_dir.mkdir()
    (run_dir / "best.pt").write_bytes(b"not a checkpoint")
    report = demo.load_run_dirs([run_dir])
    assert report.run_models == {}
    assert any("could not load best.pt" in msg for msg in report.messages)


def test_kalman_json_is_used_when_present(tmp_path):
    run_dir = tmp_path / "kalman"
    run_dir.mkdir()
    params = {"model": "kalman_cv", "q": 0.02, "r": 50.0, "dt_s": 60.0}
    (run_dir / "kalman.json").write_text(json.dumps(params))
    report = demo.load_run_dirs([run_dir])
    assert report.kalman is not None
    assert report.kalman.q == pytest.approx(0.02)
    assert report.kalman.r == pytest.approx(50.0)
    assert report.kalman_source.endswith("kalman.json")
    assert report.run_models == {}


def test_tiny_checkpoint_loads_as_gru_and_duplicates_are_skipped(tmp_path):
    write_tiny_gru(tmp_path / "gru_a")
    write_tiny_gru(tmp_path / "gru_b")
    report = demo.load_run_dirs([tmp_path / "gru_a", tmp_path / "gru_b"])
    assert list(report.run_models) == ["gru"]
    assert any("already loaded" in msg for msg in report.messages)
    fc = demo.Forecasters(report.run_models)
    assert fc.keys == demo.BASELINE_KEYS + ("gru",)


def test_load_calibrators_round_trips(tmp_path):
    data = synthetic_set()
    fc = demo.Forecasters()
    cal = demo.fit_calibrator(fc, "cv", data, max_windows=N_WINDOWS)
    path = tmp_path / "calibrators.json"
    path.write_text(json.dumps({"cv": cal.to_dict()}))
    loaded = demo.load_calibrators(path)
    assert isinstance(loaded["cv"], ConformalCalibrator)
    assert loaded["cv"].score == "euclidean"


# -- forecasts and the case for the map -----------------------------------------


def test_stay_still_error_is_the_distance_travelled_from_the_anchor():
    data = synthetic_set()
    fc = demo.Forecasters()
    batch = fc.predict("stay_still", demo.subset(data, [5]))
    assert batch.mu.shape == (1, HORIZON, 2)
    assert np.all(batch.mu == 0.0)
    case = demo.build_case(data, 5, {"stay_still": batch})
    errors = demo.case_errors(case)["stay_still"]
    expected_10 = float(data["sog0"][5] * 0.514444 * 600.0)
    assert errors[10] == pytest.approx(expected_10, rel=1e-2)
    assert errors[30] > errors[20] > errors[10]


def test_constant_velocity_is_exact_on_synthetic_truth():
    data = synthetic_set()
    fc = demo.Forecasters()
    idx = 12
    batch = fc.predict("cv", demo.subset(data, [idx]))
    case = demo.build_case(data, idx, {"cv": batch})
    errors = demo.case_errors(case)["cv"]
    for horizon in (10, 20, 30):
        assert errors[horizon] < 1.0  # metres; the truth is a straight track


def test_to_latlon_moves_east_along_a_due_east_course():
    lat0, lon0 = 56.0, 11.0
    track = np.zeros((HORIZON, 2))
    track[:, 0] = 1000.0  # 1 km along the anchor course
    lat, lon = demo.to_latlon(track, lat0, lon0, cog0_deg=90.0)
    moved = float(geodesic_m(lat0, lon0, lat[-1], lon[-1]))
    assert moved == pytest.approx(1000.0, rel=1e-3)
    assert lon[-1] > lon0
    assert lat[-1] == pytest.approx(lat0, abs=1e-6)


def test_fit_calibrator_gives_regions_for_both_levels():
    data = synthetic_set()
    fc = demo.Forecasters()
    cal = demo.fit_calibrator(fc, "cv", data, max_windows=20)
    assert cal.score == "euclidean"
    assert cal.n_cal == 20
    batch = fc.predict("cv", demo.subset(data, [3]))
    case = demo.build_case(data, 3, {"cv": batch}, {"cv": cal})
    thresholds = case["predictions"]["cv"]["thresholds"]
    assert set(thresholds) == {0.5, 0.9}
    assert all(thr.shape == (HORIZON,) for thr in thresholds.values())


def test_build_case_without_calibrator_has_no_regions():
    data = synthetic_set()
    batch = demo.Forecasters().predict("cv", demo.subset(data, [0]))
    case = demo.build_case(data, 0, {"cv": batch})
    assert case["predictions"]["cv"]["thresholds"] == {}
    assert case["predictions"]["cv"]["cov"] is None


def test_case_renders_to_a_folium_map():
    from aistraj.viz.maps import build_forecast_map

    data = synthetic_set()
    fc = demo.Forecasters()
    batches = {key: fc.predict(key, demo.subset(data, [4])) for key in fc.keys}
    case = demo.build_case(data, 4, batches)
    folium_map = build_forecast_map([case], list(fc.keys))
    assert folium_map is not None
