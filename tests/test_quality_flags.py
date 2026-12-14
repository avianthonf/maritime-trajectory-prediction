"""Tests for the per-window quality flags (ADR 0027). Synthetic tracks and the sample; no network.

The flags mark windows and never drop them, so every test also checks the window count.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aistraj import geo
from aistraj.config import DataConfig, WindowConfig, config_hash, load_data_config
from aistraj.data import windows as w
from aistraj.data.clean import clean_pipeline
from aistraj.data.resample import resample_all

LAT0, LON0 = 56.0, 10.0
N_MIN = 121  # minutes 0..120, so 13 windows at stride 5 with a 30 + 30 minute span
KN = w.KN_TO_MS


def _track(n: int = N_MIN, sog_kn: float = 10.0, cog: float = 45.0) -> tuple[np.ndarray, ...]:
    """Constant-course track at ``sog_kn``, stepped point by point (as in test_windows)."""
    step_m = sog_kn * KN * 60.0
    a = np.radians(cog)
    lat = np.empty(n)
    lon = np.empty(n)
    lat[0], lon[0] = LAT0, LON0
    for k in range(1, n):
        lat[k], lon[k] = geo.local_to_latlon(
            step_m * np.sin(a), step_m * np.cos(a), lat[k - 1], lon[k - 1]
        )
    return lat, lon


def _frame(lat: np.ndarray, lon: np.ndarray, sog: np.ndarray, cog: float = 45.0) -> pd.DataFrame:
    n = len(lat)
    return pd.DataFrame(
        {
            "voyage_id": "v1",
            "mmsi": np.full(n, 211_000_001, dtype=np.int64),
            "ts": pd.date_range("2026-01-01", periods=n, freq="60s", tz="UTC"),
            "lat": np.asarray(lat, dtype=np.float64),
            "lon": np.asarray(lon, dtype=np.float64),
            "sog": np.asarray(sog, dtype=np.float64),
            "cog": np.full(n, cog),
            "ship_type": "Cargo",
            "width": 12.0,
            "length": 100.0,
            "name": "TEST",
        }
    )


def _windows(df: pd.DataFrame, **kwargs) -> dict[str, np.ndarray]:
    return w.make_windows(df, WindowConfig(), **kwargs)


def test_straight_track_has_no_flags() -> None:
    lat, lon = _track()
    out = _windows(_frame(lat, lon, np.full(N_MIN, 10.0)))
    assert len(out["mmsi"]) == 13
    for key in w.FLAG_KEYS:
        assert out[key].dtype == bool
        assert not out[key].any(), key


def test_position_jump_flags_only_the_windows_that_contain_it() -> None:
    lat, lon = _track()
    lat_jump = lat.copy()
    lat_jump[10:] += 0.1  # one step of about 11 km in 60 s, about 360 kn
    clean = _windows(_frame(lat, lon, np.full(N_MIN, 10.0)))
    jumped = _windows(_frame(lat_jump, lon, np.full(N_MIN, 10.0)))

    # Anchors 29 and 34 have the step 9 -> 10 inside their 60-minute span; no other does.
    assert len(jumped["mmsi"]) == len(clean["mmsi"]) == 13  # nothing dropped
    assert jumped["flag_jump"].sum() == 2
    assert jumped["t0"][jumped["flag_jump"]].tolist() == clean["t0"][:2].tolist()
    assert not jumped["flag_speed_mismatch"].any()
    assert jumped["flagged"].tolist() == jumped["flag_jump"].tolist()


def test_speed_mismatch_flags_every_window_when_sog_is_far_from_the_track() -> None:
    lat, lon = _track(sog_kn=10.0)
    out = _windows(_frame(lat, lon, np.full(N_MIN, 25.0)))  # reported 25 kn, implied 10 kn
    assert len(out["mmsi"]) == 13
    assert out["flag_speed_mismatch"].all()
    assert not out["flag_jump"].any()
    assert out["flagged"].all()


def test_speed_mismatch_below_threshold_is_not_flagged() -> None:
    lat, lon = _track(sog_kn=10.0)
    out = _windows(_frame(lat, lon, np.full(N_MIN, 18.0)))  # 8 kn apart, threshold 10
    assert not out["flag_speed_mismatch"].any()
    assert not out["flagged"].any()


def test_speed_mismatch_uses_the_window_median() -> None:
    # Ten of the 30 history points report 25 kn on a 10 kn track: the median gap is near zero.
    lat, lon = _track(n=32, sog_kn=10.0)
    sog = np.full(30, 10.0)
    sog[:10] = 25.0
    flags = w.quality_flags(
        lat[None, :30],
        lon[None, :30],
        sog[None, :],
        lat[None, 30:32],
        lon[None, 30:32],
        interval_s=60,
        implied_speed_max_kn=40.0,
        speed_mismatch_kn=10.0,
    )
    assert not flags["flag_speed_mismatch"][0]
    assert not flags["flagged"][0]


def test_quality_flags_on_a_single_step_jump_in_the_target() -> None:
    # Constant position for the history, then a 20 km step at the first target point.
    hist_lat = np.full((1, 4), 56.0)
    hist_lon = np.full((1, 4), 10.0)
    fut_lat = np.array([[56.18, 56.18]])
    fut_lon = np.full((1, 2), 10.0)
    flags = w.quality_flags(
        hist_lat,
        hist_lon,
        np.zeros((1, 4)),
        fut_lat,
        fut_lon,
        interval_s=60,
        implied_speed_max_kn=40.0,
        speed_mismatch_kn=10.0,
    )
    assert flags["flag_jump"].tolist() == [True]
    assert flags["flagged"].tolist() == [True]
    assert flags["flag_speed_mismatch"].tolist() == [False]


def test_quality_flags_respect_the_jump_limit() -> None:
    # A step of 10 kn is well inside a 40 kn limit and outside a 5 kn one.
    lat, lon = _track(n=5, sog_kn=10.0)
    args = dict(
        hist_lat=lat[None, :3],
        hist_lon=lon[None, :3],
        hist_sog=np.full((1, 3), 10.0),
        fut_lat=lat[None, 3:5],
        fut_lon=lon[None, 3:5],
        interval_s=60,
        speed_mismatch_kn=10.0,
    )
    assert not w.quality_flags(**args, implied_speed_max_kn=40.0)["flag_jump"][0]
    assert w.quality_flags(**args, implied_speed_max_kn=5.0)["flag_jump"][0]


def test_empty_frame_has_flag_arrays() -> None:
    out = w.make_windows(pd.DataFrame(columns=["voyage_id"]), WindowConfig())
    for key in w.FLAG_KEYS:
        assert out[key].shape == (0,)
        assert out[key].dtype == bool


def test_flags_round_trip_through_npz(tmp_path: Path) -> None:
    lat, lon = _track()
    lat_jump = lat.copy()
    lat_jump[10:] += 0.1
    out = _windows(_frame(lat_jump, lon, np.full(N_MIN, 10.0)))
    path = tmp_path / "w.npz"
    w.save_windows_npz(str(path), out)
    back = w.load_windows_npz(str(path))
    for key in w.FLAG_KEYS:
        assert back[key].dtype == bool
        assert back[key].tolist() == out[key].tolist()


def test_npz_without_flags_loads_with_all_flags_false(tmp_path: Path) -> None:
    # An archive written before ADR 0027 has no flag members.
    lat, lon = _track()
    out = _windows(_frame(lat, lon, np.full(N_MIN, 10.0)))
    legacy = {k: v for k, v in out.items() if k not in w.FLAG_KEYS}
    path = tmp_path / "old.npz"
    w.save_windows_npz(str(path), legacy)
    back = w.load_windows_npz(str(path))
    assert set(w.FLAG_KEYS) <= set(back)
    assert len(back["flagged"]) == len(back["mmsi"]) == 13
    for key in w.FLAG_KEYS:
        assert not back[key].any()


def test_speed_mismatch_threshold_is_part_of_the_hash_when_changed() -> None:
    base = load_data_config()
    assert config_hash(base) == "b8df54efb1b3"
    changed = dataclasses.replace(
        base, windows=dataclasses.replace(base.windows, speed_mismatch_kn=5.0)
    )
    assert config_hash(changed) != config_hash(base)


def test_sample_windows_have_consistent_flags(sample_canonical: pd.DataFrame) -> None:
    cfg: DataConfig = load_data_config()
    clean, _ = clean_pipeline(sample_canonical.copy(), cfg.clean)
    resampled = resample_all(clean, cfg.resample)
    out = w.make_windows(
        resampled,
        cfg.windows,
        interval_s=cfg.resample.interval_s,
        implied_speed_max_kn=cfg.clean.implied_speed_max_kn,
    )
    n = len(out["mmsi"])
    assert n > 0
    for key in w.FLAG_KEYS:
        assert out[key].shape == (n,) and out[key].dtype == bool
    np.testing.assert_array_equal(out["flagged"], out["flag_jump"] | out["flag_speed_mismatch"])
    # Cleaning already enforces the implied-speed limit on the fixes, so a jump on the
    # resampled grid should be rare. The sample must not be mostly flagged.
    assert out["flagged"].mean() < 0.5


@pytest.mark.parametrize(("threshold", "expect_flag"), [(5.0, True), (10.0, True), (15.0, False)])
def test_mismatch_threshold_decides_the_flag(threshold: float, expect_flag: bool) -> None:
    # Reported 22 kn on a 10 kn track is a 12 kn gap: flagged at 5 and 10 kn, not at 15 kn.
    lat, lon = _track(sog_kn=10.0)
    df = _frame(lat, lon, np.full(N_MIN, 22.0))
    out = w.make_windows(df, WindowConfig(speed_mismatch_kn=threshold))
    assert bool(out["flag_speed_mismatch"].all()) is expect_flag
    assert bool(out["flag_speed_mismatch"].any()) is expect_flag
