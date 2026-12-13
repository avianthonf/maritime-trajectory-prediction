"""Tests for the data configuration and 1-minute voyage resampling."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from aistraj.config import CleanConfig, DataConfig, ResampleConfig, config_hash, load_data_config
from aistraj.data.clean import EARTH_RADIUS_M, KN_PER_M_S, clean_pipeline
from aistraj.data.resample import OUTPUT_COLUMNS, resample_all

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "data.yaml"


def test_yaml_matches_dataclass_defaults() -> None:
    assert load_data_config(CONFIG_PATH) == DataConfig()


def test_yaml_values_are_the_specified_ones() -> None:
    cfg = load_data_config(CONFIG_PATH)
    assert cfg.clean.keep_mobile_types == ("Class A",)
    assert cfg.clean.bbox.lat_min == 55.0 and cfg.clean.bbox.lon_max == 13.0
    assert cfg.clean.implied_speed_max_kn == 40.0
    assert cfg.clean.voyage_gap_min == 10 and cfg.clean.min_voyage_min == 60
    assert cfg.resample.interval_s == 60
    assert cfg.windows.eval_horizons_min == (10, 20, 30)
    assert cfg.split.vessel_frac.train == 0.70
    assert cfg.split.days.test == ("2024-03-23", "2024-03-28")
    assert cfg.split.pilot_days.val == ("2024-03-05", "2024-03-05")
    assert cfg.split.hash_salt == "aistraj"


def test_config_hash_is_stable_and_12_chars() -> None:
    cfg = load_data_config(CONFIG_PATH)
    assert config_hash(cfg) == config_hash(load_data_config(CONFIG_PATH))
    assert len(config_hash(cfg)) == 12


def test_config_hash_changes_when_any_value_changes() -> None:
    base = DataConfig()
    changed_clean = replace(base, clean=replace(base.clean, sog_max_valid_kn=40.0))
    changed_nested = replace(
        base,
        clean=replace(base.clean, bbox=replace(base.clean.bbox, lat_max=57.0)),
    )
    changed_split = replace(
        base,
        split=replace(base.split, hash_salt="other"),
    )
    hashes = {config_hash(base), config_hash(changed_clean), config_hash(changed_nested)}
    hashes.add(config_hash(changed_split))
    assert len(hashes) == 4


T0 = pd.Timestamp("2025-03-14 00:00:00", tz="UTC")  # on a whole minute, so the grid starts here
VESSEL = 219000001


def _at(seconds: float) -> pd.Timestamp:
    return T0 + pd.Timedelta(seconds=seconds)


def _cross_track_m(
    lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float, dlat: float, dlon: float
) -> np.ndarray:
    """Metres from each point to the line through (lat0, lon0) with direction (dlat, dlon)."""
    x = EARTH_RADIUS_M * np.cos(np.radians(lat0)) * np.radians(lon - lon0)
    y = EARTH_RADIUS_M * np.radians(lat - lat0)
    dx = EARTH_RADIUS_M * np.cos(np.radians(lat0)) * np.radians(dlon)
    dy = EARTH_RADIUS_M * np.radians(dlat)
    return np.abs(x * dy - y * dx) / np.hypot(dx, dy)


def test_irregular_straight_track_resamples_onto_the_line_at_60_s(make_fixes) -> None:
    lat0, lon0 = 56.0, 12.0
    dlat_per_s, dlon_per_s = 3e-5, 5e-5  # a straight line in lat/lon
    seconds = [0, 7, 19, 31, 58, 90, 121, 200, 257, 300]  # irregular sampling
    rows = [
        {
            "mmsi": VESSEL,
            "ts": _at(s),
            "lat": lat0 + dlat_per_s * s,
            "lon": lon0 + dlon_per_s * s,
            "voyage_id": f"{VESSEL}_0",
        }
        for s in seconds
    ]
    out = resample_all(make_fixes(rows), ResampleConfig(interval_s=60))
    assert len(out) == 6  # 0, 60, ..., 300 s
    assert (out["ts"].diff().dropna() == pd.Timedelta(seconds=60)).all()
    cross = _cross_track_m(
        out["lat"].to_numpy(), out["lon"].to_numpy(), lat0, lon0, dlat_per_s, dlon_per_s
    )
    assert cross.max() < 1.0
    expected_lat = lat0 + dlat_per_s * out["ts"].map(lambda t: (t - T0).total_seconds())
    assert np.abs(out["lat"].to_numpy() - expected_lat.to_numpy()).max() * 111_195 < 1.0


def test_cog_interpolates_across_north_without_flipping_to_south(make_fixes) -> None:
    rows = [
        {"mmsi": VESSEL, "ts": _at(0), "lat": 56.0, "lon": 12.0, "cog": 359.0, "voyage_id": "v"},
        {"mmsi": VESSEL, "ts": _at(120), "lat": 56.01, "lon": 12.0, "cog": 1.0, "voyage_id": "v"},
    ]
    out = resample_all(make_fixes(rows), ResampleConfig(interval_s=60))
    mid = out.loc[out["ts"] == _at(60), "cog"].iloc[0]
    assert min(abs(mid), abs(360.0 - mid)) < 1e-6


def test_static_columns_are_carried_forward(make_fixes) -> None:
    rows = [
        {
            "mmsi": VESSEL,
            "ts": _at(s),
            "lat": 56.0 + 1e-5 * s,
            "lon": 12.0,
            "voyage_id": f"{VESSEL}_0",
            "name": "SKAGEN FISHER",
            "ship_type": "Fishing",
            "width": 7.5,
            "length": 22.0,
        }
        for s in (0, 130, 250)
    ]
    out = resample_all(make_fixes(rows), ResampleConfig(interval_s=60))
    assert list(out.columns) == OUTPUT_COLUMNS
    assert (out["name"] == "SKAGEN FISHER").all()
    assert (out["ship_type"] == "Fishing").all()
    assert (out["width"] == 7.5).all() and (out["length"] == 22.0).all()
    assert (out["mmsi"] == VESSEL).all()
    assert (out["voyage_id"] == f"{VESSEL}_0").all()


def test_sog_and_cog_are_derived_from_positions_when_all_missing(make_fixes) -> None:
    # Due east at 0.001 deg of longitude per minute, with no SOG or COG reported.
    rows = [
        {
            "mmsi": VESSEL,
            "ts": _at(60 * i),
            "lat": 56.0,
            "lon": 12.0 + 0.001 * i,
            "voyage_id": "v",
            "sog": np.nan,
            "cog": np.nan,
        }
        for i in range(6)
    ]
    out = resample_all(make_fixes(rows), ResampleConfig(interval_s=60))
    metres_per_min = EARTH_RADIUS_M * np.cos(np.radians(56.0)) * np.radians(0.001)
    expected_kn = metres_per_min / 60.0 * KN_PER_M_S
    assert np.allclose(out["sog"].to_numpy()[1:], expected_kn, rtol=1e-3)
    assert np.allclose(out["cog"].to_numpy()[1:], 90.0, atol=1e-3)


def test_voyage_shorter_than_one_interval_gives_no_rows(make_fixes) -> None:
    rows = [
        {"mmsi": VESSEL, "ts": _at(5), "lat": 56.0, "lon": 12.0, "voyage_id": "v"},
        {"mmsi": VESSEL, "ts": _at(20), "lat": 56.0, "lon": 12.0, "voyage_id": "v"},
    ]
    assert resample_all(make_fixes(rows), ResampleConfig(interval_s=60)).empty


def test_resample_on_sample_gives_regular_grid_per_voyage(sample_canonical) -> None:
    clean, _ = clean_pipeline(sample_canonical, CleanConfig())
    out = resample_all(clean, ResampleConfig(interval_s=60))
    assert list(out.columns) == OUTPUT_COLUMNS
    assert set(out["voyage_id"]) == set(clean["voyage_id"])
    for _, group in out.groupby("voyage_id"):
        assert (group["ts"].diff().dropna() == pd.Timedelta(seconds=60)).all()
        assert (group["ts"].dt.second == 0).all()
    assert out[["lat", "lon"]].notna().all().all()
