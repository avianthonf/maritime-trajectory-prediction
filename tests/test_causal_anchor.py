"""Tests for the causal anchor (ADR 0045): history and anchor never see a later fix."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from aistraj.config import DataConfig, ResampleConfig, config_hash, load_data_config
from aistraj.data.clean import EARTH_RADIUS_M, KN_PER_M_S
from aistraj.data.resample import CAUSAL_COLUMNS, OUTPUT_COLUMNS, resample_all

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
T0 = pd.Timestamp("2025-03-14 00:00:00", tz="UTC")
VESSEL = 219000002


def _rows(seconds, lats, lons, sog, cog):
    return [
        {
            "mmsi": VESSEL,
            "ts": T0 + pd.Timedelta(seconds=s),
            "lat": la,
            "lon": lo,
            "voyage_id": "v",
            "sog": sog,
            "cog": cog,
        }
        for s, la, lo in zip(seconds, lats, lons, strict=True)
    ]


def _resample(make_fixes, rows, causal: bool) -> pd.DataFrame:
    return resample_all(make_fixes(rows), ResampleConfig(interval_s=60, causal_anchor=causal))


def test_default_resample_output_has_no_causal_columns(make_fixes) -> None:
    rows = _rows([0, 30, 90], [56.0, 56.0, 56.0], [12.0, 12.001, 12.002], 10.0, 90.0)
    out = _resample(make_fixes, rows, causal=False)
    assert list(out.columns) == OUTPUT_COLUMNS


def test_causal_columns_ignore_a_later_fix(make_fixes) -> None:
    seconds = [0, 45, 90, 150, 240]
    lons = [12.0, 12.002, 12.004, 12.006, 12.008]
    base = _rows(seconds, [56.0] * 5, lons, 10.0, 90.0)
    moved = _rows(seconds, [56.0] * 5, lons[:3] + [12.05, lons[4]], 10.0, 90.0)
    a = _resample(make_fixes, base, causal=True)
    b = _resample(make_fixes, moved, causal=True)
    # grid 0, 60 and 120 s: the last fix at or before each is 0, 45 and 90 s, all unchanged
    before = a["ts"] <= T0 + pd.Timedelta(seconds=120)
    assert np.array_equal(
        a.loc[before, CAUSAL_COLUMNS].to_numpy(), b.loc[before, CAUSAL_COLUMNS].to_numpy()
    )


def test_interpolated_targets_still_use_the_later_fix(make_fixes) -> None:
    seconds = [0, 45, 90, 150, 240]
    lons = [12.0, 12.002, 12.004, 12.006, 12.008]
    base = _rows(seconds, [56.0] * 5, lons, 10.0, 90.0)
    moved = _rows(seconds, [56.0] * 5, lons[:3] + [12.05, lons[4]], 10.0, 90.0)
    a = _resample(make_fixes, base, causal=True)
    b = _resample(make_fixes, moved, causal=True)
    at_120 = a["ts"] == T0 + pd.Timedelta(seconds=120)
    assert not np.isclose(a.loc[at_120, "lon"].iloc[0], b.loc[at_120, "lon"].iloc[0])


def test_causal_position_is_dead_reckoned_from_the_last_fix(make_fixes) -> None:
    # 12 kn due east from the fix at 30 s; the grid point at 60 s is 30 s later.
    rows = _rows([0, 30, 90], [56.0, 56.0, 56.0], [12.0, 12.001, 12.002], 12.0, 90.0)
    out = _resample(make_fixes, rows, causal=True)
    at_60 = out.loc[out["ts"] == T0 + pd.Timedelta(seconds=60)].iloc[0]
    metres = 12.0 / KN_PER_M_S * 30.0
    dlon = np.degrees(metres / (EARTH_RADIUS_M * np.cos(np.radians(56.0))))
    # A great circle due east drifts south by millimetres, so allow about 0.1 m.
    assert abs(at_60["lat_c"] - 56.0) < 1e-6
    assert abs(at_60["lon_c"] - (12.001 + dlon)) < 1e-6
    assert abs(at_60["sog_c"] - 12.0) < 1e-9 and abs(at_60["cog_c"] - 90.0) < 1e-6


def test_causal_columns_are_finite_without_reported_speed_or_course(make_fixes) -> None:
    rows = _rows([0, 30, 90], [56.0, 56.0, 56.0], [12.0, 12.001, 12.002], np.nan, np.nan)
    out = _resample(make_fixes, rows, causal=True)
    assert np.isfinite(out[CAUSAL_COLUMNS].to_numpy()).all()
    # speed and course are derived from the fixes, so the position is dead-reckoned, not held
    at_60 = out.loc[out["ts"] == T0 + pd.Timedelta(seconds=60)].iloc[0]
    assert at_60["lon_c"] > 12.001


def test_causal_anchor_changes_the_hash_only_when_set() -> None:
    base = load_data_config(CONFIGS / "data_vessel.yaml")
    assert config_hash(base) == "773ce47f2150"
    on = replace(base, resample=replace(base.resample, causal_anchor=True))
    assert config_hash(on) != config_hash(base)
    off = replace(DataConfig(), resample=ResampleConfig(causal_anchor=False))
    assert config_hash(off) == config_hash(DataConfig())
