"""Tests for the data configuration and 1-minute voyage resampling."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from aistraj.config import DataConfig, config_hash, load_data_config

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
