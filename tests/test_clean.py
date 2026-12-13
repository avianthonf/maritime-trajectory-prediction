"""Tests for the AIS cleaning rules, voyage splitting and the full cleaning pipeline."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from aistraj.config import CleanConfig
from aistraj.data.clean import (
    clean_pipeline,
    deduplicate,
    drop_implied_speed_outliers,
    filter_mobile_type,
    filter_short_voyages,
    filter_valid_mmsi,
    filter_valid_positions,
    haversine_m,
    nan_invalid_kinematics,
    split_voyages,
)

CFG = CleanConfig()
T0 = "2025-03-14 00:00:00"
VESSEL = 219000001
MakeFixes = Callable[[Sequence[dict[str, Any]]], pd.DataFrame]


def _minutes(start: str, minutes: float) -> pd.Timestamp:
    return pd.Timestamp(start, tz="UTC") + pd.Timedelta(minutes=minutes)


def test_haversine_one_degree_of_latitude_is_about_111_km() -> None:
    d = haversine_m(np.array([56.0]), np.array([12.0]), np.array([57.0]), np.array([12.0]))
    assert abs(d[0] - 111_195) < 50


def test_filter_mobile_type_keeps_only_class_a(make_fixes: MakeFixes) -> None:
    df = make_fixes(
        [
            {"mmsi": VESSEL, "ts": T0, "lat": 56.0, "lon": 12.0},
            {"mmsi": VESSEL + 1, "ts": T0, "lat": 56.0, "lon": 12.0, "mobile_type": "Class B"},
            {
                "mmsi": 2190001,
                "ts": T0,
                "lat": 56.0,
                "lon": 12.0,
                "mobile_type": "Base Station",
            },
        ]
    )
    out = filter_mobile_type(df, CFG)
    assert out["mmsi"].tolist() == [VESSEL]


def test_filter_valid_mmsi_requires_nine_digits_and_allowed_first_digit(
    make_fixes: MakeFixes,
) -> None:
    mmsis = [VESSEL, 123, 999_999_999, 2_190_001, 100_000_000, 800_000_000, 700_000_000]
    df = make_fixes([{"mmsi": m, "ts": T0, "lat": 56.0, "lon": 12.0} for m in mmsis])
    kept = filter_valid_mmsi(df, CFG)["mmsi"].tolist()
    assert kept == [VESSEL, 700_000_000]


def test_filter_valid_positions_drops_sentinels_and_points_outside_box(
    make_fixes: MakeFixes,
) -> None:
    rows = [
        {"mmsi": VESSEL, "ts": T0, "lat": 56.0, "lon": 12.0},  # kept
        {"mmsi": VESSEL, "ts": T0, "lat": 91.0, "lon": 12.0},  # latitude out of range
        {"mmsi": VESSEL, "ts": T0, "lat": 56.0, "lon": 181.0},  # longitude out of range
        {"mmsi": VESSEL, "ts": T0, "lat": 0.0, "lon": 0.0},  # (0, 0) "no fix"
        {"mmsi": VESSEL, "ts": T0, "lat": np.nan, "lon": 12.0},  # not finite
        {"mmsi": VESSEL, "ts": T0, "lat": 54.9, "lon": 12.0},  # south of the box
        {"mmsi": VESSEL, "ts": T0, "lat": 56.0, "lon": 13.5},  # east of the box
    ]
    out = filter_valid_positions(make_fixes(rows), CFG)
    assert len(out) == 1
    assert out["lat"].iloc[0] == 56.0


def test_deduplicate_drops_exact_copies_and_keeps_first_per_timestamp(
    make_fixes: MakeFixes,
) -> None:
    rows = [
        {"mmsi": VESSEL, "ts": T0, "lat": 56.0, "lon": 12.0},
        {"mmsi": VESSEL, "ts": T0, "lat": 56.0, "lon": 12.0},  # exact copy
        {"mmsi": VESSEL, "ts": T0, "lat": 56.0005, "lon": 12.0},  # same (mmsi, ts), differs
        {"mmsi": VESSEL, "ts": "2025-03-14 00:01:00", "lat": 56.001, "lon": 12.0},
    ]
    out = deduplicate(make_fixes(rows), CFG)
    assert len(out) == 2
    assert out["lat"].tolist() == [56.0, 56.001]


def test_nan_invalid_kinematics_nulls_codes_without_dropping_rows(
    make_fixes: MakeFixes,
) -> None:
    rows = [
        {"mmsi": VESSEL, "ts": T0, "lat": 56.0, "lon": 12.0, "sog": 51.0},  # > 50 kn
        {"mmsi": VESSEL, "ts": T0, "lat": 56.0, "lon": 12.0, "sog": 50.0},  # limit itself
        {"mmsi": VESSEL, "ts": T0, "lat": 56.0, "lon": 12.0, "sog": 102.3},  # not available
        {"mmsi": VESSEL, "ts": T0, "lat": 56.0, "lon": 12.0, "cog": 360.0},  # not available
        {"mmsi": VESSEL, "ts": T0, "lat": 56.0, "lon": 12.0, "cog": 359.9},
        {"mmsi": VESSEL, "ts": T0, "lat": 56.0, "lon": 12.0, "heading": 511.0},
        {"mmsi": VESSEL, "ts": T0, "lat": 56.0, "lon": 12.0, "heading": 360.0},
        {"mmsi": VESSEL, "ts": T0, "lat": 56.0, "lon": 12.0, "heading": 359.0},
    ]
    out = nan_invalid_kinematics(make_fixes(rows), CFG)
    assert len(out) == len(rows)
    assert out["sog"].isna().tolist()[:3] == [True, False, True]
    assert out["cog"].isna().tolist()[3:5] == [True, False]
    assert out["heading"].isna().tolist()[5:] == [True, True, False]


def test_implied_speed_removes_single_spike_and_keeps_track_after_it(
    make_fixes: MakeFixes,
) -> None:
    # 20 km north at minute 1 is an off-track spike; minute 2 is back on the track.
    rows = [
        {"mmsi": VESSEL, "ts": _minutes(T0, 0), "lat": 56.0000, "lon": 12.0},
        {"mmsi": VESSEL, "ts": _minutes(T0, 1), "lat": 56.1800, "lon": 12.0},
        {"mmsi": VESSEL, "ts": _minutes(T0, 2), "lat": 56.0056, "lon": 12.0},
    ]
    out = drop_implied_speed_outliers(make_fixes(rows), CFG)
    assert out["ts"].tolist() == [_minutes(T0, 0), _minutes(T0, 2)]


def test_implied_speed_removes_outlier_at_start_of_track(make_fixes: MakeFixes) -> None:
    rows = [
        {"mmsi": VESSEL, "ts": _minutes(T0, 0), "lat": 56.1800, "lon": 12.0},  # spike first
        {"mmsi": VESSEL, "ts": _minutes(T0, 1), "lat": 56.0000, "lon": 12.0},
        {"mmsi": VESSEL, "ts": _minutes(T0, 2), "lat": 56.0028, "lon": 12.0},
        {"mmsi": VESSEL, "ts": _minutes(T0, 3), "lat": 56.0056, "lon": 12.0},
    ]
    out = drop_implied_speed_outliers(make_fixes(rows), CFG)
    assert out["ts"].tolist() == [_minutes(T0, 1), _minutes(T0, 2), _minutes(T0, 3)]


def test_split_voyages_starts_new_voyage_after_a_45_minute_gap(make_fixes: MakeFixes) -> None:
    rows = [{"mmsi": VESSEL, "ts": _minutes(T0, m), "lat": 56.0, "lon": 12.0} for m in range(3)]
    rows += [{"mmsi": VESSEL, "ts": _minutes(T0, 47), "lat": 56.0, "lon": 12.0}]
    out = split_voyages(make_fixes(rows), CFG)
    assert out["voyage_id"].tolist() == [f"{VESSEL}_0"] * 3 + [f"{VESSEL}_1"]


def test_split_voyages_gap_equal_to_limit_does_not_split(make_fixes: MakeFixes) -> None:
    rows = [
        {"mmsi": VESSEL, "ts": _minutes(T0, 0), "lat": 56.0, "lon": 12.0},
        {"mmsi": VESSEL, "ts": _minutes(T0, 10), "lat": 56.0, "lon": 12.0},
    ]
    out = split_voyages(make_fixes(rows), CFG)
    assert out["voyage_id"].nunique() == 1


def test_split_voyages_numbers_each_vessel_separately(make_fixes: MakeFixes) -> None:
    rows = [
        {"mmsi": VESSEL, "ts": _minutes(T0, 0), "lat": 56.0, "lon": 12.0},
        {"mmsi": VESSEL + 1, "ts": _minutes(T0, 0), "lat": 56.1, "lon": 12.1},
        {"mmsi": VESSEL + 1, "ts": _minutes(T0, 30), "lat": 56.1, "lon": 12.1},
    ]
    out = split_voyages(make_fixes(rows), CFG)
    # The second vessel has a 30-minute gap, so it gets a second voyage.
    # Numbering restarts for each MMSI.
    assert set(out["voyage_id"]) == {f"{VESSEL}_0", f"{VESSEL + 1}_0", f"{VESSEL + 1}_1"}


def test_filter_short_voyages_drops_59_minutes_and_keeps_61(make_fixes: MakeFixes) -> None:
    short = [{"mmsi": VESSEL, "ts": _minutes(T0, m), "lat": 56.0, "lon": 12.0} for m in (0, 59)]
    long_ = [{"mmsi": VESSEL + 1, "ts": _minutes(T0, m), "lat": 56.1, "lon": 12.1} for m in (0, 61)]
    df = make_fixes(short + long_)
    df["voyage_id"] = [f"{VESSEL}_0"] * 2 + [f"{VESSEL + 1}_0"] * 2
    out = filter_short_voyages(df, CFG)
    assert set(out["voyage_id"]) == {f"{VESSEL + 1}_0"}


def test_clean_pipeline_on_sample_removes_non_vessels_and_duplicates(
    sample_canonical: pd.DataFrame,
) -> None:
    clean, report = clean_pipeline(sample_canonical, CFG)
    assert set(clean["mobile_type"].astype(str)) == {"Class A"}
    assert not (clean["mmsi"] == 2_190_001).any()
    assert not clean.duplicated(["mmsi", "ts"]).any()
    # The ferry 219003003 is split by its 45-minute gap, but both pieces are under 60 minutes.
    assert set(clean["mmsi"]) == {219001001, 219002002, 219004004, 219005005}


def test_clean_pipeline_on_sample_report_sums_match(sample_canonical: pd.DataFrame) -> None:
    clean, report = clean_pipeline(sample_canonical, CFG)
    removing_steps = [
        "filter_mobile_type",
        "filter_valid_mmsi",
        "filter_valid_positions",
        "deduplicate",
        "drop_implied_speed_outliers",
        "filter_short_voyages",
    ]
    assert report["input_rows"] == len(sample_canonical)
    assert report["output_rows"] == len(clean)
    assert report["input_rows"] - sum(report[s] for s in removing_steps) == len(clean)
    assert report["voyages_kept"] == clean["voyage_id"].nunique()


def test_clean_pipeline_on_sample_removes_known_pitfalls(
    sample_canonical: pd.DataFrame,
) -> None:
    _, report = clean_pipeline(sample_canonical, CFG)
    assert report["filter_mobile_type"] == 345  # 341 Class B + 4 base station fixes
    assert report["filter_valid_mmsi"] == 59  # MMSIs 123 and 999999999
    assert report["filter_valid_positions"] == 1  # the lat 91 / lon 181 fix
    assert report["deduplicate"] == 3  # the three exact duplicates in the sample
    assert report["drop_implied_speed_outliers"] == 1  # one 0.18 deg (about 20 km) spike
    # 60 heading-511 rows in the raw file; 54 survive the earlier filters on Class A vessels.
    assert report["kinematics_nulled"]["heading"] == 54
    assert report["kinematics_nulled"]["cog"] == 13  # the COG 360 sentinel rows


def test_clean_pipeline_on_sample_splits_ferry_and_drops_short_pieces(
    sample_canonical: pd.DataFrame,
) -> None:
    # Apply the steps before voyage splitting by hand to see the ferry's 45-minute gap.
    df = filter_valid_mmsi(filter_mobile_type(sample_canonical, CFG), CFG)
    df = deduplicate(filter_valid_positions(df, CFG), CFG)
    df = drop_implied_speed_outliers(nan_invalid_kinematics(df, CFG), CFG)
    ferry = split_voyages(df, CFG).query("mmsi == 219003003")
    assert ferry["voyage_id"].nunique() == 2
    # Both pieces are about 20-25 minutes long, so both fall under the 60-minute minimum.
    clean, _ = clean_pipeline(sample_canonical, CFG)
    assert 219003003 not in set(clean["mmsi"])


def test_clean_pipeline_on_sample_leaves_no_implied_speed_above_limit(
    sample_canonical: pd.DataFrame,
) -> None:
    clean, _ = clean_pipeline(sample_canonical, CFG)
    ordered = clean.sort_values(["voyage_id", "ts"])
    same = ordered["voyage_id"].eq(ordered["voyage_id"].shift())
    dist = haversine_m(
        ordered["lat"].shift().to_numpy()[same.to_numpy()],
        ordered["lon"].shift().to_numpy()[same.to_numpy()],
        ordered["lat"].to_numpy()[same.to_numpy()],
        ordered["lon"].to_numpy()[same.to_numpy()],
    )
    dt = ordered["ts"].diff().dt.total_seconds().to_numpy()[same.to_numpy()]
    speed_kn = dist / dt * 3600.0 / 1852.0
    assert speed_kn.max() <= CFG.implied_speed_max_kn
