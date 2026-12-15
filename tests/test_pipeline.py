"""Tests for aistraj.data.pipeline on the committed sample (no network).

The sample covers about 1.7 h of 2025-03-14. Each test copies it onto consecutive 2024-03
days, so the day ranges of a test config decide which split each day's windows fall in.
The split salt "s2" puts the three windowed sample vessels in train, val and test:
219001001 is train, 219002002 is val (its calibration half is val_es) and 219004004 is test.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aistraj.config import DataConfig, DateRanges, SplitConfig, config_hash, load_data_config
from aistraj.data import pipeline as pl
from aistraj.data.splits import WINDOW_SPLITS, vessel_group
from aistraj.data.windows import load_windows_npz, save_windows_npz

SALT = "s2"
TRAIN_VESSEL, VAL_VESSEL, TEST_VESSEL = 219001001, 219002002, 219004004
SAMPLE_DAYS = ("2024-03-06", "2024-03-07", "2024-03-08", "2024-03-09")


def _cfg() -> DataConfig:
    base = load_data_config()
    split = SplitConfig(
        vessel_frac=base.split.vessel_frac,
        hash_salt=SALT,
        pilot_days=DateRanges(
            train=("2024-03-06", "2024-03-06"),
            val=("2024-03-07", "2024-03-07"),
            test=("2024-03-08", "2024-03-08"),
        ),
        days=DateRanges(
            train=("2024-03-06", "2024-03-07"),
            val=("2024-03-08", "2024-03-08"),
            test=("2024-03-09", "2024-03-09"),
        ),
    )
    return dataclasses.replace(base, split=split)


@pytest.fixture
def cfg() -> DataConfig:
    return _cfg()


@pytest.fixture
def daily_dir(tmp_path: Path, sample_canonical: pd.DataFrame) -> Path:
    """One canonical day parquet per SAMPLE_DAYS entry, built from the sample."""
    out = tmp_path / "daily"
    out.mkdir()
    for day in SAMPLE_DAYS:
        shift = pd.Timestamp(day, tz="UTC") - sample_canonical["ts"].min()
        frame = sample_canonical.copy()
        frame["ts"] = (frame["ts"] + shift).astype("datetime64[ns, UTC]")
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), out / f"{day}.parquet")
    return out


def test_period_days_and_ranges_for_the_real_config() -> None:
    real = load_data_config()
    assert len(pl.period_days(real, "pilot")) == 7
    assert pl.period_days(real, "pilot")[0] == "2024-03-01"
    assert pl.period_days(real, "pilot")[-1] == "2024-03-07"
    assert len(pl.period_days(real, "main")) == 28
    assert set(pl.period_ranges(real, "pilot")) == {"train", "val", "test"}
    with pytest.raises(ValueError, match="unknown period"):
        pl.period_ranges(real, "weekly")


def test_build_day_writes_windows_labels_and_report(
    tmp_path: Path, cfg: DataConfig, daily_dir: Path
) -> None:
    cache = tmp_path / "cache"
    status = pl.build_day("2024-03-06", daily_dir / "2024-03-06.parquet", cfg, cache)

    assert status.cached is False
    assert status.windows > 0
    with np.load(cache / "2024-03-06.npz", allow_pickle=False) as z:
        keys = set(z.files)
        data = {k: z[k] for k in z.files}
    expected = {
        "X_seq",
        "X_static",
        "Y",
        "Y_cv",
        "mmsi",
        "voyage_id",
        "t0",
        "lat0",
        "lon0",
        "cog0",
        "sog0",
        "ship_group",
        "future_lat",
        "future_lon",
        "hist_lat",
        "hist_lon",
        "split__pilot",
        "split__main",
        *pl.FLAG_KEYS,
    }
    assert keys == expected
    n = status.windows
    assert data["X_seq"].shape == (n, 30, 6) and data["X_seq"].dtype == np.float32
    assert data["Y"].shape == (n, 30, 2)
    assert data["Y_cv"].shape == (n, 30, 2)
    assert data["X_static"].shape == (n, 10)
    assert all(v.startswith("2024-03-06/") for v in data["voyage_id"])

    report = json.loads((cache / "2024-03-06.json").read_text())
    assert report["windows"] == n
    assert report["clean_report"]["input_rows"] == 2433  # rows in the sample
    assert report["clean_report"]["voyages_kept"] >= 1
    assert set(report["labels"]["pilot"]) == set(WINDOW_SPLITS)


def test_labels_follow_day_ranges_and_vessel_groups(
    tmp_path: Path, cfg: DataConfig, daily_dir: Path
) -> None:
    cache = tmp_path / "cache"
    assert vessel_group(TRAIN_VESSEL, SALT) == "train"
    assert vessel_group(VAL_VESSEL, SALT) == "val"
    assert vessel_group(TEST_VESSEL, SALT) == "test"

    expected_group = {"2024-03-06": "train", "2024-03-07": "val", "2024-03-08": "test"}
    for day, group in expected_group.items():
        pl.build_day(day, daily_dir / f"{day}.parquet", cfg, cache)
        with np.load(cache / f"{day}.npz", allow_pickle=False) as z:
            labels, mmsi = z["split__pilot"], z["mmsi"]
        # Only the vessels of the group whose range contains this day are labelled.
        labelled = labels != "none"
        assert labelled.any()
        assert set(mmsi[labelled].tolist()) == {
            m for m in (TRAIN_VESSEL, VAL_VESSEL, TEST_VESSEL) if vessel_group(m, SALT) == group
        }
        # The validation group is split by a second hash into val_es and calib.
        assert set(labels[labelled].tolist()) <= {group, "val_es", "calib"}


def test_build_day_is_cached_and_not_recomputed(
    tmp_path: Path, cfg: DataConfig, daily_dir: Path
) -> None:
    cache = tmp_path / "cache"
    first = pl.build_day("2024-03-06", daily_dir / "2024-03-06.parquet", cfg, cache)
    npz_mtime = os.stat(cache / "2024-03-06.npz").st_mtime_ns
    (daily_dir / "2024-03-06.parquet").unlink()  # a recompute would now fail

    second = pl.build_day("2024-03-06", daily_dir / "2024-03-06.parquet", cfg, cache)

    assert second.cached is True
    assert second.windows == first.windows
    assert second.labels == first.labels
    assert os.stat(cache / "2024-03-06.npz").st_mtime_ns == npz_mtime


def test_cache_is_keyed_by_config_hash(tmp_path: Path, cfg: DataConfig) -> None:
    other = dataclasses.replace(cfg, windows=dataclasses.replace(cfg.windows, stride_min=10))
    a = pl.cache_dir(tmp_path, cfg)
    b = pl.cache_dir(tmp_path, other)
    assert a != b
    assert a.parent == b.parent == tmp_path / "windows"


def test_write_period_concatenates_and_preserves_counts(
    tmp_path: Path, cfg: DataConfig, daily_dir: Path
) -> None:
    cache = tmp_path / "cache"
    out = tmp_path / "out"
    for day in SAMPLE_DAYS:
        pl.build_day(day, daily_dir / f"{day}.parquet", cfg, cache)

    meta = pl.write_period(cache, list(SAMPLE_DAYS), cfg, "main", out)

    per_day = {}
    for day in SAMPLE_DAYS:
        with np.load(cache / f"{day}.npz", allow_pickle=False) as z:
            per_day[day] = {k: z[k] for k in z.files}
    for split in WINDOW_SPLITS:
        arrays = load_windows_npz(str(out / f"{split}.npz"))
        picked = [(day, per_day[day]["split__main"] == split) for day in SAMPLE_DAYS]
        expected_n = sum(int(mask.sum()) for _, mask in picked)
        assert len(arrays["mmsi"]) == expected_n
        assert meta["splits"][split]["windows"] == expected_n
        assert set(arrays) == set(per_day[SAMPLE_DAYS[0]]) - {"split__pilot", "split__main"}
        if expected_n:
            # Rows keep their day order and their contents.
            stacked = np.concatenate([per_day[d]["X_seq"][m] for d, m in picked])
            np.testing.assert_array_equal(arrays["X_seq"], stacked)
            np.testing.assert_array_equal(
                arrays["voyage_id"],
                np.concatenate([per_day[d]["voyage_id"][m] for d, m in picked]).astype(str),
            )

    # Train covers two days in the main period (06 and 07), so its counts add up across them.
    assert meta["splits"]["train"]["windows"] == sum(
        int((per_day[d]["split__main"] == "train").sum()) for d in ("2024-03-06", "2024-03-07")
    )
    assert meta["windows_total"] == sum(s["windows"] for s in meta["splits"].values())
    assert meta["leakage_check"] == "passed"
    assert meta["splits"]["train"]["vessels"] == 1
    assert meta["clean_totals"]["input_rows"] == 2433 * len(SAMPLE_DAYS)
    for split in ("train", "val_es", "calib", "test"):
        if meta["splits"][split]["windows"]:
            assert meta["splits"][split]["cv_error_mean_m"]["10min"] > 0
            assert meta["splits"][split]["cv_error_median_m"]["30min"] > 0
    assert json.loads((out / "meta.json").read_text())["config_hash"] == meta["config_hash"]


def test_write_period_refuses_a_vessel_in_two_splits(
    tmp_path: Path, cfg: DataConfig, daily_dir: Path
) -> None:
    cache = tmp_path / "cache"
    for day in ("2024-03-07", "2024-03-08"):
        pl.build_day(day, daily_dir / f"{day}.parquet", cfg, cache)
    # Put the validation vessel into train on the test day: now it is in two splits.
    path = cache / "2024-03-08.npz"
    arrays = load_windows_npz(str(path))
    labels = arrays["split__pilot"].copy()
    labels[arrays["mmsi"] == VAL_VESSEL] = "train"
    arrays["split__pilot"] = labels
    save_windows_npz(str(path), arrays)

    with pytest.raises(ValueError, match="more than one split"):
        pl.write_period(cache, ["2024-03-07", "2024-03-08"], cfg, "pilot", tmp_path / "out")
    assert not (tmp_path / "out" / "meta.json").exists()


def test_build_period_resumes_and_is_a_no_op_when_built(
    tmp_path: Path, cfg: DataConfig, daily_dir: Path
) -> None:
    interim = tmp_path / "interim"
    out_root = tmp_path / "processed"

    first = pl.build_period(daily_dir, cfg, "pilot", interim, out_root)
    assert first["status"] == "built"
    assert len(first["meta"]["days"]) == 3

    cache = pl.cache_dir(interim, cfg)
    json_mtimes = {p.name: p.stat().st_mtime_ns for p in cache.glob("*.json")}
    again = pl.build_period(daily_dir, cfg, "pilot", interim, out_root)
    assert again["status"] == "up-to-date"
    assert {p.name: p.stat().st_mtime_ns for p in cache.glob("*.json")} == json_mtimes


def test_build_period_reports_missing_days_and_writes_nothing(
    tmp_path: Path, cfg: DataConfig, daily_dir: Path
) -> None:
    (daily_dir / "2024-03-08.parquet").unlink()
    interim = tmp_path / "interim"
    out_root = tmp_path / "processed"

    result = pl.build_period(daily_dir, cfg, "pilot", interim, out_root)

    assert result["status"] == "incomplete"
    assert result["missing"] == ["2024-03-08"]
    assert not (pl.period_out_dir(out_root, cfg, "pilot") / "meta.json").exists()
    # The days that did finish stay cached for the next run.
    assert (pl.cache_dir(interim, cfg) / "2024-03-06.json").exists()


def test_sharded_day_equals_whole_day(tmp_path: Path, cfg: DataConfig, daily_dir: Path) -> None:
    """Cleaning and windowing are per vessel, so the shard count must not change the output."""
    path = daily_dir / "2024-03-06.parquet"
    pl.build_day("2024-03-06", path, cfg, tmp_path / "one", shards=1)
    pl.build_day("2024-03-06", path, cfg, tmp_path / "three", shards=3)

    one_npz = tmp_path / "one" / "2024-03-06.npz"
    three_npz = tmp_path / "three" / "2024-03-06.npz"
    with np.load(one_npz, allow_pickle=False) as a, np.load(three_npz, allow_pickle=False) as b:
        assert set(a.files) == set(b.files)
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    one = json.loads((tmp_path / "one" / "2024-03-06.json").read_text())
    three = json.loads((tmp_path / "three" / "2024-03-06.json").read_text())
    assert one["clean_report"] == three["clean_report"]
    assert one["labels"] == three["labels"]
    assert three["shards"] == 3


def test_empty_day_gives_empty_windows(tmp_path: Path, cfg: DataConfig, sample_canonical) -> None:
    path = tmp_path / "2024-03-06.parquet"
    pq.write_table(pa.Table.from_pandas(sample_canonical.iloc[:0], preserve_index=False), path)

    status = pl.build_day("2024-03-06", path, cfg, tmp_path / "cache")

    assert status.windows == 0
    assert status.labels["pilot"] == {s: 0 for s in WINDOW_SPLITS}
    with np.load(tmp_path / "cache" / "2024-03-06.npz", allow_pickle=False) as z:
        assert z["X_seq"].shape == (0, 30, 6)


def _vessel_cfg(cfg: DataConfig) -> DataConfig:
    return dataclasses.replace(cfg, split=dataclasses.replace(cfg.split, mode="vessel"))


def test_vessel_mode_labels_every_window_and_is_leak_free(
    tmp_path: Path, cfg: DataConfig, daily_dir: Path
) -> None:
    vcfg = _vessel_cfg(cfg)
    cache = tmp_path / "cache"
    for day in SAMPLE_DAYS:
        pl.build_day(day, daily_dir / f"{day}.parquet", vcfg, cache)
    days = list(SAMPLE_DAYS)
    out = tmp_path / "out"
    meta = pl.write_period(cache, days, vcfg, "main", out)

    total = 0
    for split in WINDOW_SPLITS:
        with np.load(out / f"{split}.npz", allow_pickle=False) as z:
            total += len(z["mmsi"])
    assert meta["windows_total"] == total > 0
    assert meta["leakage_check"] == "passed"
    # vessel mode never produces "none": every window of the sample is in a split
    with np.load(cache / f"{days[0]}.npz", allow_pickle=False) as z:
        labels = z["split__main"]
    assert set(labels.tolist()) <= set(WINDOW_SPLITS)


def test_vessel_mode_ignores_date_ranges(tmp_path: Path, cfg: DataConfig, daily_dir: Path) -> None:
    # Move every date range to 2000: vessel mode must give the same labels as before.
    vcfg = _vessel_cfg(cfg)
    far = DateRanges(
        train=("2000-01-01", "2000-01-02"),
        val=("2000-01-03", "2000-01-03"),
        test=("2000-01-04", "2000-01-04"),
    )
    moved = dataclasses.replace(
        vcfg, split=dataclasses.replace(vcfg.split, days=far, pilot_days=far)
    )
    day = SAMPLE_DAYS[0]
    a = pl.build_day(day, daily_dir / f"{day}.parquet", vcfg, tmp_path / "a")
    b = pl.build_day(day, daily_dir / f"{day}.parquet", moved, tmp_path / "b")
    with np.load(tmp_path / "a" / f"{day}.npz") as za, np.load(tmp_path / "b" / f"{day}.npz") as zb:
        assert za["split__main"].tolist() == zb["split__main"].tolist()
    assert a.windows == b.windows > 0


def test_default_mode_is_vessel_date_and_main_config_uses_vessel() -> None:
    assert load_data_config().split.mode == "vessel_date"
    main = load_data_config(Path(pl.REPO_ROOT / "configs" / "data_vessel.yaml"))
    assert main.split.mode == "vessel"
    assert config_hash(main) != config_hash(load_data_config())


def test_default_config_keeps_the_main_build_hash() -> None:
    # b8df54efb1b3 is the hash of the main build (data/processed). Adding split.mode and
    # split.vessel_shares must not change it, or the built data would be orphaned (ADR 0026).
    assert config_hash(load_data_config()) == "b8df54efb1b3"


def test_non_default_split_mode_changes_the_hash(cfg: DataConfig) -> None:
    assert config_hash(_vessel_cfg(cfg)) != config_hash(cfg)


VESSEL_DATE_DIGEST = "6c7ed95179fc528dbcbcbd864cfde24aa29a4aea62a1cfad1c189b59946ec51f"


def _labels_digest(tmp_path: Path, cfg: DataConfig, daily_dir: Path) -> str:
    """Hash of the windows and split labels of every sample day, in the test config."""
    h = hashlib.sha256()
    cache = tmp_path / "cache"
    for day in SAMPLE_DAYS:
        pl.build_day(day, daily_dir / f"{day}.parquet", cfg, cache)
        with np.load(cache / f"{day}.npz", allow_pickle=False) as z:
            for key in ("mmsi", "t0", "X_seq", "Y", "split__pilot", "split__main"):
                h.update(key.encode())
                h.update(z[key].dtype.str.encode())
                h.update(np.ascontiguousarray(z[key]).tobytes())
    return h.hexdigest()


def test_vessel_date_windows_and_labels_match_the_main_build(
    tmp_path: Path, cfg: DataConfig, daily_dir: Path
) -> None:
    # Golden value computed on origin/main (before split.mode existed). vessel_date must
    # keep producing the same windows and labels, so existing builds stay reproducible.
    assert _labels_digest(tmp_path, cfg, daily_dir) == VESSEL_DATE_DIGEST


def test_day_cache_without_flags_is_rebuilt(
    tmp_path: Path, cfg: DataConfig, daily_dir: Path
) -> None:
    # A day cached before ADR 0027 has no flag arrays. It must be rebuilt, not reused.
    day = SAMPLE_DAYS[0]
    cache = tmp_path / "cache"
    first = pl.build_day(day, daily_dir / f"{day}.parquet", cfg, cache)
    npz = cache / f"{day}.npz"
    with np.load(npz, allow_pickle=False) as z:
        legacy = {k: z[k] for k in z.files if k not in pl.FLAG_KEYS}
    np.savez(cache / f"{day}.tmp.npz", **legacy)
    os.replace(cache / f"{day}.tmp.npz", npz)

    again = pl.build_day(day, daily_dir / f"{day}.parquet", cfg, cache)
    assert again.cached is False
    assert again.windows == first.windows > 0
    with np.load(npz, allow_pickle=False) as z:
        assert set(pl.FLAG_KEYS) <= set(z.files)


def test_stationary_drop_count_is_the_windows_the_threshold_removes(
    tmp_path: Path, cfg: DataConfig, daily_dir: Path
) -> None:
    day = "2024-03-06"
    path = daily_dir / f"{day}.parquet"
    no_filter = dataclasses.replace(
        cfg, windows=dataclasses.replace(cfg.windows, min_median_sog_kn=0.0)
    )
    kept = pl.build_day(day, path, cfg, tmp_path / "filtered")
    unfiltered = pl.build_day(day, path, no_filter, tmp_path / "unfiltered")

    report = json.loads((tmp_path / "filtered" / f"{day}.json").read_text())
    assert report["dropped_stationary"] > 0
    assert report["dropped_stationary"] == unfiltered.windows - kept.windows


def test_write_period_sums_stationary_drops_into_meta(
    tmp_path: Path, cfg: DataConfig, daily_dir: Path
) -> None:
    cache = tmp_path / "cache"
    for day in SAMPLE_DAYS:
        pl.build_day(day, daily_dir / f"{day}.parquet", cfg, cache)
    per_day = [
        json.loads((cache / f"{d}.json").read_text())["dropped_stationary"] for d in SAMPLE_DAYS
    ]

    meta = pl.write_period(cache, list(SAMPLE_DAYS), cfg, "main", tmp_path / "out")

    assert meta["n_dropped_stationary"] == sum(per_day) > 0
