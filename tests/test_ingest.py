"""Tests for the AIS ingestion step and the download script's pure helpers.

Everything except the test marked ``slow`` runs offline on ``data/sample/ais_sample.csv``.
"""

from __future__ import annotations

import importlib.util
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import aistraj.data.ingest as ingest
from aistraj.data.ingest import (
    CANONICAL_COLUMNS,
    CANONICAL_SCHEMA,
    canonicalize,
    filter_fingerprint,
    ingest_day,
    is_day_done,
    read_aisdk_csv,
)

REPO = Path(__file__).resolve().parents[1]
SAMPLE = REPO / "data" / "sample" / "ais_sample.csv"
DOWNLOAD_SCRIPT = REPO / "scripts" / "download_ais.py"

WIDE_BBOX = {"lat_min": 50.0, "lat_max": 60.0, "lon_min": 5.0, "lon_max": 20.0}
# Cuts through the sample's track area, so some rows are inside and some outside.
NARROW_BBOX = {"lat_min": 55.5, "lat_max": 56.0, "lon_min": 11.8, "lon_max": 12.5}
ALL_TYPES = ["Class A", "Class B", "Base Station"]


def _raw_sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE, dtype=str)


def _expected_kept(raw: pd.DataFrame, bbox: dict, types: list[str]) -> int:
    lat = pd.to_numeric(raw["Latitude"], errors="coerce")
    lon = pd.to_numeric(raw["Longitude"], errors="coerce")
    mask = (
        lat.between(bbox["lat_min"], bbox["lat_max"])
        & lon.between(bbox["lon_min"], bbox["lon_max"])
        & raw["Type of mobile"].isin(types)
    )
    return int(mask.sum())


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _make_zip(tmp_path: Path, members: dict[str, Path]) -> Path:
    zip_path = tmp_path / "aisdk-2025-03-14.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, src in members.items():
            zf.write(src, arcname=name)
    return zip_path


def test_canonicalize_dtypes_and_values() -> None:
    raw = _raw_sample()
    df = canonicalize(raw)

    assert list(df.columns) == list(CANONICAL_COLUMNS)
    assert len(df) == len(raw)
    assert str(df["ts"].dtype) == "datetime64[ns, UTC]"
    assert df["mmsi"].dtype == "int64"
    assert df["lat"].dtype == "float64"
    assert df["lon"].dtype == "float64"
    for col in ("sog", "cog", "heading", "width", "length"):
        assert df[col].dtype == "float32", col
    assert df["name"].dtype == "string"

    first = df.iloc[0]
    assert first["ts"] == pd.Timestamp(datetime(2025, 3, 14, 0, 0, 0, tzinfo=UTC))
    assert first["mmsi"] == int(raw.iloc[0]["MMSI"])
    # Blank Heading must become NaN, and the raw value 511 is kept (cleaning decides later).
    assert df["heading"].isna().sum() == raw["Heading"].isna().sum()
    assert (df["heading"] == 511).any()


def test_canonicalize_drops_rows_without_mmsi() -> None:
    raw = _raw_sample().head(5).copy()
    raw.loc[raw.index[1], "MMSI"] = None
    raw.loc[raw.index[3], "MMSI"] = "not-a-number"
    df = canonicalize(raw)
    assert len(df) == 3
    assert df["mmsi"].dtype == "int64"


def test_read_csv_bbox_filter_keeps_only_inside_rows() -> None:
    raw = _raw_sample()
    expected = _expected_kept(raw, NARROW_BBOX, ["Class A", "Class B", "Base Station"])
    assert 0 < expected < len(raw)

    out = _concat(list(read_aisdk_csv(SAMPLE, NARROW_BBOX, ALL_TYPES, chunk_rows=500)))
    assert len(out) == expected
    assert out["lat"].between(NARROW_BBOX["lat_min"], NARROW_BBOX["lat_max"]).all()
    assert out["lon"].between(NARROW_BBOX["lon_min"], NARROW_BBOX["lon_max"]).all()


def test_read_csv_mobile_filter_drops_base_station_and_class_b() -> None:
    raw = _raw_sample()
    assert (raw["Type of mobile"] == "Class B").any()
    assert (raw["Type of mobile"] == "Base Station").any()

    # A global box, so only the mobile-type filter can drop rows here.
    everywhere = {"lat_min": -100.0, "lat_max": 100.0, "lon_min": -200.0, "lon_max": 200.0}
    out = _concat(list(read_aisdk_csv(SAMPLE, everywhere, ["Class A"], chunk_rows=700)))
    assert set(out["mobile_type"].unique()) == {"Class A"}
    assert len(out) == _expected_kept(raw, everywhere, ["Class A"])
    assert len(out) == int((raw["Type of mobile"] == "Class A").sum())


def test_chunking_does_not_change_result() -> None:
    small = _concat(list(read_aisdk_csv(SAMPLE, NARROW_BBOX, ALL_TYPES, chunk_rows=97)))
    whole = _concat(list(read_aisdk_csv(SAMPLE, NARROW_BBOX, ALL_TYPES, chunk_rows=10_000)))
    pd.testing.assert_frame_equal(small, whole)


def test_zip_source_matches_csv_source(tmp_path: Path) -> None:
    zip_path = _make_zip(tmp_path, {"aisdk-2025-03-14.csv": SAMPLE})
    from_csv = _concat(list(read_aisdk_csv(SAMPLE, NARROW_BBOX, ["Class A"], chunk_rows=400)))
    from_zip = _concat(list(read_aisdk_csv(zip_path, NARROW_BBOX, ["Class A"], chunk_rows=400)))
    pd.testing.assert_frame_equal(from_csv, from_zip)


def test_zip_with_two_members_is_rejected(tmp_path: Path) -> None:
    zip_path = _make_zip(tmp_path, {"a.csv": SAMPLE, "b.csv": SAMPLE})
    with pytest.raises(ValueError, match="exactly one CSV member"):
        list(read_aisdk_csv(zip_path, WIDE_BBOX, ALL_TYPES))


def test_ingest_day_counts_and_parquet(tmp_path: Path) -> None:
    raw = _raw_sample()
    zip_path = _make_zip(tmp_path, {"aisdk-2025-03-14.csv": SAMPLE})
    out = tmp_path / "interim" / "2025-03-14.parquet"

    counts = ingest_day(zip_path, out, NARROW_BBOX, ["Class A"], chunk_rows=300)

    assert counts.rows_read == len(raw)
    assert counts.rows_kept == _expected_kept(raw, NARROW_BBOX, ["Class A"])
    assert counts.seconds >= 0
    assert out.exists()
    assert not out.with_name(out.name + ".tmp").exists()

    table = pq.read_table(out)
    assert table.num_rows == counts.rows_kept
    assert table.schema.equals(CANONICAL_SCHEMA)
    # Row count from the parquet matches what the streaming reader yields.
    streamed = sum(len(df) for df in read_aisdk_csv(SAMPLE, NARROW_BBOX, ["Class A"], 300))
    assert streamed == table.num_rows


def test_ingest_day_is_atomic_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    zip_path = _make_zip(tmp_path, {"aisdk-2025-03-14.csv": SAMPLE})
    out = tmp_path / "2025-03-14.parquet"
    real_iter = ingest._iter_chunks

    def failing_iter(*args, **kwargs):  # type: ignore[no-untyped-def]
        chunks = real_iter(*args, **kwargs)
        yield next(chunks)
        raise RuntimeError("simulated crash mid-day")

    monkeypatch.setattr(ingest, "_iter_chunks", failing_iter)
    with pytest.raises(RuntimeError, match="simulated crash"):
        ingest_day(zip_path, out, WIDE_BBOX, ALL_TYPES, chunk_rows=300)
    assert not out.exists()
    assert not out.with_name(out.name + ".tmp").exists()


def test_filter_fingerprint_tracks_filter_settings() -> None:
    base = filter_fingerprint(NARROW_BBOX, ["Class A"])
    assert base == filter_fingerprint(dict(NARROW_BBOX), ["Class A"])
    assert base != filter_fingerprint({**NARROW_BBOX, "lat_max": 58.0}, ["Class A"])
    assert base != filter_fingerprint(NARROW_BBOX, ["Class A", "Class B"])


@pytest.mark.parametrize(
    ("entry", "parquet_exists", "fingerprint", "expected"),
    [
        (None, True, "abc", False),
        ({"done": False, "filter_hash": "abc"}, True, "abc", False),
        ({"done": True, "filter_hash": "abc"}, False, "abc", False),
        ({"done": True, "filter_hash": "abc"}, True, "abc", True),
        ({"done": True, "filter_hash": "old"}, True, "abc", False),
        ({"done": True}, True, "abc", False),
    ],
)
def test_is_day_done(
    entry: dict | None, parquet_exists: bool, fingerprint: str, expected: bool
) -> None:
    assert is_day_done(entry, parquet_exists=parquet_exists, filter_hash=fingerprint) is expected


def _load_download_script():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("download_ais", DOWNLOAD_SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


def _listing_xml(keys: list[str], next_token: str | None) -> str:
    ns = 'xmlns="http://s3.amazonaws.com/doc/2006-03-01/"'
    contents = "".join(
        f"<Contents><Key>{k}</Key><LastModified>2025-07-21T10:10:40.000Z</LastModified>"
        f"<ETag>&quot;e{i}&quot;</ETag><Size>{1000 + i}</Size></Contents>"
        for i, k in enumerate(keys)
    )
    truncated = "true" if next_token else "false"
    token = f"<NextContinuationToken>{next_token}</NextContinuationToken>" if next_token else ""
    return (
        f'<?xml version="1.0" encoding="UTF-8"?><ListBucketResult {ns}>'
        f"<IsTruncated>{truncated}</IsTruncated>{contents}{token}</ListBucketResult>"
    )


def test_listing_pages_parse_and_expose_continuation_token() -> None:
    script = _load_download_script()
    page1 = _listing_xml(["2024/aisdk-2024-03-01.zip"], next_token="tok-2")
    files, token = script.parse_listing_page(page1)
    assert token == "tok-2"
    assert [(f.key, f.size, f.etag) for f in files] == [("2024/aisdk-2024-03-01.zip", 1000, "e0")]

    page2 = _listing_xml(["2024/aisdk-2024-03-02.zip"], next_token=None)
    files2, token2 = script.parse_listing_page(page2)
    assert token2 is None
    assert files2[0].key == "2024/aisdk-2024-03-02.zip"

    by_day = script.index_by_day(files + files2)
    assert set(by_day) == {"2024-03-01", "2024-03-02"}


def test_day_range_is_inclusive() -> None:
    script = _load_download_script()
    from datetime import date

    days = script.day_range(date(2024, 2, 28), date(2024, 3, 1))
    assert days == ["2024-02-28", "2024-02-29", "2024-03-01"]


@pytest.mark.slow
def test_live_listing_march_2024_has_31_days() -> None:
    import requests

    script = _load_download_script()
    files = list(script.list_prefix(requests.Session(), "2024/aisdk-2024-03"))
    by_day = script.index_by_day(files)
    assert len(by_day) == 31
    assert all(f.size > 100_000_000 for f in files)


def test_parquet_schema_has_utc_timestamps_and_expected_order() -> None:
    field = CANONICAL_SCHEMA.field("ts")
    assert field.type == pa.timestamp("ns", tz="UTC")
    assert CANONICAL_SCHEMA.names == list(CANONICAL_COLUMNS)
