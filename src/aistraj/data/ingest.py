"""Streaming ingestion of DMA daily AIS archives into typed, bbox-filtered parquet.

A daily ``aisdk-YYYY-MM-DD.zip`` holds one CSV of about 6.5 GB. The CSV is read in
chunks of ``chunk_rows`` lines straight out of the zip (it is never extracted), each
chunk is filtered to a bounding box and to the wanted mobile types before any other
work, and the survivors are appended to one parquet file per day.

Only filtering and typing happen here. Duplicates, invalid MMSIs, position jumps and
voyage splitting belong to the cleaning step.

Timestamps in the DMA files are local-free ``dd/mm/YYYY HH:MM:SS`` strings and are
treated as UTC.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# Raw DMA header name -> canonical name. Only these columns are read from the CSV.
RAW_TO_CANONICAL: dict[str, str] = {
    "# Timestamp": "ts",
    "Type of mobile": "mobile_type",
    "MMSI": "mmsi",
    "Latitude": "lat",
    "Longitude": "lon",
    "Navigational status": "nav_status",
    "SOG": "sog",
    "COG": "cog",
    "Heading": "heading",
    "IMO": "imo",
    "Name": "name",
    "Ship type": "ship_type",
    "Width": "width",
    "Length": "length",
}

CANONICAL_SCHEMA = pa.schema(
    [
        ("ts", pa.timestamp("ns", tz="UTC")),
        ("mmsi", pa.int64()),
        ("lat", pa.float64()),
        ("lon", pa.float64()),
        ("sog", pa.float32()),
        ("cog", pa.float32()),
        ("heading", pa.float32()),
        ("nav_status", pa.string()),
        ("ship_type", pa.string()),
        ("mobile_type", pa.string()),
        ("width", pa.float32()),
        ("length", pa.float32()),
        ("imo", pa.string()),
        ("name", pa.string()),
    ]
)
CANONICAL_COLUMNS: tuple[str, ...] = tuple(CANONICAL_SCHEMA.names)

TIMESTAMP_FORMAT = "%d/%m/%Y %H:%M:%S"
_FLOAT32_COLUMNS = ("sog", "cog", "heading", "width", "length")
_STRING_COLUMNS = ("nav_status", "ship_type", "mobile_type", "imo", "name")


def canonicalize(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Map raw DMA columns to the canonical typed columns.

    Rows whose MMSI is blank or not numeric are dropped, because ``mmsi`` is int64 and
    such a row cannot be identified. No other row is removed here. Blank numeric
    fields become NaN and blank text fields become NA.
    """
    raw = df_raw.loc[:, list(RAW_TO_CANONICAL)].rename(columns=RAW_TO_CANONICAL)
    mmsi = pd.to_numeric(raw["mmsi"], errors="coerce")
    has_mmsi = mmsi.notna().to_numpy()
    raw = raw.loc[has_mmsi]

    # Assign pandas arrays (not Series) so the assignment is positional and keeps the UTC dtype.
    out = pd.DataFrame(index=range(len(raw)))
    out["ts"] = pd.to_datetime(
        raw["ts"], format=TIMESTAMP_FORMAT, errors="coerce", utc=True
    ).array.as_unit("ns")
    out["mmsi"] = mmsi[has_mmsi].to_numpy(dtype="int64")
    out["lat"] = pd.to_numeric(raw["lat"], errors="coerce").to_numpy(dtype="float64")
    out["lon"] = pd.to_numeric(raw["lon"], errors="coerce").to_numpy(dtype="float64")
    for col in _FLOAT32_COLUMNS:
        out[col] = pd.to_numeric(raw[col], errors="coerce").to_numpy(dtype="float32")
    for col in _STRING_COLUMNS:
        out[col] = raw[col].astype("string").to_numpy()
    return out.loc[:, list(CANONICAL_COLUMNS)]


def filter_fingerprint(bbox: Mapping[str, float], keep_mobile_types: Sequence[str]) -> str:
    """Short hash of the filter settings, used to decide whether a stored output is stale."""
    payload = json.dumps(
        {"bbox": {k: float(v) for k, v in bbox.items()}, "keep": sorted(keep_mobile_types)},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def is_day_done(
    entry: Mapping[str, object] | None, *, parquet_exists: bool, filter_hash: str
) -> bool:
    """Return True if a day can be skipped: manifest says done for this filter and output exists."""
    if not entry or not entry.get("done"):
        return False
    return parquet_exists and entry.get("filter_hash") == filter_hash


@contextmanager
def _open_binary(source: Path) -> Iterator[IO[bytes]]:
    """Yield a binary handle on the CSV, streaming the single member out of a zip."""
    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as zf:
            members = [info for info in zf.infolist() if not info.is_dir()]
            if len(members) != 1:
                raise ValueError(f"{source}: expected exactly one CSV member, found {len(members)}")
            with zf.open(members[0]) as fh:
                yield fh
    else:
        with source.open("rb") as fh:
            yield fh


def _iter_chunks(
    source: Path,
    bbox: Mapping[str, float],
    keep_mobile_types: Sequence[str],
    chunk_rows: int,
) -> Iterator[tuple[int, pd.DataFrame]]:
    """Yield ``(raw_rows_in_chunk, canonical_kept_rows)`` for each chunk of the CSV."""
    keep = list(keep_mobile_types)
    with _open_binary(Path(source)) as fh:
        reader = pd.read_csv(
            fh,
            usecols=list(RAW_TO_CANONICAL),
            dtype=str,
            chunksize=chunk_rows,
            encoding="utf-8",
            encoding_errors="replace",
        )
        for raw in reader:
            lat = pd.to_numeric(raw["Latitude"], errors="coerce")
            lon = pd.to_numeric(raw["Longitude"], errors="coerce")
            mask = (
                lat.between(bbox["lat_min"], bbox["lat_max"])
                & lon.between(bbox["lon_min"], bbox["lon_max"])
                & raw["Type of mobile"].isin(keep)
            )
            yield len(raw), canonicalize(raw.loc[mask])


def read_aisdk_csv(
    source: str | Path,
    bbox: Mapping[str, float],
    keep_mobile_types: Sequence[str],
    chunk_rows: int = 1_000_000,
) -> Iterator[pd.DataFrame]:
    """Yield canonical, filtered DataFrames from a DMA CSV or a zip holding one CSV.

    ``bbox`` needs the keys ``lat_min``, ``lat_max``, ``lon_min``, ``lon_max`` (inclusive).
    Chunks that keep no rows are not yielded.
    """
    for _, df in _iter_chunks(Path(source), bbox, keep_mobile_types, chunk_rows):
        if len(df):
            yield df


@dataclass(frozen=True)
class IngestCounts:
    rows_read: int
    rows_kept: int
    seconds: float


def ingest_day(
    zip_path: str | Path,
    out_parquet: str | Path,
    bbox: Mapping[str, float],
    keep_mobile_types: Sequence[str],
    chunk_rows: int = 1_000_000,
) -> IngestCounts:
    """Ingest one daily archive into a zstd-compressed parquet file, atomically.

    The parquet is written to ``<out>.tmp`` and renamed into place only when complete, so
    a killed run never leaves a truncated file under the final name.
    """
    out = Path(out_parquet)
    tmp = out.with_name(out.name + ".tmp")
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    rows_read = 0
    rows_kept = 0
    try:
        with pq.ParquetWriter(tmp, CANONICAL_SCHEMA, compression="zstd") as writer:
            for n_read, df in _iter_chunks(Path(zip_path), bbox, keep_mobile_types, chunk_rows):
                rows_read += n_read
                if len(df):
                    rows_kept += len(df)
                    writer.write_table(
                        pa.Table.from_pandas(df, schema=CANONICAL_SCHEMA, preserve_index=False)
                    )
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return IngestCounts(rows_read, rows_kept, time.perf_counter() - started)
