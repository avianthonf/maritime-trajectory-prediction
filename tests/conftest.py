"""Shared fixtures.

``sample_canonical`` reads the committed raw DMA sample with the same options as the ingest
module (every column as text) and maps it with ``aistraj.data.ingest.canonicalize``, so the
tests exercise the production mapping and not a copy of it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from aistraj.data.ingest import canonicalize

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "ais_sample.csv"


@pytest.fixture
def sample_canonical() -> pd.DataFrame:
    """The committed AIS sample in the canonical schema."""
    return canonicalize(pd.read_csv(SAMPLE, dtype=str))


_FIX_DEFAULTS: dict[str, Any] = {
    "mobile_type": "Class A",
    "nav_status": "Under way using engine",
    "ship_type": "Cargo",
    "name": "TEST VESSEL",
    "sog": 10.0,
    "cog": 90.0,
    "heading": 90.0,
    "width": 10.0,
    "length": 100.0,
}


@pytest.fixture
def make_fixes() -> Callable[[Sequence[Mapping[str, Any]]], pd.DataFrame]:
    """Build a small canonical frame from dicts. Each dict needs mmsi, ts, lat and lon."""

    def build(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
        df = pd.DataFrame([{**_FIX_DEFAULTS, **row} for row in rows])
        df["ts"] = pd.to_datetime(df["ts"], utc=True).astype("datetime64[ns, UTC]")
        df["mmsi"] = df["mmsi"].astype("int64")
        for col in ("lat", "lon"):
            df[col] = df[col].astype("float64")
        for col in ("sog", "cog", "heading", "width", "length"):
            df[col] = df[col].astype("float32")
        for col in ("mobile_type", "nav_status", "ship_type", "name"):
            df[col] = df[col].astype("string")
        return df

    return build
