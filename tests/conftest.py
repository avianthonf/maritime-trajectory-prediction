"""Shared fixtures.

``sample_canonical`` maps the committed raw DMA sample to the canonical AIS schema. The
mapping lives here because it is test-only: production code reads raw DMA files through the
ingest module, which is a separate concern.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "ais_sample.csv"


def raw_sample_to_canonical(raw: pd.DataFrame) -> pd.DataFrame:
    """Map DMA-format columns to the canonical schema (UTC timestamps, typed columns)."""
    ts = pd.to_datetime(raw["# Timestamp"], format="%d/%m/%Y %H:%M:%S", utc=True)
    return pd.DataFrame(
        {
            "ts": ts.astype("datetime64[ns, UTC]"),
            "mmsi": raw["MMSI"].astype("int64"),
            "lat": raw["Latitude"].astype("float64"),
            "lon": raw["Longitude"].astype("float64"),
            "sog": raw["SOG"].astype("float32"),
            "cog": raw["COG"].astype("float32"),
            "heading": raw["Heading"].astype("float32"),
            "nav_status": raw["Navigational status"].astype("string"),
            "ship_type": raw["Ship type"].astype("string"),
            "mobile_type": raw["Type of mobile"].astype("string"),
            "name": raw["Name"].astype("string"),
            "width": raw["Width"].astype("float32"),
            "length": raw["Length"].astype("float32"),
        }
    )


@pytest.fixture
def sample_canonical() -> pd.DataFrame:
    """The committed AIS sample in the canonical schema."""
    return raw_sample_to_canonical(pd.read_csv(SAMPLE))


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
