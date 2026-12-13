"""Smoke tests: the package imports and the committed AIS sample is well formed."""

from pathlib import Path

import pandas as pd

import aistraj

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "ais_sample.csv"

EXPECTED_COLUMNS = [
    "# Timestamp",
    "Type of mobile",
    "MMSI",
    "Latitude",
    "Longitude",
    "Navigational status",
    "ROT",
    "SOG",
    "COG",
    "Heading",
    "IMO",
    "Callsign",
    "Name",
    "Ship type",
    "Cargo type",
    "Width",
    "Length",
    "Type of position fixing device",
    "Draught",
    "Destination",
    "ETA",
    "Data source type",
    "A",
    "B",
    "C",
    "D",
]


def test_package_version() -> None:
    assert aistraj.__version__ == "0.1.0"


def test_sample_has_dma_columns_and_fits_size_budget() -> None:
    assert SAMPLE.stat().st_size < 1_000_000
    df = pd.read_csv(SAMPLE)
    assert list(df.columns) == EXPECTED_COLUMNS
    assert len(df.columns) == 26
    assert len(df) > 500


def test_sample_contains_pitfalls() -> None:
    df = pd.read_csv(SAMPLE)
    assert (df["Heading"] == 511).any()
    assert (df["Type of mobile"] == "Base Station").any()
    assert df.duplicated().any()
