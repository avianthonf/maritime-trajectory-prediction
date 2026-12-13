"""Generate a small synthetic sample of DMA-format AIS data.

Writes ``data/sample/ais_sample.csv`` using the column layout of the Danish
Maritime Authority ``aisdk`` daily files, so that parsing and cleaning code can
be tested without downloading the full archive. The generator is deterministic
(seed 0): re-running it reproduces the committed file byte for byte.

Vessels move inside the Oresund/Kattegat box (lat 55.3-56.5, lon 11.5-13.0)
with simple kinematics: SOG in knots, COG in degrees, positions integrated from
SOG and COG at 1 s resolution and reported roughly every 10 s.

Deliberate pitfalls, all present on purpose so that cleaning code is exercised:

* Exact duplicate rows (identical in every column).
* Heading = 511 ("not available") on a random ~3% of Class A rows.
* Invalid MMSIs 123 and 999999999 (valid MMSIs are 9 digits starting with 2-7).
* One row with Latitude 91 and Longitude 181 (out of range).
* One impossible position jump: a single fix about 20 km off the track.
* A base station row set (Type of mobile = "Base Station").
* One vessel (Passenger) with a 45-minute gap in reporting, to test voyage splitting.
* One Class B vessel (Pleasure craft); all other vessels are Class A.
* One moored vessel (SOG about 0, Navigational status "Moored").
* One vessel (Tanker) turning through about 90 degrees.
* Width and Length missing for some vessels (fishing vessel has no Width,
  moored vessel has neither).

Usage::

    uv run python scripts/make_sample.py
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

SEED = 0
FILE_START = datetime(2025, 3, 14, 0, 0, 0)
OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "sample" / "ais_sample.csv"

HEADER = [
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

LAT_MIN, LAT_MAX = 55.3, 56.5
LON_MIN, LON_MAX = 11.5, 13.0
CENTRE = (55.9, 12.25)
KNOT_MS = 0.514444
M_PER_DEG_LAT = 111_320.0
HEADING_NA = 511
BASE_STATION_MMSI = 2190001  # written as 002190001 (zero-padded to 9 digits)
BASE_STATION_POS = (55.95, 12.60)


@dataclass(frozen=True)
class Vessel:
    """Static description of one simulated transmitter. Times are file minutes."""

    mmsi: int
    name: str
    callsign: str
    imo: str
    ship_type: str
    mobile: str
    speed_kn: float
    course_deg: float
    start: tuple[float, float]
    start_min: float
    duration_min: float
    length: float | None = None
    width: float | None = None
    draught: float | None = None
    destination: str = ""
    moored: bool = False
    erratic: bool = False
    turn: tuple[float, float, float] | None = None  # (from_min, to_min, total_deg)
    gap: tuple[float, float] | None = None  # (from_min, to_min) with no reports


VESSELS = [
    Vessel(
        219001001,
        "NORDIC CARRIER",
        "OUAB2",
        "IMO9300001",
        "Cargo",
        "Class A",
        speed_kn=14.0,
        course_deg=20.0,
        start=(55.6, 12.3),
        start_min=0,
        duration_min=80,
        length=150,
        width=22,
        draught=7.2,
        destination="ROTTERDAM",
    ),
    Vessel(
        219002002,
        "BALTIC TRADER",
        "OXBC3",
        "IMO9300002",
        "Tanker",
        "Class A",
        speed_kn=11.0,
        course_deg=90.0,
        start=(56.0, 12.0),
        start_min=5,
        duration_min=75,
        length=183,
        width=32,
        draught=10.4,
        destination="GOTHENBURG",
        turn=(35, 40, 90.0),
    ),
    Vessel(
        219003003,
        "SUNDBORG EXPRESS",
        "OXDC4",
        "IMO9300003",
        "Passenger",
        "Class A",
        speed_kn=18.0,
        course_deg=250.0,
        start=(56.2, 11.8),
        start_min=10,
        duration_min=90,
        length=120,
        width=20,
        draught=4.1,
        destination="HELSINGOR",
        gap=(30, 75),
    ),
    Vessel(
        219004004,
        "SKAGEN FISHER",
        "OXEF5",
        "",
        "Fishing",
        "Class A",
        speed_kn=4.5,
        course_deg=135.0,
        start=(55.8, 12.6),
        start_min=0,
        duration_min=70,
        length=22,
        width=None,
        erratic=True,
    ),
    Vessel(
        219005005,
        "KATTEGAT MOOR",
        "OXFG6",
        "IMO9300005",
        "Cargo",
        "Class A",
        speed_kn=0.0,
        course_deg=0.0,
        start=(56.1, 12.9),
        start_min=0,
        duration_min=85,
        length=None,
        width=None,
        moored=True,
    ),
    Vessel(
        219006006,
        "SEA BREEZE",
        "OYQW7",
        "",
        "Pleasure craft",
        "Class B",
        speed_kn=6.0,
        course_deg=45.0,
        start=(55.5, 11.7),
        start_min=15,
        duration_min=60,
        length=12,
        width=4,
        draught=None,
    ),
    # Invalid MMSIs: short tracks that a cleaning step should reject.
    Vessel(
        123,
        "UNKNOWN",
        "",
        "",
        "Cargo",
        "Class A",
        speed_kn=5.0,
        course_deg=300.0,
        start=(55.9, 11.9),
        start_min=40,
        duration_min=5,
    ),
    Vessel(
        999999999,
        "UNKNOWN",
        "",
        "",
        "Cargo",
        "Class A",
        speed_kn=5.0,
        course_deg=120.0,
        start=(56.0, 12.4),
        start_min=45,
        duration_min=5,
    ),
]


@dataclass
class Fix:
    """One position report produced by the simulation."""

    t: float  # seconds since FILE_START
    lat: float
    lon: float
    sog: float
    cog: float
    heading: int
    rot: float


def _bearing(lat: float, lon: float, tlat: float, tlon: float) -> float:
    dy = (tlat - lat) * M_PER_DEG_LAT
    dx = (tlon - lon) * M_PER_DEG_LAT * math.cos(math.radians(lat))
    return math.degrees(math.atan2(dx, dy)) % 360.0


def simulate(v: Vessel, rng: np.random.Generator) -> list[Fix]:
    """Integrate the vessel's motion at 1 s steps and sample reports every ~10 s."""
    lat, lon = v.start
    course, speed = v.course_deg, v.speed_kn
    t = v.start_min * 60.0
    end = t + v.duration_min * 60.0
    next_report = t
    fixes: list[Fix] = []
    while t < end:
        minute = t / 60.0
        rot = 0.0
        if v.turn is not None and v.turn[0] <= minute < v.turn[1]:
            rate = v.turn[2] / (v.turn[1] - v.turn[0])  # degrees per minute
            course += rate / 60.0
            rot = rate
        if v.erratic:
            course += float(rng.normal(0.0, 0.15))
            speed = float(np.clip(speed + rng.normal(0.0, 0.01), 3.0, 6.0))
        inside = LAT_MIN + 0.05 < lat < LAT_MAX - 0.05 and LON_MIN + 0.05 < lon < LON_MAX - 0.05
        if not inside:
            course = _bearing(lat, lon, *CENTRE)
        if not v.moored:
            step = speed * KNOT_MS
            lat += step * math.cos(math.radians(course)) / M_PER_DEG_LAT
            lon += (
                step
                * math.sin(math.radians(course))
                / (M_PER_DEG_LAT * math.cos(math.radians(lat)))
            )
        in_gap = v.gap is not None and v.gap[0] <= minute < v.gap[1]
        if t >= next_report and not in_gap:
            if v.moored:
                rep_lat = lat + float(rng.normal(0.0, 2e-6))
                rep_lon = lon + float(rng.normal(0.0, 2e-6))
                rep_sog = abs(float(rng.normal(0.0, 0.05)))
            else:
                rep_lat, rep_lon = lat, lon
                rep_sog = max(0.0, speed + float(rng.normal(0.0, 0.1)))
            rep_cog = (course + float(rng.normal(0.0, 1.0))) % 360.0
            fixes.append(
                Fix(
                    t=t,
                    lat=rep_lat,
                    lon=rep_lon,
                    sog=round(rep_sog, 1),
                    cog=round(rep_cog, 1),
                    heading=int(round(course)) % 360,
                    rot=round(rot, 1),
                )
            )
            next_report = t + float(rng.uniform(8.0, 12.0))
        t += 1.0
    return fixes


def _nav_status(v: Vessel) -> str:
    if v.moored:
        return "Moored"
    if v.ship_type == "Fishing":
        return "Engaged in fishing"
    if v.mobile == "Class B":
        return "Not defined"
    return "Under way using engine"


def _fmt_opt(value: float | None) -> str:
    return "" if value is None else f"{value:.0f}"


def _dimensions(v: Vessel) -> tuple[str, str, str, str]:
    if v.length is None or v.width is None:
        return "", "", "", ""
    a = int(round(v.length * 0.6))
    b = int(round(v.length)) - a
    c = int(v.width // 2)
    d = int(round(v.width)) - c
    return str(a), str(b), str(c), str(d)


def _row(v: Vessel, f: Fix, rng: np.random.Generator) -> tuple[float, int, list[str]]:
    ts = FILE_START + timedelta(seconds=round(f.t))
    heading = HEADING_NA if rng.random() < 0.03 else f.heading
    fixing = "Undefined" if rng.random() < 0.05 else "GPS"
    eta = ""
    if v.destination:
        eta = (ts + timedelta(hours=3)).strftime("%d/%m %H:%M:%S")
    a, b, c, d = _dimensions(v)
    row = [
        ts.strftime("%d/%m/%Y %H:%M:%S"),
        v.mobile,
        str(v.mmsi),
        f"{f.lat:.6f}",
        f"{f.lon:.6f}",
        _nav_status(v),
        f"{f.rot:.1f}" if f.rot else "",
        f"{f.sog:.1f}",
        f"{f.cog:.1f}",
        str(heading),
        v.imo,
        v.callsign,
        v.name,
        v.ship_type,
        "",
        _fmt_opt(v.width),
        _fmt_opt(v.length),
        fixing,
        "" if v.draught is None else f"{v.draught:.1f}",
        v.destination,
        eta,
        "AIS",
        a,
        b,
        c,
        d,
    ]
    return f.t, v.mmsi, row


def _base_station_rows(duration_s: int) -> list[tuple[float, int, list[str]]]:
    rows = []
    lat, lon = BASE_STATION_POS
    for k in range(4):
        t = 600.0 + k * 900.0
        if t > duration_s:
            break
        ts = FILE_START + timedelta(seconds=round(t))
        row = [
            ts.strftime("%d/%m/%Y %H:%M:%S"),
            "Base Station",
            f"{BASE_STATION_MMSI:09d}",
            f"{lat:.6f}",
            f"{lon:.6f}",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "Undefined",
            "",
            "",
            "",
            "Terrestrial",
            "",
            "",
            "",
            "",
        ]
        rows.append((t, BASE_STATION_MMSI, row))
    return rows


def build_rows(rng: np.random.Generator) -> list[list[str]]:
    """Simulate all vessels, add pitfalls and return rows sorted by time then MMSI."""
    entries: list[tuple[float, int, list[str]]] = []
    per_vessel: dict[int, list[tuple[float, int, list[str]]]] = {}
    for v in VESSELS:
        rows = [_row(v, f, rng) for f in simulate(v, rng)]
        per_vessel[v.mmsi] = rows
        entries.extend(rows)

    # Out-of-range position on the cargo vessel.
    v1 = per_vessel[219001001]
    _, _, row = v1[len(v1) // 2]
    row[3], row[4] = "91.000000", "181.000000"

    # Impossible jump: one fix of the tanker displaced about 20 km north.
    v2 = per_vessel[219002002]
    _, _, row = v2[len(v2) // 3]
    row[3] = f"{float(row[3]) + 0.18:.6f}"

    # Exact duplicates of three fishing-vessel rows, inserted right after the original.
    v4 = per_vessel[219004004]
    duplicates = [v4[len(v4) * k // 4] for k in (1, 2, 3)]
    entries.extend(duplicates)

    entries.extend(_base_station_rows(int(VESSELS[0].duration_min * 60)))
    entries.sort(key=lambda e: (e[0], e[1]))
    return [e[2] for e in entries]


def main() -> None:
    rng = np.random.default_rng(SEED)
    rows = build_rows(rng)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()
