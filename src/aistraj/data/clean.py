"""Cleaning of canonical AIS fixes: filters, kinematic sanitising and voyage splitting.

Input is the canonical DataFrame (``ts``, ``mmsi``, ``lat``, ``lon``, ``sog``, ``cog``,
``heading``, ``mobile_type``, ``ship_type``, ``name``, ``width``, ``length``, ...). Each rule
is a small pure function whose docstring names the rule and the ``CleanConfig`` field that
controls it. ``clean_pipeline`` applies them in a fixed order and reports how many rows each
step removed, for the data card.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from aistraj.config import CleanConfig

EARTH_RADIUS_M = 6_371_008.8
KN_PER_M_S = 3600.0 / 1852.0
SOG_NOT_AVAILABLE_KN = 102.3
HEADING_NOT_AVAILABLE = 511.0
MMSI_9_DIGIT_MIN = 100_000_000
MMSI_9_DIGIT_MAX = 999_999_999
MMSI_FIRST_DIGIT_DIVISOR = 100_000_000
KINEMATIC_COLUMNS = ["sog", "cog", "heading"]


def haversine_m(
    lat1: np.ndarray | float,
    lon1: np.ndarray | float,
    lat2: np.ndarray | float,
    lon2: np.ndarray | float,
) -> np.ndarray:
    """Great-circle distance in metres between paired points, vectorised (R = 6371008.8 m)."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = phi2 - phi1
    dlmb = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlmb / 2) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def filter_mobile_type(df: pd.DataFrame, cfg: CleanConfig) -> pd.DataFrame:
    """Keep only fixes whose ``mobile_type`` is in ``keep_mobile_types``.

    Rule: only Class A vessels are kept. Class B transponders report less often and with less
    precise kinematics, and base stations are not vessels at all.
    """
    return df[df["mobile_type"].isin(cfg.keep_mobile_types)]


def filter_valid_mmsi(df: pd.DataFrame, cfg: CleanConfig) -> pd.DataFrame:
    """Keep fixes whose MMSI has 9 digits and a first digit in the configured range.

    Rule: a vessel MMSI is 9 digits (MID is the first three). Short MMSIs (3 or 7 digits) are
    base stations, aids to navigation or search-and-rescue devices, and placeholder values such
    as 999999999 are not identities. Fields: ``mmsi_first_digit_min`` and
    ``mmsi_first_digit_max``.
    """
    mmsi = df["mmsi"]
    nine_digits = mmsi.between(MMSI_9_DIGIT_MIN, MMSI_9_DIGIT_MAX)
    first_digit = mmsi // MMSI_FIRST_DIGIT_DIVISOR
    in_range = first_digit.between(cfg.mmsi_first_digit_min, cfg.mmsi_first_digit_max)
    return df[nine_digits & in_range]


def filter_valid_positions(df: pd.DataFrame, cfg: CleanConfig) -> pd.DataFrame:
    """Keep fixes with a finite, physically possible position inside the study box.

    Rule: lat and lon are finite, |lat| <= 90, |lon| <= 180, the pair is not (0, 0) (the
    usual "no fix" value), and the point lies inside ``bbox`` (inclusive). Fields: ``bbox``.
    """
    lat = df["lat"]
    lon = df["lon"]
    box = cfg.bbox
    ok = (
        np.isfinite(lat)
        & np.isfinite(lon)
        & lat.between(-90.0, 90.0)
        & lon.between(-180.0, 180.0)
        & ~((lat == 0.0) & (lon == 0.0))
        & lat.between(box.lat_min, box.lat_max)
        & lon.between(box.lon_min, box.lon_max)
    )
    return df[ok]


def deduplicate(df: pd.DataFrame, cfg: CleanConfig) -> pd.DataFrame:
    """Drop exact duplicate rows, then keep the first fix per (mmsi, ts).

    Rule: the DMA feed repeats identical messages, and some vessels send two different
    messages with the same timestamp. Only the first in file order is kept. ``cfg`` is unused
    and accepted so every step has the same signature.
    """
    out = df.drop_duplicates(keep="first")
    return out.drop_duplicates(subset=["mmsi", "ts"], keep="first")


def nan_invalid_kinematics(df: pd.DataFrame, cfg: CleanConfig) -> pd.DataFrame:
    """Set invalid kinematic values to NaN without removing the row.

    Rules:
    - SOG above ``sog_max_valid_kn`` or equal to 102.3 kn (the "not available" code) is NaN.
    - COG of 360 or more (the "not available" code) is NaN.
    - Heading equal to 511 (not available) or above 359 is NaN.
    The position is still good, so the fix stays. Fields: ``sog_max_valid_kn``.
    """
    out = df.copy()
    sog = out["sog"]
    bad_sog = (sog > cfg.sog_max_valid_kn) | ((sog - SOG_NOT_AVAILABLE_KN).abs() < 1e-3)
    out["sog"] = sog.mask(bad_sog)
    cog = out["cog"]
    out["cog"] = cog.mask(cog >= 360.0)
    heading = out["heading"]
    out["heading"] = heading.mask((heading == HEADING_NOT_AVAILABLE) | (heading > 359.0))
    return out


def _consecutive_speed_kn(lat: np.ndarray, lon: np.ndarray, t_s: np.ndarray) -> np.ndarray:
    """Speed in knots between each fix and the one before it (index 0 is unused)."""
    dist = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    dt = np.diff(t_s)
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = np.where(dt > 0, dist / dt * KN_PER_M_S, np.inf)
    return np.concatenate([[np.inf], speed])


def drop_implied_speed_outliers(df: pd.DataFrame, cfg: CleanConfig) -> pd.DataFrame:
    """Drop fixes that imply a speed above ``implied_speed_max_kn`` from the last kept fix.

    Rule: per MMSI, sorted by time, walk the fixes and accept each one whose haversine speed
    from the previous *kept* fix is at most the limit. A rejected fix is dropped and the next
    fix is judged against the last kept one, so a single off-track spike goes and the track
    after it stays. One exception: if the first kept fix of a vessel is the outlier (the next
    two fixes agree with each other but not with it), that first fix is dropped instead.
    Fields: ``implied_speed_max_kn``.

    Returns the surviving rows sorted by (mmsi, ts).
    """
    if df.empty:
        return df
    ordered = df.sort_values(["mmsi", "ts"], kind="stable")
    lat = ordered["lat"].to_numpy(dtype=float)
    lon = ordered["lon"].to_numpy(dtype=float)
    t_s = (ordered["ts"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy(dtype=float)
    mmsi = ordered["mmsi"].to_numpy()
    step = _consecutive_speed_kn(lat, lon, t_s)
    step[np.r_[True, mmsi[1:] != mmsi[:-1]]] = np.inf  # first fix of a vessel has no predecessor

    limit = cfg.implied_speed_max_kn
    keep = np.ones(len(ordered), dtype=bool)
    starts = np.flatnonzero(np.r_[True, mmsi[1:] != mmsi[:-1]])
    ends = np.r_[starts[1:], len(ordered)]

    def speed(a: int, b: int) -> float:
        return (
            float(haversine_m(lat[a], lon[a], lat[b], lon[b]))
            / max(t_s[b] - t_s[a], 1e-9)
            * KN_PER_M_S
        )

    for start, end in zip(starts, ends, strict=True):
        anchor = int(start)
        anchor_is_first = True
        for i in range(start + 1, end):
            implied = step[i] if i - 1 == anchor else speed(anchor, i)
            if implied <= limit:
                anchor = i
                anchor_is_first = False
                continue
            if (
                anchor_is_first
                and i + 1 < end
                and step[i + 1] <= limit
                and speed(anchor, i + 1) > limit
            ):
                keep[anchor] = False
                anchor = i
                continue
            keep[i] = False
    return ordered[keep]


def split_voyages(df: pd.DataFrame, cfg: CleanConfig) -> pd.DataFrame:
    """Add ``voyage_id`` (``f"{mmsi}_{k}"``, k counting from 0) and start a voyage on each gap.

    Rule: within a vessel, a new voyage starts when the time since the previous fix is more
    than ``voyage_gap_min`` minutes (a gap of exactly the limit does not split). Returns rows
    sorted by (mmsi, ts).
    """
    out = df.sort_values(["mmsi", "ts"], kind="stable").reset_index(drop=True)
    same_vessel = out["mmsi"].eq(out["mmsi"].shift())
    gap_min = out["ts"].diff().dt.total_seconds() / 60.0
    new_voyage = ~same_vessel | (gap_min > cfg.voyage_gap_min)
    running = new_voyage.cumsum()
    first_of_vessel = running.groupby(out["mmsi"]).transform("min")
    k = running - first_of_vessel
    out["voyage_id"] = out["mmsi"].astype(str) + "_" + k.astype(str)
    return out


def filter_short_voyages(df: pd.DataFrame, cfg: CleanConfig) -> pd.DataFrame:
    """Drop voyages whose duration (last fix minus first fix) is below ``min_voyage_min``.

    Rule: a voyage shorter than the minimum is too short to build a 30-minute history and a
    30-minute target from. A voyage of exactly the minimum is kept. Fields: ``min_voyage_min``.
    """
    group = df.groupby("voyage_id")["ts"]
    span = group.transform("max") - group.transform("min")
    return df[span >= pd.Timedelta(minutes=cfg.min_voyage_min)]


def _apply(
    name: str,
    step: Any,
    df: pd.DataFrame,
    cfg: CleanConfig,
    report: dict[str, Any],
) -> pd.DataFrame:
    before = len(df)
    out = step(df, cfg)
    report[name] = before - len(out)
    return out


def clean_pipeline(df: pd.DataFrame, cfg: CleanConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run every cleaning rule in order and return ``(clean_df, report)``.

    Order: mobile type, MMSI, positions, duplicates, kinematic NaNs, implied-speed outliers,
    voyage split, short-voyage filter. ``report`` maps each row-removing step to the number of
    rows it dropped, plus ``input_rows``, ``output_rows``, ``kinematics_nulled`` (values set
    to NaN per column, rows kept) and voyage counts. Rows removed by all steps sum to
    ``input_rows - output_rows``.
    """
    report: dict[str, Any] = {"input_rows": len(df)}
    out = _apply("filter_mobile_type", filter_mobile_type, df, cfg, report)
    out = _apply("filter_valid_mmsi", filter_valid_mmsi, out, cfg, report)
    out = _apply("filter_valid_positions", filter_valid_positions, out, cfg, report)
    out = _apply("deduplicate", deduplicate, out, cfg, report)

    nulled_before = out[KINEMATIC_COLUMNS].isna().sum()
    out = nan_invalid_kinematics(out, cfg)
    nulled = out[KINEMATIC_COLUMNS].isna().sum() - nulled_before
    report["kinematics_nulled"] = {col: int(n) for col, n in nulled.items()}

    out = _apply("drop_implied_speed_outliers", drop_implied_speed_outliers, out, cfg, report)
    out = split_voyages(out, cfg)
    report["voyages_before_min_duration"] = int(out["voyage_id"].nunique())
    out = _apply("filter_short_voyages", filter_short_voyages, out, cfg, report)
    report["voyages_kept"] = int(out["voyage_id"].nunique())
    report["output_rows"] = len(out)
    return out, report
