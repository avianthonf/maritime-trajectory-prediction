"""Vessel- and time-disjoint splits for windows.

A vessel is assigned to one group (train, val or test) by hashing its MMSI. A window
then belongs to a split only if its vessel is in that group AND its whole span (history
start to future end) lies inside that split's date range. Windows that fail either test
are labelled "none" and dropped. Validation vessels are further divided, also by hash,
into "val_es" (early stopping) and "calib" (conformal calibration), so a vessel never
contributes to both.
"""

from __future__ import annotations

import hashlib
from datetime import date

import numpy as np
import pandas as pd

from aistraj.config import WindowConfig

DEFAULT_SALT = "aistraj"
DEFAULT_FRACS = (0.70, 0.15, 0.15)
VESSEL_GROUPS = ("train", "val", "test")
WINDOW_SPLITS = ("train", "val_es", "calib", "test")

_NS_PER_DAY = 86_400 * 1_000_000_000
_EPOCH_ORDINAL = date(1970, 1, 1).toordinal()
_NS_PER_S = 1_000_000_000


def _unit_interval(key: str) -> float:
    """Map a string to a deterministic uniform value in [0, 1) via SHA-256."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2.0**64


def vessel_group(mmsi: int, salt: str = DEFAULT_SALT, fracs=DEFAULT_FRACS) -> str:
    """Return "train", "val" or "test" for a vessel, deterministically from its MMSI."""
    f_train, f_val, _ = fracs
    u = _unit_interval(f"{salt}:{int(mmsi)}")
    if u < f_train:
        return "train"
    if u < f_train + f_val:
        return "val"
    return "test"


def calibration_half(mmsi: int, salt: str = DEFAULT_SALT) -> str:
    """Split validation vessels 50/50 into "val_es" and "calib" with a second hash."""
    u = _unit_interval(f"{salt}:calib:{int(mmsi)}")
    return "val_es" if u < 0.5 else "calib"


def _day_ordinal_range(day_ranges: dict[str, tuple[str, str]]) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for name, (start, end) in day_ranges.items():
        if name not in VESSEL_GROUPS:
            raise ValueError(f"unknown split {name!r}; expected one of {VESSEL_GROUPS}")
        lo = date.fromisoformat(start).toordinal()
        hi = date.fromisoformat(end).toordinal()
        if lo > hi:
            raise ValueError(f"day range for {name!r} is reversed: {start} > {end}")
        out[name] = (lo, hi)
    return out


def assign_split(
    t0_ns,
    mmsi,
    day_ranges: dict[str, tuple[str, str]],
    *,
    cfg: WindowConfig | None = None,
    salt: str = DEFAULT_SALT,
    fracs=DEFAULT_FRACS,
    interval_s: int = 60,
) -> np.ndarray:
    """Label windows by split: "train", "val_es", "calib", "test" or "none".

    ``t0_ns`` (UTC epoch nanoseconds of each anchor) and ``mmsi`` broadcast together.
    ``day_ranges`` maps "train", "val" and/or "test" to inclusive ISO date pairs (UTC).
    The span checked is the window's history start through its future end, derived
    from ``cfg`` and the grid step ``interval_s``.
    """
    cfg = cfg or WindowConfig()
    t0, m = np.broadcast_arrays(
        np.atleast_1d(np.asarray(t0_ns, dtype=np.int64)),
        np.atleast_1d(np.asarray(mmsi, dtype=np.int64)),
    )
    history_steps = cfg.history_min * 60 // interval_s
    horizon_steps = cfg.horizon_min * 60 // interval_s
    step_ns = interval_s * _NS_PER_S
    span_start = t0 - (history_steps - 1) * step_ns
    span_end = t0 + horizon_steps * step_ns
    start_day = np.floor_divide(span_start, _NS_PER_DAY) + _EPOCH_ORDINAL
    end_day = np.floor_divide(span_end, _NS_PER_DAY) + _EPOCH_ORDINAL

    vessel_cache: dict[int, tuple[str, str]] = {}
    groups = np.empty(m.shape, dtype=object)
    halves = np.empty(m.shape, dtype=object)
    for idx, vessel in np.ndenumerate(m):
        key = int(vessel)
        if key not in vessel_cache:
            vessel_cache[key] = (
                vessel_group(key, salt, fracs),
                calibration_half(key, salt),
            )
        groups[idx], halves[idx] = vessel_cache[key]

    labels = np.full(m.shape, "none", dtype="<U6")
    for name, (lo, hi) in _day_ordinal_range(day_ranges).items():
        in_span = (start_day >= lo) & (end_day <= hi)
        selected = (groups == name) & in_span
        if name == "val":
            labels[selected] = halves[selected].astype("<U6")
        else:
            labels[selected] = name
    return labels


def check_no_leakage(split_labels, mmsi) -> None:
    """Raise ValueError if any vessel appears under more than one window split.

    Only "train", "val_es", "calib" and "test" are checked; "none" is ignored.
    """
    labels = np.asarray(split_labels).reshape(-1)
    vessels = np.asarray(mmsi).reshape(-1)
    if labels.shape != vessels.shape:
        raise ValueError("split_labels and mmsi must have the same length")
    keep = np.isin(labels, WINDOW_SPLITS)
    pairs = pd.DataFrame({"mmsi": vessels[keep], "split": labels[keep]}).drop_duplicates()
    per_vessel = pairs.groupby("mmsi")["split"].nunique()
    leaked = per_vessel[per_vessel > 1]
    if len(leaked):
        examples = ", ".join(str(v) for v in leaked.index[:5])
        raise ValueError(f"{len(leaked)} vessel(s) appear in more than one split: {examples}")
