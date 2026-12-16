"""Vessel-disjoint splits for windows, in two modes (ADR 0008, ADR 0026).

``vessel_date`` (ADR 0008): a vessel is assigned to one group (train, val or test) by hashing
its MMSI. A window then belongs to a split only if its vessel is in that group AND its whole
span (history start to future end) lies inside that split's date range. Windows that fail
either test are labelled "none" and dropped. Validation vessels are further divided, also by
hash, into "val_es" (early stopping) and "calib" (conformal calibration).

``vessel`` (ADR 0026): one hash of the MMSI gives every vessel one of the four window splits
directly, by cumulative shares. No window is dropped and the date ranges are not used.

In both modes a vessel never contributes to two splits.

"Vessel" here means an MMSI. One physical ship can carry two MMSIs, and the hash cannot see that.
March 2024 has two such pairs, IMO 9265756 (calib and test) and IMO 9376024 (train and test), with
371 test windows between them (`docs/eda/03-split-integrity-leakage.md`, ADR 0045). The build does
not group by IMO. `check_no_leakage` takes an optional IMO array and warns about such pairs.
"""

from __future__ import annotations

import hashlib
import warnings
from datetime import date

import numpy as np
import pandas as pd

from aistraj.config import WindowConfig

DEFAULT_SALT = "aistraj"
DEFAULT_FRACS = (0.70, 0.15, 0.15)
VESSEL_GROUPS = ("train", "val", "test")
WINDOW_SPLITS = ("train", "val_es", "calib", "test")

VESSEL_MODE_SPLITS = ("train", "val_es", "calib", "test")
_VESSEL_MODE_NAMESPACE = "vessel-mode"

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


def vessel_split(
    mmsi: int,
    shares: tuple[float, float, float, float],
    salt: str = DEFAULT_SALT,
) -> str:
    """Return "train", "val_es", "calib" or "test" for a vessel (``vessel`` mode, ADR 0026).

    ``shares`` are the vessel fractions in that order and must sum to 1. The hash lies in its
    own namespace, so these groups are not correlated with the ``vessel_date`` groups.
    """
    u = _unit_interval(f"{salt}:{_VESSEL_MODE_NAMESPACE}:{int(mmsi)}")
    edge = 0.0
    for name, share in zip(VESSEL_MODE_SPLITS, shares, strict=True):
        edge += share
        if u < edge:
            return name
    return VESSEL_MODE_SPLITS[-1]  # guards the float sum being a hair under 1


def assign_split_by_vessel(
    mmsi,
    shares: tuple[float, float, float, float],
    *,
    salt: str = DEFAULT_SALT,
) -> np.ndarray:
    """Label every window by its vessel alone: "train", "val_es", "calib" or "test".

    No window is labelled "none" in this mode. ``mmsi`` may be an array of any shape.
    """
    if len(shares) != len(VESSEL_MODE_SPLITS) or abs(sum(shares) - 1.0) > 1e-9:
        raise ValueError(f"shares must be four fractions summing to 1, got {shares}")
    m = np.atleast_1d(np.asarray(mmsi, dtype=np.int64))
    cache: dict[int, str] = {}
    labels = np.empty(m.shape, dtype="<U6")
    for idx, vessel in np.ndenumerate(m):
        key = int(vessel)
        if key not in cache:
            cache[key] = vessel_split(key, shares, salt)
        labels[idx] = cache[key]
    return labels


def check_no_leakage(split_labels, mmsi, imo=None) -> None:
    """Raise ValueError if any vessel appears under more than one window split.

    Only "train", "val_es", "calib" and "test" are checked; "none" is ignored. If ``imo`` (one
    value per window) is given, a physical ship whose IMO spans two splits under different MMSIs
    gets a ``UserWarning``. The MMSI check cannot see such pairs (ADR 0045).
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
    if imo is not None:
        _warn_imo_twins(labels, np.asarray(imo, dtype=object).reshape(-1), keep)


_IMO_PLACEHOLDERS = frozenset({"", "nan", "none", "null", "unknown", "0"})


def _warn_imo_twins(labels: np.ndarray, imo: np.ndarray, keep: np.ndarray) -> None:
    if imo.shape != labels.shape:
        raise ValueError("imo must have the same length as split_labels")
    ids = pd.Series(imo[keep]).astype(str).str.strip()
    known = ~ids.str.lower().isin(_IMO_PLACEHOLDERS).to_numpy()
    pairs = pd.DataFrame({"imo": ids.to_numpy()[known], "split": labels[keep][known]})
    per_imo = pairs.drop_duplicates().groupby("imo")["split"].nunique()
    twins = per_imo[per_imo > 1]
    if len(twins):
        examples = ", ".join(str(v) for v in twins.index[:5])
        warnings.warn(
            f"{len(twins)} IMO number(s) appear under more than one split: {examples}",
            UserWarning,
            stacklevel=3,
        )
