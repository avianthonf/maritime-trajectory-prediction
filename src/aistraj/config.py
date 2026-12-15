"""Typed data-pipeline configuration, loaded from ``configs/data.yaml``.

The dataclass defaults mirror the YAML file, so the package works without a file and a test
can check that the two stay in step. ``config_hash`` gives the stable key used by caches.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_CONFIG = REPO_ROOT / "configs" / "data.yaml"
SPLIT_MODES: tuple[str, ...] = ("vessel_date", "vessel")


@dataclass(frozen=True)
class BBox:
    """Geographic box in decimal degrees (inclusive bounds)."""

    lat_min: float = 55.0
    lat_max: float = 58.0
    lon_min: float = 10.3
    lon_max: float = 13.0


@dataclass(frozen=True)
class CleanConfig:
    """Thresholds for ``aistraj.data.clean``."""

    keep_mobile_types: tuple[str, ...] = ("Class A",)
    mmsi_first_digit_min: int = 2
    mmsi_first_digit_max: int = 7
    bbox: BBox = field(default_factory=BBox)
    sog_max_valid_kn: float = 50.0
    implied_speed_max_kn: float = 40.0
    voyage_gap_min: int = 10
    min_voyage_min: int = 60


@dataclass(frozen=True)
class ResampleConfig:
    """Regular grid for ``aistraj.data.resample``."""

    interval_s: int = 60
    # ADR 0046: history and anchor from fixes at or before each grid time; targets stay
    # interpolated. Not hashed while False, so the main build keeps its hash.
    causal_anchor: bool = False


@dataclass(frozen=True)
class WindowConfig:
    """Sliding-window and evaluation settings for the models."""

    history_min: int = 30
    horizon_min: int = 30
    eval_horizons_min: tuple[int, ...] = (10, 20, 30)
    stride_min: int = 5
    min_median_sog_kn: float = 1.0
    # ``flag_speed_mismatch`` threshold: median |reported SOG - implied speed| in knots (ADR 0027).
    speed_mismatch_kn: float = 10.0


@dataclass(frozen=True)
class SplitFractions:
    """Share of vessels (MMSIs) per split. Must sum to 1."""

    train: float = 0.70
    val: float = 0.15
    test: float = 0.15

    def __post_init__(self) -> None:
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"vessel_frac must sum to 1, got {total}")


@dataclass(frozen=True)
class DateRanges:
    """Inclusive ISO date bounds ``(first, last)`` for each split."""

    train: tuple[str, str] = ("2024-03-01", "2024-03-18")
    val: tuple[str, str] = ("2024-03-19", "2024-03-22")
    test: tuple[str, str] = ("2024-03-23", "2024-03-28")


@dataclass(frozen=True)
class VesselShares:
    """Share of vessels per window split when ``SplitConfig.mode == "vessel"``. Sums to 1."""

    train: float = 0.70
    val_es: float = 0.05
    calib: float = 0.10
    test: float = 0.15

    def __post_init__(self) -> None:
        total = self.train + self.val_es + self.calib + self.test
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"vessel_shares must sum to 1, got {total}")


@dataclass(frozen=True)
class SplitConfig:
    """Vessel-level split: vessels are assigned to splits, never windows.

    ``mode`` selects how windows get a split (ADR 0026). ``"vessel_date"`` (ADR 0008) keeps a
    window only when its vessel's group matches the window's date block, and labels the rest
    "none". ``"vessel"`` labels every window by its vessel alone, using ``vessel_shares``; the
    date ranges are then not used for the labels.
    """

    mode: str = "vessel_date"
    vessel_shares: VesselShares = field(default_factory=VesselShares)
    vessel_frac: SplitFractions = field(default_factory=SplitFractions)
    days: DateRanges = field(default_factory=DateRanges)
    pilot_days: DateRanges = field(
        default_factory=lambda: DateRanges(
            train=("2024-03-01", "2024-03-04"),
            val=("2024-03-05", "2024-03-05"),
            test=("2024-03-06", "2024-03-07"),
        )
    )
    hash_salt: str = "aistraj"

    def __post_init__(self) -> None:
        if self.mode not in SPLIT_MODES:
            raise ValueError(f"split.mode must be one of {SPLIT_MODES}, got {self.mode!r}")


@dataclass(frozen=True)
class DataConfig:
    """Everything the data pipeline reads."""

    clean: CleanConfig = field(default_factory=CleanConfig)
    resample: ResampleConfig = field(default_factory=ResampleConfig)
    windows: WindowConfig = field(default_factory=WindowConfig)
    split: SplitConfig = field(default_factory=SplitConfig)


def _strict(cls: type, section: Mapping[str, Any], where: str) -> dict[str, Any]:
    """Return ``section`` as kwargs for ``cls``, rejecting keys the dataclass does not have."""
    known = {f.name for f in fields(cls)}
    unknown = set(section) - known
    if unknown:
        raise ValueError(f"unknown keys in {where}: {sorted(unknown)}")
    return dict(section)


def _date_ranges(section: Mapping[str, Any], where: str) -> DateRanges:
    kwargs = _strict(DateRanges, section, where)
    return DateRanges(**{k: tuple(v) for k, v in kwargs.items()})


def load_data_config(path: str | Path = DEFAULT_DATA_CONFIG) -> DataConfig:
    """Parse the YAML file at ``path`` into a ``DataConfig``.

    Lists become tuples, nested mappings become their dataclasses, and unknown keys raise
    ``ValueError`` so a typo in the YAML cannot silently fall back to a default.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    clean_kw = _strict(CleanConfig, raw["clean"], "clean")
    clean_kw["keep_mobile_types"] = tuple(clean_kw["keep_mobile_types"])
    clean_kw["bbox"] = BBox(**_strict(BBox, clean_kw["bbox"], "clean.bbox"))

    windows_kw = _strict(WindowConfig, raw["windows"], "windows")
    windows_kw["eval_horizons_min"] = tuple(windows_kw["eval_horizons_min"])

    split_raw = raw["split"]
    split_kw = _strict(SplitConfig, split_raw, "split")
    split_kw["vessel_frac"] = SplitFractions(
        **_strict(SplitFractions, split_raw["vessel_frac"], "split.vessel_frac")
    )
    split_kw["vessel_shares"] = VesselShares(
        **_strict(VesselShares, split_raw.get("vessel_shares", {}), "split.vessel_shares")
    )
    split_kw["days"] = _date_ranges(split_raw["days"], "split.days")
    split_kw["pilot_days"] = _date_ranges(split_raw["pilot_days"], "split.pilot_days")

    return DataConfig(
        clean=CleanConfig(**clean_kw),
        resample=ResampleConfig(**_strict(ResampleConfig, raw["resample"], "resample")),
        windows=WindowConfig(**windows_kw),
        split=SplitConfig(**split_kw),
    )


# Fields added after the main build (hash b8df54efb1b3) are left out of the hash while they hold
# their default. Then every config that existed before the field did keeps its hash and its
# cached and built data stays valid (ADR 0026). A non-default value is hashed as usual.
_HASH_OPTIONAL_FIELDS: tuple[tuple[str, str], ...] = (
    ("split", "mode"),
    ("split", "vessel_shares"),
    ("windows", "speed_mismatch_kn"),
    ("resample", "causal_anchor"),
)


def _hash_payload(obj: Any) -> dict[str, Any]:
    payload = asdict(obj)
    if isinstance(obj, DataConfig):
        defaults = asdict(DataConfig())
        for section, name in _HASH_OPTIONAL_FIELDS:
            if payload[section][name] == defaults[section][name]:
                del payload[section][name]
    return payload


def config_hash(obj: Any) -> str:
    """Return a 12-character sha256 of the sorted JSON of a config dataclass.

    Used as a cache key: a change to any field, however nested, changes the hash. The
    exception is a field listed in ``_HASH_OPTIONAL_FIELDS`` while it holds its default.
    """
    payload = json.dumps(_hash_payload(obj), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
