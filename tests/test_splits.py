"""Tests for aistraj.data.splits: deterministic vessel groups, date ranges, leakage checks."""

import warnings

import numpy as np
import pandas as pd
import pytest

from aistraj.data import splits as s
from aistraj.data.windows import WindowConfig

DAY_RANGES = {
    "train": ("2026-01-01", "2026-03-10"),
    "val": ("2026-03-11", "2026-03-20"),
    "test": ("2026-03-21", "2026-12-31"),
}


def _ns(iso: str) -> int:
    return int(pd.Timestamp(iso, tz="UTC").value)


def _first_mmsi_in(group: str, start: int = 1) -> int:
    m = start
    while s.vessel_group(m) != group:
        m += 1
    return m


def test_vessel_group_is_deterministic() -> None:
    first = [s.vessel_group(m) for m in range(1000)]
    second = [s.vessel_group(m) for m in range(1000)]
    assert first == second


def test_salt_changes_assignment() -> None:
    a = [s.vessel_group(m, salt="one") for m in range(2000)]
    b = [s.vessel_group(m, salt="two") for m in range(2000)]
    assert a != b


def test_vessel_group_fractions_on_random_mmsis() -> None:
    rng = np.random.default_rng(42)
    mmsis = rng.choice(np.arange(200_000_000, 800_000_000), size=20_000, replace=False)
    groups = [s.vessel_group(int(m)) for m in mmsis]
    for name, target in (("train", 0.70), ("val", 0.15), ("test", 0.15)):
        frac = groups.count(name) / len(groups)
        assert abs(frac - target) <= 0.015, (name, frac)


def test_calibration_half_is_about_even() -> None:
    rng = np.random.default_rng(7)
    mmsis = rng.choice(np.arange(200_000_000, 800_000_000), size=20_000, replace=False)
    halves = [s.calibration_half(int(m)) for m in mmsis]
    frac = halves.count("val_es") / len(halves)
    assert abs(frac - 0.5) <= 0.015


def test_calibration_half_independent_of_vessel_group() -> None:
    val_vessels = [m for m in range(1, 5000) if s.vessel_group(m) == "val"]
    halves = {s.calibration_half(m) for m in val_vessels}
    assert halves == {"val_es", "calib"}


def test_window_inside_group_and_days_is_labelled() -> None:
    train_vessel = _first_mmsi_in("train")
    t0 = _ns("2026-02-01T12:00:00")
    labels = s.assign_split(t0, train_vessel, DAY_RANGES)
    assert labels.tolist() == ["train"]


def test_window_of_wrong_vessel_group_is_discarded() -> None:
    test_vessel = _first_mmsi_in("test")
    t0 = _ns("2026-02-01T12:00:00")  # inside the train days, but vessel is test
    assert s.assign_split(t0, test_vessel, DAY_RANGES).tolist() == ["none"]


def test_window_spanning_midnight_into_other_days_is_discarded() -> None:
    train_vessel = _first_mmsi_in("train")
    # history starts 23:21 on 2026-03-10 (train day), future ends 00:20 on 03-11 (val day)
    t0 = _ns("2026-03-10T23:50:00")
    assert s.assign_split(t0, train_vessel, DAY_RANGES).tolist() == ["none"]


def test_window_fully_before_midnight_is_kept() -> None:
    train_vessel = _first_mmsi_in("train")
    t0 = _ns("2026-03-10T23:00:00")  # span ends 23:30 on 03-10 (train day)
    assert s.assign_split(t0, train_vessel, DAY_RANGES).tolist() == ["train"]


def test_span_end_on_range_boundary_is_inclusive() -> None:
    train_vessel = _first_mmsi_in("train")
    # future ends exactly at 23:59 on the last train day
    t0 = _ns("2026-03-10T23:29:00")
    assert s.assign_split(t0, train_vessel, DAY_RANGES).tolist() == ["train"]


def test_val_windows_get_calibration_half_label() -> None:
    val_vessel = _first_mmsi_in("val")
    t0 = _ns("2026-03-15T10:00:00")
    expected = s.calibration_half(val_vessel)
    assert s.assign_split(t0, val_vessel, DAY_RANGES).tolist() == [expected]
    assert expected in ("val_es", "calib")


def test_assign_split_vectorised_matches_scalar() -> None:
    train_vessel = _first_mmsi_in("train")
    test_vessel = _first_mmsi_in("test")
    t0 = np.array(
        [_ns("2026-02-01T12:00:00"), _ns("2026-03-10T23:50:00"), _ns("2026-05-01T00:00:00")]
    )
    mm = np.array([train_vessel, train_vessel, test_vessel])
    labels = s.assign_split(t0, mm, DAY_RANGES)
    assert labels.tolist() == ["train", "none", "test"]


def test_history_and_horizon_come_from_config() -> None:
    train_vessel = _first_mmsi_in("train")
    t0 = _ns("2026-03-10T23:50:00")
    # with a 1-minute history and horizon the window ends at 23:51, still on a train day
    cfg = WindowConfig(history_min=1, horizon_min=1)
    assert s.assign_split(t0, train_vessel, DAY_RANGES, cfg=cfg).tolist() == ["train"]


def test_reversed_day_range_is_rejected() -> None:
    with pytest.raises(ValueError, match="reversed"):
        s.assign_split(_ns("2026-02-01T00:00:00"), 1, {"train": ("2026-02-02", "2026-02-01")})


def test_check_no_leakage_passes_on_clean_labels() -> None:
    labels = np.array(["train", "train", "val_es", "calib", "test", "none"])
    mm = np.array([1, 1, 2, 3, 4, 1])
    s.check_no_leakage(labels, mm)  # does not raise


def test_check_no_leakage_raises_on_vessel_in_train_and_test() -> None:
    labels = np.array(["train", "test", "train"])
    mm = np.array([9, 9, 10])
    with pytest.raises(ValueError, match="more than one split"):
        s.check_no_leakage(labels, mm)


def test_check_no_leakage_raises_on_vessel_in_both_calibration_halves() -> None:
    labels = np.array(["val_es", "calib"])
    mm = np.array([5, 5])
    with pytest.raises(ValueError, match="more than one split"):
        s.check_no_leakage(labels, mm)


def test_check_no_leakage_ignores_none_labels() -> None:
    labels = np.array(["none", "train", "none"])
    mm = np.array([9, 10, 9])
    s.check_no_leakage(labels, mm)


def test_check_no_leakage_warns_when_one_imo_spans_two_mmsis_in_two_splits() -> None:
    # Two MMSIs of one ship (IMO 9265756), one in calib and one in test: the MMSI check passes.
    labels = np.array(["calib", "test", "train"])
    mm = np.array([538010082, 314843000, 1])
    imo = np.array(["9265756", "9265756", "1234567"])
    with pytest.warns(UserWarning, match="IMO"):
        s.check_no_leakage(labels, mm, imo=imo)


def test_check_no_leakage_ignores_placeholder_imo_values() -> None:
    labels = np.array(["calib", "test"])
    mm = np.array([538010082, 314843000])
    imo = np.array(["Unknown", "0"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s.check_no_leakage(labels, mm, imo=imo)


def test_check_no_leakage_imo_length_must_match_labels() -> None:
    with pytest.raises(ValueError, match="same length"):
        s.check_no_leakage(np.array(["train", "test"]), np.array([1, 2]), imo=np.array(["1"]))


def test_assigned_splits_never_leak_across_vessels() -> None:
    rng = np.random.default_rng(3)
    mmsis = rng.choice(np.arange(200_000_000, 800_000_000), size=2000, replace=False)
    # three windows per vessel, spread over the train, val and test date ranges
    starts = ["2026-02-01T12:00:00", "2026-03-15T12:00:00", "2026-06-01T12:00:00"]
    t0 = np.concatenate([np.full(len(mmsis), _ns(iso)) for iso in starts])
    mm = np.tile(mmsis, len(starts))
    labels = s.assign_split(t0, mm, DAY_RANGES)
    assert set(labels.tolist()) >= {"train", "val_es", "calib", "test"}
    s.check_no_leakage(labels, mm)


# --- vessel mode (ADR 0026) -------------------------------------------------------------

SHARES = (0.70, 0.05, 0.10, 0.15)


def _random_mmsis(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(np.arange(200_000_000, 800_000_000), size=n, replace=False)


def test_vessel_mode_shares_are_near_target() -> None:
    mmsis = _random_mmsis(40_000, seed=11)
    labels = s.assign_split_by_vessel(mmsis, SHARES)
    for name, target in zip(s.VESSEL_MODE_SPLITS, SHARES, strict=True):
        frac = float(np.mean(labels == name))
        assert abs(frac - target) <= 0.01, (name, frac)


def test_vessel_mode_labels_every_window_and_never_none() -> None:
    # windows of the same vessel on any date get the same label; none is ever produced
    mmsis = np.array([1, 1, 2, 3, 3, 3])
    labels = s.assign_split_by_vessel(mmsis, SHARES)
    assert set(labels.tolist()) <= set(s.VESSEL_MODE_SPLITS)
    assert labels[0] == labels[1] and labels[3] == labels[4] == labels[5]


def test_vessel_mode_is_deterministic_and_salted() -> None:
    mmsis = _random_mmsis(2000, seed=5)
    a = s.assign_split_by_vessel(mmsis, SHARES)
    b = s.assign_split_by_vessel(mmsis, SHARES)
    c = s.assign_split_by_vessel(mmsis, SHARES, salt="other")
    assert a.tolist() == b.tolist()
    assert a.tolist() != c.tolist()


def test_vessel_mode_leakage_free_on_random_vessels() -> None:
    mmsis = _random_mmsis(5000, seed=2)
    mm = np.tile(mmsis, 4)  # four windows per vessel
    labels = s.assign_split_by_vessel(mm, SHARES)
    s.check_no_leakage(labels, mm)
    assert set(labels.tolist()) == set(s.VESSEL_MODE_SPLITS)


def test_vessel_mode_rejects_shares_that_do_not_sum_to_one() -> None:
    with pytest.raises(ValueError, match="summing to 1"):
        s.assign_split_by_vessel([1, 2], (0.7, 0.05, 0.10, 0.20))


def test_vessel_mode_vessel_split_returns_known_names() -> None:
    names = {s.vessel_split(int(m), SHARES) for m in range(1, 500)}
    assert names <= set(s.VESSEL_MODE_SPLITS)


def test_unknown_split_mode_is_rejected() -> None:
    from aistraj.config import SplitConfig

    with pytest.raises(ValueError, match="split.mode"):
        SplitConfig(mode="weekly")
