"""Tests for the raw-fix gap flag on tiny synthetic fix tables (no data files)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aistraj.data.gaps import MINUTE_NS, RawFixIndex, dedupe_fixes

T0 = 1_700_000_000 * 1_000_000_000  # an arbitrary anchor time, ns


def _minutes(mins):
    return T0 + np.asarray(mins, dtype=np.int64) * MINUTE_NS


def _gap_at(fixes_by_vessel, vessel, t0_min):
    mmsi, ts = [], []
    for v, mins in fixes_by_vessel.items():
        mmsi += [v] * len(mins)
        ts += list(_minutes(mins))
    idx = RawFixIndex(mmsi, ts)
    return idx.max_gap_min(np.array([vessel]), np.array([T0 + t0_min * MINUTE_NS]))[0]


def test_contiguous_fixes_have_a_one_minute_gap():
    fixes = {1: list(range(-40, 41))}
    assert _gap_at(fixes, 1, 0) == 1.0


def test_silence_inside_the_span_is_measured():
    # 6-minute hole between minutes 5 and 11, inside the history-to-target span [-29, 30].
    mins = [m for m in range(-29, 31) if not (5 < m < 11)]
    assert _gap_at({1: mins}, 1, 0) == 6.0


def test_silence_entirely_before_the_span_is_ignored():
    # The hole from -50 to -45 ends before the span starts at -29, so the span is contiguous.
    mins = [-60, -50] + list(range(-45, 31))
    assert _gap_at({1: mins}, 1, 0) == 1.0


def test_silence_straddling_the_start_counts():
    # Last fix before the span is -40; the next is -20. The silence overlaps [-29, 30].
    mins = [-40] + list(range(-20, 31))
    assert _gap_at({1: mins}, 1, 0) == 20.0


def test_silence_straddling_the_end_counts():
    # The last fix inside the span is 10 and the next fix is 40, after the span ends at 30.
    # The pair (10, 40) overlaps the span, so the 30-minute silence counts.
    mins = list(range(-29, 11)) + [40]
    assert _gap_at({1: mins}, 1, 0) == 30.0


def test_gap_is_per_vessel():
    fixes = {1: list(range(-29, 31)), 2: [-29, -10] + list(range(-9, 31))}
    assert _gap_at(fixes, 1, 0) == 1.0
    assert _gap_at(fixes, 2, 0) == 19.0


def test_vessel_without_fixes_is_nan():
    assert np.isnan(_gap_at({1: list(range(-29, 31))}, 2, 0))


def test_dedupe_keeps_first_fix_per_vessel_time():
    df = pd.DataFrame(
        {
            "mmsi": [1, 1, 1],
            "ts": pd.to_datetime([T0, T0, T0 + MINUTE_NS], utc=True),
            "sog": [5.0, 9.0, 6.0],
        }
    )
    out = dedupe_fixes(df)
    assert out["sog"].tolist() == [5.0, 6.0]


def test_batch_query_matches_single_queries():
    mins = [m for m in range(-29, 31) if m not in (0, 1, 2)]
    idx = RawFixIndex(np.full(len(mins), 1), _minutes(mins))
    t0 = np.array([T0, T0 - 40 * MINUTE_NS])
    out = idx.max_gap_min(np.array([1, 1]), t0)
    assert out.tolist() == [4.0, 1.0]
