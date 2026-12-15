"""Largest raw-fix gap inside each window's span (VES-24, ADR 0047).

A window covers 60 one-minute points: the history at t0-29 ... t0 and the target at t0+1 ... t0+30
minutes. The resampler linearly interpolates between raw fixes of one voyage, and it only starts
a new voyage after a silence of more than ``voyage_gap_min``. So a silence of 2 to 10 minutes
inside a voyage becomes straight-line positions that were never observed. This module finds, for
each window, the longest silence between consecutive raw fixes that overlaps the span. It is a
post-hoc flag: it does not change the windows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SPAN_BEFORE_MIN = 29  # history: the first point is t0 - 29 minutes
SPAN_AFTER_MIN = 30  # target: the last point is t0 + 30 minutes
MINUTE_NS = 60 * 1_000_000_000


def dedupe_fixes(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the first raw fix per (mmsi, ts), in file order, as ``clean.deduplicate`` does."""
    return df.drop_duplicates(subset=["mmsi", "ts"], keep="first")


class RawFixIndex:
    """Raw fix times per vessel, sorted, for gap queries.

    ``mmsi`` and ``ts_ns`` give one entry per fix; ``ts_ns`` is int64 nanoseconds since the epoch.
    Duplicate (mmsi, ts) pairs must already be removed with ``dedupe_fixes``.
    """

    def __init__(self, mmsi, ts_ns) -> None:
        m = np.asarray(mmsi, dtype=np.int64).reshape(-1)
        t = np.asarray(ts_ns, dtype=np.int64).reshape(-1)
        if m.shape != t.shape:
            raise ValueError("mmsi and ts_ns must have the same length")
        order = np.lexsort((t, m))
        m = m[order]
        self._ts = t[order]
        uniq, starts = np.unique(m, return_index=True)
        ends = np.append(starts[1:], m.size)
        self._span = {int(v): (int(s), int(e)) for v, s, e in zip(uniq, starts, ends, strict=True)}

    def max_gap_min(self, mmsi, t0_ns) -> np.ndarray:
        """Longest silence, in minutes, between consecutive fixes overlapping each window's span.

        A pair of consecutive fixes overlaps the span when the earlier one is at or before the
        span's end and the later one is after its start. So a silence that begins before the
        window and ends inside it counts. NaN when the vessel has no fixes that bound the span.
        """
        mmsi = np.asarray(mmsi, dtype=np.int64).reshape(-1)
        t0 = np.asarray(t0_ns, dtype=np.int64).reshape(-1)
        if mmsi.shape != t0.shape:
            raise ValueError("mmsi and t0_ns must have the same length")
        out = np.full(t0.shape, np.nan)
        start = t0 - SPAN_BEFORE_MIN * MINUTE_NS
        end = t0 + SPAN_AFTER_MIN * MINUTE_NS
        for i, (m, s_ns, e_ns) in enumerate(zip(mmsi, start, end, strict=True)):
            seg = self._span.get(int(m))
            if seg is None:
                continue
            tt = self._ts[seg[0] : seg[1]]
            n = tt.size
            a = int(np.searchsorted(tt, s_ns, side="right")) - 1  # last fix at or before start
            b = int(np.searchsorted(tt, e_ns, side="left"))  # first fix at or after end
            lo = max(a, 0)
            hi = min(b, n - 1)  # pairs (j, j+1) with j in [lo, hi) overlap the span
            if hi > lo:
                out[i] = np.diff(tt[lo : hi + 1]).max() / MINUTE_NS
        return out
