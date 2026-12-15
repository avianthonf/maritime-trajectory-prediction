"""Tests for the pre-episode counts of scripts/aci_diagnostics.py.

The pre-episode lookbacks of two episodes can overlap. A stream position must count once.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "aci_diagnostics.py"


def _load():
    spec = importlib.util.spec_from_file_location("aci_diagnostics", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_overlapping_lookbacks_count_each_window_once() -> None:
    diag = _load()
    n = 300
    thr = np.zeros(n)
    thr[100] = np.inf  # lookback [0, 100)
    thr[150] = np.inf  # lookback [0, 150): overlaps the first one
    hit = np.ones(n, dtype=bool)
    hit[:150] = False  # every window before 150 is a miss
    order = np.arange(n)
    row = diag.diagnose_step(thr, hit, np.zeros(n), cap=1.0, t_order=order)
    # Distinct windows are 0..149, so 150 of them, all misses. Summing the lookbacks would
    # give 250 windows.
    assert row["pre_episode_windows"] == 150
    assert row["pre_episode_miss_rate"] == 1.0
    assert row["n_episodes"] == 2


def test_disjoint_lookbacks_are_summed_as_before() -> None:
    diag = _load()
    n = 600
    thr = np.zeros(n)
    thr[300] = np.inf
    thr[500] = np.inf
    hit = np.ones(n, dtype=bool)
    hit[100:300] = False  # misses in the first lookback only
    row = diag.diagnose_step(thr, hit, np.zeros(n), cap=1.0, t_order=np.arange(n))
    assert row["pre_episode_windows"] == 400
    assert row["pre_episode_miss_rate"] == 200 / 400
