"""Quickstart: sample windows, the split fallback and the end-to-end run.

Everything runs on ``data/sample/ais_sample.csv``, with no network access. The end-to-end test
writes to a temporary directory only.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aistraj.config import SplitConfig, VesselShares, load_data_config
from aistraj.data.splits import vessel_split

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "quickstart.py"
SAMPLE = ROOT / "data" / "sample" / "ais_sample.csv"


def _load_script():
    spec = importlib.util.spec_from_file_location("quickstart_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


qs = _load_script()


@pytest.fixture(scope="module")
def sample_arrays() -> dict[str, np.ndarray]:
    return qs.sample_windows(SAMPLE)


def test_sample_gives_twelve_windows_from_three_vessels(sample_arrays) -> None:
    assert len(sample_arrays["Y"]) == 12
    assert len(np.unique(sample_arrays["mmsi"])) == 3


def test_empty_vessel_split_falls_back_to_shared_windows(sample_arrays) -> None:
    splits, meta = qs.assign_sample_splits(sample_arrays, load_data_config().split)
    assert meta["demo_only"] is True
    assert meta["vessel_split_counts"]["val_es"] == 0
    assert set(splits) == set(qs.SPLITS)
    assert all(len(splits[s]["Y"]) == len(sample_arrays["Y"]) for s in qs.SPLITS)


def test_vessel_split_is_used_when_every_split_has_a_window(sample_arrays) -> None:
    shares = (0.25, 0.25, 0.25, 0.25)
    split = SplitConfig(vessel_shares=VesselShares(0.25, 0.25, 0.25, 0.25))
    # One vessel per split, found from the same hash the pipeline uses.
    chosen: dict[str, int] = {}
    for mmsi in range(200_000_000, 200_001_000):
        chosen.setdefault(vessel_split(mmsi, shares, split.hash_salt), mmsi)
        if len(chosen) == 4:
            break
    assert len(chosen) == 4
    arrays = {
        k: (v[:4] if np.ndim(v) > 0 and len(v) == len(sample_arrays["Y"]) else v)
        for k, v in sample_arrays.items()
    }
    arrays["mmsi"] = np.array([chosen[s] for s in qs.SPLITS], dtype=np.int64)

    splits, meta = qs.assign_sample_splits(arrays, split)

    assert meta["demo_only"] is False
    assert meta["windows_per_split"] == {s: 1 for s in qs.SPLITS}
    assert all(set(np.unique(splits[s]["mmsi"])) == {chosen[s]} for s in qs.SPLITS)


def test_quickstart_runs_end_to_end_in_a_temporary_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The quickstart is a demo, not a provenance-bearing result: it must not depend on whether
    # the developer's tree is clean.
    real_evaluate = qs.evaluate
    monkeypatch.setattr(qs, "evaluate", lambda cfg: real_evaluate(cfg, allow_dirty=True))
    processed = tmp_path / "processed"
    runs = tmp_path / "runs"
    assert qs.main(["--processed-dir", str(processed), "--runs-root", str(runs)]) == 0

    for split in qs.SPLITS:
        assert (processed / f"{split}.npz").is_file()
    meta = json.loads((processed / "meta.json").read_text(encoding="utf-8"))
    assert meta["demo_only"] is True

    trained = json.loads((runs / "quickstart" / "summary.json").read_text(encoding="utf-8"))
    assert trained["epochs_completed"] == 2

    summary = pd.read_csv(runs / "eval_quickstart" / "summary.csv", dtype={"horizon": str})
    assert {"stay_still", "cv", "ctrv", "gru"} <= set(summary["model"])
    horizons = set(summary["horizon"])
    assert {"10", "20", "30"} <= horizons
