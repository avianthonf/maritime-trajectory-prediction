"""Tests for the paired ablation table (aistraj.eval.ablation) on small synthetic arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from aistraj.eval.ablation import (
    COLUMNS,
    ablation_paired_table,
    group_arms,
    read_per_window,
    seed_averaged,
)
from aistraj.eval.run import resolve_config

REPO = Path(__file__).resolve().parents[1]


def _vessels(rng: np.random.Generator, n_vessels: int) -> np.ndarray:
    """MMSI of each window: vessels with different numbers of windows."""
    sizes = rng.integers(5, 60, size=n_vessels)
    return np.repeat(np.arange(1000, 1000 + n_vessels), sizes)


def test_group_arms_keeps_only_seeded_names() -> None:
    names = ["cv", "stay_still", "reference_s1", "reference_s0", "loss_beta_nll_s2", "history10_s0"]
    arms = group_arms(names)
    assert arms == {
        "history10": ["history10_s0"],
        "loss_beta_nll": ["loss_beta_nll_s2"],
        "reference": ["reference_s0", "reference_s1"],
    }


def test_known_difference_is_recovered_exactly() -> None:
    rng = np.random.default_rng(0)
    mmsi = _vessels(rng, n_vessels=40)
    ref = 50.0 + rng.normal(0.0, 10.0, size=(mmsi.size, 3))
    per_window = {f"reference_s{s}": ref for s in range(3)}
    per_window.update({f"arm_s{s}": ref - 7.0 for s in range(3)})
    arms = {
        "reference": [f"reference_s{s}" for s in range(3)],
        "arm": [f"arm_s{s}" for s in range(3)],
    }

    table = ablation_paired_table(per_window, mmsi, arms, "reference", n_boot=200, seed=0)

    assert list(table.columns) == COLUMNS
    assert set(table["arm"]) == {"arm"}
    np.testing.assert_allclose(table["mean_diff_m"], -7.0, atol=1e-9)
    np.testing.assert_allclose(table["median_diff_m"], -7.0, atol=1e-9)
    # Every resample of a constant difference is the same value, so the interval collapses.
    np.testing.assert_allclose(table["mean_ci_lo"], -7.0, atol=1e-9)
    np.testing.assert_allclose(table["mean_ci_hi"], -7.0, atol=1e-9)
    assert list(table["horizon_min"]) == [10, 20, 30]


def test_seed_averaging_uses_the_mean_over_seeds() -> None:
    rng = np.random.default_rng(1)
    mmsi = _vessels(rng, n_vessels=30)
    base = rng.uniform(10.0, 100.0, size=(mmsi.size, 3))
    per_window = {f"reference_s{s}": base for s in range(3)}
    # Seed offsets 0, 1 and 2 metres: the arm averages to base + 1, not to any single seed.
    per_window.update({f"arm_s{s}": base + float(s) for s in range(3)})
    arms = {
        "reference": [f"reference_s{s}" for s in range(3)],
        "arm": [f"arm_s{s}" for s in range(3)],
    }

    np.testing.assert_allclose(seed_averaged(per_window, arms["arm"]), base + 1.0)
    table = ablation_paired_table(per_window, mmsi, arms, "reference", n_boot=200, seed=0)

    np.testing.assert_allclose(table["mean_diff_m"], 1.0, atol=1e-9)
    # Per-seed mean errors are base mean + 0, + 1, + 2: their sample sd over seeds is 1.
    np.testing.assert_allclose(table["seed_sd_m"], 1.0, atol=1e-9)


def test_ci_covers_the_true_difference_under_vessel_effects() -> None:
    rng = np.random.default_rng(2)
    mmsi = _vessels(rng, n_vessels=60)
    vessel_effect = rng.normal(0.0, 5.0, size=60)
    index = np.searchsorted(np.unique(mmsi), mmsi)
    ref = 30.0 + vessel_effect[index][:, None] + rng.normal(0.0, 3.0, size=(mmsi.size, 3))
    per_window = {}
    for s in range(3):
        # Each arm seed is the reference shifted by -4 m, with its own noise.
        per_window[f"reference_s{s}"] = ref + rng.normal(0.0, 0.5, size=ref.shape)
        per_window[f"arm_s{s}"] = ref - 4.0 + rng.normal(0.0, 2.0, size=ref.shape)
    arms = {
        "reference": [f"reference_s{s}" for s in range(3)],
        "arm": [f"arm_s{s}" for s in range(3)],
    }

    table = ablation_paired_table(per_window, mmsi, arms, "reference", n_boot=1000, seed=0)

    assert np.all(table["mean_ci_lo"] <= -4.0)
    assert np.all(table["mean_ci_hi"] >= -4.0)
    assert np.all(table["mean_ci_lo"] <= table["mean_diff_m"])
    assert np.all(table["mean_diff_m"] <= table["mean_ci_hi"])
    assert np.all(table["mean_ci_hi"] - table["mean_ci_lo"] > 0.0)
    assert set(table["n_vessels"]) == {len(np.unique(mmsi))}
    assert set(table["n_windows"]) == {mmsi.size}


def test_six_arms_give_eighteen_rows_and_skip_the_reference() -> None:
    rng = np.random.default_rng(3)
    mmsi = _vessels(rng, n_vessels=25)
    arm_names = [
        "reference",
        "history10",
        "history20",
        "nostatic",
        "loss_mse",
        "loss_nll",
        "loss_beta_nll",
    ]
    per_window = {}
    for arm in arm_names:
        for s in range(3):
            per_window[f"{arm}_s{s}"] = rng.uniform(10.0, 90.0, size=(mmsi.size, 3))
    per_window["cv"] = rng.uniform(10.0, 90.0, size=(mmsi.size, 3))
    arms = group_arms(list(per_window))
    assert set(arms) == set(arm_names)

    table = ablation_paired_table(per_window, mmsi, arms, "reference", n_boot=50, seed=0)

    assert len(table) == 18
    assert "reference" not in set(table["arm"])
    assert {tuple(g) for _, g in table.groupby("arm")["horizon_min"]} == {(10, 20, 30)}


def test_read_per_window_round_trips_through_npz(tmp_path: Path) -> None:
    mmsi = np.array([1, 1, 2, 3])
    path = tmp_path / "per_window_errors.npz"
    np.savez_compressed(path, mmsi=mmsi, reference_s0=np.ones((4, 3)), cv=np.zeros((4, 3)))
    per_window, got = read_per_window(path)
    assert set(per_window) == {"reference_s0", "cv"}
    np.testing.assert_array_equal(got, mmsi)
    assert per_window["reference_s0"].dtype == np.float64


def test_missing_reference_and_bad_shapes_are_rejected() -> None:
    mmsi = np.arange(10) % 3
    per_window = {"a_s0": np.zeros((10, 3)), "reference_s0": np.zeros((10, 3))}
    with pytest.raises(ValueError, match="reference arm"):
        ablation_paired_table(per_window, mmsi, {"a": ["a_s0"]}, "reference", n_boot=10)
    per_window["a_s0"] = np.zeros((9, 3))
    with pytest.raises(ValueError, match="expected shape"):
        ablation_paired_table(
            per_window, mmsi, {"a": ["a_s0"], "reference": ["reference_s0"]}, "reference", n_boot=10
        )


def test_v2_config_names_seven_arms_with_three_seeds_each() -> None:
    raw = yaml.safe_load((REPO / "configs" / "eval_ablations_v2.yaml").read_text(encoding="utf-8"))
    cfg = resolve_config(raw)
    names = [m["name"] for m in cfg["models"]]
    arms = group_arms(names)
    assert len(arms) == 7
    assert all(len(members) == 3 for members in arms.values())
    assert {"stay_still", "cv"} <= set(names)
    assert cfg["reference_model"] == "cv"
    assert cfg["energy_samples"] == 0
