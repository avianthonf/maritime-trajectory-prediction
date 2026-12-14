"""Tests for the vessel-cluster bootstrap."""

from __future__ import annotations

import time

import numpy as np
import pytest

from aistraj.eval.bootstrap import cluster_bootstrap_ci, paired_difference_ci


def _vessel_data(rng: np.random.Generator, n_vessels: int, mean: float = 0.0):
    """Vessel effects plus window noise. Vessel sizes vary, so windows per vessel differ."""
    sizes = rng.integers(5, 60, size=n_vessels)
    effects = rng.normal(0.0, 2.0, size=n_vessels)
    clusters = np.repeat(np.arange(n_vessels), sizes)
    values = mean + effects[clusters] + rng.normal(0.0, 1.0, size=clusters.size)
    return values, clusters


def test_estimate_is_the_plain_mean() -> None:
    values = np.array([1.0, 2.0, 3.0, 10.0])
    clusters = np.array([0, 0, 1, 1])
    est, lo, hi = cluster_bootstrap_ci(values, clusters, n_boot=200, seed=0)
    assert est == pytest.approx(4.0)
    assert lo <= est <= hi


def test_ci_contains_true_mean_in_simulation() -> None:
    # The interval should cover the true mean about 95 % of the time.
    hits = 0
    trials = 200
    for t in range(trials):
        rng = np.random.default_rng(1000 + t)
        values, clusters = _vessel_data(rng, n_vessels=30, mean=5.0)
        _, lo, hi = cluster_bootstrap_ci(values, clusters, n_boot=200, seed=t)
        hits += lo <= 5.0 <= hi
    assert hits / trials > 0.85


def test_fewer_clusters_give_wider_interval() -> None:
    def width(n_vessels: int) -> float:
        rng = np.random.default_rng(7)
        values, clusters = _vessel_data(rng, n_vessels=n_vessels)
        _, lo, hi = cluster_bootstrap_ci(values, clusters, n_boot=500, seed=0)
        return hi - lo

    assert width(15) > width(300)


def test_window_level_resampling_would_be_too_narrow() -> None:
    # Vessel effects make windows dependent. A bootstrap over windows ignores that and is
    # too narrow, which is why ADR 0013 resamples vessels.
    rng = np.random.default_rng(3)
    values, clusters = _vessel_data(rng, n_vessels=25)
    _, lo_c, hi_c = cluster_bootstrap_ci(values, clusters, n_boot=500, seed=0)
    idx = np.random.default_rng(0).integers(0, values.size, size=(500, values.size))
    window_means = values[idx].mean(axis=1)
    assert (hi_c - lo_c) > (np.quantile(window_means, 0.975) - np.quantile(window_means, 0.025))


def test_custom_statistic_median_runs() -> None:
    rng = np.random.default_rng(5)
    values, clusters = _vessel_data(rng, n_vessels=40)
    est, lo, hi = cluster_bootstrap_ci(values, clusters, n_boot=100, seed=1, stat=np.median)
    assert est == pytest.approx(np.median(values))
    assert lo < hi


def test_paired_difference_detects_a_real_gap() -> None:
    rng = np.random.default_rng(11)
    values, clusters = _vessel_data(rng, n_vessels=50)
    err_a = values + 1.0
    err_b = values  # model A is worse by exactly 1 m
    est, lo, hi = paired_difference_ci(err_a, err_b, clusters, n_boot=300, seed=0)
    assert est == pytest.approx(1.0)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


def test_paired_difference_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        paired_difference_ci(np.zeros(4), np.zeros(5), np.zeros(4))


def test_bad_inputs_raise() -> None:
    with pytest.raises(ValueError):
        cluster_bootstrap_ci(np.zeros((2, 2)), np.zeros(4))
    with pytest.raises(ValueError):
        cluster_bootstrap_ci(np.zeros(3), np.zeros(4))
    with pytest.raises(ValueError):
        cluster_bootstrap_ci(np.zeros(3), np.zeros(3), ci=1.5)


def test_hundred_thousand_windows_1000_resamples_is_fast() -> None:
    rng = np.random.default_rng(0)
    n_vessels = 400
    clusters = rng.integers(0, n_vessels, size=100_000)
    values = rng.normal(100.0, 30.0, size=100_000) + rng.normal(0, 20, size=n_vessels)[clusters]
    t0 = time.perf_counter()
    est, lo, hi = cluster_bootstrap_ci(values, clusters, n_boot=1000, seed=0)
    elapsed = time.perf_counter() - t0
    assert lo < est < hi
    assert elapsed < 10.0, f"bootstrap took {elapsed:.2f} s"


def test_median_difference_matches_brute_force_resampling() -> None:
    from aistraj.eval.bootstrap import paired_median_difference_ci

    rng = np.random.default_rng(11)
    clusters = np.repeat(np.arange(12) * 7 + 3, rng.integers(1, 9, size=12))
    a = rng.gamma(2.0, 50.0, size=clusters.size)
    b = a + rng.normal(5.0, 30.0, size=clusters.size)
    n_boot, seed = 300, 4
    est, lo, hi = paired_median_difference_ci(a, b, clusters, n_boot=n_boot, seed=seed)
    # Brute force with the same draws: expand each resample and take np.median directly.
    uniq, codes = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(codes.reshape(-1) == c) for c in range(len(uniq))]
    draws = np.random.default_rng(seed).integers(0, len(uniq), size=(n_boot, len(uniq)))
    diffs = np.array(
        [
            np.median(a[np.concatenate([members[c] for c in row])])
            - np.median(b[np.concatenate([members[c] for c in row])])
            for row in draws
        ]
    )
    assert est == pytest.approx(np.median(a) - np.median(b))
    assert lo == pytest.approx(np.quantile(diffs, 0.025))
    assert hi == pytest.approx(np.quantile(diffs, 0.975))


def test_median_difference_of_a_pure_shift_is_exact() -> None:
    from aistraj.eval.bootstrap import paired_median_difference_ci

    rng = np.random.default_rng(2)
    b = rng.uniform(0, 100, size=60)
    clusters = np.arange(60) % 7
    est, lo, hi = paired_median_difference_ci(b + 4.0, b, clusters, n_boot=200)
    # Every resample shifts the median by exactly 4, so the interval collapses onto it.
    assert est == pytest.approx(4.0)
    assert lo == pytest.approx(4.0) and hi == pytest.approx(4.0)
