"""Fast synthetic tests for the past-only conditional regions (VES-7). No real data is read."""

from __future__ import annotations

import numpy as np
import pytest

from aistraj.eval.conditional import (
    ConditionalRegion,
    apply_selection_rule,
    gap_to_nominal,
    inflate_cov,
    past_turn_bins,
    past_turn_labels,
    tertile_edges,
    validate_edges,
    vessel_halves,
)
from aistraj.eval.conformal import ConformalCalibrator

T = 30
SIGMA = np.array([[900.0, 300.0], [300.0, 400.0]])  # m^2, the covariance the model claims


# -- bin edges and labels ---------------------------------------------------------


@pytest.mark.parametrize("bad", [[5.0, 2.0], [], [np.nan], [1.0, np.inf]])
def test_validate_edges_rejects_bad_edges(bad) -> None:
    with pytest.raises(ValueError):
        validate_edges(bad)


def test_tertile_edges_are_monotonic_and_split_evenly() -> None:
    rng = np.random.default_rng(0)
    feature = rng.gamma(0.6, 20.0, size=9000)
    edges = tertile_edges(feature)
    assert edges.shape == (2,)
    assert np.all(np.diff(edges) >= 0)
    labels = past_turn_labels(feature, edges)
    counts = [int(np.sum(labels == f"turn{i}")) for i in range(3)]
    assert sum(counts) == feature.size
    for c in counts:
        assert abs(c / feature.size - 1 / 3) < 0.01


def test_every_window_gets_exactly_one_bin() -> None:
    feature = np.array([0.0, 4.999, 5.0, 12.0, 20.0, 99.0])
    labels = past_turn_labels(feature, [5.0, 20.0])
    assert labels.shape == feature.shape
    assert all(lab is not None for lab in labels)
    # Values at an edge go to the bin above it; the outer bins are open.
    assert labels.tolist() == ["turn0", "turn0", "turn1", "turn1", "turn2", "turn2"]


def test_labels_are_defined_for_a_repeated_edge() -> None:
    # Tertile edges can coincide when many windows are straight. The empty bin is harmless.
    feature = np.array([0.0, 0.0, 0.0, 30.0])
    labels = past_turn_labels(feature, [0.0, 0.0])
    assert set(labels.tolist()) <= {"turn0", "turn1", "turn2"}
    assert labels.tolist() == ["turn2", "turn2", "turn2", "turn2"]


def test_past_turn_bins_depend_only_on_history() -> None:
    # past_turn_bins takes no future argument. The test checks that a change to the future part
    # of a trajectory, cut off from the history, leaves the bins unchanged, while a change to
    # the history itself changes them.
    rng = np.random.default_rng(4)
    n, h, f = 4, 30, 30
    traj_lat = 55.0 + np.cumsum(rng.normal(scale=2e-4, size=(n, h + f)), axis=1)
    traj_lon = 12.0 + np.cumsum(rng.normal(scale=2e-4, size=(n, h + f)), axis=1)
    edges = [5.0, 20.0]
    base = past_turn_bins(traj_lat[:, :h], traj_lon[:, :h], edges=edges, k=10)

    future_lat = traj_lat.copy()
    future_lon = traj_lon.copy()
    future_lat[:, h:] += 0.5  # large changes to the future positions only
    future_lon[:, h:] -= 0.5
    after_future = past_turn_bins(future_lat[:, :h], future_lon[:, :h], edges=edges, k=10)
    np.testing.assert_array_equal(after_future, base)

    history_lat = traj_lat.copy()
    history_lon = traj_lon.copy()
    history_lat[:, h - 1] += 0.05  # a large move into the anchor point changes the history
    after_history = past_turn_bins(history_lat[:, :h], history_lon[:, :h], edges=edges, k=10)
    assert not np.array_equal(after_history, base)


def test_past_turn_bins_separates_straight_from_turning_history() -> None:
    n_hist = 30
    # Straight east: every history step has the same course.
    lon = 12.0 + 0.0005 * np.arange(n_hist)
    lat = np.full(n_hist, 55.0)
    # East for 20 steps, then north for 10: the first of the last 10 segments is east and the
    # last one is north, so the past course change is 90 degrees.
    lon_t = np.concatenate([12.0 + 0.0005 * np.arange(21), np.full(9, 12.0 + 0.0005 * 20)])
    lat_t = np.concatenate([np.full(21, 55.0), 55.0 + 0.0005 * np.arange(1, 10)])
    hist_lat = np.stack([lat, lat_t])
    hist_lon = np.stack([lon, lon_t])
    labels = past_turn_bins(hist_lat, hist_lon, edges=[5.0, 20.0], k=10)
    assert labels[0] == "turn0"
    assert labels[1] == "turn2"


# -- covariance floor -------------------------------------------------------------


def _cov(n: int) -> np.ndarray:
    return np.broadcast_to(SIGMA, (n, T, 2, 2)).copy()


def test_inflate_cov_zero_is_identity() -> None:
    cov = _cov(5)
    out = inflate_cov(cov, 0.0)
    assert np.array_equal(out, cov)
    assert out is not cov


def test_inflate_cov_adds_the_stated_floor_per_step() -> None:
    cov = _cov(3)
    s = 20.0
    out = inflate_cov(cov, s)
    t = np.arange(1, T + 1)
    floor = (s * t) ** 2
    np.testing.assert_allclose(
        out - cov, np.broadcast_to(np.einsum("t,ij->tij", floor, np.eye(2)), cov.shape)
    )


def test_inflate_cov_eigenvalues_grow_with_s_at_every_step() -> None:
    cov = _cov(1)
    previous = None
    for s in [0.0, 10.0, 20.0, 40.0, 80.0, 160.0]:
        eig = np.linalg.eigvalsh(inflate_cov(cov, s)[0])  # shape (T, 2), ascending
        if previous is not None:
            assert np.all(eig[:, 0] > previous[:, 0])
            assert np.all(eig[:, 1] > previous[:, 1])
        previous = eig
    # The eigenvalues move by exactly the floor (s t)^2, so the growth is larger at later steps.
    s = 40.0
    base = np.linalg.eigvalsh(cov[0])
    grown = np.linalg.eigvalsh(inflate_cov(cov, s)[0])
    np.testing.assert_allclose(
        grown - base, np.repeat(((s * np.arange(1, T + 1)) ** 2)[:, None], 2, 1)
    )


def test_inflate_cov_rejects_negative_s() -> None:
    with pytest.raises(ValueError):
        inflate_cov(_cov(2), -1.0)


# -- the region class -------------------------------------------------------------


def test_global_region_matches_the_existing_conformal_calibrator() -> None:
    rng = np.random.default_rng(3)
    n = 2000
    mu = np.zeros((n, T, 2))
    Y = rng.standard_normal((n, T, 2)) * np.sqrt(np.diag(SIGMA))
    feature = rng.uniform(0, 40, size=n)
    cov = _cov(n)
    direct = ConformalCalibrator(levels=(0.5, 0.9)).fit(mu, cov, Y)
    region = ConditionalRegion(s=0.0, edges=None).fit(mu, cov, Y, feature)
    got = region.hits(mu, cov, Y, feature)
    want = direct.hits(mu, cov, Y)
    for p in (0.5, 0.9):
        assert np.array_equal(got[p], want[p])


def _two_bin_data(rng: np.random.Generator, n: int, scale_by_bin: tuple[float, float, float]):
    """Exchangeable calibration or test data: the course change is independent of the target,
    but the target scale depends on the bin, so the shared covariance is wrong for some bins."""
    feature = rng.uniform(0.0, 40.0, size=n)
    bin_idx = np.searchsorted(np.array([5.0, 20.0]), feature, side="right")
    scale = np.asarray(scale_by_bin)[bin_idx]
    L = np.linalg.cholesky(SIGMA)
    Y = (rng.standard_normal((n, T, 2)) @ L.T) * scale[:, None, None]
    return feature, Y


@pytest.mark.parametrize("s", [0.0, 20.0, 40.0])
def test_mondrian_on_inflated_cov_covers_every_bin_at_the_nominal_level(s: float) -> None:
    rng = np.random.default_rng(7)
    scales = (1.0, 2.0, 0.5)  # three bins with very different error scales
    feat_c, Y_c = _two_bin_data(rng, 30000, scales)
    feat_t, Y_t = _two_bin_data(rng, 30000, scales)
    mu_c = np.zeros_like(Y_c)
    mu_t = np.zeros_like(Y_t)
    cov_c = _cov(len(Y_c))
    cov_t = _cov(len(Y_t))
    region = ConditionalRegion(s=s, edges=(5.0, 20.0)).fit(mu_c, cov_c, Y_c, feat_c)
    hits = region.hits(mu_t, cov_t, Y_t, feat_t)[0.9]
    labels = past_turn_labels(feat_t, (5.0, 20.0))
    tol_below = 0.02
    tol_above = 0.05  # over-coverage fails too: an infinite threshold would cover everything
    for lab in ("turn0", "turn1", "turn2"):
        member = labels == lab
        cov_bin = hits[member].mean(axis=0)  # per step
        assert np.all(cov_bin >= 0.9 - tol_below), (s, lab, float(cov_bin.min()))
        assert np.all(cov_bin <= 0.9 + tol_above), (s, lab, float(cov_bin.max()))


def test_global_region_is_miscovered_for_a_bin_that_the_mondrian_fixes() -> None:
    # Sanity of the test itself: without bins the same data is off by more than the tolerance.
    rng = np.random.default_rng(7)
    scales = (1.0, 2.0, 0.5)
    feat_c, Y_c = _two_bin_data(rng, 30000, scales)
    feat_t, Y_t = _two_bin_data(rng, 30000, scales)
    cov_c = _cov(len(Y_c))
    cov_t = _cov(len(Y_t))
    glob = ConditionalRegion(s=0.0, edges=None).fit(np.zeros_like(Y_c), cov_c, Y_c, feat_c)
    hits = glob.hits(np.zeros_like(Y_t), cov_t, Y_t, feat_t)[0.9]
    labels = past_turn_labels(feat_t, (5.0, 20.0))
    bin_covs = [float(hits[labels == lab].mean()) for lab in ("turn0", "turn1", "turn2")]
    assert max(abs(c - 0.9) for c in bin_covs) > 0.05


def test_tertile_region_fits_its_own_edges_and_labels_every_window() -> None:
    rng = np.random.default_rng(1)
    n = 3000
    feature = rng.uniform(0, 60, size=n)
    Y = rng.standard_normal((n, T, 2))
    cov = _cov(n)
    region = ConditionalRegion(s=0.0, edges="tertiles").fit(np.zeros_like(Y), cov, Y, feature)
    assert region.fitted_edges_ is not None
    assert np.all(np.diff(region.fitted_edges_) >= 0)
    # Every window gets one of the three labels, and the label is the bin of the fitted edges.
    labels = past_turn_labels(feature, region.fitted_edges_)
    assert labels.shape == (n,)
    assert set(labels.tolist()) <= {"turn0", "turn1", "turn2"}
    expected = np.array([f"turn{i}" for i in np.digitize(feature, region.fitted_edges_)])
    np.testing.assert_array_equal(labels, expected)
    areas = region.areas_km2(cov, feature)
    assert areas[0.9].shape == (n, T)
    assert np.all(np.isfinite(areas[0.9]))


def test_region_rejects_missing_covariance_and_bad_edges() -> None:
    with pytest.raises(ValueError):
        ConditionalRegion().fit(np.zeros((4, T, 2)), None, np.zeros((4, T, 2)), np.zeros(4))
    with pytest.raises(ValueError):
        ConditionalRegion(edges="quartiles")
    with pytest.raises(RuntimeError):
        ConditionalRegion().hits(np.zeros((2, T, 2)), _cov(2), np.zeros((2, T, 2)), np.zeros(2))


# -- vessel halves and the selection rule -----------------------------------------


def test_vessel_halves_split_vessels_not_windows() -> None:
    mmsi = np.repeat(np.arange(101, 201), np.arange(1, 101) % 7 + 1)
    mask = vessel_halves(mmsi, seed=0)
    a, b = set(mmsi[mask].tolist()), set(mmsi[~mask].tolist())
    assert a.isdisjoint(b)
    assert a | b == set(mmsi.tolist())
    assert len(a) == 50  # ceil(100 / 2)
    assert np.array_equal(mask, vessel_halves(mmsi, seed=0))
    assert not np.array_equal(mask, vessel_halves(mmsi, seed=1))


def _cand(name: str, gap: float, marginal: float, area: float) -> dict:
    return {"name": name, "gap": gap, "marginal_gap": marginal, "area30": area}


def test_selection_rule_minimises_the_worst_gap_among_feasible_candidates() -> None:
    cands = [_cand("a", 0.05, 0.0, 1.0), _cand("b", 0.02, 0.0, 9.0), _cand("c", 0.01, 0.03, 0.1)]
    assert apply_selection_rule(cands) == "b"  # c has the best gap but fails the marginal check


def test_selection_rule_breaks_near_ties_on_area() -> None:
    cands = [_cand("small", 0.0149, 0.0, 2.0), _cand("big", 0.0100, 0.0, 9.0)]
    assert apply_selection_rule(cands, tie_tol=0.005) == "small"
    assert apply_selection_rule(cands, tie_tol=0.0) == "big"


def test_selection_rule_returns_none_when_nothing_is_feasible() -> None:
    assert apply_selection_rule([_cand("x", 0.01, 0.5, 1.0)]) is None


def test_gap_to_nominal_is_the_worst_absolute_gap() -> None:
    assert gap_to_nominal([0.88, 0.95, 0.9]) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        gap_to_nominal([])
