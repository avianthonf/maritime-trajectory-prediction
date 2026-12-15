"""Unit tests for the pooled-mixture point forecasts and the past-only gates (VES-6).

All inputs are tiny synthetic mixtures, so no data files are needed.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from aistraj.eval.point import (
    LogisticGate,
    geo_median_point,
    hd_mode_point,
    mean_point,
    past_speed_change,
    pool_members,
    route_to_cv,
    sample_pooled,
    select_candidate,
    top_mode_point,
)


def _member(weights, mu, sigma=None, rho=None):
    """A one-window member with explicit component weights, with a leading window axis of 1.

    The logits are the logs of the weights; a zero weight is floored so its log is finite.
    """
    w = np.asarray(weights, dtype=np.float64)[None]
    mu = np.asarray(mu, dtype=np.float64)[None]
    sigma = np.ones_like(mu) if sigma is None else np.asarray(sigma, dtype=np.float64)[None]
    rho = np.zeros(w.shape) if rho is None else np.asarray(rho, dtype=np.float64)[None]
    return SimpleNamespace(logits=np.log(np.maximum(w, 1e-300)), mu=mu, sigma=sigma, rho=rho)


def test_mean_equals_weighted_mean():
    weights = [0.2, 0.5, 0.3]
    mu = [[0.0, 0.0], [10.0, -4.0], [-6.0, 8.0]]
    p = pool_members([_member(weights, mu)])
    expected = np.average(np.asarray(mu), axis=0, weights=np.asarray(weights))
    np.testing.assert_allclose(mean_point(p)[0], expected, atol=1e-9)


def test_mean_of_members_is_average_of_member_means():
    a = _member([0.5, 0.5], [[0.0, 0.0], [2.0, 0.0]])  # member mean (1, 0)
    b = _member([0.25, 0.75], [[10.0, 10.0], [14.0, 10.0]])  # member mean (13, 10)
    p = pool_members([a, b])
    np.testing.assert_allclose(mean_point(p)[0], [(1 + 13) / 2, (0 + 10) / 2], atol=1e-12)


def test_top_mode_picks_largest_weight():
    weights = [0.1, 0.6, 0.3]
    mu = [[0.0, 0.0], [50.0, 20.0], [-30.0, 5.0]]
    p = pool_members([_member(weights, mu)])
    np.testing.assert_allclose(top_mode_point(p)[0], [50.0, 20.0], atol=1e-12)


def test_hd_mode_finds_the_narrow_dominant_mode():
    # A broad heavy component at the origin and a narrow lighter one at (200, 50). The mode of
    # the density is the narrow peak; the largest-weight component is the broad one.
    p = pool_members(
        [_member([0.6, 0.4], [[0.0, 0.0], [200.0, 50.0]], sigma=[[300.0, 300.0], [2.0, 2.0]])]
    )
    mode, n_iter, _ = hd_mode_point(p)
    np.testing.assert_allclose(mode[0], [200.0, 50.0], atol=1e-3)
    assert n_iter >= 1
    np.testing.assert_allclose(top_mode_point(p)[0], [0.0, 0.0], atol=1e-12)


def test_hd_mode_respects_the_iteration_cap():
    p = pool_members(
        [_member([0.5, 0.5], [[0.0, 0.0], [30.0, 0.0]], sigma=[[20.0, 20.0], [20.0, 20.0]])]
    )
    mode, n_iter, _ = hd_mode_point(p, max_iter=0)
    assert n_iter == 0
    # With no refinement the start is a component mean.
    assert any(np.allclose(mode[0], m) for m in ([0.0, 0.0], [30.0, 0.0]))


def test_geo_median_of_symmetric_point_set_is_its_centre():
    centre = np.array([12.0, -7.0])
    offsets = np.array([[30.0, 0.0], [-30.0, 0.0], [0.0, 30.0], [0.0, -30.0]])
    samples = (centre + offsets)[:, None, :]  # (S, 1, 2)
    x, _, _ = geo_median_point(samples)
    np.testing.assert_allclose(x[0], centre, atol=1e-6)


def test_geo_median_of_symmetric_mixture_is_its_centre():
    # Two equal components mirrored about the centre, with no correlation: the spatial median
    # is the centre. Fixed-seed samples, so the tolerance only covers sampling error.
    centre = np.array([10.0, -5.0])
    p = pool_members(
        [
            _member(
                [0.5, 0.5],
                [centre + [100.0, 0.0], centre - [100.0, 0.0]],
                sigma=[[50.0, 50.0], [50.0, 50.0]],
            )
        ]
    )
    rng = np.random.default_rng(0)
    samples = sample_pooled(p, 4000, rng)
    x, _, _ = geo_median_point(samples)
    np.testing.assert_allclose(x[0], centre, atol=10.0)


def test_sample_pooled_shape_and_component_use():
    p = pool_members([_member([1.0, 0.0], [[0.0, 0.0], [1000.0, 0.0]])])
    samples = sample_pooled(p, 50, np.random.default_rng(1))
    assert samples.shape == (50, 1, 2)
    # Weight zero on the second component: no sample is drawn from it.
    assert np.all(samples[:, 0, 0] < 200.0)


def test_select_candidate_rejects_candidates_over_the_one_percent_tolerance():
    ensemble_mean = 100.0
    rows = [
        # Lowest median, but mean 1.5 % above the ensemble: rejected.
        {"mean_ade": 101.5, "median_ade": 10.0},
        # Mean 0.9 % above and the lowest median among those allowed: chosen.
        {"mean_ade": 100.9, "median_ade": 50.0},
        # Mean within tolerance, median higher: allowed but not chosen.
        {"mean_ade": 100.2, "median_ade": 60.0},
    ]
    assert select_candidate(rows, ensemble_mean, tol=0.01) == 1


def test_select_candidate_returns_none_when_every_candidate_is_over_tolerance():
    rows = [{"mean_ade": 105.0, "median_ade": 1.0}, {"mean_ade": 102.0, "median_ade": 2.0}]
    assert select_candidate(rows, 100.0, tol=0.01) is None


def test_past_speed_change_uses_history_only():
    sog = np.array([[10.0] * 19 + [12.0] * 11])  # 30 steps; the change is over the last 10
    # Anchor 12 kn, 10 steps earlier 12 kn: no change.
    assert past_speed_change(sog)[0] == pytest.approx(0.0)
    sog2 = np.array([[10.0] * 20 + [5.0] * 10])  # 10 steps before the anchor: 10 kn -> 5 kn
    assert past_speed_change(sog2)[0] == pytest.approx(0.5)


def test_past_speed_change_floors_the_reference_speed():
    sog = np.zeros((1, 11))
    sog[0, -1] = 0.5
    assert past_speed_change(sog)[0] == pytest.approx(0.5)


def test_route_to_cv_routes_whole_windows():
    cv = np.zeros((2, 3, 2))
    point = np.ones((2, 3, 2))
    out = route_to_cv(np.array([True, False]), cv, point)
    assert np.all(out[0] == 0.0)
    assert np.all(out[1] == 1.0)


def test_logistic_gate_separates_a_separable_problem():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 3))
    y = (x[:, 0] - 0.5 * x[:, 1] > 0).astype(float)
    gate = LogisticGate().fit(x, y)
    pred = gate.predict_proba(x) >= 0.5
    assert (pred == (y > 0.5)).mean() > 0.97


def test_pooled_mean_of_streamed_mixture_matches_predict():
    # The streaming hook must give the same forecast as the existing predict path: the pooled
    # mean of one member's mixture equals that member's moment-matched mean.
    import torch

    from aistraj.models.seq2seq import RNNSeq2Seq
    from aistraj.train.predict import iter_mixtures, predict

    torch.manual_seed(0)
    model = RNNSeq2Seq(cell="gru", head="mdn", mdn_components=3, dropout=0.0)
    gen = np.random.default_rng(3)
    data = {
        "X_seq": gen.normal(size=(5, 30, 6)).astype(np.float32),
        "X_static": gen.normal(size=(5, 10)).astype(np.float32),
        "Y_cv": gen.normal(size=(5, 30, 2)).astype(np.float32) * 100.0,
    }
    expected, _ = predict(model, data, batch_size=2)
    got = np.zeros_like(expected.mu)
    for rows, mix in iter_mixtures(model, data, batch_size=2):
        got[rows] = mean_point(pool_members([mix]))
    np.testing.assert_allclose(got, expected.mu, atol=1e-3)
