"""Fast synthetic tests for the VES-7 round-2 candidates: pooled mixture regions (M5) and the
learned difficulty normaliser with grouped thresholds (M6, M6b). No real data is read."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from aistraj.eval.conformal import conformal_rank, fit_conformal
from aistraj.eval.difficulty import (
    GroupedThresholds,
    auc,
    fit_difficulty,
    group_codes,
    past_course_features,
    step_model_features,
)
from aistraj.eval.metrics import region_area_km2
from aistraj.eval.mixture import (
    cov_from_params,
    mc_area_km2,
    mixture_logpdf,
    pool_members,
    sample_mixture,
)

SIGMA = np.array([[400.0, 100.0], [100.0, 900.0]])


# -- mixture regions (M5) -------------------------------------------------------------


@pytest.mark.parametrize("level", [0.5, 0.9])
def test_mc_area_matches_the_analytic_gaussian_ellipse_within_three_percent(level: float) -> None:
    det = np.linalg.det(SIGMA)
    r2 = -2.0 * np.log(1.0 - level)  # squared Mahalanobis radius of the level-p region
    log_tau = -(np.log(2 * np.pi) + 0.5 * np.log(det) + 0.5 * r2)
    analytic = np.pi * r2 * np.sqrt(det) / 1e6  # km^2
    w = np.ones((1, 1, 1))
    mu = np.zeros((1, 1, 1, 2))
    cov = SIGMA[None, None, None]
    rng = np.random.default_rng(0)
    y = sample_mixture(w, mu, cov, n_samples=20000, rng=rng)
    est = mc_area_km2(mixture_logpdf(w, mu, cov, y), np.array([[log_tau]]))[0, 0]
    assert abs(est / analytic - 1.0) < 0.03, (est, analytic)


def test_single_component_logpdf_matches_scipy() -> None:
    rng = np.random.default_rng(1)
    y = rng.normal(size=(1, 1, 50, 2)) * 20.0
    w = np.ones((1, 1, 1))
    mu = np.array([[[[3.0, -2.0]]]])
    cov = SIGMA[None, None, None]
    got = mixture_logpdf(w, mu, cov, y)[0, 0]
    want = multivariate_normal(mean=[3.0, -2.0], cov=SIGMA).logpdf(y[0, 0])
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-10)


def test_pool_members_is_an_equal_weight_mixture() -> None:
    rng = np.random.default_rng(2)
    n, s, k = 4, 3, 3
    members = []
    for _ in range(3):
        logits = rng.normal(size=(n, s, k))
        mu = rng.normal(size=(n, s, k, 2)) * 50
        sigma = np.abs(rng.normal(size=(n, s, k, 2))) * 30 + 5
        rho = np.tanh(rng.normal(size=(n, s, k)))
        members.append((logits, mu, sigma, rho))
    w, mu, cov = pool_members(members)
    assert w.shape == (n, s, 3 * k)
    assert mu.shape == (n, s, 3 * k, 2) and cov.shape == (n, s, 3 * k, 2, 2)
    np.testing.assert_allclose(w.sum(axis=-1), 1.0, rtol=1e-12)
    # The pooled mean is the average of the member means: each member has weight 1/3.
    member_means = []
    for logits, m_mu, _, _ in members:
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        member_means.append(np.einsum("nsk,nskj->nsj", p, m_mu))
    pooled_mean = np.einsum("nsc,nscj->nsj", w, mu)
    np.testing.assert_allclose(pooled_mean, np.mean(member_means, axis=0), rtol=1e-10)
    # Covariances are symmetric positive definite.
    assert np.all(np.linalg.eigvalsh(cov) > 0)


def test_cov_from_params_matches_the_head_formula() -> None:
    sigma = np.array([[10.0, 20.0]])
    rho = np.array([0.5])
    c = cov_from_params(sigma, rho)[0]
    np.testing.assert_allclose(c, [[100.0, 100.0], [100.0, 400.0]])


def test_sample_mixture_recovers_a_two_component_mean() -> None:
    w = np.array([[[0.25, 0.75]]])
    mu = np.array([[[[-100.0, 0.0], [200.0, 40.0]]]])
    cov = np.stack([SIGMA, SIGMA])[None, None]
    y = sample_mixture(w, mu, cov, n_samples=40000, rng=np.random.default_rng(3))
    np.testing.assert_allclose(
        y[0, 0].mean(axis=0), [0.25 * -100 + 0.75 * 200, 0.75 * 40], atol=3.0
    )


# -- grouped thresholds (M5+M1, M6b) ---------------------------------------------------


def test_global_thresholds_equal_the_plain_conformal_rank() -> None:
    rng = np.random.default_rng(4)
    scores = rng.gamma(2.0, 1.0, size=(3000, 3))
    labels = np.full(scores.shape, "all", dtype=object)
    gt = GroupedThresholds(levels=(0.5, 0.9)).fit(scores, labels)
    got = gt.thresholds(labels)
    want = fit_conformal(scores, (0.5, 0.9))
    for p in (0.5, 0.9):
        np.testing.assert_array_equal(got[p], np.broadcast_to(want[p], scores.shape))


def test_small_group_falls_back_to_the_global_threshold() -> None:
    rng = np.random.default_rng(5)
    scores = rng.gamma(2.0, 1.0, size=(1000, 2))
    labels = np.full(scores.shape, "big", dtype=object)
    labels[:50, :] = "tiny"  # below min_count
    scores[50:] *= 3.0  # the big group has a different scale, so its own threshold differs
    gt = GroupedThresholds(levels=(0.9,), min_count=200).fit(scores, labels)
    thr = gt.thresholds(labels)[0.9]
    glob = fit_conformal(scores, (0.9,))[0.9]
    np.testing.assert_array_equal(thr[:50], np.broadcast_to(glob, (50, 2)))
    assert not np.allclose(thr[60], glob)  # the big group has its own threshold


def test_unseen_label_uses_the_global_threshold() -> None:
    rng = np.random.default_rng(6)
    scores = rng.gamma(2.0, 1.0, size=(800, 1))
    gt = GroupedThresholds(levels=(0.9,), min_count=1).fit(scores, np.full((800, 1), "a", object))
    thr = gt.thresholds(np.full((5, 1), "never", object))[0.9]
    np.testing.assert_array_equal(thr, np.broadcast_to(fit_conformal(scores, (0.9,))[0.9], (5, 1)))


def test_grouped_thresholds_reject_bad_shapes() -> None:
    with pytest.raises(ValueError):
        GroupedThresholds().fit(np.zeros(5), np.zeros(5))
    with pytest.raises(RuntimeError):
        GroupedThresholds().thresholds(np.zeros((2, 2), object))


# -- difficulty normaliser (M6) -------------------------------------------------------


def test_scaled_region_area_scales_with_the_squared_radius() -> None:
    cov = SIGMA[None, None]
    a1 = region_area_km2(cov, np.array([[1.0]]))[0, 0]
    a2 = region_area_km2(cov, np.array([[2.0]]))[0, 0]
    assert a2 == pytest.approx(4.0 * a1, rel=1e-12)


def test_normalised_region_is_the_same_set_as_the_scaled_ellipse() -> None:
    rng = np.random.default_rng(7)
    d = rng.uniform(0, 5, size=(500, 3))
    pred = rng.normal(size=(500, 3))
    q = np.array([0.8, 1.1, 2.0])
    hits_norm = d / np.exp(pred) <= q
    hits_radius = d <= q * np.exp(pred)
    np.testing.assert_array_equal(hits_norm, hits_radius)


def test_past_course_features_shape_and_speed_change() -> None:
    n, h = 6, 30
    lon = 12.0 + 0.0005 * np.arange(h)[None, :].repeat(n, 0)
    lat = np.full((n, h), 55.0)
    sog_hist = np.tile(np.linspace(8.0, 12.0, h), (n, 1))
    X = past_course_features(lat, lon, sog0=np.full(n, 12.0), sog_hist_kn=sog_hist)
    assert X.shape == (n, 7)  # 5 course changes, sog0, sog change
    np.testing.assert_allclose(X[:, 6], 4.0)  # 12 - 8 kn over the history
    np.testing.assert_allclose(X[:, :5], 0.0, atol=1e-9)  # straight track


def test_step_model_features_on_known_values() -> None:
    cov = np.broadcast_to(np.eye(2) * 4.0, (3, 2, 2)).copy()
    w = np.full((3, 4), 0.25)
    mu = np.zeros((3, 4, 2))
    f = step_model_features(cov, w, mu)
    np.testing.assert_allclose(f[:, 0], 8.0)  # trace
    np.testing.assert_allclose(f[:, 1], np.log(16.0))  # log det = log(4 * 4)
    np.testing.assert_allclose(f[:, 2], np.log(4.0))  # entropy of uniform 4 weights
    np.testing.assert_allclose(f[:, 3], 0.0)  # identical means: no spread


def test_group_codes_map_unseen_to_a_new_code() -> None:
    codes = group_codes(["cargo", "tanker", "other"], vocabulary=["cargo", "tanker"])
    np.testing.assert_array_equal(codes, [0.0, 1.0, 2.0])


def test_fit_difficulty_is_deterministic_and_learns_a_signal() -> None:
    rng = np.random.default_rng(8)
    n = 3000
    X = np.column_stack([rng.integers(0, 3, n).astype(float), rng.normal(size=(n, 3))])
    y = 2.0 * X[:, 1] + rng.normal(scale=0.1, size=n)
    m1 = fit_difficulty(X, y, seed=0)
    m2 = fit_difficulty(X, y, seed=0)
    np.testing.assert_array_equal(m1.predict(X), m2.predict(X))
    corr = np.corrcoef(m1.predict(X), y)[0, 1]
    assert corr > 0.9


@pytest.mark.parametrize("bad_col0", [7.3, -1.0, np.nan])
def test_fit_difficulty_rejects_non_integer_group_column(bad_col0: float) -> None:
    # Raw past_course_features output has a course change in degrees in column 0. Treating that
    # as a categorical code would be silently wrong, so fit_difficulty must refuse it.
    rng = np.random.default_rng(10)
    X = np.column_stack([rng.uniform(0, 90, 50), rng.normal(size=(50, 2))])
    X[0, 0] = bad_col0
    with pytest.raises(ValueError, match="integer group codes"):
        fit_difficulty(X, np.zeros(50), seed=0)


def test_fit_difficulty_accepts_group_codes_from_group_codes() -> None:
    rng = np.random.default_rng(11)
    codes = group_codes(rng.choice(["cargo", "tanker"], 60), vocabulary=["cargo", "tanker"])
    X = np.column_stack([codes, rng.normal(size=(60, 2))])
    fit_difficulty(X, rng.normal(size=60), seed=0)  # must not raise


def test_auc_is_one_for_perfect_separation_and_half_for_ties() -> None:
    assert auc([1, 2, 3, 4], [False, False, True, True]) == pytest.approx(1.0)
    assert auc([1, 1, 1, 1], [False, True, False, True]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        auc([1, 2], [True, True])


def test_fitted_quantile_rank_is_used_per_step() -> None:
    rng = np.random.default_rng(9)
    s = rng.gamma(2.0, 1.0, size=(500, 2))
    s[:, 1] *= 3.0  # different scale per step, so a shared threshold would fail below
    thr = fit_conformal(s, (0.9,))[0.9]
    assert thr.shape == (2,) and np.all(np.isfinite(thr))
    k = conformal_rank(500, 0.9)  # ceil(501 * 0.9) = 451
    assert k == 451
    for step in range(2):
        expected = np.sort(s[:, step])[k - 1]  # the k-th smallest calibration score of this step
        assert thr[step] == expected
