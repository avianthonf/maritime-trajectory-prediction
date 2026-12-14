"""Cross-check of aistraj.eval.conformal against the crepes reference library (test only).

The reference is ``crepes`` 0.9.1 (dev dependency). Its ``ConformalRegressor`` is fitted on
the calibration distances ``||mu - Y||`` (the Euclidean score), which is the same score our
``ConformalCalibrator`` uses when ``cov=None``. The threshold for a nominal level p is read
back with ``predict_int(0, confidence=p)``, whose upper bound is the threshold.

Quantile convention. Our threshold is the order statistic of rank k = ceil((n + 1) p)
(ADR 0012). crepes computes ``int((1 - p) * (n + 1))`` on its descending-sorted scores, which
is ascending rank n + 1 - int((1 - p)(n + 1)). Algebraically the two are the same, because
ceil(N - z) = N - floor(z) for an integer N. The difference is floating point: 1 - p is not
exact (for example 1 - 0.8 = 0.19999999999999996), so when (n + 1)(1 - p) is an integer,
crepes can truncate one step too low and pick the next order statistic (or +inf when that
rank passes n). Those boundary cases are the only places the two can disagree. The tests
therefore assert exact agreement away from the boundary and agreement within one order
statistic on it, and they check that every disagreement is on the boundary.
"""

import warnings

import numpy as np
import pytest

ConformalRegressor = pytest.importorskip("crepes").ConformalRegressor

from aistraj.eval.conformal import ConformalCalibrator, MondrianCalibrator, conformal_rank  # noqa: E402

LEVELS = (0.5, 0.8, 0.9, 0.95)
SIGMA_T = np.array([50.0, 80.0, 120.0])  # per-step error scale in metres, for T = 3 steps
BOUNDARY_TOL = 1e-9


def _is_boundary(n: int, p: float) -> bool:
    """True when (n + 1)(1 - p) is an integer, where float rounding can move crepes' rank."""
    z = (n + 1) * (1.0 - p)
    return abs(z - round(z)) < 1e-6


def _order_statistic(sorted_scores: np.ndarray, rank: int) -> float:
    """1-based ascending order statistic, +inf when the rank exceeds n."""
    n = sorted_scores.shape[0]
    return float(sorted_scores[rank - 1]) if rank <= n else np.inf


def _synthetic_euclidean(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calibration predictions (mu = 0), truths Y, and the Euclidean distances, shape [n, T]."""
    rng = np.random.default_rng(seed)
    T = SIGMA_T.shape[0]
    mu = np.zeros((n, T, 2))
    Y = rng.normal(size=(n, T, 2)) * SIGMA_T[None, :, None]
    dist = np.linalg.norm(mu - Y, axis=-1)
    return mu, Y, dist


def test_split_threshold_matches_crepes_euclidean() -> None:
    # Sizes include boundary cases where (n+1)(1-p) is an integer (n = 9, 19, 49, 59 for some
    # levels) and sizes where it is not.
    for seed, n in enumerate([9, 19, 49, 59, 200, 499]):
        mu, Y, dist = _synthetic_euclidean(n, seed=seed)
        ours = ConformalCalibrator(levels=LEVELS).fit(mu, None, Y).thresholds
        for p in LEVELS:
            k = conformal_rank(n, p)
            for t in range(dist.shape[1]):
                scores = dist[:, t]
                sorted_scores = np.sort(scores)
                # Our threshold is exactly the k-th order statistic (or +inf).
                expected = _order_statistic(sorted_scores, k)
                assert ours[p][t] == expected

                with warnings.catch_warnings():
                    # crepes warns when the rank is too small for the level; that is expected.
                    warnings.simplefilter("ignore", UserWarning)
                    reg = ConformalRegressor().fit(scores)
                    theirs = float(reg.predict_int(np.zeros(1), confidence=p)[0, 1])

                if _is_boundary(n, p):
                    # crepes may use rank k or k + 1 here (never lower). Allow one step either way.
                    allowed = {
                        _order_statistic(sorted_scores, r) for r in (k - 1, k, k + 1) if r >= 1
                    }
                    assert theirs in allowed, (n, p, t, ours[p][t], theirs)
                else:
                    assert theirs == ours[p][t], (n, p, t, ours[p][t], theirs)


def test_split_threshold_boundary_disagreement_is_the_float_rounding_case() -> None:
    # Concrete instance: n = 9, p = 0.8. Exact rank ceil(10 * 0.8) = 8; crepes computes
    # int((1 - 0.8) * 10) = int(1.9999999999999996) = 1, so it reads rank 9.
    assert conformal_rank(9, 0.8) == 8
    assert int((1 - 0.8) * 10) == 1
    mu, Y, dist = _synthetic_euclidean(9, seed=0)
    ours = ConformalCalibrator(levels=(0.8,)).fit(mu, None, Y).thresholds[0.8]
    sorted_scores = np.sort(dist[:, 0])
    assert ours[0] == sorted_scores[7]  # 8th smallest
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        reg = ConformalRegressor().fit(dist[:, 0])
        # confidence must be passed by keyword: the second positional argument is sigmas.
        theirs = float(reg.predict_int(np.zeros(1), confidence=0.8)[0, 1])
    assert theirs == sorted_scores[8]  # 9th smallest, one order statistic higher


def test_mondrian_thresholds_match_crepes_bins() -> None:
    rng = np.random.default_rng(7)
    sizes = {"a": 40, "b": 90, "c": 250}  # small, medium and large groups
    labels = np.concatenate([[g] * n for g, n in sizes.items()])
    n_total = labels.shape[0]
    T = SIGMA_T.shape[0]
    mu = np.zeros((n_total, T, 2))
    # Group-dependent error scale, so the per-group thresholds genuinely differ.
    scale = np.array([{"a": 1.0, "b": 1.6, "c": 0.7}[g] for g in labels])
    Y = rng.normal(size=(n_total, T, 2)) * SIGMA_T[None, :, None] * scale[:, None, None]
    dist = np.linalg.norm(mu - Y, axis=-1)

    # min_count=1 so every group is calibrated on its own (crepes has no global fallback).
    ours = MondrianCalibrator(levels=LEVELS, min_count=1).fit(mu, None, Y, labels)
    assert ours.fallback_groups == []

    group_names = np.array(sorted(sizes))
    for t in range(T):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            reg = ConformalRegressor().fit(dist[:, t], bins=labels)
            for p in LEVELS:
                theirs = reg.predict_int(
                    np.zeros(group_names.shape[0]), bins=group_names, confidence=p
                )
                for gi, g in enumerate(group_names):
                    member = labels == g
                    n_g = int(member.sum())
                    sorted_g = np.sort(dist[member, t])
                    k = conformal_rank(n_g, p)
                    expected = _order_statistic(sorted_g, k)
                    got_ours = ours.groups[g].thresholds[p][t]
                    assert got_ours == expected, (g, p, t)
                    got_crepes = float(theirs[gi, 1])
                    if _is_boundary(n_g, p):
                        allowed = {
                            _order_statistic(sorted_g, r) for r in (k - 1, k, k + 1) if r >= 1
                        }
                        assert got_crepes in allowed, (g, n_g, p, t, got_ours, got_crepes)
                    else:
                        assert got_crepes == got_ours, (g, n_g, p, t, got_ours, got_crepes)
