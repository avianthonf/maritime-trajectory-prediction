"""Tests for aistraj.eval.metrics on small synthetic windows (no data files needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal

from aistraj.data.windows import windows_to_latlon
from aistraj.eval import metrics as M

T = 30


def _windows(Y: np.ndarray, lat0=56.0, lon0=10.0, cog0=90.0, sog0=10.0, ship="cargo", mmsi=None):
    """Windows whose future_lat/lon are the heading-frame truth Y mapped to lat/lon."""
    n = Y.shape[0]
    flat, flon = windows_to_latlon(Y, np.full(n, lat0), np.full(n, lon0), np.full(n, cog0))
    return {
        "Y": Y,
        "future_lat": flat,
        "future_lon": flon,
        "lat0": np.full(n, lat0),
        "lon0": np.full(n, lon0),
        "cog0": np.full(n, cog0),
        "sog0": np.full(n, sog0),
        "mmsi": np.arange(n) if mmsi is None else np.asarray(mmsi),
        "ship_group": np.array([ship] * n, dtype=object),
    }


def _straight(n=4, speed_m=50.0):
    """True track going straight along +x, one step per minute."""
    k = np.arange(1, T + 1, dtype=np.float64)
    Y = np.zeros((n, T, 2))
    Y[:, :, 0] = speed_m * k
    return Y


# ---------------------------------------------------------------------------
# Displacement and along/cross
# ---------------------------------------------------------------------------


def test_displacement_error_of_known_offset_is_100_m() -> None:
    Y = _straight(n=3)
    w = _windows(Y)
    mu = Y + np.array([100.0, 0.0])  # 100 m along +x (east, since cog0 = 90)
    err = M.displacement_errors(mu, w)
    assert err.shape == (3, T)
    # The spherical distance on a parallel at 56 N is R/N(56) times the local metres,
    # about 0.34 m short of 100 m. The tolerance covers that.
    assert np.allclose(err, 100.0, atol=0.5)


def test_displacement_error_zero_for_perfect_prediction() -> None:
    Y = _straight()
    err = M.displacement_errors(Y.copy(), _windows(Y))
    assert np.allclose(err, 0.0, atol=1e-6)


def test_along_cross_straight_track_pure_along_offset() -> None:
    Y = _straight()
    mu = Y + np.array([5.0, 0.0])
    out = M.along_cross_track(mu, Y, _windows(Y))
    assert np.allclose(out["along"], 5.0)
    assert np.allclose(out["cross"], 0.0, atol=1e-12)
    assert np.allclose(out["along_abs"], 5.0)
    assert np.allclose(out["cross_abs"], 0.0, atol=1e-12)


def test_along_cross_positive_cross_is_to_port() -> None:
    Y = _straight()
    mu = Y + np.array([0.0, 7.0])  # +y is port of the +x direction of travel
    out = M.along_cross_track(mu, Y, None)
    assert np.allclose(out["along"], 0.0, atol=1e-12)
    assert np.allclose(out["cross"], 7.0)


def test_along_cross_uses_true_direction_on_a_turn() -> None:
    # Truth turns 90 degrees left after 10 steps: first leg along +x, then along +y.
    Y = np.zeros((1, T, 2))
    Y[0, :10, 0] = 10.0 * np.arange(1, 11)
    Y[0, 10:, 0] = 100.0
    Y[0, 10:, 1] = 10.0 * np.arange(1, 21)
    mu = Y + np.array([0.0, 3.0])  # offset 3 m in +y everywhere
    out = M.along_cross_track(mu, Y, None)
    # On the first leg +y is cross-track (port); on the second leg it is along-track.
    assert np.allclose(out["cross"][0, 2:8], 3.0)
    assert np.allclose(out["along"][0, 14:20], 3.0)


def test_true_direction_falls_back_to_x_when_stationary() -> None:
    Y = np.zeros((2, T, 2))
    u = M.true_direction(Y)
    assert np.allclose(u[..., 0], 1.0)
    assert np.allclose(u[..., 1], 0.0)


def test_ade_fde() -> None:
    err = np.tile(np.arange(T, dtype=float), (5, 1))  # error at step k is k
    ade, fde = M.ade_fde(err)
    assert np.allclose(ade, np.arange(T).mean())
    assert np.allclose(fde, T - 1)


# ---------------------------------------------------------------------------
# Probabilistic metrics
# ---------------------------------------------------------------------------


def test_gaussian_nll_matches_scipy() -> None:
    rng = np.random.default_rng(1)
    n = 6
    mu = rng.normal(size=(n, T, 2)) * 50
    A = rng.normal(size=(n, T, 2, 2)) * 20
    cov = A @ np.swapaxes(A, -1, -2) + 25 * np.eye(2)
    Y = mu + rng.normal(size=(n, T, 2)) * 60
    nll = M.gaussian_nll(mu, cov, Y)
    for i in range(n):
        for k in (0, 9, 29):
            ref = -multivariate_normal(mu[i, k], cov[i, k]).logpdf(Y[i, k])
            assert nll[i, k] == pytest.approx(ref, rel=1e-9, abs=1e-9)


def test_mahalanobis_identity_is_euclidean() -> None:
    mu = np.zeros((2, T, 2))
    Y = np.zeros((2, T, 2))
    Y[..., 0] = 3.0
    Y[..., 1] = 4.0
    cov = np.broadcast_to(np.eye(2), (2, T, 2, 2)).copy()
    assert np.allclose(M.mahalanobis(mu, cov, Y), 5.0)


def test_region_area_formula_matches_monte_carlo() -> None:
    cov = np.array([[400.0, 120.0], [120.0, 150.0]])[None, None]  # m^2
    r = M.raw_radius(0.9)
    formula = float(M.region_area_km2(cov, r)[0, 0])

    rng = np.random.default_rng(0)
    half = r * np.sqrt(cov[0, 0, 0, 0]) * 1.05
    half_y = r * np.sqrt(cov[0, 0, 1, 1]) * 1.05
    pts = np.column_stack(
        [rng.uniform(-half, half, 2_000_000), rng.uniform(-half_y, half_y, 2_000_000)]
    )
    inside = M.mahalanobis(np.zeros((1, 1, 2)), cov, pts[None, :, :]) <= r
    box_km2 = (2 * half) * (2 * half_y) / 1e6
    mc = box_km2 * float(inside.mean())
    assert formula == pytest.approx(mc, rel=0.01)


def test_circle_area() -> None:
    assert M.circle_area_km2(1000.0) == pytest.approx(np.pi, rel=1e-12)


def test_coverage_helper() -> None:
    assert M.coverage(np.array([0.5, 1.5, 2.5, 3.5]), 2.0) == pytest.approx(0.5)
    scores = np.tile(np.array([1.0, 2.0, 3.0]), (4, 1))  # [N=4, T=3]
    assert np.allclose(M.coverage(scores, np.array([1.0, 2.0, 2.5])), [1.0, 1.0, 0.0])


def test_energy_score_zero_spread_reduces_to_distance() -> None:
    # With a (near) zero covariance the energy score is the distance from mu to Y.
    mu = np.zeros((2, T, 2))
    mu[..., 0] = 3.0
    Y = np.zeros((2, T, 2))
    cov = np.broadcast_to(np.eye(2) * 1e-12, (2, T, 2, 2)).copy()
    es = M.energy_score_gaussian(mu, cov, Y, n_samples=50, seed=0)
    assert es.shape == (2, T)
    assert np.allclose(es, 3.0, atol=1e-3)


def test_energy_score_is_seeded() -> None:
    mu = np.zeros((3, T, 2))
    Y = np.ones((3, T, 2))
    cov = np.broadcast_to(np.eye(2) * 4.0, (3, T, 2, 2)).copy()
    a = M.energy_score_gaussian(mu, cov, Y, n_samples=20, seed=7)
    b = M.energy_score_gaussian(mu, cov, Y, n_samples=20, seed=7)
    assert np.array_equal(a, b)


# ---------------------------------------------------------------------------
# Summary and breakdowns
# ---------------------------------------------------------------------------


def test_summarize_point_forecast_has_horizon_rows() -> None:
    Y = _straight(n=5)
    w = _windows(Y)
    mu = Y + np.array([10.0, 0.0])
    df = M.summarize("offset", mu, None, w, inference_ms=0.5)
    assert list(df["horizon"]) == ["10", "20", "30", "ADE", "FDE"]
    assert "coverage_50" not in df.columns
    row30 = df.set_index("horizon").loc["30"]
    assert row30["mean_along_abs_m"] == pytest.approx(10.0)
    assert row30["mean_err_m"] == pytest.approx(10.0, abs=0.5)
    assert row30["inference_ms_per_sample"] == pytest.approx(0.5)
    assert set(df["inference_device"]) == {None}  # not given: no label, not a guess


def test_summarize_labels_the_device_of_the_timing() -> None:
    Y = _straight(n=5)
    df = M.summarize("gpu_model", Y, None, _windows(Y), inference_ms=3.0, inference_device="gpu")
    assert set(df["inference_device"]) == {"gpu"}
    assert set(df["inference_ms_per_sample"]) == {3.0}


def test_summarize_with_cov_reports_raw_coverage_and_nll() -> None:
    rng = np.random.default_rng(3)
    Y = rng.normal(size=(400, T, 2)) * 30
    cov = np.broadcast_to(np.eye(2) * 900.0, (400, T, 2, 2)).copy()
    mu = np.zeros_like(Y)
    df = M.summarize("gauss", mu, cov, _windows(Y + 0.0))
    row = df.set_index("horizon").loc["10"]
    assert row["raw_coverage_90"] == pytest.approx(0.9, abs=0.05)
    assert row["raw_coverage_50"] == pytest.approx(0.5, abs=0.05)
    assert np.isfinite(row["nll"])
    assert row["area_90_km2_mean"] == pytest.approx(
        M.region_area_km2(cov[:1, :1], M.raw_radius(0.9))[0, 0]
    )


def test_speed_band_labels() -> None:
    sog = np.array([0.5, 1.0, 4.99, 5.0, 9.99, 10.0, 14.99, 15.0, 40.0, np.nan])
    labels = M.speed_band_labels(sog)
    assert list(labels) == [
        None,
        "1-5",
        "1-5",
        "5-10",
        "5-10",
        "10-15",
        "10-15",
        "15+",
        "15+",
        None,
    ]


def test_manoeuvre_labels_straight_vs_turning() -> None:
    straight = _straight(n=1)
    turn = straight.copy()
    # Turn 45 degrees at step 15: the last segment is rotated by 45 degrees.
    ang = np.radians(45.0)
    last_len = 50.0
    turn[0, 15:] = (
        turn[0, 15] + np.outer(np.arange(1, T - 15 + 1), [np.cos(ang), np.sin(ang)]) * last_len
    )
    labels = M.manoeuvre_labels(np.concatenate([straight, turn]))
    assert list(labels) == ["straight", "manoeuvring"]
    assert M.manoeuvre_angle_deg(turn)[0] == pytest.approx(45.0, abs=1e-6)


def test_breakdown_ship_group_counts_and_vessels() -> None:
    Y = _straight(n=6)
    w = _windows(Y, mmsi=np.array([1, 1, 2, 2, 3, 3]))
    w["ship_group"] = np.array(
        ["cargo", "cargo", "cargo", "tanker", "tanker", "tanker"], dtype=object
    )
    err = np.tile(np.arange(T, dtype=float), (6, 1))
    df = M.breakdown(err, w, "ship_group")
    assert list(df["ship_group"]) == ["cargo", "tanker"]
    assert list(df["count"]) == [3, 3]
    assert list(df["vessels"]) == [2, 2]
    assert df.loc[df["ship_group"] == "cargo", "mean_err_10_m"].item() == pytest.approx(9.0)
    assert df.loc[df["ship_group"] == "cargo", "median_err_30_m"].item() == pytest.approx(29.0)


def test_breakdown_speed_band_drops_slow_windows() -> None:
    Y = _straight(n=4)
    w = _windows(Y)
    w["sog0"] = np.array([0.2, 3.0, 12.0, 20.0])
    err = np.ones((4, T))
    df = M.breakdown(err, w, "speed_band")
    assert list(df["speed_band"]) == ["1-5", "10-15", "15+"]
    assert list(df["count"]) == [1, 1, 1]


def test_breakdown_rejects_unknown_key() -> None:
    Y = _straight(n=2)
    with pytest.raises(ValueError):
        M.breakdown(np.ones((2, T)), _windows(Y), "nope")


def test_breakdown_returns_dataframe() -> None:
    Y = _straight(n=2)
    df = M.breakdown(np.ones((2, T)), _windows(Y), "manoeuvre")
    assert isinstance(df, pd.DataFrame)
    assert list(df["manoeuvre"]) == ["straight"]
