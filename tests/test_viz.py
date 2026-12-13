"""CI-safe tests for aistraj.viz. Everything runs on the Agg backend and writes to tmp_path."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from aistraj.viz import style  # noqa: E402


def test_palette_covers_every_model_key():
    for key in style.MODEL_KEYS:
        assert key in style.MODEL_COLORS, key
        assert key in style.MODEL_LINESTYLES, key
        assert key in style.MODEL_LABELS, key


def test_okabe_ito_values_are_the_published_ones():
    assert style.OKABE_ITO["orange"] == "#E69F00"
    assert style.OKABE_ITO["sky"] == "#56B4E9"
    assert style.OKABE_ITO["green"] == "#009E73"
    assert style.OKABE_ITO["vermilion"] == "#D55E00"
    assert style.OKABE_ITO["purple"] == "#CC79A7"


def test_apply_style_sets_rcparams():
    style.apply_style()
    assert plt.rcParams["savefig.dpi"] == 150
    assert plt.rcParams["axes.spines.top"] is False
    assert plt.rcParams["pdf.fonttype"] == 42


def test_savefig_writes_small_png(tmp_path):
    style.apply_style()
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1], [0, 1])
    out = style.savefig(fig, tmp_path / "small.png")
    plt.close(fig)
    assert out.exists()
    assert out.stat().st_size < style.MAX_FIGURE_BYTES


# --- geometry -------------------------------------------------------------------------


from aistraj import geo  # noqa: E402
from aistraj.geo import haversine_m  # noqa: E402
from aistraj.viz import geometry  # noqa: E402

MU_LAT, MU_LON = 56.0, 10.5


def test_ellipse_area_matches_closed_form():
    cov = np.array([[400.0**2, 0.0], [0.0, 100.0**2]])
    scale = 1.7
    poly = geometry.ellipse_latlon(MU_LAT, MU_LON, cov, cog0_deg=30.0, scale=scale, n=72)
    expected = np.pi * scale**2 * np.sqrt(np.linalg.det(cov)) / 1e6
    assert geometry.polygon_area_km2(poly) == pytest.approx(expected, rel=0.01)


def test_ellipse_area_matches_for_correlated_covariance():
    cov = np.array([[250.0**2, 90.0**2], [90.0**2, 180.0**2]])
    poly = geometry.ellipse_latlon(MU_LAT, MU_LON, cov, cog0_deg=200.0, scale=2.1, n=96)
    expected = np.pi * 2.1**2 * np.sqrt(np.linalg.det(cov)) / 1e6
    assert geometry.polygon_area_km2(poly) == pytest.approx(expected, rel=0.01)


def test_ellipse_long_axis_follows_course():
    cov = np.diag([400.0**2, 100.0**2])
    poly = geometry.ellipse_latlon(MU_LAT, MU_LON, cov, cog0_deg=90.0, scale=1.0, n=72)
    east, north = geometry.latlon_to_local(poly[:, 0], poly[:, 1], MU_LAT, MU_LON)
    east_extent = np.ptp(east)
    north_extent = np.ptp(north)
    # Course 90 (east): the long semi-axis (400 m) is east-west, the short one north-south.
    assert east_extent > 3.0 * north_extent
    assert east_extent == pytest.approx(800.0, rel=0.01)
    assert north_extent == pytest.approx(200.0, rel=0.01)


def test_circle_radius_matches_haversine():
    radius = 350.0
    ring = geometry.circle_latlon(MU_LAT, MU_LON, radius, n=36)
    # The sphere (haversine) and the WGS84 ellipsoid differ by about 0.3 % at this latitude,
    # so the spherical check has a looser tolerance than the ellipsoidal one.
    d_sphere = haversine_m(MU_LAT, MU_LON, ring[:, 0], ring[:, 1])
    assert np.allclose(d_sphere, radius, rtol=5e-3)
    d_wgs84 = geo.geodesic_m(MU_LAT, MU_LON, ring[:, 0], ring[:, 1])
    assert np.allclose(d_wgs84, radius, rtol=5e-4)


def test_cone_contains_every_input_polygon():
    polys = [
        geometry.circle_latlon(MU_LAT + 0.001 * k, MU_LON + 0.002 * k, 200.0 + 100.0 * k)
        for k in range(3)
    ]
    hull = geometry.cone_polygon(polys)
    from shapely.geometry import Polygon

    envelope = Polygon(hull[:, ::-1]).buffer(1e-9)  # shapely uses (lon, lat)
    for p in polys:
        for lat, lon in p:
            assert envelope.contains(_point(lat, lon))


def _point(lat, lon):
    from shapely.geometry import Point

    return Point(lon, lat)


def test_region_for_kinds():
    mu = (MU_LAT, MU_LON)
    cov = np.diag([300.0**2, 120.0**2])
    ell = geometry.region_for(mu, cov, 2.146, "mahalanobis", cog0_deg=0.0)
    assert ell.shape == (72, 2)
    circ = geometry.region_for(mu, None, 500.0, "euclidean")
    assert geometry.polygon_area_km2(circ) == pytest.approx(np.pi * 0.25, rel=0.01)
    with pytest.raises(ValueError):
        geometry.region_for(mu, None, np.inf, "euclidean")
    with pytest.raises(ValueError):
        geometry.region_for(mu, None, 1.0, "mahalanobis")


# --- coastline ------------------------------------------------------------------------


def test_coastline_loads_and_lies_inside_bbox():
    from aistraj.viz import coastline

    lines = coastline.load_coastline()
    assert len(lines) > 0
    lon_min, lon_max, lat_min, lat_max = coastline.BBOX_LON_LAT
    for line in lines:
        assert line.ndim == 2 and line.shape[1] == 2 and len(line) >= 2
        assert line[:, 0].min() >= lon_min - 1e-9 and line[:, 0].max() <= lon_max + 1e-9
        assert line[:, 1].min() >= lat_min - 1e-9 and line[:, 1].max() <= lat_max + 1e-9


def test_coastline_asset_is_small():
    from aistraj.viz import coastline

    assert coastline.ASSET.stat().st_size < 300_000


def test_plot_coastline_sets_latitude_aspect():
    from aistraj.viz import coastline

    fig, ax = plt.subplots()
    coastline.plot_coastline(ax)
    assert ax.get_aspect() == pytest.approx(1.0 / np.cos(np.radians(56.5)))
    plt.close(fig)


# --- synthetic forecasts shared by the map, figure and animation tests -------------------

from aistraj.data.windows import windows_to_latlon  # noqa: E402
from aistraj.eval.conformal import ConformalCalibrator  # noqa: E402
from aistraj.viz.style import MODEL_KEYS  # noqa: E402

T_STEPS = 30
H_STEPS = 30


def _synthetic_forecasts(seed: int = 0, n_cal: int = 300):
    """Return (calibrator, models) where models maps keys to (mu, cov) in heading frame.

    The truth is a straight course at 4 m/s. Each model is the truth plus a bias and noise,
    with a covariance that grows with the horizon. The calibrator is fitted on separate
    synthetic windows, so the thresholds are finite.
    """
    rng = np.random.default_rng(seed)
    steps = np.arange(1, T_STEPS + 1, dtype=np.float64)
    truth_xy = np.stack([4.0 * 60.0 * steps, np.zeros_like(steps)], axis=-1)  # (T, 2)

    def cov_for(scale: float) -> np.ndarray:
        var = (scale * np.sqrt(steps)) ** 2  # grows with the horizon
        return np.stack([np.diag([v, v / 4.0]) for v in var])  # (T, 2, 2)

    cov_cal = np.broadcast_to(cov_for(30.0), (n_cal, T_STEPS, 2, 2)).copy()
    L = np.linalg.cholesky(cov_cal[0])  # identical covariance per step, shape (T,2,2)
    z = rng.standard_normal((n_cal, T_STEPS, 2))
    noise = np.einsum("tij,ntj->nti", L, z)
    mu_cal = np.zeros((n_cal, T_STEPS, 2))
    Y_cal = mu_cal + noise
    cal = ConformalCalibrator(levels=(0.5, 0.9)).fit(mu_cal, cov_cal, Y_cal)

    models = {}
    for k, key in enumerate(MODEL_KEYS):
        if key in ("observed", "truth"):
            continue
        bias = np.array([0.0, 20.0 * k])
        mu = truth_xy + bias + rng.standard_normal((T_STEPS, 2)) * 5.0 * (1 + k % 3)
        models[key] = (mu, cov_for(30.0 + 5.0 * k))
    return cal, models, truth_xy


def _synthetic_case(name: str, models: list[str], seed: int = 0, cog0: float = 45.0):
    """A case dict in the format documented in ``aistraj.viz.maps``."""
    cal, fitted, truth_xy = _synthetic_forecasts(seed)
    lat0, lon0 = 56.0, 10.5
    lat_t, lon_t = windows_to_latlon(
        truth_xy[None], np.array([lat0]), np.array([lon0]), np.array([cog0])
    )
    hist_s = np.arange(-H_STEPS + 1, 1, dtype=np.float64)
    hist_xy = np.stack([4.0 * 60.0 * hist_s, np.zeros_like(hist_s)], axis=-1)
    lat_h, lon_h = windows_to_latlon(
        hist_xy[None], np.array([lat0]), np.array([lon0]), np.array([cog0])
    )
    predictions = {}
    for key in models:
        mu, cov = fitted[key]
        lat_p, lon_p = windows_to_latlon(
            mu[None], np.array([lat0]), np.array([lon0]), np.array([cog0])
        )
        predictions[key] = {
            "lat": lat_p[0],
            "lon": lon_p[0],
            "cov": cov,
            "thresholds": cal.regions(mu[None], cov[None]),
        }
    return {
        "name": name,
        "hist_lat": lat_h[0],
        "hist_lon": lon_h[0],
        "truth_lat": lat_t[0],
        "truth_lon": lon_t[0],
        "cog0": cog0,
        "predictions": predictions,
    }


# --- forecast map ------------------------------------------------------------------------


def test_forecast_map_writes_self_contained_html(tmp_path):
    from aistraj.viz import maps

    keys = ["stay_still", "cv", "gru", "transformer"]
    cases = [_synthetic_case("case-a", keys, seed=1), _synthetic_case("case-b", keys, seed=2)]
    out = maps.forecast_map(cases, keys, tmp_path / "map.html")
    html = out.read_text()
    for label in ("Stay still", "Constant velocity", "GRU seq2seq", "Transformer"):
        assert label in html
    assert "control.layers" in html  # folium LayerControl JavaScript
    assert "+10 min" in html and "+30 min" in html
    assert "km2" in html
    assert out.stat().st_size < 1_000_000


def test_forecast_map_stays_under_1mb_for_six_cases(tmp_path):
    from aistraj.viz import maps

    keys = ["cv", "ctrv", "kalman", "gru", "lstm", "transformer", "ensemble", "stay_still"]
    cases = [_synthetic_case(f"c{i}", keys, seed=i, cog0=30.0 * i) for i in range(6)]
    out = maps.forecast_map(cases, keys, tmp_path / "six.html")
    assert out.stat().st_size < 1_000_000
