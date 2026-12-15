"""CI-safe tests for aistraj.viz. Everything runs on the Agg backend and writes to tmp_path."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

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
from aistraj.viz import report  # noqa: E402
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


# --- report figures ----------------------------------------------------------------------

from aistraj.viz import figures  # noqa: E402


def _summary_frame(models, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for key in models:
        for h in ("10", "20", "30", "ADE", "FDE"):
            base = {"10": 60.0, "20": 130.0, "30": 210.0}.get(h, 150.0)
            mean = base * (1 + 0.1 * rng.random())
            rows.append(
                {
                    "model": key,
                    "horizon": h,
                    "mean_err_m": mean,
                    "ci_low_m": mean * 0.9,
                    "ci_high_m": mean * 1.1,
                }
            )
    return pd.DataFrame(rows)


def _save_and_check(fig, path):
    out = style.savefig(fig, path)
    plt.close(fig)
    assert out.exists() and out.stat().st_size < style.MAX_FIGURE_BYTES
    return out


@pytest.fixture
def viz_style():
    style.apply_style()
    yield
    plt.close("all")


def test_error_vs_horizon_with_ci(tmp_path, viz_style):
    models = ["stay_still", "cv", "gru"]
    df = _summary_frame(models)
    fig = figures.error_vs_horizon(df, models, ci=("ci_low_m", "ci_high_m"))
    out = _save_and_check(fig, tmp_path / "evh.png")
    assert out.stat().st_size > 1000


def test_coverage_vs_nominal(tmp_path, viz_style):
    rows = []
    for key in ("cv", "gru"):
        for nom in (0.5, 0.9):
            rows.append({"model": key, "nominal": nom, "empirical": nom + 0.02})
    fig = figures.coverage_vs_nominal(pd.DataFrame(rows))
    _save_and_check(fig, tmp_path / "cov.png")


def test_error_cdf(tmp_path, viz_style):
    rng = np.random.default_rng(1)
    errs = {"cv": rng.gamma(2.0, 50.0, size=(200, 30)), "gru": rng.gamma(2.0, 40.0, (200, 30))}
    fig = figures.error_cdf(errs, step=20)
    _save_and_check(fig, tmp_path / "cdf.png")


def test_speed_bands_are_ordered_by_lower_bound(viz_style):
    bands = ["15+", "5-10", "1-5", "10-15"]
    df = pd.DataFrame(
        {
            "speed_band": bands,
            "count": [10, 20, 30, 40],
            "mean_err_30_m": [1.0, 2.0, 3.0, 4.0],
        }
    )
    fig = figures.error_by_group(df, by="speed_band")
    labels = [t.get_text().split("\n")[0] for t in fig.axes[0].get_xticklabels()]
    assert labels == ["1-5", "5-10", "10-15", "15+"]
    plt.close(fig)


def test_error_by_group_with_and_without_models(tmp_path, viz_style):
    base = pd.DataFrame(
        {
            "ship_group": ["cargo", "tanker", "fishing"],
            "count": [120, 80, 40],
            "vessels": [10, 8, 5],
            "mean_err_10_m": [50.0, 60.0, 70.0],
            "mean_err_20_m": [110.0, 120.0, 150.0],
            "mean_err_30_m": [180.0, 200.0, 240.0],
        }
    )
    _save_and_check(figures.error_by_group(base, "ship_group"), tmp_path / "grp.png")
    multi = pd.concat([base.assign(model=m) for m in ("cv", "gru")], ignore_index=True)
    multi["mean_err_30_m"] *= 1.1
    _save_and_check(figures.error_by_group(multi, "ship_group"), tmp_path / "grp2.png")


def test_training_curves(tmp_path, viz_style):
    paths = []
    for name in ("gru", "transformer"):
        d = tmp_path / name
        d.mkdir()
        rows = [
            {"epoch": e, "train_loss": 3.0 / (e + 1), "val_nll": 3.2 / (e + 1)} for e in range(6)
        ]
        p = d / "metrics.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        paths.append(p)
    _save_and_check(figures.training_curves(paths), tmp_path / "train.png")


def test_coverage_heatmap(tmp_path, viz_style):
    rng = np.random.default_rng(2)
    lat = rng.uniform(54.6, 58.4, 5000)
    lon = rng.uniform(9.1, 13.9, 5000)
    _save_and_check(figures.coverage_heatmap(lat, lon, bins=60), tmp_path / "heat.png")


def test_attention_heatmap(tmp_path, viz_style):
    attn = np.random.default_rng(3).random((30, 30))
    _save_and_check(figures.attention_heatmap(attn), tmp_path / "attn.png")
    with pytest.raises(ValueError):
        figures.attention_heatmap(np.zeros(30))


def test_attention_map_has_two_panels_and_one_colourbar(tmp_path, viz_style):
    rng = np.random.default_rng(4)
    mean = rng.random((30, 30))
    turn = rng.random((30, 30))
    fig = figures.attention_map(mean, turn)
    assert len(fig.axes) == 3  # two panels and the colourbar
    _save_and_check(fig, tmp_path / "attn_map.png")
    assert len(figures.attention_map(mean).axes) == 2  # mean only: one panel and the colourbar
    with pytest.raises(ValueError):
        figures.attention_map(mean, np.zeros((30, 20)))


class _FakeAttentionModel(torch.nn.Module):
    """Returns (raw, weights) like the Transformer: weights (B, T, H), each row sums to one."""

    def __init__(self, T: int = 30, H: int = 30):
        super().__init__()
        gen = torch.Generator().manual_seed(0)
        self.logits = torch.nn.Parameter(torch.randn(T, H, generator=gen))

    def forward(self, x_seq, x_static, return_attention: bool = False):
        raw = x_seq.mean(dim=(1, 2)).unsqueeze(1)
        if not return_attention:
            return raw
        weights = torch.softmax(self.logits, dim=-1).expand(x_seq.shape[0], -1, -1)
        return raw, weights


def test_write_attention_map_returns_shape_and_saves_file(tmp_path, viz_style):
    rng = np.random.default_rng(5)
    data = {
        "X_seq": rng.normal(size=(50, 30, 4)).astype(np.float32),
        "X_static": rng.normal(size=(50, 3)).astype(np.float32),
    }
    model = _FakeAttentionModel()
    mean = report.write_attention_map(model, data, tmp_path, turn_index=7, n=20, seed=0)
    assert mean.shape == (30, 30)
    np.testing.assert_allclose(mean.sum(axis=1), 1.0, atol=1e-6)
    path = tmp_path / "attention_map.png"
    assert path.is_file() and 0 < path.stat().st_size < style.MAX_FIGURE_BYTES
    # Asking for more windows than exist uses them all, and no turn panel is drawn.
    mean_all = report.write_attention_map(model, data, tmp_path / "all", None, n=500)
    assert mean_all.shape == (30, 30)
    assert (tmp_path / "all" / "attention_map.png").is_file()


def test_sample_windows_is_seeded_sorted_and_capped():
    a = report.sample_windows(100, 20, seed=0)
    assert a.shape == (20,) and np.all(np.diff(a) > 0)
    np.testing.assert_array_equal(a, report.sample_windows(100, 20, seed=0))
    assert not np.array_equal(a, report.sample_windows(100, 20, seed=1))
    assert report.sample_windows(10, 50, seed=0).tolist() == list(range(10))


def test_stopped_turn_rule_does_not_reuse_the_turn_rule_text():
    # The stopped_turn panel is the turn rule without its SOG check. Its README row must not
    # repeat the turn rule, which requires reported SOG to match the track.
    assert report.TURN_RULE not in report.STOPPED_TURN_RULE
    assert "matching the track" not in report.STOPPED_TURN_RULE
    assert "reported SOG is not checked" in report.STOPPED_TURN_RULE


def test_case_panel(tmp_path, viz_style):
    keys = ["stay_still", "cv", "gru", "ensemble"]
    case = _synthetic_case("panel", keys, seed=4)
    fig = figures.case_panel(case, keys)
    _save_and_check(fig, tmp_path / "panel.png")


# --- animation ---------------------------------------------------------------------------


def test_animate_cases_writes_small_gif(tmp_path):
    from aistraj.viz import animate

    keys = ["cv", "gru", "ensemble"]
    frames = [_synthetic_case(f"ship-{i}", keys, seed=i, cog0=45.0) for i in range(5)]
    out = animate.animate_cases(frames, tmp_path / "voyage.gif", fps=4, max_frames=60)
    assert out.exists()
    assert out.stat().st_size < 3_000_000
    from PIL import Image

    with Image.open(out) as im:
        assert im.format == "GIF"
        assert getattr(im, "n_frames", 1) == 5


def test_animate_subsamples_to_max_frames(tmp_path):
    from PIL import Image

    from aistraj.viz import animate

    keys = ["cv"]
    frames = [_synthetic_case("ship", keys, seed=0) for _ in range(12)]
    out = animate.animate_cases(frames, tmp_path / "sub.gif", fps=4, max_frames=4)
    with Image.open(out) as im:
        assert im.n_frames == 4


def test_forecast_map_limits_regions_to_the_given_models(tmp_path):
    from aistraj.viz import maps

    keys = ["cv", "ctrv", "gru"]
    cases = [_synthetic_case(f"c{i}", keys, seed=i, cog0=30.0 * i) for i in range(3)]
    full = maps.forecast_map(cases, keys, tmp_path / "full.html")
    slim = maps.forecast_map(cases, keys, tmp_path / "slim.html", region_models=["cv"])
    assert slim.stat().st_size < full.stat().st_size
    assert "GRU seq2seq" in slim.read_text() and "CTRV" in slim.read_text()


# --- VES-9: case-panel captions and seed-grouped training curves ----------------------------


def test_region_levels_text_names_every_drawn_level():
    assert figures.region_levels_text((0.9,)) == "90 %"
    assert figures.region_levels_text((0.9, 0.5)) == "50 % and 90 %"
    assert figures.region_levels_text((0.5, 0.7, 0.9)) == "50 %, 70 % and 90 %"


def test_parse_run_label_maps_seed_runs_to_their_model():
    assert figures.parse_run_label("v_gru_s0") == ("gru", 0)
    assert figures.parse_run_label("v_gru_mdn_s2") == ("gru_mdn", 2)
    assert figures.parse_run_label("main_gru") == ("gru", None)
    key, _ = figures.parse_run_label("v_gru_s0")
    assert figures._label(key) == "GRU seq2seq"


def test_val_ade_curves_groups_seeds_under_one_display_name(tmp_path, viz_style):
    paths = []
    for seed in (0, 1):
        d = tmp_path / f"v_gru_s{seed}"
        d.mkdir()
        rows = [
            {"epoch": e, "val_ade": 100.0 + 10 * seed - e, "best": int(e == 2)} for e in range(4)
        ]
        p = d / "metrics.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        paths.append(p)
    fig = figures.val_ade_curves(paths)
    assert fig.axes[0].get_legend_handles_labels()[1] == ["GRU seq2seq (2 seeds)"]
    _save_and_check(fig, tmp_path / "curves.png")
