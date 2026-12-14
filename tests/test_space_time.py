"""Tests for the 3D space-time view on synthetic cases (no data, no network)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from aistraj.viz import space_time  # noqa: E402
from aistraj.viz.style import MAX_FIGURE_BYTES  # noqa: E402


def _case(name: str, seed: int, keys=("cv", "gru")) -> dict:
    rng = np.random.default_rng(seed)
    lat0, lon0 = 56.0 + 0.01 * seed, 11.5
    hist_lat = lat0 + np.linspace(-0.03, 0.0, 30)
    hist_lon = lon0 + np.linspace(-0.02, 0.0, 30)
    truth_lat = lat0 + np.linspace(0.0, 0.03, 30)
    truth_lon = lon0 + np.linspace(0.0, 0.02, 30)
    predictions = {}
    for key in keys:
        jitter = rng.normal(0.0, 1e-4, size=(2, 30)).cumsum(axis=1)
        predictions[key] = {
            "lat": truth_lat + jitter[0],
            "lon": truth_lon + jitter[1],
            "cov": None,
            "thresholds": {},
        }
    return {
        "name": name,
        "hist_lat": hist_lat,
        "hist_lon": hist_lon,
        "truth_lat": truth_lat,
        "truth_lon": truth_lon,
        "cog0": 45.0,
        "predictions": predictions,
    }


def test_time_axis_runs_from_minus_history_to_plus_future():
    hist_t, fut_t = space_time.time_axis(30, 30)
    assert hist_t[0] == -29 and hist_t[-1] == 0
    assert fut_t[0] == 1 and fut_t[-1] == 30


def test_html_is_self_contained_with_cdn_plotly_and_small(tmp_path):
    cases = [_case("turn", 0), _case("harbour", 1)]
    out = space_time.trajectory_3d_html(cases, ["cv", "gru"], tmp_path / "maps" / "t3d.html")
    text = out.read_text()
    assert out.stat().st_size < 1_000_000
    assert "cdn.plot.ly" in text
    assert '"type": "scatter3d"' in text or '"type":"scatter3d"' in text
    assert "Longitude (deg E)" in text and "Time from anchor (min)" in text


def test_html_skips_models_missing_from_a_case(tmp_path):
    cases = [_case("turn", 0, keys=("cv",)), _case("harbour", 1, keys=("cv", "gru"))]
    out = space_time.trajectory_3d_html(cases, ["cv", "gru"], tmp_path / "t.html")
    assert "GRU seq2seq" not in out.read_text()


def test_html_rejects_no_cases(tmp_path):
    with pytest.raises(ValueError, match="at least one case"):
        space_time.trajectory_3d_html([], ["cv"], tmp_path / "t.html")


def test_static_png_is_written_and_small(tmp_path):
    cases = [_case("turn", 0), _case("crossing", 2)]
    out = space_time.trajectory_3d_png(cases, ["cv", "gru"], tmp_path / "trajectory_3d.png")
    assert out.exists()
    assert out.stat().st_size < MAX_FIGURE_BYTES
