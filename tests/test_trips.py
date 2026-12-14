"""Tests for the animated trips map, on small synthetic windows."""

from __future__ import annotations

import numpy as np
import pytest

from aistraj.viz import trips

NS = 1_000_000_000
T_BASE = 1_709_251_200  # 2024-03-01 00:00 UTC, in seconds


def _data(n: int = 40, seed: int = 0) -> dict[str, np.ndarray]:
    """Windows in two clusters: 30 in a busy hour and 10 spread over a day."""
    rng = np.random.default_rng(seed)
    busy = T_BASE + 3600 * 12 + rng.uniform(0, 3000, size=30)
    quiet = T_BASE + rng.uniform(0, 86400, size=n - 30)
    anchors = np.concatenate([busy, quiet])
    lat0 = 55.5 + rng.uniform(0, 2.0, size=n)
    lon0 = 11.0 + rng.uniform(0, 2.0, size=n)
    steps = np.linspace(-29, 0, 30)
    fsteps = np.linspace(1, 30, 30)
    return {
        "t0": (anchors * NS).astype(np.int64),
        "mmsi": np.arange(n, dtype=np.int64) % 17,
        "hist_lat": lat0[:, None] + 1e-4 * steps[None, :],
        "hist_lon": lon0[:, None] + 1e-4 * steps[None, :],
        "future_lat": lat0[:, None] + 1e-4 * fsteps[None, :],
        "future_lon": lon0[:, None] + 1e-4 * fsteps[None, :],
    }


def _case(data, i: int, models: dict[str, float]) -> dict:
    preds = {
        key: {
            "lat": data["future_lat"][i] + shift,
            "lon": data["future_lon"][i],
        }
        for key, shift in models.items()
    }
    return {
        "t0_ns": int(data["t0"][i]),
        "hist_lat": data["hist_lat"][i],
        "hist_lon": data["hist_lon"][i],
        "truth_lat": data["future_lat"][i],
        "truth_lon": data["future_lon"][i],
        "predictions": preds,
    }


def test_busiest_period_finds_the_dense_hour():
    data = _data()
    idx = trips.busiest_period(np.asarray(data["t0"]) / NS, span_min=60)
    # the 30 busy windows are all in; a quiet window may fall in the same hour by chance
    assert set(range(30)) <= set(idx.tolist())
    assert idx.size >= 30


def test_select_windows_background_in_period_and_highlights_distinct_vessels():
    data = _data()
    err = np.zeros(40)
    err[35] = 5.0  # outside the busy hour: must not be picked
    err[3] = 4.0
    err[7] = 3.0
    background, highlight = trips.select_windows(data, err_30_m=err, n_background=10)
    assert background.size == 10
    assert set(background) <= set(range(30))
    assert 35 not in highlight
    assert list(highlight[:2]) == [3, 7]
    mmsi = [int(data["mmsi"][i]) for i in highlight]
    assert len(set(mmsi)) == len(mmsi)


def test_select_windows_rejects_empty_request():
    with pytest.raises(ValueError):
        trips.select_windows(_data(), n_background=0)


def test_background_tracks_run_history_then_future():
    data = _data()
    tracks = trips.background_tracks(data, [0, 1])
    assert len(tracks) == 2
    tr = tracks[0]
    assert tr.lat.size == 60 and tr.lon.size == 60 and tr.times_s.size == 60
    assert np.all(np.diff(tr.times_s) > 0)
    # the anchor sits between minute -1 and minute +1
    anchor = float(data["t0"][0]) / NS
    assert tr.times_s[0] == pytest.approx(anchor - 29 * 60)
    assert tr.times_s[-1] == pytest.approx(anchor + 30 * 60)
    assert tr.rgb == trips.BACKGROUND_RGB


def test_highlight_tracks_skip_cases_without_time_and_need_one():
    data = _data()
    case = _case(data, 0, {"gru": 0.001})
    no_time = {k: v for k, v in case.items() if k != "t0_ns"}
    with pytest.raises(ValueError):
        trips.highlight_tracks([no_time], ["gru"])
    hl = trips.highlight_tracks([case, no_time], ["gru", "cv"])
    # truth plus one forecast from the first case; the second is skipped
    assert len(hl) == 2
    assert all(tr.weight == trips.HIGHLIGHT_WEIGHT for tr in hl)


def test_highlight_forecast_starts_at_anchor_and_follows_history():
    data = _data()
    case = _case(data, 2, {"gru": 0.001})
    hl = trips.highlight_tracks([case], ["gru"])
    forecast = hl[1]
    anchor = int(data["t0"][2]) / NS
    assert forecast.times_s[9] == pytest.approx(anchor)  # the 10th history point is the anchor
    assert forecast.times_s[-1] == pytest.approx(anchor + 30 * 60)
    assert forecast.lat.size == forecast.times_s.size


def test_trips_html_is_a_small_timestamped_map(tmp_path):
    data = _data()
    bg = trips.background_tracks(data, list(range(12)))
    case = _case(data, 1, {"gru": 0.001, "cv": -0.001})
    hl = trips.highlight_tracks([case], ["gru", "cv"])
    out = trips.trips_html(bg, hl, tmp_path / "trips.html")
    text = out.read_text(encoding="utf-8")
    assert "TimestampedGeoJson" in text or "timeDimension" in text
    assert "LineString" in text
    assert out.stat().st_size < trips.MAX_HTML_BYTES


def test_trips_html_over_the_limit_is_removed(tmp_path):
    data = _data()
    bg = trips.background_tracks(data, list(range(12)))
    with pytest.raises(ValueError, match="over the"):
        trips.trips_html(bg, [], tmp_path / "trips.html", max_bytes=1000)
    assert not (tmp_path / "trips.html").exists()


def test_trips_html_needs_a_track(tmp_path):
    with pytest.raises(ValueError):
        trips.trips_html([], [], tmp_path / "trips.html")
