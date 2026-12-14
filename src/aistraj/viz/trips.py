"""Animated trips view: a sample of test tracks, with the forecasts of a few highlighted windows.

The page is a folium map with the OpenStreetMap basemap (no token) and folium's
TimestampedGeoJson animation, which runs on Leaflet and needs no WebGL. The first choice was a
pydeck TripsLayer. Its page loaded and accepted new layers, but deck.gl drew no pixels in headless
Chrome, so the animation could not be checked, and the fallback was used instead.

Clock: each track carries absolute times in seconds. Background tracks are the test windows that
fall in the busiest ``span_min`` minutes of the test set, so the animation shows many vessels at
once. Each highlighted window adds its history, the true future and each model's forecast, drawn
in the model colours of ``aistraj.viz.style``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import folium
import numpy as np
from folium.plugins import TimestampedGeoJson

from aistraj.viz.style import MODEL_COLORS, OKABE_ITO

TILES = "OpenStreetMap"  # folium built-in; CARTO tiles now need an API key
MAX_HTML_BYTES = 1_000_000
DEFAULT_SPAN_MIN = 60  # minutes of the busiest test period that the background is drawn from
DEFAULT_TRAIL_MIN = 15  # minutes a track stays visible behind the moving point
DECIMALS = 5  # about 1 m in latitude
NS_PER_S = 1_000_000_000
BACKGROUND_RGB = (150, 150, 150)  # the same grey as the stay-still baseline in the 2D figures
BACKGROUND_WEIGHT = 2
HIGHLIGHT_WEIGHT = 4

__all__ = [
    "Track",
    "background_tracks",
    "busiest_period",
    "highlight_tracks",
    "select_windows",
    "trips_html",
]


@dataclass(frozen=True)
class Track:
    """One track: epoch seconds, lon and lat in degrees, an RGB colour and a line width."""

    times_s: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    rgb: tuple[int, int, int]
    weight: int = BACKGROUND_WEIGHT


def _hex_rgb(hex_colour: str) -> tuple[int, int, int]:
    h = hex_colour.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _minutes(n_hist: int, n_future: int) -> np.ndarray:
    """Minutes from the anchor: history -(n-1)..0, future 1..m, in seconds."""
    return (
        np.concatenate([np.arange(-n_hist + 1, 1), np.arange(1, n_future + 1)]).astype(np.float64)
        * 60.0
    )


def busiest_period(anchor_s: np.ndarray, span_min: float) -> np.ndarray:
    """Indices of the windows whose anchors fall in the busiest ``span_min``-minute period.

    The period starts at one anchor and runs for ``span_min`` minutes; the first period with the
    most anchors wins. The page shows only this period, so the animation covers one busy hour
    rather than the whole test set.
    """
    if anchor_s.size == 0:
        return np.zeros(0, dtype=np.intp)
    order = np.argsort(anchor_s)
    sorted_s = anchor_s[order]
    span_s = span_min * 60.0
    ends = np.searchsorted(sorted_s, sorted_s + span_s, side="left")
    start_s = sorted_s[int(np.argmax(ends - np.arange(sorted_s.size)))]
    return np.flatnonzero((anchor_s >= start_s) & (anchor_s < start_s + span_s))


def select_windows(
    data: Mapping[str, np.ndarray],
    err_30_m: np.ndarray | None = None,
    n_background: int = 250,
    n_highlight: int = 3,
    span_min: float = DEFAULT_SPAN_MIN,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Window indices for the page: (background sample, highlighted windows).

    Both come from the busiest period (``busiest_period``). The background is a seeded random
    sample. The highlighted windows are the ``n_highlight`` windows with the largest +30 min
    error of the model in ``err_30_m`` (one per vessel), or the first ones when it is None.
    """
    if n_background < 1 or n_highlight < 1:
        raise ValueError("need at least one background and one highlighted window")
    anchor_s = np.asarray(data["t0"], dtype=np.int64) / NS_PER_S
    cand = busiest_period(anchor_s, span_min)
    if cand.size == 0:
        raise ValueError("no test windows to draw")
    rng = np.random.default_rng(seed)
    background = np.sort(rng.choice(cand, size=min(n_background, cand.size), replace=False))
    ranked = cand if err_30_m is None else cand[np.argsort(-np.asarray(err_30_m)[cand])]
    highlight: list[int] = []
    vessels: set[int] = set()
    for i in ranked:
        mmsi = int(data["mmsi"][i]) if "mmsi" in data else int(i)
        if mmsi in vessels:
            continue
        vessels.add(mmsi)
        highlight.append(int(i))
        if len(highlight) == n_highlight:
            break
    return background, np.asarray(highlight, dtype=np.intp)


def background_tracks(data: Mapping[str, np.ndarray], indices: Sequence[int]) -> list[Track]:
    """One track per window in ``indices``: the history, then the true future.

    Each track runs from 29 min before the anchor to 30 min after it.
    """
    anchor_s = np.asarray(data["t0"], dtype=np.int64) / NS_PER_S
    n_hist = np.asarray(data["hist_lat"]).shape[1]
    n_future = np.asarray(data["future_lat"]).shape[1]
    offsets = _minutes(n_hist, n_future)
    tracks: list[Track] = []
    for i in indices:
        lat = np.concatenate([data["hist_lat"][i], data["future_lat"][i]]).astype(np.float64)
        lon = np.concatenate([data["hist_lon"][i], data["future_lon"][i]]).astype(np.float64)
        tracks.append(Track(anchor_s[i] + offsets, lon, lat, BACKGROUND_RGB))
    return tracks


def highlight_tracks(
    cases: Sequence[Mapping],
    models: Sequence[str],
    history_min: int = 10,
) -> list[Track]:
    """The observed history (last ``history_min`` minutes), truth and each model's forecast.

    Each case needs ``t0_ns`` (the anchor time in nanoseconds), as the demo and the report build
    it. Cases without it are skipped, and an error is raised if none is usable.
    """
    tracks: list[Track] = []
    for case in cases:
        if "t0_ns" not in case:
            continue
        anchor = int(case["t0_ns"]) / NS_PER_S
        hist_lat = np.asarray(case["hist_lat"], dtype=np.float64)[-history_min:]
        hist_lon = np.asarray(case["hist_lon"], dtype=np.float64)[-history_min:]
        hist_t = anchor + np.arange(-hist_lat.size + 1, 1) * 60.0
        truth_lat = np.asarray(case["truth_lat"], dtype=np.float64)
        truth_lon = np.asarray(case["truth_lon"], dtype=np.float64)
        truth_t = anchor + np.arange(1, truth_lat.size + 1) * 60.0
        tracks.append(
            Track(
                np.concatenate([hist_t, truth_t]),
                np.concatenate([hist_lon, truth_lon]),
                np.concatenate([hist_lat, truth_lat]),
                _hex_rgb(OKABE_ITO["black"]),
                HIGHLIGHT_WEIGHT,
            )
        )
        for key in models:
            pred = case["predictions"].get(key)
            if pred is None:
                continue
            p_lat = np.asarray(pred["lat"], dtype=np.float64)
            p_lon = np.asarray(pred["lon"], dtype=np.float64)
            p_t = anchor + np.arange(1, p_lat.size + 1) * 60.0
            tracks.append(
                Track(
                    np.concatenate([hist_t, p_t]),
                    np.concatenate([hist_lon, p_lon]),
                    np.concatenate([hist_lat, p_lat]),
                    _hex_rgb(MODEL_COLORS.get(key, OKABE_ITO["black"])),
                    HIGHLIGHT_WEIGHT,
                )
            )
    if not tracks:
        raise ValueError("no case has t0_ns and a forecast: nothing to highlight")
    return tracks


def _feature(tr: Track) -> dict:
    """One GeoJSON LineString with a time per vertex, in epoch milliseconds, and its style."""
    coords = np.stack([tr.lon, tr.lat], axis=1).round(DECIMALS).tolist()
    stamps = (tr.times_s * 1000.0).round().astype(np.int64).tolist()
    hex_colour = "#{:02x}{:02x}{:02x}".format(*tr.rgb)
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": coords},
        "properties": {
            "times": stamps,
            "style": {"color": hex_colour, "weight": tr.weight, "opacity": 0.85},
            # the moving point at each time step is a small dot in the track's colour
            "icon": "circle",
            "iconstyle": {
                "radius": 2 * tr.weight + 1,
                "color": hex_colour,
                "fillColor": hex_colour,
                "fillOpacity": 0.95,
                "weight": 1,
            },
        },
    }


def trips_html(
    background: Sequence[Track],
    highlights: Sequence[Track],
    out_html: Path,
    *,
    trail_min: float | None = DEFAULT_TRAIL_MIN,
    max_bytes: int = MAX_HTML_BYTES,
) -> Path:
    """Write the animated map to ``out_html`` and return the path.

    The animation steps one minute of data per frame and loops. Raises ValueError, and removes
    the file, if the page is larger than ``max_bytes``.
    """
    tracks = [*background, *highlights]
    if not tracks:
        raise ValueError("need at least one track")
    centre_lat = float(np.mean([np.mean(tr.lat) for tr in tracks]))
    centre_lon = float(np.mean([np.mean(tr.lon) for tr in tracks]))
    fmap = folium.Map(location=[centre_lat, centre_lon], zoom_start=8, tiles=TILES)
    collection = {"type": "FeatureCollection", "features": [_feature(tr) for tr in tracks]}
    TimestampedGeoJson(
        collection,
        period="PT1M",
        duration=None if trail_min is None else f"PT{int(round(trail_min))}M",
        transition_time=100,
        auto_play=True,
        loop=True,
        add_last_point=True,
        time_slider_drag_update=False,
    ).add_to(fmap)
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fmap.save(str(out_html))
    size = out_html.stat().st_size
    if size >= max_bytes:
        out_html.unlink()
        raise ValueError(f"trips page is {size} bytes, over the {max_bytes} byte limit")
    return out_html
