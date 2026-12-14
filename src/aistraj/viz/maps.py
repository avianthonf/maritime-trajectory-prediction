"""Interactive forecast map (folium, OpenStreetMap tiles, no API token).

``forecast_map`` writes one HTML file that shows, for each case, the observed history, the
true future track and each model's predicted track. Each model is a ``FeatureGroup``, so
``LayerControl`` toggles it. Regions are drawn at +10, +20 and +30 minutes for the 50 % and
90 % levels. Tooltips give the model, the horizon, the displacement error in metres and the
region area in km^2.

Input format. ``cases`` is a sequence of dicts with these keys:

* ``name``: str, shown in tooltips.
* ``hist_lat``, ``hist_lon``: (H,) history in degrees.
* ``truth_lat``, ``truth_lon``: (T,) true future in degrees, T = 30 for the default setup.
* ``cog0``: float, the anchor course in degrees (orients the heading frame).
* ``predictions``: dict from model key to a dict with ``lat`` (T,), ``lon`` (T,), ``cov``
  ((T, 2, 2) in heading-frame m^2, or None for a point forecaster) and ``thresholds`` (dict
  from level to (T,) array, as returned by ``ConformalCalibrator.regions``).

The HTML is self-contained except for the Leaflet JavaScript and CSS, which folium loads from
a CDN, and the OpenStreetMap tiles, which need a network connection to view. Coordinates are
rounded to 5 decimals (about 1 m) and regions use 48 vertices, so six cases stay well under
1 MB.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import folium
import numpy as np

from aistraj.geo import haversine_m
from aistraj.viz.geometry import polygon_area_km2, prediction_regions
from aistraj.viz.style import MODEL_COLORS, MODEL_LABELS, MODEL_LINESTYLES, MODEL_LINEWIDTHS

HORIZON_STEPS: dict[int, int] = {10: 9, 20: 19, 30: 29}  # minutes -> zero-based step index
LEVEL_OPACITY: dict[float, float] = {0.5: 0.35, 0.9: 0.15}
COORD_DECIMALS = 5
POLYGON_VERTICES = 48  # enough for smooth 50 %/90 % ellipses, and keeps the HTML small

__all__ = ["build_forecast_map", "forecast_map"]


def _dash_for(linestyle) -> str | None:
    """Map a matplotlib linestyle to a Leaflet dash array (None for solid)."""
    if linestyle == "-":
        return None
    named = {"--": "8,6", "-.": "8,4,2,4", ":": "2,4"}
    if isinstance(linestyle, str):
        return named.get(linestyle)
    if isinstance(linestyle, tuple) and len(linestyle) == 2:
        pattern = linestyle[1]
        return ",".join(str(int(v)) for v in pattern)
    return None


def _latlon_list(lat, lon) -> list[list[float]]:
    arr = np.column_stack([np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)])
    return np.round(arr, COORD_DECIMALS).tolist()


def _polygon_list(poly: np.ndarray) -> list[list[float]]:
    return np.round(np.asarray(poly, dtype=np.float64), COORD_DECIMALS).tolist()


def forecast_map(
    cases: Sequence[Mapping],
    models: Sequence[str],
    out_html: str | Path,
    region_models: Sequence[str] | None = None,
) -> Path:
    """Write an interactive folium map of ``cases`` and ``models`` to ``out_html``.

    ``models`` lists the model keys to draw (see ``aistraj.viz.style.MODEL_KEYS``). Each model
    gets one toggleable group. Truth and history are always shown. ``region_models`` limits the
    polygons (50 % and 90 % regions) to those models; None draws them for every model. Returns
    the output path.
    """
    m = build_forecast_map(cases, models, region_models)
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out))
    return out


def build_forecast_map(
    cases: Sequence[Mapping],
    models: Sequence[str],
    region_models: Sequence[str] | None = None,
) -> folium.Map:
    """Return the folium map that ``forecast_map`` saves, without writing a file.

    The demo app uses this to render the same map inside Streamlit. Input format and
    arguments are as for ``forecast_map``.
    """
    if not cases:
        raise ValueError("need at least one case")

    all_lat: list[float] = []
    all_lon: list[float] = []
    for case in cases:
        all_lat += list(np.asarray(case["hist_lat"], dtype=float))
        all_lat += list(np.asarray(case["truth_lat"], dtype=float))
        all_lon += list(np.asarray(case["hist_lon"], dtype=float))
        all_lon += list(np.asarray(case["truth_lon"], dtype=float))

    m = folium.Map(
        location=[float(np.mean(all_lat)), float(np.mean(all_lon))],
        zoom_start=12,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    truth_group = folium.FeatureGroup(name="Truth and history", show=True)
    for case in cases:
        name = str(case["name"])
        folium.PolyLine(
            _latlon_list(case["hist_lat"], case["hist_lon"]),
            color=MODEL_COLORS["stay_still"],
            weight=3,
            opacity=0.9,
            tooltip=f"{name}: history",
        ).add_to(truth_group)
        folium.PolyLine(
            _latlon_list(case["truth_lat"], case["truth_lon"]),
            color=MODEL_COLORS["truth"],
            weight=4,
            tooltip=f"{name}: truth",
        ).add_to(truth_group)
    truth_group.add_to(m)

    bounds_lat = list(all_lat)
    bounds_lon = list(all_lon)
    for key in models:
        if key not in MODEL_COLORS:
            raise KeyError(f"unknown model key {key!r}")
        group = folium.FeatureGroup(name=MODEL_LABELS[key], show=True)
        color = MODEL_COLORS[key]
        for case in cases:
            pred = case["predictions"].get(key)
            if pred is None:
                continue
            name = str(case["name"])
            t_lat = np.asarray(pred["lat"], dtype=np.float64)
            t_lon = np.asarray(pred["lon"], dtype=np.float64)
            folium.PolyLine(
                _latlon_list(t_lat, t_lon),
                color=color,
                weight=MODEL_LINEWIDTHS.get(key, 1.6) + 1.0,
                dash_array=_dash_for(MODEL_LINESTYLES[key]),
                tooltip=f"{MODEL_LABELS[key]} ({name})",
            ).add_to(group)
            bounds_lat += list(t_lat)
            bounds_lon += list(t_lon)

            draw_regions = region_models is None or key in region_models
            regions = (
                prediction_regions(
                    t_lat,
                    t_lon,
                    pred.get("cov"),
                    pred["thresholds"],
                    float(case["cog0"]),
                    n=POLYGON_VERTICES,
                )
                if draw_regions
                else {}
            )
            truth_lat = np.asarray(case["truth_lat"], dtype=np.float64)
            truth_lon = np.asarray(case["truth_lon"], dtype=np.float64)
            for horizon, step in HORIZON_STEPS.items():
                err_m = float(
                    haversine_m(t_lat[step], t_lon[step], truth_lat[step], truth_lon[step])
                )
                folium.CircleMarker(
                    location=[
                        round(float(t_lat[step]), COORD_DECIMALS),
                        round(float(t_lon[step]), COORD_DECIMALS),
                    ],
                    radius=4,
                    color=color,
                    fill=True,
                    fill_opacity=1.0,
                    tooltip=(f"{MODEL_LABELS[key]}, +{horizon} min, error {err_m:.0f} m"),
                ).add_to(group)
                for level, per_step in regions.items():
                    poly = per_step.get(step)
                    if poly is None:
                        continue
                    area = polygon_area_km2(poly)
                    folium.Polygon(
                        locations=_polygon_list(poly),
                        color=color,
                        weight=1,
                        fill=True,
                        fill_color=color,
                        fill_opacity=LEVEL_OPACITY.get(level, 0.2),
                        tooltip=(
                            f"{MODEL_LABELS[key]}, +{horizon} min, {round(level * 100)} % region, "
                            f"area {area:.3f} km2, error {err_m:.0f} m"
                        ),
                    ).add_to(group)
                    bounds_lat += list(poly[:, 0])
                    bounds_lon += list(poly[:, 1])
        group.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    m.fit_bounds(
        [
            [float(np.min(bounds_lat)), float(np.min(bounds_lon))],
            [float(np.max(bounds_lat)), float(np.max(bounds_lon))],
        ]
    )
    return m
