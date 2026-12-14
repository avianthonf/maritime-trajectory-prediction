"""3D space-time view: longitude, latitude and time from the anchor, for a few cases.

Each case shows the observed history, the true future and each model's forecast as a line in
(lon, lat, t), with t in minutes from the anchor (history -29 to 0, future 1 to 30). Markers on
each forecast mark +10, +20 and +30 min. Lines use the Okabe-Ito colours and dash patterns of
``aistraj.viz.style``, so a model looks the same here as in the 2D figures.

``trajectory_3d_html`` writes an interactive plotly figure that loads plotly.js from the CDN
(``include_plotlyjs="cdn"``), so the file stays small. ``trajectory_3d_png`` writes a static
image with matplotlib's mplot3d, because kaleido (plotly's image exporter) is not a dependency.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.ticker import MaxNLocator

from aistraj.viz.style import MODEL_COLORS, MODEL_LABELS, MODEL_LINESTYLES, OKABE_ITO, savefig

HORIZON_INDEX: tuple[int, ...] = (9, 19, 29)  # the +10, +20 and +30 min steps of the forecast
COS_LAT_MID = float(np.cos(np.radians(56.5)))  # the study box's mid latitude
PLOTLY_DASH = {"-": "solid", "--": "dash", ":": "dot", "-.": "dashdot"}
MPL_DASH = {"solid": "-", "dash": "--", "dot": ":", "dashdot": "-.", "longdash": (0, (6, 2))}
MAX_HTML_BYTES = 1_000_000
TIME_ASPECT = 0.6  # the time axis is drawn at 0.6 of the larger ground extent

__all__ = ["COS_LAT_MID", "time_axis", "trajectory_3d_html", "trajectory_3d_png"]


def time_axis(n_hist: int, n_future: int) -> tuple[np.ndarray, np.ndarray]:
    """Minutes from the anchor for the history (ending at 0) and the future (starting at 1)."""
    return np.arange(-n_hist + 1, 1, dtype=np.float64), np.arange(1, n_future + 1, dtype=np.float64)


def _series(case: Mapping, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(lon, lat, t) for ``key``: "history", "truth", or a model key with a forecast.

    The truth starts at the anchor so that it joins the history without a gap.
    """
    hist_t, fut_t = time_axis(len(case["hist_lat"]), len(case["truth_lat"]))
    if key == "history":
        return np.asarray(case["hist_lon"]), np.asarray(case["hist_lat"]), hist_t
    if key == "truth":
        lon = np.concatenate([[case["hist_lon"][-1]], case["truth_lon"]])
        lat = np.concatenate([[case["hist_lat"][-1]], case["truth_lat"]])
        return np.asarray(lon, float), np.asarray(lat, float), np.concatenate([[0.0], fut_t])
    pred = case["predictions"][key]
    _, pred_t = time_axis(len(case["hist_lat"]), len(pred["lat"]))
    return np.asarray(pred["lon"], float), np.asarray(pred["lat"], float), pred_t


def _layers(keys: Sequence[str]) -> list[tuple[str, str, str, float, str, str]]:
    """Each line to draw: (legend group, series key, colour, width, dash, legend label)."""
    out = [
        ("history", "history", MODEL_COLORS["stay_still"], 6.0, "solid", "Observed history"),
        ("truth", "truth", MODEL_COLORS["truth"], 5.0, "solid", "Truth"),
    ]
    for key in keys:
        style = MODEL_LINESTYLES.get(key, "-")
        dash = PLOTLY_DASH.get(style, "longdash") if isinstance(style, str) else "longdash"
        out.append(
            (
                key,
                key,
                MODEL_COLORS.get(key, OKABE_ITO["black"]),
                4.0,
                dash,
                MODEL_LABELS.get(key, key),
            )
        )
    return out


def _keys(cases: Sequence[Mapping], models: Sequence[str]) -> list[str]:
    """The models that have a forecast in every case, in the order given."""
    if not cases:
        raise ValueError("need at least one case")
    return [k for k in models if all(k in c["predictions"] for c in cases)]


def trajectory_3d_html(
    cases: Sequence[Mapping], models: Sequence[str], out_html: str | Path
) -> Path:
    """Write the interactive 3D space-time figure to ``out_html`` and return the path.

    Raises ``ValueError`` (and writes nothing) if the file would be 1 MB or larger.
    """
    keys = _keys(cases, models)
    fig = go.Figure()
    shown: set[str] = set()
    for case in cases:
        name = str(case["name"])
        for group, series, color, width, dash, label in _layers(keys):
            lon, lat, t = _series(case, series)
            fig.add_trace(
                go.Scatter3d(
                    x=np.round(lon, 5),
                    y=np.round(lat, 5),
                    z=t,
                    mode="lines",
                    name=label,
                    legendgroup=group,
                    showlegend=group not in shown,
                    line={"color": color, "width": width, "dash": dash},
                    hovertemplate=f"{name}: {label}<br>lon %{{x:.4f}}<br>lat %{{y:.4f}}"
                    "<br>t %{z:.0f} min<extra></extra>",
                )
            )
            shown.add(group)
            if series in keys:
                idx = list(HORIZON_INDEX)
                fig.add_trace(
                    go.Scatter3d(
                        x=np.round(lon[idx], 5),
                        y=np.round(lat[idx], 5),
                        z=t[idx],
                        mode="markers",
                        marker={"color": color, "size": 3},
                        legendgroup=group,
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
    _layout(fig, "Space-time view: lon, lat and minutes from the anchor")
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out), include_plotlyjs="cdn", full_html=True)
    size = out.stat().st_size
    if size >= MAX_HTML_BYTES:
        out.unlink()
        raise ValueError(f"{out.name} is {size} bytes, above the 1 MB limit")
    return out


def _layout(fig: go.Figure, title: str) -> None:
    fig.update_layout(
        title={"text": title, "x": 0.02},
        scene={
            "xaxis_title": "Longitude (deg E)",
            "yaxis_title": "Latitude (deg N)",
            "zaxis_title": "Time from anchor (min)",
            "aspectmode": "manual",
            "aspectratio": {"x": COS_LAT_MID, "y": 1.0, "z": TIME_ASPECT},
        },
        legend={"x": 0.01, "y": 0.99},
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
    )


def trajectory_3d_png(cases: Sequence[Mapping], models: Sequence[str], out_png: str | Path) -> Path:
    """Write a static 3D space-time figure with matplotlib's mplot3d and return the path.

    The box follows the ground scale: a degree of longitude is ``COS_LAT_MID`` times a degree of
    latitude, and the time axis is ``TIME_ASPECT`` of the larger ground extent. ``savefig``
    checks the file against the 1 MB limit.
    """
    keys = _keys(cases, models)
    fig = plt.figure(figsize=(6.4, 5.4))
    ax = fig.add_subplot(projection="3d")
    shown: set[str] = set()
    for case in cases:
        for group, series, color, width, dash, label in _layers(keys):
            lon, lat, t = _series(case, series)
            ax.plot(
                lon,
                lat,
                t,
                color=color,
                linewidth=width / 2.5,
                linestyle=MPL_DASH.get(dash, (0, (6, 2))),
                label=None if group in shown else label,
            )
            shown.add(group)
    lon_all = np.concatenate([np.asarray(c["hist_lon"], float) for c in cases])
    lat_all = np.concatenate([np.asarray(c["hist_lat"], float) for c in cases])
    x_ext = float(np.ptp(lon_all)) * COS_LAT_MID
    y_ext = float(np.ptp(lat_all))
    ax.set_box_aspect((max(x_ext, 1e-6), max(y_ext, 1e-6), TIME_ASPECT * max(x_ext, y_ext)))
    ax.set_xlabel("Longitude (deg E)", labelpad=8)
    ax.set_ylabel("Latitude (deg N)", labelpad=8)
    ax.set_zlabel("Time from anchor (min)", labelpad=6)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.zaxis.set_major_locator(MaxNLocator(5))
    ax.view_init(elev=22, azim=-62)
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    ax.set_title("Space-time view: history, truth and forecasts", fontsize=9)
    out = savefig(fig, out_png, dpi=150)
    plt.close(fig)
    return out
