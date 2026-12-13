"""Animated GIF of one vessel's voyage, with a forecast at each anchor.

``animate_cases`` takes one case per anchor, in time order. Each frame shows the history up to
that anchor, the true future, and each model's forecast with its 90 % regions at +10, +20 and
+30 min, in the same format as ``aistraj.viz.maps``. The axes are fixed to the extent of all
frames, so the view does not jump between frames.

GIF files are kept small: the figure is 6 by 5 inches at 80 dpi, and the frame count is capped
by ``max_frames``. If the file is still over 3 MB, the dpi is lowered and the file is written
again with a warning. Raises ``AssertionError`` if it stays too large.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from aistraj.viz import coastline
from aistraj.viz.geometry import prediction_regions
from aistraj.viz.style import MODEL_COLORS, MODEL_LABELS, MODEL_LINESTYLES, MODEL_LINEWIDTHS

MAX_GIF_BYTES = 3_000_000
FIG_SIZE_IN = (6.0, 5.0)
GIF_DPI = 80
_MIN_DPI = 50

__all__ = ["animate_cases"]


def _subsample(n: int, max_frames: int) -> np.ndarray:
    if n <= max_frames:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_frames).round().astype(int))


def _extent(cases: Sequence[Mapping]) -> tuple[float, float, float, float]:
    lons: list[np.ndarray] = []
    lats: list[np.ndarray] = []
    for case in cases:
        lons += [np.asarray(case["hist_lon"]), np.asarray(case["truth_lon"])]
        lats += [np.asarray(case["hist_lat"]), np.asarray(case["truth_lat"])]
        for pred in case["predictions"].values():
            lons.append(np.asarray(pred["lon"]))
            lats.append(np.asarray(pred["lat"]))
    lon = np.concatenate(lons)
    lat = np.concatenate(lats)
    return float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())


def _draw_frame(ax, case: Mapping, models: Sequence[str], artists: list) -> None:
    """Draw one case on ``ax``, recording every artist in ``artists`` so it can be removed."""
    artists.append(
        ax.plot(
            case["hist_lon"],
            case["hist_lat"],
            color=MODEL_COLORS["stay_still"],
            linewidth=3,
            label="History",
        )[0]
    )
    artists.append(
        ax.plot(
            case["truth_lon"],
            case["truth_lat"],
            color=MODEL_COLORS["truth"],
            linewidth=2.2,
            label="Truth",
        )[0]
    )
    for key in models:
        pred = case["predictions"].get(key)
        if pred is None:
            continue
        color = MODEL_COLORS[key]
        artists.append(
            ax.plot(
                pred["lon"],
                pred["lat"],
                color=color,
                linestyle=MODEL_LINESTYLES[key],
                linewidth=MODEL_LINEWIDTHS[key],
                label=MODEL_LABELS[key],
            )[0]
        )
        regions = prediction_regions(
            pred["lat"],
            pred["lon"],
            pred.get("cov"),
            {0.9: pred["thresholds"][0.9]},
            float(case["cog0"]),
            steps=(9, 19, 29),
            n=48,
        )[0.9]
        for poly in regions.values():
            if poly is None:
                continue
            artists.append(ax.fill(poly[:, 1], poly[:, 0], color=color, alpha=0.15, linewidth=0)[0])
            artists.append(
                ax.plot(poly[:, 1], poly[:, 0], color=color, linewidth=0.6, alpha=0.8)[0]
            )


def _build(cases, models, frame_idx, fps: int):
    fig, ax = plt.subplots(figsize=FIG_SIZE_IN)
    coastline.plot_coastline(ax)
    lon_min, lon_max, lat_min, lat_max = _extent(cases)
    pad_lon = 0.1 * max(lon_max - lon_min, 1e-3)
    pad_lat = 0.1 * max(lat_max - lat_min, 1e-3)
    ax.set_xlim(lon_min - pad_lon, lon_max + pad_lon)
    ax.set_ylim(lat_min - pad_lat, lat_max + pad_lat)
    ax.set_xlabel("Longitude (deg E)")
    ax.set_ylabel("Latitude (deg N)")
    title = ax.set_title("")
    artists: list = []
    legend: list = []

    def update(k: int):
        for a in artists:
            a.remove()
        artists.clear()
        if legend:
            legend.pop().remove()
        case = cases[frame_idx[k]]
        _draw_frame(ax, case, models, artists)
        legend.append(ax.legend(frameon=False, fontsize=7, loc="upper left"))
        title.set_text(f"{case.get('name', 'vessel')}: anchor {k + 1}/{len(frame_idx)}")
        return artists

    anim = FuncAnimation(fig, update, frames=len(frame_idx), interval=1000 // fps, blit=False)
    return fig, anim


def animate_cases(
    cases_over_time: Sequence[Mapping],
    out_gif: str | Path,
    fps: int = 4,
    max_frames: int = 60,
    models: Sequence[str] | None = None,
) -> Path:
    """Write a GIF with one frame per case in ``cases_over_time``.

    ``models`` selects the forecasts to draw. By default all models in the first case are drawn.
    Frames are subsampled evenly when there are more than ``max_frames``. Returns the path.
    """
    if not cases_over_time:
        raise ValueError("need at least one case")
    if fps < 1 or max_frames < 1:
        raise ValueError("fps and max_frames must be positive")
    if models is None:
        models = list(cases_over_time[0]["predictions"].keys())
    frame_idx = _subsample(len(cases_over_time), max_frames)
    out = Path(out_gif)
    out.parent.mkdir(parents=True, exist_ok=True)

    dpi = GIF_DPI
    fig, anim = _build(cases_over_time, models, frame_idx, fps)
    try:
        anim.save(out, writer=PillowWriter(fps=fps), dpi=dpi)
        size = out.stat().st_size
        while size >= MAX_GIF_BYTES and dpi > _MIN_DPI:
            dpi = max(_MIN_DPI, int(dpi * 0.8))
            warnings.warn(f"{out.name} is {size} bytes; re-writing at dpi {dpi}", stacklevel=2)
            anim.save(out, writer=PillowWriter(fps=fps), dpi=dpi)
            size = out.stat().st_size
    finally:
        plt.close(fig)
    assert size < MAX_GIF_BYTES, f"{out} is {size} bytes, above the 3 MB limit"
    return out
