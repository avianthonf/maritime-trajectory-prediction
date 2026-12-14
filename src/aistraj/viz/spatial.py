"""Spatial error and skill maps: the median per window, binned on a lat/lon grid over the coastline.

Each window is placed at its anchor (the last observed position), because the forecast is made
from there. A cell of ``GRID_DEG`` degrees (about 3 km by 5.5 km in the study area) is drawn only
if it holds at least ``MIN_COUNT`` windows, so a median is never shown for a handful of
vessels. Cells are coloured by the median of the window values in them.

Two colour scales, both colour-blind safe. The error map is sequential (viridis). The skill map
is diverging, from Okabe-Ito vermilion (worse than constant velocity) through white (no
difference) to Okabe-Ito blue (better), centred on zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

from aistraj.viz import coastline
from aistraj.viz.style import OKABE_ITO

GRID_DEG = 0.05
MIN_COUNT = 50
STUDY_BOX = (10.3, 13.0, 55.0, 58.0)  # lon_min, lon_max, lat_min, lat_max (the data's box)
SKILL_CMAP = LinearSegmentedColormap.from_list(
    "okabe_ito_diverging", [OKABE_ITO["vermilion"], "#FFFFFF", OKABE_ITO["blue"]]
)

__all__ = ["GridSummary", "grid_summary", "error_map", "skill_map"]


@dataclass(frozen=True)
class GridSummary:
    """Per-cell median and count. ``value`` is NaN where the cell has fewer than ``min_count``."""

    lon_edges: np.ndarray  # (nx + 1,)
    lat_edges: np.ndarray  # (ny + 1,)
    value: np.ndarray  # (ny, nx)
    count: np.ndarray  # (ny, nx), windows in each cell, before the minimum-count rule


def grid_summary(
    lat,
    lon,
    values,
    bbox: tuple[float, float, float, float] = STUDY_BOX,
    cell_deg: float = GRID_DEG,
    min_count: int = MIN_COUNT,
) -> GridSummary:
    """Median of ``values`` in each grid cell over ``bbox`` (lon_min, lon_max, lat_min, lat_max).

    Windows outside the box or with a non-finite position or value are left out. The
    returned ``value`` is NaN in cells with fewer than ``min_count`` windows.
    """
    lon_min, lon_max, lat_min, lat_max = bbox
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    nx = int(np.ceil((lon_max - lon_min) / cell_deg))
    ny = int(np.ceil((lat_max - lat_min) / cell_deg))
    lon_edges = lon_min + cell_deg * np.arange(nx + 1)
    lat_edges = lat_min + cell_deg * np.arange(ny + 1)
    ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(vals)
    ok &= (lon >= lon_min) & (lon < lon_min + nx * cell_deg)
    ok &= (lat >= lat_min) & (lat < lat_min + ny * cell_deg)
    ix = np.floor((lon[ok] - lon_min) / cell_deg).astype(np.int64)
    iy = np.floor((lat[ok] - lat_min) / cell_deg).astype(np.int64)
    frame = pd.DataFrame({"iy": iy, "ix": ix, "v": vals[ok]})
    grouped = frame.groupby(["iy", "ix"])["v"]
    med = grouped.median()
    cnt = grouped.size()
    value = np.full((ny, nx), np.nan)
    count = np.zeros((ny, nx), dtype=np.int64)
    if len(cnt):
        idx = (med.index.get_level_values(0).to_numpy(), med.index.get_level_values(1).to_numpy())
        count[idx] = cnt.to_numpy()
        keep = cnt.to_numpy() >= min_count
        value[idx[0][keep], idx[1][keep]] = med.to_numpy()[keep]
    return GridSummary(lon_edges=lon_edges, lat_edges=lat_edges, value=value, count=count)


def _draw_base(ax, bbox) -> None:
    coastline.plot_coastline(ax)
    lon_min, lon_max, lat_min, lat_max = bbox
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_xlabel("Longitude (deg E)")
    ax.set_ylabel("Latitude (deg N)")


def error_map(
    lat,
    lon,
    err_m,
    horizon_min: int = 30,
    model_label: str = "best model",
    bbox: tuple[float, float, float, float] = STUDY_BOX,
    cell_deg: float = GRID_DEG,
    min_count: int = MIN_COUNT,
) -> mpl.figure.Figure:
    """Median displacement error (m) at ``horizon_min``, per grid cell, over the coastline."""
    grid = grid_summary(lat, lon, err_m, bbox, cell_deg, min_count)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    finite = grid.value[np.isfinite(grid.value)]
    vmax = float(np.percentile(finite, 95)) if finite.size else 1.0
    mesh = ax.pcolormesh(
        grid.lon_edges,
        grid.lat_edges,
        np.ma.masked_invalid(grid.value),
        cmap="viridis",
        norm=Normalize(vmin=0.0, vmax=vmax),
        shading="flat",
        zorder=2,
    )
    _draw_base(ax, bbox)
    cb = fig.colorbar(mesh, ax=ax, shrink=0.85, extend="max")
    cb.set_label(f"Median error at +{horizon_min} min (m)")
    ax.set_title(
        f"Median +{horizon_min} min error, {model_label}\n"
        f"cells of {cell_deg:g} deg with at least {min_count} windows",
        loc="left",
        fontsize=9,
    )
    fig.tight_layout()
    return fig


def skill_map(
    lat,
    lon,
    skill,
    horizon_min: int = 30,
    model_label: str = "best model",
    bbox: tuple[float, float, float, float] = STUDY_BOX,
    cell_deg: float = GRID_DEG,
    min_count: int = MIN_COUNT,
) -> mpl.figure.Figure:
    """Median per-window skill against constant velocity at ``horizon_min``, per grid cell.

    ``skill`` is 1 - err_model / err_cv per window (positive = better than CV). The colour
    scale is symmetric about zero, so white is no difference.
    """
    grid = grid_summary(lat, lon, skill, bbox, cell_deg, min_count)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    finite = grid.value[np.isfinite(grid.value)]
    lim = float(np.max(np.abs(np.percentile(finite, [2, 98])))) if finite.size else 1.0
    lim = max(lim, 1e-3)
    mesh = ax.pcolormesh(
        grid.lon_edges,
        grid.lat_edges,
        np.ma.masked_invalid(grid.value),
        cmap=SKILL_CMAP,
        norm=TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim),
        shading="flat",
        zorder=2,
    )
    _draw_base(ax, bbox)
    cb = fig.colorbar(mesh, ax=ax, shrink=0.85, extend="both")
    cb.set_label("Median skill vs constant velocity (fraction)")
    ax.set_title(
        f"Median +{horizon_min} min skill vs CV, {model_label}\n"
        f"blue: better than CV, red: worse; cells with at least {min_count} windows",
        loc="left",
        fontsize=9,
    )
    fig.tight_layout()
    return fig
