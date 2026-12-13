"""Vendored coastline for the study area, drawn without any network access.

The asset ``assets/coastline_dk.npz`` is Natural Earth 1:50m coastline (version 4.1.0, public
domain, https://www.naturalearthdata.com/about/terms-of-use/), clipped to lon 9 to 14 and
lat 54.5 to 58.5 and simplified to 0.0003 degrees. It holds two arrays: ``lonlat`` (N, 2) with
all vertices, and ``offsets`` (M+1,) that splits ``lonlat`` into M lines. Loading uses
``allow_pickle=False``.

The file is vendored so figure builds and CI do not download anything. Cartopy would fetch
the same data on first use, and that breaks offline runs.
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

ASSET = Path(__file__).resolve().parent / "assets" / "coastline_dk.npz"
BBOX_LON_LAT = (9.0, 14.0, 54.5, 58.5)  # lon_min, lon_max, lat_min, lat_max

__all__ = ["BBOX_LON_LAT", "load_coastline", "plot_coastline"]


@functools.lru_cache(maxsize=1)
def _load_arrays() -> tuple[np.ndarray, np.ndarray]:
    with np.load(ASSET, allow_pickle=False) as npz:
        return npz["lonlat"], npz["offsets"]


def load_coastline() -> list[np.ndarray]:
    """Coastline lines inside the study box, as a list of (k, 2) arrays of (lon, lat)."""
    lonlat, offsets = _load_arrays()
    return [lonlat[a:b].copy() for a, b in zip(offsets[:-1], offsets[1:], strict=True)]


def plot_coastline(ax, color: str = "#6B6B6B", linewidth: float = 0.7, zorder: float = 1):
    """Draw the coastline on a matplotlib axes, with the aspect corrected for latitude.

    Axes are in degrees, so one degree of longitude is cos(lat) times as long as one degree of
    latitude. The aspect is set to 1 / cos(mean latitude) so that distances look right.
    Returns ``ax``.
    """
    for line in load_coastline():
        ax.plot(line[:, 0], line[:, 1], color=color, linewidth=linewidth, zorder=zorder)
    mean_lat = 0.5 * (BBOX_LON_LAT[2] + BBOX_LON_LAT[3])
    ax.set_aspect(1.0 / np.cos(np.radians(mean_lat)), adjustable="box")
    return ax
