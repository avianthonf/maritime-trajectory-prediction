"""Geodesy and local-frame helpers for vessel positions.

Two distance models are provided on purpose:

* ``haversine_m`` (spherical, fast, vectorised) is used inside the pipeline.
* ``geodesic_m`` (WGS84 ellipsoid via geographiclib, exact, loops) is used only
  for evaluation, to check that the spherical model is accurate enough.

Local coordinates are an equirectangular tangent-plane approximation around a
reference point (lat0, lon0), scaled with the WGS84 radii of curvature at lat0.
The approximation is accurate to about a metre at 10 km and to 0.1 % at 30 km at
56 degrees latitude, which is the range a 30-minute vessel track covers.

Heading frame: x points along a course (compass degrees, 0 = north, clockwise)
and y points 90 degrees to port (left) of it.
"""

from __future__ import annotations

import numpy as np
from geographiclib.geodesic import Geodesic

R_EARTH = 6371008.8  # mean Earth radius in metres (spherical model)

_WGS84_A = 6378137.0  # semi-major axis, metres
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)  # first eccentricity squared


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres on a sphere of radius ``R_EARTH``."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = phi2 - phi1
    dlam = np.radians(np.asarray(lon2, dtype=np.float64) - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * R_EARTH * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def geodesic_m(lat1, lon1, lat2, lon2):
    """Ellipsoidal (WGS84) geodesic distance in metres, via geographiclib.

    Slow (one Python call per pair). Use it for evaluation, not in tight loops.
    """
    lat1, lon1, lat2, lon2 = np.broadcast_arrays(
        np.asarray(lat1, dtype=np.float64),
        np.asarray(lon1, dtype=np.float64),
        np.asarray(lat2, dtype=np.float64),
        np.asarray(lon2, dtype=np.float64),
    )
    out = np.empty(lat1.shape, dtype=np.float64)
    flat = out.reshape(-1)
    for i, (a1, o1, a2, o2) in enumerate(
        zip(lat1.reshape(-1), lon1.reshape(-1), lat2.reshape(-1), lon2.reshape(-1), strict=True)
    ):
        flat[i] = Geodesic.WGS84.Inverse(a1, o1, a2, o2)["s12"]
    return out


def _radii(lat0):
    """Meridional (M) and prime-vertical (N) radii of curvature at latitude lat0 (deg)."""
    s2 = np.sin(np.radians(lat0)) ** 2
    denom = 1.0 - _WGS84_E2 * s2
    m_radius = _WGS84_A * (1.0 - _WGS84_E2) / denom**1.5
    n_radius = _WGS84_A / np.sqrt(denom)
    return m_radius, n_radius


def _wrap_lon(lon):
    """Wrap longitudes in degrees to [-180, 180)."""
    return (np.asarray(lon, dtype=np.float64) + 180.0) % 360.0 - 180.0


def latlon_to_local(lat, lon, lat0, lon0):
    """Project lat/lon (degrees) to local (east_m, north_m) around (lat0, lon0).

    Equirectangular tangent approximation: east = N(lat0) cos(lat0) dlon,
    north = M(lat0) dlat, with dlon wrapped to [-180, 180) degrees.
    Arrays broadcast against each other.
    """
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    lat0 = np.asarray(lat0, dtype=np.float64)
    lon0 = np.asarray(lon0, dtype=np.float64)
    m_radius, n_radius = _radii(lat0)
    dlat = np.radians(lat - lat0)
    dlon = np.radians(_wrap_lon(lon - lon0))
    east = n_radius * np.cos(np.radians(lat0)) * dlon
    north = m_radius * dlat
    return east, north


def local_to_latlon(east, north, lat0, lon0):
    """Exact inverse of ``latlon_to_local``: local metres back to (lat, lon) degrees."""
    east = np.asarray(east, dtype=np.float64)
    north = np.asarray(north, dtype=np.float64)
    lat0 = np.asarray(lat0, dtype=np.float64)
    lon0 = np.asarray(lon0, dtype=np.float64)
    m_radius, n_radius = _radii(lat0)
    lat = lat0 + np.degrees(north / m_radius)
    lon = _wrap_lon(lon0 + np.degrees(east / (n_radius * np.cos(np.radians(lat0)))))
    return lat, lon


def rotate(east, north, angle_deg):
    """Rotate vectors clockwise (compass sense) by ``angle_deg``.

    A north vector rotated by 90 degrees becomes an east vector.
    """
    a = np.radians(angle_deg)
    east = np.asarray(east, dtype=np.float64)
    north = np.asarray(north, dtype=np.float64)
    return east * np.cos(a) + north * np.sin(a), north * np.cos(a) - east * np.sin(a)


def cog_to_unit(cog_deg):
    """Unit vector (east, north) for a compass course in degrees."""
    rad = np.radians(np.asarray(cog_deg, dtype=np.float64))
    return np.sin(rad), np.cos(rad)


def to_heading_frame(east, north, cog0_deg):
    """Rotate local (east, north) into the heading frame of course ``cog0_deg``.

    Returns (x_along, y_left): x is along the course, y is 90 degrees to port.
    """
    e_rot, n_rot = rotate(east, north, -np.asarray(cog0_deg, dtype=np.float64))
    return n_rot, -e_rot


def from_heading_frame(x, y, cog0_deg):
    """Inverse of ``to_heading_frame``: heading-frame (x, y) back to (east, north)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return rotate(-y, x, np.asarray(cog0_deg, dtype=np.float64))
