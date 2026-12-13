"""Visualisation helpers: plotting style, geodesic regions, maps, report figures, animation.

The package draws predictions that are passed in. It trains nothing and loads no
checkpoints. Inputs are plain arrays in the conventions of ``aistraj.data.windows``
(lat/lon in degrees, metres in the heading frame) and ``aistraj.models.baselines``.
"""

from aistraj.viz.style import apply_style, savefig

__all__ = ["apply_style", "savefig"]
