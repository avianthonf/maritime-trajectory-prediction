"""Plot style: Okabe-Ito palette, fixed per-model colours and rcParams for report figures.

The palette is Okabe-Ito (Okabe and Ito, 2008), which stays distinguishable under the common
forms of colour-vision deficiency. Every model also has its own line style, so the mapping
still works in greyscale. Each model has its own colour: no two models share a colour. Yellow
is faint on white, so the one model drawn in it (Kalman) uses a thicker line.

``apply_style`` sets rcParams once per process. ``savefig`` writes a PNG and enforces the
repository size limit of 1 MB per committed figure.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler

OKABE_ITO: dict[str, str] = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
}
GREY = "#999999"  # not in Okabe-Ito; used for the stay-still baseline and the history
# Two more colours for the TCN and the GRU with a mixture head. Okabe-Ito has eight colours,
# all taken above, so these come from the Paul Tol colour-blind-safe set.
TEAL = "#44AA99"
WINE = "#882255"

# Model keys used across the reports, CSVs and the demo. Keep them in sync with
# ``aistraj.models.registry``.
MODEL_KEYS: tuple[str, ...] = (
    "observed",
    "truth",
    "stay_still",
    "cv",
    "ctrv",
    "kalman",
    "gru",
    "lstm",
    "transformer",
    "tcn",
    "gru_mdn",
    "ensemble",
)

MODEL_COLORS: dict[str, str] = {
    "observed": OKABE_ITO["black"],
    "truth": OKABE_ITO["black"],
    "stay_still": GREY,
    "cv": OKABE_ITO["sky"],
    "ctrv": OKABE_ITO["green"],
    "kalman": OKABE_ITO["yellow"],  # the only model in yellow; drawn thicker so it shows on white
    "gru": OKABE_ITO["orange"],
    "lstm": OKABE_ITO["blue"],
    "transformer": OKABE_ITO["purple"],
    "tcn": TEAL,
    "gru_mdn": WINE,
    "ensemble": OKABE_ITO["vermilion"],
}

MODEL_LINESTYLES: dict[str, object] = {
    "observed": "-",
    "truth": "-",
    "stay_still": ":",
    "cv": "--",
    "ctrv": "-.",
    "kalman": (0, (5, 1, 1, 1, 1, 1)),  # dash-dot-dot, so CTRV and Kalman differ
    "gru": "-",
    "lstm": (0, (3, 1, 1, 1)),
    "transformer": (0, (6, 2)),
    "tcn": (0, (2, 2)),
    "gru_mdn": (0, (8, 2, 2, 2)),
    "ensemble": "-",
}

MODEL_LINEWIDTHS: dict[str, float] = {k: 1.6 for k in MODEL_KEYS}
MODEL_LINEWIDTHS["ensemble"] = 2.6  # thicker, so the ensemble stays visible over the others
MODEL_LINEWIDTHS["kalman"] = 2.4  # yellow is faint on white, so the Kalman line is thicker

MODEL_LABELS: dict[str, str] = {
    "observed": "Observed history",
    "truth": "Truth",
    "stay_still": "Stay still",
    "cv": "Constant velocity",
    "ctrv": "CTRV",
    "kalman": "Kalman filter",
    "gru": "GRU seq2seq",
    "lstm": "LSTM seq2seq",
    "transformer": "Transformer",
    "tcn": "TCN",
    "gru_mdn": "GRU seq2seq, mixture head",
    "ensemble": "Ensemble",
}

SAVE_DPI = 150
MAX_FIGURE_BYTES = 1_000_000  # 1 MB, the limit for figures committed to git
_MIN_DPI = 50


def apply_style() -> None:
    """Set matplotlib rcParams for report figures (dpi 150, Okabe-Ito colour cycle)."""
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": SAVE_DPI,
            "savefig.bbox": "tight",
            "font.family": "sans-serif",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linewidth": 0.5,
            "lines.linewidth": 1.6,
            "axes.prop_cycle": cycler(color=list(OKABE_ITO.values())),
            "pdf.fonttype": 42,  # embed TrueType fonts, keeps PDF text searchable
            "ps.fonttype": 42,
        }
    )


def savefig(fig: mpl.figure.Figure, path: str | Path, dpi: int = SAVE_DPI) -> Path:
    """Save ``fig`` to ``path`` and check that the file is under 1 MB.

    If the file is too large, it is re-saved at a lower dpi with a warning. The function
    raises ``AssertionError`` if the file is still too large at the lowest dpi.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    size = out.stat().st_size
    while size >= MAX_FIGURE_BYTES and dpi > _MIN_DPI:
        new_dpi = max(_MIN_DPI, int(dpi * (0.9 * MAX_FIGURE_BYTES / size) ** 0.5))
        if new_dpi >= dpi:
            new_dpi = dpi - 10
        warnings.warn(
            f"{out.name} is {size} bytes at dpi {dpi}; re-saving at dpi {new_dpi}",
            stacklevel=2,
        )
        dpi = max(_MIN_DPI, new_dpi)
        fig.savefig(out, dpi=dpi)
        size = out.stat().st_size
    assert size < MAX_FIGURE_BYTES, f"{out} is {size} bytes, above the 1 MB limit"
    return out
