"""CI-safe tests for aistraj.viz. Everything runs on the Agg backend and writes to tmp_path."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from aistraj.viz import style  # noqa: E402


def test_palette_covers_every_model_key():
    for key in style.MODEL_KEYS:
        assert key in style.MODEL_COLORS, key
        assert key in style.MODEL_LINESTYLES, key
        assert key in style.MODEL_LABELS, key


def test_okabe_ito_values_are_the_published_ones():
    assert style.OKABE_ITO["orange"] == "#E69F00"
    assert style.OKABE_ITO["sky"] == "#56B4E9"
    assert style.OKABE_ITO["green"] == "#009E73"
    assert style.OKABE_ITO["vermilion"] == "#D55E00"
    assert style.OKABE_ITO["purple"] == "#CC79A7"


def test_apply_style_sets_rcparams():
    style.apply_style()
    assert plt.rcParams["savefig.dpi"] == 150
    assert plt.rcParams["axes.spines.top"] is False
    assert plt.rcParams["pdf.fonttype"] == 42


def test_savefig_writes_small_png(tmp_path):
    style.apply_style()
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1], [0, 1])
    out = style.savefig(fig, tmp_path / "small.png")
    plt.close(fig)
    assert out.exists()
    assert out.stat().st_size < style.MAX_FIGURE_BYTES
