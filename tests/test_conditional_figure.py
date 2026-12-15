"""Smoke test for the conditional-coverage figure (VES-7) on synthetic data. No real data."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from aistraj.viz import figures, style  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _synthetic_table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []

    def add(method, level, horizon, group, kind, base):
        cov = base + rng.normal(0, 0.005)
        rows.append(
            {
                "method": method,
                "level": level,
                "horizon": horizon,
                "group": group,
                "group_kind": kind,
                "n_windows": 1000,
                "n_vessels": 50,
                "coverage": cov,
                "coverage_lo": cov - 0.02,
                "coverage_hi": cov + 0.02,
                "area_median_km2": 1.0,
            }
        )

    for level, base90 in ((0.5, 0.5), (0.9, 0.9)):
        for method in figures.CONDITIONAL_METHODS:
            for horizon in (10, 20, 30):
                for group, base in (("manoeuvring", 0.8), ("straight", 0.95)):
                    add(method, level, horizon, group, "manoeuvre", base if level == 0.9 else 0.4)
                add(method, level, horizon, "overall", "overall", base90)
            if method in ("M0_global", "M1_turn_tertiles"):
                for name in ("<1.1 deg", "1.1-5.5 deg", ">=5.5 deg"):
                    add(method, level, 30, name, "past_turn", 0.88 if level == 0.9 else 0.5)
    return pd.DataFrame(rows)


def test_plot_writes_a_small_png(tmp_path) -> None:
    style.apply_style()
    out = figures.plot_conditional_coverage(_synthetic_table(), tmp_path / "cc.png")
    assert out.exists()
    data = out.read_bytes()
    assert data[:8] == PNG_MAGIC
    assert len(data) < 1_000_000


def test_plot_rejects_a_table_without_the_needed_columns(tmp_path) -> None:
    with pytest.raises(ValueError, match="lacks columns"):
        figures.plot_conditional_coverage(pd.DataFrame({"method": []}), tmp_path / "x.png")


def test_plot_rejects_a_missing_method(tmp_path) -> None:
    df = _synthetic_table()
    df = df[df["method"] != "M6_difficulty_global"]
    with pytest.raises(ValueError, match="no M6_difficulty_global rows"):
        figures.plot_conditional_coverage(df, tmp_path / "x.png")
