"""Tests for the skill-vs-CV and error-by-density figures on tiny synthetic evaluation outputs.

The synthetic windows go through the real ``aistraj.eval.run.skill_rows`` so that the table has
the columns the figures read. Everything runs on the Agg backend and writes to ``tmp_path``.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from aistraj.eval.run import skill_rows, window_groups  # noqa: E402
from aistraj.viz import report, skill, style  # noqa: E402

N = 240
N_VESSELS = 24


@pytest.fixture(scope="module")
def synthetic_eval():
    rng = np.random.default_rng(0)
    mmsi = np.repeat(np.arange(N_VESSELS) + 219_000_000, N // N_VESSELS)
    cv = np.abs(rng.lognormal(np.log(300.0), 0.6, size=(N, 3)))
    per_window = {
        "cv": cv,
        "gru": cv * rng.uniform(0.6, 1.1, size=(N, 1)),
        "stay_still": cv * 3.0,
    }
    data = {
        "mmsi": mmsi,
        "Y": rng.normal(0.0, 1.0, size=(N, 30, 2)),
        "sog0": rng.uniform(0.0, 15.0, size=N),
        "ship_group": np.where(np.arange(N) % 2 == 0, "cargo", "fishing"),
        "density_bin": np.array(["low", "medium", "high"])[np.arange(N) % 3],
    }
    labels = window_groups(data)
    rows = skill_rows(per_window, "cv", labels, mmsi, n_boot=20, seed=0)
    table = pd.DataFrame(rows)
    table["segment"] = table["segment"].astype(str)
    return {"per_window": per_window, "data": data, "mmsi": mmsi, "table": table}


def test_median_skill_ci_brackets_the_median_and_is_seeded():
    rng = np.random.default_rng(1)
    vessels = np.repeat(np.arange(30), 20)
    values = rng.normal(0.2, 0.3, size=vessels.size)
    lo, hi = skill.median_skill_ci(values, vessels, n_boot=400, seed=3)
    assert lo < np.median(values) < hi
    assert (lo, hi) == skill.median_skill_ci(values, vessels, n_boot=400, seed=3)


def test_median_skill_ci_is_nan_without_windows():
    lo, hi = skill.median_skill_ci(np.array([]), np.array([]), n_boot=10)
    assert np.isnan(lo) and np.isnan(hi)


def test_skill_with_ci_fills_every_row(synthetic_eval):
    ev = synthetic_eval
    table = skill.skill_with_ci(
        ev["table"], ev["per_window"], window_groups(ev["data"]), ev["mmsi"], n_boot=30, seed=0
    )
    assert {"median_skill_lo", "median_skill_hi"} <= set(table.columns)
    done = table[table["n_windows"] > 0]
    assert np.isfinite(done["median_skill_lo"]).all()
    assert (done["median_skill_lo"] <= done["median_skill_hi"]).all()
    # The stay-still baseline is three times CV's error, so its skill is clearly negative.
    stay = done[(done["model"] == "stay_still") & (done["segment_kind"] == "all")]
    assert (stay["median_skill_hi"] < 0).all()


def test_load_skill_rejects_a_table_without_the_skill_columns(tmp_path):
    path = tmp_path / "skill.csv"
    pd.DataFrame({"model": ["gru"], "horizon": [10]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="rerun scripts/evaluate.py"):
        skill.load_skill(path)


def test_skill_vs_cv_hero_figure_is_small(tmp_path, synthetic_eval):
    style.apply_style()
    ev = synthetic_eval
    table = skill.skill_with_ci(
        ev["table"], ev["per_window"], window_groups(ev["data"]), ev["mmsi"], n_boot=20, seed=0
    )
    fig = skill.skill_vs_cv(table, ["gru", "stay_still"])
    out = style.savefig(fig, tmp_path / "skill_vs_cv.png")
    import matplotlib.pyplot as plt

    plt.close(fig)
    assert out.stat().st_size < style.MAX_FIGURE_BYTES


def test_skill_by_segment_has_one_panel_per_segment(tmp_path, synthetic_eval):
    style.apply_style()
    ev = synthetic_eval
    table = skill.skill_with_ci(
        ev["table"], ev["per_window"], window_groups(ev["data"]), ev["mmsi"], n_boot=20, seed=0
    )
    fig = skill.skill_vs_cv_by_segment(table, ["gru", "stay_still"])
    titles = [ax.get_title() for ax in fig.axes if ax.get_visible() and ax.get_title()]
    # density (3) + ship group (2) + manoeuvre (2) = 7 panels
    assert len(titles) == 7
    assert titles[0].startswith("density: low")
    assert any("ship group: cargo" in t for t in titles)
    out = style.savefig(fig, tmp_path / "skill_vs_cv_by_segment.png")
    import matplotlib.pyplot as plt

    plt.close(fig)
    assert out.stat().st_size < style.MAX_FIGURE_BYTES


def test_skill_figures_in_report_write_both_files(tmp_path, synthetic_eval):
    ev = synthetic_eval
    outputs = report.EvalOutputs(
        summary=pd.DataFrame(),
        coverage_curve=pd.DataFrame(),
        breakdowns={},
        bootstrap=None,
        errors=ev["per_window"],
        mmsi=ev["mmsi"],
        skill=ev["table"],
    )
    records: list[report.FigureRecord] = []
    report._skill_figures(outputs, ev["data"], tmp_path, records, 20, lambda m: None)
    files = sorted(r.file for r in records)
    assert files == ["skill_vs_cv.png", "skill_vs_cv_by_segment.png"]
    for name in files:
        assert (tmp_path / name).stat().st_size < style.MAX_FIGURE_BYTES


def test_skill_figures_are_skipped_without_skill_table(tmp_path, synthetic_eval):
    ev = synthetic_eval
    outputs = report.EvalOutputs(
        summary=pd.DataFrame(),
        coverage_curve=pd.DataFrame(),
        breakdowns={},
        bootstrap=None,
        errors=ev["per_window"],
        mmsi=ev["mmsi"],
        skill=None,
    )
    messages: list[str] = []
    records: list[report.FigureRecord] = []
    report._skill_figures(outputs, ev["data"], tmp_path, records, 20, messages.append)
    assert records == []
    assert any("skill.csv missing" in m for m in messages)
