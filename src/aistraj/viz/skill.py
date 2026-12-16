"""Skill against constant velocity: the median of ``1 - err_model / err_ref`` with 95 % intervals.

``skill.csv`` (ADR 0031) gives, per model, horizon and segment, the median skill and the share
of windows where the model beats the reference, with intervals on the share and on the
difference of medians. It has no interval on the median skill itself. This module adds one: a
vessel-cluster bootstrap of the median, which resamples vessels with replacement (ADR 0013), the
same unit as the other intervals. It needs the per-window errors, so it runs only when
``per_window_errors.npz`` and the test set are present.

Windows whose reference error is below 1 m are dropped, as in ``aistraj.eval.run.skill_rows``.
The point estimate is the value read from ``skill.csv``. The bootstrap uses the lower median of
each resample (the weighted median is one cumulative sum), which differs from ``np.median`` only
for an even number of windows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aistraj.eval.run import SKILL_MIN_REF_M
from aistraj.viz.style import MODEL_COLORS, MODEL_LABELS, MODEL_LINESTYLES

HORIZON_INDEX: dict[int, int] = {10: 0, 20: 1, 30: 2}  # columns of per_window_errors
SKILL_COLUMNS = (
    "model",
    "reference",
    "horizon",
    "segment_kind",
    "segment",
    "n_windows",
    "median_skill",
)
SEGMENT_ORDER: tuple[str, ...] = ("density_bin", "ship_group", "manoeuvre")
SEGMENT_TITLES: dict[str, str] = {
    "density_bin": "density",
    "ship_group": "ship group",
    "manoeuvre": "manoeuvre",
}
DENSITY_ORDER: tuple[str, ...] = ("low", "medium", "high")

__all__ = [
    "SEGMENT_ORDER",
    "median_skill_ci",
    "load_skill",
    "skill_with_ci",
    "skill_vs_cv",
    "skill_vs_cv_by_segment",
]


def load_skill(path) -> pd.DataFrame:
    """Read ``skill.csv`` and check that the columns the figures use are present."""
    df = pd.read_csv(path)
    missing = [c for c in SKILL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} has no column(s) {missing}: rerun scripts/evaluate.py")
    df["segment"] = df["segment"].astype(str)
    return df


def median_skill_ci(
    skill: np.ndarray,
    mmsi: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Vessel-cluster percentile interval of the median of ``skill``.

    Each resample draws as many vessels as there are, with replacement; every window of a drawn
    vessel counts once per draw. Returns (lo, hi), or (nan, nan) if there are no windows.
    """
    skill = np.asarray(skill, dtype=np.float64)
    if skill.size == 0:
        return float("nan"), float("nan")
    _, inverse = np.unique(np.asarray(mmsi), return_inverse=True)
    n_vessels = int(inverse.max()) + 1
    order = np.argsort(skill, kind="stable")
    s_sorted = skill[order]
    v_sorted = inverse[order]
    rng = np.random.default_rng(seed)
    probs = np.full(n_vessels, 1.0 / n_vessels)
    meds = np.empty(n_boot)
    for b in range(n_boot):
        counts = rng.multinomial(n_vessels, probs)
        cum = np.cumsum(counts[v_sorted])
        k = int(np.searchsorted(cum, 0.5 * cum[-1]))
        meds[b] = s_sorted[min(k, s_sorted.size - 1)]
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(meds, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def skill_with_ci(
    skill_df: pd.DataFrame,
    per_window: Mapping[str, np.ndarray],
    labels_by_kind: Mapping[str, np.ndarray],
    mmsi: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """Add ``median_skill_lo`` and ``median_skill_hi`` to each row of ``skill_df``.

    ``per_window[model]`` is the (N, 3) error array of ``per_window_errors.npz`` and
    ``labels_by_kind`` maps a segment kind to the per-window label, as
    ``aistraj.eval.run.window_groups`` builds it. Rows whose model or segment cannot be found
    keep NaN intervals. The reference is taken from the ``reference`` column of each row.
    """
    out = skill_df.copy()
    out["median_skill_lo"] = np.nan
    out["median_skill_hi"] = np.nan
    mmsi = np.asarray(mmsi)
    for ref_name in out["reference"].unique():
        if ref_name not in per_window:
            continue
        ref = np.asarray(per_window[ref_name], dtype=np.float64)
        for idx, row in out[out["reference"] == ref_name].iterrows():
            model = str(row["model"])
            if model not in per_window or int(row["n_windows"]) == 0:
                continue
            j = HORIZON_INDEX[int(row["horizon"])]
            mask = _segment_mask(row, labels_by_kind, mmsi)
            if mask is None:
                continue
            keep = mask & (ref[:, j] >= SKILL_MIN_REF_M)
            err = np.asarray(per_window[model], dtype=np.float64)[keep, j]
            skill = 1.0 - err / ref[keep, j]
            lo, hi = median_skill_ci(skill, mmsi[keep], n_boot=n_boot, seed=seed)
            out.loc[idx, "median_skill_lo"] = lo
            out.loc[idx, "median_skill_hi"] = hi
    return out


def _segment_mask(row: pd.Series, labels_by_kind: Mapping[str, np.ndarray], mmsi: np.ndarray):
    kind = str(row["segment_kind"])
    if kind == "all":
        return np.ones(len(mmsi), dtype=bool)
    if kind not in labels_by_kind:
        return None
    labels = labels_by_kind[kind]
    return np.asarray([lab is not None and str(lab) == str(row["segment"]) for lab in labels])


# -- figures --------------------------------------------------------------------------------


def _models(df: pd.DataFrame, models: Sequence[str] | None) -> list[str]:
    present = list(dict.fromkeys(df["model"].astype(str)))
    if models is None:
        return present
    return [m for m in models if m in present]


SKILL_LINTHRESH_PCT = 2.0  # symlog: linear within +-2 %, logarithmic beyond (stay still is -2560 %)


def _pct(df: pd.DataFrame, col: str) -> np.ndarray:
    """A fraction column as percent."""
    return 100.0 * df[col].to_numpy(dtype=np.float64)


def _errorbars(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Asymmetric bar lengths about ``y``; a missing bound draws no bar."""
    down = np.nan_to_num(y - lo)
    up = np.nan_to_num(hi - y)
    return np.vstack([np.clip(down, 0.0, None), np.clip(up, 0.0, None)])


def _draw_series(
    ax,
    sub: pd.DataFrame,
    key: str,
    value: str,
    lo: str,
    hi: str,
    x_offset: float = 0.0,
    label: bool = True,
):
    """One model against horizon: the value (%) with 95 % bars from the lo and hi columns."""
    sub = sub.sort_values("horizon")
    x = sub["horizon"].to_numpy(dtype=np.float64) + x_offset
    y = _pct(sub, value)
    ax.errorbar(
        x,
        y,
        yerr=_errorbars(y, _pct(sub, lo), _pct(sub, hi)),
        color=MODEL_COLORS.get(key, "#444444"),
        linestyle=MODEL_LINESTYLES.get(key, "-"),
        marker="o",
        markersize=4,
        capsize=3,
        linewidth=1.6,
        label=MODEL_LABELS.get(key, key) if label else None,
    )


def _offsets(n: int, spread: float = 1.6) -> list[float]:
    """Horizontal offsets that spread ``n`` series around each horizon without overlap."""
    if n <= 1:
        return [0.0] * n
    return [(i - (n - 1) / 2.0) * spread / (n - 1) for i in range(n)]


def skill_vs_cv(df: pd.DataFrame, models: Sequence[str] | None = None) -> mpl.figure.Figure:
    """Hero figure: skill against constant velocity per horizon, with 95 % bars.

    Left: the median per-window skill (%), on a symlog axis, because stay still is far below
    zero (about -2560 % at +10 min) while the learned models sit within a few percent of CV.
    Right: the share of windows where the model's error is smaller than CV's, with the
    vessel-cluster interval from skill.csv; 50 % is no better than CV at the median window.
    ``df`` is ``skill.csv`` for the whole test set (``segment_kind == "all"``), with
    ``median_skill_lo`` and ``median_skill_hi`` from ``skill_with_ci``.
    """
    sub_all = df[df["segment_kind"] == "all"]
    keys = _models(sub_all, models)
    # Narrow enough that the figure is printed at about 0.6 of its pixel width, so the tick and
    # legend text stays readable on screen at 100 % zoom (VES-8 review, report page 14).
    fig, (ax_med, ax_share) = plt.subplots(1, 2, figsize=(7.0, 3.5))
    offsets = _offsets(len(keys))
    for key, off in zip(keys, offsets, strict=True):
        sub = sub_all[sub_all["model"] == key]
        _draw_series(ax_med, sub, key, "median_skill", "median_skill_lo", "median_skill_hi", off)
        _draw_series(ax_share, sub, key, "share_better", "share_better_lo", "share_better_hi", off)
    ax_med.set_yscale("symlog", linthresh=SKILL_LINTHRESH_PCT)
    ax_med.axhline(0.0, color="#333333", linewidth=1.0)
    ax_med.set_ylabel("Median skill vs constant velocity (%)")
    ax_med.set_title("Median skill per window (0 = CV)", loc="left", fontsize=9)
    ax_share.axhline(50.0, color="#333333", linewidth=0.8, linestyle=":")
    ax_share.set_ylim(0.0, 100.0)
    ax_share.set_ylabel("Windows where the model beats CV (%)")
    ax_share.set_title("Share of windows better than CV", loc="left", fontsize=9)
    for ax in (ax_med, ax_share):
        ax.set_xlim(8.0, 32.0)
        ax.set_xticks([10, 20, 30])
        ax.set_xlabel("Forecast horizon (min)", fontsize=9)
        ax.tick_params(labelsize=9)
    ax_med.yaxis.label.set_size(9)
    ax_share.yaxis.label.set_size(9)
    handles, labels = ax_med.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(len(labels), 4),
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    return fig


def skill_vs_cv_by_segment(
    df: pd.DataFrame, models: Sequence[str] | None = None
) -> mpl.figure.Figure:
    """Small multiples: median skill against CV per horizon, one panel per segment.

    Segments are the density bins, the ship groups and the manoeuvre labels that are in ``df``,
    in that order. Each panel's title gives the number of windows at +30 min. All panels share
    one symlog scale, so they can be compared; see ``skill_vs_cv`` for why it is symlog.
    """
    segs = []
    for kind in SEGMENT_ORDER:
        part = df[df["segment_kind"] == kind]
        names = list(dict.fromkeys(part["segment"]))
        names = [d for d in DENSITY_ORDER if d in names] if kind == "density_bin" else sorted(names)
        segs += [(kind, name) for name in names]
    if not segs:
        raise ValueError("skill table has no segment rows to draw")
    keys = _models(df, models)
    ncols = 4
    nrows = int(np.ceil(len(segs) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.0 * ncols, 2.6 * nrows), sharey=True, squeeze=False
    )
    for ax in axes.ravel():
        ax.set_visible(False)
    for ax, (kind, name) in zip(axes.ravel(), segs, strict=False):
        ax.set_visible(True)
        part = df[(df["segment_kind"] == kind) & (df["segment"] == name)]
        n30 = part.loc[part["horizon"] == 30, "n_windows"]
        n_txt = f"n={int(n30.iloc[0]):,}" if not n30.empty else "n=0"
        for key in keys:
            sub = part[part["model"] == key]
            if sub.empty or sub["median_skill"].isna().all():
                continue
            _draw_series(
                ax, sub, key, "median_skill", "median_skill_lo", "median_skill_hi", label=False
            )
        ax.axhline(0.0, color="#333333", linewidth=0.8)
        ax.set_xticks([10, 20, 30])
        ax.set_xlim(8.0, 32.0)
        ax.set_title(f"{SEGMENT_TITLES[kind]}: {name} ({n_txt})", fontsize=8.5)
        ax.set_xlabel("horizon (min)")
    axes[0, 0].set_yscale("symlog", linthresh=SKILL_LINTHRESH_PCT)
    for row in axes:
        if row[0].get_visible():
            row[0].set_ylabel("Median skill vs CV (%)")
    handles = []
    for key in keys:
        color = MODEL_COLORS.get(key, "#444444")
        ls = MODEL_LINESTYLES.get(key, "-")
        handles.append(
            plt.Line2D(
                [0], [0], color=color, linestyle=ls, marker="o", label=MODEL_LABELS.get(key, key)
            )
        )
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 5), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig
