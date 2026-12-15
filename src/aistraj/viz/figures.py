"""Report figures (matplotlib). Each function returns a ``matplotlib.figure.Figure``.

Call ``apply_style()`` once before building figures, and pass the figure to ``savefig`` to
write it. Figures do not save anything themselves, so tests and reports can use the same
functions. Colours and line styles come from ``aistraj.viz.style`` so each model keeps the same
look in every figure.

Input formats:

* ``df_summary``: the table from ``aistraj.eval.metrics.summarize`` (or several of them
  concatenated). Needs ``model``, ``horizon`` (``"10"``, ``"20"``, ``"30"``, ...) and
  ``mean_err_m``. The CI bands need two extra columns, named by ``ci``.
* ``df_cov``: one row per (model, nominal level) with ``model``, ``nominal`` and
  ``empirical`` (both in 0 to 1).
* ``df_breakdown``: the output of ``aistraj.eval.metrics.breakdown``, optionally with a
  ``model`` column added by the caller.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from aistraj.viz import coastline
from aistraj.viz.geometry import prediction_regions
from aistraj.viz.style import (
    MODEL_COLORS,
    MODEL_LABELS,
    MODEL_LINESTYLES,
    MODEL_LINEWIDTHS,
    OKABE_ITO,
    savefig,
)

HORIZONS_MIN: tuple[int, ...] = (10, 20, 30)

# Conditional-coverage methods (VES-7): colour and label for each method in the CSV.
CONDITIONAL_METHODS: dict[str, tuple[str, str]] = {
    "M0_global": ("M0 global", "#000000"),
    "M1_turn_tertiles": ("M1 past-turn bins", OKABE_ITO["orange"]),
    "M5M1_mdn_turn_tertiles": ("M5M1 mixture + past-turn bins", OKABE_ITO["blue"]),
    "M6_difficulty_global": ("M6 learned difficulty", OKABE_ITO["green"]),
}

__all__ = [
    "CONDITIONAL_METHODS",
    "attention_heatmap",
    "attention_map",
    "case_panel",
    "coverage_heatmap",
    "coverage_vs_nominal",
    "error_by_density",
    "error_by_group",
    "error_cdf",
    "error_vs_horizon",
    "plot_conditional_coverage",
    "training_curves",
    "val_ade_curves",
]


def _label(key: str) -> str:
    return MODEL_LABELS.get(key, key)


def _style_line(key: str) -> dict:
    return {
        "color": MODEL_COLORS.get(key, "#444444"),
        "linestyle": MODEL_LINESTYLES.get(key, "-"),
        "linewidth": MODEL_LINEWIDTHS.get(key, 1.6),
    }


def _horizon_value(sub: pd.DataFrame, horizon: int, col: str) -> float:
    hit = sub.loc[sub["horizon"].astype(str) == str(horizon), col]
    if hit.empty:
        raise ValueError(f"no row for horizon {horizon} in column {col!r}")
    return float(hit.iloc[0])


def error_vs_horizon(
    df_summary: pd.DataFrame,
    models: Sequence[str],
    ci: tuple[str, str] | None = None,
) -> mpl.figure.Figure:
    """Mean displacement error (m) against horizon (+10, +20, +30 min), one line per model.

    ``ci`` is an optional pair of column names (lower, upper) in metres. If given, the band
    between them is shaded.
    """
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for key in models:
        sub = df_summary[df_summary["model"] == key]
        y = [_horizon_value(sub, h, "mean_err_m") for h in HORIZONS_MIN]
        style = _style_line(key)
        ax.plot(HORIZONS_MIN, y, marker="o", markersize=4, label=_label(key), **style)
        if ci is not None:
            lo = [_horizon_value(sub, h, ci[0]) for h in HORIZONS_MIN]
            hi = [_horizon_value(sub, h, ci[1]) for h in HORIZONS_MIN]
            ax.fill_between(HORIZONS_MIN, lo, hi, color=style["color"], alpha=0.15, linewidth=0)
    ax.set_xlabel("Forecast horizon (min)")
    ax.set_ylabel("Mean displacement error (m)")
    ax.set_xticks(HORIZONS_MIN)
    ax.set_xlim(8, 32)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def coverage_vs_nominal(df_cov: pd.DataFrame) -> mpl.figure.Figure:
    """Reliability plot: empirical coverage against nominal level, with the diagonal.

    Points on the diagonal mean the regions are calibrated. Points above it mean the regions
    are too wide.
    """
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.plot([0, 1], [0, 1], color="#444444", linestyle="--", linewidth=1.0, label="ideal")
    for key, sub in df_cov.groupby("model", sort=False):
        sub = sub.sort_values("nominal")
        ax.plot(
            sub["nominal"],
            sub["empirical"],
            marker="o",
            markersize=4,
            label=_label(str(key)),
            **_style_line(str(key)),
        )
    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Empirical coverage on test windows")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return fig


def error_cdf(errors_by_model: Mapping[str, np.ndarray], step: int) -> mpl.figure.Figure:
    """Empirical CDF of the displacement error at one horizon.

    ``errors_by_model`` maps each model key to an error array of shape (N, T), or (N,) for a
    single horizon. ``step`` is the horizon in minutes (10, 20 or 30); it picks column
    ``step - 1`` of a 2-D array.
    """
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for key, err in errors_by_model.items():
        e = np.asarray(err, dtype=np.float64)
        e = e[:, step - 1] if e.ndim == 2 else e
        x = np.sort(e[np.isfinite(e)])
        y = np.arange(1, len(x) + 1) / len(x)
        ax.plot(x, y, label=_label(key), **_style_line(key))
    ax.set_xlabel(f"Displacement error at +{step} min (m)")
    ax.set_ylabel("Fraction of windows")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(left=0)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return fig


def _group_order(by: str, groups: list) -> list:
    """Speed bands by their lower bound (1-5, 5-10, 10-15, 15+), not by string order.

    Other breakdowns keep the order of the table.
    """
    if by != "speed_band":
        return groups
    lower = [float(re.match(r"\d+(?:\.\d+)?", str(g)).group(0)) for g in groups]
    return [g for _, g in sorted(zip(lower, groups, strict=True), key=lambda t: t[0])]


def error_by_group(df_breakdown: pd.DataFrame, by: str, horizon: int = 30) -> mpl.figure.Figure:
    """Grouped bars of mean error at one horizon, per group (``by``) and per model.

    Without a ``model`` column the table is drawn as a single series. Group labels show the
    number of windows (``count``), so small groups are visible.
    """
    col = f"mean_err_{horizon}_m"
    if col not in df_breakdown.columns:
        raise ValueError(f"df_breakdown has no column {col!r}")
    has_models = "model" in df_breakdown.columns
    models = list(dict.fromkeys(df_breakdown["model"])) if has_models else [None]
    groups = _group_order(by, list(dict.fromkeys(df_breakdown[by])))
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(max(4.8, 1.2 * len(groups)), 3.4))
    for i, mdl in enumerate(models):
        sub = df_breakdown[df_breakdown["model"] == mdl] if has_models else df_breakdown
        vals = []
        for g in groups:
            hit = sub.loc[sub[by] == g, col]
            vals.append(float(hit.iloc[0]) if not hit.empty else np.nan)
        pos = np.arange(len(groups)) - 0.4 + width * (i + 0.5)
        color = MODEL_COLORS.get(mdl) if has_models else OKABE_ITO["blue"]
        label = _label(mdl) if has_models else None
        ax.bar(pos, vals, width=width, color=color, label=label)
    tick_labels = []
    for g in groups:
        if "count" in df_breakdown.columns:
            n = int(df_breakdown.loc[df_breakdown[by] == g, "count"].iloc[0])
            tick_labels.append(f"{g}\n(n={n})")
        else:
            tick_labels.append(str(g))
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(tick_labels)
    ax.set_xlabel(by.replace("_", " "))
    ax.set_ylabel(f"Mean error at +{horizon} min (m)")
    if has_models:
        ax.legend(frameon=False)
    fig.tight_layout()
    return fig


DENSITY_ORDER: tuple[str, ...] = ("low", "medium", "high")  # ADR 0030: 0-2, 3-9, 10+ within 5 km


def error_by_density(
    df_breakdown: pd.DataFrame, horizons: Sequence[int] = HORIZONS_MIN
) -> mpl.figure.Figure:
    """Mean displacement error by traffic density bin, one panel per horizon, per model.

    ``df_breakdown`` is ``breakdown_density.csv`` (ADR 0030): columns ``model``,
    ``density_bin``, ``count`` and ``mean_err_<h>_m``. Bars are grouped by density bin (low,
    medium, high) and coloured by model. Each bin's label gives its window count. The panels
    share the error axis.
    """
    need = {"model", "density_bin", "count"} | {f"mean_err_{h}_m" for h in horizons}
    missing = sorted(need - set(df_breakdown.columns))
    if missing:
        raise ValueError(f"breakdown_density table has no column(s) {missing}")
    models = list(dict.fromkeys(df_breakdown["model"].astype(str)))
    groups = [g for g in DENSITY_ORDER if g in set(df_breakdown["density_bin"].astype(str))]
    width = 0.8 / max(len(models), 1)
    fig, axes = plt.subplots(
        1, len(horizons), figsize=(3.1 * len(horizons), 3.5), sharey=True, squeeze=False
    )
    counts = {
        g: int(df_breakdown.loc[df_breakdown["density_bin"].astype(str) == g, "count"].max())
        for g in groups
    }
    for ax, h in zip(axes[0], horizons, strict=True):
        col = f"mean_err_{h}_m"
        for i, mdl in enumerate(models):
            sub = df_breakdown[df_breakdown["model"].astype(str) == mdl]
            vals = []
            for g in groups:
                hit = sub.loc[sub["density_bin"].astype(str) == g, col]
                vals.append(float(hit.iloc[0]) if not hit.empty else np.nan)
            pos = np.arange(len(groups)) - 0.4 + width * (i + 0.5)
            ax.bar(
                pos, vals, width=width, color=MODEL_COLORS.get(mdl, "#444444"), label=_label(mdl)
            )
        ax.set_xticks(np.arange(len(groups)))
        ax.set_xticklabels([f"{g}\n(n={counts[g]:,})" for g in groups])
        ax.set_title(f"+{h} min")
        ax.set_xlabel("traffic density (vessels within 5 km)")
    axes[0, 0].set_ylabel("Mean displacement error (m)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(models),
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def training_curves(metrics_csv_paths: Sequence[str | Path]) -> mpl.figure.Figure:
    """Train and validation loss against epoch, one pair of lines per run.

    Each CSV is a ``metrics.csv`` from ``aistraj.train.loop`` with an ``epoch`` column, a
    ``train_loss`` column and a validation column (``val_nll`` for the probabilistic losses,
    ``val_mse`` otherwise). The run label is the name of the directory that holds the CSV.
    Training is drawn dashed and validation solid, in the run's colour.
    """
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    fallback = [OKABE_ITO[k] for k in ("orange", "sky", "green", "blue", "vermilion", "purple")]
    for i, path in enumerate(metrics_csv_paths):
        p = Path(path)
        df = pd.read_csv(p)
        df = df[pd.to_numeric(df["train_loss"], errors="coerce").notna()]
        val_col = next((c for c in ("val_nll", "val_mse") if c in df.columns), None)
        if val_col is None:
            raise ValueError(f"{p} has neither val_nll nor val_mse")
        label = p.parent.name or p.stem
        # A run named after a model key keeps that model's colour; others take the next colour.
        color = MODEL_COLORS.get(label, fallback[i % len(fallback)])
        epochs = pd.to_numeric(df["epoch"])
        ax.plot(
            epochs,
            pd.to_numeric(df["train_loss"]),
            color=color,
            linestyle="--",
            label=f"{label} train",
        )
        ax.plot(
            epochs, pd.to_numeric(df[val_col]), color=color, linestyle="-", label=f"{label} val"
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (NLL in nats, or MSE in m^2)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return fig


def coverage_heatmap(lat, lon, bins: int = 200) -> mpl.figure.Figure:
    """2-D histogram of window anchor positions on a log colour scale, over the coastline.

    ``lat`` and ``lon`` are anchor positions in degrees. Cells outside the study box are
    dropped. Shows where the data sits, so readers can judge where the metrics are reliable.
    """
    lon_min, lon_max, lat_min, lat_max = coastline.BBOX_LON_LAT
    counts, xedges, yedges = np.histogram2d(
        np.asarray(lon, dtype=np.float64),
        np.asarray(lat, dtype=np.float64),
        bins=bins,
        range=[[lon_min, lon_max], [lat_min, lat_max]],
    )
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    masked = np.ma.masked_where(counts.T <= 0, counts.T)
    mesh = ax.pcolormesh(
        xedges,
        yedges,
        masked,
        cmap="cividis",
        norm=LogNorm(vmin=1, vmax=max(float(counts.max()), 2.0)),
        shading="auto",
        zorder=2,
    )
    coastline.plot_coastline(ax, zorder=3)
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_xlabel("Longitude (deg E)")
    ax.set_ylabel("Latitude (deg N)")
    cb = fig.colorbar(mesh, ax=ax, shrink=0.85)
    cb.set_label("Windows per cell (log scale)")
    fig.tight_layout()
    return fig


def _row_normalised(attn) -> np.ndarray:
    a = np.asarray(attn, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("attn must have shape (T, H)")
    return a / np.maximum(a.sum(axis=1, keepdims=True), 1e-12)


def _draw_attention(ax, rows: np.ndarray, vmax: float, history_min: int, horizon_min: int):
    """Draw one row-normalised (T, H) attention matrix with the history and horizon axes."""
    im = ax.imshow(
        rows,
        aspect="auto",
        cmap="cividis",
        origin="upper",
        interpolation="nearest",
        vmin=0.0,
        vmax=vmax,
    )
    H = rows.shape[1]
    ax.set_xticks(np.linspace(0, H - 1, 5))
    ax.set_xticklabels([f"-{int(round(v))}" for v in np.linspace(history_min, 0, 5)])
    ax.set_yticks(np.linspace(0, rows.shape[0] - 1, min(horizon_min, 6)))
    ax.set_yticklabels(
        [f"+{int(round(v))}" for v in np.linspace(1, horizon_min, min(horizon_min, 6))]
    )
    ax.set_xlabel("History point (min before anchor)")
    ax.set_ylabel("Forecast step (min after anchor)")
    ax.grid(False)
    return im


def attention_heatmap(attn, history_min: int = 30, horizon_min: int = 30) -> mpl.figure.Figure:
    """Attention weights as a heat map, rows = forecast step, columns = history step.

    ``attn`` has shape (T, H). Row k is the attention of the forecast at +(k+1) min. Column j is
    the history point j, labelled in minutes before the anchor. Each row is normalised to sum
    to one, so the colours compare the relative focus of each step.
    """
    rows = _row_normalised(attn)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    im = _draw_attention(ax, rows, float(rows.max()), history_min, horizon_min)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("Attention weight (row-normalised)")
    fig.tight_layout()
    return fig


def attention_map(
    mean_attn,
    turn_attn=None,
    *,
    turn_title: str = "Turn case",
    mean_title: str = "Mean over sampled test windows",
    history_min: int = 30,
    horizon_min: int = 30,
) -> mpl.figure.Figure:
    """Transformer cross-attention: the mean over a sample of windows, and one case window.

    ``mean_attn`` and ``turn_attn`` are (T, H) arrays, rows = forecast step, columns = history
    step. Each row is normalised to one. Both panels share one colour scale (0 to the largest
    weight in either) and one colourbar, so a colour means the same weight in both. Without
    ``turn_attn`` only the mean panel is drawn. The sequential colormap is cividis, which stays
    readable under the common forms of colour-vision deficiency.
    """
    if turn_attn is not None and np.shape(turn_attn) != np.shape(mean_attn):
        raise ValueError("mean_attn and turn_attn must have the same shape")
    panels = [(_row_normalised(mean_attn), mean_title)]
    if turn_attn is not None:
        panels.append((_row_normalised(turn_attn), turn_title))
    vmax = max(float(rows.max()) for rows, _ in panels)
    fig, axes = plt.subplots(
        1, len(panels), figsize=(4.6 * len(panels) + 0.8, 3.8), squeeze=False, sharey=True
    )
    im = None
    for ax, (rows, title) in zip(axes[0], panels, strict=True):
        im = _draw_attention(ax, rows, vmax, history_min, horizon_min)
        ax.set_title(title)
    if len(panels) > 1:
        axes[0][1].set_ylabel("")
    cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.9)
    cb.set_label("Attention weight (row-normalised)")
    return fig


def case_panel(
    case: Mapping,
    models: Sequence[str],
    levels: Sequence[float] = (0.5, 0.9),
    region_models: Sequence[str] | None = None,
    title: str | None = None,
) -> mpl.figure.Figure:
    """Static map of one case: history, truth and every model's track, with some regions.

    ``case`` uses the format documented in ``aistraj.viz.maps``. Every model in ``models`` gets
    its predicted track. Conformal regions are drawn only for the models in ``region_models``
    (all models if None), at each level in ``levels``. The default is the 50 % and 90 % levels,
    at +10, +20 and +30 min: the 50 % region shrinks on straight tracks and the 90 % one shows
    the wider spread. Regions for every model at every horizon would hide the tracks. The
    view follows the tracks (history, truth and predictions) plus a margin, never the regions.
    """
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    coastline.plot_coastline(ax)
    ax.plot(
        case["hist_lon"],
        case["hist_lat"],
        color=MODEL_COLORS["stay_still"],
        linewidth=3,
        label="History",
    )
    ax.plot(
        case["truth_lon"],
        case["truth_lat"],
        color=MODEL_COLORS["truth"],
        linewidth=2.2,
        label="Truth",
    )
    lons = [np.asarray(case["hist_lon"]), np.asarray(case["truth_lon"])]
    lats = [np.asarray(case["hist_lat"]), np.asarray(case["truth_lat"])]
    alphas = {0.5: 0.22, 0.9: 0.10}
    for key in models:
        pred = case["predictions"].get(key)
        if pred is None:
            continue
        style = _style_line(key)
        ax.plot(pred["lon"], pred["lat"], label=_label(key), **style)
        if region_models is not None and key not in region_models:
            lons.append(np.asarray(pred["lon"]))
            lats.append(np.asarray(pred["lat"]))
            continue
        for level in sorted(levels, reverse=True):
            thr = pred["thresholds"].get(level)
            if thr is None:
                continue
            regions = prediction_regions(
                pred["lat"],
                pred["lon"],
                pred.get("cov"),
                {level: thr},
                float(case["cog0"]),
                steps=(9, 19, 29),
                n=72,
            )[level]
            for poly in regions.values():
                if poly is None:
                    continue
                ax.fill(
                    poly[:, 1],
                    poly[:, 0],
                    color=style["color"],
                    alpha=alphas.get(level, 0.12),
                    linewidth=0,
                )
                ax.plot(poly[:, 1], poly[:, 0], color=style["color"], linewidth=0.7, alpha=0.8)
        lons.append(np.asarray(pred["lon"]))
        lats.append(np.asarray(pred["lat"]))
    # The view follows the tracks, not the regions, so the tracks stay readable. Regions that
    # extend past the view are clipped.
    all_lon = np.concatenate(lons)
    all_lat = np.concatenate(lats)
    span_lon = max(np.ptp(all_lon), 1e-3)
    span_lat = max(np.ptp(all_lat), 1e-3)
    pad = 0.2 * max(span_lon, span_lat)
    mean_lat = float(np.mean(all_lat))
    ax.set_xlim(all_lon.min() - pad, all_lon.max() + pad)
    ax.set_ylim(all_lat.min() - pad, all_lat.max() + pad)
    ax.set_aspect(1.0 / np.cos(np.radians(mean_lat)), adjustable="box")
    ax.set_xlabel("Longitude (deg E)")
    ax.set_ylabel("Latitude (deg N)")
    ax.set_title(title if title is not None else str(case.get("name", "")))
    ax.legend(frameon=False, fontsize=7, loc="best")
    fig.tight_layout()
    return fig


def parse_run_label(name: str) -> tuple[str, int | None]:
    """Model key and seed of a run directory name (VES-9).

    ``v_gru_s0`` gives ("gru", 0) and ``v_gru_mdn_s2`` gives ("gru_mdn", 2). The older
    ``main_gru`` gives ("gru", None). A name of another form is returned as its own key.
    """
    match = _RUN_NAME.match(name)
    if match is None:
        return name, None
    seed = match.group("seed")
    return match.group("model"), None if seed is None else int(seed)


_RUN_NAME = re.compile(r"^(?:v_|main_)?(?P<model>.+?)(?:_s(?P<seed>\d+))?$")


def val_ade_curves(metrics_csv_paths: Sequence[str | Path]) -> mpl.figure.Figure:
    """Validation ADE (m, mean over the forecast steps) against epoch, one line per model.

    Each CSV is a ``metrics.csv`` from ``aistraj.train.loop`` with ``epoch`` and ``val_ade``
    columns. Runs are grouped by model with ``parse_run_label``: the line is the mean over the
    seeds at each epoch, the shaded band the seed minimum and maximum, and the legend says how
    many seeds. Each seed's selected checkpoint (the ``best`` column) is marked with a dot.
    """
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    fallback = [OKABE_ITO[k] for k in ("orange", "sky", "green", "blue", "vermilion", "purple")]
    groups: dict[str, list[pd.DataFrame]] = {}
    for path in metrics_csv_paths:
        p = Path(path)
        df = pd.read_csv(p)
        df = df[pd.to_numeric(df["val_ade"], errors="coerce").notna()].copy()
        df["epoch"] = pd.to_numeric(df["epoch"])
        df["val_ade"] = pd.to_numeric(df["val_ade"])
        key, _ = parse_run_label(p.parent.name or p.stem)
        groups.setdefault(key, []).append(df)
    for i, (key, runs) in enumerate(groups.items()):
        color = MODEL_COLORS.get(key, fallback[i % len(fallback)])
        label = _label(key)
        if len(runs) > 1:
            label = f"{label} ({len(runs)} seeds)"
        stacked = pd.concat([r[["epoch", "val_ade"]] for r in runs])
        grouped = stacked.groupby("epoch")["val_ade"].agg(["mean", "min", "max"])
        ax.plot(
            grouped.index,
            grouped["mean"],
            color=color,
            marker="o",
            markersize=3,
            label=label,
        )
        if len(runs) > 1:
            ax.fill_between(
                grouped.index, grouped["min"], grouped["max"], color=color, alpha=0.2, linewidth=0
            )
        for df in runs:
            if "best" in df.columns and (pd.to_numeric(df["best"]) == 1).any():
                best = df[pd.to_numeric(df["best"]) == 1].iloc[-1]
                ax.scatter(
                    [float(best["epoch"])], [float(best["val_ade"])], color=color, s=40, zorder=5
                )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation ADE (m, mean over the 30 forecast steps)")
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def region_levels_text(levels: Sequence[float]) -> str:
    """Conformal levels as caption text, ascending: (0.5, 0.9) gives "50 % and 90 %" (VES-9)."""
    if not levels:
        raise ValueError("no region levels to describe")
    pct = [f"{round(level * 100)} %" for level in sorted(levels)]
    if len(pct) == 1:
        return pct[0]
    return ", ".join(pct[:-1]) + " and " + pct[-1]


def plot_conditional_coverage(df: pd.DataFrame, path: str | Path) -> Path:
    """Conditional coverage of the 90 % region, written to ``path`` as a PNG (VES-7).

    ``df`` is ``reports/results/conditional_coverage.csv``. It needs the columns ``method``,
    ``level``, ``horizon``, ``group``, ``group_kind``, ``coverage``, ``coverage_lo`` and
    ``coverage_hi``. Left: coverage against horizon for manoeuvring and straight windows, for
    the methods in ``CONDITIONAL_METHODS``. Right: coverage per past-turn bin at +30 min for M0
    and M1. Both panels show vessel-cluster 95 % CIs and a dashed line at 0.9. Call
    ``apply_style()`` before this function. Returns the path written.
    """
    need = {
        "method",
        "level",
        "horizon",
        "group",
        "group_kind",
        "coverage",
        "coverage_lo",
        "coverage_hi",
    }
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"conditional coverage table lacks columns {sorted(missing)}")
    nominal = 0.9
    at_level = df[np.isclose(df["level"].astype(float), nominal)]

    def pct(sub: pd.DataFrame, col: str) -> np.ndarray:
        return 100.0 * sub[col].to_numpy(dtype=float)

    fig, (ax_h, ax_b) = plt.subplots(
        1, 2, figsize=(9.2, 4.6), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )

    # Left: coverage against horizon. Manoeuvring is solid with circles, straight dotted with
    # squares. The three methods are offset along the horizon axis so their bars do not overlap.
    manoeuvre = at_level[at_level["group_kind"] == "manoeuvre"]
    group_style = {"manoeuvring": ("-", "o"), "straight": (":", "s")}
    offsets = {"M0_global": -0.5, "M5M1_mdn_turn_tertiles": 0.0, "M6_difficulty_global": 0.5}
    for method, offset in offsets.items():
        label, colour = CONDITIONAL_METHODS[method]
        for group, (linestyle, marker) in group_style.items():
            sub = manoeuvre[(manoeuvre["method"] == method) & (manoeuvre["group"] == group)]
            sub = sub.sort_values("horizon")
            if sub.empty:
                raise ValueError(f"no {method} rows for {group} at the 0.9 level")
            cov = pct(sub, "coverage")
            lo = pct(sub, "coverage_lo")
            hi = pct(sub, "coverage_hi")
            ax_h.errorbar(
                sub["horizon"].to_numpy(dtype=float) + offset,
                cov,
                yerr=[cov - lo, hi - cov],
                color=colour,
                linestyle=linestyle,
                marker=marker,
                markersize=4,
                linewidth=1.4,
                capsize=2,
                label=f"{label}, {group}",
            )
    ax_h.axhline(100 * nominal, color="#444444", linestyle="--", linewidth=1.0)
    ax_h.set_xticks([10, 20, 30])
    ax_h.set_ylim(68, 100)
    ax_h.set_xlabel("Forecast horizon (minutes)")
    ax_h.set_ylabel("Coverage of the 90 % region (%)")
    ax_h.set_title("Coverage by horizon, by manoeuvre")
    ax_h.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)

    # Right: coverage per past-turn bin at +30 min, M0 and M1 side by side.
    bins = at_level[(at_level["group_kind"] == "past_turn") & (at_level["horizon"] == 30)]
    names = list(dict.fromkeys(bins["group"]))
    if not names:
        raise ValueError("no past_turn rows at +30 min and the 0.9 level")
    x = np.arange(len(names))
    for i, method in enumerate(("M0_global", "M1_turn_tertiles")):
        label, colour = CONDITIONAL_METHODS[method]
        sub = bins[bins["method"] == method].set_index("group").loc[names]
        cov = pct(sub, "coverage")
        lo = pct(sub, "coverage_lo")
        hi = pct(sub, "coverage_hi")
        ax_b.errorbar(
            x + (i - 0.5) * 0.22,
            cov,
            yerr=[cov - lo, hi - cov],
            fmt="o",
            color=colour,
            markersize=5,
            capsize=3,
            linewidth=1.4,
            label=label,
        )
    ax_b.axhline(100 * nominal, color="#444444", linestyle="--", linewidth=1.0)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(names)
    ax_b.set_ylim(80, 100)
    ax_b.set_xlabel("Past course change over 10 min (bin, degrees)")
    ax_b.set_ylabel("Coverage at +30 minutes (%)")
    ax_b.set_title("Coverage by past-turn bin at +30 min")
    ax_b.legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    out = savefig(fig, path)
    plt.close(fig)
    return out
