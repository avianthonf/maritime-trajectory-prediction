"""Build the static report figures from the evaluation outputs.

``build_report`` reads the files that ``scripts/evaluate.py`` writes (``summary.csv``,
``coverage_curve.csv``, ``breakdown_*.csv``, ``bootstrap.csv``, ``per_window_errors.npz``,
``meta.json`` and ``calibrators/``), the training logs of the run directories, and, for the case
maps, the ``test.npz`` set. It writes one PNG per figure, one GIF, the folium map and a README
that lists each figure and the command that made it.

Nothing here trains a model. The case maps run inference on a few dozen windows, and the
attention map on a seeded sample of 2,000 test windows. Models are taken from whatever is in
``summary.csv`` and the run directories, so the Transformer and the ablations appear once their
results exist.

Case selection is deterministic and recorded. See ``select_cases`` for the four rules.
"""

from __future__ import annotations

import glob
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aistraj.eval.conformal import ConformalCalibrator
from aistraj.eval.run import SKILL_MIN_REF_M, load_density, window_groups
from aistraj.models.baselines import KalmanCV
from aistraj.viz import animate, figures, maps, skill, space_time, spatial, style, trips
from aistraj.viz.demo import BatchForecast, Forecasters, build_case, load_run_dirs
from aistraj.viz.style import MODEL_LABELS

KN_TO_MS = 0.514444
MAX_COMMITTED_BYTES = 1_000_000
CASE_NAMES: tuple[str, ...] = ("straight", "turn", "slowdown", "failure")
CASE_TITLES: dict[str, str] = {
    "harbour": "Harbour approach: slowing into a port",
    "crossing": "Crossing traffic in dense water",
    "sog_mismatch": "Reported SOG ≈ 0 while moving",
    "stopped_turn": "Turn from a stop at the anchor (reported SOG matches the track)",
}
TURN_RULE = (
    "largest course change of 45 to 120 deg at 8 kn or more, reported SOG matching the track, "
    "not turning on the spot"
)
# The turn rule with the reported-SOG condition removed. Its description must say what is
# checked, not repeat TURN_RULE, or the figure README states a rule the code does not apply.
STOPPED_TURN_RULE = (
    "turn rule without the reported-SOG check: largest course change of 45 to 120 deg at 8 kn "
    "or more over the history and the truth, not turning on the spot; reported SOG is not checked"
)
SOG_STOPPED_KN = 1.0
SOG_MOVING_KN = 5.0
GIF_FRAMES = 24
ATTENTION_WINDOWS = 2000
ATTENTION_SEED = 0
ATTENTION_CHUNK = 256
PLOT_HORIZON_MIN = 30

Log = Callable[[str], None]
SKILL_N_BOOT = 1000  # vessel-cluster draws for the interval of the median skill (ADR 0031)
# The five converged deep runs (seed 0). A run whose name contains EXCLUDED_RUN_MARKER is a
# separate VES-3 baseline that the published figures do not use.
DEFAULT_RUNS_GLOB = "runs/v_*_s0"
# Every seed of every model, for the training curves (VES-9): the forecasts use seed 0 only.
DEFAULT_CURVES_GLOB = "runs/v_*_s*"
EXCLUDED_RUN_MARKER = "traisformer"


@dataclass(frozen=True)
class Extras:
    """Optional figures, each behind a flag of ``scripts/make_figures.py``. All off by default.

    ``skill`` draws the skill against CV (needs skill.csv and the test set, for the intervals);
    ``density`` the error by traffic density bin (needs breakdown_density.csv); ``spatial`` the
    median error and skill maps of the best model over the coastline (needs the test set);
    ``case_studies`` the harbour-approach and crossing-traffic panels (needs the test set and the
    density sidecar); ``space_time`` the 3D lon, lat and time view of up to four case windows,
    written as ``trajectory_3d.png`` in ``out`` and as ``space_time_html``; ``trips`` the animated
    map of one busy test period, written to ``trips_html`` (needs the test set and the best model).
    """

    skill: bool = False
    density: bool = False
    spatial: bool = False
    case_studies: bool = False
    space_time: bool = False
    space_time_html: Path = Path("reports/maps/trajectory_3d.html")
    trips: bool = False
    trips_html: Path = Path("reports/maps/trips.html")
    skill_n_boot: int = SKILL_N_BOOT


@dataclass(frozen=True)
class FigureRecord:
    """One output: its file name relative to the output directory, what it shows, and a note."""

    file: str
    title: str
    note: str = ""


@dataclass(frozen=True)
class CaseChoice:
    """A window picked for a case panel, with the value that made it qualify."""

    name: str
    index: int
    rule: str
    value: float
    error_30_m: float
    error_pct: float


@dataclass
class EvalOutputs:
    """Everything read from the results directory. Missing optional files are None or empty."""

    summary: pd.DataFrame
    coverage_curve: pd.DataFrame
    breakdowns: dict[str, pd.DataFrame]
    bootstrap: pd.DataFrame | None
    errors: dict[str, np.ndarray] = field(default_factory=dict)
    mmsi: np.ndarray | None = None
    meta: dict = field(default_factory=dict)
    calibrators: dict[str, ConformalCalibrator] = field(default_factory=dict)
    skill: pd.DataFrame | None = None  # skill.csv (ADR 0031), None if the run did not write it

    @property
    def models(self) -> list[str]:
        return list(dict.fromkeys(self.summary["model"].astype(str)))


# -- reading inputs --------------------------------------------------------------------


def _require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run scripts/evaluate.py first")
    return path


def load_eval_outputs(results: Path) -> EvalOutputs:
    """Read the evaluation outputs in ``results``. Raises if the core CSV files are missing."""
    summary = pd.read_csv(_require(results / "summary.csv"))
    summary["horizon"] = summary["horizon"].astype(str)
    curve = pd.read_csv(_require(results / "coverage_curve.csv"))
    breakdowns = {}
    for key, stem in (
        ("ship_group", "ship_group"),
        ("speed_band", "speed_band"),
        ("manoeuvre", "manoeuvre"),
        ("density_bin", "density"),  # breakdown_density.csv (ADR 0030)
    ):
        path = results / f"breakdown_{stem}.csv"
        if path.is_file():
            breakdowns[key] = pd.read_csv(path)
    skill_path = results / "skill.csv"
    skill_df = skill.load_skill(skill_path) if skill_path.is_file() else None
    boot_path = results / "bootstrap.csv"
    bootstrap = None
    if boot_path.is_file():
        bootstrap = pd.read_csv(boot_path)
        bootstrap["horizon"] = bootstrap["horizon"].astype(str)
    out = EvalOutputs(
        summary=summary,
        coverage_curve=curve,
        breakdowns=breakdowns,
        bootstrap=bootstrap,
        skill=skill_df,
    )
    npz_path = results / "per_window_errors.npz"
    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as npz:
            out.mmsi = npz["mmsi"]
            out.errors = {k: np.asarray(npz[k], dtype=np.float64) for k in npz.files if k != "mmsi"}
    meta_path = results / "meta.json"
    if meta_path.is_file():
        out.meta = json.loads(meta_path.read_text())
    cal_dir = results / "calibrators"
    if cal_dir.is_dir():
        for path in sorted(cal_dir.glob("*.json")):
            out.calibrators[path.stem] = ConformalCalibrator.from_dict(json.loads(path.read_text()))
    return out


def coverage_table(curve: pd.DataFrame) -> pd.DataFrame:
    """Conformal coverage per (model, nominal level), averaged over the horizons.

    Returns columns ``model``, ``nominal`` and ``empirical``, the input format of
    ``figures.coverage_vs_nominal``.
    """
    grouped = curve.groupby(["model", "level"], as_index=False)["conformal_cov"].mean()
    return grouped.rename(columns={"level": "nominal", "conformal_cov": "empirical"})


def with_bootstrap_ci(summary: pd.DataFrame, bootstrap: pd.DataFrame | None) -> pd.DataFrame:
    """Add ``ci_lo_m`` and ``ci_hi_m`` (95 % percentile bootstrap bounds of the mean error)."""
    out = summary.copy()
    out["ci_lo_m"] = np.nan
    out["ci_hi_m"] = np.nan
    if bootstrap is None or not {"lo", "hi"}.issubset(bootstrap.columns):
        return out
    bounds = bootstrap[["model", "horizon", "lo", "hi"]].rename(
        columns={"lo": "ci_lo_m", "hi": "ci_hi_m"}
    )
    merged = out.drop(columns=["ci_lo_m", "ci_hi_m"]).merge(
        bounds, on=["model", "horizon"], how="left"
    )
    return merged


# -- window kinematics and case selection ------------------------------------------------


def _wrap_deg(a: np.ndarray) -> np.ndarray:
    return (a + 180.0) % 360.0 - 180.0


def window_kinematics(data: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-window motion from the 30-minute history: turn, speed and step length.

    ``turn_deg`` is the change of course between the first and last 10 history minutes
    (wrapped to +-180). ``speed_first_kn`` and ``speed_last_kn`` are the mean speeds over those
    two 10-minute blocks, and ``mean_speed_kn`` over the whole history. ``max_step_m_min`` is the
    longest 1-minute displacement over the history and the true future together, used to drop
    position jumps (a vessel cannot move 600 m in a minute). Positions are one per minute, oldest
    first, so the history's last column is the anchor.
    """
    lat = np.asarray(data["hist_lat"], dtype=np.float64)
    lon = np.asarray(data["hist_lon"], dtype=np.float64)
    if "future_lat" in data:
        lat_all = np.concatenate([lat, np.asarray(data["future_lat"], dtype=np.float64)], axis=1)
        lon_all = np.concatenate([lon, np.asarray(data["future_lon"], dtype=np.float64)], axis=1)
    else:
        lat_all, lon_all = lat, lon
    lat0 = np.asarray(data["lat0"], dtype=np.float64)
    lon0 = np.asarray(data["lon0"], dtype=np.float64)
    kx = np.cos(np.radians(lat0))[:, None]
    x = (lon - lon0[:, None]) * kx * 111_320.0
    y = (lat - lat0[:, None]) * 110_574.0
    x_all = (lon_all - lon0[:, None]) * kx * 111_320.0
    y_all = (lat_all - lat0[:, None]) * 110_574.0
    step = np.hypot(np.diff(x, axis=1), np.diff(y, axis=1))  # metres per minute, (N, H-1)
    step_all = np.hypot(np.diff(x_all, axis=1), np.diff(y_all, axis=1))

    def heading(a: int, b: int) -> np.ndarray:
        return np.degrees(np.arctan2(x[:, b] - x[:, a], y[:, b] - y[:, a]))

    turn = _wrap_deg(heading(19, 29) - heading(0, 10))
    # Reported SOG at the anchor. X_seq holds SOG / 10 per history step, and sog0 is the same value.
    if "X_seq" in data:
        sog_last = np.asarray(data["X_seq"])[:, -1, 2].astype(np.float64) * 10.0
    else:
        sog_last = np.asarray(data["sog0"], dtype=np.float64)
    to_kn = 1.0 / (60.0 * KN_TO_MS)
    return {
        "turn_deg": turn,
        "speed_first_kn": step[:, :9].mean(axis=1) * to_kn,
        "speed_last_kn": step[:, -9:].mean(axis=1) * to_kn,
        "mean_speed_kn": step.mean(axis=1) * to_kn,
        "mean_speed_full_kn": step_all.mean(axis=1) * to_kn,
        "net_disp_full_m": np.hypot(x_all[:, -1] - x_all[:, 0], y_all[:, -1] - y_all[:, 0]),
        "path_full_m": step_all.sum(axis=1),
        "sog_last_kn": sog_last,
        "pos_speed_last5_kn": step[:, -5:].mean(axis=1) * to_kn,
        "max_step_m_min": step_all.max(axis=1),
    }


def best_model_at_30(summary: pd.DataFrame) -> str | None:
    """The model with the lowest mean error at +30 min, excluding the stay-still baseline."""
    rows = summary[(summary["horizon"] == "30") & (summary["model"] != "stay_still")]
    if rows.empty:
        return None
    return str(rows.loc[rows["mean_err_m"].idxmin(), "model"])


def sog_mismatch_mask(kin: Mapping[str, np.ndarray]) -> np.ndarray:
    """Windows whose reported SOG at the anchor is under 1 kn while the track moved over 5 kn.

    The position-derived speed is the mean over the last 5 history minutes.
    """
    return (kin["sog_last_kn"] < SOG_STOPPED_KN) & (kin["pos_speed_last5_kn"] > SOG_MOVING_KN)


def select_mismatch(kin: Mapping[str, np.ndarray], error_30_m: np.ndarray) -> CaseChoice | None:
    """The mismatch window with the highest position-derived speed (plausible tracks only)."""
    mask = sog_mismatch_mask(kin) & np.isfinite(error_30_m) & (kin["max_step_m_min"] < 600.0)
    cand = np.flatnonzero(mask)
    if cand.size == 0:
        return None
    pick = int(cand[np.argmax(kin["pos_speed_last5_kn"][cand])])
    finite = np.flatnonzero(np.isfinite(error_30_m))
    rank = np.searchsorted(np.sort(error_30_m[finite]), error_30_m[pick], side="right")
    return CaseChoice(
        name="sog_mismatch",
        index=pick,
        rule="reported SOG < 1 kn at the anchor while the last 5 min moved > 5 kn; largest speed",
        value=float(kin["sog_last_kn"][pick]),
        error_30_m=float(error_30_m[pick]),
        error_pct=100.0 * rank / max(finite.size, 1),
    )


def select_cases(
    kin: Mapping[str, np.ndarray], error_30_m: np.ndarray, check_sog: bool = True
) -> dict[str, CaseChoice | None]:
    """Choose one window for each of the four case panels, by rule. Returns None if no window fits.

    Windows must be plausible: finite values and a longest 1-minute step under 600 m (about
    58 kn) over history and truth, so GPS jumps are excluded. The rules, applied in this order,
    skip windows already chosen. ``value`` is the quantity the rule looks at: the course change
    for ``straight`` and ``turn``, the speed ratio for ``slowdown``, the error for ``failure``.

    * ``straight``: mean speed at least 8 kn, course change under 2 deg and speed change under
      5 % between the first and last 10 history minutes. Of these, the one whose 30-min error is
      closest to the median, so it is a typical case rather than a lucky one.
    * ``turn``: mean speed at least 8 kn over the history and over the truth, a course change of
      45 to 120 deg over the history, a straight-line displacement over the 60 minutes of at
      least half the path length (this excludes a vessel turning on the spot), and a reported
      SOG at the anchor of at least 8 kn that is within 30 % of the position-derived speed over
      the last 5 history minutes (this excludes reported speeds that do not match the track).
      Of these, the largest course change.
    * ``slowdown``: speed in the first 10 minutes at least 8 kn, and the last 10 minutes at most
      half of it but still at least 2 kn (so it is slowing, not stopped). The largest drop.
    * ``failure``: mean speed at least 3 kn (not moored). The largest 30-min error of the best
      model, not already chosen.

    ``error_30_m`` is the 30-min error of the best model per window, aligned with ``kin``.
    """
    n = len(error_30_m)
    finite = np.isfinite(error_30_m)
    for arr in kin.values():
        finite &= np.isfinite(arr)
    plausible = finite & (kin["max_step_m_min"] < 600.0)
    rank = np.full(n, np.nan)
    if finite.any():
        order = np.argsort(error_30_m[finite])
        ranks = np.empty(order.size)
        ranks[order] = np.arange(order.size)
        rank[finite] = 100.0 * ranks / max(order.size - 1, 1)

    chosen: dict[str, CaseChoice | None] = {}
    taken = np.zeros(n, dtype=bool)
    speed_ratio = kin["speed_last_kn"] / np.maximum(kin["speed_first_kn"], 1e-9)
    speed_change = np.abs(speed_ratio - 1.0)

    def record(name: str, mask: np.ndarray, score: np.ndarray, rule: str, value: np.ndarray):
        cand = np.flatnonzero(mask & ~taken)
        if cand.size == 0:
            chosen[name] = None
            return
        pick = int(cand[np.argmin(score[cand])])
        taken[pick] = True
        chosen[name] = CaseChoice(
            name=name,
            index=pick,
            rule=rule,
            value=float(value[pick]),
            error_30_m=float(error_30_m[pick]),
            error_pct=float(rank[pick]),
        )

    fast = plausible & (kin["mean_speed_kn"] >= 8.0)
    steady = fast & (np.abs(kin["turn_deg"]) < 2.0) & (speed_change < 0.05)
    record(
        "straight",
        steady,
        np.abs(rank - 50.0),
        "course change < 2 deg, speed change < 5 %, closest to median error",
        kin["turn_deg"],
    )
    straight_line = kin["net_disp_full_m"] >= 0.5 * np.maximum(kin["path_full_m"], 1e-9)
    sog_ok = (
        (kin["sog_last_kn"] >= 8.0)
        & (
            np.abs(kin["sog_last_kn"] - kin["pos_speed_last5_kn"])
            <= 0.3 * np.maximum(kin["pos_speed_last5_kn"], 1e-9)
        )
        if check_sog
        else np.ones(n, dtype=bool)
    )
    turning = (
        plausible
        & (kin["mean_speed_kn"] >= 8.0)
        & (kin["mean_speed_full_kn"] >= 8.0)
        & (np.abs(kin["turn_deg"]) >= 45.0)
        & (np.abs(kin["turn_deg"]) <= 120.0)
        & straight_line
        & sog_ok
    )
    record(
        "turn",
        turning,
        -np.abs(kin["turn_deg"]),
        TURN_RULE,
        kin["turn_deg"],
    )
    slowed = (
        plausible
        & (kin["speed_first_kn"] >= 8.0)
        & (speed_ratio <= 0.5)
        & (kin["speed_last_kn"] >= 2.0)
    )
    record(
        "slowdown",
        slowed,
        speed_ratio,
        "speed at least halved over the history, still moving (value: last/first speed ratio)",
        speed_ratio,
    )
    record(
        "failure",
        plausible & (kin["mean_speed_kn"] >= 3.0),
        -error_30_m,
        "largest 30-min error of the best model",
        error_30_m,
    )
    return chosen


def pick_voyage(data: Mapping[str, np.ndarray], n_frames: int = GIF_FRAMES) -> np.ndarray:
    """Windows of the voyage with the most windows, in time order, at most ``n_frames``."""
    vid = np.asarray(data["voyage_id"]).astype(str)
    names, counts = np.unique(vid, return_counts=True)
    best = names[int(np.argmax(counts))]
    idx = np.flatnonzero(vid == best)
    idx = idx[np.argsort(np.asarray(data["t0"])[idx], kind="stable")]
    if idx.size > n_frames:
        idx = idx[np.unique(np.linspace(0, idx.size - 1, n_frames).round().astype(int))]
    return idx


# -- forecasts for the chosen windows ----------------------------------------------------


def _one(batch: BatchForecast, i: int) -> BatchForecast:
    return BatchForecast(
        mu=batch.mu[[i]],
        cov=None if batch.cov is None else batch.cov[[i]],
        ms_per_window=batch.ms_per_window,
    )


def predict_cases(
    data: Mapping[str, np.ndarray],
    indices: Sequence[int],
    forecasters: Forecasters,
    calibrators: Mapping[str, ConformalCalibrator],
) -> list[dict]:
    """One case dict per index, with every forecaster's prediction and its conformal regions."""
    idx = np.asarray(indices, dtype=np.intp)
    sub = {key: np.asarray(value)[idx] for key, value in data.items()}
    batches = {key: forecasters.predict(key, sub) for key in forecasters.keys}
    cases = []
    for i in range(len(idx)):
        single = {key: _one(batch, i) for key, batch in batches.items()}
        cases.append(build_case(sub, i, single, dict(calibrators)))
    return cases


def sample_windows(
    n_total: int, n: int = ATTENTION_WINDOWS, seed: int = ATTENTION_SEED
) -> np.ndarray:
    """A fixed, seeded sample of ``min(n, n_total)`` window indices, in ascending order."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_total, size=min(n, n_total), replace=False))


def transformer_attention(
    model, data: Mapping[str, np.ndarray], indices: Sequence[int]
) -> np.ndarray | None:
    """Mean row-normalised cross-attention (T, H) of a Transformer over the windows ``indices``.

    The windows run in chunks of ``ATTENTION_CHUNK``, so memory stays flat. Returns None if the
    model does not return attention weights.
    """
    import torch

    idx = np.asarray(indices, dtype=np.intp)
    x_seq_all = np.asarray(data["X_seq"])
    x_static_all = np.asarray(data["X_static"])
    model.eval()
    total: np.ndarray | None = None
    count = 0
    with torch.no_grad():
        for start in range(0, len(idx), ATTENTION_CHUNK):
            rows = idx[start : start + ATTENTION_CHUNK]
            x_seq = torch.as_tensor(np.asarray(x_seq_all[rows], dtype=np.float32))
            x_static = torch.as_tensor(np.asarray(x_static_all[rows], dtype=np.float32))
            out = model(x_seq, x_static, return_attention=True)
            if not (isinstance(out, tuple) and len(out) == 2 and out[1] is not None):
                return None
            weights = out[1].detach().cpu().numpy().astype(np.float64).sum(axis=0)
            total = weights if total is None else total + weights
            count += len(rows)
    if total is None or count == 0:
        raise ValueError("no windows to compute attention for")
    return total / count


def write_attention_map(
    model,
    data: Mapping[str, np.ndarray],
    out: Path,
    turn_index: int | None,
    n: int = ATTENTION_WINDOWS,
    seed: int = ATTENTION_SEED,
) -> np.ndarray | None:
    """Write ``attention_map.png`` to ``out`` and return the mean attention (T, H), or None.

    The left panel is the mean over ``n`` seeded test windows. The right panel is the window
    ``turn_index``, the turn case, and is left out when it is None.
    """
    idx = sample_windows(len(np.asarray(data["X_seq"])), n, seed)
    mean = transformer_attention(model, data, idx)
    if mean is None:
        return None
    turn = None if turn_index is None else transformer_attention(model, data, [turn_index])
    fig = figures.attention_map(
        mean,
        turn,
        turn_title=f"Turn case, window {turn_index}",
        mean_title=f"Mean over {len(idx)} test windows (seed {seed})",
    )
    _save(fig, out, "attention_map.png")
    return mean


# -- the report ---------------------------------------------------------------------------


def _save(fig, out: Path, name: str) -> Path:
    path = style.savefig(fig, out / name)
    plt.close(fig)
    return path


def _model_order(models: Sequence[str]) -> list[str]:
    order = {k: i for i, k in enumerate(style.MODEL_KEYS)}
    return sorted(models, key=lambda k: order.get(k, len(order)))


def build_report(
    results: Path,
    data_dir: Path | None,
    out: Path,
    map_out: Path | None,
    command: str,
    run_dirs: Sequence[Path],
    log: Log = print,
    region_levels: Sequence[float] = (0.5, 0.9),
    extras: Extras | None = None,
    model_runs: Sequence[Path] | None = None,
    runs_glob: str | None = None,
    curve_dirs: Sequence[Path] | None = None,
) -> list[FigureRecord]:
    """Write every report figure to ``out`` and return one record per output.

    ``run_dirs`` are the finished runs for the forecasts (see ``resolve_run_dirs``), and
    ``model_runs`` replaces them for the case panels. ``curve_dirs`` are the runs for the
    training curves, every seed; it defaults to ``run_dirs``.
    ``runs_glob`` is the pattern they were resolved from, recorded in the README.

    Figures that need an input that is absent (the per-window errors, the run directories, the
    data directory, a Transformer run) are skipped with a message, never silently.
    """
    style.apply_style()
    out.mkdir(parents=True, exist_ok=True)
    ev = load_eval_outputs(results)
    records: list[FigureRecord] = []
    models = _model_order(ev.models)
    log(f"models in summary: {', '.join(models)}")

    summary = with_bootstrap_ci(ev.summary, ev.bootstrap)
    has_ci = summary["ci_lo_m"].notna().any()
    fig = figures.error_vs_horizon(summary, models, ci=("ci_lo_m", "ci_hi_m") if has_ci else None)
    _save(fig, out, "error_vs_horizon.png")
    records.append(
        FigureRecord(
            "error_vs_horizon.png",
            "Mean displacement error at +10, +20, +30 min, all models, 95 % bootstrap bands",
        )
    )

    fig = figures.coverage_vs_nominal(coverage_table(ev.coverage_curve))
    _save(fig, out, "coverage_vs_nominal.png")
    records.append(
        FigureRecord(
            "coverage_vs_nominal.png",
            "Conformal coverage on the test windows against nominal level, averaged over horizons",
        )
    )

    if ev.errors:
        for j, horizon in enumerate((10, 20, 30)):
            series = {k: v[:, j] for k, v in ev.errors.items() if v.ndim == 2}
            fig = figures.error_cdf({k: series[k] for k in _model_order(series)}, step=horizon)
            name = f"error_cdf_{horizon}min.png"
            _save(fig, out, name)
            records.append(
                FigureRecord(name, f"Empirical CDF of the per-window error at +{horizon} min")
            )
    else:
        log("per_window_errors.npz missing: error CDFs skipped")

    extras = extras or Extras()
    if extras.density:
        if "density_bin" in ev.breakdowns:
            fig = figures.error_by_density(ev.breakdowns["density_bin"])
            _save(fig, out, "error_by_density.png")
            records.append(
                FigureRecord(
                    "error_by_density.png",
                    "Mean displacement error at +10, +20 and +30 min by traffic density "
                    "bin (ADR 0030), per model, with window counts",
                )
            )
        else:
            log("breakdown_density.csv missing: error_by_density skipped")

    for key, title in (
        ("ship_group", "ship group"),
        ("speed_band", "speed band (kn)"),
        ("manoeuvre", "manoeuvre"),
    ):
        if key not in ev.breakdowns:
            log(f"breakdown_{key}.csv missing: skipped")
            continue
        df = ev.breakdowns[key]
        fig = figures.error_by_group(df, by=key, horizon=PLOT_HORIZON_MIN)
        name = f"error_by_{key}.png"
        _save(fig, out, name)
        records.append(
            FigureRecord(name, f"Mean error at +30 min by {title}, per model, with window counts")
        )

    # Only finished runs (with summary.json) count: a run still training has a checkpoint that
    # changes under the script, and its curve is incomplete.
    run_dirs = list(run_dirs)
    runs_line = _runs_line(run_dirs, runs_glob)
    curves = list(curve_dirs) if curve_dirs is not None else run_dirs
    if curves:
        fig = figures.val_ade_curves([d / "metrics.csv" for d in curves])
        _save(fig, out, "val_ade_curves.png")
        records.append(
            FigureRecord(
                "val_ade_curves.png",
                "Validation ADE per epoch, one line per model (mean over its seeds, band = seed "
                "range; dot = selected checkpoint)",
                "runs: " + ", ".join(d.name for d in curves),
            )
        )
    else:
        log("no finished run for the training curves: skipped")

    if data_dir is None or not (Path(data_dir) / "test.npz").is_file():
        log("test.npz not found: data coverage, case panels, GIF and map skipped")
        write_readme(out, records, [], "", None, command, runs_line=runs_line)
        return records

    data = {k: v for k, v in np.load(Path(data_dir) / "test.npz", allow_pickle=False).items()}
    if (Path(data_dir) / "density_test.parquet").is_file():
        data["density_bin"] = load_density(Path(data_dir), data)
    else:
        log("density_test.parquet missing: density segments unavailable for skill")
    fig = figures.coverage_heatmap(data["lat0"], data["lon0"])
    _save(fig, out, "coverage_heatmap_test.png")
    records.append(
        FigureRecord(
            "coverage_heatmap_test.png",
            "Density of the test-window anchor positions over the study area, with coastline",
        )
    )

    # Per-window errors and the case panels need the same window order as test.npz.
    chosen: list[CaseChoice] = []
    notes: list[str] = []
    best = best_model_at_30(ev.summary)
    if ev.errors and best in ev.errors:
        if ev.mmsi is not None and not np.array_equal(ev.mmsi, data["mmsi"]):
            raise ValueError("per_window_errors.npz and test.npz are not in the same window order")
        kin = window_kinematics(data)
        err30 = ev.errors[best][:, 2]
        choices = select_cases(kin, err30)
        for name in CASE_NAMES:
            if choices.get(name) is not None:
                chosen.append(choices[name])
            else:
                log(f"no window fits the {name} rule: panel skipped")
        mask = sog_mismatch_mask(kin)
        n_all = len(mask)
        notes.append(
            f"Reported SOG under 1 kn at the anchor while the last 5 history minutes moved over "
            f"5 kn: {int(mask.sum())} of {n_all} test windows "
            f"({100.0 * mask.sum() / n_all:.2f} %)."
        )
        log(notes[-1])
        mismatch = select_mismatch(kin, err30)
        if mismatch is not None:
            chosen.append(mismatch)
        else:
            log("no reported-SOG mismatch window found: sog_mismatch panel skipped")
        # The turn rule without the SOG check picks a stop-and-restart at the anchor. It is kept
        # as an extra panel to show what the SOG condition excludes.
        unchecked = select_cases(kin, err30, check_sog=False)["turn"]
        if unchecked is not None and (
            choices.get("turn") is None or unchecked.index != choices["turn"].index
        ):
            chosen.append(replace(unchecked, name="stopped_turn", rule=STOPPED_TURN_RULE))
        if extras.case_studies:
            chosen.extend(_case_study_choices(data, kin, err30, chosen, log))
        log(f"case reference model (best at +30 min): {best}")
    else:
        log("per-window errors or best model missing: case panels skipped")

    if extras.skill:
        _skill_figures(ev, data, out, records, extras.skill_n_boot, log)
    if extras.spatial:
        _spatial_figures(ev, data, out, records, best, log)

    # --model-runs replaces the training runs for the forecasts only; the validation curves
    # still come from the run glob.
    forecaster_dirs = list(model_runs) if model_runs else run_dirs
    forecasters, calibrators = _forecasters(ev, forecaster_dirs, log)
    plot_models = [k for k in forecasters.keys if k != "stay_still"]
    # Regions are drawn only for the best model at +30 min and for the CV baseline.
    region_models = [m for m in dict.fromkeys([best, "cv"]) if m]
    case_cases = []
    if chosen:
        cases = predict_cases(data, [c.index for c in chosen], forecasters, ev.calibrators)
        case_cases = cases
        for choice, case in zip(chosen, cases, strict=True):
            keys = [k for k in plot_models if k in case["predictions"]]
            fig = figures.case_panel(
                case,
                keys,
                levels=region_levels,
                region_models=region_models,
                title=CASE_TITLES.get(choice.name),
            )
            name = f"case_{choice.name}.png"
            _save(fig, out, name)
            records.append(
                FigureRecord(
                    name,
                    f"Case panel, {choice.name}: history, truth, forecasts, "
                    f"{figures.region_levels_text(region_levels)} regions",
                    f"window {choice.index} ({choice.rule}); value {choice.value:.1f}; "
                    f"best-model +30 min error {choice.error_30_m:.0f} m "
                    f"({choice.error_pct:.0f} percentile)",
                )
            )
        gif_name = _voyage_gif(data, forecasters, ev.calibrators, out, plot_models, log)
        if gif_name:
            records.append(
                FigureRecord(
                    gif_name[0],
                    "Voyage with the most test windows, one frame per anchor",
                    gif_name[1],
                )
            )
        if map_out is not None:
            _write_map(
                case_cases,
                _drawable(case_cases, plot_models),
                map_out,
                log,
                region_models=region_models,
            )

    if extras.space_time and case_cases:
        _space_time_figures(
            case_cases,
            [c.name for c in chosen],
            plot_models,
            out,
            extras.space_time_html,
            records,
            log,
        )

    if extras.trips and ev.errors and best in ev.errors:
        _trips_figure(
            data,
            ev.errors[best][:, 2],
            forecasters,
            ev.calibrators,
            plot_models,
            extras.trips_html,
            records,
            log,
        )

    if "transformer" in forecasters.run_models:
        turn_index = next((c.index for c in chosen if c.name == "turn"), None)
        attn = write_attention_map(forecasters.run_models["transformer"], data, out, turn_index)
        if attn is None:
            log("transformer does not return attention: attention map skipped")
        else:
            records.append(
                FigureRecord(
                    "attention_map.png",
                    "Transformer cross-attention (forecast step by history step): mean over "
                    f"{ATTENTION_WINDOWS} seeded test windows, and the turn case window",
                    f"windows sampled with seed {ATTENTION_SEED}; turn window {turn_index}",
                )
            )
    else:
        log("no Transformer run model loaded: attention map skipped")

    write_readme(out, records, chosen, best or "", map_out, command, notes, runs_line=runs_line)
    return records


def _case_study_choices(
    data: Mapping[str, np.ndarray],
    kin: Mapping[str, np.ndarray],
    err30: np.ndarray,
    chosen: Sequence[CaseChoice],
    log: Log,
) -> list[CaseChoice]:
    """The harbour-approach and crossing-traffic windows, not already in a panel (ADR 0031).

    The selectors live in ``aistraj.viz.case_studies``, which imports ``CaseChoice`` from this
    module, so they are imported here to avoid a cycle.
    """
    from aistraj.viz import case_studies

    taken = [c.index for c in chosen]
    out: list[CaseChoice] = []
    harbour = case_studies.select_harbour(data, kin, err30, exclude=taken)
    if harbour is None:
        log("no window fits the harbour rule: panel skipped")
    else:
        out.append(harbour)
        taken.append(harbour.index)
    if "density_bin" not in data:
        log("density labels missing: crossing panel skipped")
        return out
    crossing = case_studies.select_crossing(data, kin, err30, data["density_bin"], exclude=taken)
    if crossing is None:
        log("no window fits the crossing rule: panel skipped")
    else:
        out.append(crossing)
    return out


SPACE_TIME_CASES: tuple[str, ...] = ("turn", "harbour", "crossing", "slowdown")
SPACE_TIME_MAX_CASES = 4


def _space_time_figures(
    cases: Sequence[dict],
    names: Sequence[str],
    models: Sequence[str],
    out: Path,
    html_path: Path,
    records: list[FigureRecord],
    log: Log,
) -> None:
    """The 3D space-time view of a few cases: a PNG in ``out`` and an HTML in ``html_path``."""
    picked = [c for c, n in zip(cases, names, strict=True) if n in SPACE_TIME_CASES]
    picked = (picked or list(cases))[:SPACE_TIME_MAX_CASES]
    picked_names = [str(c["name"]) for c in picked]
    try:
        space_time.trajectory_3d_html(picked, models, html_path)
        log(f"{html_path} written")
    except ValueError as exc:
        log(f"3D view HTML not written: {exc}")
    space_time.trajectory_3d_png(picked, models, out / "trajectory_3d.png")
    records.append(
        FigureRecord(
            "trajectory_3d.png",
            "3D space-time view: longitude, latitude and minutes from the anchor for "
            f"{len(picked)} cases, history, truth and each model's forecast",
            f"interactive version: {html_path} (plotly, loads from CDN); cases: "
            + ", ".join(picked_names),
        )
    )


def _trips_figure(
    data: Mapping[str, np.ndarray],
    err_30_m: np.ndarray,
    forecasters: Forecasters,
    calibrators: Mapping[str, ConformalCalibrator],
    models: Sequence[str],
    html_path: Path,
    records: list[FigureRecord],
    log: Log,
) -> None:
    """The animated trips map: a busy test period, with the three worst +30 min windows forecast."""
    background, highlight = trips.select_windows(data, err_30_m=err_30_m)
    cases = predict_cases(data, highlight, forecasters, calibrators)
    tracks = trips.background_tracks(data, background)
    hl = trips.highlight_tracks(cases, models)
    try:
        trips.trips_html(tracks, hl, html_path)
    except ValueError as exc:
        log(f"trips map not written: {exc}")
        return
    log(f"{html_path} written")
    records.append(
        FigureRecord(
            html_path.name,
            "Animated map of one busy test period: a sample of "
            f"{len(background)} tracks, with the forecasts of {len(cases)} highlighted windows",
            "interactive HTML (folium, OpenStreetMap tiles); each dot is a vessel, one minute of "
            "data per step; the forecast starts at each highlighted window's anchor; windows: "
            + ", ".join(str(c["name"]) for c in cases),
        )
    )


def _skill_figures(
    ev: EvalOutputs,
    data: Mapping[str, np.ndarray],
    out: Path,
    records: list[FigureRecord],
    n_boot: int,
    log: Log,
) -> None:
    """Skill against CV: the hero figure and the by-segment small multiples (ADR 0031).

    The 95 % interval on the median skill is a vessel-cluster bootstrap over the per-window
    errors (``aistraj.viz.skill``), because skill.csv carries none for the median itself.
    """
    if ev.skill is None:
        log("skill.csv missing: skill figures skipped")
        return
    if not ev.errors or "cv" not in ev.errors:
        log("per_window_errors.npz with a cv reference missing: skill figures skipped")
        return
    table = skill.skill_with_ci(
        ev.skill,
        ev.errors,
        window_groups(data),
        np.asarray(data["mmsi"]),
        n_boot=n_boot,
        seed=0,
    )
    models = [m for m in _model_order(table["model"].astype(str).unique()) if m != "cv"]
    fig = skill.skill_vs_cv(table, models)
    _save(fig, out, "skill_vs_cv.png")
    records.append(
        FigureRecord(
            "skill_vs_cv.png",
            "Median skill against constant velocity at +10, +20 and +30 min, all test windows, "
            "95 % vessel-cluster bands; right panel: share of windows better than CV",
            "skill = 1 - err_model / err_cv per window; windows with CV error under 1 m "
            f"dropped; {n_boot} vessel-cluster draws",
        )
    )
    fig = skill.skill_vs_cv_by_segment(table, models)
    _save(fig, out, "skill_vs_cv_by_segment.png")
    records.append(
        FigureRecord(
            "skill_vs_cv_by_segment.png",
            "Median skill against CV by density bin, ship group and manoeuvre, with 95 % bands",
            "segments as in skill.csv; panel title gives the windows at +30 min",
        )
    )


def _spatial_figures(
    ev: EvalOutputs,
    data: Mapping[str, np.ndarray],
    out: Path,
    records: list[FigureRecord],
    best: str | None,
    log: Log,
) -> None:
    """Median +30 min error and skill against CV per grid cell, over the coastline (ADR 0031).

    Each window sits at its anchor. The error map is the best model's error; the skill map is
    the per-window skill of the same model against CV, with windows whose CV error is under 1 m
    dropped.
    """
    if best is None or not ev.errors or best not in ev.errors or "cv" not in ev.errors:
        log("per-window errors for the best model and cv missing: spatial maps skipped")
        return
    label = MODEL_LABELS.get(best, best)
    lat, lon = data["lat0"], data["lon0"]
    err = ev.errors[best][:, 2]
    fig = spatial.error_map(lat, lon, err, horizon_min=30, model_label=label)
    _save(fig, out, "error_map_30min.png")
    records.append(
        FigureRecord(
            "error_map_30min.png",
            f"Median +30 min displacement error of {label}, per 0.05 deg cell over the coastline",
            f"windows placed at the anchor; cells with at least {spatial.MIN_COUNT} windows",
        )
    )
    ref = ev.errors["cv"][:, 2]
    keep = ref >= SKILL_MIN_REF_M
    with np.errstate(divide="ignore", invalid="ignore"):
        skill_vals = np.where(keep, 1.0 - err / ref, np.nan)
    fig = spatial.skill_map(lat, lon, skill_vals, horizon_min=30, model_label=label)
    _save(fig, out, "skill_map_30min.png")
    records.append(
        FigureRecord(
            "skill_map_30min.png",
            f"Median +30 min skill of {label} against constant velocity, per 0.05 deg cell",
            f"skill = 1 - err_{best} / err_cv per window, CV error under 1 m dropped; "
            f"cells with at least {spatial.MIN_COUNT} windows; blue is better than CV",
        )
    )


def resolve_run_dirs(pattern: str, log: Log = print) -> list[Path]:
    """The finished run directories matched by ``pattern``, in figure model order.

    A directory whose name contains ``EXCLUDED_RUN_MARKER`` is skipped with one line: it is a
    separate VES-3 baseline that the published figures do not use. Within a model the order is
    by name, so ``v_gru_s0`` comes before ``v_lstm_s0`` and so on.
    """
    candidates: list[Path] = []
    for raw in glob.glob(pattern):
        path = Path(raw)
        if not path.is_dir():
            continue
        if EXCLUDED_RUN_MARKER in path.name:
            log(f"{path} skipped: a {EXCLUDED_RUN_MARKER} run is not in the published figures")
            continue
        candidates.append(path)
    return _finished(sorted(candidates, key=_model_run_key), log)


def _finished(dirs: Sequence[Path], log: Log) -> list[Path]:
    done: list[Path] = []
    for d in dirs:
        if not (d / "metrics.csv").is_file():
            continue
        if (d / "summary.json").is_file():
            done.append(d)
        else:
            log(f"{d.name} has no summary.json (still training?): not used")
    return done


def _model_run_key(d: Path) -> tuple[int, str]:
    """Sort key for ``v_<model>_s<seed>`` directories: the model's place in the figure order."""
    match = re.fullmatch(r"v_(.+)_s\d+", d.name)
    model = match.group(1) if match else d.name
    order = {k: i for i, k in enumerate(style.MODEL_KEYS)}
    return (order.get(model, len(order)), d.name)


def _runs_line(run_dirs: Sequence[Path], runs_glob: str | None) -> str:
    """The line that records the run glob and the runs it resolved to (in the README)."""
    glob_part = f"glob `{runs_glob}`, " if runs_glob else ""
    names = ", ".join(d.name for d in run_dirs) or "none"
    return f"Runs: {glob_part}{len(run_dirs)} finished: {names}."


def _forecasters(
    ev: EvalOutputs, run_dirs: Sequence[Path], log: Log
) -> tuple[Forecasters, dict[str, ConformalCalibrator]]:
    report = load_run_dirs(run_dirs)
    for message in report.messages:
        log(message)
    # The Kalman parameters that the evaluation fitted (meta.json) are the ones to use.
    kalman = KalmanCV.from_dict(ev.meta["kalman"]) if "kalman" in ev.meta else report.kalman
    forecasters = Forecasters(run_models=report.run_models, kalman=kalman, horizon=30)
    if not ev.calibrators:
        log("no calibrators/ in the results: case regions skipped")
    return forecasters, ev.calibrators


def _voyage_gif(
    data: Mapping[str, np.ndarray],
    forecasters: Forecasters,
    calibrators: Mapping[str, ConformalCalibrator],
    out: Path,
    models: Sequence[str],
    log: Log,
) -> tuple[str, str] | None:
    idx = pick_voyage(data)
    cases = predict_cases(data, idx, forecasters, calibrators)
    models = _drawable(cases, models)
    if not models:
        log("no model has regions for the voyage: GIF skipped")
        return None
    name = "case_voyage.gif"
    frames = len(cases)
    path = out / name
    for _ in range(4):
        animate.animate_cases(cases, path, fps=4, max_frames=frames, models=models)
        if path.stat().st_size < MAX_COMMITTED_BYTES:
            break
        frames = max(4, frames // 2)
        cases = cases[:: max(1, len(cases) // frames)][:frames]
        log(f"{name} above 1 MB, rebuilding with {len(cases)} frames")
    size = path.stat().st_size
    if size >= MAX_COMMITTED_BYTES:
        log(f"{name} is {size} bytes, above 1 MB: not committed")
        return None
    voyage = str(np.asarray(data["voyage_id"])[idx[0]])
    return name, f"{len(cases)} anchors of voyage {voyage}, every model in the case panels"


def _drawable(cases: Sequence[Mapping], models: Sequence[str]) -> list[str]:
    """The models that have a prediction and regions at 50 % and 90 % in every case.

    The animation and the folium map index the regions directly, so a model without a
    calibrator (for example Kalman in a results directory that has none) is left out.
    """
    return [
        key
        for key in models
        if all(
            key in case["predictions"] and {0.5, 0.9} <= set(case["predictions"][key]["thresholds"])
            for case in cases
        )
    ]


def _write_map(
    cases: Sequence[dict],
    models: Sequence[str],
    map_out: Path,
    log: Log,
    region_models: Sequence[str] | None = None,
) -> None:
    if not cases:
        return
    maps.forecast_map(cases, list(models), map_out, region_models=region_models)
    size = map_out.stat().st_size
    if size >= MAX_COMMITTED_BYTES:
        map_out.unlink()
        log(f"{map_out.name} is {size} bytes, above 1 MB: not written, not committed")
    else:
        log(f"{map_out} is {size} bytes")


def _table(records: Sequence[FigureRecord], out: Path) -> str:
    lines = ["| File | Size (KB) | What it shows | Notes |", "|---|---:|---|---|"]
    for rec in records:
        path = out / rec.file
        size = f"{path.stat().st_size / 1000:.0f}" if path.exists() else "not written"
        lines.append(f"| `{rec.file}` | {size} | {rec.title} | {rec.note} |")
    return "\n".join(lines)


AUTO_BEGIN = "<!-- BEGIN AUTO -->"
AUTO_END = "<!-- END AUTO -->"


def _size_text(path: Path) -> str:
    return f"{path.stat().st_size / 1000:.0f}" if path.exists() else "not written"


def _parse_table(inner: Sequence[str]) -> tuple[list[str], list[str]] | None:
    """The header cells and the rows (header line first) of the table in an auto block.

    None when the block has no table with a ``File`` and a ``Size (KB)`` column.
    """
    rows = [line for line in inner if line.lstrip().startswith("|")]
    if len(rows) < 2 or "-" not in rows[1] or set(rows[1].strip()) - set("|-: "):
        return None
    header = [cell.strip() for cell in rows[0].strip().strip("|").split("|")]
    if "File" not in header or "Size (KB)" not in header:
        return None
    return header, rows


def _file_name(parts: Sequence[str]) -> str | None:
    """The file name in the File cell of a table row split on ``|``, or None.

    The cell may hold the name in backticks (as the generator writes it) or bare, as a hand-edited
    README often has it. Both name the same file, so both must match the same record.
    """
    if len(parts) < 3:
        return None
    cell = parts[1].strip()
    if len(cell) >= 2 and cell[0] == cell[-1] == "`":
        cell = cell[1:-1]
    return cell or None


def _replace_cell_text(cell: str, text: str) -> str:
    """``cell`` with its text replaced by ``text`` and its padding kept."""
    if not cell.strip():
        return f" {text} "
    lead = cell[: len(cell) - len(cell.lstrip())]
    trail = cell[len(cell.rstrip()) :]
    return f"{lead}{text}{trail}"


def _merge_rows(
    header: Sequence[str], rows: Sequence[str], records: Sequence[FigureRecord], out: Path
) -> list[str]:
    """The table with this run's sizes written into its rows, and new rows for new files.

    Each existing row keeps every cell except Size, and a row this run did not write stays as it
    is. A file the table does not list yet gets a row at the end, filled from the record.
    """
    written = {rec.file: _size_text(out / rec.file) for rec in records}
    size_at = header.index("Size (KB)") + 1
    present: set[str] = set()
    merged = [rows[0], rows[1]]
    for row in rows[2:]:
        parts = row.split("|")
        if len(parts) - 2 != len(header):
            raise ValueError(
                f"README table row has {len(parts) - 2} cells, the header has {len(header)}: "
                f"{row.strip()}"
            )
        name = _file_name(parts)
        if name is not None:
            present.add(name)
        if name in written:
            parts[size_at] = _replace_cell_text(parts[size_at], written[name])
        merged.append("|".join(parts))
    for rec in records:
        if rec.file in present:
            continue
        values = {
            "File": f"`{rec.file}`",
            "Size (KB)": written[rec.file],
            "What it shows": rec.title,
            "Notes": rec.note,
        }
        merged.append("| " + " | ".join(values.get(h, "") for h in header) + " |")
        present.add(rec.file)
    return merged


def _auto_block(
    records: Sequence[FigureRecord],
    out: Path,
    runs_line: str,
    parsed: tuple[list[str], list[str]] | None = None,
    previous_runs: str = "",
) -> str:
    """The generated part of the README: the run line and the figure table, between markers.

    With ``parsed`` (the table already in the README) the rows are merged; without it the
    generator's table is written.
    """
    table = (
        _table(records, out).split("\n") if parsed is None else _merge_rows(*parsed, records, out)
    )
    runs = runs_line or previous_runs
    lines = [AUTO_BEGIN, ""]
    if runs:
        lines += [runs, ""]
    lines += table + [AUTO_END]
    return "\n".join(lines)


def _with_auto_block(
    existing: str,
    records: Sequence[FigureRecord],
    out: Path,
    runs_line: str,
) -> str:
    """Put the auto block into an existing README and leave every other byte as it was.

    With markers present, the table is merged row by row (see ``_merge_rows``) and the run line
    is updated; nothing outside the markers changes. Without markers, the block is appended after
    the existing text. A file with only one marker is refused, because replacing it would guess
    where the hand text ends.
    """
    begins, ends = existing.count(AUTO_BEGIN), existing.count(AUTO_END)
    if begins == 0 and ends == 0:
        block = _auto_block(records, out, runs_line)
        sep = "" if existing.endswith("\n") else "\n"
        return existing + sep + "\n## Figures\n\n" + block + "\n"
    if begins != 1 or ends != 1:
        raise ValueError(f"README has {begins} begin and {ends} end markers; expected one each")
    start = existing.index(AUTO_BEGIN)
    stop = existing.index(AUTO_END) + len(AUTO_END)
    if stop <= start:
        raise ValueError("README end marker comes before the begin marker")
    inner = existing[start + len(AUTO_BEGIN) : stop - len(AUTO_END)].split("\n")
    previous_runs = next((line for line in inner if line.startswith("Runs:")), "")
    block = _auto_block(records, out, runs_line, _parse_table(inner), previous_runs)
    return existing[:start] + block + existing[stop:]


def write_readme(
    out: Path,
    records: Sequence[FigureRecord],
    chosen: Sequence[CaseChoice],
    best: str,
    map_out: Path | None,
    command: str,
    notes: Sequence[str] = (),
    runs_line: str = "",
) -> Path:
    """Write ``README.md`` in ``out``, keeping any hand-written text outside the auto block.

    The figure table (and the run line above it) sits between ``AUTO_BEGIN`` and ``AUTO_END``.
    An existing README has only that span replaced; a README without markers gets the block
    appended; a new one is written in full.
    """
    path = out / "README.md"
    if path.exists():
        text = _with_auto_block(path.read_bytes().decode("utf-8"), records, out, runs_line)
        path.write_bytes(text.encode("utf-8"))
        return path
    block = _auto_block(records, out, runs_line)
    parts = [
        "# Report figures",
        "",
        "Figures are generated by `scripts/make_figures.py`. The text between the AUTO markers is",
        "rewritten on each run; the rest of the file is hand-written and kept.",
        "",
        "## Command",
        "",
        "```bash",
        command,
        "```",
        "",
        "Inputs: the `--results` directory (evaluation outputs), the `--runs-glob` run directories",
        "(training logs), and `test.npz` in `--data-dir` (case maps only, git-ignored).",
        "",
        "## Figures",
        "",
        block,
        "",
    ]
    if notes:
        parts += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    if chosen:
        parts += [
            "## Case windows",
            "",
            f"Ranked by the 30-min error of the best model at +30 min (`{best}`). The indices "
            "are rows of `test.npz`.",
            "",
            "| Case | Window index | Rule | Value | Error at +30 min (m) | Error percentile |",
            "|---|---:|---|---:|---:|---:|",
        ]
        for c in chosen:
            parts.append(
                f"| {c.name} | {c.index} | {c.rule} | {c.value:.2f} | {c.error_30_m:.0f} | "
                f"{c.error_pct:.0f} |"
            )
        parts.append("")
    if map_out is not None:
        parts += [
            "## Interactive map",
            "",
            f"`{map_out}` is written only if it is under 1 MB. If it is missing from the "
            "repository, it was too large and was not committed.",
            "",
        ]
    path.write_bytes("\n".join(parts).encode("utf-8"))
    return path


__all__ = [
    "CASE_NAMES",
    "CaseChoice",
    "EvalOutputs",
    "FigureRecord",
    "best_model_at_30",
    "build_report",
    "coverage_table",
    "load_eval_outputs",
    "pick_voyage",
    "predict_cases",
    "select_cases",
    "window_kinematics",
    "with_bootstrap_ci",
    "write_readme",
]
