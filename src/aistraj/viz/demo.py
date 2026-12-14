"""Helpers for the demo app: window selection, model loading and forecasts on a map.

The Streamlit app in ``app/`` keeps only the layout. Everything here can be tested without a
browser and does not import Streamlit. It covers:

* picking one window from a test set, by index or at random within a ship group or speed band;
* loading the run models and ``kalman.json`` files that exist, and reporting the ones that do
  not, so the app still runs with the baselines alone;
* the baseline and run-model forecasts, in the heading frame and then in (lat, lon);
* split conformal regions per model, fitted on a calibration subsample;
* the displacement error at +10, +20 and +30 minutes.

Conventions are those of ``aistraj.data.windows`` and ``aistraj.viz.maps``. A forecast is
(T, 2) in metres in the heading frame (x along the anchor course ``cog0``). It is converted
to (lat, lon) with the anchor ``lat0, lon0``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from torch import nn

from aistraj.eval.conformal import ConformalCalibrator
from aistraj.eval.metrics import LEVELS
from aistraj.geo import from_heading_frame, haversine_m, local_to_latlon
from aistraj.models.baselines import (
    KalmanCV,
    Prediction,
    constant_turn_rate,
    constant_velocity,
    stay_still,
)
from aistraj.models.seq2seq import RNNSeq2Seq
from aistraj.models.tcn import TCNForecaster
from aistraj.models.transformer import TransformerForecaster
from aistraj.train.loop import load_model
from aistraj.train.predict import predict as predict_model
from aistraj.viz.maps import HORIZON_STEPS

__all__ = [
    "BASELINE_KEYS",
    "SPEED_BANDS_KN",
    "BatchForecast",
    "Forecasters",
    "LoadReport",
    "build_case",
    "candidate_windows",
    "case_errors",
    "fit_calibrator",
    "horizon_errors_m",
    "load_calibrators",
    "load_run_dirs",
    "load_test_set",
    "model_family",
    "parse_run_dirs",
    "pick_window",
    "speed_band",
    "subset",
    "to_latlon",
    "window_label",
]

BASELINE_KEYS: tuple[str, ...] = ("stay_still", "cv", "ctrv", "kalman")
# Speed bands on SOG in knots, half-open [low, high). Used to pick windows for the demo.
SPEED_BANDS_KN: dict[str, tuple[float, float]] = {
    "slow": (0.0, 5.0),
    "medium": (5.0, 12.0),
    "fast": (12.0, float("inf")),
}
_NEEDED_KEYS: tuple[str, ...] = ("X_seq", "X_static", "Y_cv", "Y", "sog0")
_CALIB_SUBSAMPLE = 2000


# -- data and window selection ---------------------------------------------------


def load_test_set(path: str | Path) -> dict[str, np.ndarray]:
    """Read every array of a ``test.npz`` (or ``calib.npz``) written by ``make_windows``."""
    with np.load(Path(path), allow_pickle=False) as npz:
        return {key: npz[key] for key in npz.files}


def speed_band(sog_kn: float) -> str:
    """The name of the speed band that ``sog_kn`` (knots) falls in."""
    for name, (low, high) in SPEED_BANDS_KN.items():
        if low <= sog_kn < high:
            return name
    raise ValueError(f"speed {sog_kn} kn is outside every speed band")


def candidate_windows(
    data: Mapping[str, np.ndarray],
    ship_group: str | None = None,
    speed_band_name: str | None = None,
) -> np.ndarray:
    """Indices of the windows in ``data`` that match the ship group and speed band.

    ``None`` means "any". Raises ``ValueError`` for an unknown speed band name.
    """
    n = len(np.asarray(data["sog0"]))
    keep = np.ones(n, dtype=bool)
    if ship_group is not None:
        keep &= np.asarray(data["ship_group"]).astype(str) == ship_group
    if speed_band_name is not None:
        if speed_band_name not in SPEED_BANDS_KN:
            raise ValueError(f"unknown speed band {speed_band_name!r}")
        low, high = SPEED_BANDS_KN[speed_band_name]
        sog = np.asarray(data["sog0"], dtype=np.float64)
        keep &= (sog >= low) & (sog < high)
    return np.flatnonzero(keep)


def pick_window(
    data: Mapping[str, np.ndarray],
    seed: int = 0,
    index: int | None = None,
    ship_group: str | None = None,
    speed_band_name: str | None = None,
) -> int:
    """Choose one window index.

    With ``index`` the window is that one (IndexError if out of range). Otherwise a window is
    drawn at random with ``seed`` from the candidates that match ``ship_group`` and
    ``speed_band_name``. ValueError if no window matches.
    """
    n = len(np.asarray(data["sog0"]))
    if index is not None:
        if not 0 <= int(index) < n:
            raise IndexError(f"window index {index} is outside 0..{n - 1}")
        return int(index)
    candidates = candidate_windows(data, ship_group, speed_band_name)
    if candidates.size == 0:
        raise ValueError(f"no window matches ship group {ship_group!r}, band {speed_band_name!r}")
    return int(np.random.default_rng(seed).choice(candidates))


def window_label(data: Mapping[str, np.ndarray], index: int) -> str:
    """A short, human-readable label for a window: MMSI, ship group and anchor time (UTC)."""
    stamp = np.datetime64(int(data["t0"][index]), "ns")
    when = np.datetime_as_string(stamp, unit="m")
    group = str(np.asarray(data["ship_group"])[index])
    return f"MMSI {int(data['mmsi'][index])} ({group}), {when} UTC"


def subset(data: Mapping[str, np.ndarray], idx: np.ndarray | Sequence[int]) -> dict[str, Any]:
    """The arrays the forecasters need, restricted to the windows ``idx``."""
    rows = np.asarray(idx, dtype=np.intp)
    return {key: np.asarray(data[key])[rows] for key in _NEEDED_KEYS}


# -- loading models ----------------------------------------------------------------


def parse_run_dirs(text: str | None) -> list[str]:
    """Split a comma-separated list of run directories, dropping blanks."""
    if not text:
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def model_family(model: nn.Module) -> str | None:
    """The model key used in the plots, or None for an architecture the plots do not draw.

    Keys: ``gru``, ``lstm`` (RNN seq2seq with a Gaussian head), ``gru_mdn`` (GRU seq2seq with a
    mixture head), ``transformer`` and ``tcn``. An LSTM with a mixture head has no key and is
    reported as unknown, so the plots never meet a key without a colour and a label.
    """
    if isinstance(model, TransformerForecaster):
        return "transformer"
    if isinstance(model, TCNForecaster):
        return "tcn"
    if isinstance(model, RNNSeq2Seq):
        if model.cell == "gru" and model.head_kind == "mdn":
            return "gru_mdn"
        if model.cell in ("gru", "lstm") and model.head_kind == "gaussian":
            return str(model.cell)
    return None


@dataclass
class LoadReport:
    """What ``load_run_dirs`` found: the run models, a Kalman filter and any problems."""

    run_models: dict[str, nn.Module] = field(default_factory=dict)
    kalman: KalmanCV | None = None
    kalman_source: str = "fit-free default (q = 0.01, r = 100 m^2)"
    messages: list[str] = field(default_factory=list)


def load_run_dirs(run_dirs: Iterable[str | Path]) -> LoadReport:
    """Load every usable run directory and record a message for each one that is not.

    A directory contributes a run model when it has a readable ``best.pt`` whose architecture
    is known. It contributes the Kalman parameters when it has a ``kalman.json`` (the first
    one found is used). A directory that cannot be used never raises: its problem is appended
    to ``messages`` and the others still load. Two run directories with the same architecture
    keep the first, and the second is reported.
    """
    report = LoadReport()
    for raw in run_dirs:
        run_dir = Path(raw)
        if not run_dir.is_dir():
            report.messages.append(f"{run_dir}: not a directory, skipped")
            continue
        kalman_file = run_dir / "kalman.json"
        has_kalman = kalman_file.is_file()
        if has_kalman and report.kalman is None:
            try:
                report.kalman = KalmanCV.from_dict(json.loads(kalman_file.read_text()))
                report.kalman_source = str(kalman_file)
            except (OSError, ValueError, KeyError) as exc:
                report.messages.append(f"{kalman_file}: {_describe(exc)}, using the default")
        if not (run_dir / "best.pt").is_file():
            if not has_kalman:
                report.messages.append(f"{run_dir}: no best.pt or kalman.json, skipped")
            continue
        try:
            model = load_model(run_dir, which="best", device="cpu")
        except Exception as exc:  # a broken checkpoint must not stop the app
            report.messages.append(f"{run_dir}: could not load best.pt ({_describe(exc)})")
            continue
        family = model_family(model)
        if family is None:
            report.messages.append(f"{run_dir}: unknown architecture, skipped")
        elif family in report.run_models:
            report.messages.append(f"{run_dir}: a {family} model is already loaded, skipped")
        else:
            report.run_models[family] = model
    return report


def load_calibrators(path: str | Path) -> dict[str, ConformalCalibrator]:
    """Read calibrators from a JSON file of ``{model_key: ConformalCalibrator.to_dict()}``."""
    data = json.loads(Path(path).read_text())
    return {key: ConformalCalibrator.from_dict(value) for key, value in data.items()}


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


# -- forecasts -------------------------------------------------------------------


@dataclass
class BatchForecast:
    """Forecasts for a batch of windows, in the heading frame.

    ``mu`` is (N, T, 2) in metres. ``cov`` is (N, T, 2, 2) in m^2, or None for a point
    forecaster. ``ms_per_window`` is the mean inference time per window.
    """

    mu: np.ndarray
    cov: np.ndarray | None
    ms_per_window: float


class Forecasters:
    """The forecasters the app can run: the four baselines plus any loaded run models."""

    def __init__(
        self,
        run_models: Mapping[str, nn.Module] | None = None,
        kalman: KalmanCV | None = None,
        horizon: int = 30,
    ) -> None:
        self.run_models: dict[str, nn.Module] = dict(run_models or {})
        self.kalman = kalman if kalman is not None else KalmanCV()
        self.horizon = int(horizon)

    @property
    def keys(self) -> tuple[str, ...]:
        """Every model key this object can predict, baselines first."""
        return BASELINE_KEYS + tuple(self.run_models)

    def predict(self, key: str, data: Mapping[str, Any]) -> BatchForecast:
        """Forecast every window in ``data`` (a dict from ``subset`` or a loaded set)."""
        if key not in self.keys:
            raise KeyError(f"model {key!r} is not available")
        n = len(np.asarray(data["X_seq"]))
        start = time.perf_counter()
        if key in self.run_models:
            pred, _ = predict_model(self.run_models[key], data, batch_size=512, device="cpu")
        else:
            pred = self._baseline(key, data)
        elapsed = time.perf_counter() - start
        return BatchForecast(
            mu=np.asarray(pred.mu, dtype=np.float64),
            cov=None if pred.cov is None else np.asarray(pred.cov, dtype=np.float64),
            ms_per_window=1000.0 * elapsed / max(n, 1),
        )

    def _baseline(self, key: str, data: Mapping[str, Any]) -> Prediction:
        X_seq = np.asarray(data["X_seq"], dtype=np.float64)
        sog0 = np.asarray(data["sog0"], dtype=np.float64)
        if key == "stay_still":
            return stay_still(X_seq, T=self.horizon)
        if key == "cv":
            return constant_velocity(X_seq, sog0, T=self.horizon)
        if key == "ctrv":
            return constant_turn_rate(X_seq, sog0, T=self.horizon)
        return self.kalman.predict(X_seq, T=self.horizon)


def fit_calibrator(
    forecasters: Forecasters,
    key: str,
    calib: Mapping[str, np.ndarray],
    max_windows: int = _CALIB_SUBSAMPLE,
    seed: int = 0,
) -> ConformalCalibrator:
    """Fit split conformal regions for ``key`` on a random subsample of ``calib``.

    The subsample keeps the run fast on a laptop CPU. The conformal thresholds are still valid
    because the calibration windows are disjoint from the test vessels (ADR 0008, ADR 0012).
    """
    n = len(np.asarray(calib["Y"]))
    if n == 0:
        raise ValueError("the calibration set is empty")
    size = min(n, max_windows)
    idx = np.sort(np.random.default_rng(seed).choice(n, size=size, replace=False))
    sub = subset(calib, idx)
    batch = forecasters.predict(key, sub)
    return ConformalCalibrator(levels=LEVELS).fit(batch.mu, batch.cov, sub["Y"])


# -- geometry and errors ---------------------------------------------------------


def to_latlon(
    mu_xy: np.ndarray, lat0: float, lon0: float, cog0_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Map a (T, 2) heading-frame track to (lat, lon) degrees around the anchor."""
    mu = np.asarray(mu_xy, dtype=np.float64)
    east, north = from_heading_frame(mu[:, 0], mu[:, 1], cog0_deg)
    lat, lon = local_to_latlon(east, north, lat0, lon0)
    return np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)


def build_case(
    data: Mapping[str, np.ndarray],
    index: int,
    batches: Mapping[str, BatchForecast],
    calibrators: Mapping[str, ConformalCalibrator] | None = None,
) -> dict[str, Any]:
    """The case dict that ``aistraj.viz.maps.build_forecast_map`` expects, for one window.

    ``index`` picks the window's metadata (anchor, history, truth) from ``data``. ``batches``
    maps each model key to its forecast of that same window, with shape (1, T, 2), so the
    app only runs each model on the one window it shows. A model without a calibrator gets
    no regions.
    """
    calibrators = calibrators or {}
    lat0 = float(data["lat0"][index])
    lon0 = float(data["lon0"][index])
    cog0 = float(data["cog0"][index])
    predictions: dict[str, dict[str, Any]] = {}
    for key, batch in batches.items():
        mu = batch.mu[0]
        cov = None if batch.cov is None else batch.cov[0]
        lat, lon = to_latlon(mu, lat0, lon0, cog0)
        thresholds = calibrators[key].regions(mu, cov) if key in calibrators else {}
        predictions[key] = {"lat": lat, "lon": lon, "cov": cov, "thresholds": thresholds}
    return {
        "name": window_label(data, index),
        "t0_ns": int(data["t0"][index]),
        "hist_lat": np.asarray(data["hist_lat"][index], dtype=np.float64),
        "hist_lon": np.asarray(data["hist_lon"][index], dtype=np.float64),
        "truth_lat": np.asarray(data["future_lat"][index], dtype=np.float64),
        "truth_lon": np.asarray(data["future_lon"][index], dtype=np.float64),
        "cog0": cog0,
        "predictions": predictions,
    }


def horizon_errors_m(
    pred_lat: np.ndarray, pred_lon: np.ndarray, true_lat: np.ndarray, true_lon: np.ndarray
) -> dict[int, float]:
    """Great-circle error in metres at +10, +20 and +30 minutes (keys are the minutes)."""
    return {
        horizon: float(haversine_m(pred_lat[s], pred_lon[s], true_lat[s], true_lon[s]))
        for horizon, s in HORIZON_STEPS.items()
    }


def case_errors(case: Mapping[str, Any]) -> dict[str, dict[int, float]]:
    """Horizon errors in metres for every model in a case from ``build_case``."""
    return {
        key: horizon_errors_m(pred["lat"], pred["lon"], case["truth_lat"], case["truth_lon"])
        for key, pred in case["predictions"].items()
    }
