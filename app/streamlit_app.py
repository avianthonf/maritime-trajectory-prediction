"""Streamlit demo: predicted vessel tracks with uncertainty, on the CPU.

Run it from the repository root (see ``app/README.md``)::

    uv run streamlit run app/streamlit_app.py

Environment variables (all optional):

* ``AISTRAJ_DATA``: a ``test.npz`` to show. Default: the processed test set, then
  ``data/sample/test.npz``.
* ``AISTRAJ_RUNS``: comma-separated run directories. Each may hold ``best.pt`` (a run model)
  and ``kalman.json`` (Kalman parameters). Missing or broken ones are reported and skipped.
* ``AISTRAJ_CALIB``: a JSON file of ``{model_key: ConformalCalibrator.to_dict()}``. Models not
  listed are calibrated on ``calib.npz`` next to the test set.
* ``AISTRAJ_THREADS``: torch threads for inference (default 1, to leave the CPU free).

The page only lays things out. The logic lives in ``aistraj.viz.demo``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import torch
from streamlit_folium import st_folium

from aistraj.viz import demo
from aistraj.viz.maps import build_forecast_map
from aistraj.viz.style import MODEL_LABELS

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_TEST = Path(
    "/home/user/maritime-trajectory-prediction/data/processed/b8df54efb1b3/main/test.npz"
)
SAMPLE_TEST = REPO_ROOT / "data" / "sample" / "test.npz"
DEFAULT_MODELS = demo.BASELINE_KEYS


def _data_path() -> Path | None:
    env = os.environ.get("AISTRAJ_DATA")
    if env:
        return Path(env)
    for candidate in (PROCESSED_TEST, SAMPLE_TEST):
        if candidate.is_file():
            return candidate
    return None


@st.cache_data(show_spinner="Loading the test set")
def _load_test(path: str) -> dict[str, Any]:
    return demo.load_test_set(path)


@st.cache_resource(show_spinner="Loading models and fitting regions")
def _forecasters_and_calibrators(
    data_dir: str, run_text: str, calib_json: str
) -> tuple[demo.Forecasters, demo.LoadReport, dict[str, Any], list[str]]:
    report = demo.load_run_dirs(demo.parse_run_dirs(run_text))
    forecasters = demo.Forecasters(report.run_models, report.kalman)
    messages = list(report.messages)
    given = demo.load_calibrators(calib_json) if calib_json else {}
    calib_file = Path(data_dir) / "calib.npz"
    calib = demo.load_test_set(calib_file) if calib_file.is_file() else None
    if calib is None:
        messages.append(f"{calib_file} not found: models without a calibrator get no regions")
    calibrators: dict[str, Any] = {}
    for key in forecasters.keys:
        if key in given:
            calibrators[key] = given[key]
        elif calib is not None:
            calibrators[key] = demo.fit_calibrator(forecasters, key, calib)
    return forecasters, report, calibrators, messages


def _sidebar(data: dict[str, Any]) -> int | None:
    """The window to show, from the sidebar choices. None when no window matches."""
    st.sidebar.header("Window")
    n = len(data["sog0"])
    mode = st.sidebar.radio("Choose a window", ["By index", "Random"], horizontal=True)
    if mode == "By index":
        return int(st.sidebar.number_input("Window index", 0, n - 1, 0, step=1))
    groups = sorted({str(g) for g in data["ship_group"]})
    group = st.sidebar.selectbox("Ship group", ["any", *groups])
    band = st.sidebar.selectbox("Speed band", ["any", *demo.SPEED_BANDS_KN])
    seed = int(st.sidebar.number_input("Seed", 0, 10_000_000, 0, step=1))
    criteria = {
        "ship_group": None if group == "any" else group,
        "speed_band_name": None if band == "any" else band,
    }
    try:
        index = demo.pick_window(data, seed=seed, **criteria)
    except ValueError as exc:
        st.sidebar.error(str(exc))
        return None
    matching = len(demo.candidate_windows(data, **criteria))
    st.sidebar.caption(f"{matching} windows match. Window {index} was drawn with seed {seed}.")
    return index


def main() -> None:
    torch.set_num_threads(int(os.environ.get("AISTRAJ_THREADS", "1")))
    st.title("Vessel trajectory forecasts")
    data_file = _data_path()
    if data_file is None or not data_file.is_file():
        st.error("No test set found. Set AISTRAJ_DATA to a test.npz file.")
        st.stop()
    data = _load_test(str(data_file))
    run_text = os.environ.get("AISTRAJ_RUNS", "")
    calib_json = os.environ.get("AISTRAJ_CALIB", "")
    forecasters, report, calibrators, messages = _forecasters_and_calibrators(
        str(data_file.parent), run_text, calib_json
    )
    keys = forecasters.keys

    index = _sidebar(data)
    st.sidebar.header("Models")
    chosen = st.sidebar.multiselect(
        "Models to show",
        list(keys),
        default=[key for key in DEFAULT_MODELS if key in keys],
        format_func=lambda key: MODEL_LABELS.get(key, key),
    )

    with st.expander("Model loading and data", expanded=bool(messages)):
        st.write(f"Test set: `{data_file}` ({len(data['sog0'])} windows)")
        st.write(f"Kalman parameters: {report.kalman_source}")
        st.write("Models: " + ", ".join(MODEL_LABELS.get(k, k) for k in keys))
        for message in messages:
            st.warning(message)

    if index is None:
        st.info("No window matches the filters. Change the ship group or speed band.")
        return
    if not chosen:
        st.info("Choose at least one model in the sidebar.")
        return

    st.subheader(demo.window_label(data, index))
    st.caption(
        "History in grey, truth in black, one line per model. Shaded areas are the 50 % and "
        "90 % conformal regions at +10, +20 and +30 minutes, where a model has a calibrator."
    )
    window = demo.subset(data, [index])
    batches = {key: forecasters.predict(key, window) for key in chosen}
    case = demo.build_case(data, index, batches, calibrators)
    folium_map = build_forecast_map([case], chosen)
    st_folium(folium_map, height=560, use_container_width=True, returned_objects=[])

    st.subheader("Displacement error at each horizon")
    rows = []
    errors = demo.case_errors(case)
    for key in chosen:
        row = {"Model": MODEL_LABELS.get(key, key)}
        for horizon in (10, 20, 30):
            row[f"+{horizon} min (m)"] = round(errors[key][horizon])
        row["Inference (ms per window)"] = round(batches[key].ms_per_window, 2)
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True)


main()
