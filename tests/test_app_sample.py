"""The demo app runs on the quickstart sample with baselines only (no browser, no checkpoint).

Streamlit's AppTest runs ``app/streamlit_app.py`` in-process. The test set is written to a
temporary directory, so the test does not depend on ``make quickstart`` having been run. The
run model is not loaded (``AISTRAJ_RUNS`` is empty), so no committed or trained checkpoint is
needed. The GRU path is covered by ``tests/test_quickstart.py``.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from aistraj.data.windows import save_windows_npz

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"
SAMPLE = ROOT / "data" / "sample" / "ais_sample.csv"


def _sample_arrays() -> dict:
    spec = importlib.util.spec_from_file_location(
        "quickstart_for_app", ROOT / "scripts" / "quickstart.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.sample_windows(SAMPLE)


@pytest.fixture
def sample_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    arrays = _sample_arrays()
    save_windows_npz(str(tmp_path / "test.npz"), arrays)
    save_windows_npz(str(tmp_path / "calib.npz"), arrays)
    (tmp_path / "meta.json").write_text(json.dumps({"demo_only": True}), encoding="utf-8")
    monkeypatch.setenv("AISTRAJ_DATA", str(tmp_path / "test.npz"))
    monkeypatch.setenv("AISTRAJ_RUNS", "")  # baselines only: no run model is loaded
    return tmp_path


def test_app_shows_baselines_and_demo_warning_on_the_sample(sample_data: Path) -> None:
    at = AppTest.from_file(str(APP), default_timeout=300).run()
    assert not at.exception
    assert any("Demo data" in w.value for w in at.warning)
    table = at.dataframe[0].value
    assert "Stay still" in set(table["Model"])
    assert "GRU seq2seq" not in set(table["Model"])


def test_app_explains_when_no_test_set_exists(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AISTRAJ_DATA", str(tmp_path / "missing.npz"))
    at = AppTest.from_file(str(APP), default_timeout=300).run()
    assert not at.exception
    assert any("make quickstart" in e.value for e in at.error)
