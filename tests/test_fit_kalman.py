"""The default Kalman grids of scripts/fit_kalman.py must equal the grids of the stored fit.

runs/kalman_main/kalman.json (the fit behind the reported results) was written with the
q grid below and the r grid below. If these defaults drift, a re-run of the script no
longer reproduces the reported q and r.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fit_kalman.py"

STORED_Q_GRID = [
    0.0001,
    0.0003727593720314938,
    0.0013894954943731374,
    0.005179474679231213,
    0.019306977288832496,
    0.07196856730011514,
    0.2682695795279725,
    1.0,
]
STORED_R_GRID = [
    0.01,
    0.056234132519034905,
    0.31622776601683794,
    1.7782794100389228,
    10.0,
    56.23413251903491,
    316.2277660168379,
    1778.2794100389228,
    10000.0,
]


def _load_script():
    spec = importlib.util.spec_from_file_location("fit_kalman", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_q_grid_equals_stored_fit() -> None:
    module = _load_script()
    np.testing.assert_allclose(module.Q_GRID, STORED_Q_GRID, rtol=0, atol=1e-9)
    np.testing.assert_allclose(module.Q_GRID, np.logspace(-4, 0, 8), rtol=0, atol=1e-9)


def test_default_r_grid_equals_stored_fit() -> None:
    module = _load_script()
    np.testing.assert_allclose(module.R_GRID, STORED_R_GRID, rtol=0, atol=1e-9)
    np.testing.assert_allclose(module.R_GRID, np.logspace(-2, 4, 9), rtol=0, atol=1e-9)
