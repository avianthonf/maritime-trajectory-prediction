"""Seed statistics: baselines without seeds are skipped, SDs use ddof 1 (VES-14)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from aistraj.eval.seeds import seed_summary


def _row(model: str, horizon: str, mean: float, median: float) -> dict[str, object]:
    return {"model": model, "horizon": horizon, "mean_err_m": mean, "median_err_m": median}


def _summary() -> pd.DataFrame:
    rows = [
        _row("stay_still", h, 3000.0 + k, 3100.0 + k) for k, h in enumerate(["10", "20", "30"])
    ]
    rows += [_row("cv", h, 340.0, 96.0) for h in ["10", "20", "30"]]
    for seed, (mean, median) in enumerate([(300.0, 100.0), (302.0, 101.0), (304.0, 103.0)]):
        rows += [_row(f"tcn_s{seed}", h, mean, median) for h in ["10", "20", "30"]]
    rows += [_row("tcn_s0", "ADE", 1.0, 1.0)]
    rows += [_row("gru_s0", h, 320.0, 110.0) for h in ["10", "20", "30"]]
    return pd.DataFrame(rows)


def test_models_without_seeds_are_skipped_not_an_error() -> None:
    out = seed_summary(_summary())
    assert set(out["arm"]) == {"gru", "tcn"}


def test_sd_is_sample_sd_over_seeds() -> None:
    out = seed_summary(_summary())
    tcn = out[(out["arm"] == "tcn") & (out["horizon_min"] == 10)].iloc[0]
    values = np.array([300.0, 302.0, 304.0])
    assert tcn["n_seeds"] == 3
    assert math.isclose(tcn["mean_err_m"], values.mean())
    assert math.isclose(tcn["mean_err_sd_m"], values.std(ddof=1))
    assert math.isclose(tcn["median_err_sd_m"], np.array([100.0, 101.0, 103.0]).std(ddof=1))


def test_single_seed_arm_has_nan_sd() -> None:
    out = seed_summary(_summary())
    gru = out[out["arm"] == "gru"]
    assert (gru["n_seeds"] == 1).all()
    assert gru["mean_err_sd_m"].isna().all()


def test_ade_and_fde_rows_are_not_used() -> None:
    out = seed_summary(_summary())
    tcn10 = out[(out["arm"] == "tcn") & (out["horizon_min"] == 10)].iloc[0]
    assert tcn10["n_seeds"] == 3
