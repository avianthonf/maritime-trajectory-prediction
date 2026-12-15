"""Tests for the split-integrity sensitivities (VES-26) on tiny synthetic inputs.

The slow test at the end reads the real build and the committed evaluation. It is skipped
when those files are not present.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aistraj.eval import split_sensitivity as ss
from aistraj.geo import haversine_m, local_to_latlon

ORIGIN = (56.5, 11.65)
KN = 0.514444


def _track_from_offsets(
    lat0: float, lon0: float, east: np.ndarray, north: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Lat/lon of a track given as metre offsets from one anchor, shape (30,)."""
    lat, lon = local_to_latlon(east, north, lat0, lon0)
    return np.asarray(lat), np.asarray(lon)


def _straight_offsets(speed_m_per_step: float = 11.0) -> tuple[np.ndarray, np.ndarray]:
    steps = np.arange(1, 31, dtype=np.float64)
    return np.zeros(30), speed_m_per_step * steps  # due north


# ---------------------------------------------------------------------------------------------
# 1. IMO twins
# ---------------------------------------------------------------------------------------------


def _pairs(rows: list[tuple[int, str | None]]) -> pd.DataFrame:
    raw = pd.DataFrame(rows, columns=["mmsi", "imo"])
    raw["imo"] = ss.normalise_imo(raw["imo"])
    return raw.dropna(subset=["imo"]).reset_index(drop=True)


def test_imo_twin_detected_across_splits_only() -> None:
    pairs = _pairs(
        [
            (1001, "9000001"),  # test, shares IMO with train MMSI 1002: twin
            (1002, "9000001"),
            (1009, "9000003"),  # test, shares IMO with val_es MMSI 1010: twin
            (1010, "9000003"),
            (1007, "9000002"),  # two test MMSIs only: not a cross-split twin
            (1008, "9000002"),
        ]
    )
    split_mmsi = {
        "train": np.array([1002], dtype=np.int64),
        "val_es": np.array([1010], dtype=np.int64),
        "calib": np.array([], dtype=np.int64),
        "test": np.array([1001, 1007, 1008, 1009], dtype=np.int64),
    }
    twins = ss.imo_twins(pairs, split_mmsi)
    assert twins["mmsi"].tolist() == [1001, 1009]
    assert twins.loc[twins["mmsi"] == 1001, "reference_mmsi"].item() == "1002"


def test_unknown_and_zero_imo_are_ignored() -> None:
    pairs = _pairs(
        [
            (2001, "Unknown"),  # test
            (2002, "Unknown"),  # train: shared placeholder is not an identity
            (2003, "0"),  # test
            (2004, "0"),  # calib
            (2005, " "),  # test, blank after strip: dropped
            (2006, "none"),  # train: placeholder
            (2007, "nan"),  # test
            (2008, "NULL"),  # calib: placeholder in upper case
        ]
    )
    split_mmsi = {
        "train": np.array([2002, 2006], dtype=np.int64),
        "val_es": np.array([], dtype=np.int64),
        "calib": np.array([2004, 2008], dtype=np.int64),
        "test": np.array([2001, 2003, 2005, 2007], dtype=np.int64),
    }
    assert ss.imo_twins(pairs, split_mmsi).empty


def test_imo_is_stripped_before_matching() -> None:
    pairs = _pairs([(3001, " 9000009 "), (3002, "9000009")])
    split_mmsi = {
        "train": np.array([3002], dtype=np.int64),
        "val_es": np.array([], dtype=np.int64),
        "calib": np.array([], dtype=np.int64),
        "test": np.array([3001], dtype=np.int64),
    }
    assert ss.imo_twins(pairs, split_mmsi)["mmsi"].tolist() == [3001]


def test_imo_twin_table_drops_only_twin_windows() -> None:
    test_mmsi = np.array([1, 2, 2, 3])
    err = {m: np.tile(np.array([[10.0, 20.0, 30.0]]), (4, 1)) for m in ss.MODELS}
    err["cv"] = np.array([[1.0, 1.0, 1.0], [5.0, 5.0, 5.0], [5.0, 5.0, 5.0], [9.0, 9.0, 9.0]])
    df = ss.imo_twin_table(err, test_mmsi, [2], "2")
    full = df[(df["subset"] == "full_test") & (df["model"] == "cv") & (df["horizon_min"] == 10)]
    keep = df[
        (df["subset"] == "without_imo_twins") & (df["model"] == "cv") & (df["horizon_min"] == 10)
    ]
    assert full["median_m"].item() == 5.0
    assert keep["n_windows"].item() == 2
    assert keep["n_dropped_windows"].item() == 2
    assert keep["median_change_m"].item() == 0.0
    assert keep["twin_mmsi"].item() == "2"


# ---------------------------------------------------------------------------------------------
# 2. Shared routes
# ---------------------------------------------------------------------------------------------


def _route(lat0_lon0: tuple[float, float], offset_e: float = 0.0, offset_n: float = 0.0):
    """A 30-minute northbound track, shifted by a constant east/north offset (metres)."""
    lat0, lon0 = lat0_lon0
    e, n = _straight_offsets()
    lat, lon = _track_from_offsets(lat0, lon0, e + offset_e, n + offset_n)
    return lat0, lon0, lat, lon


def _anchor_shift(anchor: tuple[float, float], east_m: float, north_m: float):
    lat, lon = local_to_latlon(east_m, north_m, anchor[0], anchor[1])
    return float(lat), float(lon)


def test_route_duplicate_with_known_pair() -> None:
    base_anchor = (56.5, 11.65)
    # The train window: anchor at the origin, straight northbound track.
    t_lat0, t_lon0, t_lat, t_lon = _route(base_anchor)
    train = ss.route_vectors(
        np.array([t_lat0]), np.array([t_lon0]), t_lat[None, :], t_lon[None, :], ORIGIN
    )

    cases = {
        # Anchor 100 m east, same track: shares the route.
        "near_same_track": (_anchor_shift(base_anchor, 100.0, 0.0), 0.0, 0.0),
        # Anchor 5 km away, same track: too far.
        "far_same_track": (_anchor_shift(base_anchor, 5000.0, 0.0), 0.0, 0.0),
        # Same anchor, track shifted 1 km east: RMS 1000 m, too far.
        "same_anchor_off_track": (base_anchor, 1000.0, 0.0),
        # Anchor 500 m away, track shifted 200 m east: RMS 200 m, shares the route.
        "moderate_both": (_anchor_shift(base_anchor, 500.0, 0.0), 200.0, 0.0),
    }
    query_rows = []
    for name, (anchor, off_e, off_n) in cases.items():
        q_lat0, q_lon0, q_lat, q_lon = _route(anchor, off_e, off_n)
        query_rows.append((name, q_lat0, q_lon0, q_lat, q_lon))
    query = ss.route_vectors(
        np.array([r[1] for r in query_rows]),
        np.array([r[2] for r in query_rows]),
        np.stack([r[3] for r in query_rows]),
        np.stack([r[4] for r in query_rows]),
        ORIGIN,
    )
    flag, n_cand = ss.route_duplicate_flags(train, query)
    got = dict(zip([r[0] for r in query_rows], flag.tolist(), strict=True))
    assert got == {
        "near_same_track": True,
        "far_same_track": False,
        "same_anchor_off_track": False,
        "moderate_both": True,
    }
    # The 1 km anchor test also excludes the far window from the candidate count.
    assert n_cand.tolist()[1] == 0


def test_route_duplicate_matches_brute_force_on_random_windows() -> None:
    rng = np.random.default_rng(0)
    n_tr, n_q = 300, 60
    lat_tr = 56.0 + rng.uniform(0, 0.3, n_tr)
    lon_tr = 11.0 + rng.uniform(0, 0.3, n_tr)
    heading = rng.uniform(0, 2 * np.pi, n_tr)
    steps = np.arange(1, 31)
    fe = np.outer(np.cos(heading), steps) * 11.0
    fn = np.outer(np.sin(heading), steps) * 11.0
    f_lat, f_lon = local_to_latlon(fe, fn, lat_tr[:, None], lon_tr[:, None])
    train = ss.route_vectors(lat_tr, lon_tr, f_lat, f_lon, ORIGIN)

    lat_q = 56.0 + rng.uniform(0, 0.3, n_q)
    lon_q = 11.0 + rng.uniform(0, 0.3, n_q)
    qh = rng.uniform(0, 2 * np.pi, n_q)
    qe = np.outer(np.cos(qh), steps) * 11.0
    qn = np.outer(np.sin(qh), steps) * 11.0
    q_lat, q_lon = local_to_latlon(qe, qn, lat_q[:, None], lon_q[:, None])
    query = ss.route_vectors(lat_q, lon_q, q_lat, q_lon, ORIGIN)

    flag, _ = ss.route_duplicate_flags(train, query, chunk=17)
    # Brute force over every pair, with the same exact conditions.
    de = query[:, None, 0] - train[None, :, 0]
    dn = query[:, None, 1] - train[None, :, 1]
    d_anchor = np.hypot(de, dn)
    off_q = query[:, None, 2:].reshape(n_q, 1, 2, 6)
    off_t = train[None, :, 2:].reshape(1, n_tr, 2, 6)
    track_msq = ((off_q - off_t) ** 2).sum(axis=2).mean(axis=2)
    brute = ((d_anchor <= ss.ROUTE_ANCHOR_M) & (track_msq <= ss.ROUTE_RMS_M**2)).any(axis=1)
    assert np.array_equal(flag, brute)


# ---------------------------------------------------------------------------------------------
# 3. Causal anchor
# ---------------------------------------------------------------------------------------------


def _fixes(rows: list[tuple[int, int, float, float, float, float]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["mmsi", "ts", "lat", "lon", "sog", "cog"])
    return df.sort_values(["ts", "mmsi"]).reset_index(drop=True)


SEC = 1_000_000_000


def test_causal_anchor_uses_last_fix_at_or_before_t0() -> None:
    fixes = _fixes(
        [
            (7, 0 * SEC, 56.5, 11.6, 10.0, 90.0),
            (7, 60 * SEC, 56.5, 11.61, 10.0, 90.0),
            (7, 120 * SEC, 56.5, 11.62, 10.0, 90.0),
        ]
    )
    t0 = np.array([90 * SEC, 120 * SEC, 0 * SEC - 1])  # between fixes, exactly on a fix, before all
    out = ss.causal_anchor(fixes, np.array([7, 7, 7]), t0)
    # Window 0: last fix is the 60 s one, 30 s before t0.
    assert out.loc[0, "fix_age_s"] == pytest.approx(30.0)
    # Window 1: exactly on the 120 s fix, so age 0 and the position is the fix itself.
    assert out.loc[1, "fix_age_s"] == pytest.approx(0.0)
    assert out.loc[1, "lon0"] == pytest.approx(11.62)
    # Window 2: before the first fix, so there is no causal anchor.
    assert np.isnan(out.loc[2, "lat0"])


def test_causal_anchor_dead_reckons_from_the_fix_with_its_own_sog_and_cog() -> None:
    fixes = _fixes([(7, 60 * SEC, 56.5, 11.61, 10.0, 90.0)])
    out = ss.causal_anchor(fixes, np.array([7]), np.array([90 * SEC]))
    expected_lat, expected_lon = local_to_latlon(10.0 * KN * 30.0, 0.0, 56.5, 11.61)
    assert out.loc[0, "lat0"] == pytest.approx(float(expected_lat), abs=1e-9)
    assert out.loc[0, "lon0"] == pytest.approx(float(expected_lon), abs=1e-9)
    assert out.loc[0, "cog0"] == 90.0 and out.loc[0, "sog0"] == 10.0


def test_causal_anchor_never_uses_a_fix_after_t0() -> None:
    base = [
        (7, 0 * SEC, 56.5, 11.6, 10.0, 90.0),
        (7, 60 * SEC, 56.5, 11.61, 10.0, 90.0),
    ]
    t0 = np.array([90 * SEC, 30 * SEC])
    clean = ss.causal_anchor(_fixes(base), np.array([7, 7]), t0)
    # Corrupt the fix at 120 s, which is after both t0 values: the result must not change.
    corrupt = _fixes(base + [(7, 120 * SEC, 60.0, 20.0, 99.0, 1.0)])
    dirty = ss.causal_anchor(corrupt, np.array([7, 7]), t0)
    pd.testing.assert_frame_equal(clean, dirty)
    assert (dirty["fix_age_s"] >= 0).all()


def test_causal_anchor_ignores_other_vessels_fixes() -> None:
    fixes = _fixes(
        [
            (7, 0 * SEC, 56.5, 11.6, 10.0, 90.0),
            (8, 80 * SEC, 57.0, 12.0, 20.0, 0.0),  # later fix of another vessel
        ]
    )
    out = ss.causal_anchor(fixes, np.array([7]), np.array([90 * SEC]))
    assert out.loc[0, "fix_age_s"] == pytest.approx(90.0)


def test_cv_positions_follow_the_course_at_the_speed() -> None:
    lat, lon = ss.predicted_positions(
        np.array([56.5]), np.array([11.6]), np.array([0.0]), np.array([10.0])
    )
    d = haversine_m(lat[:, 9], lon[:, 9], np.array([56.5]), np.array([11.6]))
    # The frame uses WGS84 radii and haversine uses a sphere, so allow 0.5 percent.
    assert d[0] == pytest.approx(10.0 * KN * 600.0, rel=5e-3)
    assert lat[0, 9] > 56.5  # due north


def test_daily_reader_drops_placeholders_and_keeps_fixes(tmp_path: Path) -> None:
    day = pd.DataFrame(
        {
            "ts": pd.to_datetime(
                [
                    "2024-03-01T00:00:00Z",
                    "2024-03-01T00:01:00Z",
                    "2024-03-01T00:01:00Z",
                ]
            ),
            "mmsi": np.array([7, 7, 9], dtype=np.int64),
            "lat": [56.5, 56.51, 56.0],
            "lon": [11.6, 11.61, 11.0],
            "sog": [10.0, 10.0, 3.0],
            "cog": [90.0, 90.0, 180.0],
            "imo": ["9000001", "Unknown", "0"],
        }
    )
    day["ts"] = pd.DatetimeIndex(day["ts"]).tz_localize(None).tz_localize("UTC").as_unit("ns")
    pq.write_table(pa.Table.from_pandas(day, preserve_index=False), tmp_path / "2024-03-01.parquet")
    pairs = ss.imo_pairs(tmp_path)
    assert pairs.values.tolist() == [[7, "9000001"]]
    fixes = ss.load_fixes(tmp_path, [7])
    assert fixes["mmsi"].tolist() == [7, 7]
    assert fixes["ts"].iloc[0] == pd.Timestamp("2024-03-01T00:00:00Z").value


# ---------------------------------------------------------------------------------------------
# Slow: real data
# ---------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_pipeline_anchor_reproduces_committed_eval_cv() -> None:
    root = Path(__file__).resolve().parents[1]
    processed = root / "data" / "processed" / "773ce47f2150" / "main"
    run_dir = root / "runs" / "eval_vessel_v5"
    if not (processed / "test.npz").exists() or not (run_dir / "per_window_errors.npz").exists():
        pytest.skip("build and evaluation outputs are not present")
    with np.load(processed / "test.npz") as z:
        pipe = ss.anchor_errors(
            z["lat0"], z["lon0"], z["cog0"], z["sog0"], z["future_lat"], z["future_lon"]
        )
        mmsi = np.asarray(z["mmsi"], dtype=np.int64)
    err = ss.load_per_window(run_dir, mmsi)
    for m in ("stay_still", "cv"):
        for j, h in enumerate(ss.HORIZONS):
            assert np.max(np.abs(pipe[m][:, j] - err[m][:, j])) < 1e-6, (m, h)


# ---------------------------------------------------------------------------------------------
# Causal variants, exclusion path and history index (review fixes)
# ---------------------------------------------------------------------------------------------


def test_history_basis_never_uses_t0_itself() -> None:
    # Index 29 of the 30-step history is t0; the history basis must stop at 28.
    assert max(ss.HISTORY_KP) == 28
    assert max(ss.ROUTE_KP) == 29


def test_scored_mask_excludes_missing_course_and_missing_pipeline_kinematics() -> None:
    causal = pd.DataFrame(
        {
            "lat0": [56.5, 56.5, 56.5, np.nan],
            "lon0": [11.6, 11.6, 11.6, np.nan],
            "cog0": [90.0, np.nan, 90.0, np.nan],
            "sog0": [10.0, 10.0, 10.0, np.nan],
            "fix_age_s": [30.0, 30.0, 30.0, np.nan],
        }
    )
    sog_pipe = np.array([5.0, 5.0, np.nan, 5.0])
    cog_pipe = np.array([90.0, 90.0, 90.0, 90.0])
    mask = ss.scored_mask(causal, sog_pipe, cog_pipe)
    assert mask.tolist() == [True, False, False, False]


def test_excluded_summary_describes_the_excluded_windows() -> None:
    causal = pd.DataFrame(
        {
            "lat0": [56.5, np.nan],
            "lon0": [11.6, np.nan],
            "cog0": [90.0, np.nan],
            "sog0": [10.0, np.nan],
            "fix_age_s": [30.0, np.nan],
        }
    )
    mmsi = np.array([7, 8])
    sog = np.array([5.0, 0.0])
    cv30 = np.array([100.0, 130.0])
    scored = np.array([True, False])
    out = ss.excluded_summary(causal, mmsi, sog, cv30, scored)
    assert out["n_excluded"] == 1 and out["n_mmsi"] == 1
    assert out["share_no_prior_fix"] == 1.0
    assert out["pipeline_sog0_share_exactly_zero"] == 1.0
    assert out["cv30_median_m_pipeline_anchor_excluded"] == 130.0


def test_causal_variant_rows_cover_full_position_only_and_course_only() -> None:
    n = 4
    base = {m: np.full((n, 3), 100.0) for m in ("stay_still", "cv")}
    variants = {
        name: {m: np.full((n, 3), 100.0 + k) for m in ("stay_still", "cv")}
        for k, name in enumerate(
            ["causal_last_fix", "causal_position_only", "causal_course_speed_only"], start=1
        )
    }
    eval_err = {m: np.full((n, 3), 100.0) for m in ("stay_still", "cv")}
    df = ss.causal_anchor_table(base, variants, eval_err, "scored_n=4")
    assert len(df) == 2 * 3 * 4  # models x horizons x (pipeline + three variants)
    assert set(df["anchor"]) == {
        "pipeline_interpolated",
        "causal_last_fix",
        "causal_position_only",
        "causal_course_speed_only",
    }
    cv10 = df[(df.model == "cv") & (df.horizon_min == 10)].set_index("anchor")
    assert cv10.loc["causal_position_only", "median_shift_m"] == pytest.approx(2.0)
    assert cv10.loc["causal_course_speed_only", "median_shift_m"] == pytest.approx(3.0)
    assert cv10.loc["pipeline_interpolated", "eval_per_window_full_test_median_m"] == 100.0
    assert df["population"].eq("scored_n=4").all()
