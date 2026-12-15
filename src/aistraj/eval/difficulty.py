"""Learned difficulty normaliser and grouped per-step thresholds (VES-7 round 2).

M6 is locally weighted conformal. A regressor predicts the log of the Gaussian Mahalanobis score
from past-only features and the model's own outputs. The normalised score is then

    s' = d / exp(pred),

with one threshold q per step. The region for a window is {d <= q exp(pred)}, the M0 ellipse
with radius q exp(pred). Its area is pi r^2 sqrt(det cov), which scales with the squared radius,
so the area is ``region_area_km2(cov, q * exp(pred))``.

``GroupedThresholds`` gives one split conformal threshold per step and per group (Mondrian), with
the global threshold for groups smaller than ``min_count``. It serves M5, M5+M1, M6 and M6b.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

from aistraj.eval.conformal import fit_conformal
from aistraj.eval.hybrid import past_course_change_deg
from aistraj.eval.metrics import LEVELS

COURSE_K = (3, 5, 10, 20, 29)  # past course change, history steps (k + 1 <= 30 is required)
MIN_COUNT = 200
GROUP_COL = 0  # column of the ship-group code in the regressor input (prepended by the caller)
ALL_GROUP = "all"


class GroupedThresholds:
    """Per-step split conformal thresholds, one set per group, global fallback (Mondrian).

    ``fit(scores, labels)``: ``scores`` (N, T) and ``labels`` (N, T) with one group label per
    window and step. A group with fewer than ``min_count`` calibration windows at a step, and any
    label unseen at fit time, uses the global threshold of that step. ``thresholds(labels)``
    returns, per level, the threshold of every (window, step), shape (N, T).
    """

    def __init__(self, levels: Iterable[float] = LEVELS, min_count: int = MIN_COUNT) -> None:
        if min_count < 1:
            raise ValueError("min_count must be at least 1")
        self.levels = tuple(float(p) for p in levels)
        self.min_count = int(min_count)
        self.global_: dict[float, np.ndarray] | None = None
        self.by_group_: dict[float, dict[tuple[int, str], float]] | None = None
        self.n_steps_: int | None = None

    def fit(self, scores, labels) -> GroupedThresholds:
        s = np.asarray(scores, dtype=np.float64)
        lab = np.asarray(labels, dtype=object)
        if s.ndim != 2 or lab.shape != s.shape:
            raise ValueError("scores and labels must both have shape (N, T)")
        if not np.all(np.isfinite(s)):
            raise ValueError("scores must be finite")
        n, t = s.shape
        self.n_steps_ = t
        self.global_ = fit_conformal(s, self.levels)
        self.by_group_ = {p: {} for p in self.levels}
        for step in range(t):
            for group in sorted({str(g) for g in lab[:, step]}):
                member = np.array([str(g) == group for g in lab[:, step]], dtype=bool)
                if int(member.sum()) < self.min_count:
                    continue
                thr = fit_conformal(s[member, step : step + 1], self.levels)
                for p in self.levels:
                    self.by_group_[p][(step, group)] = float(thr[p][0])
        return self

    def thresholds(self, labels) -> dict[float, np.ndarray]:
        if self.global_ is None or self.by_group_ is None or self.n_steps_ is None:
            raise RuntimeError("GroupedThresholds is not fitted")
        lab = np.asarray(labels, dtype=object)
        if lab.shape[1] != self.n_steps_:
            raise ValueError("labels must have one column per fitted step")
        out: dict[float, np.ndarray] = {}
        for p in self.levels:
            glob = self.global_[p]
            table = self.by_group_[p]
            arr = np.empty(lab.shape, dtype=np.float64)
            for step in range(lab.shape[1]):
                col = lab[:, step]
                arr[:, step] = [table.get((step, str(g)), glob[step]) for g in col]
            out[p] = arr
        return out


def past_course_features(hist_lat, hist_lon, sog0, sog_hist_kn) -> np.ndarray:
    """Past-only features (N, F): course changes at COURSE_K, sog0 and its change over history.

    ``sog_hist_kn`` (N, H) is the history speed in knots, oldest first. Only the history and
    the anchor speed are used, never the future.
    """
    cols = [past_course_change_deg(hist_lat, hist_lon, k=k) for k in COURSE_K]
    sog = np.asarray(sog0, dtype=np.float64)
    hist = np.asarray(sog_hist_kn, dtype=np.float64)
    cols.append(sog)
    cols.append(hist[:, -1] - hist[:, 0])
    return np.column_stack(cols)


def step_model_features(cov, w, mu) -> np.ndarray:
    """Model-output features at one step (N, 4): trace, log-det, mixture weight entropy and the
    spread of the mixture means (weighted RMS distance from the mixture mean, in metres)."""
    cov = np.asarray(cov, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    trace = cov[:, 0, 0] + cov[:, 1, 1]
    logdet = np.linalg.slogdet(cov)[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.nansum(np.where(w > 0, w * np.log(w), 0.0), axis=-1)
    mean = np.einsum("nc,ncj->nj", w, mu)
    d2 = np.einsum("nc,ncj->nc", w, (mu - mean[:, None, :]) ** 2).sum(axis=-1)
    return np.column_stack([trace, logdet, entropy, np.sqrt(d2)])


def group_codes(groups, vocabulary: Sequence[str]) -> np.ndarray:
    """Integer code per window for a categorical feature. Unseen values map to len(vocabulary)."""
    index = {str(g): i for i, g in enumerate(vocabulary)}
    return np.array([index.get(str(g), len(vocabulary)) for g in groups], dtype=np.float64)


def fit_difficulty(X, y, seed: int = 0) -> HistGradientBoostingRegressor:
    """HistGradientBoostingRegressor with default parameters and random_state=0.

    Column ``GROUP_COL`` (column 0) is the categorical ship-group code. It is not part of
    ``past_course_features``: the caller prepends it, as ``group_codes`` output, before the
    past-only features. Column 0 must hold non-negative integer-valued codes, otherwise the
    model would silently treat a continuous value (for example a course change in degrees) as
    categorical. Such input raises ValueError.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.ndim != 2 or y.shape != (X.shape[0],):
        raise ValueError("X must be (n, F) and y (n,)")
    codes = X[:, GROUP_COL]
    if not np.all(np.isfinite(codes)) or np.any(codes < 0) or np.any(codes != np.floor(codes)):
        raise ValueError(
            f"column {GROUP_COL} must hold non-negative integer group codes "
            "(prepend group_codes output; raw past_course_features output is not valid)"
        )
    model = HistGradientBoostingRegressor(random_state=seed, categorical_features=[GROUP_COL])
    return model.fit(X, y)


def auc(score, positive) -> float:
    """Area under the ROC curve: P(score of a positive > score of a negative). 0.5 is chance."""
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    pos = np.asarray(positive, dtype=bool).reshape(-1)
    n1 = int(pos.sum())
    n0 = int((~pos).sum())
    if n1 == 0 or n0 == 0:
        raise ValueError("AUC needs both classes")
    ranks = stats.rankdata(s)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))
