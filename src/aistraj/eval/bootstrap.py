"""Cluster (vessel) bootstrap confidence intervals (ADR 0013).

Windows from one vessel are dependent, so the resampling unit is the vessel, not the window.
Each resample draws the same number of clusters, with replacement, and keeps all windows of
each drawn cluster. For the mean, the resampled statistic is computed from per-cluster sums
and counts with ``np.bincount`` and a matrix product, so 1000 resamples over about 100k windows
take a fraction of a second. Other statistics fall back to a loop over resamples.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

_MAX_CELLS = 5_000_000  # resample-by-cluster weight matrix is built in blocks of this size


def cluster_bootstrap_ci(
    values,
    clusters,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
    stat: Callable[[np.ndarray], float] = np.mean,
) -> tuple[float, float, float]:
    """Point estimate and percentile CI for ``stat`` over clusters.

    ``values`` is a 1-D array with one entry per window, and ``clusters`` gives the vessel of
    each window. Returns ``(estimate, lo, hi)``, where the interval is the central ``ci``
    share of the bootstrap distribution.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("values must be one-dimensional: one entry per window")
    labels = np.asarray(clusters)
    if labels.shape != x.shape:
        raise ValueError("clusters must have the same length as values")
    if not np.all(np.isfinite(x)):
        raise ValueError("values must be finite")
    if not 0.0 < ci < 1.0:
        raise ValueError("ci must be in (0, 1)")
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    if x.size == 0:
        raise ValueError("no windows to resample")

    uniq, codes = np.unique(labels, return_inverse=True)
    codes = codes.reshape(-1)
    n_clusters = len(uniq)
    rng = np.random.default_rng(seed)

    if stat is np.mean:
        sums = np.bincount(codes, weights=x, minlength=n_clusters)
        counts = np.bincount(codes, minlength=n_clusters).astype(np.float64)
        estimate = float(x.mean())
        boots = np.empty(n_boot, dtype=np.float64)
        block = max(1, _MAX_CELLS // n_clusters)
        for start in range(0, n_boot, block):
            stop = min(n_boot, start + block)
            draws = rng.integers(0, n_clusters, size=(stop - start, n_clusters))
            rows = np.arange(stop - start)[:, None] * n_clusters + draws
            weights = np.bincount(rows.ravel(), minlength=(stop - start) * n_clusters)
            weights = weights.reshape(stop - start, n_clusters).astype(np.float64)
            boots[start:stop] = (weights @ sums) / (weights @ counts)
    else:
        order = np.argsort(codes, kind="stable")
        bounds = np.concatenate([[0], np.cumsum(np.bincount(codes, minlength=n_clusters))])
        members = [order[bounds[c] : bounds[c + 1]] for c in range(n_clusters)]
        draws = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
        estimate = float(stat(x))
        boots = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            idx = np.concatenate([members[c] for c in draws[b]])
            boots[b] = float(stat(x[idx]))

    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boots, [alpha, 1.0 - alpha])
    return estimate, float(lo), float(hi)


def paired_difference_ci(
    err_a,
    err_b,
    clusters,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean of ``err_a - err_b`` per window, with a cluster bootstrap CI.

    Both error arrays are one value per window, aligned with ``clusters``. A negative
    estimate means model A has the smaller error. Pass a single horizon column, or a
    per-window mean over steps, as the inputs.
    """
    a = np.asarray(err_a, dtype=np.float64)
    b = np.asarray(err_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("err_a and err_b must have the same shape")
    return cluster_bootstrap_ci(a - b, clusters, n_boot=n_boot, ci=ci, seed=seed, stat=np.mean)


def paired_median_difference_ci(
    err_a,
    err_b,
    clusters,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Median of ``err_a`` minus median of ``err_b``, with a vessel-cluster bootstrap CI.

    The draws are those of ``cluster_bootstrap_ci``: vessels are drawn with replacement and
    every window of a drawn vessel is kept, so a resample can hold a different number of
    windows from the original. Both models use the same draws, so the difference is paired, as
    in ``paired_difference_ci``. The median of a resample is taken over its expanded window
    list, with the same middle-value rule as ``np.median``. A negative estimate means model A
    has the smaller median error.
    """
    a = np.asarray(err_a, dtype=np.float64)
    b = np.asarray(err_b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("err_a and err_b must be one-dimensional and the same length")
    if a.size == 0:
        raise ValueError("no windows to resample")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("errors must be finite")
    labels = np.asarray(clusters)
    if labels.shape != a.shape:
        raise ValueError("clusters must have the same length as the errors")
    if not 0.0 < ci < 1.0:
        raise ValueError("ci must be in (0, 1)")
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")

    uniq, codes = np.unique(labels, return_inverse=True)
    codes = codes.reshape(-1)
    n_clusters = len(uniq)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    # weights[r, c] is how many times vessel c was drawn in resample r.
    flat = (np.arange(n_boot)[:, None] * n_clusters + draws).ravel()
    weights = np.bincount(flat, minlength=n_boot * n_clusters).reshape(n_boot, n_clusters)

    order_a = np.argsort(a, kind="stable")
    order_b = np.argsort(b, kind="stable")
    sa, ca = a[order_a], codes[order_a]
    sb, cb = b[order_b], codes[order_b]

    boots = np.empty(n_boot, dtype=np.float64)
    for r in range(n_boot):
        boots[r] = _resampled_median(sa, ca, weights[r]) - _resampled_median(sb, cb, weights[r])

    estimate = float(np.median(a) - np.median(b))
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boots, [alpha, 1.0 - alpha])
    return estimate, float(lo), float(hi)


def _resampled_median(
    sorted_vals: np.ndarray, sorted_codes: np.ndarray, weights: np.ndarray
) -> float:
    """Median of the expanded resample, given the values sorted and each window's vessel.

    The window at sorted position j appears ``weights[code]`` times in the resample. The
    cumulative count locates the expanded positions of the middle value(s) without building
    the expanded array.
    """
    cum = np.cumsum(weights[sorted_codes])
    total = int(cum[-1])
    lo = np.searchsorted(cum, (total - 1) // 2, side="right")
    hi = np.searchsorted(cum, total // 2, side="right")
    return 0.5 * (float(sorted_vals[lo]) + float(sorted_vals[hi]))
