"""Statistics helpers shared by every experiment.

All functions are deterministic given a seed. Use them for every number that
ends up in RESULTS.md, so every reported metric carries a confidence interval.
"""
from __future__ import annotations

from math import comb, sqrt
from typing import Callable, Sequence

import numpy as np


def wilson_ci(successes: int, n: int, alpha: float = 0.05) -> dict:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation for the small-n rates in this
    project (the 50-image spot-check, per-attempt loop acceptance), where the
    normal interval can run past 0 or 1 and is badly off near those ends.
    Returns {"point": ..., "low": ..., "high": ..., "n": ..., "successes": ...}.
    """
    if n <= 0:
        raise ValueError("wilson_ci needs n > 0")
    if not 0 <= successes <= n:
        raise ValueError("successes must be in [0, n]")
    # Two-sided normal quantile for the requested alpha, without pulling in scipy.
    from statistics import NormalDist

    z = NormalDist().inv_cdf(1 - alpha / 2)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {
        "point": float(p),
        "low": float(max(0.0, center - half)),
        "high": float(min(1.0, center + half)),
        "n": int(n),
        "successes": int(successes),
    }


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Percentile bootstrap CI for a statistic of one sample.

    Returns {"point": ..., "low": ..., "high": ..., "n": ...}.
    """
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        raise ValueError("bootstrap_ci needs at least one value")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_resamples, x.size))
    stats = np.array([stat(x[row]) for row in idx])
    return {
        "point": float(stat(x)),
        "low": float(np.quantile(stats, alpha / 2)),
        "high": float(np.quantile(stats, 1 - alpha / 2)),
        "n": int(x.size),
    }


def paired_bootstrap_diff(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """CI for mean(b) - mean(a) when a[i] and b[i] are measured on the same item.

    Use for: EX of system B vs system A on the same questions, pass rate of
    LoRA vs base on the same prompts+seeds, etc. "significant" is True when the
    CI excludes zero.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired inputs must have the same shape")
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_resamples, d.size))
    means = d[idx].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {
        "diff": float(d.mean()),
        "low": float(low),
        "high": float(high),
        "n": int(d.size),
        "significant": bool(low > 0 or high < 0),
    }


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k (Chen et al., 2021): n samples drawn, c correct."""
    if k > n:
        raise ValueError("k must be <= n")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def relative_error(estimate: float, truth: float) -> float:
    if truth == 0:
        raise ValueError("truth must be non-zero")
    return abs(estimate - truth) / abs(truth)
