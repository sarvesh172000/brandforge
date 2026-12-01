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


def krippendorff_alpha(data, level_of_measurement: str = "ordinal") -> float | None:
    """Krippendorff's alpha over a (raters x items) matrix, or None if undefined.

    Alpha is a ratio of observed to expected disagreement, so it needs at least
    two raters and at least two distinct values somewhere in the data. Both
    degenerate cases are real outcomes, not bugs: a spot-check where every
    delivered image is rated publishable by everyone is the result you hope
    for, and it has no expected disagreement to divide by. The `krippendorff`
    package raises on them, which would lose a whole run's numbers at the last
    step, so they are checked here and reported as null.
    """
    import krippendorff

    matrix = np.asarray(data, dtype=float)
    if matrix.ndim != 2:
        raise ValueError(f"krippendorff_alpha needs a (raters x items) matrix, got {matrix.shape}")
    present = matrix[np.isfinite(matrix)]
    if matrix.shape[0] < 2 or np.unique(present).size < 2:
        return None
    alpha = float(krippendorff.alpha(reliability_data=matrix, level_of_measurement=level_of_measurement))
    return alpha if np.isfinite(alpha) else None


def ratio_bootstrap_ci(
    numerator: Sequence[float],
    denominator: Sequence[float],
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """CI for mean(numerator) / mean(denominator) over paired items.

    A ratio of means, not a mean of ratios: the claims it serves are set-level
    ("CLIPScore within x% of base", "GPU-seconds per accepted image"), and the
    two differ whenever the denominator varies. Items are resampled in pairs so
    numerator and denominator always describe the same items.
    """
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    if num.shape != den.shape:
        raise ValueError("ratio_bootstrap_ci needs paired inputs of the same shape")
    if num.size == 0:
        raise ValueError("ratio_bootstrap_ci needs at least one pair")
    if den.sum() <= 0:
        raise ValueError("the denominator sums to zero; the ratio is undefined")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, num.size, size=(n_resamples, num.size))
    sums = den[idx].mean(axis=1)
    usable = sums > 0
    ratios = num[idx][usable].mean(axis=1) / sums[usable]
    if ratios.size == 0:
        raise ValueError("every bootstrap resample had a zero denominator")
    return {
        "point": float(num.mean() / den.mean()),
        "low": float(np.quantile(ratios, alpha / 2)),
        "high": float(np.quantile(ratios, 1 - alpha / 2)),
        "n": int(num.size),
        "n_resamples": int(ratios.size),
    }


def spearman_ci(
    x: Sequence[float],
    y: Sequence[float],
    n_resamples: int = 5_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Spearman rho with a bootstrap CI over paired observations (docs/04 §4).

    Resamples *items*, not ranks: the agreement number has to carry the
    uncertainty of having rated 60 images rather than 600. A resample that
    draws a constant column has no rank correlation and is dropped rather than
    counted as zero, which would bias the interval toward 0.
    """
    from scipy.stats import spearmanr

    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    if a.shape != b.shape:
        raise ValueError("spearman_ci needs paired inputs of the same shape")
    if a.size < 3:
        raise ValueError(f"spearman_ci needs at least 3 pairs, got {a.size}")
    if np.all(a == a[0]) or np.all(b == b[0]):
        raise ValueError(
            "spearman_ci needs variation in both inputs; one of them is constant, so no "
            "rank correlation is defined"
        )

    point = float(spearmanr(a, b).statistic)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_resamples, a.size))
    rhos = []
    for row in idx:
        xa, yb = a[row], b[row]
        if np.all(xa == xa[0]) or np.all(yb == yb[0]):
            continue
        rhos.append(spearmanr(xa, yb).statistic)
    rhos = np.asarray([r for r in rhos if np.isfinite(r)], dtype=float)
    if rhos.size == 0:
        raise ValueError("every bootstrap resample was degenerate; too few distinct values")
    return {
        "point": point,
        "low": float(np.quantile(rhos, alpha / 2)),
        "high": float(np.quantile(rhos, 1 - alpha / 2)),
        "n": int(a.size),
        "n_resamples": int(rhos.size),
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
