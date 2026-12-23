"""Statistics for ablation reporting (proposal §6.5.4 protocol).

Protocol: occurrence-level paired bootstrap CIs for metric differences,
McNemar's test for occurrence-level gate decisions, Holm-Bonferroni
adjustment across the ablation family. All functions are pure and
deterministic given a seed.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (ddof=1).

    Args:
        values: Non-empty sequence of floats.

    Returns:
        (mean, std); std is 0.0 for a single value.

    Raises:
        ValueError: On empty input.
    """
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        raise ValueError("mean_std: empty values")
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return mean, std


def paired_bootstrap_ci(
    diffs: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile paired-bootstrap CI for the mean of paired differences.

    Args:
        diffs: 1-D sequence of per-occurrence differences (method A - B).
        n_boot: Number of bootstrap resamples.
        alpha: Significance level; CI covers 1 - alpha.
        seed: RNG seed for resampling (deterministic given seed).

    Returns:
        (lo, hi, point): percentile CI bounds and the point estimate (mean).

    Raises:
        ValueError: On empty input or non-positive n_boot/alpha.
    """
    arr = np.asarray(list(diffs), dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("paired_bootstrap_ci: empty diffs")
    if n_boot <= 0:
        raise ValueError("paired_bootstrap_ci: n_boot must be positive")
    if not 0.0 < alpha < 1.0:
        raise ValueError("paired_bootstrap_ci: alpha must be in (0, 1)")
    rng = np.random.default_rng(seed)
    point = float(arr.mean())
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi, point


def mcnemar_pvalue(b: int, c: int) -> float:
    """Two-sided McNemar p-value from discordant-pair counts.

    Exact binomial (p=0.5) when b + c <= 60, else normal approximation with
    continuity correction (proposal §6.5.4).

    Args:
        b: #occurrences where method A is correct and B is wrong.
        c: #occurrences where A is wrong and B is correct.

    Returns:
        Two-sided p-value in [0, 1]; 1.0 when b == c (including 0 == 0).
    """
    if b < 0 or c < 0:
        raise ValueError("mcnemar_pvalue: counts must be non-negative")
    n = b + c
    if n == 0 or b == c:
        return 1.0
    k = min(b, c)
    if n <= 60:
        tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
        return float(min(1.0, 2.0 * tail))
    z = (abs(b - c) - 1.0) / math.sqrt(n)
    return float(min(1.0, max(0.0, math.erfc(abs(z) / math.sqrt(2.0)))))


def holm_bonferroni(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as input).

    Args:
        pvalues: Raw two-sided p-values.

    Returns:
        Adjusted p-values: monotone in sorted order, clipped to [0, 1].
    """
    m = len(pvalues)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvalues[idx])
        adj[idx] = min(1.0, running)
    return adj