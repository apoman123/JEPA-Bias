"""Unit tests: ablation statistics (proposal §6.5.4 protocol)."""

import pytest

from prever_bias.ablations.stats import (
    holm_bonferroni,
    mcnemar_pvalue,
    mean_std,
    paired_bootstrap_ci,
)


def test_mean_std_basic():
    """Mean and sample std (ddof=1); single value gives std 0."""
    mean, std = mean_std([1.0, 2.0, 3.0, 4.0])
    assert mean == pytest.approx(2.5)
    assert std == pytest.approx(1.2909913, abs=1e-5)
    mean1, std1 = mean_std([5.0])
    assert (mean1, std1) == (5.0, 0.0)
    with pytest.raises(ValueError):
        mean_std([])


def test_paired_bootstrap_ci_constant():
    """Constant diffs give a degenerate CI at that constant."""
    lo, hi, point = paired_bootstrap_ci([0.1] * 100, n_boot=200, seed=0)
    assert point == pytest.approx(0.1)
    assert lo == pytest.approx(0.1, abs=1e-9)
    assert hi == pytest.approx(0.1, abs=1e-9)


def test_paired_bootstrap_ci_covers_mean_and_is_deterministic():
    """CI brackets the point estimate; same seed reproduces exactly."""
    diffs = [0.3, -0.1, 0.2, 0.05, -0.2, 0.4, 0.1, -0.05] * 10
    lo, hi, point = paired_bootstrap_ci(diffs, n_boot=300, seed=42)
    assert lo <= point <= hi
    lo2, hi2, point2 = paired_bootstrap_ci(diffs, n_boot=300, seed=42)
    assert (lo, hi, point) == (lo2, hi2, point2)
    # wider alpha -> narrower CI
    lo99, hi99, _ = paired_bootstrap_ci(diffs, n_boot=300, alpha=0.2, seed=42)
    assert (hi99 - lo99) <= (hi - lo) + 1e-12


def test_paired_bootstrap_ci_rejects_bad_input():
    """Empty diffs / bad n_boot / bad alpha raise ValueError."""
    with pytest.raises(ValueError):
        paired_bootstrap_ci([], n_boot=10)
    with pytest.raises(ValueError):
        paired_bootstrap_ci([0.1], n_boot=0)
    with pytest.raises(ValueError):
        paired_bootstrap_ci([0.1], alpha=1.5)


def test_mcnemar_symmetric_and_null():
    """b == c (including 0, 0) gives p = 1.0."""
    assert mcnemar_pvalue(5, 5) == 1.0
    assert mcnemar_pvalue(0, 0) == 1.0


def test_mcnemar_extreme_small_exact():
    """One-sided extreme with small n gives a tiny exact p-value."""
    p = mcnemar_pvalue(20, 0)
    assert 0.0 < p < 1e-5


def test_mcnemar_large_normal_approx():
    """Large discordant counts use the normal approximation path."""
    p = mcnemar_pvalue(120, 80)
    assert 0.0 < p < 0.01
    # mirror symmetry
    assert mcnemar_pvalue(80, 120) == pytest.approx(p)


def test_mcnemar_rejects_negative():
    """Negative counts raise ValueError."""
    with pytest.raises(ValueError):
        mcnemar_pvalue(-1, 3)


def test_holm_known_values():
    """Holm adjustment on the canonical [0.01, 0.02, 0.03] triple."""
    adj = holm_bonferroni([0.01, 0.02, 0.03])
    assert adj == pytest.approx([0.03, 0.04, 0.04])


def test_holm_monotone_and_clipped():
    """Adjusted p-values are clipped to 1 and monotone in the sorted order."""
    raw = [0.4, 0.001, 0.9, 0.02]
    adj = holm_bonferroni(raw)
    assert all(0.0 <= a <= 1.0 for a in adj)
    order = sorted(range(len(raw)), key=lambda i: raw[i])
    adjusted_sorted = [adj[i] for i in order]
    assert adjusted_sorted == sorted(adjusted_sorted)
    assert adj[order[0]] == pytest.approx(min(1.0, 4 * raw[order[0]]))


def test_holm_empty():
    """Empty input gives empty output."""
    assert holm_bonferroni([]) == []