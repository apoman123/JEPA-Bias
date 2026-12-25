"""Verifier metrics: ROC-AUC, FPR@TPR, ECE, calibration curve, score separation.

These back the Gate 2 go/no-go criteria (proposal §7/§12.3): Mode B score
AUC vs the CAR-style heuristic baseline (AFG-Bias-inspired hand-crafted
proxy -- NOT the faithful AFG-Bias reproduction), separation >= 2 sigma,
ECE < 0.05 after calibration.
"""

from __future__ import annotations

import numpy as np


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Rank values with ties averaged (1-based).

    Args:
        x: 1-D array.

    Returns:
        Float array of ranks, same shape.
    """
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x), dtype=np.float64)
    sorted_x = x[order]
    i = 0
    while i < len(sorted_x):
        j = i
        while j + 1 < len(sorted_x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based ROC AUC (Mann-Whitney U with tie handling).

    Decision convention: higher score = more likely positive.

    Args:
        scores: 1-D real scores.
        labels: 1-D 0/1 labels.

    Returns:
        AUC in [0, 1]; 0.5 for all-tied scores.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.float64).ravel()
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("roc_auc needs at least one positive and one negative")
    ranks = _average_ranks(scores)
    sum_pos = float(ranks[labels == 1].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def fpr_at_tpr(scores: np.ndarray, labels: np.ndarray, tpr_target: float = 0.95) -> float:
    """FPR at the threshold achieving at least the target TPR (min FPR choice).

    Decision rule: score >= threshold => predicted positive.

    Args:
        scores: 1-D real scores.
        labels: 1-D 0/1 labels.
        tpr_target: Target true-positive rate in (0, 1].

    Returns:
        FPR at the chosen threshold; 1.0 if the target is unreachable.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.float64).ravel()
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("fpr_at_tpr needs both classes")
    thresholds = np.unique(scores)
    best_fpr = 1.0
    for t in thresholds:
        tpr = float(np.mean(pos >= t))
        if tpr >= tpr_target:
            fpr = float(np.mean(neg >= t))
            if fpr < best_fpr:
                best_fpr = fpr
    return best_fpr


def _bin_edges(x: np.ndarray, n_bins: int) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if lo == hi:
        return np.array([lo - 0.5, hi + 0.5])
    return np.linspace(lo, hi, n_bins + 1)


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error (equal-width bins).

    Args:
        probs: Predicted probabilities in [0, 1].
        labels: 0/1 ground truth.
        n_bins: Number of equal-width bins over [min(probs), max(probs)].

    Returns:
        Weighted mean |accuracy - confidence| across non-empty bins.
    """
    probs = np.asarray(probs, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.float64).ravel()
    if len(probs) == 0:
        raise ValueError("empty input")
    edges = _bin_edges(probs, n_bins)
    total = 0.0
    n = len(probs)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs >= lo) & (probs <= hi) if hi == edges[-1] else (probs >= lo) & (probs < hi)
        if not mask.any():
            continue
        conf = float(probs[mask].mean())
        acc = float(labels[mask].mean())
        total += mask.sum() / n * abs(acc - conf)
    return total


def calibration_curve(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> list[dict]:
    """Per-bin calibration data for plotting/analysis.

    Args:
        probs: Predicted probabilities.
        labels: 0/1 ground truth.
        n_bins: Number of bins.

    Returns:
        List of dicts with bin_lo, bin_hi, count, mean_conf, accuracy.
    """
    probs = np.asarray(probs, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.float64).ravel()
    edges = _bin_edges(probs, n_bins)
    out: list[dict] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs >= lo) & (probs <= hi) if hi == edges[-1] else (probs >= lo) & (probs < hi)
        if not mask.any():
            continue
        out.append(
            {
                "bin_lo": float(lo),
                "bin_hi": float(hi),
                "count": int(mask.sum()),
                "mean_conf": float(probs[mask].mean()),
                "accuracy": float(labels[mask].mean()),
            }
        )
    return out


def score_separation(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Standardized gap between positive and negative score distributions.

    Gate 2 fallback criterion (proposal §12.3): separation >= 2 sigma between
    present vs near-miss score distributions.

    Args:
        pos_scores: Scores for truly-present occurrences.
        neg_scores: Scores for absent / near-miss occurrences.

    Returns:
        (mean_pos - mean_neg) / pooled_std; inf when std is 0 but means differ.
    """
    pos = np.asarray(pos_scores, dtype=np.float64).ravel()
    neg = np.asarray(neg_scores, dtype=np.float64).ravel()
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("score_separation needs both distributions")
    mean_gap = float(pos.mean() - neg.mean())
    pooled_var = 0.5 * (float(pos.var()) + float(neg.var()))
    if pooled_var <= 0:
        return float("inf") if mean_gap != 0 else 0.0
    return mean_gap / float(np.sqrt(pooled_var))