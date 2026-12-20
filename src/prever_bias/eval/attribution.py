"""RQ4 attribution: residual vs occurrence outcome; hallucination-vs-vocab curve.

Proposal §4.5: the prediction residual decomposes biasing success/failure
per occurrence; §7 RQ4 asks whether the residual predicts occurrence-level
outcomes (Spearman >= 0.4 gate) and whether gating flattens the
hallucination-rate-vs-vocab-size curve.
"""

from __future__ import annotations

import numpy as np

from prever_bias.eval.verifier_eval import _average_ranks


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation.

    Args:
        x: 1-D array.
        y: 1-D array, same length.

    Returns:
        Correlation in [-1, 1]; nan when either side has zero variance.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("x and y must be aligned arrays with length >= 2")
    xs, ys = x - x.mean(), y - y.mean()
    denom = float(np.sqrt((xs * xs).sum() * (ys * ys).sum()))
    if denom <= 0:
        return float("nan")
    return float((xs * ys).sum() / denom)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation (tie-aware).

    Args:
        x: 1-D array.
        y: 1-D array, same length.

    Returns:
        Spearman rho in [-1, 1]; nan on zero variance.
    """
    rx = _average_ranks(np.asarray(x, dtype=np.float64))
    ry = _average_ranks(np.asarray(y, dtype=np.float64))
    return pearson(rx, ry)


def residual_outcome_correlation(residuals: np.ndarray, outcomes: np.ndarray) -> float:
    """Spearman correlation between verifier residuals and occurrence outcomes.

    Outcome convention: 1 = hotword truly present, 0 = absent. A *negative*
    correlation is the expected direction (small residual => present), so
    report -rho as the "predictive strength" against the Gate 4 criterion
    (|rho| >= 0.4).

    Args:
        residuals: Per-occurrence Mode A/B residual scores.
        outcomes: Per-occurrence 0/1 labels, aligned with residuals.

    Returns:
        Spearman rho (expected < 0 for a working verifier).
    """
    return spearman(residuals, outcomes)


def hallucination_curve(vocab_sizes: list[int], hallucination_rates: list[float]) -> list[dict]:
    """Assemble a hallucination-rate-vs-vocab-size curve (RQ4 output).

    Args:
        vocab_sizes: Vocabulary sizes N (must be aligned with rates).
        hallucination_rates: Measured false-accept/hallucination rate per N.

    Returns:
        List of {"n": ..., "rate": ...} dicts sorted by N.
    """
    if len(vocab_sizes) != len(hallucination_rates):
        raise ValueError("vocab_sizes and hallucination_rates must be aligned")
    points = sorted(zip(vocab_sizes, hallucination_rates), key=lambda p: p[0])
    return [{"n": int(n), "rate": float(r)} for n, r in points]


def attribution_table(
    residuals: np.ndarray,
    outcomes: np.ndarray,
    lm_priors: np.ndarray | None = None,
) -> list[dict]:
    """Bucket occurrences into the §4.5 diagnostic quadrants.

    Args:
        residuals: Per-occurrence residuals.
        outcomes: Per-occurrence 0/1 labels.
        lm_priors: Optional per-occurrence LM prior strengths in [0, 1].

    Returns:
        List of per-occurrence dicts with a "diagnosis" key:
        encoder_problem / gate_miscalibration / prior_overwhelmed / ideal_present.
    """
    residuals = np.asarray(residuals, dtype=np.float64).ravel()
    outcomes = np.asarray(outcomes, dtype=np.float64).ravel()
    if len(residuals) != len(outcomes):
        raise ValueError("residuals and outcomes must be aligned")
    hi_r = residuals > np.median(residuals)
    lo_r = ~hi_r
    high_prior = None
    if lm_priors is not None:
        priors = np.asarray(lm_priors, dtype=np.float64).ravel()
        if len(priors) != len(residuals):
            raise ValueError("lm_priors must align with residuals")
        high_prior = priors > 0.5
    table: list[dict] = []
    for i in range(len(residuals)):
        present = outcomes[i] == 1
        if present and hi_r[i]:
            diag = "encoder_problem"
        elif not present and lo_r[i]:
            diag = "gate_miscalibration"
        elif (not present) and hi_r[i] and high_prior is not None and high_prior[i]:
            diag = "prior_overwhelmed"
        elif present and lo_r[i]:
            diag = "ideal_present"
        else:
            diag = "borderline"
        table.append(
            {
                "index": i,
                "residual": float(residuals[i]),
                "outcome": int(outcomes[i]),
                "lm_prior": float(lm_priors[i]) if lm_priors is not None else None,
                "diagnosis": diag,
            }
        )
    return table