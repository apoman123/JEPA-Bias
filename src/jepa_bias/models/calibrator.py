"""Isotonic (PAVA) and Platt calibration plus a target-FPR verification gate.

Proposal §4.3 / §12.4: residuals are mapped to P(present) by a calibrator
fit on a frozen validation split; the gate threshold is then chosen from a
target false-accept rate. What this delivers is a CALIBRATED EMPIRICAL
false-accept control (empirical calibration + operating-point control on the
calibration split) -- NOT a distribution-free probabilistic guarantee; a
guarantee would additionally require LTT/CRC-style conformal threshold
selection (future work, pivot plan C3.4). Known limitation: at large N,
score saturation can create ceiling tie mass exceeding the target FPR
(WS7: N=1000 tie mass 1.33% > 1% target -> rank-rule overshoot, reported
as-is; see jepa_bias.eval.recalibration).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np


def _pava(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Pool adjacent violators (weighted isotonic regression, O(n^2) worst case).

    Args:
        values: Input values (assorted).
        weights: Non-negative weights, same shape as values.

    Returns:
        Non-decreasing fitted values, same length as input (each pooled
        block's value is expanded back onto its member positions -- the
        caller pairs the result element-wise with the sorted input).
    """
    vals = [float(v) for v in values]
    wts = [float(w) for w in weights]
    cnt = [1] * len(vals)  # member count per block (for expansion)
    i = 0
    while i < len(vals) - 1:
        if vals[i] > vals[i + 1] + 1e-12:
            total = wts[i] + wts[i + 1]
            vals[i] = (vals[i] * wts[i] + vals[i + 1] * wts[i + 1]) / total
            wts[i] = total
            cnt[i] += cnt[i + 1]
            del vals[i + 1]
            del wts[i + 1]
            del cnt[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    expanded: list[float] = []
    for v, c in zip(vals, cnt):
        expanded.extend([v] * c)
    return np.asarray(expanded, dtype=np.float64)


class IsotonicCalibrator:
    """Monotone piecewise-constant calibration p(y=1 | score).

    Fits by sorting on score and running weighted PAVA on the binary
    labels; prediction is a step function over the fitted knots with
    endpoint clamping outside the fitted range.
    """

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> "IsotonicCalibrator":
        """Fit the calibrator.

        Args:
            scores: 1-D array of real-valued scores.
            labels: 1-D array of 0/1 labels, same shape as scores.

        Returns:
            Self, fitted.
        """
        scores = np.asarray(scores, dtype=np.float64).ravel()
        labels = np.asarray(labels, dtype=np.float64).ravel()
        if scores.shape != labels.shape:
            raise ValueError("scores and labels must have the same shape")
        if len(scores) == 0:
            raise ValueError("empty calibration set")
        order = np.argsort(scores, kind="stable")
        fitted = _pava(labels[order], np.ones(len(order)))
        # collapse to unique (score, fitted) knots keeping the last value per score
        knots_score: list[float] = []
        knots_val: list[float] = []
        for s, v in zip(scores[order], fitted):
            if knots_score and abs(s - knots_score[-1]) < 1e-12:
                knots_val[-1] = float(v)
            else:
                knots_score.append(float(s))
                knots_val.append(float(v))
        self.knots_score_ = np.asarray(knots_score)
        self.knots_val_ = np.asarray(knots_val)
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        """Predict calibrated probabilities.

        Args:
            scores: 1-D array of scores.

        Returns:
            Probabilities in [0, 1], same shape as input.
        """
        if not hasattr(self, "knots_score_"):
            raise RuntimeError("IsotonicCalibrator.fit() must be called first")
        scores = np.asarray(scores, dtype=np.float64)
        idx = np.searchsorted(self.knots_score_, scores, side="right") - 1
        idx = np.clip(idx, 0, len(self.knots_val_) - 1)
        return self.knots_val_[idx]


class PlattCalibrator:
    """Sigmoid calibration p(y=1 | score) = sigmoid(a*score + b) via Newton's method.

    Fallback for small calibration sets (proposal §12.4: isotonic preferred,
    Platt when data is scarce).
    """

    def __init__(self, n_iters: int = 200, tol: float = 1e-9, ridge: float = 1e-8) -> None:
        self.n_iters = n_iters
        self.tol = tol
        self.ridge = ridge
        self.a_: float = 0.0
        self.b_: float = 0.0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        out = np.empty_like(z)
        pos = z >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        ez = np.exp(z[~pos])
        out[~pos] = ez / (1.0 + ez)
        return out

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> "PlattCalibrator":
        """Fit (a, b) by Newton steps on the logistic negative log-likelihood.

        Args:
            scores: 1-D array of real-valued scores.
            labels: 1-D array of 0/1 labels.

        Returns:
            Self, fitted.
        """
        s = np.asarray(scores, dtype=np.float64).ravel()
        y = np.asarray(labels, dtype=np.float64).ravel()
        if s.shape != y.shape or len(s) == 0:
            raise ValueError("scores/labels must be non-empty and aligned")
        a, b = 0.0, 0.0
        for _ in range(self.n_iters):
            p = self._sigmoid(a * s + b)
            grad = np.array([float(np.sum((p - y) * s)), float(np.sum(p - y))])
            w = np.clip(p * (1.0 - p), 1e-12, None)
            h_aa = float(np.sum(w * s * s)) + self.ridge
            h_ab = float(np.sum(w * s))
            h_bb = float(np.sum(w)) + self.ridge
            det = h_aa * h_bb - h_ab * h_ab
            if abs(det) < 1e-12:
                break
            step = np.array(
                [(h_bb * grad[0] - h_ab * grad[1]) / det, (-h_ab * grad[0] + h_aa * grad[1]) / det]
            )
            a -= float(step[0])
            b -= float(step[1])
            if np.abs(step).sum() < self.tol:
                break
        self.a_, self.b_ = a, b
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        """Predict calibrated probabilities.

        Args:
            scores: 1-D array of scores.

        Returns:
            Probabilities in (0, 1), same shape as input.
        """
        if self.a_ == 0.0 and self.b_ == 0.0:
            raise RuntimeError("PlattCalibrator.fit() must be called first")
        s = np.asarray(scores, dtype=np.float64)
        return self._sigmoid(self.a_ * s + self.b_)


@dataclass
class GateConfig:
    """Gate operating-point configuration.

    Attributes:
        target_fpr: Desired false-accept rate on the validation split.
        min_val_occurrences: Minimum validation occurrences before fitting
            (proposal §12.4: >= 5000 at base scale).
    """

    target_fpr: float = 0.01
    min_val_occurrences: int = 0


@dataclass
class CalibratedGate:
    """Calibrator + target-FPR threshold selection.

    Decision rule: score >= threshold => hotword verified present.

    Attributes:
        calibrator: A fitted :class:`IsotonicCalibrator` or :class:`PlattCalibrator`.
        config: Gate operating-point configuration.
        threshold: Selected verification threshold (set by :meth:`fit`).
    """

    calibrator: IsotonicCalibrator | PlattCalibrator
    config: GateConfig = field(default_factory=GateConfig)
    threshold: float = 0.5
    # Set by fit(): whether any unique-probability threshold achieved
    # FPR <= target_fpr on the calibration split, plus the achieved
    # calibration-split rates at the chosen threshold. When ``infeasible``
    # is True the threshold is the historical max-probability fallback and
    # its achieved FPR EXCEEDS the target -- callers must surface that
    # instead of quoting the target as achieved.
    infeasible: bool = False
    achieved_fpr: float | None = None
    achieved_tpr: float | None = None

    def fit(self, val_scores: np.ndarray, val_labels: np.ndarray) -> "CalibratedGate":
        """Fit the calibrator, then pick the threshold from a target FPR.

        The threshold lives in *calibrated probability* space (verify()
        compares probabilities against it), so threshold selection runs on
        the calibrator's outputs. Picks the smallest probability threshold
        whose validation FPR is <= target_fpr (which also maximizes TPR
        among feasible thresholds).

        If no unique-probability threshold meets the target (e.g. ceiling
        tie mass above the target), the threshold falls back to the maximum
        calibrated probability and ``self.infeasible`` is set to True with
        ``achieved_fpr``/``achieved_tpr`` recording the rates at that
        fallback (achieved FPR > target). A UserWarning is emitted in that
        case. ``fit`` still returns self (backward compatible); consumers
        must check ``infeasible`` / ``achieved_fpr`` before quoting the
        target FPR as achieved.

        Args:
            val_scores: Validation scores (raw verifier output).
            val_labels: Validation 0/1 labels (1 = hotword truly present).

        Returns:
            Self, fitted.
        """
        val_scores = np.asarray(val_scores, dtype=np.float64).ravel()
        val_labels = np.asarray(val_labels, dtype=np.float64).ravel()
        if val_scores.shape != val_labels.shape:
            raise ValueError("val_scores and val_labels must have the same shape")
        if len(val_scores) < self.config.min_val_occurrences:
            raise ValueError(
                f"validation set too small: {len(val_scores)} < {self.config.min_val_occurrences}"
            )
        if val_labels.sum() == 0 or (1 - val_labels).sum() == 0:
            raise ValueError("validation set needs both positive and negative occurrences")
        self.calibrator.fit(val_scores, val_labels)
        probs = np.asarray(self.calibrator.predict(val_scores), dtype=np.float64)
        thresholds = np.unique(probs)
        neg_probs = probs[val_labels == 0]
        pos_probs = probs[val_labels == 1]
        chosen = float(thresholds[-1])
        feasible = False
        for t in thresholds:  # ascending: first feasible t keeps FPR <= target
            fpr = float(np.mean(neg_probs >= t))
            if fpr <= self.config.target_fpr:
                chosen = float(t)
                feasible = True
                break
        self.threshold = chosen
        self.infeasible = not feasible
        self.achieved_fpr = float(np.mean(neg_probs >= chosen))
        self.achieved_tpr = float(np.mean(pos_probs >= chosen))
        if self.infeasible:
            warnings.warn(
                f"CalibratedGate: no threshold achieves target FPR "
                f"{self.config.target_fpr} on the calibration split; falling "
                f"back to max-probability threshold {chosen} with achieved "
                f"FPR {self.achieved_fpr:.4f} / TPR {self.achieved_tpr:.4f}. "
                f"Do not quote the target FPR as achieved.",
                UserWarning,
                stacklevel=2,
            )
        return self

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        """Predict calibrated presence probabilities."""
        return self.calibrator.predict(scores)

    def verify(self, scores: np.ndarray) -> np.ndarray:
        """Apply the gate.

        Args:
            scores: Raw verifier scores.

        Returns:
            Boolean array, True where the hotword is verified present.
        """
        return self.predict_proba(scores) >= self.threshold