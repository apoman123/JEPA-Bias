"""Compact diagonal-covariance GMM fitted with EM (numpy, CPU-friendly).

Used for the S-JEPA-style soft anchor: frozen GMM soft posteriors over
log-mel frames serve as the grounding target for the encoder's anchor head
(proposal §4.1). Kept deliberately small -- K is 16-128, D is the mel dim.
"""

from __future__ import annotations

import numpy as np

_LOG_2PI = float(np.log(2.0 * np.pi))


class DiagonalGMM:
    """Diagonal-covariance Gaussian mixture model with EM fitting.

    Args:
        n_components: Number of mixture components K.
        seed: RNG seed for mean initialization.
        var_floor: Minimum per-dimension variance (numerical guard).
        n_iters: Maximum EM iterations.
        tol: Convergence tolerance on mean shift.
    """

    def __init__(
        self,
        n_components: int = 16,
        seed: int = 0,
        var_floor: float = 1e-6,
        n_iters: int = 25,
        tol: float = 1e-4,
    ) -> None:
        self.n_components = n_components
        self.seed = seed
        self.var_floor = var_floor
        self.n_iters = n_iters
        self.tol = tol
        self.weights: np.ndarray | None = None
        self.means: np.ndarray | None = None
        self.vars: np.ndarray | None = None

    def _log_responsibilities(self, x: np.ndarray) -> np.ndarray:
        """Compute log N(x|k) + log w_k for all components.

        Args:
            x: Data of shape (N, D).

        Returns:
            Log-responsibility numerators of shape (N, K).
        """
        assert self.means is not None and self.vars is not None and self.weights is not None
        d = x.shape[1]
        diff = x[:, None, :] - self.means[None, :, :]  # (N, K, D)
        quad = (diff ** 2) / self.vars[None, :, :]
        log_det = np.log(self.vars).sum(axis=1)  # (K,)
        log_norm = -0.5 * (d * _LOG_2PI + log_det[None, :] + quad.sum(axis=2))
        return log_norm + np.log(self.weights + 1e-12)[None, :]

    def fit(self, x: np.ndarray) -> "DiagonalGMM":
        """Fit the GMM on data with EM.

        Args:
            x: Data of shape (N, D), N >= K recommended.

        Returns:
            Self, fitted.
        """
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"expected (N, D) data, got {x.shape}")
        n, d = x.shape
        k = min(self.n_components, n)
        rng = np.random.default_rng(self.seed)

        idx = rng.choice(n, size=k, replace=False)
        self.means = x[idx].copy()
        self.vars = np.tile(x.var(axis=0) + self.var_floor, (k, 1))
        self.weights = np.full(k, 1.0 / k)

        prev_ll = -np.inf
        for _ in range(self.n_iters):
            log_resp = self._log_responsibilities(x)
            log_z = np.log(np.exp(log_resp - log_resp.max(axis=1, keepdims=True)).sum(axis=1))
            ll = float((log_z + log_resp.max(axis=1)).sum())
            resp = np.exp(log_resp - log_resp.max(axis=1, keepdims=True))
            resp /= resp.sum(axis=1, keepdims=True) + 1e-12

            nk = resp.sum(axis=0) + 1e-12
            self.weights = nk / n
            self.means = (resp.T @ x) / nk[:, None]
            diff = x[:, None, :] - self.means[None, :, :]
            self.vars = (resp[:, :, None] * diff ** 2).sum(axis=0) / nk[:, None]
            self.vars = np.maximum(self.vars, self.var_floor)

            if abs(ll - prev_ll) < self.tol * max(1.0, abs(prev_ll)):
                break
            prev_ll = ll
        return self

    def soft_posteriors(self, x: np.ndarray) -> np.ndarray:
        """Compute component soft posteriors.

        Args:
            x: Data of shape (N, D). Must have been fitted first.

        Returns:
            Posteriors of shape (N, K); rows sum to 1.
        """
        if self.means is None:
            raise RuntimeError("DiagonalGMM.fit() must be called before soft_posteriors()")
        x = np.asarray(x, dtype=np.float64)
        log_resp = self._log_responsibilities(x)
        log_resp -= log_resp.max(axis=1, keepdims=True)
        resp = np.exp(log_resp)
        return resp / resp.sum(axis=1, keepdims=True)

    def cluster_utilization_entropy(self, x: np.ndarray) -> float:
        """Entropy of hard cluster assignments (utilization proxy).

        Args:
            x: Data of shape (N, D).

        Returns:
            Entropy of the assignment distribution in nats, in [0, log K]
            (unnormalized; divide by log K for the normalized variant).
        """
        resp = self.soft_posteriors(x)
        hard = resp.argmax(axis=1)
        counts = np.bincount(hard, minlength=self.n_components).astype(np.float64)
        p = counts[counts > 0] / counts.sum()
        return float(-(p * np.log(p)).sum())