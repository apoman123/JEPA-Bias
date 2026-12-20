"""Verifier losses: latent prediction, counterfactual margin, GMM anchor KL.

Proposal §4.2: L = L_pred + lam_m * L_margin + lam_k(t) * L_anchor.
No contrastive embedding term -- ambiguity preservation is a design
decision validated by ablation A1 (proposal §6.5).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def prediction_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """MSE between predicted and target window latents.

    Args:
        pred: (B, W, d) predicted latents.
        target: (B, W, d) ground-truth latents (stop-grad applied by caller).

    Returns:
        Scalar mean-squared error.
    """
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}")
    return F.mse_loss(pred, target)


def window_residual(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-window prediction residual (Mode A score input).

    Residual is the mean over window positions of ``1 - cosine(pred, target)``:
    small residual => the hotword-conditioned prior explains the acoustics.

    Args:
        pred: (B, W, d) predicted latents.
        target: (B, W, d) ground-truth latents.

    Returns:
        (B,) scalar residual per utterance-window.
    """
    cos = F.cosine_similarity(pred, target, dim=-1)  # (B, W)
    return (1.0 - cos).mean(dim=1)


def margin_loss(presence_score: torch.Tensor, margin: float) -> torch.Tensor:
    """Hinge loss on the Mode B counterfactual gap s(w) = r(w') - r(w).

    Args:
        presence_score: (B,) score per utterance; larger = more present.
        margin: Required minimum gap.

    Returns:
        Scalar hinge loss.
    """
    return F.relu(margin - presence_score).mean()


def anchor_kl_loss(anchor_logits: torch.Tensor, gmm_posteriors: torch.Tensor) -> torch.Tensor:
    """KL(q_GMM || p_anchor) grounding loss (S-JEPA soft anchor).

    Args:
        anchor_logits: (B, T, K) anchor head logits.
        gmm_posteriors: (B, T, K) frozen GMM soft posteriors (detached).

    Returns:
        Scalar mean KL divergence.
    """
    if anchor_logits.shape != gmm_posteriors.shape:
        raise ValueError(
            f"shape mismatch: logits {tuple(anchor_logits.shape)} vs posteriors {tuple(gmm_posteriors.shape)}"
        )
    log_p = F.log_softmax(anchor_logits, dim=-1)
    q = gmm_posteriors.clamp_min(1e-12)
    kl = (q * (torch.log(q) - log_p)).sum(dim=-1)  # (B, T)
    return kl.mean()


def anchor_weight_schedule(
    step: int,
    total_steps: int,
    start: float = 1.0,
    end: float = 0.1,
    decay_frac: float = 0.3,
) -> float:
    """Anchor weight schedule: linear start->end over the first decay_frac of training.

    Args:
        step: Current step (0-based).
        total_steps: Total planned steps.
        start: Initial anchor weight.
        end: Final anchor weight.
        decay_frac: Fraction of training over which the decay happens.

    Returns:
        Anchor weight for this step.
    """
    if total_steps <= 1:
        return end
    t = step / (total_steps - 1)
    d = max(decay_frac, 1e-9)
    if t >= d:
        return end
    return start + (end - start) * (t / d)


def verifier_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    presence_score: torch.Tensor,
    anchor_logits: torch.Tensor | None = None,
    gmm_posteriors: torch.Tensor | None = None,
    lam_m: float = 0.5,
    lam_k: float = 0.0,
    margin: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combine verifier losses.

    Args:
        pred: (B, W, d) predicted window latents (positive hotword).
        target: (B, W, d) ground-truth window latents.
        presence_score: (B,) Mode B score s(w) = z(r_nm) - z(r_a).
        anchor_logits: Optional (B, T, K) anchor head logits.
        gmm_posteriors: Optional (B, T, K) GMM posteriors (paired with logits).
        lam_m: Margin loss weight.
        lam_k: Anchor KL weight (already schedule-scaled by caller).
        margin: Margin hinge value.

    Returns:
        Tuple (total_loss, parts) where parts holds detached float components.
    """
    l_pred = prediction_loss(pred, target)
    l_margin = margin_loss(presence_score, margin)
    total = l_pred + lam_m * l_margin
    parts = {"l_pred": float(l_pred.detach()), "l_margin": float(l_margin.detach())}
    if anchor_logits is not None and gmm_posteriors is not None:
        if lam_k > 0:
            l_anchor = anchor_kl_loss(anchor_logits, gmm_posteriors)
            total = total + lam_k * l_anchor
            parts["l_anchor"] = float(l_anchor.detach())
    parts["total"] = float(total.detach())
    return total, parts