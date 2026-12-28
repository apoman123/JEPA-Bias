"""Verifier losses: latent prediction, counterfactual margin, GMM anchor KL,
and (Phase 2 improvement 1) a PARCO-style phoneme contrastive term.

Proposal §4.2: L = L_pred + lam_m * L_margin + lam_k(t) * L_anchor
                        + lam_c * L_ced  (Phase 2 improvement 1).
The contrastive entity-disambiguation term (CED, PARCO arXiv 2509.04357) was
added in Phase 2 to teach the predictor fine-grained phoneme discrimination
(ed-1 near-misses); ablation A1 now compares CED on vs off (the original
"no contrastive term" design decision is revisited, proposal §6.5).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def prediction_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """MSE between predicted and target window latents.

    Args:
        pred: (B, W, d) predicted latents.
        target: (B, W, d) ground-truth latents (stop-grad applied by caller).
        window_mask: Optional (B, W) bool mask of VALID positions (per-item
            windows padded to the batch max in ``VerifierModel.score``).
            Padded positions are excluded from the mean; ``None`` means
            every position is valid (historical behaviour).

    Returns:
        Scalar mean-squared error over valid positions only.
    """
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}")
    if window_mask is None:
        return F.mse_loss(pred, target)
    if tuple(window_mask.shape) != tuple(pred.shape[:2]):
        raise ValueError(
            f"window_mask shape {tuple(window_mask.shape)} != pred (B, W) {tuple(pred.shape[:2])}"
        )
    mask = window_mask.to(dtype=pred.dtype).unsqueeze(-1)  # (B, W, 1)
    denom = mask.sum().clamp_min(1.0)
    return (((pred - target) ** 2) * mask).sum() / (denom * pred.shape[-1])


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


def phoneme_aligned_residual(
    pred: torch.Tensor,
    target: torch.Tensor,
    phoneme_counts: torch.Tensor | list[int],
    mode: str = "max",
) -> torch.Tensor:
    """Phoneme-segment pooled residual (Phase-1 Mode B improvement 1a).

    Splits each item's per-frame ``1 - cos(pred, target)`` into
    ``phoneme_counts[b]`` equal-duration segments (one per hotword phoneme,
    following the §12.3 duration model where the window length is the
    phoneme count x ms_per_phoneme) and pools the SEGMENT residuals instead
    of averaging the whole window. This keeps a discriminative mismatch
    confined to one or two phonemes from being diluted by the remaining
    window frames (root cause RC2 in docs/MODEB_DIAGNOSIS_AND_IMPROVEMENTS.md).

    Args:
        pred: (B, W, d) predicted latents.
        target: (B, W, d) ground-truth latents.
        phoneme_counts: Per-item phoneme count (list or tensor, length B).
        mode: "max" pools the max segment residual (most discordant
            phoneme); "topk" pools the mean of the top ``max(1, n // 2)``
            segments; "mean" averages all segment residuals (sanity
            equivalent to :func:`window_residual` up to integer rounding).

    Returns:
        (B,) pooled residual per item. Items whose phoneme count exceeds W
        (window shorter than one frame per phoneme) fall back to the
        whole-window mean.

    Raises:
        ValueError: on shape mismatch between pred and target, or a
            phoneme_counts length that disagrees with the batch size.
    """
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}")
    counts = (
        phoneme_counts.tolist() if torch.is_tensor(phoneme_counts) else list(phoneme_counts)
    )
    counts = [int(c) for c in counts]
    if len(counts) != pred.shape[0]:
        raise ValueError(
            f"phoneme_counts length {len(counts)} != batch size {pred.shape[0]}"
        )
    if mode not in ("max", "topk", "mean"):
        raise ValueError(f"unknown pooling mode '{mode}' (expected max/topk/mean)")
    per_frame = 1.0 - F.cosine_similarity(pred, target, dim=-1)  # (B, W)
    w = pred.shape[1]
    out: list[torch.Tensor] = []
    for b, n_ph in enumerate(counts):
        pf = per_frame[b]
        if n_ph < 1 or w < n_ph:
            out.append(pf.mean())  # degenerate: whole-window mean fallback
            continue
        # equal-duration segments; integer boundaries via proportional rounding
        bounds = [int(round(i * w / n_ph)) for i in range(n_ph + 1)]
        seg_vals = [pf[bounds[i] : bounds[i + 1]].mean() for i in range(n_ph)]
        stacked = torch.stack(seg_vals)  # (n_ph,)
        if mode == "max":
            out.append(stacked.max())
        elif mode == "topk":
            k = max(1, n_ph // 2)
            out.append(stacked.topk(min(k, n_ph)).values.mean())
        else:
            out.append(stacked.mean())
    return torch.stack(out)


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


def contrastive_entity_loss(
    d_repr: torch.Tensor,
    pos_emb: torch.Tensor,
    neg_embs: torch.Tensor,
    tau: float = 0.1,
) -> torch.Tensor:
    """PARCO-style Contrastive Entity Disambiguation (InfoNCE) loss.

    Pulls the representation toward the correct word's phoneme embedding and
    pushes it away from phonetically similar hard negatives (ed-1/2), teaching
    the fine-grained phoneme discrimination the margin loss alone could not.

    Args:
        d_repr: (B, d) representation (predictor window latent or e_h).
        pos_emb: (B, d) correct-word phoneme embedding.
        neg_embs: (B, K, d) K hard-negative phoneme embeddings.
        tau: InfoNCE temperature.

    Returns:
        Scalar InfoNCE loss.

    Raises:
        ValueError: on shape mismatch between d_repr and pos_emb.
    """
    if d_repr.shape != pos_emb.shape:
        raise ValueError(
            f"shape mismatch: d_repr {tuple(d_repr.shape)} vs pos_emb {tuple(pos_emb.shape)}"
        )
    d = F.normalize(d_repr, dim=-1)
    p = F.normalize(pos_emb, dim=-1)
    n = F.normalize(neg_embs, dim=-1)  # (B, K, d)
    sim_pos = (d * p).sum(dim=-1) / tau  # (B,)
    sim_neg = (n * d.unsqueeze(1)).sum(dim=-1) / tau  # (B, K)
    logits = torch.cat([sim_pos.unsqueeze(1), sim_neg], dim=1)  # (B, 1+K)
    # -log( exp(sim_pos) / sum_j exp(logits_j) ), stable via logsumexp
    return (torch.logsumexp(logits, dim=1) - sim_pos).mean()


def verifier_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    presence_score: torch.Tensor,
    anchor_logits: torch.Tensor | None = None,
    gmm_posteriors: torch.Tensor | None = None,
    lam_m: float = 0.5,
    lam_k: float = 0.0,
    margin: float = 0.5,
    ced_repr: torch.Tensor | None = None,
    pos_emb: torch.Tensor | None = None,
    neg_embs: torch.Tensor | None = None,
    lam_c: float = 0.0,
    tau: float = 0.1,
    presence_labels: torch.Tensor | None = None,
    disc_logit: torch.Tensor | None = None,
    lam_disc: float = 0.0,
    window_mask: torch.Tensor | None = None,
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
        ced_repr: Optional (B, d) representation for the CED contrastive term
            (Phase 2 improvement 1); ignored unless lam_c > 0.
        pos_emb: Optional (B, d) correct-word phoneme embedding (CED).
        neg_embs: Optional (B, K, d) hard-negative phoneme embeddings (CED).
        lam_c: CED contrastive loss weight (0 disables; keeps the Phase 1
            behaviour by default).
        tau: CED InfoNCE temperature.
        presence_labels: Optional (B,) float presence labels (1 = hotword
            present, 0 = absent-type negative). When given, the margin loss
            becomes label-aware: negatives are pushed to s <= -margin
            instead of s >= +margin (Phase-1 Mode B data fix). ``None``
            preserves the historical all-present behaviour.
        disc_logit: Optional (B,) discriminative-head presence logit
            (Phase-1 improvement 1b); trained with BCE when ``lam_disc > 0``
            and ``presence_labels`` is given.
        lam_disc: Discriminative-head BCE weight (0 disables).
        window_mask: Optional (B, W) valid-position mask for the padded
            window in ``pred``/``target``; padded positions are excluded
            from L_pred (see :func:`prediction_loss`).

    Returns:
        Tuple (total_loss, parts) where parts holds detached float components.
    """
    l_pred = prediction_loss(pred, target, window_mask=window_mask)
    l_margin = margin_loss(presence_score, margin)
    if presence_labels is not None:
        # label-aware margin: flip the hinge direction for absent-type
        # negatives so they are pushed BELOW -margin, not above +margin.
        sign = 2.0 * presence_labels.to(dtype=presence_score.dtype) - 1.0
        l_margin = margin_loss(presence_score * sign, margin)
    total = l_pred + lam_m * l_margin
    parts = {"l_pred": float(l_pred.detach()), "l_margin": float(l_margin.detach())}
    if anchor_logits is not None and gmm_posteriors is not None:
        if lam_k > 0:
            l_anchor = anchor_kl_loss(anchor_logits, gmm_posteriors)
            total = total + lam_k * l_anchor
            parts["l_anchor"] = float(l_anchor.detach())
    if lam_c > 0 and ced_repr is not None and pos_emb is not None and neg_embs is not None:
        l_ced = contrastive_entity_loss(ced_repr, pos_emb, neg_embs, tau)
        total = total + lam_c * l_ced
        parts["l_ced"] = float(l_ced.detach())
    if lam_disc > 0 and disc_logit is not None and presence_labels is not None:
        l_disc = F.binary_cross_entropy_with_logits(
            disc_logit, presence_labels.to(dtype=disc_logit.dtype)
        )
        total = total + lam_disc * l_disc
        parts["l_disc"] = float(l_disc.detach())
    parts["total"] = float(total.detach())
    return total, parts