"""Verifier model assembly and training loop (proposal §12.3).

Wires encoder + conditional predictor + text tower into the Mode A/B
residual scorer, and provides the AdamW training loop with grouped learning
rates, warmup+cosine schedule, gradient clipping, and checkpointing.
"""

from __future__ import annotations

import contextlib
import dataclasses
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_bias.models.calibrator import IsotonicCalibrator
from jepa_bias.models.encoder import JEPAEncoder, MaskedLatentPredictor
from jepa_bias.models.predictor import ConditionalPredictor
from jepa_bias.models.text_tower import PhonemeSubwordTower
from jepa_bias.training.losses import (
    anchor_weight_schedule,
    phoneme_aligned_residual,
    verifier_loss,
)
from jepa_bias.training.masking import (
    apply_window_mask,
    residual_normalize,
    window_key_mask,
    window_offsets,
)


def set_global_seed(seed: int) -> None:
    """Seed python/numpy/torch RNGs for reproducibility.

    Args:
        seed: Integer seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class VerifierConfig:
    """Training/model configuration (proposal Appendix D initial values).

    Attributes mirror configs/verifier_base.yaml sections; see docs/config.md.
    """

    # model dims
    n_mels: int = 128
    d_model: int = 64
    n_layers: int = 2
    pred_n_layers: int | None = None  # predictor layers; None = n_layers
    # WS-D scaling ladder (D1.1): depth of the pretraining-only masked-latent
    # predictor built inside VerifierModel. None = n_layers (historical
    # behaviour); pin it (e.g. 4) on the ladder so the ~50-100M total budget
    # holds at L (768/12) -- the module is unused during verifier training.
    mask_pred_n_layers: int | None = None
    n_heads: int = 4
    ffn_mult: int = 2
    patch_frames: int = 3
    n_clusters: int = 16
    max_win: int = 512
    phoneme_dim: int = 16
    char_dim: int = 8
    d_out: int = 32
    n_phonemes: int = 64
    n_chars: int = 128
    # training
    steps: int = 6
    lr_predictor: float = 1e-3
    lr_encoder: float = 1e-4
    lr_tower: float = 1e-3
    lam_m: float = 0.5
    margin: float = 0.5
    lam_c: float = 0.0  # CED contrastive weight (Phase 2 improvement 1); 0 = off
    tau: float = 0.1  # CED InfoNCE temperature
    # Phase-1 Mode B improvements (all default OFF; baseline behaviour preserved)
    disc_head: bool = False  # 1b: discriminative presence head h(z_W, e_h_pos, e_h_nm)
    lam_disc: float = 0.0  # BCE weight for the discriminative head (0 = untrained)
    disc_hidden: int = 256  # hidden width of the discriminative head MLP
    residual_mode: str = "mean"  # "mean" | "phoneme_max" (1a phoneme-aligned residual)
    anchor_weight_start: float = 1.0
    anchor_weight_end: float = 0.1
    anchor_decay_frac: float = 0.3
    grad_clip: float = 1.0
    warmup_frac: float = 0.05
    bf16: bool = False
    # scoring
    control_windows: int = 8
    seed: int = 20261220

    @classmethod
    def from_dict(cls, cfg: dict) -> "VerifierConfig":
        """Build a config from a parsed YAML dict.

        Section mapping (explicit, conflict-free): top-level scalar keys are
        taken first; ``encoder``/``predictor``/``text_tower``/``gmm``/
        ``frontend`` sections override their mapped keys; the ``training``
        section wins over everything. Unknown keys are ignored.

        Args:
            cfg: Parsed YAML mapping (see configs/verifier_base.yaml).

        Returns:
            VerifierConfig instance.
        """
        fields = {f.name for f in dataclasses.fields(cls)}
        flat: dict = {}
        for k, v in cfg.items():
            if k in fields:
                flat[k] = v
        enc_map = {"d_model", "n_layers", "n_heads", "ffn_mult", "patch_frames", "n_mels", "max_len"}
        for k in enc_map & set(cfg.get("encoder", {}) or {}):
            flat[k] = cfg["encoder"][k]
        pred_map = {"max_win": "max_win", "n_layers": "pred_n_layers", "d_hotword": "d_out"}
        for src_k, dst_k in pred_map.items():
            if src_k in (cfg.get("predictor", {}) or {}) and dst_k in fields:
                flat[dst_k] = cfg["predictor"][src_k]
        for k in {"phoneme_dim", "char_dim", "d_out"} & set(cfg.get("text_tower", {}) or {}):
            flat[k] = cfg["text_tower"][k]
        if "n_clusters" in (cfg.get("gmm", {}) or {}) and "n_clusters" in fields:
            flat["n_clusters"] = cfg["gmm"]["n_clusters"]
        # A16-style flat "model" section (WS-D scaling ladder): wins over the
        # encoder/predictor/text_tower sections; "training" still wins last.
        for k in {"d_model", "n_layers", "n_heads", "ffn_mult", "patch_frames",
                  "pred_n_layers", "mask_pred_n_layers",
                  "disc_hidden"} & set(cfg.get("model", {}) or {}):
            if k in fields:
                flat[k] = cfg["model"][k]
        for k in fields & set(cfg.get("training", {}) or {}):
            flat[k] = cfg["training"][k]
        if "n_mels" in (cfg.get("frontend", {}) or {}) and "n_mels" in fields:
            flat["n_mels"] = cfg["frontend"]["n_mels"]
        return cls(**{k: v for k, v in flat.items() if k in fields})


class VerifierModel(nn.Module):
    """Full JEPA-Bias verifier: encoder + conditional predictor + text tower.

    Args:
        config: Model/training configuration.
        encoder: Optional pre-built encoder (for checkpoint reuse).
        predictor: Optional pre-built predictor.
        tower: Optional pre-built text tower.
    """

    def __init__(
        self,
        config: VerifierConfig,
        encoder: JEPAEncoder | None = None,
        predictor: ConditionalPredictor | None = None,
        tower: PhonemeSubwordTower | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.encoder = encoder or JEPAEncoder(
            n_mels=config.n_mels,
            d_model=config.d_model,
            n_layers=config.n_layers,
            n_heads=config.n_heads,
            ffn_mult=config.ffn_mult,
            patch_frames=config.patch_frames,
            n_clusters=config.n_clusters,
        )
        self.predictor = predictor or ConditionalPredictor(
            d_model=config.d_model,
            n_layers=config.pred_n_layers or config.n_layers,
            n_heads=config.n_heads,
            ffn_mult=config.ffn_mult,
            d_hotword=config.d_out,
            max_win=config.max_win,
        )
        self.tower = tower or PhonemeSubwordTower(
            n_phonemes=config.n_phonemes,
            n_chars=config.n_chars,
            phoneme_dim=config.phoneme_dim,
            char_dim=config.char_dim,
            d_out=config.d_out,
        )
        # pretraining-only component (masked latent prediction); kept so the
        # same module can run the S-JEPA encoder objective later (M2).
        self.masked_predictor = MaskedLatentPredictor(
            d_model=config.d_model,
            n_layers=config.mask_pred_n_layers or config.n_layers,
            n_heads=config.n_heads,
            ffn_mult=config.ffn_mult,
            max_win=config.max_win,
        )
        # CED contrastive projection (Phase 2 improvement 1): maps the pooled
        # predictor window representation (d_model) into the hotword-embedding
        # space (d_out) so PARCO-style InfoNCE contrasts it against e_h(pos)
        # vs e_h(near-miss). Unused (random init) when lam_c == 0.
        self.ced_proj = nn.Linear(config.d_model, config.d_out)
        # Discriminative presence head (Phase-1 improvement 1b): maps pooled
        # clean candidate-window latents + hotword embedding interactions to a
        # presence logit, trained with BCE against the presence label. None
        # when config.disc_head is False (baseline behaviour).
        self.disc_head = (
            nn.Sequential(
                nn.Linear(config.d_model + 3 * config.d_out, config.disc_hidden),
                nn.ReLU(),
                nn.Linear(config.disc_hidden, 1),
            )
            if config.disc_head
            else None
        )

    def _predict_residual(
        self,
        states: torch.Tensor,
        key_mask: torch.Tensor,
        offsets: torch.Tensor,
        e_h: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Mode A residual for one hotword conditioning.

        Args:
            states: (B, T, d) encoder states of the masked input.
            key_mask: (B, T) bool, True = masked frame (ignore).
            offsets: (B, W) window position offsets.
            e_h: (B, d_out) hotword embedding.
            target: (B, W, d) clean latents at the window.

        Returns:
            (B,) raw residual.
        """
        from jepa_bias.training.losses import window_residual

        pred = self.predictor(states, key_mask, offsets, e_h)
        return window_residual(pred, target)

    def score(
        self,
        mel: torch.Tensor,
        candidate_spans: list[list[tuple[int, int]]],
        control_spans: list[list[tuple[int, int]]],
        phoneme_ids: torch.Tensor,
        char_ids: torch.Tensor,
        nm_phoneme_ids: torch.Tensor,
        nm_char_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Score candidate hotwords with Mode A/B residuals (proposal §4.2).

        One encoder pass masks candidate + all control windows jointly; the
        predictor is then run per span group with the same hotword
        conditioning, and residuals are z-scored against the control group.

        Args:
            mel: (B, n_mels, T) log-mel.
            candidate_spans: Per-item list with exactly one (start, end).
            control_spans: Per-item list of K (start, end) control spans.
            phoneme_ids: (B, Lp) positive hotword phoneme ids.
            char_ids: (B, Lc) positive hotword char ids.
            nm_phoneme_ids: (B, Lp) near-miss hotword phoneme ids.
            nm_char_ids: (B, Lc) near-miss hotword char ids.

        Returns:
            Dict with keys: r_a_raw (B,), r_nm_raw (B,), s (B,) normalized
            Mode B score, s_contrast (B,) CED-contrastive diagnostic score
            (Phase-1 improvement 1c; meaningful only when lam_c > 0 trained
            ced_proj), r_controls (B, K), anchor_logits (B, T, K), plus
            disc_logit/disc_prob (B,) when config.disc_head is enabled
            (Phase-1 improvement 1b).
        """
        b, t = mel.shape[0], mel.shape[2]
        # GPU path: masks/offsets built below are CPU tensors; the predictor
        # embedding and attention need them on the model's device (Gate-0
        # runs CPU-only, so this was never exercised before M1).
        param_device = next(self.parameters()).device
        all_spans = [c + k for c, k in zip(candidate_spans, control_spans)]
        masked_mel = apply_window_mask(mel, all_spans)
        states, anchor_logits = self.encoder(masked_mel)
        with torch.no_grad():
            clean_states, _ = self.encoder(mel)

        # targets: clean latents at candidate + control spans, per group index.
        # Per-item windows are padded (zero) to the batch MAXIMUM length --
        # never truncated to the batch minimum -- and every pooling / loss
        # below masks the padded positions, so an item's score depends only
        # on its own spans, not on its batchmates (F-1).
        all_lens = [e - s for item_spans in all_spans for (s, e) in item_spans]
        win_len = max(1, max(all_lens)) if all_lens else 1
        if win_len >= self.config.max_win:
            raise ValueError(
                f"window length {win_len} >= max_win {self.config.max_win}; "
                "raise predictor.max_win or shorten windows"
            )
        per_item = []
        span_masks = []  # (1+K, W) bool per item: True = valid (unpadded) frame
        for b_idx, item_spans in enumerate(all_spans):
            chunks, masks = [], []
            for (s, e) in item_spans:
                chunk = clean_states[b_idx, s:e, :]
                valid_len = chunk.shape[0]
                if valid_len < win_len:
                    pad = chunk.new_zeros((win_len - valid_len, chunk.shape[-1]))
                    chunk = torch.cat([chunk, pad], dim=0)
                    mask = torch.zeros(win_len, dtype=torch.bool)
                    mask[:valid_len] = True
                else:
                    mask = torch.ones(win_len, dtype=torch.bool)
                chunks.append(chunk)
                masks.append(mask)
            per_item.append(torch.stack(chunks, dim=0))  # (1+K, W, d)
            span_masks.append(torch.stack(masks, dim=0))  # (1+K, W)
        target_all = torch.stack(per_item, dim=0)  # (B, 1+K, W, d)
        span_mask_all = torch.stack(span_masks, dim=0).to(target_all.device)  # (B, 1+K, W)
        cand_mask = span_mask_all[:, 0, :]  # (B, W) candidate validity

        # candidate + control windows are all masked out of the attention
        # context; scoring each group reuses the same masked states.
        key_mask_1d = torch.stack(
            [window_key_mask(t, item_spans) for item_spans in all_spans], dim=0
        ).to(param_device)  # (B, T)
        if bool(key_mask_1d.all(dim=1).any()):
            raise ValueError("masked spans cover the entire utterance for some item")
        offsets = window_offsets(win_len).unsqueeze(0).expand(b, -1).to(param_device)  # (B, W)
        # Mask padded query positions out of decoder self-attention so the
        # number of pad positions (batch max) cannot change real-position
        # predictions. Position 0 is the hotword prefix token: never masked.
        # Per item, positions at/after the item's shortest span are padded
        # for every span that uses this shared prediction.
        tgt_mask = torch.zeros(b, 1 + win_len, dtype=torch.bool)
        for b_idx, item_spans in enumerate(all_spans):
            shortest = min(e - s for (s, e) in item_spans)
            tgt_mask[b_idx, 1 + shortest :] = True
        tgt_mask = tgt_mask.to(param_device)

        e_h_pos = self.tower(phoneme_ids, char_ids)
        e_h_nm = self.tower(nm_phoneme_ids, nm_char_ids)

        # score candidate span (group 0) and each control span (groups 1..K)
        k_ctrl = min(len(c) for c in control_spans)
        if k_ctrl < 1:
            raise ValueError("scoring requires at least one control window per utterance")

        # residual pooling: "mean" (default) averages the whole window;
        # "phoneme_max" (Phase-1 improvement 1a) pools per-phoneme segment
        # residuals with max, concentrating the signal on the most
        # discordant phoneme instead of diluting it over the window.
        use_phoneme_pool = self.config.residual_mode == "phoneme_max"
        phoneme_counts = (
            (phoneme_ids != 0).sum(dim=1).tolist() if use_phoneme_pool else None
        )  # non-pad phonemes per item

        def _pool(p: torch.Tensor, tgt: torch.Tensor, span_mask: torch.Tensor) -> torch.Tensor:
            """Pool per-frame residuals over VALID positions only.

            ``span_mask`` is (B, W) bool. In mean mode the mean is over valid
            frames; in phoneme_max mode each item is sliced to its valid
            length first (segment boundaries are defined on the true window,
            not on the padded one).
            """
            if use_phoneme_pool:
                outs = []
                for b_idx, n_ph in enumerate(phoneme_counts):
                    w_valid = int(span_mask[b_idx].sum())
                    if w_valid < 1:
                        outs.append(torch.zeros((), dtype=p.dtype, device=p.device))
                    else:
                        outs.append(
                            phoneme_aligned_residual(
                                p[b_idx : b_idx + 1, :w_valid],
                                tgt[b_idx : b_idx + 1, :w_valid],
                                [n_ph],
                                mode="max",
                            )[0]
                        )
                return torch.stack(outs)
            per_frame = 1.0 - F.cosine_similarity(p, tgt, dim=-1)  # (B, W)
            m = span_mask.to(dtype=per_frame.dtype)
            return (per_frame * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)

        r_ctrl_list: list[torch.Tensor] = []
        pred_pos = self.predictor(states, key_mask_1d, offsets, e_h_pos,
                                  tgt_key_padding_mask=tgt_mask)
        r_a = _pool(pred_pos, target_all[:, 0, :, :], cand_mask)  # (B,)
        # All control windows share ONE prediction: the inputs (masked
        # context, window offsets, e_h_pos) are identical across controls --
        # only the target span differs. Recomputing inside the loop would be
        # pure waste and, with dropout > 0, would make control residuals
        # statistically inconsistent with r_a.
        pred_ctrl = self.predictor(states, key_mask_1d, offsets, e_h_pos,
                                   tgt_key_padding_mask=tgt_mask)
        for span_idx in range(1, 1 + k_ctrl):
            r_ctrl_list.append(
                _pool(pred_ctrl, target_all[:, span_idx, :, :],
                      span_mask_all[:, span_idx, :])
            )
        r_controls = torch.stack(r_ctrl_list, dim=1)  # (B, K)

        # near-miss residual (Mode B counterfactual), same normalization inputs
        pred_nm = self.predictor(states, key_mask_1d, offsets, e_h_nm,
                                 tgt_key_padding_mask=tgt_mask)
        r_nm = _pool(pred_nm, target_all[:, 0, :, :], cand_mask)

        z_a = residual_normalize(r_a, r_controls)
        z_nm = residual_normalize(r_nm, r_controls)
        s = z_nm - z_a  # Mode B presence score (proposal §4.2)

        # CED (Phase 2 improvement 1): pooled predictor representation projected
        # into the hotword-embedding space, contrasted against e_h(pos/nm).
        ced_anchor = self.ced_proj(
            (pred_pos * cand_mask.to(dtype=pred_pos.dtype).unsqueeze(-1)).sum(dim=1)
            / cand_mask.sum(dim=1, keepdim=True).to(dtype=pred_pos.dtype).clamp_min(1.0)
        )  # (B, d_out)

        # Phase-1 improvement 1c: CED-contrastive score -- the similarity
        # structure the CED loss (lam_c > 0) actually shapes, fixing the
        # score/training decoupling (the residual-gap s never used ced_proj).
        # Diagnostic output only: it does not alter s or any training term.
        s_contrast = (
            F.cosine_similarity(ced_anchor, e_h_pos, dim=-1)
            - F.cosine_similarity(ced_anchor, e_h_nm, dim=-1)
        )

        # Phase-1 improvement 1b: discriminative presence head on pooled
        # clean candidate-window latents + hotword embedding interactions.
        # z_W is the (detached) encoder target -- the head learns the
        # decision boundary on the current representations while the
        # encoder itself is shaped by the other loss terms.
        out: dict[str, torch.Tensor] = {
            "r_a_raw": r_a,
            "r_nm_raw": r_nm,
            "r_controls": r_controls,
            "s": s,
            "s_contrast": s_contrast,
            "anchor_logits": anchor_logits,
            "target": target_all[:, 0, :, :],
            "window_mask": cand_mask.to(param_device),  # (B, W) valid candidate frames
            # Reuse the prediction that produced r_a: recomputing here would
            # detach L_pred from the very residual that Mode B scores (and
            # waste a forward pass; with dropout > 0 the two would differ).
            "pred_pos": pred_pos,
            "pred_nm": pred_nm,
            "ced_anchor": ced_anchor,
            "e_h_pos": e_h_pos,
            "neg_embs": e_h_nm.unsqueeze(1),  # (B, 1, d_out): K=1 hard negative
        }
        if self.disc_head is not None:
            z_w_pooled = (
                (target_all[:, 0, :, :] * cand_mask.to(dtype=target_all.dtype).unsqueeze(-1)).sum(dim=1)
                / cand_mask.sum(dim=1, keepdim=True).to(dtype=target_all.dtype).clamp_min(1.0)
            )  # (B, d_model)
            x = torch.cat([z_w_pooled, e_h_pos, e_h_nm, e_h_pos - e_h_nm], dim=-1)
            disc_logit = self.disc_head(x).squeeze(-1)  # (B,)
            out["disc_logit"] = disc_logit
            out["disc_prob"] = torch.sigmoid(disc_logit)
        return out

    def forward(
        self,
        mel: torch.Tensor,
        candidate_spans: list[list[tuple[int, int]]],
        control_spans: list[list[tuple[int, int]]],
        phoneme_ids: torch.Tensor,
        char_ids: torch.Tensor,
        nm_phoneme_ids: torch.Tensor,
        nm_char_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Same as :meth:`score` (function alias for training ergonomics)."""
        return self.score(
            mel, candidate_spans, control_spans,
            phoneme_ids, char_ids, nm_phoneme_ids, nm_char_ids,
        )


def build_param_groups(model: VerifierModel, config: VerifierConfig) -> list[dict]:
    """AdamW parameter groups with per-component learning rates (§12.3).

    Args:
        model: Verifier model.
        config: Training configuration.

    Returns:
        List of param-group dicts for torch.optim.AdamW.
    """
    groups = [
        {"params": list(model.predictor.parameters()), "lr": config.lr_predictor},
        {"params": list(model.tower.parameters()), "lr": config.lr_tower},
        {"params": list(model.encoder.parameters()), "lr": config.lr_encoder},
    ]
    # CED projection (improvement 1) must be optimized; tie it to the
    # predictor LR (it maps the predictor representation into e_h space).
    if hasattr(model, "ced_proj"):
        groups.append({"params": list(model.ced_proj.parameters()), "lr": config.lr_predictor})
    # Discriminative presence head (Phase-1 improvement 1b); absent when
    # config.disc_head is False.
    if getattr(model, "disc_head", None) is not None:
        groups.append({"params": list(model.disc_head.parameters()), "lr": config.lr_predictor})
    return groups


def lr_lambda(step: int, warmup_steps: int, total_steps: int) -> float:
    """Linear warmup then cosine decay multiplier.

    Args:
        step: Current step (0-based).
        warmup_steps: Number of warmup steps.
        total_steps: Total training steps.

    Returns:
        LR multiplier relative to the group base LR.
    """
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * progress))


def train_verifier(
    model: VerifierModel,
    batches: list[dict],
    config: VerifierConfig,
    device: str = "cpu",
    gmm_posteriors_fn=None,
    eval_fn=None,
    eval_every: int = 0,
    checkpoint_path: str | Path | None = None,
) -> dict:
    """Train the verifier on a list of batch dicts.

    Each batch dict needs: mel (B, n_mels, T), candidate_spans,
    control_spans, phoneme_ids, char_ids, nm_phoneme_ids, nm_char_ids,
    phoneme_counts (list[int], for window sanity -- unused here), and
    optionally gmm_posteriors (B, T, K) and presence_label (B,) float
    (1 = hotword present, 0 = absent-type negative; enables the label-aware
    margin and, with config.disc_head + lam_disc > 0, the discriminative-head
    BCE term).

    Args:
        model: Verifier model (moved to device in place).
        batches: Training batches (cycled if fewer than steps).
        config: Training configuration.
        device: "cpu" or "cuda".
        gmm_posteriors_fn: Optional callable(mel) -> (B, T, K) posteriors;
            when None and batches lack posteriors, the anchor loss is skipped.
        eval_fn: Optional callable(model) -> dict of val metrics; when
            provided, called every eval_every steps.
        eval_every: Evaluation cadence in steps (0 = never).
        checkpoint_path: Optional path to save the final checkpoint.

    Returns:
        History dict with loss curves and optional val metrics.
    """
    model.to(device)
    optimizer = torch.optim.AdamW(build_param_groups(model, config))
    warmup_steps = int(config.warmup_frac * config.steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_lambda(s, warmup_steps, config.steps)
    )

    history: dict[str, list[float]] = {"total": [], "l_pred": [], "l_margin": [], "l_anchor": []}
    val_history: list[dict] = []
    use_amp = bool(
        config.bf16 and device.startswith("cuda") and torch.cuda.is_available()
    )
    model.train()
    for step in range(config.steps):
        batch = batches[step % len(batches)]
        mel = batch["mel"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext():
            outputs = model(
                mel,
                batch["candidate_spans"],
                batch["control_spans"],
                batch["phoneme_ids"].to(device),
                batch["char_ids"].to(device),
                batch["nm_phoneme_ids"].to(device),
                batch["nm_char_ids"].to(device),
            )
            lam_k = anchor_weight_schedule(
                step, config.steps, config.anchor_weight_start, config.anchor_weight_end,
                config.anchor_decay_frac,
            )
            posteriors = batch.get("gmm_posteriors")
            if posteriors is None and gmm_posteriors_fn is not None:
                posteriors = gmm_posteriors_fn(mel)
            if posteriors is not None:
                posteriors = posteriors.to(device)
            presence_label = batch.get("presence_label")
            if presence_label is not None:
                presence_label = presence_label.to(device)
            loss, parts = verifier_loss(
                outputs["pred_pos"],
                outputs["target"],
                outputs["s"],
                anchor_logits=outputs["anchor_logits"] if posteriors is not None else None,
                gmm_posteriors=posteriors,
                lam_m=config.lam_m,
                lam_k=lam_k if posteriors is not None else 0.0,
                margin=config.margin,
                ced_repr=outputs.get("ced_anchor"),
                pos_emb=outputs.get("e_h_pos"),
                neg_embs=outputs.get("neg_embs"),
                lam_c=config.lam_c,
                tau=config.tau,
                presence_labels=presence_label,
                disc_logit=outputs.get("disc_logit"),
                lam_disc=config.lam_disc,
                window_mask=outputs.get("window_mask"),
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if config.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        scheduler.step()
        for k, v in parts.items():
            history.setdefault(k, []).append(v)

        if eval_fn is not None and eval_every > 0 and (step + 1) % eval_every == 0:
            model.eval()
            val_history.append({"step": step, **eval_fn(model)})
            model.train()

    if checkpoint_path is not None:
        save_checkpoint(model, optimizer, config, checkpoint_path)
    return {"history": history, "val_history": val_history}


def save_checkpoint(model: VerifierModel, optimizer, config: VerifierConfig, path: str | Path) -> None:
    """Save model/optimizer/config checkpoint.

    Args:
        model: Verifier model.
        optimizer: Optimizer state to persist.
        config: Training configuration.
        path: Destination file path (.pt).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
            "config": dataclasses.asdict(config),
        },
        path,
    )


def load_checkpoint(path: str | Path, config: VerifierConfig, device: str = "cpu") -> VerifierModel:
    """Load a checkpoint into a fresh VerifierModel.

    Args:
        path: Checkpoint file (.pt).
        config: Configuration matching the checkpoint.
        device: Target device.

    Returns:
        VerifierModel in eval mode.
    """
    blob = torch.load(path, map_location=device, weights_only=False)
    model = VerifierModel(config)
    # strict=False: Phase 1 checkpoints predate ced_proj (improvement 1); the
    # unused random-init projection does not affect Mode A/B scoring.
    model.load_state_dict(blob["model_state"], strict=False)
    model.to(device)
    model.eval()
    return model