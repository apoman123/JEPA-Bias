"""S-JEPA-style acoustic encoder: log-mel frames -> latent states + anchor head.

Follows the soft-grounding recipe of S-JEPA / GMM-Anchored JEPA (proposal
§4.1): the encoder predicts GMM soft posteriors over log-mel frames through
a lightweight anchor head; the anchor loss (KL) prevents representation
collapse without hard cluster targets.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding over frame index."""

    def __init__(self, d_model: int, max_len: int = 8192) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, L, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional embeddings.

        Args:
            x: Tensor of shape (B, L, d_model).

        Returns:
            Tensor of the same shape.
        """
        return x + self.pe[:, : x.size(1), :]


class JEPAEncoder(nn.Module):
    """Frame-rate Transformer encoder over log-mel with a GMM anchor head.

    Args:
        n_mels: Number of mel bands in the input.
        d_model: Model dimension.
        n_layers: Number of Transformer encoder layers.
        n_heads: Number of attention heads.
        ffn_mult: FFN hidden multiplier.
        patch_frames: Conv patchify kernel size (centered, stride 1; odd
            values preserve frame length so the anchor head stays aligned
            with per-frame GMM posteriors).
        n_clusters: GMM component count K for the anchor head.
        max_len: Maximum supported frame count.
        dropout: Attention/FFN dropout.
    """

    def __init__(
        self,
        n_mels: int = 128,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        ffn_mult: int = 2,
        patch_frames: int = 3,
        n_clusters: int = 16,
        max_len: int = 8192,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if patch_frames % 2 == 0:
            raise ValueError("patch_frames must be odd to preserve frame length with stride 1")
        self.d_model = d_model
        self.patch = nn.Conv1d(
            n_mels, d_model, kernel_size=patch_frames, stride=1, padding=patch_frames // 2
        )
        self.pos = PositionalEncoding(d_model, max_len=max_len)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ffn_mult * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # enable_nested_tensor=False: the norm_first fast path is
        # incompatible with nested tensors anyway; silences a torch warning.
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.anchor_head = nn.Linear(d_model, n_clusters)

    def forward(
        self, mel: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode log-mel to latent states plus anchor logits.

        Args:
            mel: Log-mel of shape (B, n_mels, T).
            key_padding_mask: Optional (B, T) bool mask, True = padded frame
                (ignored by attention).

        Returns:
            Tuple (states, anchor_logits):
                states: (B, T, d_model) latent representations.
                anchor_logits: (B, T, K) logits for GMM soft posteriors.
        """
        if mel.dim() != 3:
            raise ValueError(f"expected (B, n_mels, T) mel, got {tuple(mel.shape)}")
        x = self.patch(mel).transpose(1, 2)  # (B, T, d_model)
        x = self.pos(x)
        states = self.encoder(x, src_key_padding_mask=key_padding_mask)
        return states, self.anchor_head(states)


class MaskedLatentPredictor(nn.Module):
    """Context-only predictor for encoder pretraining (masked latent prediction).

    Predicts the target encoder's latents at masked positions from the
    visible context states via a small Transformer decoder over window
    position queries. Used for the S-JEPA pretraining objective; the
    *conditional* verifier predictor lives in :mod:`prever_bias.models.predictor`.
    """

    def __init__(
        self,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        ffn_mult: int = 2,
        max_win: int = 512,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.win_pos = nn.Embedding(max_win, d_model)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ffn_mult * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=n_layers)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        ctx_states: torch.Tensor,
        memory_key_mask: torch.Tensor,
        win_offsets: torch.Tensor,
    ) -> torch.Tensor:
        """Predict masked-position latents from visible context.

        Args:
            ctx_states: (B, S, d_model) encoder states of the masked input.
            memory_key_mask: (B, S) bool, True = position to ignore
                (i.e., masked/window frames).
            win_offsets: (B, W) long tensor of relative window offsets
                in [0, max_win).

        Returns:
            Predicted latents of shape (B, W, d_model).
        """
        q = self.win_pos(win_offsets)  # (B, W)
        out = self.decoder(
            q, ctx_states, memory_key_padding_mask=memory_key_mask
        )
        return self.out_proj(out)