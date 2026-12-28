"""Conditional predictor P: masked-window latents from context + hotword embedding.

This is the core of JEPA-Bias (proposal §4.2): given the visible acoustic
context and a candidate hotword embedding e_h, predict the encoder's latent
representation of the (masked) candidate window. A small residual between
prediction and ground-truth latent is the "is the hotword really here"
signal -- the acoustic evidence either explains the bias prior or it does not.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from jepa_bias.models.encoder import PositionalEncoding


class ConditionalPredictor(nn.Module):
    """Cross-attention predictor conditioned on a hotword embedding.

    Queries are learned relative window-position embeddings with the
    hotword embedding prepended as a prefix token; keys/values are the
    visible context states (window frames masked out).

    Args:
        d_model: Context/latent dimension (must match the encoder).
        n_layers: Number of Transformer decoder layers.
        n_heads: Number of attention heads.
        ffn_mult: FFN hidden multiplier.
        d_hotword: Input hotword embedding dimension (text tower output).
        max_win: Maximum window length in frames (position embedding size).
        dropout: Dropout rate.
    """

    def __init__(
        self,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        ffn_mult: int = 2,
        d_hotword: int = 32,
        max_win: int = 512,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hot_proj = nn.Linear(d_hotword, d_model)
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
        e_h: torch.Tensor,
        tgt_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict window latents conditioned on context and hotword.

        Args:
            ctx_states: (B, S, d_model) encoder states of the masked input.
            memory_key_mask: (B, S) bool, True = frame to ignore (all masked
                candidate/control windows).
            win_offsets: (B, W) long relative offsets within the window,
                in [0, max_win).
            e_h: (B, d_hotword) L2-normalized hotword embedding.
            tgt_key_padding_mask: Optional (B, 1+W) bool, True = query
                position to ignore in decoder self-attention. The hotword
                prefix token (position 0) must stay unmasked; padded window
                positions (beyond an item's true window length) are masked
                so a padded batch does not change real-position predictions
                (batch-composition independence, F-1).

        Returns:
            Predicted latents of shape (B, W, d_model).
        """
        if win_offsets.dim() != 2:
            raise ValueError(f"expected (B, W) offsets, got {tuple(win_offsets.shape)}")
        n_win = win_offsets.shape[1]
        hot_tok = self.hot_proj(e_h).unsqueeze(1)  # (B, 1, d)
        q = torch.cat([hot_tok, self.win_pos(win_offsets)], dim=1)  # (B, 1+W, d)
        out = self.decoder(
            q,
            ctx_states,
            memory_key_padding_mask=memory_key_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        pred = self.out_proj(out[:, 1:, :])  # drop hotword prefix token
        if pred.shape[1] != n_win:
            raise RuntimeError(f"predictor returned {pred.shape[1]} positions, expected {n_win}")
        return pred