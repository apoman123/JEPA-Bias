"""Phoneme-similarity-matrix + CNN classifier (H-PRM arXiv 2508.18295 §3.2,
Phase 2 improvement 3).

Alternative to the fragile residual counterfactual: build a (T_audio,
P_phoneme) cosine-similarity matrix between audio latents and a hotword's
phoneme embeddings, then classify with a small 2D CNN. H-PRM's insight: a
phonetically-matched pair shows a clear diagonal band in the matrix, a
mismatched pair looks disordered -- the CNN learns to read that pattern.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhonemeSimilarityCNN(nn.Module):
    """Scores (audio, phoneme-sequence) pairs by a CNN over their similarity matrix.

    Args:
        hidden: CNN channel width.
        dropout: dropout before the final linear.
    """

    def __init__(self, hidden: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool2d((1, 1)),
            nn.Flatten(),
        )
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, audio_latents: torch.Tensor, phoneme_embs: torch.Tensor) -> torch.Tensor:
        """Similarity-matrix score per (audio, word) pair.

        Args:
            audio_latents: (B, T, d) encoder latents of the audio segment.
            phoneme_embs: (B, P, d) per-phoneme embeddings of the candidate word.

        Returns:
            (B,) scalar similarity score (higher = more likely present).
        """
        if audio_latents.shape[-1] != phoneme_embs.shape[-1]:
            raise ValueError(
                f"dim mismatch: audio {audio_latents.shape[-1]} vs phoneme {phoneme_embs.shape[-1]}"
            )
        a = F.normalize(audio_latents, dim=-1)
        p = F.normalize(phoneme_embs, dim=-1)
        sim = torch.einsum("btd,bpd->btp", a, p)  # (B, T, P) cosine matrix
        sim = sim.unsqueeze(1)  # (B, 1, T, P)
        return self.fc(self.conv(sim)).squeeze(-1)  # (B,)