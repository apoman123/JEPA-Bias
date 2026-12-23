"""Phoneme/subword text tower producing L2-normalized hotword embeddings.

Proposal §4.2: e_h = T_text(w), built from a phoneme embedding stream plus
a character/subword fallback stream, mean-pooled, projected, and L2
normalized. The G2P function is pluggable: :func:`stub_g2p` is a
deterministic offline placeholder; real runs plug in espeak/ngs (English)
or pypinyin (Mandarin) -- see docs/architecture.md.
"""

from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_SYMBOL = "<pad>"


def stub_g2p(word: str) -> list[str]:
    """Deterministic offline G2P stub: char code -> pseudo-phoneme symbol.

    NOT a real grapheme-to-phoneme converter. It keeps the pipeline
    testable without external dependencies and gives every distinct
    character a stable symbol; collisions across characters are possible
    by design (stub only).

    Args:
        word: Input word (any script).

    Returns:
        List of phoneme symbol strings, e.g. ``["p07", "p42"]``.
    """
    return [f"p{ord(c) % 64:02d}" for c in word]


def char_tokens(word: str) -> list[str]:
    """Character-level fallback tokens for a word.

    Args:
        word: Input word.

    Returns:
        List of single-character strings.
    """
    return list(word)


def build_vocab(words: list[str], g2p_fn=stub_g2p) -> tuple[dict[str, int], dict[str, int]]:
    """Build phoneme and character vocabularies from a word list.

    Args:
        words: List of words.
        g2p_fn: Grapheme-to-phoneme function (default :func:`stub_g2p`).

    Returns:
        Tuple (phoneme_vocab, char_vocab) mapping symbol -> id. Id 0 is
        reserved for padding in both vocabularies.
    """
    phonemes: set[str] = set()
    chars: set[str] = set()
    for w in words:
        phonemes.update(g2p_fn(w))
        chars.update(char_tokens(w))
    phoneme_vocab = {PAD_SYMBOL: 0, **{p: i + 1 for i, p in enumerate(sorted(phonemes))}}
    char_vocab = {PAD_SYMBOL: 0, **{c: i + 1 for i, c in enumerate(sorted(chars))}}
    return phoneme_vocab, char_vocab


def encode_sequences(
    sequences: list[list[str]],
    vocab: dict[str, int],
    max_len: int | None = None,
) -> torch.Tensor:
    """Convert symbol sequences to a right-padded long tensor.

    Args:
        sequences: List of symbol lists.
        vocab: Symbol -> id mapping (id 0 = pad).
        max_len: Optional fixed length; longer sequences are truncated.

    Returns:
        Long tensor of shape (B, L).
    """
    if max_len is None:
        max_len = max((len(s) for s in sequences), default=1)
    max_len = max(1, max_len)
    out = torch.zeros(len(sequences), max_len, dtype=torch.long)
    for i, seq in enumerate(sequences):
        ids = [vocab.get(s, 0) for s in seq[:max_len]]
        out[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return out


class PhonemeSubwordTower(nn.Module):
    """Text tower mapping (phoneme ids, char ids) to L2-normalized e_h.

    Args:
        n_phonemes: Phoneme vocabulary size (including pad id 0).
        n_chars: Character vocabulary size (including pad id 0).
        phoneme_dim: Phoneme embedding dimension (Appendix D: 32-64).
        char_dim: Character fallback embedding dimension.
        d_out: Output embedding dimension d' (Appendix D: 256 at base scale).
    """

    def __init__(
        self,
        n_phonemes: int,
        n_chars: int,
        phoneme_dim: int = 16,
        char_dim: int = 8,
        d_out: int = 32,
    ) -> None:
        super().__init__()
        self.phoneme_emb = nn.Embedding(n_phonemes, phoneme_dim, padding_idx=0)
        self.char_emb = nn.Embedding(n_chars, char_dim, padding_idx=0)
        self.proj = nn.Linear(phoneme_dim + char_dim, d_out)
        self.d_out = d_out

    @staticmethod
    def _masked_mean(emb: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Mean-pool embeddings over non-pad positions.

        Args:
            emb: (B, L, d) embeddings.
            ids: (B, L) token ids (0 = pad).

        Returns:
            (B, d) pooled vectors.
        """
        mask = (ids != 0).float().unsqueeze(-1)  # (B, L, 1)
        summed = (emb * mask).sum(dim=1)
        count = mask.sum(dim=1).clamp_min(1.0)
        return summed / count

    def forward(self, phoneme_ids: torch.Tensor, char_ids: torch.Tensor) -> torch.Tensor:
        """Encode a batch of hotwords.

        Args:
            phoneme_ids: (B, Lp) long phoneme ids.
            char_ids: (B, Lc) long character ids.

        Returns:
            (B, d_out) L2-normalized hotword embeddings e_h.
        """
        p = self._masked_mean(self.phoneme_emb(phoneme_ids), phoneme_ids)
        c = self._masked_mean(self.char_emb(char_ids), char_ids)
        e_h = self.proj(torch.cat([p, c], dim=-1))
        return F.normalize(e_h, p=2, dim=-1)