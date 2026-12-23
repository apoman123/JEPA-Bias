"""AFG-Bias-style sparse-mask logits fusion into a frozen ASR (proposal §4.3).

Verified hotwords add a uniform ``alpha_gate`` bias to their subword token
logits at every decoding step; a sparse mask keeps every non-verified token
at its original logit, so biasing cannot leak into unrelated vocabulary and
hallucination spread is structurally prevented. The base model is never
modified (plug-and-play, frozen-M path).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


def verified_token_bias(
    vocab_size: int,
    verified_token_ids: list[int] | torch.Tensor,
    alpha_gate: float,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build the sparse bias vector b_hotword.

    Args:
        vocab_size: Total vocabulary size V.
        verified_token_ids: Token ids of verified hotwords' subwords.
        alpha_gate: Bias magnitude added to verified tokens.
        device: Target device.

    Returns:
        Float tensor (V,) with alpha_gate on verified ids, 0 elsewhere.
    """
    bias = torch.zeros(vocab_size, dtype=torch.float32, device=device)
    ids = torch.as_tensor(verified_token_ids, dtype=torch.long, device=device)
    if ids.numel() > 0:
        ids = ids.clamp(0, vocab_size - 1)
        bias[ids.unique()] = float(alpha_gate)
    return bias


def apply_fusion(base_logits: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Add the sparse bias to base logits (broadcast over batch/time).

    Args:
        base_logits: (..., V) pre-softmax logits from the frozen model.
        bias: (V,) sparse bias vector.

    Returns:
        Fused logits, same shape as base_logits.
    """
    if base_logits.shape[-1] != bias.shape[0]:
        raise ValueError(
            f"logit vocab {base_logits.shape[-1]} != bias vocab {bias.shape[0]}"
        )
    return base_logits + bias


def words_to_token_ids(words: list[str], word_to_id: dict[str, int]) -> list[int]:
    """Map words to token ids through a frozen model's tokenizer table.

    Word-level mapping is used by the mock ASR; real runs map each word to
    its subword token id sequence via the base model's tokenizer (the
    integration point documented in docs/architecture.md).

    Args:
        words: Words to map.
        word_to_id: Tokenizer word -> id table.

    Returns:
        List of ids (words missing from the table are skipped).
    """
    return [word_to_id[w] for w in words if w in word_to_id]


def greedy_decode_with_fusion(
    logits_fn,
    n_steps: int,
    vocab_size: int,
    verified_token_ids: list[int],
    alpha_gate: float,
    eos_id: int | None = None,
    device: torch.device | str = "cpu",
) -> list[int]:
    """Autoregressive greedy decode with sparse-mask fusion at every step.

    Args:
        logits_fn: Callable (step, prev_tokens) -> (V,) logits from the
            frozen model (mock or real hook).
        n_steps: Maximum decoding steps.
        vocab_size: Vocabulary size V.
        verified_token_ids: Tokens of gate-verified hotwords.
        alpha_gate: Fusion bias magnitude.
        eos_id: Optional stop token id.
        device: Target device.

    Returns:
        List of decoded token ids (stops early at eos_id).
    """
    bias = verified_token_bias(vocab_size, verified_token_ids, alpha_gate, device=device)
    prev: list[int] = []
    decoded: list[int] = []
    for step in range(n_steps):
        logits = torch.as_tensor(logits_fn(step, prev), dtype=torch.float32, device=device)
        fused = apply_fusion(logits, bias)
        nxt = int(torch.argmax(fused).item())
        if eos_id is not None and nxt == eos_id:
            break
        decoded.append(nxt)
        prev.append(nxt)
    return decoded


@dataclass
class MockLLMAsr:
    """Deterministic mock frozen ASR for fusion tests (no real model needed).

    Vocab: ``<pad>=0, <eos>=1, the, cloud, cuda, contact, name, sky``. Base
    logits favor "cloud" (the neutral hypothesis); hotword tokens get no
    base boost, so fusion with a verified hotword can flip the argmax while
    an unverified vocabulary stays untouched (sparse-mask guarantee).

    Attributes:
        vocab: Token -> id table.
        id_to_token: Id -> token table.
        base_logits: Fixed per-step base logit vector.
    """

    vocab: dict[str, int] = field(
        default_factory=lambda: {
            "<pad>": 0, "<eos>": 1, "the": 2, "cloud": 3,
            "cuda": 4, "contact": 5, "name": 6, "sky": 7,
        }
    )
    base_logits: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.base_logits:
            v = len(self.vocab)
            self.base_logits = [-1.0] * v
            self.base_logits[self.vocab["<eos>"]] = -2.0
            self.base_logits[self.vocab["the"]] = 0.2
            self.base_logits[self.vocab["cloud"]] = 1.0
            self.base_logits[self.vocab["cuda"]] = 0.6

    @property
    def id_to_token(self) -> dict[int, str]:
        """Id -> token mapping."""
        return {i: t for t, i in self.vocab.items()}

    def logits_fn(self, step: int, prev_tokens: list[int]) -> list[float]:
        """Step-invariant base logits (mock determinism).

        Args:
            step: Decoding step (unused).
            prev_tokens: Previously decoded ids (unused).

        Returns:
            Base logit list of length V.
        """
        del step, prev_tokens
        return list(self.base_logits)

    def transcribe(
        self,
        verified_words: list[str] | None = None,
        alpha_gate: float = 0.5,
        max_len: int = 4,
    ) -> list[str]:
        """Greedy-decode with fusion over gate-verified words.

        Args:
            verified_words: Words that passed the verification gate.
            alpha_gate: Fusion bias magnitude.
            max_len: Maximum decoded tokens.

        Returns:
            Decoded token strings.
        """
        verified_ids = words_to_token_ids(verified_words or [], self.vocab)
        ids = greedy_decode_with_fusion(
            self.logits_fn,
            n_steps=max_len,
            vocab_size=len(self.vocab),
            verified_token_ids=verified_ids,
            alpha_gate=alpha_gate,
            eos_id=self.vocab.get("<eos>"),
        )
        return [self.id_to_token[i] for i in ids]