"""Real linguistic/semantic context scorers for biasing candidate selection.

Implements the context stage of the pivot (docs/CONTEXT_DISAMBIQ_PLAN.md):
score each candidate bias word by how well it fits the utterance's LINGUISTIC
context (the first-pass transcript's surrounding WORDS) with a frozen
pretrained masked language model -- NOT phoneme similarity.

Components:

- :class:`ClozeContextScorer` -- pseudo-log-likelihood cloze score under a
  frozen HF masked LM (default ``distilbert-base-uncased``, 66M params,
  inference-only; ``transformers`` is imported lazily so the package stays
  importable without it, mirroring ``experiments/whisper_asr.py``).
- :class:`LexicalTraceScorer` -- exact-token trace of the candidate in the
  hypothesis (cheap lexical baseline).
- :class:`PhonesimTraceScorer` -- adapter around an injected phonetic
  similarity callable (the legacy pivot heuristic, kept for ablation; the
  callable is injected so ``src/`` never imports ``experiments/``).
- :class:`FusedContextScorer` -- calibration-statistics z-normalization +
  weighted fusion of components (the acoustic-gate-adjacent decision input).

Selection helpers (:func:`topk_mask`, :func:`threshold_mask`,
:func:`threshold_at_fpr`) implement the fusion decision rules on top of the
calibrated acoustic utterance gate (which stays unchanged).

All scorers are deterministic given their inputs and run on CPU or CUDA.
"""

from __future__ import annotations

from typing import Callable, Protocol, Sequence

import numpy as np

# Fallback score for words the tokenizer cannot encode (kept far below any
# plausible cloze log-likelihood; deterministic, documented).
_UNENCODABLE_SCORE = -30.0


class ContextScorer(Protocol):
    """Protocol for utterance-context scorers over candidate words."""

    def score_words(
        self, hyp_tokens: Sequence[str], words: Sequence[str]
    ) -> np.ndarray:
        """Score every candidate word against one utterance's context."""
        ...


class ClozeContextScorer:
    """Frozen masked-LM cloze scorer (pseudo-log-likelihood over words).

    For a candidate word and a context position, the candidate's subword
    tokens are substituted into the hypothesis at that position; each
    subword is masked in turn and its log-probability under the frozen LM
    (conditioned on the surrounding WORDS, both sides) is accumulated. The
    per-position score is the mean subword log-prob; word-level aggregation
    is the max over positions (best-fitting context slot).

    Tokenization notes (documented deviations):
    - left/right context halves are encoded separately and stitched around
      the candidate's subwords (boundary effects are identical for every
      candidate, so ranking is unaffected);
    - sequences carry CLS/SEP only if the tokenizer adds them; positions are
      tracked explicitly so masking/logit reading stays exact.

    Args:
        model_name: HF checkpoint id/path (lazy-loaded unless injected).
        device: Torch device string.
        batch_size: Forward-pass batch size.
        tokenizer: Optional preloaded tokenizer (dependency injection for
            tests; skips the HF download).
        model: Optional preloaded masked-LM model (dependency injection).
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        device: str = "cpu",
        batch_size: int = 256,
        tokenizer=None,
        model=None,
    ) -> None:
        """Initialize the scorer (loading the LM lazily when not injected).

        Args:
            model_name: HF checkpoint id/path used when ``tokenizer``/
                ``model`` are not provided.
            device: Torch device string.
            batch_size: Forward-pass batch size.
            tokenizer: Optional preloaded tokenizer instance.
            model: Optional preloaded masked-LM instance.

        Raises:
            ImportError: When ``transformers`` is needed but not installed.
        """
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._tok = tokenizer
        self._model = model
        if self._tok is None or self._model is None:
            try:
                from transformers import AutoModelForMaskedLM, AutoTokenizer
            except ImportError as exc:  # pragma: no cover - env-dependent
                raise ImportError(
                    "ClozeContextScorer requires `transformers` "
                    "(install it or inject tokenizer/model)"
                ) from exc
            if self._tok is None:
                self._tok = AutoTokenizer.from_pretrained(model_name)
            if self._model is None:
                self._model = AutoModelForMaskedLM.from_pretrained(model_name)
        self._model.to(device)
        self._model.eval()
        for p in self._model.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------
    def _encode(self, text: str) -> list[int]:
        """Encode a whitespace string to subword ids (no special tokens).

        Args:
            text: Space-joined context words.

        Returns:
            List of token ids (empty for empty text).
        """
        if not text:
            return []
        return list(
            self._tok(text, add_special_tokens=False)["input_ids"]
        )

    def _word_subwords(self, word: str) -> list[int]:
        """Subword ids of a bare candidate word (single segmentation).

        Bare-form encoding only (matches the server-side pilot): one
        consistent segmentation per candidate keeps scores comparable.

        Args:
            word: Candidate word.

        Returns:
            Subword id list (empty when unencodable).
        """
        return list(self._tok(word, add_special_tokens=False)["input_ids"])

    def per_position_scores(
        self,
        hyp_tokens: Sequence[str],
        words: Sequence[str],
        positions: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Per-position cloze scores for several words (batched forwards).

        Args:
            hyp_tokens: First-pass hypothesis word tokens (context).
            words: Candidate words.
            positions: Optional word-index positions to score; None means
                every hypothesis position.

        Returns:
            Array (n_words, n_positions) of mean-subword log-probs. Rows for
            unencodable words are filled with ``_UNENCODABLE_SCORE``; an empty
            hypothesis yields shape (n_words, 0).
        """
        hyp = [str(t).lower() for t in hyp_tokens]
        if positions is None:
            positions = list(range(len(hyp)))
        positions = [int(j) for j in positions if 0 <= int(j) < len(hyp)]
        n_w, n_p = len(words), len(positions)
        if n_w == 0:
            return np.zeros((0, n_p))
        if not hyp or not positions:
            return np.full((n_w, 0), _UNENCODABLE_SCORE)

        seqs: list[list[int]] = []
        mask_at: list[int] = []
        target_ids: list[int] = []
        row_of: list[tuple[int, int]] = []  # (word_idx, pos_idx)
        cls_id = getattr(self._tok, "cls_token_id", None) or 101
        sep_id = getattr(self._tok, "sep_token_id", None) or 102
        # left/right encodings depend only on the position, not the word
        side: dict[int, tuple[list[int], list[int]]] = {}
        for j in positions:
            side[j] = (
                self._encode(" ".join(hyp[:j])),
                self._encode(" ".join(hyp[j + 1:])),
            )
        for wi, w in enumerate(words):
            sub = self._word_subwords(w)
            if not sub:
                continue
            for pi, j in enumerate(positions):
                ids_l, ids_r = side[j]
                n_l = len(ids_l)
                for m, sid in enumerate(sub):
                    seq = [cls_id] + ids_l + sub + ids_r + [sep_id]
                    seq = seq[: 1 + n_l + m] + [self._tok.mask_token_id] + seq[1 + n_l + m + 1:]
                    seqs.append(seq)
                    mask_at.append(1 + n_l + m)
                    target_ids.append(sid)
                    row_of.append((wi, pi))
        out = np.full((n_w, n_p), _UNENCODABLE_SCORE)
        if not seqs:
            return out
        import torch

        sums = np.zeros((n_w, n_p))
        counts = np.zeros((n_w, n_p))
        with torch.no_grad():
            for b0 in range(0, len(seqs), self.batch_size):
                chunk = seqs[b0: b0 + self.batch_size]
                width = max(len(s) for s in chunk)
                pad = self._tok.pad_token_id
                pad = 0 if pad is None else pad
                ids = torch.full((len(chunk), width), pad, dtype=torch.long)
                attn = torch.zeros((len(chunk), width), dtype=torch.long)
                for r, s in enumerate(chunk):
                    ids[r, : len(s)] = torch.tensor(s, dtype=torch.long)
                    attn[r, : len(s)] = 1
                logits = self._model(
                    input_ids=ids.to(self.device),
                    attention_mask=attn.to(self.device),
                ).logits.float()
                lp = torch.log_softmax(logits, dim=-1)
                for r, (wi, pi) in enumerate(row_of[b0: b0 + len(chunk)]):
                    v = float(lp[r, mask_at[b0 + r], target_ids[b0 + r]])
                    sums[wi, pi] += v
                    counts[wi, pi] += 1
        scored = counts > 0
        out[scored] = sums[scored] / counts[scored]
        return out

    def score_words(
        self,
        hyp_tokens: Sequence[str],
        words: Sequence[str],
        positions: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Max-aggregated cloze score per candidate word (best position).

        Args:
            hyp_tokens: First-pass hypothesis word tokens (context).
            words: Candidate words.
            positions: Optional position subset; None = all hypothesis
                positions.

        Returns:
            Array (n_words,) of scores; higher = better contextual fit.
        """
        per = self.per_position_scores(hyp_tokens, words, positions)
        if per.shape[1] == 0:
            return np.zeros(len(words))
        return per.max(axis=1)


class LexicalTraceScorer:
    """Exact-token trace score: 1.0 when the candidate occurs in the hyp.

    Args:
        None.
    """

    def score_words(
        self, hyp_tokens: Sequence[str], words: Sequence[str]
    ) -> np.ndarray:
        """Score candidates by verbatim occurrence in the hypothesis.

        Args:
            hyp_tokens: First-pass hypothesis word tokens.
            words: Candidate words.

        Returns:
            Array (n_words,) of 1.0/0.0 scores (case-folded matching).
        """
        hyp_cf = {str(t).casefold() for t in hyp_tokens}
        return np.asarray([1.0 if str(w).casefold() in hyp_cf else 0.0 for w in words])


class PhonesimTraceScorer:
    """Adapter around an injected phonetic similarity callable.

    Wraps the legacy pivot heuristic (phoneme edit-distance similarity vs
    hypothesis tokens) behind the :class:`ContextScorer` protocol so it can
    be ablated against the real LM scorer. The callable is injected (the
    experiment layer supplies ``pivot_protocol.first_pass_confirmation``)
    to keep ``src/`` free of ``experiments/`` imports.

    Args:
        sim_fn: Callable (word, hyp_tokens) -> float in [0, 1].
    """

    def __init__(self, sim_fn: Callable[[str, Sequence[str]], float]) -> None:
        """Store the similarity callable.

        Args:
            sim_fn: Phonetic similarity between a word and a hypothesis.
        """
        self._sim = sim_fn

    def score_words(
        self, hyp_tokens: Sequence[str], words: Sequence[str]
    ) -> np.ndarray:
        """Score candidates with the injected phonetic similarity.

        Args:
            hyp_tokens: First-pass hypothesis word tokens.
            words: Candidate words.

        Returns:
            Array (n_words,) of similarity scores.
        """
        return np.asarray([float(self._sim(w, hyp_tokens)) for w in words])


class FusedContextScorer:
    """Z-normalized weighted fusion of context-score components.

    Each component's scores are standardized with calibration-split
    statistics (mean/std pooled over calibration candidates), then combined
    as a weighted sum. Statistics must be fitted on the calibration split
    (gate-block words, disjoint from e2e words) -- never on evaluation data.

    Args:
        components: Name -> scorer mapping.
        weights: Optional name -> weight mapping; missing names get 0.0.
            Weights need not sum to 1 (only their ratio matters).
    """

    def __init__(
        self,
        components: dict[str, ContextScorer],
        weights: dict[str, float] | None = None,
    ) -> None:
        """Initialize the fusion (stats unset until ``fit_stats``).

        Args:
            components: Name -> scorer mapping.
            weights: Optional per-component weights (default: all 1.0).
        """
        self.components = dict(components)
        self.weights = dict(weights) if weights else {k: 1.0 for k in components}
        self._stats: dict[str, tuple[float, float]] = {}

    def fit_stats(self, cal_scores: dict[str, list[np.ndarray]]) -> None:
        """Fit per-component z-statistics from calibration-split scores.

        Args:
            cal_scores: Name -> list of per-utterance score arrays (the
                calibration split's candidates; gate-block words only).

        Raises:
            KeyError: When a component has no calibration scores.
        """
        for name in self.components:
            if name not in cal_scores:
                raise KeyError(f"missing calibration scores for {name!r}")
            flat = np.concatenate([np.asarray(x, dtype=np.float64) for x in cal_scores[name]])
            if flat.size == 0:
                self._stats[name] = (0.0, 1.0)
            else:
                self._stats[name] = (float(flat.mean()), float(flat.std()) or 1.0)

    @property
    def is_fitted(self) -> bool:
        """Whether calibration statistics have been fitted."""
        return set(self._stats) == set(self.components) and bool(self.components)

    def score_components(
        self, hyp_tokens: Sequence[str], words: Sequence[str]
    ) -> dict[str, np.ndarray]:
        """Raw per-component scores for one utterance.

        Args:
            hyp_tokens: First-pass hypothesis word tokens.
            words: Candidate words.

        Returns:
            Dict name -> raw score array (n_words,).
        """
        return {
            name: np.asarray(s.score_words(hyp_tokens, words), dtype=np.float64)
            for name, s in self.components.items()
        }

    def score_words(
        self, hyp_tokens: Sequence[str], words: Sequence[str]
    ) -> np.ndarray:
        """Fused contextual appropriateness score per candidate word.

        Args:
            hyp_tokens: First-pass hypothesis word tokens.
            words: Candidate words.

        Returns:
            Array (n_words,) of z-normalized weighted-sum scores.

        Raises:
            RuntimeError: When calibration statistics are not fitted.
        """
        if not self.is_fitted:
            raise RuntimeError("FusedContextScorer.fit_stats must be called first")
        raw = self.score_components(hyp_tokens, words)
        out = np.zeros(len(words))
        for name, comp in raw.items():
            mu, sd = self._stats[name]
            out += self.weights.get(name, 0.0) * (comp - mu) / sd
        return out


def topk_mask(scores: np.ndarray, k: int, rng_seed: int | None = None) -> np.ndarray:
    """Boolean mask selecting the top-k scores with seeded tie-breaking.

    Ties are broken deterministically: without ``rng_seed`` by list order
    (bias risk when the true word sits at a fixed list position -- prefer a
    seed), with ``rng_seed`` by per-element uniform noise.

    Args:
        scores: Score array (any length).
        k: Number of selections (clipped to the array length).
        rng_seed: Optional seed for tie-breaking noise.

    Returns:
        Boolean mask (len(scores),) marking selected entries.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    n = len(scores)
    k = max(0, min(int(k), n))
    mask = np.zeros(n, dtype=bool)
    if k == 0:
        return mask
    if rng_seed is None:
        order = np.argsort(-scores, kind="stable")
    else:
        rng = np.random.default_rng(rng_seed)
        keys = -scores + rng.uniform(0.0, 1e-6, size=n)
        order = np.argsort(keys, kind="stable")
    mask[order[:k]] = True
    return mask


def threshold_mask(scores: np.ndarray, theta: float) -> np.ndarray:
    """Boolean mask selecting scores at or above a threshold.

    Args:
        scores: Score array.
        theta: Threshold (raw score space).

    Returns:
        Boolean mask (len(scores),).
    """
    return np.asarray(scores, dtype=np.float64).ravel() >= float(theta)


def threshold_at_fpr(
    scores: np.ndarray, labels: np.ndarray, target_fpr: float
) -> tuple[float, float, float]:
    """Smallest score threshold whose empirical FPR is within target.

    Mirrors ``experiments/pivot_protocol.threshold_at_fpr`` (self-contained
    so ``src/`` needs no experiments import): maximizes TPR among feasible
    thresholds on the calibration split.

    Args:
        scores: Calibration scores.
        labels: Binary labels (1 = positive candidate).
        target_fpr: Maximum tolerated false-positive rate.

    Returns:
        Tuple (threshold, tpr, fpr) at the chosen operating point.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.int64).ravel()
    neg = scores[labels == 0]
    if len(neg) == 0:
        return (float(np.max(scores)) if len(scores) else 0.0, 1.0, 0.0)
    for t in np.unique(scores):
        fpr = float((neg >= t).mean())
        if fpr <= target_fpr:
            tpr = float((scores[labels == 1] >= t).mean())
            return (float(t), tpr, fpr)
    t = float(np.max(scores)) + 1.0
    return (t, 0.0, 0.0)