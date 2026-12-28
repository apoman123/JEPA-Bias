"""Prefix-trie-constrained hotword boosting (WS-C C2.2 / audit §2.1(d)).

The incumbent LM/boost arms apply the bias UNCONDITIONALLY: every subword
id of every listed word is boosted at every decoding step (audit §2.1
deviation #2) -- precisely the over-biasing/false-accept failure mode the
prefix-constrained family was built to fix (Harding 2023 / TurboBias
constrain boosting to hypotheses whose PREFIX matches the bias phrase;
observed unconstrained failure: anti_FA 0.01 -> 0.023 -> 0.05 at
N=500 -> 1000 -> 2000).

This module implements the prefix constraint for frozen autoregressive
decoding (Whisper BPE), doubling as the Le-2021 trie analog (audit
§2.1(d)/§2.5: "one implementation could serve both baseline fixes"):

- Le-2021 (Le et al., Interspeech 2021, arXiv:2104.02194) encodes the bias
  list as a non-trainable trie over WordPiece sequences; a query returns
  ``h_start`` (WordPieces that can START a new bias word) and
  ``h_continue`` (WordPieces that can CONTINUE an unfinished word),
  projected (trained ``f_bias``) into the RNN-T joiner / NNLM -- deep
  biasing, out of frozen-backbone scope (documented deviation: actuation
  here is the harness-standard sparse logits fusion, not a trained
  projection).
- The ENTRY/CONTINUATION split below is the decode-time logits analog of
  the same activation vectors:
    * ENTRY  (h_start): a word's first token(s) are boosted at every step
      -- the word can always START (recall mechanism preserved). Both the
      bare and the space-prefixed BPE variants are registered, so
      sentence-initial and mid-sentence positions are both covered
      (Whisper's BPE distinguishes ``cloud`` from ``" cloud"``).
    * CONTINUATION (h_continue): token j >= 1 of a word's sequence is
      boosted ONLY when the generated-token tail matches that word's
      first j tokens -- the decoder has committed to the word's prefix.
      Rare subword ids therefore cannot be sampled mid-sentence unless
      the word actually started: the FA-suppression mechanism.

Complexity: per batch row and decoding step, O(K) suffix-tuple dictionary
lookups (K = max word token length), via a prefix map keyed by
``(j, tuple(tokens))`` -- no per-word scanning.

Greedy decoding only (num_beams=1): beam search expands rows and would
misalign the per-row tries -- documented limitation.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class WordSequences:
    """Per-word token-id sequences (bare + space-prefixed variants)."""

    bare: list[int]
    prefixed: list[int]


def build_word_sequences(tokenizer, words: list[str]) -> dict[str, WordSequences]:
    """Tokenize each word bare and space-prefixed (no special tokens).

    Args:
        tokenizer: HF tokenizer (``asr.processor.tokenizer``).
        words: Hotword strings.

    Returns:
        Word -> WordSequences (empty lists when unencodable).
    """
    out: dict[str, WordSequences] = {}
    for w in words:
        bare = tokenizer(w, add_special_tokens=False)["input_ids"]
        prefixed = tokenizer(" " + w, add_special_tokens=False)["input_ids"]
        out[w] = WordSequences(bare=list(bare), prefixed=list(prefixed))
    return out


@dataclass
class TrieConstrainedBoost:
    """One bias list's trie-constrained boost schedule.

    Attributes:
        word_sequences: Word -> token sequences (bare/prefixed).
        weights: Optional word -> relative weight in (0, 1] (LM-prior
            weighting, same semantics as ``ws2_arms.lm_rel_weights``);
            None = uniform 1.0.
        magnitude: Boost magnitude (the arm's beta / alpha_gate).
        prefix_map: j -> {token-tuple of length j: [(seq, j, word), ...]}
            built over BOTH variants of every word (built in __post_init__).
        max_len: Longest word token sequence length.
    """

    word_sequences: dict[str, WordSequences]
    weights: dict[str, float] | None
    magnitude: float
    prefix_map: dict = field(default_factory=dict, init=False)
    max_len: int = field(default=0, init=False)
    entry_ids: dict = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.prefix_map = {}
        self.entry_ids = {}
        self.max_len = 0
        for w, seqs in self.word_sequences.items():
            wt = 1.0 if self.weights is None else float(self.weights.get(w, 1.0))
            for seq in (seqs.bare, seqs.prefixed):
                if not seq:
                    continue
                self.max_len = max(self.max_len, len(seq))
                # ENTRY: first token of every variant (h_start analog).
                tid = seq[0]
                mag = self.magnitude * wt
                if mag > self.entry_ids.get(tid, 0.0):
                    self.entry_ids[tid] = mag
                # CONTINUATION keys: every proper prefix length j >= 1.
                for j in range(1, len(seq)):
                    key = tuple(seq[:j])
                    self.prefix_map.setdefault(j, {}).setdefault(
                        key, []).append((seq, j, w))

    def _weight_of(self, w: str) -> float:
        return 1.0 if self.weights is None else float(self.weights.get(w, 1.0))

    def row_boost(self, gen_tokens: list[int]) -> dict[int, float]:
        """Token-id -> additive bonus for one decoding step.

        Entry bonuses fire unconditionally; continuation bonuses fire only
        on generated-tail prefix matches (the constraint). Shared token
        ids keep the MAXIMUM weighted magnitude (build_bias_matrix
        convention).

        Args:
            gen_tokens: Generated token ids so far for this row (prompt
                tokens excluded).

        Returns:
            Sparse dict token_id -> bonus (float).
        """
        boost: dict[int, float] = {}
        # ENTRY (h_start): unconditional.
        for tid, mag in self.entry_ids.items():
            boost[tid] = mag
        # CONTINUATION (h_continue): tail-prefix matches only.
        n = len(gen_tokens)
        for j, table in self.prefix_map.items():
            if j > n:  # suffix of length j needs at least j generated tokens
                continue
            key = tuple(gen_tokens[n - j:])
            hits = table.get(key)
            if not hits:
                continue
            for seq, jj, w in hits:
                tid = seq[jj]
                mag = self.magnitude * self._weight_of(w)
                if mag > boost.get(tid, 0.0):
                    boost[tid] = mag
        return boost


try:  # transformers base when available; duck-type fallback for torch-less
    # environments (the boost logic itself is pure Python and unit-tested).
    from transformers import LogitsProcessor as _LogitsProcessorBase
except Exception:  # noqa: BLE001

    class _LogitsProcessorBase:  # minimal stand-in
        pass


class TrieConstrainedLogitsProcessor(_LogitsProcessorBase):
    """HF ``LogitsProcessor`` applying :class:`TrieConstrainedBoost` per row.

    Prompt width is captured on the first call (generated tokens =
    ``input_ids[:, prompt_width:]`` thereafter). Greedy decoding only
    (beam search would expand rows and misalign per-row tries).
    """

    def __init__(self, tries_per_row: list[TrieConstrainedBoost]) -> None:
        self.tries = list(tries_per_row)
        self._prompt_width: int | None = None

    def __call__(self, input_ids, scores):
        import torch  # local import: torch-less test environments skip

        if self._prompt_width is None:
            self._prompt_width = int(input_ids.shape[1])
        gen = input_ids[:, self._prompt_width:]
        for i in range(gen.shape[0]):
            if i >= len(self.tries):
                break
            boost = self.tries[i].row_boost(gen[i].tolist())
            if not boost:
                continue
            ids = torch.tensor(list(boost.keys()), dtype=torch.long,
                               device=scores.device)
            vals = torch.tensor(list(boost.values()), dtype=scores.dtype,
                                device=scores.device)
            scores[i].index_add_(0, ids, vals)
        return scores