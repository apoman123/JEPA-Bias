"""Unit tests for the real-LM context scorers (docs/CONTEXT_DISAMBIQ_PLAN.md).

The cloze scorer is exercised with an injected fake tokenizer/model so the
suite stays offline, deterministic, and CPU-only; the real DistilBERT path
is covered by the server-side pilot/experiments, not here.
"""

from __future__ import annotations

import zlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from prever_bias.models.context_scorer import (
    ClozeContextScorer,
    FusedContextScorer,
    LexicalTraceScorer,
    PhonesimTraceScorer,
    threshold_at_fpr,
    threshold_mask,
    topk_mask,
)

VOCAB = 5100
CLS, SEP, MASK, PAD = 101, 102, 3, 0


def _char_id(ch: str) -> int:
    """Deterministic pseudo-vocabulary id (avoids special ids 0/3/101/102)."""
    return 200 + zlib.crc32(ch.encode()) % (VOCAB - 250)


class FakeTokenizer:
    """Character-level tokenizer with deterministic ids (test double)."""

    mask_token_id = MASK
    pad_token_id = PAD
    cls_token_id = CLS
    sep_token_id = SEP

    def __call__(self, text: str, add_special_tokens: bool = False):  # noqa: ARG002
        chars = [c for word in text.split() for c in word]
        return {"input_ids": [_char_id(c) for c in chars]}


class FakeMaskedLM:
    """Deterministic 'logits' generator recording every forward call."""

    def __init__(self) -> None:
        self.calls: list[torch.Tensor] = []
        self.attn: list[torch.Tensor] = []

    def to(self, device):  # noqa: ARG002
        return self

    def eval(self):
        return self

    def parameters(self):
        return []

    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):  # noqa: ANN001
        self.calls.append(input_ids.cpu())
        self.attn.append(attention_mask.cpu())
        logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], VOCAB)
        for r in range(input_ids.shape[0]):
            g = torch.Generator().manual_seed(int(input_ids[r].sum()) % (2**31 - 1))
            logits[r] = torch.randn(input_ids.shape[1], VOCAB, generator=g)
        return SimpleNamespace(logits=logits)


def _scorer() -> tuple[ClozeContextScorer, FakeMaskedLM]:
    """Build a scorer wired to the fake tokenizer/model."""
    lm = FakeMaskedLM()
    return ClozeContextScorer(device="cpu", tokenizer=FakeTokenizer(), model=lm), lm


class TestClozeContextScorer:
    def test_per_position_shape_and_determinism(self):
        scorer, _ = _scorer()
        hyp = ["the", "cat", "sat"]
        words = ["dog", "can"]
        a = scorer.per_position_scores(hyp, words)
        b = scorer.per_position_scores(hyp, words)
        assert a.shape == (2, 3)
        assert np.array_equal(a, b)

    def test_mask_placed_at_each_candidate_subword(self):
        scorer, lm = _scorer()
        hyp = ["alpha", "beta", "gamma"]
        scorer.per_position_scores(hyp, ["dog"], positions=[1])
        n_l = len(FakeTokenizer()("alpha")["input_ids"])  # 5 chars
        sub = scorer._word_subwords("dog")  # char ids in order
        rows = [row for call in lm.calls for row in call]
        assert len(rows) == len(sub)
        for m, seq_ids in enumerate(rows):
            seq = seq_ids.tolist()
            assert seq[0] == CLS and seq[-1] == SEP
            assert seq.count(MASK) == 1
            assert seq.index(MASK) == 1 + n_l + m
            # the other candidate subword slots stay intact, in order
            for j in range(len(sub)):
                if j != m:
                    assert seq[1 + n_l + j] == sub[j]

    def test_attention_mask_marks_padding(self):
        scorer, lm = _scorer()
        hyp = ["a", "bb", "c"]
        # ragged: 'dog' (3 chars) vs 'elephant' (8 chars) at the same position
        scorer.per_position_scores(hyp, ["dog", "elephant"], positions=[0])
        saw_padding = False
        for ids, attn in zip(lm.calls, lm.attn):
            width = ids.shape[1]
            for r in range(ids.shape[0]):
                real = int(attn[r].sum())
                assert (attn[r, :real] == 1).all()
                assert (attn[r, real:] == 0).all()
                saw_padding |= real < width
        assert saw_padding  # right-padding present in the ragged batch

    def test_score_words_is_max_over_positions(self):
        scorer, _ = _scorer()
        hyp = ["the", "quick", "brown", "fox"]
        words = ["jump", "lazy"]
        per = scorer.per_position_scores(hyp, words)
        agg = scorer.score_words(hyp, words)
        assert np.allclose(agg, per.max(axis=1))

    def test_empty_hypothesis_scores_zero(self):
        scorer, _ = _scorer()
        out = scorer.score_words([], ["dog"])
        assert out.shape == (1,)
        assert np.allclose(out, 0.0)

    def test_position_window_subset(self):
        scorer, _ = _scorer()
        hyp = ["a", "b", "c", "d", "e"]
        per_all = scorer.per_position_scores(hyp, ["dog"])
        per_win = scorer.per_position_scores(hyp, ["dog"], positions=[1, 2, 3])
        assert per_win.shape == (1, 3)
        assert np.allclose(per_win[0], per_all[0][[1, 2, 3]])


class TestTraceScorers:
    def test_lexical(self):
        s = LexicalTraceScorer()
        out = s.score_words(["The", "cat"], ["cat", "dog", "THE"])
        assert out.tolist() == [1.0, 0.0, 1.0]

    def test_phonesim_adapter(self):
        s = PhonesimTraceScorer(lambda w, hyp: 0.9 if w == "cat" else 0.1)
        out = s.score_words(["cat", "dog"], ["cat", "bird"])
        assert out.tolist() == [0.9, 0.1]


class _ConstScorer:
    """Component double returning fixed per-word scores."""

    def __init__(self, values: list[float]) -> None:
        self.values = values

    def score_words(self, hyp_tokens, words):  # noqa: ANN001, ARG002
        return np.asarray(self.values[: len(words)])


class TestFusedContextScorer:
    def test_requires_fit(self):
        f = FusedContextScorer({"a": _ConstScorer([1.0])})
        with pytest.raises(RuntimeError):
            f.score_words(["x"], ["y"])

    def test_missing_cal_raises(self):
        f = FusedContextScorer({"a": _ConstScorer([1.0]), "b": _ConstScorer([2.0])})
        with pytest.raises(KeyError):
            f.fit_stats({"a": [np.asarray([0.0, 1.0])]})

    def test_z_normalization_and_weights(self):
        comp_a = _ConstScorer([1.0, 3.0])
        comp_b = _ConstScorer([10.0, 20.0])
        f = FusedContextScorer({"a": comp_a, "b": comp_b}, weights={"a": 1.0, "b": 2.0})
        f.fit_stats({
            "a": [np.asarray([1.0, 3.0])],
            "b": [np.asarray([10.0, 20.0])],
        })
        out = f.score_words(["x"], ["p", "q"])
        # a: mean 2 std 1 -> z = -1, +1 -> weight 1
        # b: mean 15 std 5 -> z = -1, +1 -> weight 2
        assert np.allclose(out, [-3.0, 3.0])


class TestSelectionHelpers:
    def test_topk_basic(self):
        m = topk_mask(np.asarray([0.1, 0.5, 0.3, 0.9]), 2)
        assert m.tolist() == [False, True, False, True]

    def test_topk_seed_ties_deterministic(self):
        s = np.zeros(6)
        m1 = topk_mask(s, 3, rng_seed=42)
        m2 = topk_mask(s, 3, rng_seed=42)
        assert m1.tolist() == m2.tolist()
        assert m1.sum() == 3

    def test_topk_edges(self):
        s = np.asarray([0.2])
        assert topk_mask(s, 0).sum() == 0
        assert topk_mask(s, 5).sum() == 1

    def test_threshold(self):
        m = threshold_mask(np.asarray([0.1, 0.5, 0.9]), 0.5)
        assert m.tolist() == [False, True, True]

    def test_threshold_at_fpr(self):
        scores = np.asarray([0.9, 0.8, 0.2, 0.1])
        labels = np.asarray([1, 1, 0, 0])
        thr, tpr, fpr = threshold_at_fpr(scores, labels, 0.0)
        assert fpr <= 0.0
        assert tpr >= 0.99  # smallest feasible threshold keeps both positives
        _thr2, tpr2, fpr2 = threshold_at_fpr(scores, labels, 0.5)
        assert fpr2 <= 0.5
        assert tpr2 == 1.0