"""Integration tests: sparse-mask logits fusion and CTC dynamic-vocab boosting."""

import torch

from prever_bias.integration.dyn_vocab import (
    SpanBoost,
    boost_spans,
    ctc_greedy_decode,
    verified_span_boosts,
)
from prever_bias.integration.logits_fusion import (
    MockLLMAsr,
    apply_fusion,
    greedy_decode_with_fusion,
    verified_token_bias,
    words_to_token_ids,
)


# ---------- logits fusion ----------

def test_mock_baseline_decodes_cloud():
    mock = MockLLMAsr()
    assert mock.transcribe(verified_words=[], alpha_gate=0.5, max_len=2)[0] == "cloud"


def test_verified_hotword_flips_argmax():
    mock = MockLLMAsr()
    # cuda base 0.6 + 0.5 > cloud 1.0
    assert mock.transcribe(verified_words=["cuda"], alpha_gate=0.5, max_len=2)[0] == "cuda"


def test_alpha_below_gap_does_not_flip():
    mock = MockLLMAsr()
    # cuda 0.6 + 0.3 = 0.9 < cloud 1.0
    assert mock.transcribe(verified_words=["cuda"], alpha_gate=0.3, max_len=2)[0] == "cloud"


def test_sparse_mask_leaves_other_tokens_alone():
    mock = MockLLMAsr()
    # verifying a non-hotword token must not change the decode
    assert mock.transcribe(verified_words=["the"], alpha_gate=0.5, max_len=2)[0] == "cloud"
    bias = verified_token_bias(len(mock.vocab), [mock.vocab["the"]], 0.5)
    assert float(bias[mock.vocab["cloud"]]) == 0.0
    assert float(bias[mock.vocab["the"]]) == 0.5
    assert float(bias.sum()) == 0.5


def test_relative_order_of_unverified_preserved():
    mock = MockLLMAsr()
    base = torch.tensor(mock.base_logits)
    bias = verified_token_bias(len(mock.vocab), [mock.vocab["cuda"]], 0.5)
    fused = apply_fusion(base, bias)
    unverified = [i for i in range(len(mock.vocab)) if i != mock.vocab["cuda"]]
    order_base = sorted(unverified, key=lambda i: -float(base[i]))
    order_fused = sorted(unverified, key=lambda i: -float(fused[i]))
    assert order_base == order_fused


def test_words_to_token_ids_skips_unknown():
    mock = MockLLMAsr()
    ids = words_to_token_ids(["cuda", "not_in_vocab", "the"], mock.vocab)
    assert ids == [mock.vocab["cuda"], mock.vocab["the"]]


def test_greedy_decode_eos_stop():
    mock = MockLLMAsr()
    ids = greedy_decode_with_fusion(
        mock.logits_fn, n_steps=10, vocab_size=len(mock.vocab),
        verified_token_ids=[], alpha_gate=0.0, eos_id=mock.vocab["<eos>"],
    )
    assert mock.vocab["<eos>"] not in ids  # never reached eos (cloud dominates)
    assert len(ids) == 10


# ---------- CTC dynamic vocabulary ----------

def _frame_logits(pattern):
    """Build (T, V) logits where each frame's argmax follows pattern."""
    v = 5
    logits = torch.full((len(pattern), v), -10.0)
    for t, tok in enumerate(pattern):
        logits[t, tok] = 5.0
    return logits


def test_ctc_greedy_collapses_and_drops_blanks():
    logits = _frame_logits([0, 0, 2, 2, 2, 0, 3])
    assert ctc_greedy_decode(logits, blank_id=0) == [2, 3]


def test_boost_changes_only_targeted_span():
    logits = _frame_logits([0, 0, 2, 2, 2, 2])
    # bonus must exceed the base logit gap (5 vs -10) to flip the argmax
    boosted = boost_spans(logits, [SpanBoost(start=4, end=6, token_ids=[3], bonus=20.0)])
    assert ctc_greedy_decode(boosted, blank_id=0) == [2, 3]
    # input unchanged
    assert ctc_greedy_decode(logits, blank_id=0) == [2]


def test_boost_on_blank_span_is_noop():
    logits = _frame_logits([0, 0, 2, 2])
    boosted = boost_spans(logits, [SpanBoost(start=0, end=2, token_ids=[3], bonus=5.0)])
    assert ctc_greedy_decode(boosted, blank_id=0) == [2]  # blanks still win frames 0-1


def test_boost_out_of_range_span_clamped():
    logits = _frame_logits([1, 1])
    boosted = boost_spans(logits, [SpanBoost(start=-5, end=99, token_ids=[2], bonus=20.0)])
    assert boosted.shape == logits.shape
    assert ctc_greedy_decode(boosted, blank_id=0) == [2]


def test_verified_span_boosts_skips_unknown_words():
    word_to_tokens = {"cuda": [3, 4]}
    boosts = verified_span_boosts(
        spans=[(0, 5), (10, 15)],
        word_to_tokens=word_to_tokens,
        verified_words=["cuda", "mystery_word"],
        bonus=2.0,
    )
    assert len(boosts) == 1
    assert boosts[0].start == 0 and boosts[0].end == 5 and boosts[0].token_ids == [3, 4]