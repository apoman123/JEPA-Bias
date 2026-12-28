"""Unit tests: prefix-trie-constrained boosting (WS-C C2.2).

Covers entry/continuation semantics, bare+prefixed variants, max-weight
convention for shared ids, prefix-map correctness, and the per-row
processor state machine (torch-skipped where unavailable).
"""

from __future__ import annotations

import pytest

from jepa_bias.integration.trie_boost import (
    TrieConstrainedBoost,
    WordSequences,
    build_word_sequences,
)


def _ws(bare, prefixed):
    return WordSequences(bare=list(bare), prefixed=list(prefixed))


@pytest.fixture()
def simple():
    """Two EN-like words: 'cloud' (2 tokens) + 'aurum' (1 token)."""
    return {
        "cloud": _ws([101, 102], [201, 202]),
        "aurum": _ws([103], [203]),
    }


def test_entry_boost_unconditional(simple):
    t = TrieConstrainedBoost(simple, None, magnitude=4.0)
    # Empty generation + non-matching generation: entry ids fire always.
    for gen in ([], [999], [101]):
        b = t.row_boost(gen)
        assert b[101] == pytest.approx(4.0)  # bare entry
        assert b[201] == pytest.approx(4.0)  # prefixed entry
        assert b[103] == pytest.approx(4.0)  # single-token word entry
        assert b[203] == pytest.approx(4.0)


def test_continuation_fires_only_on_prefix_match(simple):
    t = TrieConstrainedBoost(simple, None, magnitude=4.0)
    # 'cloud' bare = [101, 102]: continuation 102 fires iff tail == [101].
    b = t.row_boost([55, 101])
    assert b[102] == pytest.approx(4.0)  # prefix matched -> continuation
    b = t.row_boost([55, 77])
    assert 102 not in b  # no match -> no continuation boost
    b = t.row_boost([101])
    assert b[102] == pytest.approx(4.0)
    # Longer tail that still ends with the prefix matches (suffix semantics).
    b = t.row_boost([77, 55, 101])
    assert b[102] == pytest.approx(4.0)


def test_completed_word_has_no_continuation(simple):
    t = TrieConstrainedBoost(simple, None, magnitude=4.0)
    # 'cloud' bare fully generated ([101,102]): the word is complete --
    # no continuation token exists past it, and no word starts with 102,
    # so only the unconditional entry ids fire.
    b = t.row_boost([101, 102])
    assert set(b.keys()) == {101, 201, 103, 203}


def test_prefixed_variant_continuation():
    t = TrieConstrainedBoost({"cloud": _ws([101, 102], [201, 202, 204])},
                             None, magnitude=2.0)
    b = t.row_boost([201, 202])
    assert b[204] == pytest.approx(2.0)  # prefixed continuation fires
    b2 = t.row_boost([101, 202])
    assert 204 not in b2  # mixed tail matches neither variant


def test_weights_and_max_convention():
    seqs = {
        "ab": _ws([10, 11], [20, 21]),
        "ac": _ws([10, 12], [20, 22]),
    }
    t = TrieConstrainedBoost(seqs, {"ab": 1.0, "ac": 0.5}, magnitude=4.0)
    # Entry: both share token 10 (bare) / 20 (prefixed) -> max weight wins.
    b = t.row_boost([])
    assert b[10] == pytest.approx(4.0)
    assert b[20] == pytest.approx(4.0)
    # Tail [10]: both continuations fire; token ids differ (11 vs 12).
    b = t.row_boost([10])
    assert b[11] == pytest.approx(4.0)
    assert b[12] == pytest.approx(2.0)
    # Shared continuation id across words -> max.
    seqs2 = {"ab": _ws([10, 11], []), "xb": _ws([99, 11], [])}
    t2 = TrieConstrainedBoost(seqs2, {"ab": 0.25, "xb": 0.75}, magnitude=4.0)
    b = t2.row_boost([10])
    assert b[11] == pytest.approx(4.0 * 0.25)  # only 'ab' matches tail [10]
    b = t2.row_boost([99])
    assert b[11] == pytest.approx(4.0 * 0.75)


def test_prefix_map_structure(simple):
    t = TrieConstrainedBoost(simple, None, magnitude=1.0)
    # Continuation keys exist only for words with length >= 2: 'cloud'
    # (bare first token 101, prefixed first token 201). Single-token
    # 'aurum' contributes entry ids only, no continuation keys.
    assert set(t.prefix_map[1].keys()) == {(101,), (201,)}
    assert set(t.prefix_map.keys()) == {1}
    assert t.max_len == 2
    assert set(t.entry_ids.keys()) == {101, 103, 201, 203}


def test_build_word_sequences_with_fake_tokenizer():
    class FakeTok:
        table = {"cloud": [101, 102], " cloud": [201, 202], "x": [7],
                 " x": [8, 7]}

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": self.table.get(
                text, [ord(c) % 300 for c in text])}

    out = build_word_sequences(FakeTok(), ["cloud", "x"])
    assert out["cloud"].bare == [101, 102]
    assert out["cloud"].prefixed == [201, 202]
    assert out["x"].bare == [7]


def test_processor_state_machine(torch_available=True):
    import torch
    pytest.importorskip("torch")
    from jepa_bias.integration.trie_boost import TrieConstrainedLogitsProcessor

    seqs = {"cloud": _ws([101, 102], [201, 202])}
    t = TrieConstrainedBoost(seqs, None, magnitude=4.0)
    proc = TrieConstrainedLogitsProcessor([t])
    vocab = 300
    prompt = torch.tensor([[1, 2, 3, 4]])  # fake decoder prompt (width 4)
    scores = torch.zeros(1, vocab)
    out = proc(prompt, scores)
    # First call: prompt width captured; no generated tokens -> entry only.
    assert proc._prompt_width == 4
    assert out[0, 101] == pytest.approx(4.0)
    assert out[0, 102] == 0.0
    # Second call: generated [101] appended -> continuation 102 fires.
    prompt2 = torch.tensor([[1, 2, 3, 4, 101]])
    scores2 = torch.zeros(1, vocab)
    out2 = proc(prompt2, scores2)
    assert out2[0, 102] == pytest.approx(4.0)