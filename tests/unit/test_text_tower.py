"""Unit tests: phoneme/subword text tower and stub G2P."""

import math

import torch

from prever_bias.data.hotwords import stub_char_for_symbol
from prever_bias.models.text_tower import (
    PhonemeSubwordTower,
    build_vocab,
    char_tokens,
    encode_sequences,
    stub_g2p,
)

WORDS = ["katoromi", "tuseni", "mivador", "katoromi2"]


def test_stub_g2p_deterministic():
    a = stub_g2p("kato")
    b = stub_g2p("kato")
    assert a == b
    assert len(a) == 4
    assert all(s.startswith("p") and len(s) == 3 for s in a)


def test_stub_char_inverse_consistency():
    for sym in ["p00", "p07", "p42", "p63"]:
        ch = stub_char_for_symbol(sym)
        assert stub_g2p(ch) == [sym]


def test_stub_char_rejects_bad_symbol():
    import pytest

    with pytest.raises(ValueError):
        stub_char_for_symbol("x42")


def test_build_vocab_pad_reserved():
    pv, cv = build_vocab(WORDS)
    assert pv["<pad>"] == 0
    assert cv["<pad>"] == 0
    assert len(pv) > 1 and len(cv) > 1
    # every word's symbols are in the vocab
    for w in WORDS:
        assert all(s in pv for s in stub_g2p(w))
        assert all(c in cv for c in char_tokens(w))


def test_encode_sequences_pads_to_max_len():
    pv, _ = build_vocab(WORDS)
    seqs = [stub_g2p("ab"), stub_g2p("abcd")]
    ids = encode_sequences(seqs, pv)
    assert ids.shape == (2, 4)
    assert int(ids[0, 2]) == 0 and int(ids[0, 3]) == 0  # padded
    assert int(ids[1, 0]) == pv[stub_g2p("abcd")[0]]


def test_tower_shape_and_unit_norm():
    pv, cv = build_vocab(WORDS)
    tower = PhonemeSubwordTower(n_phonemes=len(pv), n_chars=len(cv), d_out=32)
    ph = encode_sequences([stub_g2p(w) for w in WORDS[:2]], pv)
    ch = encode_sequences([char_tokens(w) for w in WORDS[:2]], cv)
    e_h = tower(ph, ch)
    assert e_h.shape == (2, 32)
    norms = e_h.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(2), atol=1e-5)


def test_different_words_different_embeddings():
    pv, cv = build_vocab(WORDS)
    tower = PhonemeSubwordTower(n_phonemes=len(pv), n_chars=len(cv), d_out=32)
    ph = encode_sequences([stub_g2p("kato"), stub_g2p("zzzz")], pv)
    ch = encode_sequences([char_tokens("kato"), char_tokens("zzzz")], cv)
    e = tower(ph, ch)
    cos = float(torch.nn.functional.cosine_similarity(e[0].detach(), e[1].detach(), dim=0))
    assert cos < 0.99
    assert math.isfinite(cos)