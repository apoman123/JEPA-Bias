"""Unit tests: hotword lists, near-miss generation, mining, synthetic corpus."""

import numpy as np
import pytest

from prever_bias.data.hotwords import (
    assert_disjoint,
    bias_word_counts,
    build_near_miss_pairs,
    distractor_sampling,
    levenshtein,
    phoneme_substitution_variants,
    split_vocab,
    stub_char_for_symbol,
    vocab_stats,
)
from prever_bias.data.insertion import make_synthetic_hotwords
from prever_bias.data.mining import audit_sample, mine_false_accepts, pool_summary
from prever_bias.data.synthetic import make_synthetic_background, make_speech_like_bursts
from prever_bias.models.text_tower import stub_g2p


def test_levenshtein():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("abc", "abc") == 0
    assert levenshtein("", "ab") == 2
    assert levenshtein(["a", "b"], ["a", "x"]) == 1


def test_split_vocab_disjoint_and_sized():
    words = [f"w{i:03d}" for i in range(100)]
    freq = {w: i for i, w in enumerate(words)}  # w000 most frequent
    splits = split_vocab(words, freq_rank=freq, ratios=(0.7, 0.1, 0.2), seed=0)
    assert_disjoint(splits)
    total = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
    assert total == 100
    assert 65 <= len(splits["train"]) <= 75  # rounding per band shifts counts
    assert 5 <= len(splits["val"]) <= 15
    # stratification: every band contributes to train
    assert any(w in splits["train"] for w in words[:25])
    assert any(w in splits["train"] for w in words[75:])


def test_split_vocab_bad_ratios():
    with pytest.raises(ValueError):
        split_vocab(["a", "b"], ratios=(0.5, 0.1, 0.1))


def test_assert_disjoint_raises_on_leak():
    with pytest.raises(ValueError):
        assert_disjoint({"train": ["a", "b"], "test": ["b"]})


def test_near_miss_pairs_within_edit_distance():
    words = make_synthetic_hotwords(8, rng=np.random.default_rng(7))
    pairs = build_near_miss_pairs(words, n_variants=1, seed=0)
    assert len(pairs) > 0
    for w, near in pairs:
        assert near != w
        d = levenshtein(stub_g2p(w), stub_g2p(near))
        assert d <= 2


def test_phoneme_substitution_variants_deterministic_and_bounded():
    phonemes = ["p01", "p02", "p03"]
    inventory = ["p01", "p02", "p03", "p04"]
    v1 = phoneme_substitution_variants(phonemes, inventory, max_edits=2, limit=20)
    v2 = phoneme_substitution_variants(phonemes, inventory, max_edits=2, limit=20)
    assert v1 == v2
    for v in v1:
        assert levenshtein(v, phonemes) <= 2
        assert v != phonemes


def test_stub_char_inverse():
    for sym in ["p00", "p31", "p63"]:
        assert stub_g2p(stub_char_for_symbol(sym)) == [sym]


def test_distractor_sampling_excludes_and_sizes():
    pool = [f"d{i}" for i in range(10)]
    sampled = distractor_sampling(pool, 5, exclude={"d0", "d1"}, seed=0)
    assert len(sampled) == 5
    assert not ({"d0", "d1"} & set(sampled))
    assert distractor_sampling(pool, 0) == []
    assert len(distractor_sampling(["a"], 5)) == 1


def test_vocab_stats():
    stats = vocab_stats(["kato", "tuseni"])
    assert stats["n_words"] == 2
    assert stats["avg_chars"] == 5.0
    assert stats["unique_symbols"] > 0


def test_bias_word_counts():
    over = bias_word_counts(
        ["cuda", "cuda", "sky"], ["cuda", "sky"], {"cuda", "sky"}
    )
    assert over["cuda"] == 1
    assert "sky" not in over


def test_mine_false_accepts_set_difference():
    vocab = {"cuda", "cloud"}
    audios = {"u1": np.zeros(10, dtype=np.float32)}
    refs = {"u1": ["the", "sky"]}

    def asr_fn(audio):
        return ["the", "cuda", "sky"]  # hallucinates "cuda"

    pool = mine_false_accepts(asr_fn, audios, refs, vocab)
    assert len(pool) == 1
    assert pool[0].word == "cuda"
    assert pool[0].audio_id == "u1"


def test_mine_accepts_confidence_tuple():
    vocab = {"cuda"}
    audios = {"u1": np.zeros(4, dtype=np.float32)}
    refs = {"u1": []}

    def asr_fn(audio):
        return (["cuda"], [0.4])

    pool = mine_false_accepts(asr_fn, audios, refs, vocab)
    assert len(pool) == 1


def test_audit_sample_deterministic():
    vocab = {"w"}
    audios = {f"u{i}": np.zeros(2, dtype=np.float32) for i in range(20)}
    refs = {f"u{i}": [] for i in range(20)}

    def asr_fn(audio):
        return ["w"]

    pool = mine_false_accepts(asr_fn, audios, refs, vocab)
    s1 = audit_sample(pool, n=5, seed=42)
    s2 = audit_sample(pool, n=5, seed=42)
    assert [h.audio_id for h in s1] == [h.audio_id for h in s2]
    assert len(s1) == 5


def test_pool_summary():
    summary = pool_summary(
        [
            type("H", (), {"audio_id": "a", "word": "w"})(),
            type("H", (), {"audio_id": "a", "word": "w"})(),
            type("H", (), {"audio_id": "b", "word": "z"})(),
        ]
    )
    assert summary["n_records"] == 3
    assert summary["n_utterances"] == 2
    assert summary["n_unique_words"] == 2


def test_synthetic_background_deterministic():
    a = make_synthetic_background(1.0, seed=5)
    b = make_synthetic_background(1.0, seed=5)
    c = make_synthetic_background(1.0, seed=6)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert float(np.abs(a).max()) <= 0.4 + 1e-6


def test_speech_like_bursts_amp():
    x = make_speech_like_bursts(2.0, burst_spec=[(0.8, 1.2)])
    burst_region = x[int(0.9 * 16000) : int(1.1 * 16000)]
    quiet_region = x[: int(0.2 * 16000)]
    assert float(np.sqrt(np.mean(burst_region**2))) > 10 * float(np.sqrt(np.mean(quiet_region**2)))