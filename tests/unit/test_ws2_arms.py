"""Unit tests for the WS2 (unified-harness baseline comparison) additions: ws2_arms helpers + the
run_v2_core pool-extension hook. Pure-CPU only (no models, no GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))

import ws2_arms  # noqa: E402


# ---------------------------------------------------------------------------
# pool extension (N=2000)
# ---------------------------------------------------------------------------

def _vocab(core=("alpha", "beta"), distractors=("gamma", "delta"),
           rare_pool=("alpha", "beta", "gamma", "delta", "eps", "zeta"),
           blocks=None):
    return {
        "core": list(core),
        "distractors": list(distractors),
        "rare_pool": list(rare_pool),
        "blocks": blocks or {"train": ["t1"], "gate": ["g1"],
                             "e2e": ["alpha"]},
    }


def test_rare_extra_words_excludes_core_and_distractors():
    extra = ws2_arms.rare_extra_words(_vocab())
    assert extra == ["eps", "zeta"]  # sorted, deterministic


def test_rare_extra_words_is_deterministic():
    v = _vocab()
    assert ws2_arms.rare_extra_words(v) == ws2_arms.rare_extra_words(v)


def test_rare_extra_words_raises_on_block_leak():
    v = _vocab(blocks={"e2e": ["eps"]})  # eps is a block word
    with pytest.raises(ValueError, match="leaked"):
        ws2_arms.rare_extra_words(v)


def test_extend_pool_appends_and_dedupes():
    v = _vocab()
    ext = ws2_arms.extend_pool(v)
    assert ext["distractors"] == ["gamma", "delta", "eps", "zeta"]
    # other fields untouched
    assert ext["core"] == v["core"]
    assert ext["blocks"] == v["blocks"]
    # original not mutated
    assert v["distractors"] == ["gamma", "delta"]


def test_extend_pool_dedupes_overlap():
    v = _vocab(rare_pool=("alpha", "gamma", "eps"))
    ext = ws2_arms.extend_pool(v)
    assert ext["distractors"] == ["gamma", "delta", "eps"]


# ---------------------------------------------------------------------------
# LM prior
# ---------------------------------------------------------------------------

def test_lm_rel_weights_max_normalized_with_floor():
    scores = {"w1": -1.0, "w2": -3.0, "w3": -20.0}
    w = ws2_arms.lm_rel_weights(["w1", "w2", "w3"], scores, floor=0.05)
    assert w["w1"] == pytest.approx(1.0)
    assert w["w2"] == pytest.approx(0.25)  # 2**-3 / 2**-1
    assert w["w3"] == pytest.approx(0.05)  # floored (2**-19 << 0.05)
    assert all(0.05 <= x <= 1.0 for x in w.values())


def test_lm_rel_weights_empty_list():
    assert ws2_arms.lm_rel_weights([], {"a": -1.0}) == {}


def test_build_lm_counts_and_score_word():
    texts = ["the cat sat on the mat", "the cat sat", "a dot is a dot"]
    counts, totals = ws2_arms.build_lm_counts(texts)
    assert totals[1] == sum(counts[1].values())
    # "cat" occurs often -> should score above a rare word
    s_cat = ws2_arms.lm_score_word(counts, totals, "cat")
    s_rare = ws2_arms.lm_score_word(counts, totals, "zzqx")
    assert s_cat > s_rare
    assert np.isfinite(s_cat) and np.isfinite(s_rare)


def test_lm_score_word_empty_is_finite_floor():
    counts, totals = ws2_arms.build_lm_counts(["abc"])
    assert ws2_arms.lm_score_word(counts, totals, "") == -20.0


# ---------------------------------------------------------------------------
# CTC spotter pieces (fake processor / synthetic posteriors)
# ---------------------------------------------------------------------------

class _FakeTok:
    """Minimal tokenizer stub: uppercase vocab like wav2vec2-base-960h."""

    def __init__(self):
        self._vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
        for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ'", start=4):
            self._vocab[c] = i

    def get_vocab(self):
        return dict(self._vocab)

    def convert_tokens_to_ids(self, t):
        return self._vocab.get(t)


class _FakeProc:
    def __init__(self):
        self.tokenizer = _FakeTok()


def test_word_char_ids_uppercases_and_pads():
    proc = _FakeProc()
    char_ids, lens = ws2_arms._word_char_ids(proc, ["ab", "c"])
    # 'a'->4, 'b'->5, 'c'->6 in the fake vocab; row padded to width 2
    assert char_ids.tolist() == [[4, 5], [6, 0]]
    assert lens.tolist() == [2, 1]


def test_word_char_ids_unknown_char_maps_to_zero():
    proc = _FakeProc()
    char_ids, lens = ws2_arms._word_char_ids(proc, ["a1"])
    assert char_ids.tolist() == [[4, 0]]  # '1' unmapped -> 0
    assert lens.tolist() == [2]


def test_ctc_alignment_scores_prefers_matching_word():
    # Synthetic posteriors: frames strongly favor a,b,a then blank.
    # V=8 vocab ids: 0=blank, 4='A', 5='B'.
    V = 8
    T = 6
    logp = np.full((T, V), -10.0)
    logp[0, 4] = 0.0   # A
    logp[1, 5] = 0.0   # B
    logp[2, 4] = 0.0   # A
    logp[3, 0] = 0.0   # blank
    logp[4, 0] = 0.0
    logp[5, 0] = 0.0
    # normalize rows like log_softmax
    logp = logp - np.log(np.exp(logp).sum(axis=1, keepdims=True))
    char_ids = np.asarray([[4, 5, 4], [5, 4, 5]], dtype=np.int64)
    lens = np.asarray([3, 3], dtype=np.int64)
    scores = ws2_arms.ctc_alignment_scores(logp, char_ids, lens, blank_id=0)
    assert scores.shape == (2,)
    assert np.isfinite(scores).all()
    # "ABA" matches the frame sequence; "BAB" should align worse
    assert scores[0] > scores[1]


def test_ctc_alignment_scores_repeated_char_needs_blank():
    # CTC cannot emit 'AA' from two adjacent A frames without a blank.
    V = 8
    T = 4
    logp = np.full((T, V), -10.0)
    logp[0, 4] = 0.0
    logp[1, 4] = 0.0   # adjacent A (no blank between)
    logp[2, 0] = 0.0
    logp[3, 0] = 0.0
    logp = logp - np.log(np.exp(logp).sum(axis=1, keepdims=True))
    char_ids = np.asarray([[4, 4]], dtype=np.int64)
    lens = np.asarray([2], dtype=np.int64)
    s = ws2_arms.ctc_alignment_scores(logp, char_ids, lens, blank_id=0)[0]
    assert np.isfinite(s)


# ---------------------------------------------------------------------------
# exact McNemar
# ---------------------------------------------------------------------------

def test_mcnemar_known_values():
    assert ws2_arms.mcnemar_exact(0, 0) == 1.0
    # b=5, c=0: n=5, tail = C(5,0)=1 -> p = 2/32 = 0.0625
    assert ws2_arms.mcnemar_exact(5, 0) == pytest.approx(0.0625)
    # b=10, c=0: n=10, tail=1 -> p = 2/1024
    assert ws2_arms.mcnemar_exact(10, 0) == pytest.approx(2.0 / 1024.0)
    # symmetric
    assert ws2_arms.mcnemar_exact(3, 7) == ws2_arms.mcnemar_exact(7, 3)
    # perfectly balanced -> p = 1
    assert ws2_arms.mcnemar_exact(4, 4) == pytest.approx(1.0)
    # large discordance -> tiny p, bounded in [0, 1]
    p = ws2_arms.mcnemar_exact(50, 5)
    assert 0.0 < p < 1e-6


def test_mcnemar_bounds():
    for b, c in [(0, 1), (1, 0), (2, 2), (100, 0), (0, 100)]:
        p = ws2_arms.mcnemar_exact(b, c)
        assert 0.0 <= p <= 1.0


# ---------------------------------------------------------------------------
# run_v2_core.effective_vocab hook (guard: N <= base pool -> unchanged)
# ---------------------------------------------------------------------------

def test_effective_vocab_passthrough_and_extension():
    import run_v2_core as v2

    v = _vocab(core=("a", "b"), distractors=("c", "d"),
               rare_pool=("a", "b", "c", "d", "e"))
    # N within the base pool: identical object, no extension
    assert v2.effective_vocab(v, 4) is v
    assert v2.effective_vocab(v, 0) is v
    # N beyond the base pool: extended copy
    ext = v2.effective_vocab(v, 5)
    assert ext is not v
    assert "e" in ext["distractors"]
    assert v["distractors"] == ["c", "d"]  # original untouched
    # vocab without rare_pool: never extends
    v2_ = {k: val for k, val in v.items() if k != "rare_pool"}
    assert v2.effective_vocab(v2_, 99) is v2_