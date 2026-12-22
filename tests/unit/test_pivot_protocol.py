"""Unit tests: pivot E2E protocol fix + LM/context scoring primitives.

Covers ``experiments/pivot_protocol.py`` (docs/PIVOT_E2E_PLAN.md):

- the spoken-hotword reference construction (the b_tokens=0 protocol fix);
- the b_tokens verification helper (fails on base-text references);
- phonetic similarity + first-pass confirmation scores;
- ECE / AUC / target-FPR threshold helpers.
"""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments"))

import pivot_protocol as pp  # noqa: E402  (experiments helper; needs sys.path above)


def _char_g2p(word: str) -> list:
    """Deterministic character-level g2p stub for tests.

    Args:
        word: Raw word.

    Returns:
        List of single-character "phonemes".
    """
    return list(word.lower())


def test_build_spoken_reference_inserts_hotword():
    """The corrected reference contains the hotword at the mapped position."""
    item = {
        "seg_id": "s1",
        "text": "OH WHAT A RECORD TO READ WHAT A PICTURE TO GAZE UPON",
        "word": "mess",
        "pos_span_s": [2.5, 3.0],
    }
    # 12 base tokens, insertion at 2.5/5.0 = 0.5 -> index 6
    ref = pp.build_spoken_reference(item, {"s1": 5.0})
    assert ref.count("mess") == 1
    assert ref[6] == "mess"
    assert len(ref) == 13
    assert ref[0] == "oh" and ref[-1] == "upon"


def test_build_spoken_reference_no_word_is_base():
    """Anti-context items (no hotword) keep the base tokens unchanged."""
    item = {"seg_id": "s1", "text": "SIRE HE SAID YOUR MAJESTY", "word": None,
            "pos_span_s": None}
    ref = pp.build_spoken_reference(item, {"s1": 4.0})
    assert ref == ["sire", "he", "said", "your", "majesty"]


def test_build_spoken_reference_duration_fallback():
    """Without segment durations the audio duration is used as fallback."""
    item = {"seg_id": "x", "text": "a b c d", "word": "zz", "pos_span_s": [1.0, 1.5]}
    ref = pp.build_spoken_reference(item, None, audio_dur_s=4.0)
    assert ref == ["a", "zz", "b", "c", "d"]  # 1.0/4.0 * 4 tokens = index 1


def test_b_tokens_verification_passes_on_fixed_protocol():
    """Fixed references give every positive item b_tokens >= 1."""
    item = {"seg_id": "s1", "text": "alpha beta gamma", "word": "hot",
            "pos_span_s": [1.0, 1.4]}
    ref = pp.build_spoken_reference(item, {"s1": 3.0})
    stats = pp.b_tokens_verification([ref], [["hot", "distractor"]])
    assert stats["pass"] is True
    assert stats["n_zero_b_tokens"] == 0
    assert stats["mean_b_tokens"] == 1.0


def test_b_tokens_verification_fails_on_base_text():
    """The historical bug: base-text references yield b_tokens = 0."""
    refs = [["alpha", "beta", "gamma"]]
    stats = pp.b_tokens_verification(refs, [["hot", "distractor"]])
    assert stats["pass"] is False
    assert stats["n_zero_b_tokens"] == 1


def test_phonesim_identical_and_unrelated():
    """Identical words score 1.0; unrelated words score low."""
    assert pp.phonesim("mess", "mess", _char_g2p) == 1.0
    assert pp.phonesim("mess", "mess", _char_g2p) == 1.0
    near = pp.phonesim("count", "countd", _char_g2p)
    far = pp.phonesim("count", "zzqx", _char_g2p)
    assert near > far
    assert pp.phonesim("", "abc", _char_g2p) == 0.0


def test_first_pass_confirmation_is_max_over_tokens():
    """Confirmation = max similarity between word and hypothesis tokens."""
    hyp = ["the", "quick", "brown"]
    s = pp.first_pass_confirmation(hyp, "quik", _char_g2p)
    assert s == max(pp.phonesim("quik", t, _char_g2p) for t in hyp)
    assert s > pp.phonesim("quik", "the", _char_g2p)
    assert pp.first_pass_confirmation([], "abc", _char_g2p) == 0.0


def test_compute_ece_perfect_and_degenerate():
    """Perfectly calibrated predictions give ECE 0; constant 1.0 gives 0.5."""
    probs = np.asarray([0.0] * 5 + [1.0] * 5)
    labels = np.asarray([0] * 5 + [1] * 5)
    assert pp.compute_ece(probs, labels) == 0.0
    constant = np.ones(100)
    labels2 = np.asarray([0] * 50 + [1] * 50)
    assert abs(pp.compute_ece(constant, labels2) - 0.5) < 1e-9


def test_auc_score_separable_and_chance():
    """AUC is 1.0 for perfectly separated scores and ~0.5 for ties."""
    scores = np.asarray([0.1, 0.2, 0.8, 0.9])
    labels = np.asarray([0, 0, 1, 1])
    assert pp.auc_score(scores, labels) == 1.0
    assert pp.auc_score(np.ones(10), np.asarray([0] * 5 + [1] * 5)) == 0.5


def test_threshold_at_fpr_respects_target_and_maximizes_tpr():
    """The chosen threshold keeps FPR <= target and is the smallest feasible."""
    scores = np.asarray([0.0, 0.1, 0.2, 0.9, 0.95])
    labels = np.asarray([0, 0, 0, 1, 1])
    thr, tpr, fpr = pp.threshold_at_fpr(scores, labels, 0.0)
    assert fpr <= 0.0 + 1e-9
    assert tpr == 1.0
    thr2, tpr2, fpr2 = pp.threshold_at_fpr(scores, labels, 0.5)
    assert fpr2 <= 0.5
    assert tpr2 == 1.0
    # ascending scan: 0.0/0.1 give FPR 1.0; 0.2 gives FPR 1/3 <= 0.5 (first feasible)
    assert thr2 == 0.2
    assert abs(fpr2 - 1.0 / 3.0) < 1e-9