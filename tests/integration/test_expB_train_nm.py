"""Integration tests: experiment-B present-vs-nearmiss training batches.

Covers the explicit ``presence_label`` item-field extension to
``scoring.build_training_batches`` (experiment-B ``train_nm`` data
construction, docs/PHASE1_MODEB_EXPERIMENT_PLAN.md):

- label-1 items enter training with their recorded pos span;
- label-0 items with a recorded span (real near-miss anchors) place the
  candidate window at that span -- mirroring the gate near-miss scoring
  construction -- instead of the synthetic negative window;
- label-0 items without a span fall back to the synthetic window
  (absent-type negatives);
- batches carry ``presence_label`` and are label-mixed even without
  ``include_negatives``;
- items WITHOUT the field keep the historical behaviour (covered by
  test_modeb_improvements.py).
"""

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments"))

import scoring  # noqa: E402  (experiments helper; needs sys.path above)

from prever_bias.audio.frontend import LogMelFrontend
from prever_bias.data.hotwords import build_near_miss_pairs
from prever_bias.data.synthetic import make_synthetic_background
from prever_bias.models.text_tower import build_vocab, stub_g2p

# experiment-convention frontend/hop (scoring module constants: HOP=160)
EXP_SR = 16000
EXP_HOP = 160
WORDS = ["katoromi", "senzu", "philvar", "dormette", "vacline"]
NM_MAP = dict(build_near_miss_pairs(WORDS, n_variants=1, seed=0))


def _exp_frontend():
    return LogMelFrontend(sample_rate=EXP_SR, n_fft=400, hop=EXP_HOP, n_mels=16)


def _exp_vocab():
    return build_vocab(sorted(set(WORDS) | set(NM_MAP.values())), g2p_fn=stub_g2p)


def _expb_items():
    """2 present (label 1) + 2 near-miss (label 0, recorded decoy span)
    + 2 absent (label 0, no span) -- the experiment-B set layout."""
    waves = [make_synthetic_background(4.0, sample_rate=EXP_SR, seed=i) for i in range(6)]
    w1, w2, w3, w4 = WORDS[0], WORDS[1], WORDS[2], WORDS[3]
    items = [
        # present: ONLY w inserted; candidate anchor = pos occurrence
        {"inserted": True, "word": w1, "nm_word": NM_MAP.get(w1, w2),
         "pos_span_s": [0.5, 1.0], "nm_span_s": None,
         "class": "present", "presence_label": 1},
        {"inserted": True, "word": w2, "nm_word": NM_MAP.get(w2, w3),
         "pos_span_s": [1.5, 2.0], "nm_span_s": None,
         "class": "present", "presence_label": 1},
        # near-miss: ONLY w' inserted; anchor = the w' occurrence (decoy),
        # query word stays w -- gate near-miss construction mirrored
        {"inserted": True, "word": w3, "nm_word": NM_MAP.get(w3, w4),
         "pos_span_s": [1.0, 1.2], "nm_span_s": None, "span_is_decoy": True,
         "class": "nearmiss", "presence_label": 0},
        {"inserted": True, "word": w4, "nm_word": NM_MAP.get(w4, w1),
         "pos_span_s": [2.0, 2.2], "nm_span_s": None, "span_is_decoy": True,
         "class": "nearmiss", "presence_label": 0},
        # absent: no insertion; synthetic window at train time (Phase 1a)
        {"inserted": False, "word": WORDS[0], "nm_word": None,
         "pos_span_s": None, "nm_span_s": None,
         "class": "absent", "presence_label": 0},
        {"inserted": False, "word": WORDS[1], "nm_word": None,
         "pos_span_s": None, "nm_span_s": None,
         "class": "absent", "presence_label": 0},
    ]
    return waves, items


def test_expb_batches_labels_and_mixing():
    """Explicit presence labels drive selection; batches mix labels."""
    waves, items = _expb_items()
    pv, cv = _exp_vocab()
    batches = scoring.build_training_batches(
        waves, items, _exp_frontend(), pv, cv, stub_g2p,
        control_windows=4, batch_size=3, nm_fallback=list(WORDS), seed=7,
        # NOTE: include_negatives NOT passed -- explicit labels alone must
        # select all 6 items and trigger the label-mixing shuffle.
    )
    total = sum(b["mel"].shape[0] for b in batches)
    assert total == 6  # 2 present + 2 near-miss + 2 absent
    labels = torch.cat([b["presence_label"] for b in batches])
    assert labels.shape == (6,)
    assert sorted(labels.tolist()) == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    # every batch carries the label tensor (BCE needs it)
    assert all("presence_label" in b for b in batches)
    # the shuffle mixes labels: at least one batch contains both classes
    mixed = any(
        len(set(b["presence_label"].tolist())) == 2 for b in batches
    )
    assert mixed


def test_expb_nearmiss_anchor_is_the_recorded_decoy_span():
    """Label-0 items with a recorded span anchor the candidate window there.

    The near-miss items are recorded at 1.0 s and 2.0 s; at hop=160 /
    16 kHz those are frame 100 and frame 200. The candidate window of a
    routed near-miss item must start exactly there (NOT at a synthetic
    random window), mirroring how the gate near-miss class is scored.
    """
    waves, items = _expb_items()
    pv, cv = _exp_vocab()
    batches = scoring.build_training_batches(
        waves, items, _exp_frontend(), pv, cv, stub_g2p,
        control_windows=4, batch_size=6, nm_fallback=list(WORDS), seed=11,
    )
    starts = {
        span[0] for b in batches for cand in b["candidate_spans"] for span in cand
    }
    assert 100 in starts  # near-miss item anchored at 1.0 s
    assert 200 in starts  # near-miss item anchored at 2.0 s
    for b in batches:
        n_frames = b["mel"].shape[2]
        for cand in b["candidate_spans"]:
            s, e = cand[0]
            assert 0 <= s < e <= n_frames  # windows fit the utterance


def test_expb_label1_without_span_is_skipped():
    """A label-1 item without a recorded span cannot be anchored -> skipped."""
    waves, items = _expb_items()
    items[0]["pos_span_s"] = None  # break the first present item
    pv, cv = _exp_vocab()
    batches = scoring.build_training_batches(
        waves, items, _exp_frontend(), pv, cv, stub_g2p,
        control_windows=4, batch_size=6, nm_fallback=list(WORDS), seed=11,
    )
    total = sum(b["mel"].shape[0] for b in batches)
    assert total == 5  # the unanchorable label-1 item is dropped
    labels = torch.cat([b["presence_label"] for b in batches])
    assert float(labels.sum()) == 1.0  # only one present item remains


def test_expb_batches_deterministic():
    """Same seed -> identical batches (labels, spans, mel)."""
    waves, items = _expb_items()
    pv, cv = _exp_vocab()
    kwargs = dict(control_windows=4, batch_size=3, nm_fallback=list(WORDS), seed=13)
    b1 = scoring.build_training_batches(waves, items, _exp_frontend(), pv, cv,
                                        stub_g2p, **kwargs)
    b2 = scoring.build_training_batches(waves, items, _exp_frontend(), pv, cv,
                                        stub_g2p, **kwargs)
    assert len(b1) == len(b2)
    for x, y in zip(b1, b2):
        assert torch.equal(x["presence_label"], y["presence_label"])
        assert x["candidate_spans"] == y["candidate_spans"]
        assert torch.equal(x["mel"], y["mel"])