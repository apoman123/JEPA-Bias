"""Wave-1 WS-D follow-up fixes (docs/AUDIT_ws_d_followups.md F1/F3/F4/F6).

CPU-only smoke/unit tests:
- F4: voicecal docstring says MEAN (not median) for V-TRANS / centering.
- F3: E1 offsets are fit on inserted TRAIN items only, never gate s.
- F6: repair_degenerate_batch trims only the offending item's control
  spans; the batch (all 8 items) and the input batch are preserved.
- F1: projection head-arm fits on train pools (fit_cross=False path).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))

import wsb_followup_hardnm as H  # noqa: E402
import wsb_followup_projection as P  # noqa: E402
import wsb_followup_voicecal as V  # noqa: E402


# ---------------------------------------------------------------- F4 ----

def test_voicecal_docstring_uses_mean_not_median():
    doc = Path(REPO / "experiments" / "wsb_followup_voicecal.py").read_text()
    vtrans = doc.split("V-TRANS")[1].split("Both are reported")[0]
    assert "mean over all its" in vtrans
    assert "median over all its" not in vtrans
    assert "mean_v(off)" in doc
    # code and docstring agree on the statistic
    assert V._apply_correction.__doc__ is not None
    assert "MEAN" in V._apply_correction.__doc__


# ---------------------------------------------------------------- F3 ----

def _synthetic_gate_and_train():
    # Gate s means per voice deliberately DIFFER from train inserted means.
    voice = np.array(["A"] * 4 + ["B"] * 4 + ["H"] * 2)
    s = np.array([10.0, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 20.0, 99.0, 99.0])
    cls = np.array(["present"] * 5 + ["absent"] * 5)
    cross = np.array([False] * 8 + [True] * 2)
    tr_voice = np.array(["A", "A", "A", "B", "B", "B", "A", "B"])
    tr_s = np.array([1.0, 3.0, 5.0, 2.0, 4.0, 6.0, 100.0, 100.0])  # last two non-inserted
    tr_ins = np.array([True, True, True, True, True, True, False, False])
    return s, voice, cross, cls, tr_s, tr_voice, tr_ins


def test_e1_offsets_fit_on_inserted_train_only():
    s, voice, cross, cls, tr_s, tr_voice, tr_ins = _synthetic_gate_and_train()
    _, info = V._apply_correction(s, voice, cross, cls, tr_s, tr_voice,
                                  tr_ins, "E1", "V-STRICT", holdout="H")
    # inserted-train means: A -> 3.0, B -> 4.0 (gate means 10/20 must NOT appear)
    assert info["offsets"]["A"] == 3.0
    assert info["offsets"]["B"] == 4.0
    assert info["offsets"]["H"] == pytest.approx(3.5)  # mean of fitted
    assert info["statistic"] == "mean"


def test_e1_requires_train_extraction():
    s, voice, cross, cls, *_ = _synthetic_gate_and_train()
    with pytest.raises(ValueError, match="train extraction"):
        V._apply_correction(s, voice, cross, cls, None, None, None,
                            "E1", "V-STRICT", holdout="H")


def test_e1_equals_e3_legacy_alias():
    s, voice, cross, cls, tr_s, tr_voice, tr_ins = _synthetic_gate_and_train()
    _, i1 = V._apply_correction(s, voice, cross, cls, tr_s, tr_voice,
                                tr_ins, "E1", "V-STRICT", holdout="H")
    _, i3 = V._apply_correction(s, voice, cross, cls, tr_s, tr_voice,
                                tr_ins, "E3", "V-STRICT", holdout="H")
    assert i1["offsets"] == i3["offsets"]


# ---------------------------------------------------------------- F6 ----

def _batch(n_items=8, n_frames=10):
    batch = {
        "mel": torch.zeros(n_items, 4, n_frames),
        "candidate_spans": [[(0, 4)] for _ in range(n_items)],
        "control_spans": [[(4, 6), (6, 8)] for _ in range(n_items)],
    }
    return batch


def test_repair_trims_only_offending_item():
    batch = _batch()
    # item 3 tiles the utterance: candidate (0,4) + controls (4,6),(6,8),(8,10)
    batch["control_spans"][3] = [(4, 6), (6, 8), (8, 10)]
    orig_controls = [list(c) for c in batch["control_spans"]]

    repaired, n_rep = H.repair_degenerate_batch(batch)

    assert n_rep == 1
    assert len(repaired["candidate_spans"]) == 8  # batch not dropped
    assert len(repaired["control_spans"]) == 8
    # every other item untouched
    for j in range(8):
        if j != 3:
            assert repaired["control_spans"][j] == orig_controls[j]
    # offending item kept, no longer covering all frames, >=1 control
    assert repaired["control_spans"][3]
    assert not H._spans_cover_all(
        repaired["candidate_spans"][3] + repaired["control_spans"][3], 10)
    # input batch not mutated
    assert batch["control_spans"][3] == [(4, 6), (6, 8), (8, 10)]


def test_repair_clean_batch_is_noop():
    batch = _batch()
    repaired, n_rep = H.repair_degenerate_batch(batch)
    assert n_rep == 0
    assert repaired["control_spans"] == batch["control_spans"]


def test_repair_unrepairable_candidate_alone_returns_original():
    batch = _batch(n_items=2)
    batch["candidate_spans"][0] = [(0, 10)]  # candidate alone tiles
    repaired, n_rep = H.repair_degenerate_batch(batch)
    assert n_rep == 0
    assert repaired["control_spans"][0] == [(4, 6), (6, 8)]


# ---------------------------------------------------------------- F1 ----

def test_fit_directions_train_fit_cross_skipped():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 8))
    meta = {"voice": (["piper:a"] * 30 + ["edge:b"] * 30),
            "cross_tts": [False] * 60}
    dirs = P.fit_directions(X, meta, "zh", np.arange(60), fit_cross=False)
    assert dirs["cross"] is None
    assert dirs["speaker"].shape == (2, 8)
    assert dirs["backend"].shape == (8,)
    # Q from speaker+backend only is well-formed and orthonormal
    Q = P.orthogonalize([dirs["speaker"], dirs["backend"]])
    assert Q.shape[0] == 8 and Q.shape[1] >= 1
    assert np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=1e-8)
