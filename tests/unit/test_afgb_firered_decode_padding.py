"""CPU regression tests for the FireRedASR batched-decode padding-frame fix.

Bug (2026-12-26, JEPA-Bias WS-A zh track): the released
``FireRedAsrLlm._merge_input_ids_with_speech_features`` hardcodes
``speech_lens = None`` (fireredasr_llm.py:160), discarding per-row valid
lengths. The released ``Adapter`` (encoder_projector) does NOT mask padding
either -- it runs Linear->ReLU->Linear over encoder-zeroed pad frames, so each
pad frame becomes a bias-driven constant vector. Consequently, at batch>1 with
variable-length utterances the pad speech frames are (a) spliced into the LLM
input embeddings and (b) marked attended (``final_attention_mask |=
speech_to_overwrite``), corrupting free-running decoding.

This is latent at the released default ``batch_size=1`` (no padding) but fires
in the batched zh eval (SeACo/AISHELL lengths 2.1-14.7 s), inflating base CER
and -- because the gate reads the corrupted h_LLM_t -- amplifying the +AFG arm
into the CER explosion. The EN/Whisper track is unaffected (HF ``generate``
masks padding), which is exactly the observed zh-vs-en asymmetry.

Fix: ``afgbias_firered._zero_speech_padding`` zeroes the pad adapter frames
before the merge, so the (still-attended) pad slots carry no spurious signal.

Tests: (1) pure-torch helper correctness (runs anywhere torch is present);
(2) a guarded reproduction against the released merge function (server only;
skipped when /data/apoman/FireRedASR is absent).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "experiments"))
sys.path.insert(0, str(_ROOT / "src"))

import afgbias_firered as afr  # needs torch (present in .venv-gpu)


def _fake_merge():
    """Build the released merge function with a stubbed config (no model)."""
    sys.path.insert(0, "/data/apoman/FireRedASR")
    from fireredasr.models.fireredasr_llm import FireRedAsrLlm
    fake = SimpleNamespace(llm=SimpleNamespace(config=SimpleNamespace(
        pad_token_id=151643, default_speech_token_id=151664)))
    return FireRedAsrLlm._merge_input_ids_with_speech_features, fake


class TestZeroSpeechPadding:
    """Pure-torch tests of the fix helper (no model / no released dep)."""

    def test_pads_zeroed_valid_untouched(self):
        B, S_max, d = 3, 10, 8
        lens = torch.tensor([10, 6, 3])
        speech = torch.randn(B, S_max, d)
        original_valid = speech.clone()
        # simulate adapter pad garbage (bias-driven constant), then fix
        for i in range(B):
            speech[i, int(lens[i]):] = 7.0
        afr._zero_speech_padding(speech, lens)
        for i in range(B):
            n = int(lens[i])
            # valid frames untouched
            assert torch.equal(speech[i, :n], original_valid[i, :n])
            # pad frames zeroed
            if n < S_max:
                assert torch.equal(speech[i, n:], torch.zeros(S_max - n, d))

    def test_noop_when_all_rows_full(self):
        # batch==1 / equal lengths -> no padding -> helper must not alter data
        speech = torch.randn(2, 5, 4)
        before = speech.clone()
        afr._zero_speech_padding(speech, torch.tensor([5, 5]))
        assert torch.equal(speech, before)

    def test_returned_tensor_is_same_object(self):
        speech = torch.randn(1, 4, 3)
        out = afr._zero_speech_padding(speech, torch.tensor([2]))
        assert out is speech


@pytest.mark.skipif(not Path("/data/apoman/FireRedASR").exists(),
                    reason="released FireRedASR source not present")
class TestMergePadAttentionBug:
    """Reproduce the merge pad-attention bug + verify the fix neutralizes it.

    Uses the REAL released merge function with a stubbed config (no model
    load). Demonstrates that pad speech slots are spliced+attended (bug), and
    that zeroing the pad frames (fix) makes those slots carry no signal.
    """

    SPEECH, PAD = 151664, 151643

    def _build(self, lens, S_max=6, k=2):
        merge, fake = _fake_merge()
        prompt = [10, 11, self.SPEECH, 20, 21, 22, 23, 24]  # <speech> at k=2
        P = len(prompt)
        B = len(lens)
        input_ids = torch.tensor([prompt] * B)
        am = torch.ones_like(input_ids)
        embeds = torch.randn(B, P, 8)
        speech = torch.zeros(B, S_max, 8)
        for i, n in enumerate(lens):
            speech[i, :n, 0] = 1000.0 + i        # valid frame marker
            speech[i, n:] = 7.0                  # adapter-style pad garbage
        return merge, fake, speech, input_ids, am, embeds, k, S_max

    def test_bug_pad_slots_attended_with_garbage(self):
        merge, fake, speech, input_ids, am, embeds, k, S_max = self._build(
            [6, 4, 2])
        lens = torch.tensor([6, 4, 2])
        merged, amask, _ = merge(fake, speech, embeds, input_ids, am,
                                 speech_lens=lens)
        # row 1 (len 4): pad slots [k+4, k+S_max) == [6, 8)
        pad = list(range(k + 4, k + S_max))
        # BUG (a): pad speech slots are marked attended
        assert all(int(amask[1, s]) == 1 for s in pad), "bug: pad attended"
        # BUG (b): pad garbage (channel1==7.0) is spliced into the LLM input
        assert any(float(merged[1, s, 1].item()) == 7.0 for s in pad), \
            "bug: pad garbage spliced into LLM input"

    def test_fix_zeroed_pad_slots_carry_no_signal(self):
        merge, fake, speech, input_ids, am, embeds, k, S_max = self._build(
            [6, 4, 2])
        lens = torch.tensor([6, 4, 2])
        # apply the fix: zero pad adapter frames before merge
        afr._zero_speech_padding(speech, lens)
        merged, _, _ = merge(fake, speech, embeds, input_ids, am,
                             speech_lens=lens)
        pad = list(range(k + 4, k + S_max))
        # pad slots now carry NO garbage (channel1 zeroed) -> no spurious signal
        assert all(float(merged[1, s, 1].item()) == 0.0 for s in pad)
        # valid frames still intact (channel0 marker preserved)
        assert float(merged[1, k, 0].item()) == 1001.0