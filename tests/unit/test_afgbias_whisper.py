"""Unit tests for the faithful AFG-Bias (Whisper) adaptation module.

CPU-only, no model downloads: CAR scoring vs a brute-force reference,
HotwordBiasModule forward shapes, the learned-bias logits processor,
frame-validity math, and training-reference construction.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))

import afgbias_whisper as afg


def _norm(x: torch.Tensor) -> torch.Tensor:
    return afg.l2n(x)


def _brute_car(a: torch.Tensor, embs: torch.Tensor, lens: torch.Tensor,
               tau: int) -> torch.Tensor:
    """Reference implementation of CAR Eq. 1-2 (naive loops)."""
    t = a.shape[0]
    n, lmax, _ = embs.shape
    tau_eff = min(tau, max(1, t // lmax))
    out = []
    for cand in range(n):
        L = int(lens[cand])
        if t <= tau_eff:
            # Degenerate: global max over frames per subword.
            m = [max(float(a[tt] @ embs[cand, i]) for tt in range(t))
                 for i in range(L)]
            out.append(sum(m) / L)
            continue
        s = 0.0
        for i in range(L):
            best = float("-inf")
            for p in range(t - L * tau_eff + 1):
                ck = max(float(a[p + i * tau_eff + k] @ embs[cand, i])
                         for k in range(tau_eff))
                best = max(best, ck)
            s += best
        out.append(s / L)
    return torch.tensor(out)


class TestCarScores:
    """CAR sliding-window max-cosine scoring (paper Eq. 1-2)."""

    def test_matches_brute_force(self):
        g = torch.Generator().manual_seed(0)
        t, n, lmax, d = 40, 5, 4, 32
        a = _norm(torch.randn(t, d, generator=g))
        embs = _norm(torch.randn(n, lmax, d, generator=g))
        lens = torch.tensor([1, 2, 3, 4, 2])
        got = afg.car_scores(a, embs, lens, tau=6)
        want = _brute_car(a, embs, lens, tau=6)
        assert torch.allclose(got, want, atol=1e-5)

    def test_matching_candidate_wins(self):
        """A candidate whose subwords mirror frames at the right offsets
        must outscore a random candidate."""
        g = torch.Generator().manual_seed(1)
        t, d, tau, L = 60, 32, 5, 3
        a = _norm(torch.randn(t, d, generator=g))
        # Build embeddings that equal specific frames (normalized).
        e_match = _norm(a[20:20 + L * tau].reshape(L, tau, d).mean(dim=1))
        e_rand = _norm(torch.randn(L, d, generator=g))
        embs = torch.stack([e_match, e_rand])
        lens = torch.tensor([L, L])
        sc = afg.car_scores(a, embs, lens, tau=tau)
        assert sc[0] > sc[1]

    def test_empty_and_degenerate(self):
        g = torch.Generator().manual_seed(2)
        a = _norm(torch.randn(30, 16, generator=g))
        embs = _norm(torch.randn(2, 2, 16, generator=g))
        lens = torch.tensor([2, 2])
        assert afg.car_scores(a, embs[:0], lens[:0], tau=5).shape == (0,)
        # T <= tau -> degenerate global-max branch still returns finite scores
        sc = afg.car_scores(a[:4], embs, lens, tau=5)
        assert torch.isfinite(sc).all()


class TestModuleShapes:
    """HotwordBiasModule forward-piece shapes and gate range."""

    def _mod(self):
        cfg = afg.AfgConfig()
        return afg.HotwordBiasModule(cfg, vocab_size=97)

    def test_forward_shapes(self):
        g = torch.Generator().manual_seed(3)
        m = self._mod()
        b, k, l, t, tq = 3, 5, 4, 25, 7
        sub = _norm(torch.randn(b, k, l, 256, generator=g))
        slens = torch.full((b, k), l)
        H = m.encode_hotwords(sub, slens)
        assert H.shape == (b, k, 256)
        a_pad = _norm(torch.randn(b, t, 256, generator=g))
        a_mask = torch.zeros(b, t, dtype=torch.bool)
        C = m.enhance(H, a_pad, a_mask)
        assert C.shape == (b, k, 256)
        h_dec = torch.randn(b, tq, 1280, generator=g)
        g_attn, p = m.gate(h_dec, a_pad, a_mask)
        assert g_attn.shape == (b, tq, 256)
        assert p.shape == (b, tq, 1)
        assert ((p > 0) & (p < 1)).all()
        z = m.bias_logits(p, C.sum(dim=1))
        assert z.shape == (b, tq, 97)

    def test_padding_ignored_in_lstm(self):
        """Causal LSTM: gathering at L-1 must not depend on zero padding."""
        g = torch.Generator().manual_seed(4)
        m = self._mod()
        sub_a = _norm(torch.randn(1, 2, 3, 256, generator=g))
        sub_b = torch.cat([sub_a, torch.zeros(1, 2, 2, 256)], dim=2)
        ha = m.encode_hotwords(sub_a, torch.tensor([[3, 3]]))
        hb = m.encode_hotwords(sub_b, torch.tensor([[3, 3]]))
        assert torch.allclose(ha, hb, atol=1e-6)


class TestProcessor:
    """AfgBiasProcessor adds alpha * mask * ReLU(z) to scores."""

    def test_bias_application(self):
        g = torch.Generator().manual_seed(5)
        cfg = afg.AfgConfig()
        m = afg.HotwordBiasModule(cfg, vocab_size=53)
        b, t = 2, 10

        class FakeCapture:
            latest = torch.randn(b, 1280, generator=g)

        a_pad = _norm(torch.randn(b, t, 256, generator=g))
        a_mask = torch.zeros(b, t, dtype=torch.bool)
        c_sum = torch.randn(b, 256, generator=g)
        mask = torch.zeros(b, 53)
        mask[0, 7] = 1.0
        mask[1, :] = 1.0
        alpha = 2.0
        proc = afg.AfgBiasProcessor(FakeCapture(), m, a_pad, a_mask, c_sum,
                                    mask, alpha)
        scores = torch.randn(b, 53, generator=g)
        out = proc(torch.zeros(b, dtype=torch.long), scores)
        with torch.no_grad():
            _, p = m.gate(FakeCapture.latest.unsqueeze(1), a_pad, a_mask)
            z = m.bias_logits(p, c_sum)[:, 0, :]
            want = scores + alpha * (torch.relu(z) * mask)
        assert torch.allclose(out, want, atol=1e-5)
        # item 0: only masked token id 7 may change; others must be exact.
        diff = (out - scores).abs() > 1e-6
        assert diff[0][mask[0] == 0].sum().item() == 0


class TestHelpers:
    """Frame math + training-reference construction."""

    def test_valid_frames(self):
        assert afg.valid_frames(4.0) == 200
        assert afg.valid_frames(30.0) == 1500
        assert afg.valid_frames(60.0) == 1500
        assert afg.valid_frames(0.004) >= 1

    def test_l2_normalize(self):
        x = torch.randn(5, 8)
        n = afg.l2n(x)
        assert torch.allclose(n.norm(dim=-1), torch.ones(5), atol=1e-5)

    def test_training_reference_en(self):
        item = {"text": "THE QUICK BROWN FOX JUMPED", "word": "cooking",
                "pos_span_s": [1.0, 1.5], "meta": {"per_occurrence": []}}
        ref = afg.build_training_reference("en", item, None,
                                           seg_durations={"s": 4.0})
        assert ref is not None
        assert "cooking" in ref["ref_text"].split()
        assert ref["ref_text"][ref["hw_start"]:ref["hw_end"]] == "cooking"

    def test_training_reference_zh(self):
        item = {"text": "北 京 的 天 气 很 好", "word": "城市",
                "pos_span_s": [1.0, 1.4], "meta": {"per_occurrence": []}}
        ref = afg.build_training_reference("zh", item, None,
                                           seg_durations={"s": 4.0})
        assert ref is not None
        assert ref["ref_text"][ref["hw_start"]:ref["hw_end"]] == "城市"

    def test_training_reference_missing_span(self):
        item = {"text": "hello world", "word": None}
        assert afg.build_training_reference("en", item, None) is None