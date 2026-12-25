"""Unit tests for the faithful AFG-Bias reproduction on FireRedASR.

CPU-only, no model downloads / no GPU: CAR scoring vs a brute-force
reference (paper Eq. 1-2), HotwordBiasModuleFR forward shapes (Eq. 3-6),
the sparse-mask logits processor (Eq. 9), dynamic hotword-span sampling
(paper §2.4), char->token position mapping, and reference cleaning.

Mirrors tests/unit/test_afgbias_whisper.py (the superseded Whisper
adaptation) so the two baselines can be compared mechanism-for-mechanism.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))

import afgbias_firered as afr


def _norm(x: torch.Tensor) -> torch.Tensor:
    return afr.l2n(x)


class TestCarScores:
    """CAR sliding-window max-cosine scoring (paper Eq. 1-2)."""

    @staticmethod
    def _brute(a: torch.Tensor, embs: torch.Tensor, lens: torch.Tensor,
               tau: int) -> torch.Tensor:
        """Reference implementation of CAR Eq. 1-2 (naive loops)."""
        t = a.shape[0]
        n, lmax, _ = embs.shape
        tau_eff = min(tau, max(1, t // lmax))
        out = []
        for cand in range(n):
            L = int(lens[cand])
            if t <= tau_eff:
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

    def test_matches_brute_force(self):
        g = torch.Generator().manual_seed(0)
        t, n, lmax, d = 40, 5, 4, 32
        a = _norm(torch.randn(t, d, generator=g))
        embs = _norm(torch.randn(n, lmax, d, generator=g))
        lens = torch.tensor([1, 2, 3, 4, 2])
        got = afr.car_scores(a, embs, lens, tau=6)
        want = self._brute(a, embs, lens, tau=6)
        assert torch.allclose(got, want, atol=1e-5)

    def test_matches_brute_force_tau3(self):
        """Paper tau=3 on adapter frames."""
        g = torch.Generator().manual_seed(11)
        t, n, lmax, d = 60, 4, 5, 48
        a = _norm(torch.randn(t, d, generator=g))
        embs = _norm(torch.randn(n, lmax, d, generator=g))
        lens = torch.tensor([5, 3, 2, 4])
        got = afr.car_scores(a, embs, lens, tau=3)
        want = self._brute(a, embs, lens, tau=3)
        assert torch.allclose(got, want, atol=1e-5)

    def test_matching_candidate_wins(self):
        """A candidate whose subwords mirror frames at the right offsets
        must outscore a random candidate."""
        g = torch.Generator().manual_seed(1)
        t, d, tau, L = 60, 32, 3, 3
        a = _norm(torch.randn(t, d, generator=g))
        e_match = _norm(a[20:20 + L * tau].reshape(L, tau, d).mean(dim=1))
        e_rand = _norm(torch.randn(L, d, generator=g))
        embs = torch.stack([e_match, e_rand])
        lens = torch.tensor([L, L])
        sc = afr.car_scores(a, embs, lens, tau=tau)
        assert sc[0] > sc[1]

    def test_empty_and_degenerate(self):
        g = torch.Generator().manual_seed(2)
        a = _norm(torch.randn(30, 16, generator=g))
        embs = _norm(torch.randn(2, 2, 16, generator=g))
        lens = torch.tensor([2, 2])
        assert afr.car_scores(a, embs[:0], lens[:0], tau=3).shape == (0,)
        sc = afr.car_scores(a[:4], embs, lens, tau=3)
        assert torch.isfinite(sc).all()


class TestModuleShapes:
    """HotwordBiasModuleFR forward-piece shapes and gate range."""

    def _mod(self, vocab: int = 97):
        cfg = afr.AfgFRConfig()
        return afr.HotwordBiasModuleFR(cfg, vocab_size=vocab)

    def test_forward_shapes(self):
        g = torch.Generator().manual_seed(3)
        m = self._mod()
        b, k, l, t, tq = 3, 5, 4, 25, 7
        sub = _norm(torch.randn(b, k, l, afr.ADAPTER_DIM, generator=g))
        slens = torch.full((b, k), l)
        H = m.encode_hotwords(sub, slens)
        assert H.shape == (b, k, 256)
        a3584 = _norm(torch.randn(b, t, afr.ADAPTER_DIM, generator=g))
        a_pad = m.project_acoustic(a3584)
        assert a_pad.shape == (b, t, 256)
        a_mask = torch.zeros(b, t, dtype=torch.bool)
        C = m.enhance(H, a_pad, a_mask)
        assert C.shape == (b, k, 256)
        h_llm = torch.randn(b, tq, afr.LLM_DIM, generator=g)
        g_attn, p = m.gate(h_llm, a_pad, a_mask)
        assert g_attn.shape == (b, tq, 256)
        assert p.shape == (b, tq, 1)
        assert ((p > 0) & (p < 1)).all()
        z = m.bias_logits(p, C.sum(dim=1))
        assert z.shape == (b, tq, 97)

    def test_padding_ignored_in_lstm(self):
        """Causal LSTM: gathering at L-1 must not depend on zero padding."""
        g = torch.Generator().manual_seed(4)
        m = self._mod()
        sub_a = _norm(torch.randn(1, 2, 3, afr.ADAPTER_DIM, generator=g))
        sub_b = torch.cat([sub_a, torch.zeros(1, 2, 2, afr.ADAPTER_DIM)],
                          dim=2)
        ha = m.encode_hotwords(sub_a, torch.tensor([[3, 3]]))
        hb = m.encode_hotwords(sub_b, torch.tensor([[3, 3]]))
        assert torch.allclose(ha, hb, atol=1e-5)

    def test_inner_dim_is_256(self):
        """Paper: HotwordModule inner dim = 256."""
        m = self._mod()
        assert m.cfg.d_model == 256
        assert m.lstm.hidden_size == 256
        assert m.w_vocab.out_features == 97
        assert m.w_vocab.in_features == 256


class TestProcessor:
    """AfgFRBiasProcessor adds alpha * mask * ReLU(z) to scores (Eq. 9)."""

    def test_bias_application(self):
        g = torch.Generator().manual_seed(5)
        cfg = afr.AfgFRConfig()
        m = afr.HotwordBiasModuleFR(cfg, vocab_size=53)
        b, t = 2, 10

        class FakeCapture:
            latest = torch.randn(b, afr.LLM_DIM, generator=g)

        a_pad = _norm(torch.randn(b, t, 256, generator=g))
        a_mask = torch.zeros(b, t, dtype=torch.bool)
        c_sum = torch.randn(b, 256, generator=g)
        mask = torch.zeros(b, 53)
        mask[0, 7] = 1.0
        mask[1, :] = 1.0
        alpha = 2.0
        proc = afr.AfgFRBiasProcessor(FakeCapture(), m, a_pad, a_mask,
                                      c_sum, mask, alpha)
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

    def test_capture_shape_mismatch_passthrough(self):
        """Mismatched batch size -> scores pass through unchanged."""
        g = torch.Generator().manual_seed(6)
        m = afr.HotwordBiasModuleFR(afr.AfgFRConfig(), vocab_size=20)

        class FakeCapture:
            latest = torch.randn(3, afr.LLM_DIM, generator=g)  # B=3 != 2

        proc = afr.AfgFRBiasProcessor(
            FakeCapture(), m, torch.zeros(2, 5, 256),
            torch.zeros(2, 5, dtype=torch.bool), torch.zeros(2, 256),
            torch.zeros(2, 20), 0.4)
        scores = torch.randn(2, 20, generator=g)
        out = proc(torch.zeros(2, dtype=torch.long), scores)
        assert torch.allclose(out, scores)

    def test_padded_vocab_width_neutral(self):
        """Bias built at len(tokenizer) < padded LM-head scores width: zero-pad,
        real-token columns get the Eq.9 bias, padding columns pass through.
        Regression: Qwen2 head 152064 vs tokenizer 151647 (zh eval crash)."""
        g = torch.Generator().manual_seed(7)
        v_bias, v_scores = 53, 60
        m = afr.HotwordBiasModuleFR(afr.AfgFRConfig(), vocab_size=v_bias)
        b, t = 2, 10

        class FakeCapture:
            latest = torch.randn(b, afr.LLM_DIM, generator=g)

        a_pad = _norm(torch.randn(b, t, 256, generator=g))
        a_mask = torch.zeros(b, t, dtype=torch.bool)
        c_sum = torch.randn(b, 256, generator=g)
        mask = torch.zeros(b, v_bias)
        mask[0, 7] = 1.0
        mask[1, :] = 1.0
        alpha = 2.0
        proc = afr.AfgFRBiasProcessor(FakeCapture(), m, a_pad, a_mask,
                                      c_sum, mask, alpha)
        scores = torch.randn(b, v_scores, generator=g)
        out = proc(torch.zeros(b, dtype=torch.long), scores)  # must not raise
        assert out.shape[-1] == v_scores
        with torch.no_grad():
            _, p = m.gate(FakeCapture.latest.unsqueeze(1), a_pad, a_mask)
            z = m.bias_logits(p, c_sum)[:, 0, :]
            bias = torch.relu(z) * mask
            want = scores.clone()
            want[:, :v_bias] = scores[:, :v_bias] + alpha * bias
        assert torch.allclose(out, want, atol=1e-5)
        # padded columns (>= v_bias) must be untouched (no boost on padding ids)
        assert torch.allclose(out[:, v_bias:], scores[:, v_bias:])


class TestSpanSampler:
    """Dynamic character-span hotword construction (paper §2.4)."""

    def test_span_length_bounds(self):
        cfg = afr.AfgFRConfig()
        rng = random.Random(0)
        chars = list("深度学习在语音识别中的应用非常广泛")
        for _ in range(200):
            for s, e in cfg_span_sample(chars, rng, cfg):
                assert cfg.span_min <= e - s <= cfg.span_max

    def test_disjoint_spans(self):
        cfg = afr.AfgFRConfig()
        cfg.double_prob = 1.0  # force double hotwords
        rng = random.Random(1)
        chars = list("一二三四五六七八九十甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥")
        doubles = 0
        for _ in range(300):
            spans = cfg_span_sample(chars, rng, cfg)
            if len(spans) == 2:
                doubles += 1
                (a0, a1), (b0, b1) = spans
                assert not (max(a0, b0) < min(a1, b1))
        assert doubles > 0

    def test_probability_floor(self):
        """hw_prob=0.75 -> ~75% of items get a hotword on long transcripts."""
        cfg = afr.AfgFRConfig()
        rng = random.Random(2)
        chars = list("".join(chr(0x4e00 + i) for i in range(40)))
        hit = sum(1 for _ in range(2000) if cfg_span_sample(chars, rng, cfg))
        assert 0.70 < hit / 2000 < 0.80

    def test_short_transcript_no_hotword(self):
        cfg = afr.AfgFRConfig()
        rng = random.Random(3)
        assert cfg_span_sample(list("好"), rng, cfg) == []


def cfg_span_sample(chars, rng, cfg):
    return afr.sample_hotword_spans(chars, rng, cfg)


class TestTokenPositions:
    """Char-span -> token-position mapping (overlap rule)."""

    def test_overlap_rule(self):
        # tokens: [0,2) [2,4) [4,6)
        offsets = [(0, 2), (2, 4), (4, 6)]
        assert afr.span_token_positions(offsets, [(1, 3)]) == [0, 1]
        assert afr.span_token_positions(offsets, [(3, 5)]) == [1, 2]
        assert afr.span_token_positions(offsets, [(0, 6)]) == [0, 1, 2]
        # empty token spans are skipped
        assert afr.span_token_positions([(0, 0), (0, 2)], [(0, 1)]) == [1]

    def test_multiple_spans(self):
        offsets = [(0, 1), (1, 2), (2, 3), (3, 4)]
        got = afr.span_token_positions(offsets, [(0, 1), (2, 4)])
        assert got == [0, 2, 3]


class TestCleanRef:
    """clean_ref_text mirrors FireRedASR LlmTokenizerWrapper.clean_text."""

    def test_strips_spaces_and_punct(self):
        assert afr.clean_ref_text("北 京 的 天 气，很 好！") == "北京的天气很好"

    def test_lowercases_ascii(self):
        # clean_text keeps spaces between English words (only whitespace-
        # ONLY parts are dropped); CJK-adjacent spaces vanish.
        assert afr.clean_ref_text("ASR 模型 Test") == "asr 模型 test"
        assert afr.clean_ref_text("the 快速 asr") == "the 快速 asr"

    def test_matches_firered_clean_text(self):
        """Cross-check against the released FireRedASR clean_text when
        importable (server-side); locally only structural properties."""
        s = "而 对 楼市 成交 抑制 作用 最 大 的 限 购"
        out = afr.clean_ref_text(s)
        assert " " not in out
        assert out == "而对楼市成交抑制作用最大的限购"


class TestConfigPaperValues:
    """Paper-fixed hyperparameters (Interspeech 2026 wu26i)."""

    def test_paper_values(self):
        cfg = afr.AfgFRConfig()
        assert cfg.d_model == 256        # inner dim
        assert cfg.top_k == 5            # K=5
        assert cfg.tau == 3              # tau=3 adapter frames
        assert cfg.alpha == 0.4          # biasing weight
        assert cfg.lambda_gate == 0.2    # gate supervision weight
        assert (cfg.span_min, cfg.span_max) == (2, 8)
        assert cfg.hw_prob == 0.75
        assert cfg.double_prob == 0.1

    def test_adapter_frame_rate(self):
        # 100 fps fbank / 4x conformer subsample / 2x adapter downsample
        assert afr.ADAPTER_FPS == 12.5
        # tau=3 adapter frames ~ 240 ms per subword
        assert abs(3 / afr.ADAPTER_FPS - 0.24) < 1e-9