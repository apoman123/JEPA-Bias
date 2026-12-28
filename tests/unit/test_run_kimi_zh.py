"""CPU tests for the WS-B ZH Kimi-Audio glue runner (basis kimi-zh-v1).

Mirrors tests/unit/test_wsb_zh_firered.py for the Kimi backbone:
  * B1.1 tokenizer adaptation: hotword -> Kimi BPE id round-trip, boost
    matrix construction (union ids, alpha magnitude, empty-list
    neutrality, vocab-width filter), apply_text_boost semantics (zero
    boost == exact identity in 2D/3D, padded-vocab width handling,
    argmax flip under boost);
  * injection hook: the sampler monkey-patch forwards UNTOUCHED logits
    when no boost is active (neutrality) and applies the boost vector
    before the native sampler when one is (fake-module injection);
  * cache-tag provenance: every decode-affecting knob (arm/alpha/seed/
    N/batch/set/rev/rows + gen_config blob) is identified and mismatched
    caches fail loudly; no_gate N-invariance collapses to one config;
  * metric parity at the shared zh_lang boundary: runner.evaluate_blocks
    == run_afgbias_firered._harness_metrics == run_v2_zh.evaluate_block_zh
    aggregates on the same hyps/refs;
  * injection delegation to run_v2_core.injection_lists (single gate
    implementation) for ALL SIX arms incl. no_gate;
  * gate-threshold delegation to the cf4e191 resolver.

Runner-import tests skip without torch (server .venv-gpu runs them).
The Kimi backbone itself (KimiZhBackbone) needs the vendor repo + CUDA
and is exercised by the GPU smoke stage, not here.
"""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "scripts"))

import zh_lang  # pure python

WORD = "扎纳尔迪"
OTHER = "梅里特"


def _import_runner():
    pytest.importorskip("torch")
    import run_kimi_zh as W
    return W


def _import_v2():
    pytest.importorskip("torch")
    import run_v2_zh
    return run_v2_zh


# ---------------------------------------------------------------------------
# fixtures / stubs
# ---------------------------------------------------------------------------

class _StubKimiTok:
    """Minimal stand-in for the Kimi TikTokenTokenizer (encode/decode API).

    ids are the exact codepoints (injective -> round-trip exact, unlike
    the FireRed test stub's ord%900 which only supports union-id tests).
    """

    def encode(self, word, bos=False, eos=False):
        assert bos is False and eos is False
        return [ord(c) for c in word]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class _StubBB:
    def __init__(self, vocab_size=152064):   # real Kimi text-vocab width
        self._tok = _StubKimiTok()
        self.text_tokenizer = self._tok
        self.vocab_text = vocab_size
        self.device = "cpu"


@pytest.fixture()
def clean_word_cache():
    import run_kimi_zh
    saved = dict(run_kimi_zh._WORD_IDS_CACHE)
    run_kimi_zh._WORD_IDS_CACHE.clear()
    yield
    run_kimi_zh._WORD_IDS_CACHE.clear()
    run_kimi_zh._WORD_IDS_CACHE.update(saved)


def _metric_fixture():
    """Synthetic 3-pos/2-anti fixture (identical to the FireRed tests)."""
    pos_items = [
        {"text": "公司锂电池业务实现收入", "word": WORD,
         "pos_span_s": [0.5, 1.5], "seg_id": "s1"},
        {"text": "公司新华社业务实现收入", "word": OTHER,
         "pos_span_s": [0.5, 1.5], "seg_id": "s2"},
        {"text": "微特稿业务", "word": "荆晶",
         "pos_span_s": [0.2, 1.0], "seg_id": "s3"},
    ]
    pos_hyp_texts = [
        "公司，扎纳尔迪锂电池业务实现收入",     # preserved (+punctuation)
        "公司美里特新华社业务实现收入",          # homophone miss
        "金晶新华社微特稿",                      # word lost
    ]
    bias_pos = [[WORD, "锂电池"], [OTHER, "新华社"], ["荆晶", "新华社"]]
    anti_items = [{"text": "公司锂电池业务实现收入"},
                  {"text": "新华社微特稿"}]
    anti_hyp_texts = ["公司扎纳尔迪锂电池业务实现收入", "新华社微特稿"]
    bias_anti = [[WORD], [OTHER]]
    pos_refs, pos_spans = [], []
    for it in pos_items:
        r, s = zh_lang.build_spoken_reference_zh(it, None, audio_dur_s=2.0)
        pos_refs.append(r)
        pos_spans.append(s)
    anti_refs = [zh_lang.tokenize_zh(it["text"]) for it in anti_items]
    return (pos_items, pos_refs, pos_spans, pos_hyp_texts, bias_pos,
            anti_items, anti_refs, anti_hyp_texts, bias_anti)


# ---------------------------------------------------------------------------
# B1.1 tokenizer adaptation
# ---------------------------------------------------------------------------

class TestTokenizerAdaptation:
    def test_word_id_round_trip(self, clean_word_cache):
        W = _import_runner()
        tok = _StubKimiTok()
        for w in (WORD, OTHER, "公司", "锂电池业务"):
            ids = W.kimi_word_ids(tok, w)
            assert ids == W.kimi_word_ids(tok, w)  # cached, stable
            assert tok.decode(ids) == w

    def test_build_boost_union_and_neutrality(self, clean_word_cache):
        import torch
        W = _import_runner()
        tok = _StubKimiTok()
        # alpha=0 -> exact zero matrix (neutrality at construction)
        m0 = W.kimi_build_boost(tok, [[WORD], []], 0.0, 152064)
        assert torch.equal(m0, torch.zeros(2, 152064))
        m1 = W.kimi_build_boost(tok, [[WORD, OTHER], []], 1.5, 152064)
        ids = sorted(set(W.kimi_word_ids(tok, WORD))
                     | set(W.kimi_word_ids(tok, OTHER)))
        assert m1.shape == (2, 152064)
        assert torch.all(m1[0, torch.tensor(ids)] == 1.5)
        assert m1[0].sum() == pytest.approx(1.5 * len(ids))
        assert torch.equal(m1[1], torch.zeros(152064))  # empty list neutral

    def test_build_boost_drops_out_of_range_ids(self, clean_word_cache):
        import torch
        W = _import_runner()

        class _BigTok:
            def encode(self, word, bos=False, eos=False):
                return [ord(c) for c in word] + [200000]

            def decode(self, ids):
                return ""

        m = W.kimi_build_boost(_BigTok(), [["公司"]], 1.0, 152064)
        # the 200000 id exceeds vocab_w=152064 -> dropped, no crash
        assert m.shape == (1, 152064)
        valid = len(set(ord(c) for c in "公司"))
        assert m[0].sum() == pytest.approx(float(valid))

    def test_apply_text_boost_zero_is_exact_identity(self):
        import torch
        W = _import_runner()
        logits2 = torch.randn(3, 64)
        out2 = W.apply_text_boost(logits2, torch.zeros(64))
        assert torch.equal(out2, logits2.float())
        logits3 = torch.randn(2, 5, 64)
        out3 = W.apply_text_boost(logits3, torch.zeros(64))
        assert torch.equal(out3, logits3.float())

    def test_apply_text_boost_flips_argmax_and_pads_width(self):
        import torch
        W = _import_runner()
        logits = torch.tensor([[0.0, 5.0, 1.0]])
        assert int(W.apply_text_boost(logits, torch.zeros(3)).argmax()) == 1
        boost = torch.zeros(3)
        boost[2] = 10.0
        assert int(W.apply_text_boost(logits, boost).argmax()) == 2
        # 3D: broadcast over time, all steps boosted
        l3 = torch.tensor([[[0.0, 5.0, 1.0]], [[0.0, 5.0, 1.0]]])
        o3 = W.apply_text_boost(l3, boost)
        assert o3.shape == (2, 1, 3)
        assert int(o3.argmax(dim=-1)[0, 0]) == 2
        assert int(o3.argmax(dim=-1)[1, 0]) == 2
        # narrower boost zero-pads to the logits width (739de45 discipline);
        # a 1D boost broadcasts over rows (single-stream decode: B=1)
        narrow = torch.zeros(60)
        narrow[7] = 2.0
        o_pad = W.apply_text_boost(torch.zeros(2, 64), narrow)
        assert o_pad.shape == (2, 64)
        assert o_pad[0, 7] == 2.0 and o_pad[1, 7] == 2.0
        assert torch.all(o_pad[:, 60:] == 0.0)
        # a 2D boost (B, V) stays row-specific
        narrow2 = torch.zeros(2, 60)
        narrow2[1, 9] = 3.0
        o2d = W.apply_text_boost(torch.zeros(2, 64), narrow2)
        assert o2d[0, 9] == 0.0 and o2d[1, 9] == 3.0

    def test_boost_vec_for_empty_is_none(self, clean_word_cache):
        W = _import_runner()
        bb = _StubBB()
        assert W.boost_vec_for(bb, [], 1.0) is None
        assert W.boost_vec_for(bb, ["", ""], 1.0) is None
        vec = W.boost_vec_for(bb, [WORD], 1.0)
        ids = W.kimi_word_ids(bb.text_tokenizer, WORD)
        assert vec is not None and vec.shape == (bb.vocab_text,)
        assert all(float(vec[i]) == 1.0 for i in ids)


    def test_variant_and_basis_derivation(self):
        """Env-driven provenance: variant from the checkpoint dir name;
        basis + GEN_CONFIG backbone stamp what actually ran (caches of
        one variant can never mix with the other -- loader enforces
        gen_config equality)."""
        W = _import_runner()
        assert W.MODEL_VARIANT in ("BASE", "Instruct")
        assert W.MODEL_DIR.name.endswith("-Instruct") == \
            (W.MODEL_VARIANT == "Instruct")
        expected = ("kimi-instruct-zh-v1" if W.MODEL_VARIANT == "Instruct"
                    else "kimi-zh-v1")
        assert W.BASIS_ID == (os.environ.get("KIMI_BASIS_ID", expected))
        assert W.GEN_CONFIG["backbone"].endswith(
            f"(frozen; basis {W.BASIS_ID})")
        assert f"Kimi-Audio-7B-{W.MODEL_VARIANT}" in W.GEN_CONFIG["backbone"]


# ---------------------------------------------------------------------------
# flash_attn shims: detection-safety + SDPA correctness (CPU, no vendor repo)
# ---------------------------------------------------------------------------

class TestFlashAttnShims:
    def _fake_vendor_module(self, monkeypatch):
        """Inject a fake whisper_Lv3.modeling_whisper into sys.modules so
        install_flash_attn_shims() can run without the vendor repo."""
        import torch.nn as nn
        fake = types.ModuleType(
            "kimia_infer.models.tokenizer.whisper_Lv3.modeling_whisper")

        class WhisperAttention(nn.Module):
            _wsb_sdpa_shimmed = False

            def __init__(self):
                super().__init__()
                d, h = 8, 2
                self.num_heads, self.head_dim = h, d // h
                self.embed_dim, self.scaling = d, (d // h) ** -0.5
                self.dropout, self.is_decoder = 0.0, False
                self.q_proj = nn.Linear(d, d, bias=False)
                self.k_proj = nn.Linear(d, d, bias=False)
                self.v_proj = nn.Linear(d, d, bias=False)

        fake.WhisperAttention = WhisperAttention
        wl3 = types.ModuleType("kimia_infer.models.tokenizer.whisper_Lv3")
        wl3.modeling_whisper = fake   # `from pkg import submodule` needs
        for name in ("kimia_infer", "kimia_infer.models",
                     "kimia_infer.models.tokenizer"):
            monkeypatch.setitem(sys.modules, name,
                                sys.modules.get(name)
                                or types.ModuleType(name))
        monkeypatch.setitem(sys.modules,
                            "kimia_infer.models.tokenizer.whisper_Lv3",
                            wl3)
        monkeypatch.setitem(sys.modules,
                            "kimia_infer.models.tokenizer.whisper_Lv3"
                            ".modeling_whisper", fake)
        return fake, WhisperAttention

    def test_stub_flash_equivalents_and_detection_contract(self,
                                                           monkeypatch):
        W = _import_runner()
        fake, _cls = self._fake_vendor_module(monkeypatch)
        W.install_flash_attn_shims()
        stub = sys.modules["flash_attn"]
        pytest.importorskip("transformers")
        from transformers.utils import is_flash_attn_2_available
        if hasattr(is_flash_attn_2_available, "cache_clear"):
            is_flash_attn_2_available.cache_clear()
        # detection contract (CUDA-gated: v5 also requires a CUDA device;
        # the declared stub dist-info must be in the deps target --
        # runbook §9): __version__ set -> flash reported AVAILABLE so the
        # vendor remote code imports the WORKING stub, no __file__ (never
        # mistaken for a real install by path probes)
        assert stub.__version__
        assert not hasattr(stub, "__file__")
        import torch
        if torch.cuda.is_available():
            assert is_flash_attn_2_available() is True
        # bert_padding submodule binds for `from flash_attn.bert_padding
        # import ...`
        assert sys.modules["flash_attn.bert_padding"].pad_input

        # flash_attn_func: square causal == exact lower-triangular softmax
        torch.manual_seed(0)
        B, T, H, D = 2, 4, 2, 3
        q, k, v = (torch.randn(B, T, H, D) for _ in range(3))
        out = stub.flash_attn_func(q, k, v, 0.0, None, True)
        assert out.shape == q.shape
        for b in range(B):
            for h in range(H):
                sc = q[b, :, h] @ k[b, :, h].transpose(-1, -2) * (D ** -0.5)
                mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
                ref = torch.softmax(sc.masked_fill(~mask, float("-inf")),
                                    dim=-1) @ v[b, :, h]
                assert torch.allclose(out[b, :, h], ref, atol=1e-5)
        # decode shape (q_len=1, kv_len=T): bottom-right causal -> attends
        # to ALL kv positions (flash >= 2.1 semantics)
        q1 = torch.randn(1, 1, 1, D)
        k3 = torch.randn(1, 3, 1, D)
        v3 = torch.randn(1, 3, 1, D)
        o1 = stub.flash_attn_func(q1, k3, v3, 0.0, None, True)
        sc = q1[0, 0] @ k3[0, :, 0].transpose(-1, -2) * (D ** -0.5)
        ref = torch.softmax(sc, dim=-1) @ v3[0, :, 0]
        assert torch.allclose(o1[0, 0], ref, atol=1e-5)
        # GQA: q 4 heads, k/v 2 heads == repeat_interleave grouping
        # (stub layout is (B, T, H, D))
        qg = torch.randn(1, 3, 4, D)
        kg = torch.randn(1, 3, 2, D)
        vg = torch.randn(1, 3, 2, D)
        og = stub.flash_attn_func(qg, kg, vg, 0.0, None, True)
        kgr = kg.repeat_interleave(2, dim=2)
        vgr = vg.repeat_interleave(2, dim=2)
        o_ref = stub.flash_attn_func(qg, kgr, vgr, 0.0, None, True)
        assert torch.allclose(og, o_ref, atol=1e-6)
        # varlen: two packed segments == per-segment causal attention
        qa = torch.randn(5, 1, D)   # seg0: 3 tokens, seg1: 2 tokens
        ka = torch.randn(5, 1, D)
        va = torch.randn(5, 1, D)
        cu = torch.tensor([0, 3, 5], dtype=torch.int32)
        ov = stub.flash_attn_varlen_func(qa, ka, va, cu, cu, 3, 3, 0.0,
                                         None, True)
        assert ov.shape == qa.shape
        for s, (i0, i1) in enumerate([(0, 3), (3, 5)]):
            n = i1 - i0
            sc = qa[i0:i1, 0] @ ka[i0:i1, 0].transpose(-1, -2) * (D ** -0.5)
            mask = torch.tril(torch.ones(n, n, dtype=torch.bool))
            ref = torch.softmax(sc.masked_fill(~mask, float("-inf")),
                                dim=-1) @ va[i0:i1, 0]
            assert torch.allclose(ov[i0:i1, 0], ref, atol=1e-5)
        # bert_padding helpers: gather/scatter round-trip
        mat = torch.randn(6, 4)
        idx = torch.tensor([0, 2, 5], dtype=torch.int32)
        gathered = stub.bert_padding.index_first_axis(mat, idx)
        assert torch.equal(gathered, mat[idx.long()])
        padded = stub.bert_padding.pad_input(gathered, idx, 2, 3)
        assert padded.shape == (2, 3, 4)   # (batch, seqlen, ...) contract
        flat = padded.reshape(6, 4)
        assert torch.equal(flat[idx.long()], gathered)
        assert torch.equal(flat[torch.tensor([1, 3, 4])],
                           torch.zeros(3, 4))
        # unused kernels raise loudly (never on our code paths)
        with pytest.raises(RuntimeError, match="stubbed"):
            stub.flash_attn_qkvpacked_func()
        with pytest.raises(RuntimeError, match="stubbed"):
            stub.flash_attn_with_kvcache()
        # the whisper shim still replaced the vendor method
        assert getattr(fake.WhisperAttention, "_wsb_sdpa_shimmed", False)

    def test_config_rope_compat_shim(self, monkeypatch):
        pytest.importorskip("transformers")
        W = _import_runner()
        from transformers.models.qwen2.configuration_qwen2 import (
            Qwen2Config)
        pre = Qwen2Config.__init__
        monkeypatch.setattr(Qwen2Config, "__init__", pre)
        monkeypatch.setattr(Qwen2Config, "_wsb_rope_patched", False,
                            raising=False)
        W.install_config_compat_shim()
        # kwargs passthrough re-attaches the v5-dropped legacy attrs
        c = Qwen2Config(rope_theta=123.0)
        assert c.rope_theta == 123.0
        # subclass passthrough exactly like the vendor KimiAudioConfig
        class Sub(Qwen2Config):
            def __init__(self, **kw):
                super().__init__(rope_theta=7.0, rope_scaling=None, **kw)

        assert Sub().rope_theta == 7.0
        # idempotent install
        first = Qwen2Config.__init__
        W.install_config_compat_shim()
        assert Qwen2Config.__init__ is first

    def test_rope_compat_shim_v4_signature(self, monkeypatch):
        pytest.importorskip("transformers")
        W = _import_runner()
        import transformers.models.qwen2.modeling_qwen2 as q2m
        orig = q2m.apply_rotary_pos_emb
        monkeypatch.setattr(q2m, "apply_rotary_pos_emb", orig)
        monkeypatch.setattr(q2m, "_wsb_rope_fn_patched", False,
                            raising=False)
        W.install_rope_compat_shim()
        import torch
        B, H, T, D = 1, 2, 3, 4
        torch.manual_seed(0)
        q, k = torch.randn(B, H, T, D), torch.randn(B, H, T, D)
        cos, sin = torch.randn(1, T, D), torch.randn(1, T, D)
        pos = torch.arange(T).unsqueeze(0)

        def rh(x):
            return torch.cat((-x[..., x.shape[-1] // 2:],
                              x[..., :x.shape[-1] // 2]), dim=-1)

        ref_q = q * cos.unsqueeze(1) + rh(q) * sin.unsqueeze(1)
        ref_k = k * cos.unsqueeze(1) + rh(k) * sin.unsqueeze(1)
        # v4-style 5th-positional TENSOR (position_ids; caller pre-gathered)
        qe, ke = q2m.apply_rotary_pos_emb(q, k, cos, sin, pos)
        assert torch.allclose(qe, ref_q, atol=1e-6)
        assert torch.allclose(ke, ref_k, atol=1e-6)
        # v5-style INT 5th positional (unsqueeze_dim) passes through
        qe2, ke2 = q2m.apply_rotary_pos_emb(q, k, cos, sin, 1)
        assert torch.allclose(qe2, ref_q, atol=1e-6)
        assert torch.allclose(ke2, ref_k, atol=1e-6)
        # keyword unsqueeze_dim=2 layout (B, T, H, D) calls
        qh = q.transpose(1, 2)
        qe3, _ = q2m.apply_rotary_pos_emb(qh, k.transpose(1, 2), cos, sin,
                                          unsqueeze_dim=2)
        assert qe3.shape == qh.shape
        # idempotent install
        first = q2m.apply_rotary_pos_emb
        W.install_rope_compat_shim()
        assert q2m.apply_rotary_pos_emb is first

    def test_repair_rope_buffers_rebuilds_corrupted_caches(self):
        """v5 meta-init leaves the vendor's non-persistent rope buffers
        uninitialized; the repair must rebuild them to the exact
        constructor math (idempotent, every rotary_emb touched)."""
        import torch
        import torch.nn as nn
        W = _import_runner()

        class _FakeRE(nn.Module):
            def __init__(self, dim=8, base=10000.0, max_seq=32):
                super().__init__()
                self.dim = dim
                self.base = base
                self.max_seq_len_cached = max_seq
                # the corruption fingerprint: NaN inv_freq + zero caches
                self.register_buffer(
                    "inv_freq", torch.full((dim // 2,), float("nan")))
                self.register_buffer("cos_cached",
                                     torch.zeros(max_seq, dim))
                self.register_buffer("sin_cached",
                                     torch.zeros(max_seq, dim))

        class _FakeAttn(nn.Module):
            def __init__(self):
                super().__init__()
                self.rotary_emb = _FakeRE()

        class _FakeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = _FakeAttn()
                self.b = _FakeAttn()
                self.plain = nn.Linear(2, 2)  # no rotary_emb: skipped

        m = _FakeModel()
        log = W.repair_rope_buffers(m)
        assert log["fixed"] == 2
        import torch
        for re_ in (m.a.rotary_emb, m.b.rotary_emb):
            inv_ref = 1.0 / (10000.0 ** (torch.arange(0, 8, 2).float() / 8))
            assert torch.isfinite(re_.inv_freq).all()
            assert torch.allclose(re_.inv_freq, inv_ref)
            assert torch.isfinite(re_.cos_cached).all()
            assert torch.isfinite(re_.sin_cached).all()
            # cos(0)=1 / sin(0)=0 at row 0 (the zeroed-cache fingerprint)
            assert torch.allclose(re_.cos_cached[0], torch.ones(8),
                                  atol=1e-6)
            assert torch.allclose(re_.sin_cached[0], torch.zeros(8),
                                  atol=1e-6)
        # idempotent
        assert W.repair_rope_buffers(m)["fixed"] == 2
        assert torch.allclose(m.a.rotary_emb.inv_freq,
                              m.b.rotary_emb.inv_freq)

    def test_sdpa_shim_matches_exact_softmax_reference(self, monkeypatch):
        import torch
        W = _import_runner()
        _fake, cls = self._fake_vendor_module(monkeypatch)
        W.install_flash_attn_shims()
        attn = cls()
        torch.manual_seed(0)
        hs = torch.randn(2, 5, attn.embed_dim)
        out, probs = attn.forward_flash_attn(hs)
        assert probs is None and out.shape == hs.shape
        # exact-softmax reference (non-causal, per head)
        ref = []
        for b in range(2):
            per_head = []
            for h in range(attn.num_heads):
                sl = slice(h * attn.head_dim, (h + 1) * attn.head_dim)
                q = attn.q_proj(hs)[b][:, sl]
                k = attn.k_proj(hs)[b][:, sl]
                v = attn.v_proj(hs)[b][:, sl]
                w = torch.softmax(q @ k.transpose(-1, -2) * attn.scaling,
                                  dim=-1)
                per_head.append(w @ v)
            ref.append(torch.cat(per_head, dim=-1))
        ref = torch.stack(ref)
        assert torch.allclose(out, ref, atol=1e-5)
        # varlen path is loudly refused (dense-only shim)
        with pytest.raises(RuntimeError, match="dense path"):
            attn.forward_flash_attn(hs, cu_seqlens_q=torch.tensor([0, 5]))


# ---------------------------------------------------------------------------
# injection hook (sampler monkey-patch): neutrality + boost wiring
# ---------------------------------------------------------------------------

class TestSamplerHook:
    def _fake_sampler_module(self, monkeypatch):
        import torch
        fake = types.ModuleType("kimia_infer.utils.sampler")

        class KimiASampler:
            _wsb_boost_hooked = False
            seen = []

            def sample_text_logits(self, logits, recent_tokens=None):
                KimiASampler.seen.append(logits)
                return torch.argmax(logits, dim=-1)

        fake.KimiASampler = KimiASampler
        for name in ("kimia_infer", "kimia_infer.utils",
                     "kimia_infer.utils.sampler"):
            monkeypatch.setitem(sys.modules, name,
                                sys.modules.get(name)
                                or types.ModuleType(name))
        sys.modules["kimia_infer.utils.sampler"] = fake
        return KimiASampler

    def test_hook_neutral_without_boost_and_applies_with(
            self, monkeypatch):
        import torch
        W = _import_runner()
        Fake = self._fake_sampler_module(monkeypatch)
        W.install_sampler_boost_hook()
        assert Fake._wsb_boost_hooked
        s = Fake()
        logits = torch.tensor([[0.0, 5.0, 1.0]])
        # NO active boost -> the native body sees the EXACT logits object
        tok = s.sample_text_logits(logits)
        assert int(tok) == 1
        assert Fake.seen[-1] is logits
        # active boost -> logits modified BEFORE the native body
        boost = torch.zeros(3)
        boost[2] = 10.0
        with W.text_boost(boost):
            tok2 = s.sample_text_logits(logits)
        assert int(tok2) == 2
        assert Fake.seen[-1] is not logits          # boosted copy
        assert float(Fake.seen[-1][0, 2]) == 11.0   # 1.0 + 10.0
        # slot restored after the context
        assert W._TEXT_BOOST is None
        tok3 = s.sample_text_logits(logits)
        assert int(tok3) == 1
        assert Fake.seen[-1] is logits

    def test_text_boost_slot_stack(self):
        W = _import_runner()
        assert W._TEXT_BOOST is None
        with W.text_boost("A"):
            assert W._TEXT_BOOST == {"vec": "A"}
            with W.text_boost(None):
                assert W._TEXT_BOOST == {"vec": None}
            assert W._TEXT_BOOST == {"vec": "A"}
        assert W._TEXT_BOOST is None


# ---------------------------------------------------------------------------
# cache-tag provenance
# ---------------------------------------------------------------------------

class TestCacheProvenance:
    def test_tag_identifies_every_decode_knob(self):
        W = _import_runner()
        p = W.cache_path_for("car_word_gate", 1.0, 20261221, 100, "pos",
                             1, 400)
        name = p.name
        for frag in ("kimi_car_word_gate", "a1", "s20261221", "n100",
                     "b1", "pos", "rev1", "n400"):
            assert frag in name, frag

    def test_no_gate_tag_is_n_invariant(self):
        W = _import_runner()
        p0 = W.cache_path_for("no_gate", 1.0, 7, 0, "pos", 1, 400)
        p100 = W.cache_path_for("no_gate", 1.0, 7, 100, "pos", 1, 400)
        assert p0 == p100                      # same cache file
        assert "n0" in p0.name and "n100" not in p0.name
        # injection arms keep the real N in the tag
        q = W.cache_path_for("always_boost", 1.0, 7, 100, "pos", 1, 400)
        assert "n100" in q.name

    def test_decode_configs_dedup_and_shard_partition(self):
        W = _import_runner()
        cfgs = W.decode_configs([1, 2], [0, 100],
                                ["no_gate", "always_boost"])
        keys = {(a, al, s, n, st) for (a, al, s, n, st) in cfgs}
        assert len(keys) == len(cfgs)          # no dupes
        # no_gate collapses across N: 2 seeds x 1 tag x 2 sets = 4
        n_gates = [c for c in cfgs if c[0] == "no_gate"]
        assert len(n_gates) == 4
        # shard partition: union == all, pairwise disjoint
        shards = [cfgs[k::3] for k in range(3)]
        flat = [c for sh in shards for c in sh]
        assert len(flat) == len(cfgs)
        assert len({id(c) for c in flat}) == len(flat)

    def test_loader_enforces_provenance(self, tmp_path):
        W = _import_runner()
        path = tmp_path / "dec.json"
        good = {"alpha": 1.0, "batch": 1, "gen_config": W.GEN_CONFIG,
                "rows": ["甲", "乙"]}
        path.write_text(json.dumps(good), encoding="utf-8")
        assert W.load_decode_cache(path, 2, 1.0, 1) == ["甲", "乙"]
        for field, bad_val in (("alpha", 2.0), ("batch", 8)):
            blob = dict(good)
            blob[field] = bad_val
            path.write_text(json.dumps(blob, ensure_ascii=False),
                            encoding="utf-8")
            with pytest.raises(RuntimeError, match=field):
                W.load_decode_cache(path, 2, 1.0, 1)
        blob = dict(good)
        blob["gen_config"] = dict(W.GEN_CONFIG, text_temperature=0.8)
        path.write_text(json.dumps(blob, ensure_ascii=False),
                        encoding="utf-8")
        with pytest.raises(RuntimeError, match="gen_config"):
            W.load_decode_cache(path, 2, 1.0, 1)
        path.write_text(json.dumps(good, ensure_ascii=False),
                        encoding="utf-8")
        with pytest.raises(RuntimeError, match="row count"):
            W.load_decode_cache(path, 3, 1.0, 1)


# ---------------------------------------------------------------------------
# injection delegation (run_v2_core.injection_lists is the single impl)
# ---------------------------------------------------------------------------

class TestInjectionDelegation:
    def _setup(self, monkeypatch):
        W = _import_runner()
        import run_v2_core as V2C
        disc = [np.asarray([0.9, 0.2, 0.4]), np.asarray([0.1, 0.8])]
        car = [np.asarray([0.7, 0.3, 0.2]), np.asarray([0.4, 0.6])]
        bias = [["A", "B", "C"], ["D", "E"]]
        monkeypatch.setattr(W, "load_e2e_scores",
                            lambda seed, n, s: (disc, car))
        monkeypatch.setattr(W, "build_bias_lists_zh_local",
                            lambda items, vocab, n, seed: bias)
        from jepa_bias.models.calibrator import (CalibratedGate, GateConfig,
                                                 IsotonicCalibrator)
        gate = CalibratedGate(calibrator=IsotonicCalibrator(),
                              config=GateConfig(target_fpr=0.01))
        gate.fit(np.asarray([0.9, 0.2, 0.4, 0.1, 0.8, 0.3, 0.7, 0.05]),
                 np.asarray([1, 0, 0, 0, 1, 0, 1, 0]))
        thr = {"car_word": {str(V2C.DEPLOY_FPR): 0.5},
               "utt": {("car", 0): 0.65, ("car", 100): 0.65,
                       ("jepa", 0): 0.65, ("jepa", 100): 0.65},
               "jepa_word_gate": gate}
        return W, V2C, disc, car, bias, thr

    def test_functional_car_and_boost_arms(self, monkeypatch):
        W, _V2C, _d, _c, bias, thr = self._setup(monkeypatch)
        # car_word_gate: car scores >= 0.5 kept
        assert W.injections_for("car_word_gate", 1, 100, "pos", thr,
                                [{}, {}], {}) == [["A"], ["E"]]
        # car_utt_gate: utt-max >= 0.65 -> item1 (0.7) full, item2 empty
        assert W.injections_for("car_utt_gate", 1, 100, "pos", thr,
                                [{}, {}], {}) == [["A", "B", "C"], []]
        # always_boost: the FULL bias list, every item
        assert W.injections_for("always_boost", 1, 100, "pos", thr,
                                [{}, {}], {}) == [list(b) for b in bias]
        # no_gate: NOTHING injected at any N (-> N-invariant decodes)
        assert W.injections_for("no_gate", 1, 0, "pos", thr,
                                [{}, {}], {}) == [[], []]
        assert W.injections_for("no_gate", 1, 100, "pos", thr,
                                [{}, {}], {}) == [[], []]

    def test_delegation_identity_all_six_arms(self, monkeypatch):
        W, V2C, disc, car, bias, thr = self._setup(monkeypatch)
        for arm in ("no_gate", "always_boost", "car_word_gate",
                    "car_utt_gate", "jepa_utt_gate", "jepa_word_gate"):
            got = W.injections_for(arm, 1, 100, "pos", thr, [{}, {}], {})
            want = V2C.injection_lists(arm, disc, car, bias, thr, 100)
            assert got == want, arm


# ---------------------------------------------------------------------------
# metric parity at the canonical boundary (runner == afg == v2)
# ---------------------------------------------------------------------------

class TestBoundaryParity:
    def test_runner_eval_matches_afg_and_v2(self):
        W = _import_runner()
        import run_afgbias_firered as R
        V2Z = _import_v2()
        (pos_items, pos_refs, pos_spans, pos_hyp_texts, bias_pos,
         anti_items, anti_refs, anti_hyp_texts, bias_anti) = \
            _metric_fixture()

        blk_w = W.evaluate_blocks(pos_refs, pos_hyp_texts, pos_items,
                                  bias_pos, anti_refs, anti_hyp_texts,
                                  bias_anti)
        blk_afg = R._harness_metrics(
            pos_refs, R._harness_hyp_tokens(pos_hyp_texts), pos_items,
            bias_pos, anti_refs, R._harness_hyp_tokens(anti_hyp_texts),
            bias_anti)
        assert blk_w == blk_afg  # same function, tokenized boundary

        blk_v2 = V2Z.evaluate_block_zh(
            "no_gate", pos_refs, pos_spans,
            R._harness_hyp_tokens(pos_hyp_texts), pos_items, bias_pos,
            None, anti_refs, R._harness_hyp_tokens(anti_hyp_texts),
            anti_items, bias_anti, None)
        assert blk_w["hotword_recall"] == blk_v2["hotword_recall"]
        assert blk_w["hotword_f1"] == blk_v2["hotword_f1"]
        assert blk_w["cer"] == blk_v2["pos_background_cer"]
        assert blk_w["anti_false_accept"] == blk_v2["anti_false_accept"]
        assert blk_w["hotword_precision"] == pytest.approx(
            float(np.mean(blk_v2["per_item"]["precision"])), abs=2e-3)

    def test_boundary_strips_punctuation(self):
        """Raw decoded text with punctuation tokenizes identically at the
        runner boundary (the 5f66c10 defect class, runner-level guard)."""
        W = _import_runner()
        (_pos_items, pos_refs, _spans, _texts, bias_pos,
         _ai, _ar, _ah, _ba) = _metric_fixture()
        blk_clean = W.evaluate_blocks(
            pos_refs, ["公司扎纳尔迪锂电池业务实现收入"], _pos_items[:1],
            bias_pos[:1], [], [], [])
        blk_dirty = W.evaluate_blocks(
            pos_refs, ["公司，扎纳尔迪!锂电池 业务实现收入"], _pos_items[:1],
            bias_pos[:1], [], [], [])
        assert blk_clean["hotword_recall"] == blk_dirty["hotword_recall"] \
            == 1.0

    def test_per_item_export_schema(self):
        W = _import_runner()
        (pos_items, pos_refs, _spans, pos_hyp_texts, bias_pos,
         _ai, _ar, _ah, _ba) = _metric_fixture()
        blk = W.evaluate_blocks(pos_refs, pos_hyp_texts, pos_items,
                                bias_pos, [], [], [])
        pi = blk["per_item"]
        assert set(pi) == {"recall", "precision", "f1", "cer", "anti_fa"}
        assert len(pi["recall"]) == len(pos_items)
        for k in ("hotword_recall", "hotword_f1", "hotword_precision",
                  "anti_false_accept", "cer", "overall_cer"):
            assert k in blk


# ---------------------------------------------------------------------------
# gate-threshold delegation (cf4e191 resolver parity)
# ---------------------------------------------------------------------------

def _synthetic_thresholds(tmp_path, monkeypatch):
    """Write synthetic cal blobs + monkeypatch run_v2_zh._cache_path."""
    V2Z = _import_v2()
    n_items = 12
    classes = ["present"] * 4 + ["absent"] * 8
    c_disc = [0.9, 0.95, 0.85, 0.8,
              0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
    c_car = [v - 0.01 for v in c_disc]
    single = {"classes": classes, "c_disc": c_disc, "c_car": c_car,
              "tag": "v2zh", "checkpoint": "unknown"}
    hybrid = {"classes": classes,
              "car": [[0.5, 0.2, 0.3] for _ in range(n_items)],
              "disc": [[0.6, 0.2, 0.3] for _ in range(n_items)],
              "tag": "v2zh", "checkpoint": "unknown"}
    ctx = {"tag": "v2zh", "cal_items": [{} for _ in range(n_items)]}
    blobs = {V2Z.cal_single_cache_name(ctx): single,
             V2Z.hybrid_cache_name(ctx): hybrid}
    for name, blob in blobs.items():
        (tmp_path / name).write_text(json.dumps(blob), encoding="utf-8")
    monkeypatch.setattr(V2Z, "_cache_path",
                        lambda name: tmp_path / name)
    ctx = {"tag": "v2zh", "cal_items": [{} for _ in range(n_items)]}
    return V2Z, ctx


class TestGateThresholdDelegation:
    def test_runner_delegates_to_v2_resolver(self, tmp_path, monkeypatch):
        """The glue runner adds NO gate logic: same function, same output
        (identical delegation to the FireRed WSB runner)."""
        W = _import_runner()
        V2Z, ctx = _synthetic_thresholds(tmp_path, monkeypatch)
        monkeypatch.setattr(W, "gate_ctx", lambda: ctx)
        thr_w = W.resolve_thresholds(ns=(0,))
        thr_v = V2Z.compute_gate_thresholds_zh(ctx, V2Z.DEPLOY_FPR, ns=(0,))
        assert set(thr_w) == set(thr_v)
        for k in thr_v["utt"]:
            assert thr_w["utt"][k] == pytest.approx(thr_v["utt"][k])
        for k in thr_v["car_word"]:
            assert thr_w["car_word"][k] == pytest.approx(thr_v["car_word"][k])
        probe = np.asarray([0.9, 0.4, 0.7, 0.2])
        assert list(thr_w["jepa_word_gate"].verify(probe)) == \
            list(thr_v["jepa_word_gate"].verify(probe))