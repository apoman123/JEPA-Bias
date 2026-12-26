"""CPU tests for the OSUM backbone runner (WS-B B1.1/B2.2) -- mirrors
test_wsb_zh_firered.py where the contract is shared.

Covers:
  * the mel frame-count contract (1 + n//160) against the REAL
    transformers.WhisperFeatureExtractor (the batching assumption behind
    ``wavs_len``);
  * the true padded-batch attention-mask builder (long dtype, prompt
    ones + speech mask passthrough) -- OSUM's released all-ones mask is
    only correct at batch=1;
  * cache-tag provenance enforcement (every decode knob in the tag;
    mismatched caches fail loudly);
  * gate/eval DELEGATION identity: the runner's protocol functions ARE
    run_wsb_zh_firered's (zero re-implementation);
  * functional injection cases through the re-exported delegation;
  * metric parity at the shared zh_lang boundary;
  * the torchaudio import-surface stub + the OSUM-repo guard;
  * basis constants (osum-zh-v1, canonical ASR prompt, arm coverage).

Runner-import tests skip without torch (server .venv-gpu runs them).
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "scripts"))

import zh_lang  # pure python


def _import_osum():
    pytest.importorskip("torch")
    import run_osum_zh as O
    return O


def _import_wsb():
    pytest.importorskip("torch")
    import run_wsb_zh_firered as W
    return W


# ---------------------------------------------------------------------------
# feature contract (OSUM recipe: centered stft -> 1 + n//160 frames)
# ---------------------------------------------------------------------------

class TestMelFrameContract:
    @pytest.mark.parametrize("n", [1000, 1600, 16000, 16001, 43217,
                                   64000, 96000])
    def test_stft_frame_count(self, n):
        """torch.stft (the OSUM recipe's own stft) == the runner's count.

        Recipe: centered stft -> 1 + n//160 frames, ``stft[..., :-1]``
        drops the last time frame -> n//160 output frames (== the
        WhisperFeatureExtractor count, but the runner implements the
        recipe verbatim: exact librosa mel matrix + normalization + no
        version-dependent padding). n >= 1000 keeps the reflect-pad
        legal (pad 200 < input length); harness audio is >= 2.5 s.
        """
        pytest.importorskip("torch")
        import torch
        import run_osum_zh as O
        rng = np.random.default_rng(7)
        w = torch.from_numpy((rng.standard_normal(n) * 0.1)
                             .astype(np.float32))
        stft = torch.stft(w, 400, 160, window=torch.hann_window(400),
                          return_complex=True)
        frames = stft.shape[-1] - 1          # recipe's [..., :-1]
        assert frames == O.mel_frame_count(n) == n // 160

    def test_frame_count_formula_edges(self):
        import run_osum_zh as O
        assert O.mel_frame_count(0) == 0
        assert O.mel_frame_count(159) == 0
        assert O.mel_frame_count(160) == 1
        assert O.mel_frame_count(1600) == 10

    def test_osum_features_batch_padding(self):
        import torch
        import run_osum_zh as O
        if not O.OSUM_REPO.exists():
            pytest.skip("OSUM repo absent (server-only path)")
        O.setup_osum_imports()
        rng = np.random.default_rng(11)
        waves = [(rng.standard_normal(n) * 0.1).astype(np.float32)
                 for n in (16000, 43217, 8000)]
        padded, lens = O.osum_features(waves, "cpu")
        b, t_max, d = padded.shape
        assert (b, d) == (3, 80)
        assert t_max == O.mel_frame_count(43217)
        assert lens.tolist() == [O.mel_frame_count(n) for n in
                                 (16000, 43217, 8000)]
        # zero right-padding beyond each item's true frame count
        for i, w in enumerate(waves):
            fi = O.mel_frame_count(len(w))
            assert torch.all(padded[i, fi:] == 0)
            assert not torch.all(padded[i, :fi] == 0)
        # per-item features identical to single-item computation
        solo, _ = O.osum_features([waves[1]], "cpu")
        assert torch.allclose(padded[1, :solo.shape[1]], solo[0],
                              atol=1e-6)

    def test_mel_matrix_shape_and_fallback_parity(self):
        import run_osum_zh as O
        if not O.OSUM_REPO.exists():
            pytest.skip("OSUM repo absent (server-only path)")
        O.setup_osum_imports()
        m = O.mel_filter_matrix()
        assert tuple(m.shape) == (80, 201)
        # the documented fallback (HF mel matrix transposed) must match
        # the librosa primary when both are importable
        try:
            import librosa  # noqa: F401
        except ImportError:
            pytest.skip("librosa absent -- fallback parity untestable")
        import numpy as np
        import torch
        from transformers import WhisperFeatureExtractor
        hf = np.asarray(WhisperFeatureExtractor().mel_filters).T
        assert torch.allclose(m, torch.from_numpy(hf).float(), atol=1e-4)


# ---------------------------------------------------------------------------
# padded-batch attention mask
# ---------------------------------------------------------------------------

class TestAttentionMask:
    def test_builder_layout_and_dtype(self):
        import torch
        import run_osum_zh as O
        speech_mask = torch.tensor([[True, True, False],
                                    [True, False, False]])
        atts = O.build_attention_mask(5, speech_mask, 2, "cpu")
        assert atts.dtype == torch.long
        assert atts.shape == (2, 8)
        assert torch.all(atts[:, :5] == 1)          # prompt ones
        assert atts[:, 5:].equal(speech_mask.long())  # speech passthrough
        # 3-D mask input (B, T, 1) flattens identically (defensive)
        atts3 = O.build_attention_mask(5, speech_mask.unsqueeze(-1), 2,
                                       "cpu")
        assert atts3.equal(atts)


# ---------------------------------------------------------------------------
# cache-tag provenance
# ---------------------------------------------------------------------------

class TestCacheProvenance:
    def test_tag_identifies_every_decode_knob(self):
        import run_osum_zh as O
        p = O.cache_path_for("car_word_gate", 1.0, 20261221, 100, "pos",
                             8, 400)
        name = p.name
        for frag in ("osum_car_word_gate", "a1", f"rp{O.REP_PENALTY:g}",
                     "s20261221", "n100", "b8", "pos", "rev1", "n400"):
            assert frag in name, frag

    def test_loader_enforces_provenance(self, tmp_path):
        import run_osum_zh as O
        path = tmp_path / "dec.json"
        good = {"rep_penalty": O.REP_PENALTY, "alpha": 1.0, "batch": 8,
                "rows": ["甲", "乙"]}
        path.write_text(__import__("json").dumps(good), encoding="utf-8")
        assert O.load_decode_cache(path, 2, O.REP_PENALTY, 1.0, 8) \
            == ["甲", "乙"]
        for field, bad_val in (("rep_penalty", 1.05), ("alpha", 2.0),
                               ("batch", 64)):
            blob = dict(good)
            blob[field] = bad_val
            path.write_text(__import__("json").dumps(blob),
                            encoding="utf-8")
            with pytest.raises(RuntimeError, match=field):
                O.load_decode_cache(path, 2, O.REP_PENALTY, 1.0, 8)
        path.write_text(__import__("json").dumps(good), encoding="utf-8")
        with pytest.raises(RuntimeError, match="row count"):
            O.load_decode_cache(path, 3, O.REP_PENALTY, 1.0, 8)


# ---------------------------------------------------------------------------
# delegation identity (the protocol IS run_wsb_zh_firered's)
# ---------------------------------------------------------------------------

class TestDelegationIdentity:
    def test_protocol_functions_are_wsb_functions(self):
        O = _import_osum()
        W = _import_wsb()
        for name in ("resolve_thresholds", "load_e2e_scores",
                     "injections_for", "harness_refs", "evaluate_blocks"):
            assert getattr(O, name) is getattr(W, name), name


# ---------------------------------------------------------------------------
# functional injection through the re-export
# ---------------------------------------------------------------------------

class TestInjectionFunctional:
    def _setup(self, monkeypatch):
        O = _import_osum()
        import run_v2_core as V2C
        disc = [np.asarray([0.9, 0.2, 0.4]), np.asarray([0.1, 0.8])]
        car = [np.asarray([0.7, 0.3, 0.2]), np.asarray([0.4, 0.6])]
        bias = [["A", "B", "C"], ["D", "E"]]
        monkeypatch.setattr(W_module(), "load_e2e_scores",
                            lambda seed, n, s: (disc, car))
        monkeypatch.setattr(W_module(), "build_bias_lists_zh_local",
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
        return O, V2C, bias, thr

    def test_cases(self, monkeypatch):
        O, _V2C, bias, thr = self._setup(monkeypatch)
        assert O.injections_for("car_word_gate", 1, 100, "pos", thr,
                                [{}, {}], {}) == [["A"], ["E"]]
        assert O.injections_for("car_utt_gate", 1, 100, "pos", thr,
                                [{}, {}], {}) == [["A", "B", "C"], []]
        assert O.injections_for("always_boost", 1, 100, "pos", thr,
                                [{}, {}], {}) == [list(b) for b in bias]
        assert O.injections_for("no_gate", 1, 100, "pos", thr,
                                [{}, {}], {}) == [[], []]


def W_module():
    import run_wsb_zh_firered as W
    return W


# ---------------------------------------------------------------------------
# metric parity at the shared boundary
# ---------------------------------------------------------------------------

class TestMetricParity:
    def test_osum_boundary_equals_wsb_and_afg(self):
        O = _import_osum()
        W = _import_wsb()
        import run_afgbias_firered as R
        from .test_wsb_zh_firered import _metric_fixture
        (pos_items, pos_refs, _spans, pos_hyp_texts, bias_pos,
         anti_items, anti_refs, anti_hyp_texts, bias_anti) = \
            _metric_fixture()
        blk_o = O.evaluate_blocks(pos_refs, pos_hyp_texts, pos_items,
                                  bias_pos, anti_refs, anti_hyp_texts,
                                  bias_anti)
        blk_w = W.evaluate_blocks(pos_refs, pos_hyp_texts, pos_items,
                                  bias_pos, anti_refs, anti_hyp_texts,
                                  bias_anti)
        blk_a = R._harness_metrics(
            pos_refs, R._harness_hyp_tokens(pos_hyp_texts), pos_items,
            bias_pos, anti_refs, R._harness_hyp_tokens(anti_hyp_texts),
            bias_anti)
        assert blk_o == blk_w == blk_a


# ---------------------------------------------------------------------------
# import-surface guards + constants
# ---------------------------------------------------------------------------

class TestImportSurface:
    def test_torchaudio_stub_or_real(self):
        import run_osum_zh as O
        stubbed = O.ensure_torchaudio_stub()
        import torchaudio  # must succeed either way
        assert torchaudio is not None
        if stubbed:
            with pytest.raises(RuntimeError):
                torchaudio.load("x.wav")
            # wenet.cli.model needs the compliance.kaldi submodule at
            # import time (package-like stub)
            import torchaudio.compliance.kaldi as kaldi
            assert kaldi is not None

    def test_whisper_stub_or_real(self):
        import run_osum_zh as O
        stubbed = O.ensure_whisper_stub()
        from whisper.tokenizer import LANGUAGES
        assert isinstance(LANGUAGES, dict) and LANGUAGES

    def test_peft_bloom_compat(self):
        import run_osum_zh as O
        O.ensure_peft_transformers_compat()
        import transformers
        # resolvable one way or the other (dummy or real), and the
        # presence check must NOT trigger the lazy bloom import chain
        assert transformers.BloomPreTrainedModel is not None
        from peft import LoraConfig, TaskType, get_peft_model  # noqa: F401

    def test_wenet_path_stub_skips_init(self):
        import run_osum_zh as O
        if not O.OSUM_REPO.exists():
            pytest.skip("OSUM repo absent (server-only path)")
        # clean slate for the stub registration
        saved = sys.modules.pop("wenet", None)
        try:
            assert O.install_wenet_path_stub() is True
            import wenet
            assert wenet.__path__ == [str(O.OSUM_REPO / "wenet")]
            # the heavy CLI/training __init__ side effects never ran
            assert "wenet.cli.model" not in sys.modules
            # leaf imports still resolve (empty subpackage __inits)
            from wenet.utils.mask import make_pad_mask  # noqa: F401
        finally:
            sys.modules.pop("wenet", None)
            if saved is not None:
                sys.modules["wenet"] = saved

    def test_conv_union_compat(self):
        import run_osum_zh as O
        O.ensure_conv_union_compat()
        import torch.nn.modules.conv as conv_mod
        import typing
        assert conv_mod.Union is typing.Union
        if O.OSUM_REPO.exists():
            # the exact import line that broke under torch 2.11
            saved = sys.modules.pop("wenet", None)
            try:
                O.install_wenet_path_stub()
                import wenet.squeezeformer.conv2d  # noqa: F401
            finally:
                sys.modules.pop("wenet", None)
                if saved is not None:
                    sys.modules["wenet"] = saved

    def test_qwen_from_config_compat(self):
        import run_osum_zh as O
        O.ensure_qwen_from_config_compat()
        import torch
        from transformers import AutoModelForCausalLM, Qwen2Config
        assert getattr(AutoModelForCausalLM.from_config,
                       "_osum_compat", False)
        cfg = Qwen2Config(vocab_size=100, hidden_size=32,
                          intermediate_size=64, num_hidden_layers=1,
                          num_attention_heads=2)
        # the exact legacy kwargs OSUM's llmasr_model.py passes
        m = AutoModelForCausalLM.from_config(
            cfg, torch_dtype=torch.bfloat16, device_map="auto",
            trust_remote_code=True, output_hidden_states=True)
        assert m is not None
        assert next(m.parameters()).dtype == torch.bfloat16

    def test_osum_repo_guard(self, monkeypatch, tmp_path):
        import run_osum_zh as O
        monkeypatch.setattr(O, "OSUM_REPO", tmp_path / "no_such_osum")
        with pytest.raises(FileNotFoundError, match="clone"):
            O.setup_osum_imports()


class TestConstants:
    def test_basis_and_arms(self):
        import run_osum_zh as O
        assert O.BASIS_ID == "osum-zh-v1"
        assert set(O.ARMS_DEFAULT) == {
            "no_gate", "always_boost", "car_word_gate", "car_utt_gate",
            "jepa_utt_gate", "jepa_word_gate"}
        assert O.MAX_NEW_TOKENS == 128
        assert O.EOS_TOKEN_ID == 151643
        # the canonical ASR prompt == OSUM conf/prompt_config.yaml
        # <TRANSCRIBE> entry used as the gradio demo's ASR default
        assert O.ASR_PROMPT == "执行语音识别任务，将音频转换为文字。"
        src = inspect.getsource(O)
        assert "JEPA_OSUM_REP_PENALTY" in src
        assert "models_hf" in src  # parent-managed checkpoint location