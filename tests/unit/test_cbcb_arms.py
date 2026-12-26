"""CPU unit tests for the CBCB (Yang24, Interspeech 2024) baseline arm.

Pure-python / CPU-torch only (no transformers, no GPU, no model weights):
exercises ``experiments/cbcb_arms.py`` (detector core, confidence-unit
expansion, cascade boost processor, decode-path fake-backbone regression)
and the pure helpers of ``experiments/run_cbcb_zh.py``.

Verified against the paper text (isca-archive yang24j_interspeech):
  * Eq. 1  cv = sigma / mu                      (§2)
  * Eq. 2  c_i = exp(log softmax)               (§3.1)
  * Eq. 3  tcp = {z_1..z_K} context list        (§3.1)
  * Eq. 4  sn = alpha (1 - M / max lengths)     (§3.1)
  * Eq. 5  alpha_high (tone-only) / alpha_low   (§3.1); values 0.9/0.75
            and SIMth 0.7 (§4.2); CVth = c_Tv (§4.2, Table 3)
  * Alg. 1 smax init/update, ReplaceWord        (§3.1)
  * "When sn = 1, it means the pronunciation of the two sequences is
    identical" (§3.1 prose) -> M = 0 gives sn = 1.0
  * "each character corresponds to one syllable" (§3.2) -> window =
    len(phrase) hypothesis tokens, one syllable each.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "experiments"))
sys.path.insert(0, str(_ROOT / "src"))

import cbcb_arms
import zh_lang


# ---------------------------------------------------------------------------
# paper constants (§3.1 Eq. 5, §4.2)
# ---------------------------------------------------------------------------

def test_paper_constants():
    assert cbcb_arms.ALPHA_HIGH == 0.9
    assert cbcb_arms.ALPHA_LOW == 0.75
    assert cbcb_arms.SIM_TH == 0.7
    # prefilter exactness bound: alpha_low/(alpha_low - SIM_TH) = 15
    assert cbcb_arms._PREFILTER_EXACT_MAX_L == 15


def test_display_names_cover_arms():
    import run_cbcb_zh
    assert set(run_cbcb_zh.ARMS) == set(cbcb_arms.CBCC_DISPLAY_NAMES)


# ---------------------------------------------------------------------------
# Eq. 1 -- coefficient of variation
# ---------------------------------------------------------------------------

def test_cv_known_value():
    # [1, 3]: mu = 2, pstdev = 1 -> cv = 0.5
    assert cbcb_arms.coefficient_of_variation([1.0, 3.0]) == pytest.approx(0.5)


def test_cv_uniform_is_zero():
    assert cbcb_arms.coefficient_of_variation([0.8, 0.8, 0.8]) == 0.0


def test_cv_degenerate():
    assert cbcb_arms.coefficient_of_variation([]) == 0.0
    assert cbcb_arms.coefficient_of_variation([0.5]) == 0.0
    assert cbcb_arms.coefficient_of_variation([0.0, 0.0]) == 0.0


# ---------------------------------------------------------------------------
# Eq. 4/5 -- pronunciation similarity
# ---------------------------------------------------------------------------

def test_similarity_exact_is_one():
    # §3.1 prose: "When sn = 1, it means the pronunciation ... identical"
    sn, kind = cbcb_arms.pronounce_similarity(
        ["shi2", "qi1"], ["shi2", "qi1"], cbcb_arms.CbcbConfig())
    assert sn == 1.0
    assert kind == "exact"


def test_similarity_tone_only_uses_alpha_high():
    # 会议 hui4 yi4 vs 回忆 hui2 yi4: toneless-equal, M = 1, L = 2
    sn, kind = cbcb_arms.pronounce_similarity(
        ["hui4", "yi4"], ["hui2", "yi4"], cbcb_arms.CbcbConfig())
    assert kind == "tone_only"
    assert sn == pytest.approx(0.9 * (1 - 1 / 2))  # 0.45


def test_similarity_phoneme_uses_alpha_low():
    # 上海 shang4 hai3 vs 上等 shang4 deng3: M = 1, L = 2
    sn, kind = cbcb_arms.pronounce_similarity(
        ["shang4", "hai3"], ["shang4", "deng3"], cbcb_arms.CbcbConfig())
    assert kind == "phoneme"
    assert sn == pytest.approx(0.75 * (1 - 1 / 2))  # 0.375


def test_similarity_empty():
    sn, kind = cbcb_arms.pronounce_similarity([], ["a1"],
                                              cbcb_arms.CbcbConfig())
    assert sn == 0.0 and kind == "empty"


def test_similarity_tone_aware_off_ignores_tone_branch():
    cfg = cbcb_arms.CbcbConfig(tone_aware=False)
    sn, kind = cbcb_arms.pronounce_similarity(
        ["hui4", "yi4"], ["hui2", "yi4"], cfg)
    assert kind == "phoneme"
    assert sn == pytest.approx(0.75 * 0.5)


def test_real_homophone_pairs_toneless_equal():
    # sanity of the g2p asset the detector relies on (§3.2 char=syllable)
    assert zh_lang.zh_g2p("时期") == zh_lang.zh_g2p("十期") == ["shi2", "qi1"]
    ta = [s.rstrip("0123456789") for s in zh_lang.zh_g2p("会议")]
    tb = [s.rstrip("0123456789") for s in zh_lang.zh_g2p("回忆")]
    assert ta == tb  # tone-only difference
    assert zh_lang.zh_g2p("上海") != zh_lang.zh_g2p("上等")


# ---------------------------------------------------------------------------
# Algorithm 1 -- detect & correct (end-to-end, real zh_g2p)
# ---------------------------------------------------------------------------

def _hyp_with_homophone():
    """Hypothesis where 时期 was misdecoded as homophone 十期 at idx 2-3.

    Confidence pattern per §2: the substituted section carries the LOW /
    dispersed confidences (homophone substitution -> "lower confidence
    scores for these characters"), the rest is confident.
    """
    tokens = ["今", "天", "十", "期", "很", "好"]
    confs = [0.99, 0.99, 0.20, 0.90, 0.99, 0.99]
    return tokens, confs


def test_detector_replaces_homophone_section():
    tokens, confs = _hyp_with_homophone()
    hyp, log = cbcb_arms.cbc_detect_and_correct(
        tokens, confs, ["时期"], zh_lang.zh_g2p)
    assert hyp == ["今", "天", "时", "期", "很", "好"]
    assert log["n_replacements"] == 1
    rp = log["replacements"][0]
    assert rp["phrase"] == "时期" and rp["start"] == 2 and rp["length"] == 2
    assert rp["sn"] == 1.0 and rp["kind"] == "exact"
    assert rp["c_hv"] > rp["threshold"]  # CV filter fired (cTv rule)


def test_detector_no_fire_on_uniform_high_confidence():
    # Same homophone section but uniformly confident -> cHv = 0, never
    # exceeds any threshold -> general performance protected (§2 abstract:
    # "avoid loss of general performance"; Table 3 CVth=0 row).
    tokens = ["今", "天", "十", "期", "很", "好"]
    confs = [0.99] * 6
    hyp, log = cbcb_arms.cbc_detect_and_correct(
        tokens, confs, ["时期"], zh_lang.zh_g2p)
    assert hyp == tokens
    assert log["n_replacements"] == 0


def test_detector_no_fire_on_dissimilar_section():
    # Section pronunciation far from any context phrase -> sn <= SIMth.
    tokens, confs = _hyp_with_homophone()
    hyp, log = cbcb_arms.cbc_detect_and_correct(
        tokens, confs, ["上海"], zh_lang.zh_g2p)
    assert hyp == tokens
    assert log["n_replacements"] == 0


def test_detector_does_not_mutate_inputs():
    tokens, confs = _hyp_with_homophone()
    t_copy, c_copy = list(tokens), list(confs)
    cbcb_arms.cbc_detect_and_correct(tokens, confs, ["时期"],
                                     zh_lang.zh_g2p)
    assert tokens == t_copy and confs == c_copy


def test_detector_empty_inputs():
    hyp, log = cbcb_arms.cbc_detect_and_correct([], [0.5], ["时期"],
                                                zh_lang.zh_g2p)
    assert hyp == [] and log["n_replacements"] == 0
    hyp, log = cbcb_arms.cbc_detect_and_correct(["今", "天"], [0.9, 0.9],
                                                [], zh_lang.zh_g2p)
    assert hyp == ["今", "天"] and log["n_replacements"] == 0


def test_smax_blocks_later_matches_after_exact_replacement():
    # Alg. 1 line 11: smax = sn after a replacement.  An exact-pinyin
    # match sets smax = 1.0, and sn <= 1.0 with strict `>` blocks every
    # later phrase -- faithful to the pseudocode as written (module
    # docstring deviation #4).
    tokens = ["十", "期", "今", "天", "很", "好"]
    confs = [0.2, 0.9, 0.99, 0.99, 0.99, 0.99]
    hyp, log = cbcb_arms.cbc_detect_and_correct(
        tokens, confs, ["时期", "时期"], zh_lang.zh_g2p)
    assert log["n_replacements"] == 1  # second identical phrase blocked


def test_detector_fixed_cvth_mode():
    # Table 3 ablation mode: CVth = fixed 0.5 instead of cTv.
    tokens, confs = _hyp_with_homophone()
    cfg = cbcb_arms.CbcbConfig(cv_mode="fixed", cv_th=0.5)
    hyp, log = cbcb_arms.cbc_detect_and_correct(
        tokens, confs, ["时期"], zh_lang.zh_g2p, cfg)
    assert log["replacements"][0]["threshold"] == 0.5
    # With a threshold above any plausible cHv nothing fires.
    cfg_hi = cbcb_arms.CbcbConfig(cv_mode="fixed", cv_th=5.0)
    hyp2, log2 = cbcb_arms.cbc_detect_and_correct(
        tokens, confs, ["时期"], zh_lang.zh_g2p, cfg_hi)
    assert log2["n_replacements"] == 0 and hyp2 == tokens


def test_prefilter_matches_brute_force_on_random_cases():
    """Index/prefilter path == exhaustive scan, on random hypotheses.

    Reference implementation mirrors Alg. 1 literally (scan every window
    of every phrase, Eq. 4/5 scoring, CV filter, global smax, break after
    the first replacement per phrase).  Pool words are 2-7 chars, well
    inside the exactness bound L <= 15, so the hash prefilter must lose
    nothing.
    """
    rng = random.Random(20261226)
    pool = ["时期", "会议", "上海", "发展", "机器", "研究", "中国", "世界",
            "计算机", "工程师", "新时代"]
    chars = [c for w in pool for c in w] + list("今天很好天气")

    def brute(tokens, confs, ctx, cfg):
        hyp = list(tokens)
        n = len(hyp)
        c_tv = cbcb_arms.coefficient_of_variation(confs)
        smax = cfg.sim_th
        for word in ctx:
            py_w = list(zh_lang.zh_g2p(word))
            length = len(py_w)
            if length == 0 or length > n or len(word) != length:
                continue
            for i in range(n - length + 1):
                py_h = []
                for ch in hyp[i:i + length]:
                    py_h.extend(zh_lang.zh_g2p(ch))
                if len(py_h) != length:
                    continue
                sn, _ = cbcb_arms.pronounce_similarity(py_w, py_h, cfg)
                if sn <= smax:
                    continue
                c_hv = cbcb_arms.coefficient_of_variation(
                    confs[i:i + length])
                thr = c_tv if cfg.cv_mode == "ctv" else cfg.cv_th
                if c_hv > thr:
                    hyp[i:i + length] = list(word)
                    smax = sn
                    break
        return hyp

    cfg = cbcb_arms.CbcbConfig()
    for _ in range(300):
        n_tok = rng.randint(3, 12)
        tokens = [rng.choice(chars) for _ in range(n_tok)]
        confs = [round(rng.uniform(0.05, 1.0), 3) for _ in range(n_tok)]
        ctx = rng.sample(pool, rng.randint(1, 5))
        got, _ = cbcb_arms.cbc_detect_and_correct(tokens, confs, ctx,
                                                  zh_lang.zh_g2p, cfg)
        want = brute(tokens, confs, ctx, cfg)
        assert got == want, (tokens, confs, ctx, got, want)


# ---------------------------------------------------------------------------
# confidence-unit expansion (deviation #7): == tokenize_zh granularity
# ---------------------------------------------------------------------------

def test_units_from_pieces_matches_tokenize_zh():
    text = "今天时期很好，天气abc不错123!"
    # split the text into pseudo-tokens at arbitrary boundaries
    pieces, i = [], 0
    rng = random.Random(7)
    while i < len(text):
        j = min(len(text), i + rng.randint(1, 3))
        pieces.append((text[i:j], round(rng.uniform(0.1, 1.0), 3)))
        i = j
    units, uconf = cbcb_arms._units_from_pieces(pieces)
    assert units == zh_lang.tokenize_zh(text)
    assert len(uconf) == len(units)
    assert all(0.0 < c <= 1.0 for c in uconf)


def test_units_from_pieces_alnum_run_spans_punctuation():
    # tokenize_zh strips punctuation FIRST, so alnum runs merge across it
    # ('a1!b2' -> ['a1b2']); per-piece flushing would NOT reproduce this.
    assert zh_lang.tokenize_zh("a1!b2") == ["a1b2"]
    units, uconf = cbcb_arms._units_from_pieces(
        [("a1", 0.5), ("!", 0.9), ("b2", 0.7)])
    assert units == ["a1b2"]
    assert uconf[0] == pytest.approx((0.5 + 0.5 + 0.7 + 0.7) / 4)


def test_units_from_pieces_cjk_individual():
    units, uconf = cbcb_arms._units_from_pieces([("你好", 0.6), ("世", 0.8)])
    assert units == ["你", "好", "世"]
    assert uconf == [0.6, 0.6, 0.8]


# ---------------------------------------------------------------------------
# cascade arm -- boost processor (CPU torch; fake tokenizer)
# ---------------------------------------------------------------------------

class _FakeTok:
    """Char-level fake tokenizer (word_subword_ids protocol)."""

    def __init__(self):
        self.vocab: dict[str, int] = {}

    def __call__(self, word, add_special_tokens=False):
        ids = []
        for ch in word:
            if ch not in self.vocab:
                self.vocab[ch] = 100 + len(self.vocab)
            ids.append(self.vocab[ch])
        return {"input_ids": ids}


def test_build_boost_matrix_and_processor():
    import torch
    cbcb_arms._SUBWORD_CACHE.clear()
    tok = _FakeTok()
    bias = cbcb_arms.build_boost_matrix(tok, [["时期"], ["回忆", "时期"]],
                                        2.0, 200)
    assert bias.shape == (2, 200)
    id_shi, id_qi = tok.vocab["时"], tok.vocab["期"]
    id_hui, id_yi = tok.vocab["回"], tok.vocab["忆"]
    assert bias[0, id_shi] == 2.0 and bias[0, id_qi] == 2.0
    assert bias[1, id_hui] == 2.0 and bias[1, id_yi] == 2.0
    assert bias[1, id_shi] == 2.0  # union across the item's list
    assert bias.sum().item() == pytest.approx(2.0 * 6)

    proc = cbcb_arms.HotwordBoostProcessor(bias)
    scores = torch.zeros(2, 200)
    out = proc(None, scores)
    assert out[0, id_shi] == 2.0 and out[1, id_hui] == 2.0
    assert out.dtype == scores.dtype

    # batch-major replication (beam-style row multiplication)
    scores4 = torch.zeros(4, 200)
    out4 = proc(None, scores4)
    assert out4.shape == (4, 200)
    assert out4[2, id_qi] == 2.0 and out4[3, id_yi] == 2.0

    with pytest.raises(ValueError):
        proc(None, torch.zeros(3, 200))  # 3 % 2 != 0


def test_boost_processor_padded_vocab_width_neutral():
    """Qwen2 lm_head is padded wider than the tokenizer vocab (152064 vs
    151647 in the real model); a boost matrix built at bb.vocab_size is
    narrower than the decode logits. The processor must zero-pad the bias
    vocab dim so the add broadcasts (the crash was "tensor a (152064) must
    match tensor b (151647) at dim 1"), and the real-id boost must stay
    intact -- padded ids are never generated, so a zero boost there is
    neutral. Mirrors AfgFRBiasProcessor test_padded_vocab_width_neutral."""
    import torch
    cbcb_arms._SUBWORD_CACHE.clear()
    tok = _FakeTok()
    narrow = 200
    bias = cbcb_arms.build_boost_matrix(tok, [["时期"]], 2.0, narrow)
    assert bias.shape == (1, narrow)
    id_shi, id_qi = tok.vocab["时"], tok.vocab["期"]
    proc = cbcb_arms.HotwordBoostProcessor(bias)
    wide = narrow + 50  # simulated padded head (wider than the bias)
    out = proc(None, torch.zeros(1, wide))  # must not crash
    assert out.shape == (1, wide)
    assert out[0, id_shi] == 2.0 and out[0, id_qi] == 2.0  # boost intact
    assert out[0, narrow:].tolist() == [0.0] * (wide - narrow)  # pad neutral
    out4 = proc(None, torch.zeros(4, wide))  # batch replication + padded width
    assert out4.shape == (4, wide) and out4[2, id_shi] == 2.0


# ---------------------------------------------------------------------------
# decode-path regression: HF gen-only sequences contract (fake backbone)
# ---------------------------------------------------------------------------
# Bug (2026-12-26, CBCB ZH track): ``llm.generate`` is called with
# ``inputs_embeds`` and NO ``input_ids`` (mirroring FireRedBackbone.generate /
# the released FireRedAsrLlm.transcribe), so HF initialises the internal
# input_ids EMPTY and ``sequences`` holds the GENERATED tokens only -- no
# prompt prefix (the working AFG decode_batch batch_decodes that same tensor
# directly). ``decode_waves_with_confidence`` instead sliced
# ``sequences[r, prompt_len:]`` assuming a prompt prefix: every hypothesis
# <= prompt_len tokens decoded to [] (391/400 eval-cache rows, 4/4 smoke
# wavs), and longer hypotheses were silently TRUNCATED (first prompt_len
# real tokens dropped) with scores[t] misaligned to gen[t].
#
# The fakes below mimic the HF gen-only contract on CPU (no transformers,
# no weights): ``prompt_ids`` is deliberately LONGER than the hypothesis, so
# the pre-fix slice yields empty/truncated rows while the fixed decode
# returns the full hypothesis.

class _FakeGenConfig:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0


class _FakeGenTokenizer:
    """Per-token decode: id -> single CJK char (ids >= 10 are real tokens)."""

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(0x4E00 + int(i) - 10) for i in ids
                       if int(i) >= 10)


class _FakeFRModel:
    """CPU stand-in for the FireRedAsrLlm internals used by the decode path.

    ``generate`` returns sequences in the HF gen-only shape (B, T_gen) --
    generated tokens + EOS, right-padded to a common width -- and one score
    tensor per step with a single 2.0 peak at the step's real token (so the
    expected confidence is e^2/(e^2 + vocab - 1) for every real token).
    """

    def __init__(self, rows, vocab):
        self.config = _FakeGenConfig()
        self.vocab = vocab
        self._rows = rows
        self.merge_calls: list = []
        self.gen_calls: list = []
        self.llm = self  # .llm.get_input_embeddings / .llm.generate / .config

    # -- encoder / projector (shapes only; deterministic pad garbage) -----
    def encoder(self, feats, lengths):
        b, t, _ = feats.shape
        return torch.zeros(b, t // 4, 8), lengths // 4, None

    def encoder_projector(self, enc_outs, enc_lengths):
        b, s, _ = enc_outs.shape
        speech = torch.zeros(b, s, 8)
        speech[:, : s // 2] = 1.0   # valid adapter frames (marker)
        speech[:, s // 2:] = 7.0    # adapter-style pad garbage (unmasked)
        return speech, torch.full((b,), s // 2, dtype=torch.long)

    def get_input_embeddings(self):
        def _emb(input_ids):
            return torch.zeros(*input_ids.shape, 8)
        return _emb

    def _merge_input_ids_with_speech_features(self, speech, embeds,
                                              input_ids, attention_mask,
                                              speech_lens=None):
        self.merge_calls.append((speech, embeds, input_ids, attention_mask,
                                 speech_lens))
        merged = torch.zeros(embeds.shape[0],
                             embeds.shape[1] + speech.shape[1], 8)
        return merged, torch.ones(merged.shape[:2], dtype=torch.long), None

    def generate(self, **kwargs):
        from types import SimpleNamespace
        self.gen_calls.append(kwargs)
        b = kwargs["inputs_embeds"].shape[0]
        width = max(len(r) for r in self._rows) + 1  # + EOS
        seq = torch.full((b, width), 0, dtype=torch.long)  # pad fill
        for r in range(b):
            row = self._rows[r % len(self._rows)]
            seq[r, : len(row)] = torch.tensor(row, dtype=torch.long)
            seq[r, len(row)] = self.config.eos_token_id
        scores = []
        for t in range(width):
            lg = torch.zeros(b, self.vocab)
            for r in range(b):
                tok = int(seq[r, t])
                if tok >= 10:
                    lg[r, tok % self.vocab] = 2.0
            scores.append(lg)
        return SimpleNamespace(sequences=seq, scores=tuple(scores))


class _FakeFRBackbone:
    """CPU fake of FireRedBackbone for the decode path (no model weights)."""

    def __init__(self, rows, vocab=16, prompt_len=12):
        self.model = _FakeFRModel(rows, vocab)
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.prompt_ids = list(range(100, 100 + prompt_len))
        self.tokenizer = _FakeGenTokenizer()
        self.vocab_size = vocab

    def fbank_waves(self, waves):
        b = len(waves)
        return (torch.zeros(b, 40, 80),
                torch.full((b,), 40, dtype=torch.long), [1.0] * b)


def test_decode_waves_gen_only_short_hypothesis_non_empty():
    """Regression: with the HF gen-only contract and prompt_len LONGER than
    the hypothesis, the pre-fix ``sequences[r, prompt_len:]`` slice returned
    [] for every row (the 391/400-empty eval cache / 4/4-empty smoke). The
    fixed decode must return the full hypothesis units + aligned confs."""
    import math
    rows = [[10, 11, 12], [13]]  # 3 and 1 real tokens; prompt_len = 12
    bb = _FakeFRBackbone(rows, prompt_len=12)
    out = cbcb_arms.decode_waves_with_confidence(bb, [None, None],
                                                 return_text=True)
    assert len(out) == 2
    units0, conf0, text0 = out[0]
    units1, conf1, text1 = out[1]
    assert units0 == [chr(0x4E00), chr(0x4E01), chr(0x4E02)]
    assert text0 == "".join(units0)
    assert units1 == [chr(0x4E03)] and text1 == chr(0x4E03)
    # one 2.0 peak per step -> conf = e^2 / (e^2 + vocab - 1) everywhere
    expect = math.exp(2.0) / (math.exp(2.0) + 15.0)
    assert all(abs(c - expect) < 1e-6 for c in conf0 + conf1)
    # gen-only contract observed: sequences width == number of score steps
    seq, scores = cbcb_arms.generate_with_scores(bb, *bb.fbank_waves([None])[:2])
    assert seq.shape == (1, len(scores))


def test_decode_waves_no_prompt_slice_truncation():
    """Complement: with a hypothesis LONGER than prompt_len the same slice
    silently dropped the first prompt_len REAL tokens (truncated hyp). The
    fixed decode must keep the WHOLE hypothesis."""
    rows = [[10, 11, 12, 13, 14, 15]]
    bb = _FakeFRBackbone(rows, prompt_len=4)
    out = cbcb_arms.decode_waves_with_confidence(bb, [None])
    units, confs = out[0]
    assert units == [chr(0x4E00 + i) for i in range(6)]
    assert len(confs) == 6


def test_generate_with_scores_mirrors_backbone_inputs():
    """generate_with_scores must feed the merge in FireRedBackbone.generate's
    positional order (speech, embeds, input_ids, attention_mask,
    speech_lens=...) with pad frames ALREADY zeroed (the 5f66c10 shared
    mitigation -- the fake projector emits 7.0 pad garbage), and must call
    llm.generate with inputs_embeds and NO input_ids (the gen-only contract
    decode_waves_with_confidence relies on)."""
    rows = [[10, 11, 2]]
    bb = _FakeFRBackbone(rows, prompt_len=6)
    feats, lengths, _ = bb.fbank_waves([None])
    seq, scores = cbcb_arms.generate_with_scores(bb, feats, lengths)
    speech, embeds, input_ids, amask, slens = bb.model.merge_calls[-1]
    s_max, n = speech.shape[1], int(slens[0])
    assert n < s_max  # the fake really has pad frames to zero
    assert float(speech[0, n:].abs().max()) == 0.0   # pad zeroed pre-merge
    assert float(speech[0, : n].abs().max()) == 1.0  # valid frames intact
    assert input_ids.shape == (1, 6) and amask.shape == input_ids.shape
    kw = bb.model.gen_calls[-1]
    assert "inputs_embeds" in kw and "input_ids" not in kw
    assert kw["inputs_embeds"].shape[0] == 1
    assert seq.shape == (1, len(scores))  # gen-only width


# ---------------------------------------------------------------------------
# runner pure helpers
# ---------------------------------------------------------------------------

def test_cached_g2p_memoizes():
    import run_cbcb_zh
    run_cbcb_zh._PY_CACHE.clear()
    a = run_cbcb_zh.cached_g2p("时期")
    b = run_cbcb_zh.cached_g2p("时期")
    assert a == b == ["shi2", "qi1"]
    assert "时期" in run_cbcb_zh._PY_CACHE
    assert len(run_cbcb_zh._PY_CACHE) == 1


def test_metric_block_averages_and_shape():
    import run_cbcb_zh
    block = run_cbcb_zh._metric_block(
        [1.0, 0.0], [0.5, 0.5], [1.0, 0.0], [0.1, 0.3], [0.2, 0.4],
        [0.15, 0.25], [1.0, 0.0], 3, 10,
        det={"items_with_repl": 1, "mean_repl": 0.5, "mean_sn": 0.9})
    assert block["hotword_recall"] == 0.5
    assert block["hotword_f1"] == 0.5
    assert block["hotword_precision"] == 0.5
    assert block["cer"] == pytest.approx(0.2)
    assert block["b_cer"] == pytest.approx(0.3)
    assert block["u_cer"] == pytest.approx(0.2)
    assert block["anti_false_accept"] == 0.5
    assert block["overall_cer"] == pytest.approx(0.3)
    assert block["det_mean_replacements"] == 0.5
