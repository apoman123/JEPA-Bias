"""CPU regression tests for the zh harness metric-boundary tokenization fix.

Bug (2026-12-26, JEPA-Bias WS-A zh track): ``eval_harness`` in
``experiments/run_afgbias_firered.py`` passed the RAW decoded hypothesis
strings returned by ``_decode_harness`` directly into the zh metrics
(``zh_hotword_recall_f1`` / ``_count_subseq`` / ``zh_cer``), which expect
token LISTS (``zh_lang.tokenize_zh`` output). ``_count_subseq`` then compared
a ``str`` slice (``hay[i:i+m]``) against a list of chars (``needle``) -- a
comparison that is always False -- so:

  * hotword recall was pinned at 0.0 on every arm (base AND all +AFG N),
    even when the hotword was clearly present in the decoded text;
  * ``anti_false_accept`` was pinned at 0.0 (the FA check could never fire);
  * CER was inflated because unstripped punctuation/spaces in the raw string
    were counted as substitution errors against the clean token reference.

This produced the reported anomaly "harness recall 0.0 everywhere,
anti_false_accept 0.0 everywhere".

Fix: route every harness hypothesis through ``_harness_hyp_tokens`` (which
applies ``zh_lang.tokenize_zh``) at the metric boundary, mirroring how the EN
track tokenizes with ``whisper_asr.tokenize_words`` before its metrics.

The tests below (1) reproduce the bug mechanism at the pure-Python zh_lang
contract level (runs anywhere, no torch), and (2) exercise the actual fix
site ``run_afgbias_firered._harness_hyp_tokens`` end-to-end (needs torch /
numpy, present in the .venv-gpu test env; skipped otherwise).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "experiments"))
sys.path.insert(0, str(_ROOT / "src"))

import zh_lang  # pure python (re + jepa_bias.eval.e2e_eval)

# --- shared fixtures ------------------------------------------------------
WORD = "扎纳尔迪"
# clean base text CONTAINING the hotword (what the corrected reference is)
BASE = "公司锂电池业务扎纳尔迪实现收入"
# a RAW decoded hypothesis string: contains the hotword but carries the
# punctuation/spacing a raw decoder string can carry
RAW_HYP = "公司锂电，池业务扎纳尔迪 实现收入"

REF = zh_lang.tokenize_zh(BASE)          # clean token list (reference)
OCC = [(WORD, 0.55, 1.45)]               # one occurrence on the reference
BL = [WORD]                              # per-item bias list

# anti-context: reference WITHOUT the hotword, hypothesis WITH it
REF_NO_WORD = zh_lang.tokenize_zh("公司锂电池业务实现收入")
RAW_HYP_FA = "公司" + WORD + "锂电"


class TestZhMetricTokenizationContract:
    """Pure-Python reproduction of the bug + validation of the fix principle.

    These assert the zh_lang contract that the runner fix relies on; they run
    without torch so the regression is documented in every environment.
    """

    def test_count_subseq_raw_string_is_always_zero(self):
        # BUG: a str slice can never equal a list of chars.
        assert zh_lang._count_subseq(RAW_HYP, list(WORD)) == 0

    def test_count_subseq_tokenized_matches(self):
        # FIX: the tokenized hyp contains the hotword char sequence.
        assert zh_lang._count_subseq(
            zh_lang.tokenize_zh(RAW_HYP), list(WORD)) >= 1

    def test_recall_pinned_zero_on_raw_string(self):
        # BUG: recall == 0.0 even though the hotword IS in the decoded text.
        rec, _p, _f1 = zh_lang.zh_hotword_recall_f1(OCC, REF, RAW_HYP, BL)
        assert rec == 0.0

    def test_recall_recovers_on_tokenized_hyp(self):
        # FIX: tokenizing at the boundary restores recall to 1.0.
        rec, _p, f1 = zh_lang.zh_hotword_recall_f1(
            OCC, REF, zh_lang.tokenize_zh(RAW_HYP), BL)
        assert rec == 1.0
        assert f1 > 0.0

    def test_anti_false_accept_missed_on_raw_string(self):
        # BUG: the FA detector never fires on a raw string hyp.
        hit_raw = any(
            zh_lang._count_subseq(RAW_HYP_FA, list(w)) > 0
            and zh_lang._count_subseq(REF_NO_WORD, list(w)) == 0
            for w in BL)
        assert hit_raw is False

    def test_anti_false_accept_detects_on_tokenized_hyp(self):
        # FIX: tokenized hyp lets the FA check fire (word in hyp, not in ref).
        hit_tok = any(
            zh_lang._count_subseq(zh_lang.tokenize_zh(RAW_HYP_FA), list(w)) > 0
            and zh_lang._count_subseq(REF_NO_WORD, list(w)) == 0
            for w in BL)
        assert hit_tok is True

    def test_raw_string_cer_inflated_by_punctuation(self):
        # BUG side-effect: unstripped punctuation/spaces inflate CER.
        cer_raw = zh_lang.zh_cer(REF, RAW_HYP)          # hyp is a raw str
        cer_tok = zh_lang.zh_cer(REF, zh_lang.tokenize_zh(RAW_HYP))
        assert cer_tok == 0.0            # tokenized hyp == clean reference
        assert cer_raw > cer_tok        # raw string counts punctuation errors


class TestHarnessHypTokensHelper:
    """Exercise the actual fix site ``run_afgbias_firered._harness_hyp_tokens``.

    Needs torch/numpy (the .venv-gpu test env); skipped where unavailable.
    Importing the runner is CPU-safe -- it only constructs Paths at module
    level; all CUDA/model loading lives inside the stage functions.
    """

    @staticmethod
    def _import_runner():
        pytest.importorskip("numpy")
        pytest.importorskip("torch")
        import run_afgbias_firered as r
        return r

    def test_helper_converts_raw_strings_to_token_lists(self):
        r = self._import_runner()
        out = r._harness_hyp_tokens([RAW_HYP])
        assert isinstance(out, list) and len(out) == 1
        assert isinstance(out[0], list)
        assert out[0] == zh_lang.tokenize_zh(RAW_HYP)
        # punctuation/space stripped, hotword chars present as a token run
        assert zh_lang._count_subseq(out[0], list(WORD)) >= 1

    def test_metric_boundary_recovers_recall_end_to_end(self):
        # Faithful replay of the eval_harness pos-arm metric boundary with a
        # fake decoded hypothesis: the OLD path (raw string) gives 0.0, the
        # FIXED path (through _harness_hyp_tokens) gives 1.0.
        r = self._import_runner()
        decoded_raw = [RAW_HYP]                 # what _decode_harness returns
        pos_refs = [REF]
        bias_pos = [BL]

        # OLD (buggy) path -- raw string straight into the metric
        old_rec = zh_lang.zh_hotword_recall_f1(
            OCC, pos_refs[0], decoded_raw[0], bias_pos[0])[0]

        # NEW (fixed) path -- tokenize at the boundary
        pos_hyps = r._harness_hyp_tokens(decoded_raw)
        new_rec = zh_lang.zh_hotword_recall_f1(
            OCC, pos_refs[0], pos_hyps[0], bias_pos[0])[0]

        assert old_rec == 0.0    # bug reproduced
        assert new_rec == 1.0    # fix validated

    def test_eval_harness_routes_hyps_through_helper(self):
        # Source-level guard: eval_harness must tokenize harness hyps via the
        # helper (regression gate against reverting to raw strings).
        import inspect
        r = self._import_runner()
        src = inspect.getsource(r.eval_harness)
        assert "_harness_hyp_tokens" in src, (
            "eval_harness no longer routes hypotheses through "
            "_harness_hyp_tokens -- raw-string recall bug would return")
        # the three hyp bindings (base pos, sweep pos, sweep anti) must use it
        assert src.count("_harness_hyp_tokens(") >= 3