"""Tests for the ZH canonical-basis unification (2026-12-26).

Covers:
  * the exact per-item precision inversion as consumed by
    ``scripts/unify_zh_numbers.py`` (round-trip against the real
    ``zh_lang.zh_hotword_recall_f1`` + randomized + R=0 safe path);
  * metric-boundary PARITY: the same synthetic hyps/refs through all
    three runners' evaluation boundaries (``run_v2_zh.evaluate_block_zh``,
    ``run_cbcb_zh._evaluate``, ``run_afgbias_firered._harness_metrics``)
    must give identical metrics -- the anti-regression gate for the
    "four eras" split (the boundaries are now one shared composition);
  * the ``overall_cer`` placeholder-bug fix (real pooled ed/ref instead
    of the 0/0 that pinned it at 0.0);
  * the adopted rep_penalty default (3.0) + env override;
  * ``run_cbcb_zh._metric_block`` backward compatibility (legacy
    positional call) + the additive per_item export;
  * mean±std convention identity with ``final_v23_fill_headline``.

Runner-import tests skip when torch/numpy are absent (pure-python
contract tests run everywhere).
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import random
import statistics
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "scripts"))

import zh_lang  # pure python (re + jepa_bias.eval.e2e_eval)

import final_v23_fill_headline as fill  # noqa: E402
import unify_zh_numbers as unify  # noqa: E402

WORD = "扎纳尔迪"
OTHER = "梅里特"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _fixture():
    """Synthetic 3-pos/2-anti harness fixture + canonical refs/spans."""
    pos_items = [
        {"text": "公司锂电池业务实现收入", "word": WORD,
         "pos_span_s": [0.5, 1.5], "seg_id": "s1"},
        {"text": "公司新华社业务实现收入", "word": OTHER,
         "pos_span_s": [0.5, 1.5], "seg_id": "s2"},
        {"text": "微特稿业务", "word": "荆晶",
         "pos_span_s": [0.2, 1.0], "seg_id": "s3"},
    ]
    pos_hyps = [
        zh_lang.tokenize_zh("公司扎纳尔迪锂电池业务实现收入"),   # preserved
        zh_lang.tokenize_zh("公司美里特新华社业务实现收入"),     # homophone miss
        zh_lang.tokenize_zh("金晶新华社微特稿"),                 # word lost
    ]
    bias_pos = [[WORD, "锂电池"], [OTHER, "新华社"], ["荆晶", "新华社"]]
    anti_items = [
        {"text": "公司锂电池业务实现收入"},
        {"text": "新华社微特稿"},
    ]
    anti_hyps = [
        zh_lang.tokenize_zh("公司扎纳尔迪锂电池业务实现收入"),   # FA fires
        zh_lang.tokenize_zh("新华社微特稿"),                     # clean
    ]
    bias_anti = [[WORD], [OTHER]]
    pos_refs, pos_spans = [], []
    for it in pos_items:
        r, s = zh_lang.build_spoken_reference_zh(it, None, audio_dur_s=2.0)
        pos_refs.append(r)
        pos_spans.append(s)
    anti_refs = [zh_lang.tokenize_zh(it["text"]) for it in anti_items]
    return (pos_items, pos_refs, pos_spans, pos_hyps, bias_pos,
            anti_items, anti_refs, anti_hyps, bias_anti)


def _import_runners():
    pytest.importorskip("torch")
    pytest.importorskip("numpy")
    import run_afgbias_firered
    import run_cbcb_zh
    import run_v2_zh
    return run_v2_zh, run_cbcb_zh, run_afgbias_firered


# ---------------------------------------------------------------------------
# precision inversion (round-trip through the REAL zh metric)
# ---------------------------------------------------------------------------

class TestPrecisionInversion:
    def test_roundtrip_single_occurrence(self):
        """r=1 with k false-inserted bias words: inversion recovers P."""
        for k in range(0, 5):
            occ = [(WORD, 0.0, 1.0)]
            ref = zh_lang.tokenize_zh("公司" + WORD + "锂电池业务")
            bl = [WORD, OTHER]
            hyp = zh_lang.tokenize_zh("公司" + WORD + OTHER * k + "业务")
            r, p, f1 = zh_lang.zh_hotword_recall_f1(occ, ref, hyp, bl)
            assert r == 1.0
            assert p == pytest.approx(1.0 / (1.0 + k))
            back = fill.derive_precision_from_items([r], [f1])[0]
            assert back == pytest.approx(p, abs=1e-12)

    def test_roundtrip_randomized(self):
        """Randomized hyps/bias-lists: inversion == direct precision."""
        rng = random.Random(20261226)
        pool = ["公司", "锂电池", "业务", "实现", "收入", WORD, OTHER,
                "新华社", "微特稿", "记者"]
        for _ in range(200):
            word = rng.choice([WORD, OTHER])
            ref = zh_lang.tokenize_zh("".join(
                rng.choice(pool) for _ in range(rng.randint(3, 10))))
            hyp = zh_lang.tokenize_zh("".join(
                rng.choice(pool + [word]) for _ in range(rng.randint(2, 12))))
            bl = [w for w in (WORD, OTHER, "新华社") if rng.random() < 0.7]
            occ = [(word, 0.0, 1.0)] if rng.random() < 0.8 else []
            r, p, f1 = zh_lang.zh_hotword_recall_f1(occ, ref, hyp, bl)
            back = fill.derive_precision_from_items([r], [f1])[0]
            assert back == pytest.approx(p, abs=1e-12)
            if r <= 0.0:
                assert back == 0.0  # R=0 safe path

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            fill.derive_precision_from_items([1.0], [0.5, 0.5])


# ---------------------------------------------------------------------------
# metric-boundary parity across the three runners
# ---------------------------------------------------------------------------

class TestBoundaryParity:
    def test_three_boundaries_identical_metrics(self):
        v2, cb, afg = _import_runners()
        (pos_items, pos_refs, pos_spans, pos_hyps, bias_pos,
         anti_items, anti_refs, anti_hyps, bias_anti) = _fixture()

        blk_v2 = v2.evaluate_block_zh(
            "no_gate", pos_refs, pos_spans, pos_hyps, pos_items, bias_pos,
            None, anti_refs, anti_hyps, anti_items, bias_anti, None)
        blk_cb = cb._evaluate(
            pos_hyps, anti_hyps, pos_refs, pos_spans, pos_items, bias_pos,
            anti_refs, anti_items, bias_anti)
        blk_af = afg._harness_metrics(
            pos_refs, pos_hyps, pos_items, bias_pos, anti_refs, anti_hyps,
            bias_anti)

        # macro aggregates: identical (recall exact; f1/cer/anti-FA are
        # round(mean, 4) of the same unrounded lists -> exact)
        assert blk_v2["hotword_recall"] == blk_cb["hotword_recall"] \
            == blk_af["hotword_recall"]
        assert blk_v2["hotword_f1"] == blk_cb["hotword_f1"] \
            == blk_af["hotword_f1"]
        assert blk_v2["pos_background_cer"] == blk_cb["cer"] \
            == blk_af["cer"]
        assert blk_v2["anti_false_accept"] == blk_cb["anti_false_accept"] \
            == blk_af["anti_false_accept"]
        # precision: v2 exports per-item only (aggregate added 2026-12-26);
        # macro of per-item must match the FireRed runners' aggregate
        assert blk_v2["per_item"]["precision"] is not None
        macro_p_v2 = statistics.fmean(blk_v2["per_item"]["precision"])
        assert macro_p_v2 == pytest.approx(blk_cb["hotword_precision"],
                                           abs=2e-3)
        assert macro_p_v2 == pytest.approx(blk_af["hotword_precision"],
                                           abs=2e-3)
        # per-item arrays element-wise (v2 rounds to 4 decimals)
        for key_cb, key_v2 in (("recall", "recall"), ("f1", "f1"),
                               ("precision", "precision"),
                               ("cer", "pos_cer")):
            a = blk_cb["per_item"][key_cb]
            b = blk_v2["per_item"][key_v2]
            c = blk_af["per_item"][key_cb if key_cb != "cer" else "cer"]
            assert len(a) == len(b) == len(c) == len(pos_items)
            for x, y, z in zip(a, b, c):
                assert x == pytest.approx(y, abs=1e-4)
                assert x == pytest.approx(z, abs=1e-4)

    def test_parity_catches_raw_string_boundary(self):
        """Regression gate: raw decoded STRINGS at the boundary diverge.

        The Dec-26 bug (5f66c10 defect 1) fed raw strings where token lists
        were expected; with strings the recall pins at 0.0. The parity test
        above must therefore FAIL if any boundary regresses to raw strings
        -- asserted here explicitly at the contract level.
        """
        (pos_items, pos_refs, _spans, _hyps, bias_pos,
         _ai, _ar, _ah, _ba) = _fixture()
        raw = "公司" + WORD + "锂电池业务实现收入"  # a RAW decoded string
        r_raw = zh_lang.zh_hotword_recall_f1(
            [(pos_items[0]["word"], 0.5, 1.5)], pos_refs[0], raw,
            bias_pos[0])[0]
        r_toks = zh_lang.zh_hotword_recall_f1(
            [(pos_items[0]["word"], 0.5, 1.5)], pos_refs[0],
            zh_lang.tokenize_zh(raw), bias_pos[0])[0]
        assert r_raw == 0.0   # str-slice vs list-of-chars: never equal
        assert r_toks == 1.0  # tokenized boundary: preserved


# ---------------------------------------------------------------------------
# overall_cer placeholder fix + rep default + cbcb metric-block compat
# ---------------------------------------------------------------------------

class TestMetricBlockFixes:
    def test_harness_metrics_overall_cer_is_real(self):
        afg = _import_runners()[2]
        from jepa_bias.eval.e2e_eval import edit_distance
        (pos_items, pos_refs, _spans, pos_hyps, bias_pos,
         _ai, anti_refs, anti_hyps, bias_anti) = _fixture()
        blk = afg._harness_metrics(pos_refs, pos_hyps, pos_items, bias_pos,
                                   anti_refs, anti_hyps, bias_anti)
        ed = sum(edit_distance(r, h) for r, h in zip(pos_refs, pos_hyps))
        ed += sum(edit_distance(r, h) for r, h in zip(anti_refs, anti_hyps))
        ref = sum(len(r) for r in pos_refs) + sum(len(r)
                                                  for r in anti_refs)
        assert ed > 0  # fixture has real errors
        assert blk["overall_cer"] == pytest.approx(round(ed / ref, 4),
                                                   abs=1e-9)
        assert blk["overall_cer"] != 0.0  # the placeholder bug's signature

    def test_metric_block_backward_compatible(self):
        """Legacy positional call (pre-per_item signature) still works."""
        cb = _import_runners()[1]
        blk = cb._metric_block(
            [1.0, 0.0], [0.5, 0.5], [1.0, 0.0], [0.1, 0.3], [0.2, 0.4],
            [0.15, 0.25], [1.0, 0.0], 3, 10,
            det={"items_with_repl": 1, "mean_repl": 0.5, "mean_sn": 0.9})
        assert blk["hotword_recall"] == 0.5
        assert "per_item" not in blk
        blk2 = cb._metric_block([1.0], [1.0], [1.0], [0.0], [0.0], [0.0],
                                [0.0], 1, 4,
                                per_item={"recall": [1.0]})
        assert blk2["per_item"] == {"recall": [1.0]}

    def test_afg_metric_block_optional_exports(self):
        afg = _import_runners()[2]
        blk = afg._metric_block([1.0, 0.0], [0.5, 0.0], [0.2, 0.4], [],
                                3, 12)
        assert "hotword_precision" not in blk
        assert "per_item" not in blk
        assert blk["overall_cer"] == pytest.approx(0.25)
        blk2 = afg._metric_block([1.0], [1.0], [0.1], [], 1, 10,
                                 precs=[0.8], per_item={"recall": [1.0]})
        assert blk2["hotword_precision"] == 0.8
        assert blk2["per_item"] == {"recall": [1.0]}


class TestRepPenaltyDefault:
    def test_default_is_adopted_3(self, monkeypatch):
        pytest.importorskip("torch")
        monkeypatch.delenv("JEPA_REP_PENALTY", raising=False)
        spec = importlib.util.spec_from_file_location(
            "_afg_repcheck_default",
            REPO / "experiments" / "run_afgbias_firered.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.REP_PENALTY == 3.0

    def test_env_override_still_wins(self, monkeypatch):
        pytest.importorskip("torch")
        monkeypatch.setenv("JEPA_REP_PENALTY", "1.5")
        spec = importlib.util.spec_from_file_location(
            "_afg_repcheck_override",
            REPO / "experiments" / "run_afgbias_firered.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.REP_PENALTY == 1.5


# ---------------------------------------------------------------------------
# fragment conventions
# ---------------------------------------------------------------------------

class TestFragmentConventions:
    def test_mean_std_matches_fill_convention(self):
        vals = [0.3025, 0.31, 0.2975]
        assert unify._mean_std_cell(vals) == fill._mean_std(vals)
        assert unify._mean_std_cell([0.5]) == "0.5000±0.0000"

    def test_pending_cell_marks_all_metrics(self):
        cell = unify._pending_cell("x")
        assert set(cell) == set(unify.METRICS)
        assert all(v.startswith("pending: ") for v in cell.values())

    def test_method_coverage(self):
        assert set(unify.METHODS) == {
            "no_gate", "always_boost", "car_style", "car_utt_gate",
            "afg_zh", "cbcb_zh", "cbcb_zh_cascade", "jepa_utt",
            "jepa_word"}
        assert set(unify.WHISPER_ARM_MAP) <= set(unify.METHODS)
        # the firered-only pending arms are exactly the WS-B set
        wsb = {"car_style", "car_utt_gate", "jepa_utt", "jepa_word"}
        assert wsb <= set(unify.METHODS)