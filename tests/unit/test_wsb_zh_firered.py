"""CPU tests for the WS-B ZH glue runner (FireRed canonical basis) and the
fragment integration in scripts/unify_zh_numbers.py.

Covers the phase-2 mission checklist:
  * fusion neutrality: zero/empty boost == first-pass decode (processor
    level + build_boost_matrix level + chunk-processor skip);
  * gate-threshold logic: cf4e191 rank-fallback PARITY (strict rule when
    feasible, rank_threshold when the ceiling tie mass makes strict
    infeasible) + car_word quantile + runner->run_v2_zh delegation;
  * metric parity at the canonical boundary: runner.evaluate_blocks ==
    run_afgbias_firered._harness_metrics == run_v2_zh.evaluate_block_zh
    aggregates on the same hyps/refs;
  * cache-tag provenance: every decode-affecting knob (arm/alpha/rep/
    seed/N/batch/set/rev/rows) is in the tag and mismatched caches fail
    loudly;
  * injection delegation to run_v2_core.injection_lists (single gate
    implementation) + functional car_word/car_utt/always_boost cases;
  * unify helpers: _split_arm_key, _blocks_to_cells (cross-check raises).

Runner-import tests skip without torch (server .venv-gpu runs them).
"""
from __future__ import annotations

import json
import sys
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
    import run_wsb_zh_firered as W
    return W


def _import_v2():
    pytest.importorskip("torch")
    import run_v2_zh
    return run_v2_zh


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

class _StubTok:
    """Minimal callable tokenizer stub for build_boost_matrix tests."""

    def __call__(self, word, add_special_tokens=False):
        return {"input_ids": [ord(c) % 900 + 50 for c in word]}


class _StubBB:
    tokenizer = _StubTok()
    vocab_size = 1000
    device = "cpu"


@pytest.fixture()
def clean_subword_cache():
    import cbcb_arms
    saved = dict(cbcb_arms._SUBWORD_CACHE)
    cbcb_arms._SUBWORD_CACHE.clear()
    yield
    cbcb_arms._SUBWORD_CACHE.clear()
    cbcb_arms._SUBWORD_CACHE.update(saved)


def _metric_fixture():
    """Synthetic 3-pos/2-anti fixture (same shapes as the unify tests)."""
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
# fusion neutrality
# ---------------------------------------------------------------------------

class TestFusionNeutrality:
    def test_zero_boost_processor_is_exact_noop(self):
        import torch
        W = _import_runner()
        scores = torch.randn(2, 64)
        proc = W.cbcb_arms.HotwordBoostProcessor(torch.zeros(2, 64))
        out = proc(None, scores)
        assert torch.equal(out, scores.float())

    def test_batch_replication_and_vocab_padding(self):
        import torch
        W = _import_runner()
        # batch-major replication (repeat_interleave: [b0, b0, b1, b1])
        bias = torch.zeros(2, 64)
        bias[0, 5] = 1.0
        proc = W.cbcb_arms.HotwordBoostProcessor(bias)
        scores = torch.zeros(4, 64)
        out = proc(None, scores)
        assert out[0, 5] == 1.0 and out[1, 5] == 1.0
        assert out[2, 5] == 0.0 and out[3, 5] == 0.0
        # padded lm_head width: narrower bias zero-pads (739de45 discipline)
        bias_narrow = torch.zeros(2, 60)
        bias_narrow[1, 7] = 2.0
        proc2 = W.cbcb_arms.HotwordBoostProcessor(bias_narrow)
        out2 = proc2(None, torch.zeros(2, 64))
        assert out2.shape == (2, 64)
        assert out2[1, 7] == 2.0 and out2[0, 7] == 0.0
        assert torch.all(out2[:, 60:] == 0.0)

    def test_build_boost_matrix_zero_alpha_and_empty_lists(
            self, clean_subword_cache):
        import torch
        import afgbias_firered as afr
        W = _import_runner()
        m0 = W.cbcb_arms.build_boost_matrix(_StubTok(), [["公司"], []], 0.0,
                                            1000)
        assert torch.equal(m0, torch.zeros(2, 1000))
        m1 = W.cbcb_arms.build_boost_matrix(_StubTok(), [["公司"], []], 1.5,
                                            1000)
        ids = sorted(set(afr.word_subword_ids(_StubTok(), "公司")))
        assert m1.shape == (2, 1000)
        assert torch.all(m1[0, torch.tensor(ids)] == 1.5)
        assert m1[0].sum() == pytest.approx(1.5 * len(ids))
        assert torch.equal(m1[1], torch.zeros(1000))  # empty list neutral

    def test_chunk_processor_skips_empty_chunks(self, clean_subword_cache):
        import afgbias_firered as afr
        W = _import_runner()
        assert W.chunk_processor(_StubBB(), [[], []], 1.0) is None
        assert W.chunk_processor(_StubBB(), [[]], 1.0) is None
        proc = W.chunk_processor(_StubBB(), [[WORD], []], 1.0)
        assert proc is not None
        # the boosted row carries alpha on the word ids; the empty row is
        # all-zero (per-item neutrality inside a mixed chunk)
        import torch
        ids = afr.word_subword_ids(_StubTok(), WORD)
        row0 = proc.bias_matrix[0]
        assert torch.all(row0[torch.tensor(ids)] == 1.0)
        assert torch.equal(proc.bias_matrix[1], torch.zeros(1000))


# ---------------------------------------------------------------------------
# gate-threshold logic (cf4e191 parity)
# ---------------------------------------------------------------------------

def _synthetic_thresholds(tmp_path, monkeypatch, feasible: bool):
    """Write synthetic cal blobs + monkeypatch run_v2_zh._cache_path."""
    V2Z = _import_v2()
    n_items = 12
    classes = ["present"] * 4 + ["absent"] * 8
    if feasible:
        c_disc = [0.9, 0.95, 0.85, 0.8,
                  0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
    else:
        # 8 negatives pinned at the 1.0 ceiling -> tie mass 1.0 > 0.01
        c_disc = [0.95, 0.9, 0.85, 0.8] + [1.0] * 8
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
    return V2Z, ctx, classes, c_disc, c_car, hybrid


class TestGateThresholdParity:
    def test_strict_rule_when_feasible(self, tmp_path, monkeypatch):
        import pivot_protocol as pp
        V2Z, ctx, _cl, c_disc, c_car, _hy = _synthetic_thresholds(
            tmp_path, monkeypatch, feasible=True)
        thr = V2Z.compute_gate_thresholds_zh(ctx, V2Z.DEPLOY_FPR, ns=(0,))
        labels = np.asarray([1] * 4 + [0] * 8)
        stat_d = np.asarray(c_disc, dtype=float)
        stat_c = np.asarray(c_car, dtype=float)
        t_d = pp.threshold_at_fpr(stat_d, labels, V2Z.DEPLOY_FPR)[0]
        t_c = pp.threshold_at_fpr(stat_c, labels, V2Z.DEPLOY_FPR)[0]
        assert thr["utt"][("jepa", 0)] == pytest.approx(float(t_d))
        assert thr["utt"][("car", 0)] == pytest.approx(float(t_c))

    def test_rank_fallback_when_infeasible(self, tmp_path, monkeypatch):
        from jepa_bias.eval.recalibration import rank_threshold
        V2Z, ctx, _cl, c_disc, c_car, _hy = _synthetic_thresholds(
            tmp_path, monkeypatch, feasible=False)
        thr = V2Z.compute_gate_thresholds_zh(ctx, V2Z.DEPLOY_FPR, ns=(0,))
        labels = np.asarray([1] * 4 + [0] * 8)
        stat = np.asarray(c_disc, dtype=float)
        rk = rank_threshold(stat, labels, V2Z.DEPLOY_FPR)
        t = thr["utt"][("jepa", 0)]
        assert t == pytest.approx(float(rk["threshold"]))
        # NOT the inert max+1 sentinel that caused the WS3 ZH bug
        assert t != pytest.approx(float(stat.max()) + 1.0)

    def test_car_word_quantile_and_word_gate(self, tmp_path, monkeypatch):
        V2Z, ctx, _cl, _d, _c, hybrid = _synthetic_thresholds(
            tmp_path, monkeypatch, feasible=True)
        thr = V2Z.compute_gate_thresholds_zh(ctx, V2Z.DEPLOY_FPR, ns=(0,))
        classes = hybrid["classes"]
        neg = [v for i, row in enumerate(hybrid["car"]) for j, v in
               enumerate(row)
               if not (classes[i] == "present" and j == 0)]
        assert thr["car_word"][str(V2Z.DEPLOY_FPR)] == pytest.approx(
            float(np.quantile(np.asarray(neg), 1.0 - V2Z.DEPLOY_FPR)))
        gate = thr["jepa_word_gate"]
        assert gate is not None
        keep = gate.verify(np.asarray([0.6, 0.2, 0.3]))
        assert len(keep) == 3

    def test_runner_delegates_to_v2_resolver(self, tmp_path, monkeypatch):
        """The glue runner adds NO gate logic: same function, same output."""
        W = _import_runner()
        V2Z, ctx, _cl, _d, _c, _hy = _synthetic_thresholds(
            tmp_path, monkeypatch, feasible=False)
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
        # car_utt_gate: utt-max >= 0.65 -> item1 (0.7) full, item2 (0.6) empty
        assert W.injections_for("car_utt_gate", 1, 100, "pos", thr,
                                [{}, {}], {}) == [["A", "B", "C"], []]
        # always_boost: the FULL bias list, every item
        assert W.injections_for("always_boost", 1, 100, "pos", thr,
                                [{}, {}], {}) == [list(b) for b in bias]

    def test_delegation_identity_all_arms(self, monkeypatch):
        W, V2C, disc, car, bias, thr = self._setup(monkeypatch)
        for arm in ("car_word_gate", "car_utt_gate", "jepa_utt_gate",
                    "jepa_word_gate", "always_boost", "no_gate"):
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
        import run_v2_zh as V2Z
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


# ---------------------------------------------------------------------------
# cache-tag provenance
# ---------------------------------------------------------------------------

class TestCacheProvenance:
    def test_tag_identifies_every_decode_knob(self):
        W = _import_runner()
        import run_afgbias_firered as R
        p = W.cache_path_for("car_word_gate", 1.0, 20261221, 100, "pos",
                             8, 400)
        name = p.name
        for frag in ("wsb_car_word_gate", "a1", f"rp{R.REP_PENALTY:g}",
                     "s20261221", "n100", "b8", "pos", "rev1", "n400"):
            assert frag in name, frag

    def test_loader_enforces_provenance(self, tmp_path):
        W = _import_runner()
        import run_afgbias_firered as R
        path = tmp_path / "dec.json"
        good = {"rep_penalty": R.REP_PENALTY, "alpha": 1.0, "batch": 8,
                "rows": ["甲", "乙"]}
        path.write_text(json.dumps(good), encoding="utf-8")
        assert W.load_decode_cache(path, 2, R.REP_PENALTY, 1.0, 8) \
            == ["甲", "乙"]
        for field, bad_val in (("rep_penalty", 1.0), ("alpha", 2.0),
                               ("batch", 64)):
            blob = dict(good)
            blob[field] = bad_val
            path.write_text(json.dumps(blob), encoding="utf-8")
            with pytest.raises(RuntimeError, match=field):
                W.load_decode_cache(path, 2, R.REP_PENALTY, 1.0, 8)
        path.write_text(json.dumps(good), encoding="utf-8")
        with pytest.raises(RuntimeError, match="row count"):
            W.load_decode_cache(path, 3, R.REP_PENALTY, 1.0, 8)

    def test_sweep_key_parsing_is_distinct(self):
        import unify_zh_numbers as U
        assert U._split_arm_key("always_boost_a0.4") == ("always_boost",
                                                         "0.4")
        assert U._split_arm_key("car_word_gate_a1") == ("car_word_gate",
                                                        "1")
        assert U._split_arm_key("jepa_utt_gate") == ("jepa_utt_gate", None)
        assert U._split_arm_key("no_gate_a1") == ("no_gate_a1", None)


# ---------------------------------------------------------------------------
# unify _blocks_to_cells cross-check
# ---------------------------------------------------------------------------

class TestBlocksToCells:
    def _blk(self, recall_vals, f1_vals):
        return {"hotword_recall": round(float(np.mean(recall_vals)), 4),
                "hotword_f1": round(float(np.mean(f1_vals)), 4),
                "hotword_precision": 0.5, "anti_false_accept": 0.0,
                "cer": 0.25,
                "per_item": {"recall": recall_vals, "f1": f1_vals}}

    def test_cells_and_crosscheck(self):
        import unify_zh_numbers as U
        seeds = (1, 2)
        smap = {1: self._blk([1.0, 0.0], [1.0, 0.0]),   # macro 0.5
                2: self._blk([1.0, 1.0], [1.0, 1.0])}   # macro 1.0
        cells = U._blocks_to_cells(smap, seeds, "test")
        # per-seed macros [0.5, 1.0] -> mean 0.75, population std 0.25
        assert cells["recall"] == "0.7500±0.2500"
        assert U._blocks_to_cells({1: smap[1]}, seeds, "test") is None
        bad = {1: self._blk([1.0, 0.0], [1.0, 0.0]),
               2: {"hotword_recall": 0.9, "hotword_f1": 0.9,
                   "hotword_precision": 0.9, "anti_false_accept": 0.0,
                   "cer": 0.2,
                   "per_item": {"recall": [1.0, 1.0], "f1": [1.0, 1.0]}}}
        with pytest.raises(ValueError, match="per-item recall mean"):
            U._blocks_to_cells(bad, seeds, "test")