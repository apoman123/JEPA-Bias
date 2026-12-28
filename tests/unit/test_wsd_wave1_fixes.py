"""Unit tests: WS-D scaling Wave 1 fixes (F1, F2, F3).

- F1: ``cal_single_zh`` / ``hybrid_zh`` cache keys carry tag + checkpoint
  stem, and ``need_model=False`` cache hits verify blob provenance.
- F2: ``pretrain_encoder.peak_vram_mb`` converts bytes and is wired into
  ``history.json`` (code-level only; no training).
- F3: ``wsd_analyze.load_d1probe`` sources the ed-2 delta from
  diagnose_modeb artifacts and reports uncomputed when absent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "src", REPO_ROOT / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

pytest.importorskip("torch")


def _import_v2():
    import run_v2_zh
    return run_v2_zh


def _ctx(tag="wsdL1", ckpt="verifier_scale_l__random__s20261221", n=12):
    return {"tag": tag, "ckpt_dir": f"outputs/experiments/{ckpt}",
            "cal_items": [{} for _ in range(n)], "model": None}


class TestCacheKeysIncludeTag:
    def test_single_and_hybrid_keys_differ_by_tag_and_checkpoint(self):
        V2Z = _import_v2()
        s_ctx, l_ctx = _ctx("wsdS1", "verifier_scale_s__random__s20261221"), _ctx()
        assert V2Z.cal_single_cache_name(s_ctx) != V2Z.cal_single_cache_name(l_ctx)
        assert V2Z.hybrid_cache_name(s_ctx) != V2Z.hybrid_cache_name(l_ctx)
        assert "__wsdL1__verifier_scale_l__random__s20261221" in \
            V2Z.cal_single_cache_name(l_ctx)
        assert "__wsdL1__verifier_scale_l__random__s20261221" in \
            V2Z.hybrid_cache_name(l_ctx)

    def test_same_tag_different_checkpoint_differs(self):
        V2Z = _import_v2()
        a, b = _ctx("wsdS1"), _ctx("wsdS1", "verifier_scale_s__random__s20261222")
        assert V2Z.cal_single_cache_name(a) != V2Z.cal_single_cache_name(b)


class TestCacheProvenance:
    def test_strict_rejects_mismatched_and_missing_provenance(self, tmp_path):
        V2Z = _import_v2()
        ctx = _ctx()
        with pytest.raises(RuntimeError):
            V2Z._verify_cache_provenance(
                {"tag": "wsdS1", "checkpoint": "other"}, ctx, tmp_path / "x.json",
                strict=True)
        with pytest.raises(RuntimeError):
            V2Z._verify_cache_provenance({}, ctx, tmp_path / "x.json", strict=True)

    def test_strict_accepts_matching_provenance(self, tmp_path):
        V2Z = _import_v2()
        V2Z._verify_cache_provenance(
            {"tag": "wsdL1", "checkpoint": "verifier_scale_l__random__s20261221"},
            _ctx(), tmp_path / "x.json", strict=True)

    def test_cal_single_hit_without_model_rejects_wrong_tag(self, tmp_path, monkeypatch):
        V2Z = _import_v2()
        ctx = _ctx()
        name = V2Z.cal_single_cache_name(ctx)
        (tmp_path / name).write_text(json.dumps(
            {"classes": [], "c_disc": [], "c_car": [],
             "tag": "wsdS1", "checkpoint": "verifier_scale_s__random__s20261221"}))
        monkeypatch.setattr(V2Z, "_cache_path", lambda n: tmp_path / n)
        with pytest.raises(RuntimeError):
            V2Z.cal_single_zh(ctx)


class TestPretrainVram:
    def test_peak_vram_mb_converts_bytes(self):
        import pretrain_encoder
        assert pretrain_encoder.peak_vram_mb(77_900_000_000) == 77900.0

    def test_peak_vram_mb_none_without_cuda(self, monkeypatch):
        import torch
        import pretrain_encoder
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert pretrain_encoder.peak_vram_mb() is None

    def test_history_write_includes_peak_vram_mb(self):
        src = (REPO_ROOT / "experiments" / "pretrain_encoder.py").read_text()
        assert '"peak_vram_mb": peak_vram' in src
        assert "torch.cuda.max_memory_allocated" in src
        assert "reset_peak_memory_stats" in src


class TestLoadD1Probe:
    def _write_probe(self, base, dirname, checkpoint, ed2_auc):
        d = base / dirname
        d.mkdir(parents=True)
        (d / "diagnose_modeb_results.json").write_text(json.dumps({
            "meta": {"checkpoint": checkpoint},
            "D1_encoder_probe": {"ed2": {
                "probe_test_auc_present_vs_nearmiss": ed2_auc}},
        }))

    def test_computes_delta_from_artifacts(self, tmp_path):
        import wsd_analyze
        self._write_probe(tmp_path, "diagnose_modeb_wsd_en_s_random",
                          "outputs/experiments/verifier_scale_en_s__random__s20261221/checkpoint.pt",
                          0.5467)
        self._write_probe(tmp_path, "diagnose_modeb_wsd_en_l_random",
                          "outputs/experiments/verifier_scale_en_l__random__s20261221/checkpoint.pt",
                          0.5490)
        out = wsd_analyze.load_d1probe(tmp_path)
        assert out["status"] == "computed"
        assert out["delta"] == 0.0023
        assert out["sources"]["S"]["auc"] == 0.5467

    def test_uncomputed_when_artifacts_missing(self, tmp_path):
        import wsd_analyze
        out = wsd_analyze.load_d1probe(tmp_path)
        assert out == {"S": None, "L": None, "delta": None,
                       "sources": {}, "status": "uncomputed"}
