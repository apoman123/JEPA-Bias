"""Unit tests: dataset manifest <-> registry <-> eval protocol cross-consistency.

These tests are the mechanical guarantee that experiments use the SAME datasets
as the competitors: manifest ids, registry ids, and eval-protocol ids must not
drift, and every dataset must carry a verified download source.
"""

import yaml
import pytest

from prever_bias.benchmarks import DATASETS
from prever_bias.data.download import load_manifest, manifest_stats

REPO_MANIFEST = "configs/datasets.yaml"
REPO_PROTOCOL = "configs/eval_protocol.yaml"


def test_manifest_loads(repo_root):
    """The shipped manifest loads with the full dataset set."""
    m = load_manifest(repo_root / REPO_MANIFEST)
    assert len(m["datasets"]) == 11


def test_manifest_ids_match_registry(repo_root):
    """Manifest ids and registry DATASETS ids are exactly equal (no drift)."""
    m = load_manifest(repo_root / REPO_MANIFEST)
    mids = {e["id"] for e in m["datasets"]}
    assert mids == set(DATASETS), f"manifest/registry drift: {mids ^ set(DATASETS)}"


def test_eval_protocol_datasets_known(repo_root):
    """Every dataset id listed in eval_protocol.yaml is registered."""
    proto = yaml.safe_load(open(repo_root / REPO_PROTOCOL, encoding="utf-8"))
    listed = set()
    for group in proto["datasets"].values():
        listed.update(group)
    unknown = listed - set(DATASETS)
    assert not unknown, f"eval_protocol references unknown datasets: {unknown}"
    assert listed == set(DATASETS), "eval_protocol should cover the full registry"


def test_stats_totals(repo_root):
    """Verified sizes sum correctly and coverage stats are sane."""
    m = load_manifest(repo_root / REPO_MANIFEST)
    s = manifest_stats(m)
    assert s["n_datasets"] == len(DATASETS)
    # verified: librispeech 123.68 + aishell 3.72 + wenespeech 354.10 (HF API 2026-12-21)
    assert s["size_gb_verified_sum"] == pytest.approx(481.50, abs=0.01)
    assert s["by_status"]["downloadable"] == 7
    assert s["by_status"]["selfbuilt"] == 3
    assert s["by_status"]["pending_release"] == 1
    assert "cbias-unified-eval" in s["baselines_covered"]


def test_downloadable_have_sources(repo_root):
    """Every downloadable dataset declares an HF id or an official URL."""
    m = load_manifest(repo_root / REPO_MANIFEST)
    for e in m["datasets"]:
        if e.get("status") == "downloadable":
            assert e.get("hf_id") or e.get("official_url"), e["id"]


def test_en_and_zh_coverage(repo_root):
    """The study covers English AND Simplified-Chinese (Mandarin) corpora."""
    m = load_manifest(repo_root / REPO_MANIFEST)
    langs = {e["lang"] for e in m["datasets"] if e.get("status") == "downloadable"}
    assert "en" in langs
    assert "zh" in langs  # aishell1 / st_cmds / wenespeech_subset


def test_manifest_rejects_duplicates(tmp_path):
    """Duplicate ids raise ValueError."""
    p = tmp_path / "m.yaml"
    p.write_text("datasets:\n  - id: x\n  - id: x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_manifest(p)