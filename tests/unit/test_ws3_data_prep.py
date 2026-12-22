"""Unit tests for WS3 S3.2 Chinese data-prep scripts (synthetic, no data needed).

Covers the block-disjointness discipline, hotword assembly, and transcript
parsing of ``scripts/ws3_zh_hotwords.py`` / ``scripts/ws3_aishell_prep.py``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS = REPO_ROOT / "scripts"


def _load_script(name: str):
    """Import a standalone script from ``scripts/`` as a module.

    Args:
        name: Script file name (e.g. ``ws3_zh_hotwords.py``).

    Returns:
        The imported module object.
    """
    path = SCRIPTS / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def zh():
    """Load the WS3 Chinese hotword script once per module."""
    return _load_script("ws3_zh_hotwords.py")


@pytest.fixture(scope="module")
def prep():
    """Load the WS3 AISHELL-1 prep script once per module."""
    return _load_script("ws3_aishell_prep.py")


def test_split_blocks_disjoint_and_covering(zh):
    words = [f"词{i:03d}" for i in range(100)]
    blocks = zh.split_blocks(words)
    assert len(blocks["train"]) == 60
    assert len(blocks["val"]) == 20
    assert len(blocks["test"]) == 20
    assert not (set(blocks["train"]) & set(blocks["val"]))
    assert not (set(blocks["train"]) & set(blocks["test"]))
    assert not (set(blocks["val"]) & set(blocks["test"]))
    assert blocks["train"] + blocks["val"] + blocks["test"] == words


def test_verify_disjoint_passes_and_fails(zh):
    blocks = {"train": ["aa", "bb"], "val": ["cc"], "test": ["dd"]}
    stats = zh.verify_disjoint(blocks, ["ee"])
    assert all(v == 0 for v in stats.values())
    bad = {"train": ["aa"], "val": ["aa"], "test": []}
    with pytest.raises(AssertionError):
        zh.verify_disjoint(bad, [])
    with pytest.raises(AssertionError):
        zh.verify_disjoint({"train": ["aa"], "val": [], "test": []}, ["aa"])


def test_assemble_hotwords_dedup_fill_order(zh):
    entities = ["北京", "上海", "北京"]  # dup dropped
    ngrams = ["上海", "长城", "广场", "天气"]
    out = zh.assemble_hotwords(entities, ngrams, 4)
    assert out == ["北京", "上海", "长城", "广场"]  # entities first, dedup, order kept
    with pytest.raises(ValueError):
        zh.assemble_hotwords(["北京"], ["上海"], 5)  # pool exhausted


def test_build_rejects_out_of_band_size(zh):
    with pytest.raises(ValueError):
        zh.build(n_hotwords=300)  # below AFG-Bias 500-2000 band
    with pytest.raises(ValueError):
        zh.build(n_hotwords=2500)


def test_parse_transcript_valid_and_skipped(prep, tmp_path):
    t = tmp_path / "aishell_transcript_v0.8.txt"
    t.write_text(
        "BAC009S0002W0122 他穿着蓝色外套\n"
        "BAC009S0002W0123 万龙滑雪场位于北京\n"
        "garbage line without id\n",
        encoding="utf-8",
    )
    out = prep.parse_transcript(t)
    assert out == {
        "BAC009S0002W0122": "他穿着蓝色外套",
        "BAC009S0002W0123": "万龙滑雪场位于北京",
    }