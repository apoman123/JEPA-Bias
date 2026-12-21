"""Unit tests: benchmark/dataset registry self-consistency (proposal §6.6)."""

import pytest

from prever_bias.benchmarks.registry import (
    BASELINES,
    DATASETS,
    TIER_STRATEGY,
    comparison_plan,
    tier_summary,
    to_markdown_table,
    validate_registry,
)


def test_registry_is_self_consistent():
    """validate_registry() reports no problems on the shipped registry."""
    assert validate_registry() == []


def test_datasets_cover_proposal():
    """All 11 registered datasets (proposal §6.6.1 + sources + support) exist."""
    assert len(DATASETS) == 11
    ids = set(DATASETS)
    for expected in (
        "librispeech_rare5k", "contextual_earnings22", "aishell1", "st_cmds",
        "slidespeech", "wenespeech_subset", "keyasrbench", "musan_noise",
        "zh_homophone_stress", "anti_context", "noise_rir_aug",
    ):
        assert expected in ids
    for d in DATASETS.values():
        assert d.lang and d.role and d.vocab_protocol


def test_dataset_alignment_fields():
    """Downloadable datasets carry verified sources; sizes only when measured."""
    for d in DATASETS.values():
        if d.status == "downloadable":
            assert d.hf_id or d.official_url, d.id
        if d.size_verified:
            assert d.size_gb is not None and d.size_gb > 0, d.id
        if d.id == "librispeech_rare5k":
            assert d.hf_id == "openslr/librispeech_asr" and d.size_gb == pytest.approx(123.68)
        if d.id == "wenespeech_subset":
            assert d.hf_id == "wenet-e2e/wenetspeech" and "絕不碰" in d.notes or "DEV+TEST" in d.name


def test_tier_strategy_consistency():
    """Every baseline's strategy is exactly the one its tier implies."""
    for b in BASELINES:
        assert b.strategy == TIER_STRATEGY[b.tier]
    summary = tier_summary()
    assert set(summary) == {1, 2, 3}
    assert sum(summary.values()) == len(BASELINES)
    assert summary[1] >= 3 and summary[2] >= 4 and summary[3] >= 10


def test_key_competitors_present():
    """The named rivals from proposal §6.6.2 are in the registry."""
    names = {b.name for b in BASELINES}
    for expected in ("AFG-Bias", "CBCB", "CTC-WS", "PRISM", "BR-ASR", "EHRA", "VISH", "NAM+", "LLM-HB"):
        assert expected in names
    afb = next(b for b in BASELINES if b.name == "AFG-Bias")
    assert afb.tier == 2
    assert afb.url and "isca-archive.org" in afb.url


def test_reported_numbers_always_flagged():
    """Any reported (paper) number carries the ⚠ not-comparable marker."""
    for b in BASELINES:
        if b.reported is not None:
            assert "⚠" in b.reported, b.name


def test_urls_are_http_or_none():
    """No guessed/fabricated links: url is http(s) or None (verify in M1)."""
    for b in BASELINES:
        assert b.url is None or b.url.startswith(("http://", "https://"))
    for d in DATASETS.values():
        assert d.url is None or d.url.startswith(("http://", "https://"))


def test_comparison_plan_filters_by_tier():
    """comparison_plan returns exactly the baselines in the requested tiers."""
    plan1 = comparison_plan(tiers=(1,))
    assert all(b.tier == 1 for b in plan1)
    plan12 = comparison_plan(tiers=(1, 2))
    assert len(plan12) == len(plan1) + tier_summary()[2]
    assert all(b.strategy in ("rerun", "reimplement") for b in plan12)
    plan_all = comparison_plan(tiers=(1, 2, 3))
    assert len(plan_all) == len(BASELINES)


def test_markdown_table_renders():
    """to_markdown_table produces a pipe table with one row per baseline."""
    md = to_markdown_table(comparison_plan(tiers=(1, 2)), title="Unified harness")
    lines = [ln for ln in md.splitlines() if ln.startswith("|")]
    # header + separator + one row per tier-1/2 baseline
    assert len(lines) == 2 + tier_summary()[1] + tier_summary()[2]
    assert "AFG-Bias" in md
    empty = to_markdown_table([])
    assert "_(empty)_" in empty