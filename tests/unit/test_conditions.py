"""Unit tests: condition-alignment checker (proposal §6.6.5 strictness clause)."""

from dataclasses import replace

import pytest

from prever_bias.eval.conditions import (
    RunSpec,
    check_against_all,
    check_alignment,
    load_profiles,
    pending_items,
)

REPO_CONFIG = "configs/experiment_conditions.yaml"


@pytest.fixture(scope="module")
def profiles(repo_root):
    return load_profiles(repo_root / REPO_CONFIG)


def _aligned_cbias_run(profiles) -> RunSpec:
    """Build a run that satisfies every cbias_unified condition."""
    p = profiles["cbias_unified"]
    return RunSpec(
        profile_id="cbias_unified",
        dataset="librispeech_rare5k",
        split="test-clean",
        base_model="whisper-large-v3",
        metrics=("wer", "b_wer", "u_wer", "anti_context"),
        decoding_modes=("greedy", "beam"),
        distractor_ns=(0, 500, 1000, 2000, 5000),
        seeds=3,
        anti_context=True,
        vocab_protocol=p.vocab_protocol,
    )


def test_profiles_load(profiles):
    """All seven competitor profiles load with sources and seed floors."""
    assert set(profiles) >= {
        "cbias_unified", "afg_bias", "dyn_vocab", "cbcb", "sap2", "keyasrbench", "llm_hb",
    }
    for p in profiles.values():
        assert p.source, p.id
        assert p.seeds_min >= 3, p.id


def test_aligned_run_has_no_violations(profiles):
    """A fully aligned run produces zero violations."""
    run = _aligned_cbias_run(profiles)
    assert check_alignment(run, profiles["cbias_unified"]) == []


def test_wrong_dataset_violation(profiles):
    """A dataset outside the profile is a violation."""
    run = replace(_aligned_cbias_run(profiles), dataset="wenespeech_subset")
    v = check_alignment(run, profiles["cbias_unified"])
    assert any("dataset" in x for x in v)


def test_wrong_split_violation(profiles):
    """Splits pinned by the profile must match."""
    run = replace(_aligned_cbias_run(profiles), split="dev-other")
    v = check_alignment(run, profiles["cbias_unified"])
    assert any("split" in x for x in v)


def test_base_model_violation(profiles):
    """Only the profile's accepted base models pass."""
    run = replace(_aligned_cbias_run(profiles), base_model="some-other-model")
    v = check_alignment(run, profiles["cbias_unified"])
    assert any("base model" in x for x in v)


def test_missing_metrics_modes_seeds_anti_context(profiles):
    """Metric/mode/seed/anti-context shortfalls each produce violations."""
    run = replace(
        _aligned_cbias_run(profiles),
        metrics=("wer",),
        decoding_modes=("greedy",),
        seeds=2,
        anti_context=False,
    )
    v = check_alignment(run, profiles["cbias_unified"])
    assert any("metrics" in x for x in v)
    assert any("decoding" in x for x in v)
    assert any("seeds" in x for x in v)
    assert any("anti-context" in x for x in v)


def test_distractor_coverage_violation(profiles):
    """The run must cover the profile's full distractor sweep."""
    run = replace(_aligned_cbias_run(profiles), distractor_ns=(0, 500))
    v = check_alignment(run, profiles["cbias_unified"])
    assert any("distractor" in x for x in v)


def test_vocab_mismatch_violation(profiles):
    """Vocab construction protocol must match the profile string."""
    run = replace(_aligned_cbias_run(profiles), vocab_protocol="whatever")
    v = check_alignment(run, profiles["cbias_unified"])
    assert any("vocab protocol" in x for x in v)


def test_check_against_all(profiles):
    """Multi-profile view: aligned for cbias, violating elsewhere."""
    out = check_against_all(_aligned_cbias_run(profiles), profiles)
    assert set(out) == set(profiles)
    assert out["cbias_unified"] == []
    assert out["afg_bias"]  # dataset/metric mismatches expected
    assert any(out[p] for p in out if p != "cbias_unified")


def test_pending_items_exist(profiles):
    """Unresolved specifics are collected for the M1 checklist (no guessing)."""
    pend = pending_items(profiles)
    assert "cbias_unified" in pend
    assert any("beam" in p.lower() for p in pend["cbias_unified"])


def test_profile_datasets_exist_in_registry(profiles):
    """Every profile dataset id is a registered dataset (no dangling refs)."""
    from prever_bias.benchmarks import DATASETS

    for p in profiles.values():
        for d in p.datasets:
            assert d in DATASETS, f"profile {p.id} references unknown dataset {d}"