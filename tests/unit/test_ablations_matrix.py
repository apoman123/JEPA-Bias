"""Unit tests: ablation matrix loading, override merging, run expansion."""

import pytest

from prever_bias.ablations.matrix import (
    FAMILIES,
    AblationLevel,
    AblationMatrix,
    AblationSpec,
    expand_runs,
    load_matrix,
    merge_overrides,
    sweep_spec,
)

REPO_CONFIG = "configs/ablations.yaml"


def test_load_repo_matrix(repo_root):
    """The shipped ablations.yaml loads and matches proposal §6.5 coverage."""
    matrix = load_matrix(repo_root / REPO_CONFIG)
    names = {s.name for s in matrix.specs}
    # core axes A1-A6, A15-A17; robustness A7-A14, A18; stress S1-S4
    expected = {
        "A1_objective", "A2_scoring_mode", "A3_anchor_schedule", "A4_data_mix",
        "A5_calibrator", "A6_integration", "A15_gmm_components", "A16_scale",
        "A17_near_miss_sampling", "A7_control_windows", "A8_window_misspecification",
        "A9_snr_robustness", "A10_speed_mismatch", "A11_voice_holdout",
        "A12_distractor_sweep", "A13_hotword_novelty", "A14_gate_operating_point",
        "A18_seed_variance", "S1_longform_drift", "S2_noise_farfield",
        "S3_vocab_hot_update", "S4_multitalker_preview",
    }
    assert expected <= names
    for spec in matrix.specs:
        assert spec.family in FAMILIES
        assert len(spec.levels) >= 1
        assert len(spec.seeds) >= 1
        for level in spec.levels:
            assert level.id
            assert isinstance(level.overrides, dict)


def test_load_matrix_defaults_applied(tmp_path):
    """Spec-level seeds/dataset override matrix defaults; missing keys inherit."""
    path = tmp_path / "m.yaml"
    path.write_text(
        "defaults:\n  seeds: [7, 8]\n  dataset: d1\nspecs:\n"
        "  - name: X\n    levels:\n      - {id: a, overrides: {k: 1}}\n"
        "  - name: Y\n    seeds: [9]\n    dataset: d2\n"
        "    levels:\n      - {id: b, overrides: {}}\n",
        encoding="utf-8",
    )
    matrix = load_matrix(path)
    assert matrix.specs[0].seeds == (7, 8)
    assert matrix.specs[0].dataset == "d1"
    assert matrix.specs[1].seeds == (9,)
    assert matrix.specs[1].dataset == "d2"


def test_load_matrix_rejects_bad_input(tmp_path):
    """Invalid matrices raise ValueError with actionable messages."""
    empty = tmp_path / "empty.yaml"
    empty.write_text("defaults: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no specs"):
        load_matrix(empty)

    bad_family = tmp_path / "bad.yaml"
    bad_family.write_text(
        "specs:\n  - name: X\n    family: nonsense\n"
        "    levels:\n      - {id: a, overrides: {}}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown family"):
        load_matrix(bad_family)

    dup_levels = tmp_path / "dup.yaml"
    dup_levels.write_text(
        "specs:\n  - name: X\n    levels:\n"
        "      - {id: a, overrides: {}}\n      - {id: a, overrides: {}}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate level ids"):
        load_matrix(dup_levels)


def test_merge_overrides_dot_keys_and_no_mutation():
    """Dot keys create nested paths; base dict is never mutated."""
    base = {"training": {"steps": 6, "lr": 0.001}, "gate": {"target_fpr": 0.05}}
    merged = merge_overrides(base, {"training.steps": 2, "data.new_key": 5})
    assert merged["training"] == {"steps": 2, "lr": 0.001}
    assert merged["data"] == {"new_key": 5}
    assert merged["gate"] == {"target_fpr": 0.05}
    assert base["training"]["steps"] == 6  # untouched
    assert "data" not in base


def test_merge_overrides_collision_raises():
    """A dot path through a scalar leaf raises ValueError."""
    with pytest.raises(ValueError, match="collides"):
        merge_overrides({"a": 1}, {"a.b": 2})


def test_expand_runs_counts_ids_and_reference():
    """Runs = specs x levels x seeds; first level of each spec is reference."""
    matrix = AblationMatrix(
        source="<test>",
        defaults={"seeds": [0, 1]},
        specs=(
            AblationSpec(
                name="S1", family="core", description="",
                levels=(AblationLevel(id="l1"), AblationLevel(id="l2")),
                seeds=(0, 1),
            ),
            AblationSpec(
                name="S2", family="stress", description="",
                levels=(AblationLevel(id="only"),),
                seeds=(0, 1, 2),
            ),
        ),
    )
    runs = expand_runs(matrix)
    assert len(runs) == 2 * 2 + 1 * 3
    assert len({r["run_id"] for r in runs}) == len(runs)
    s1 = [r for r in runs if r["spec"] == "S1"]
    assert [r["reference"] for r in s1 if r["level"] == "l1"] == [True, True]
    assert all(not r["reference"] for r in s1 if r["level"] == "l2")
    assert runs[0]["run_id"] == "S1__l1__s0"


def test_sweep_spec_helper():
    """sweep_spec builds single-axis specs with base overrides applied."""
    spec = sweep_spec(
        "X", "robustness", "data.x",
        [("v1", 1), ("v2", 2)],
        base_overrides={"training.steps": 3},
        seeds=(0,),
    )
    assert spec.levels[0].overrides == {"training.steps": 3, "data.x": 1}
    assert spec.levels[1].id == "v2"
    assert spec.seeds == (0,)
    assert spec.family == "robustness"