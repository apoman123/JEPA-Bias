"""Integration: ablation runner end-to-end with a fake pipeline (fast, no torch)."""

import json

import pytest

from prever_bias.ablations.matrix import (
    AblationLevel,
    AblationMatrix,
    AblationSpec,
    expand_runs,
    merge_overrides,
)
from prever_bias.ablations.runner import config_hash, run_matrix


def _mini_matrix() -> AblationMatrix:
    """Build a 1-spec x 3-level x 3-seed test matrix."""
    return AblationMatrix(
        source="<test:mini>",
        defaults={"seeds": [0, 1, 2]},
        specs=(
            AblationSpec(
                name="T1_sweep",
                family="core",
                description="test sweep over a.b",
                levels=(
                    AblationLevel(id="ref", overrides={"a.b": 1}),
                    AblationLevel(id="l2", overrides={"a.b": 2}),
                    AblationLevel(id="l3", overrides={"a.b": 3}),
                ),
                seeds=(0, 1, 2),
            ),
        ),
    )


def test_expand_runs_mini():
    """Mini matrix expands to 9 unique runs with one reference per spec."""
    runs = expand_runs(_mini_matrix())
    assert len(runs) == 9
    assert len({r["run_id"] for r in runs}) == 9
    assert sum(1 for r in runs if r["reference"]) == 3


def test_run_matrix_aggregates_mean_std_and_ci():
    """Aggregation computes mean/std per level and CI vs the reference level."""

    def pipeline_fn(run):
        base = run["overrides"]["a.b"]
        metrics = {"loss": float(base * 10 + run["seed"])}
        paired = None if run["reference"] else [0.1, 0.2, -0.1, 0.05]
        return {"metrics": metrics, "paired_diffs": paired}

    ledger = run_matrix(_mini_matrix(), pipeline_fn, n_boot=100, seed=42)
    assert ledger["n_runs"] == 9
    agg = ledger["aggregate"]["T1_sweep"]
    # seeds 0,1,2 -> mean = base*10 + 1
    assert agg["ref"]["metrics"]["loss"]["mean"] == pytest.approx(11.0)
    assert agg["l2"]["metrics"]["loss"]["mean"] == pytest.approx(21.0)
    assert agg["l3"]["metrics"]["loss"]["mean"] == pytest.approx(31.0)
    assert agg["ref"]["paired_ci_vs_reference"] is None
    ci = agg["l2"]["paired_ci_vs_reference"]
    assert ci is not None
    assert ci["lo"] <= ci["point"] <= ci["hi"]
    assert ci["point"] == pytest.approx(0.0625)  # mean of [0.1,0.2,-0.1,0.05] x 3 seeds
    assert agg["l2"]["n_seeds"] == 3


def test_run_matrix_config_hashes_differ_per_level():
    """Distinct overrides produce distinct config hashes (reproducibility ledger)."""

    def pipeline_fn(run):
        return {"metrics": {"x": float(run["seed"])}}

    ledger = run_matrix(_mini_matrix(), pipeline_fn)
    hashes = {r["config_hash"] for r in ledger["runs"] if r["spec"] == "T1_sweep"}
    assert len(hashes) == 3
    # hash is stable across identical configs
    assert config_hash({"a": {"b": 1}}) == config_hash({"a": {"b": 1}})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_run_matrix_writes_ledger(tmp_path):
    """output_path writes a readable JSON ledger with runs + aggregate."""
    out = tmp_path / "ledger.json"

    def pipeline_fn(run):
        return {"metrics": {"x": 1.0}}

    run_matrix(_mini_matrix(), pipeline_fn, output_path=str(out))
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["n_runs"] == 9
    assert "T1_sweep" in data["aggregate"]
    assert len(data["runs"]) == 9
    assert all(r["config_hash"] for r in data["runs"])


def test_run_matrix_merge_overrides_into_base_config():
    """Run configs equal base config deep-merged with level overrides."""
    matrix = AblationMatrix(
        source="<test:base>",
        defaults={"seeds": [0], "config": {"training": {"steps": 6, "lr": 1e-3}}},
        specs=(
            AblationSpec(
                name="B1", family="core", description="",
                levels=(AblationLevel(id="l1", overrides={"training.steps": 2}),),
                seeds=(0,),
            ),
        ),
    )
    run = expand_runs(matrix)[0]
    assert run["config"] == {"training": {"steps": 2, "lr": 0.001}}
    # base untouched
    assert merge_overrides({"training": {"steps": 6}}, {"training.steps": 2}) == {
        "training": {"steps": 2}
    }