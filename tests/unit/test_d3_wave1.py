"""Wave 1 (WS-D representation) unit tests: CPU-only, no model/GPU."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from d3_extract import final_layer_keys, infer_n_layers  # noqa: E402
from d3_probe_battery import (  # noqa: E402
    final_layer_keys as probe_final_keys,
    grouped_split_indices,
    probe_binary,
    probe_transfer,
)
from d3_attribution import occlude_blocks  # noqa: E402
from d3_anchor_ablation import aggregate_seed_metrics  # noqa: E402
from diagnose_modeb_edsweep import load_checkpoint_config  # noqa: E402


@pytest.mark.parametrize("n,expected", [
    (4, ("win_L4", "utt_L4", "ctx_L4")),
    (6, ("win_L6", "utt_L6", "ctx_L6")),
    (12, ("win_L12", "utt_L12", "ctx_L12")),
])
def test_final_layer_key_parameterization(n, expected):
    assert final_layer_keys(n) == expected
    feats = {f"win_L{k}": np.zeros((2, 3)) for k in range(1, n + 1)}
    feats[expected[1]] = np.zeros((2, 3))
    feats[expected[2]] = np.zeros((2, 3))
    assert infer_n_layers(feats) == n
    assert probe_final_keys(feats) == expected


def test_final_layer_keys_legacy_fallback():
    # Old extraction: only utt_L4/ctx_L4, which denoted the final layer.
    assert probe_final_keys({"win_L6": 1, "utt_L4": 1, "ctx_L4": 1}) == (
        "win_L6", "utt_L4", "ctx_L4")


def test_grouped_split_is_group_disjoint():
    groups = np.array(["a"] * 5 + ["b"] * 5 + ["c"] * 4 + ["d"] * 6)
    tr, te = grouped_split_indices(groups, seed=0)
    assert len(set(groups[tr])) & len(set(groups[te])) == 0 or not (
        set(groups[tr]) & set(groups[te]))
    assert sorted(np.concatenate([tr, te]).tolist()) == list(range(len(groups)))


def test_probe_binary_seeded_determinism():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 4)).astype(np.float32)
    y = (X[:, 0] + rng.normal(scale=0.3, size=120) > 0).astype(int)
    r1 = probe_binary(X, y, seed=3, epochs=60, n_perm=0)
    r2 = probe_binary(X, y, seed=3, epochs=60, n_perm=0)
    assert r1["test_auc"] == r2["test_auc"]


def test_probe_transfer_fits_train_only():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(160, 4)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    r = probe_transfer(X, y, np.arange(160) < 100, np.arange(160) >= 100,
                       seed=0, epochs=120)
    assert r["n_train"] == 100 and r["n_test"] == 60
    assert r["test_auc"] > 0.75


def test_joint_eh_occlusion_zeroes_all_eh_blocks():
    # d_model=2, d_out=3 -> blocks z_w(2), e_h_pos(3), e_h_nm(3), diff(3)
    head = torch.nn.Linear(11, 1, bias=False)
    with torch.no_grad():
        head.weight[:] = torch.arange(1, 12, dtype=torch.float32) / 10.0
    X = np.arange(22, dtype=np.float32).reshape(2, 11)
    offsets = {"z_w": (0, 2), "e_h_pos": (2, 5), "e_h_nm": (5, 8), "diff": (8, 11)}
    mean_blocks = {k: np.zeros((1, hi - lo), dtype=np.float32)
                   for k, (lo, hi) in offsets.items()}
    single = occlude_blocks(X, offsets, mean_blocks, ("e_h_pos",), "zeros", head)
    joint = occlude_blocks(X, offsets, mean_blocks,
                           ("e_h_pos", "e_h_nm", "diff"), "zeros", head)
    # Joint = head on z_w only (bias-free): weight[0:2] . X[:, :2]
    expect = (head.weight.detach().numpy()[0, :2] * X[:, :2]).sum(1)
    assert np.allclose(joint, expect, atol=1e-5)
    assert not np.allclose(single, joint)


def test_aggregate_seed_metrics():
    runs = [{"seed": 1, "gate_metrics": {"disc": 0.74, "s": 0.50}},
            {"seed": 2, "gate_metrics": {"disc": 0.76, "s": 0.52}}]
    agg = aggregate_seed_metrics(runs)
    assert agg["n_seeds"] == 2
    assert agg["disc"]["mean"] == pytest.approx(0.75)
    assert agg["disc"]["range"] == [0.74, 0.76]


def test_edsweep_config_from_history_json(tmp_path):
    (tmp_path / "history.json").write_text(
        '{"config": {"n_layers": 12, "d_model": 512}}')
    cfg, src = load_checkpoint_config(tmp_path / "checkpoint.pt")
    assert cfg["n_layers"] == 12 and str(tmp_path) in src
    cfg2, src2 = load_checkpoint_config(tmp_path / "missing" / "checkpoint.pt")
    assert "EXP_CONFIG" in src2
