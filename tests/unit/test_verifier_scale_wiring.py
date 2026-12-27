"""Unit tests: WS-D D1 scaling-ladder wiring (model-size flags -> VerifierConfig).

Covers:
- ``VerifierConfig.from_dict`` A16-style flat ``model`` section mapping and
  precedence (model > encoder/predictor sections; training still wins last);
- ``common.add_size_args`` / ``common.apply_size_args`` CLI -> config flow;
- exact parameter counts at each ladder level (S/M/L) with the predictor and
  the pretrain-only masked predictor pinned to 4 layers (D1.1 budget table,
  en-like vocab 100 phonemes / 700 chars, n_clusters=64, disc head on);
- budget guard: L active params (total minus the unused masked predictor)
  must stay within the ~50-100M proposal budget.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "src", REPO_ROOT / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common
from jepa_bias.training.train_verifier import VerifierConfig, VerifierModel

PIN = {"pred_n_layers": 4, "mask_pred_n_layers": 4}

# Exact counts measured 2026-12-28 (CPU, torch deterministic construction;
# en-like vocab n_phonemes=100 / n_chars=700, n_clusters=64, disc_head=True).
EXPECTED = {
    "S": {"total": 5487809, "encoder": 1274368, "predictor": 1967232,
          "masked_predictor": 1917888, "active": 3569921},
    "M": {"total": 22697921, "encoder": 7275712, "predictor": 7547136,
          "masked_predictor": 7448448, "active": 15249473},
    "L": {"total": 116585153, "encoder": 57069376, "predictor": 29544960,
          "masked_predictor": 29347584, "active": 87237569},
}
LADDER = [("S", 192, 4, 6), ("M", 384, 6, 6), ("L", 768, 12, 12)]

BASE_CFG = {
    "seed": 20261221,
    "encoder": {"d_model": 192, "n_layers": 4, "n_heads": 6, "ffn_mult": 2,
                "patch_frames": 3},
    "predictor": {"max_win": 512, "n_layers": 4, "d_hotword": 256},
    "text_tower": {"phoneme_dim": 48, "char_dim": 16, "d_out": 256},
    "gmm": {"n_clusters": 64},
    "frontend": {"n_mels": 128},
    "training": {"steps": 4000, "disc_head": True, "lam_disc": 1.0,
                 "include_negatives": True},
}


def _ladder_config(level: str, d: int, nl: int, nh: int) -> VerifierConfig:
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE_CFG.items()}
    cfg["model"] = {**PIN, "d_model": d, "n_layers": nl, "n_heads": nh}
    vcfg = VerifierConfig.from_dict(cfg)
    vcfg.n_phonemes = 100
    vcfg.n_chars = 700
    return vcfg


def test_from_dict_model_section_maps_size_keys():
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE_CFG.items()}
    cfg["model"] = {"d_model": 384, "n_layers": 6, "n_heads": 8,
                    "patch_frames": 1, "pred_n_layers": 2, "ffn_mult": 4}
    v = VerifierConfig.from_dict(cfg)
    assert v.d_model == 384
    assert v.n_layers == 6
    assert v.n_heads == 8
    assert v.patch_frames == 1
    assert v.pred_n_layers == 2
    assert v.ffn_mult == 4
    assert v.mask_pred_n_layers is None  # historical default = n_layers


def test_from_dict_model_section_wins_over_encoder_and_predictor():
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE_CFG.items()}
    cfg["model"] = {"d_model": 768, "n_layers": 12}
    v = VerifierConfig.from_dict(cfg)
    # encoder section says 192/4, predictor section says n_layers=4; model wins
    assert v.d_model == 768
    assert v.n_layers == 12
    # training section still wins over everything
    assert v.steps == 4000
    assert v.disc_head is True


def test_mask_pred_n_layers_defaults_to_n_layers_backward_compat():
    cfg1 = {k: (dict(x) if isinstance(x, dict) else x) for k, x in BASE_CFG.items()}
    cfg1["model"] = {"d_model": 384, "n_layers": 6}  # M-sized, mask NOT pinned
    v1 = VerifierConfig.from_dict(cfg1)
    v1.n_phonemes, v1.n_chars = 100, 700
    n_default = sum(p.numel() for p in VerifierModel(v1).masked_predictor.parameters())
    cfg2 = {k: (dict(x) if isinstance(x, dict) else x) for k, x in BASE_CFG.items()}
    cfg2["model"] = {"d_model": 384, "n_layers": 6, "mask_pred_n_layers": 6}
    v2 = VerifierConfig.from_dict(cfg2)
    v2.n_phonemes, v2.n_chars = 100, 700
    n_explicit = sum(p.numel() for p in VerifierModel(v2).masked_predictor.parameters())
    # None (historical) == explicitly n_layers
    assert n_default == n_explicit


def test_mask_pred_pin_shrinks_at_M():
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE_CFG.items()}
    cfg["model"] = {"d_model": 384, "n_layers": 6}
    v_un = VerifierConfig.from_dict(cfg)
    v_un.n_phonemes, v_un.n_chars = 100, 700
    n_un = sum(p.numel() for p in VerifierModel(v_un).masked_predictor.parameters())
    cfg["model"] = {"d_model": 384, "n_layers": 6, "mask_pred_n_layers": 4}
    v_p = VerifierConfig.from_dict(cfg)
    v_p.n_phonemes, v_p.n_chars = 100, 700
    n_p = sum(p.numel() for p in VerifierModel(v_p).masked_predictor.parameters())
    assert n_p < n_un


@pytest.mark.parametrize("level,d,nl,nh", LADDER)
def test_ladder_param_counts_exact(level, d, nl, nh):
    v = _ladder_config(level, d, nl, nh)
    m = VerifierModel(v)
    exp = EXPECTED[level]
    total = sum(p.numel() for p in m.parameters())
    enc = sum(p.numel() for p in m.encoder.parameters())
    pred = sum(p.numel() for p in m.predictor.parameters())
    mask = sum(p.numel() for p in m.masked_predictor.parameters())
    assert total == exp["total"]
    assert enc == exp["encoder"]
    assert pred == exp["predictor"]
    assert mask == exp["masked_predictor"]
    assert total - mask == exp["active"]


def test_ladder_size_ordering_monotonic():
    totals = []
    for level, d, nl, nh in LADDER:
        m = VerifierModel(_ladder_config(level, d, nl, nh))
        totals.append(sum(p.numel() for p in m.parameters()))
    assert totals[0] < totals[1] < totals[2]


def test_l_budget_within_100m_active():
    """D1.1 budget guard: L active params (excl. unused masked predictor)."""
    v = _ladder_config("L", 768, 12, 12)
    m = VerifierModel(v)
    active = sum(p.numel() for p in m.parameters()) - sum(
        p.numel() for p in m.masked_predictor.parameters())
    assert active <= 100_000_000


def test_apply_size_args_flags_flow_into_model_section():
    parser = argparse.ArgumentParser()
    common.add_size_args(parser)
    args = parser.parse_args(["--d-model", "384", "--n-layers", "6",
                              "--n-heads", "6", "--pred-n-layers", "4",
                              "--mask-pred-n-layers", "4", "--patch-frames", "1"])
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE_CFG.items()}
    out = common.apply_size_args(cfg, args)
    assert out is cfg  # in-place
    assert cfg["model"] == {"d_model": 384, "n_layers": 6, "n_heads": 6,
                            "pred_n_layers": 4, "mask_pred_n_layers": 4,
                            "patch_frames": 1}
    v = VerifierConfig.from_dict(cfg)
    assert (v.d_model, v.n_layers, v.n_heads) == (384, 6, 6)
    assert (v.pred_n_layers, v.mask_pred_n_layers, v.patch_frames) == (4, 4, 1)


def test_apply_size_args_json_override_deep_merge():
    parser = argparse.ArgumentParser()
    common.add_size_args(parser)
    args = parser.parse_args([
        "--config-override",
        '{"model": {"d_model": 768}, "training": {"steps": 100}, '
        '"encoder": {"patch_frames": 1}}',
    ])
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE_CFG.items()}
    common.apply_size_args(cfg, args)
    assert cfg["model"] == {"d_model": 768}
    assert cfg["training"]["steps"] == 100  # deep merge, other keys kept
    assert cfg["training"]["disc_head"] is True
    assert cfg["encoder"]["patch_frames"] == 1
    assert cfg["encoder"]["d_model"] == 192  # untouched


def test_apply_size_args_noop_without_flags():
    parser = argparse.ArgumentParser()
    common.add_size_args(parser)
    args = parser.parse_args([])
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE_CFG.items()}
    before = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
    common.apply_size_args(cfg, args)
    assert cfg == before