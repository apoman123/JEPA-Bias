"""WS-D D1.1: exact per-level parameter table for the scaling ladder.

Builds ``VerifierModel`` at each ladder level (S/M/L) with the predictor and
the pretrain-only masked predictor PINNED (pred_n_layers=4,
mask_pred_n_layers=4) and reports total / encoder / predictor / other
parameter counts for both lineage vocabs (EN insertion vocab, ZH inserted_zh
vocab). Writes ``outputs/experiments/wsd_param_table.json`` and prints a
markdown table.

Usage (server):
    CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/wsd_param_table.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from common import DATA_DIR, OUT_DIR, log
from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p

from jepa_bias.models.text_tower import build_vocab
from jepa_bias.training.train_verifier import VerifierConfig, VerifierModel
from train_verifier_exp import EXP_CONFIG, build_exp_vocab
from train_verifier_zh import build_zh_vocab

# Ladder definition (D1.1): encoder depth/width per level; heads keep
# head_dim ~64 at M/L (S keeps the production 6 heads @ d192 = head_dim 32).
LADDER = [
    {"level": "S", "d_model": 192, "n_layers": 4, "n_heads": 6},
    {"level": "M", "d_model": 384, "n_layers": 6, "n_heads": 6},
    {"level": "L", "d_model": 768, "n_layers": 12, "n_heads": 12},
]
PIN = {"pred_n_layers": 4, "mask_pred_n_layers": 4}


def count_params(model: VerifierModel) -> dict:
    """Split parameter count into encoder / predictor / masked_pred / other.

    Args:
        model: Built VerifierModel.

    Returns:
        Dict of component -> param count (int).
    """
    counts = {
        "encoder": sum(p.numel() for p in model.encoder.parameters()),
        "predictor": sum(p.numel() for p in model.predictor.parameters()),
        "masked_predictor": sum(p.numel() for p in model.masked_predictor.parameters()),
        "tower": sum(p.numel() for p in model.tower.parameters()),
    }
    other = sum(p.numel() for p in model.parameters()) - sum(counts.values())
    counts["other_disc_ced"] = other
    counts["total"] = sum(counts.values())
    # params that actually receive gradients during verifier training
    counts["active_total"] = counts["total"] - counts["masked_predictor"]
    return counts


def main() -> int:
    """Build the ladder param table for EN + ZH vocabs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str,
                        default=str(OUT_DIR / "wsd_param_table.json"))
    args = parser.parse_args()

    vocab_en = common.read_json(DATA_DIR / "vocab" / "vocab.json")
    cmu = load_cmudict(ensure_cmudict(DATA_DIR / "cmu"))
    ph_en, ch_en = build_exp_vocab(vocab_en, make_en_g2p(cmu))
    vocab_zh = common.read_json(DATA_DIR / "vocab" / "vocab_zh_nm.json")
    ph_zh, ch_zh = build_zh_vocab(vocab_zh)
    log(f"EN vocab: phonemes={len(ph_en)} chars={len(ch_en)}; "
        f"ZH vocab: phonemes={len(ph_zh)} chars={len(ch_zh)}")

    table = {"ladder": LADDER, "pin": PIN, "levels": []}
    for spec in LADDER:
        row = {"level": spec["level"], **spec, **PIN}
        for lang, (ph, ch) in (("en", (ph_en, ch_en)), ("zh", (ph_zh, ch_zh))):
            cfg = dict(EXP_CONFIG)
            # production recipe clauses (set in code by the training scripts,
            # not present in EXP_CONFIG itself)
            cfg["training"]["disc_head"] = True
            cfg["training"]["lam_disc"] = 1.0
            cfg["training"]["include_negatives"] = True
            cfg["model"] = {**PIN, "d_model": spec["d_model"],
                            "n_layers": spec["n_layers"], "n_heads": spec["n_heads"]}
            vcfg = VerifierConfig.from_dict(cfg)
            vcfg.n_phonemes = len(ph)
            vcfg.n_chars = len(ch)
            model = VerifierModel(vcfg)
            row[f"params_{lang}"] = count_params(model)
        table["levels"].append(row)
        z = row["params_zh"]
        log(f"{spec['level']}: ZH total={z['total']/1e6:.2f}M "
            f"(enc={z['encoder']/1e6:.2f}M pred={z['predictor']/1e6:.2f}M "
            f"maskpred={z['masked_predictor']/1e6:.2f}M other={z['other_disc_ced']/1e6:.2f}M) "
            f"active={z['active_total']/1e6:.2f}M")

    common.write_json(args.output, table)
    log(f"table -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())