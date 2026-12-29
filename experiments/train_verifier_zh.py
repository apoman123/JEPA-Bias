"""WS3 S3.3 -- zh (AISHELL-1) verifier training, config-matched to EN.

Mirrors the ``train_verifier_exp.py`` training path (the ``verifier_p1_improved`
reference recipe) with Simplified-Chinese assets swapped in:

- vocab   ``experiments/data/vocab/vocab_zh_nm.json`` (core 1500 +
          distractors 1000 + homophone nm variants);
- g2p     ``zh_lang.zh_g2p`` (pypinyin TONE3 syllables as the "phoneme"
          stream -- masking.estimate_window_frames documents Mandarin
          syllable-count usage, §12.3);
- windows ``ZH_MS_PER_SYLLABLE`` (230-320 ms/syllable, calibrated on the
          rendered TTS pool: median 265 ms/char, p10-p90 228-314) for both
          ``build_training_batches`` and ``score_gate_set``;
- sets    ``experiments/data/inserted_zh/{train,gate}`` (built by
          ``build_experiment_data_zh.py`` under the EN insertion protocol);
- config  identical to ``verifier_p1_improved``: seed 20261221, 4000 steps,
          disc-head, include-negatives, lam_disc 1.0, lam_m 0.5, batch 8,
          random-init encoder (the p1 reference was random-init; the ws4
          ladder varies only the encoder checkpoint).

Outputs ``outputs/experiments/verifier_zh_p1/{checkpoint.pt,history.json,
gate2_results.json}``. The harness (``run_v2_zh.py``) reads the checkpoint +
history exactly like the EN side.

Usage (server, GPU1 only):
    CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/train_verifier_zh.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import scoring
import zh_lang
from common import DATA_DIR, OUT_DIR, log
from zh_lang import ZH_MS_PER_SYLLABLE

from jepa_bias.eval.verifier_eval import fpr_at_tpr, roc_auc, score_separation
from jepa_bias.models.text_tower import build_vocab
from jepa_bias.training.train_verifier import (
    VerifierConfig,
    VerifierModel,
    train_verifier,
)
from train_verifier_exp import (
    EXP_CONFIG,
    calibrate_and_report,
    car_scores_for_gate,
    fit_gmm,
    make_gmm_posterior_fn,
)

VERIFIER_ZH_DIR = OUT_DIR / "verifier_zh_p1"
VOCAB_ZH_NM = DATA_DIR / "vocab" / "vocab_zh_nm.json"
INSERTED_ZH = DATA_DIR / "inserted_zh"
TTS_CACHE_ZH = DATA_DIR / "tts_cache_zh"
PIPER_MODELS = DATA_DIR / "piper_models"
CAR_TEMPLATES_ZH_GATE = DATA_DIR / "car_templates_zh_gate_seq.npz"

# Same voice mix as the insertion builder (4 train voices; the holdout voice
# never appears in templates).
VOICES_TRAIN_ZH = [
    "piper:zh_CN-huayan-medium",
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-YunxiNeural",
    "zh-CN-YunyangNeural",
]


def build_zh_vocab(vocab: dict) -> tuple[dict, dict]:
    """Phoneme/char vocabs covering every word any zh split may score.

    Args:
        vocab: vocab_zh_nm dict (core / distractors / nm_variants).

    Returns:
        Tuple (phoneme_vocab, char_vocab) built with the pinyin g2p.
    """
    words = set(vocab["core"]) | set(vocab["distractors"])
    for variants in vocab.get("nm_variants", {}).values():
        words.update(variants)
    return build_vocab(sorted(words), g2p_fn=zh_lang.zh_g2p)


def main() -> int:
    """Train the zh verifier and run the (verifier-side) Gate-2 suite."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument(
        "--pretrained-encoder", type=str, default=None,
        help="Initialize the encoder from an S-JEPA pretraining checkpoint "
             "(WS-D init axis at S; EN mirror of train_verifier_exp.py)",
    )
    common.add_size_args(parser)
    args = parser.parse_args()

    out_dir = Path(args.output_dir) if args.output_dir else VERIFIER_ZH_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    device, gpu_name = common.get_device()
    log(f"device: {gpu_name}")

    cfg = dict(EXP_CONFIG)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.steps is not None:
        cfg["training"]["steps"] = args.steps
    # p1_improved recipe (hard clause: config-matched, zh data only)
    cfg["training"]["disc_head"] = True
    cfg["training"]["include_negatives"] = True
    cfg["training"]["lam_disc"] = 1.0
    cfg["lang"] = "zh"
    common.apply_size_args(cfg, args)
    common.set_seed(int(cfg["seed"]))

    vocab = common.read_json(VOCAB_ZH_NM)
    phoneme_vocab, char_vocab = build_zh_vocab(vocab)
    log(f"zh vocab: phonemes={len(phoneme_vocab)} chars={len(char_vocab)}")

    frontend = scoring.make_frontend()
    train_waves, train_items = scoring.load_set("train", root=INSERTED_ZH)
    gate_waves, gate_items = scoring.load_set("gate", root=INSERTED_ZH)
    log(f"zh sets: train={len(train_items)} gate={len(gate_items)}")

    vcfg = VerifierConfig.from_dict(cfg)
    vcfg.n_phonemes = len(phoneme_vocab)
    vcfg.n_chars = len(char_vocab)
    model = VerifierModel(vcfg)  # random-init encoder (p1-matched)
    if args.pretrained_encoder:
        pt = torch.load(args.pretrained_encoder, map_location="cpu", weights_only=False)
        model.encoder.load_state_dict(pt["encoder"])
        log(f"loaded pretrained encoder (step {pt.get('step')}) from {args.pretrained_encoder}")
    n_params = sum(p.numel() for p in model.parameters())
    log(f"model params: {n_params/1e6:.2f}M")

    checkpoint = out_dir / "checkpoint.pt"
    entropy = None
    if args.skip_train and checkpoint.exists():
        from jepa_bias.training.train_verifier import load_checkpoint

        model = load_checkpoint(checkpoint, vcfg, device=device)
        hist = {"history": {}, "val_history": []}
    else:
        batches = scoring.build_training_batches(
            train_waves, train_items, frontend, phoneme_vocab, char_vocab,
            zh_lang.zh_g2p,
            control_windows=vcfg.control_windows, batch_size=args.batch_size,
            nm_fallback=vocab["distractors"], seed=int(cfg["seed"]),
            include_negatives=bool(cfg["training"].get("include_negatives", False)),
            ms_per_phoneme=ZH_MS_PER_SYLLABLE,
        )
        log(f"training batches: {len(batches)}")
        gmm = fit_gmm(batches, int(cfg["gmm"]["n_clusters"]), int(cfg["seed"]))
        entropy = gmm.cluster_utilization_entropy(
            np.concatenate(
                [b["mel"].numpy().transpose(0, 2, 1).reshape(-1, b["mel"].shape[1])
                 for b in batches]
            )[:4000]
        )
        log(f"gmm fitted; utilization entropy={entropy:.4f}")
        gmm_fn_pre = make_gmm_posterior_fn(gmm)
        for b in batches:
            b["gmm_posteriors"] = gmm_fn_pre(b["mel"])

        # balanced val subset for the training curve (EN mirror)
        per_class_n = 100
        eval_idx = []
        for cls in ("present", "absent", "nearmiss"):
            idx = [i for i, it in enumerate(gate_items) if it["class"] == cls]
            eval_idx.extend(idx[:per_class_n])
        eval_waves = [gate_waves[i] for i in eval_idx]
        eval_items = [gate_items[i] for i in eval_idx]

        def eval_fn(_model):
            v = scoring.score_gate_set(
                _model, eval_waves, eval_items, frontend, phoneme_vocab,
                char_vocab, zh_lang.zh_g2p,
                control_windows=vcfg.control_windows, batch_size=16, seed=5,
                ms_per_phoneme=ZH_MS_PER_SYLLABLE,
            )
            pos = v["s"][v["labels"] == 1]
            neg = v["s"][v["labels"] == 0]
            return {
                "val_auc": float(roc_auc(v["s"], v["labels"])),
                "val_sep": float(score_separation(pos, neg))
                if len(pos) and len(neg) else 0.0,
                # WS-D D1.3: early-stop / convergence monitor (EN mirror).
                "val_fpr_at_95tpr": float(fpr_at_tpr(v["s"], v["labels"], 0.95)),
            }

        with common.Timer() as t:
            hist = train_verifier(
                model, batches, vcfg, device=device,
                gmm_posteriors_fn=make_gmm_posterior_fn(gmm),
                eval_fn=eval_fn, eval_every=500,
                checkpoint_path=checkpoint,
            )
        log(f"zh training done in {t.elapsed/60:.1f} min")
        vram_mb = (round(torch.cuda.max_memory_allocated() / 2**20, 1)
                   if torch.cuda.is_available() else None)
        best_val = max(hist["val_history"], key=lambda r: r.get("val_auc", 0.0),
                      default=None)
        common.write_json(out_dir / "history.json", {
            "history": hist["history"],
            "val_history": hist["val_history"],
            "config": cfg,
            "n_params": n_params,
            "train_seconds": round(t.elapsed, 1),
            "peak_vram_mb": vram_mb,
            "steps_to_best_val_auc": best_val["step"] if best_val else None,
            "gpu": gpu_name,
            "lang": "zh",
            "vocab": str(VOCAB_ZH_NM),
            "train_set": "inserted_zh/train",
        })

    model.eval()

    # ---- Gate-2 (verifier side): full gate-set scoring ----------------------
    with common.Timer() as t:
        v = scoring.score_gate_set(
            model, gate_waves, gate_items, frontend, phoneme_vocab, char_vocab,
            zh_lang.zh_g2p, control_windows=vcfg.control_windows,
            batch_size=64, seed=11, ms_per_phoneme=ZH_MS_PER_SYLLABLE,
        )
    log(f"zh gate scoring done in {t.elapsed:.1f}s")
    labels = v["labels"]
    pos = v["s"][labels == 1]
    neg = v["s"][labels == 0]
    auc_v = float(roc_auc(v["s"], labels))
    sep_v = float(score_separation(pos, neg))
    per_class = {}
    for cls in ("present", "absent", "nearmiss"):
        m = np.asarray([c == cls for c in v["class_ids"]])
        per_class[cls] = {
            "mean_s": round(float(v["s"][m].mean()), 4),
            "std_s": round(float(v["s"][m].std()), 4),
            "mean_r_a": round(float(v["r_a_raw"][m].mean()), 4),
            "n": int(m.sum()),
        }
    log(f"zh verifier gate: AUC={auc_v:.4f} sep={sep_v:.3f} per-class={per_class}")

    # Mode B diagnostics: present-vs-rest AND present-vs-nearmiss (EN mirror)
    class_arr = np.asarray(v["class_ids"])
    nm_mask = np.isin(class_arr, ["present", "nearmiss"])
    nm_labels = (class_arr[nm_mask] == "present").astype(int)
    modeb = {
        "present_vs_rest_s": round(auc_v, 4),
        "present_vs_nearmiss_s": round(
            float(roc_auc(v["s"][nm_mask], nm_labels)), 4),
    }
    for key in ("disc_logit", "s_contrast"):
        arr = v.get(key)
        if arr is not None:
            modeb[f"present_vs_rest_{key}"] = round(float(roc_auc(arr, labels)), 4)
            modeb[f"present_vs_nearmiss_{key}"] = round(
                float(roc_auc(arr[nm_mask], nm_labels)), 4)
    log(f"zh modeb AUCs: {modeb}")

    # ---- Gate-2 CAR baseline on identical windows (zh templates) -------------
    import car_baseline

    gate_words = sorted({it["word"] for it in gate_items})
    nm_words = sorted({vocab["nm_map"].get(w, "") for w in gate_words} - {""})
    templates = car_baseline.build_templates_seq(
        gate_words + nm_words,
        voices=VOICES_TRAIN_ZH,
        frontend=frontend,
        cache_path=CAR_TEMPLATES_ZH_GATE,
        cache_root=TTS_CACHE_ZH,
        models_dir=PIPER_MODELS,
    )
    car_scores = car_scores_for_gate(
        gate_waves, gate_items, v["cand_spans"], gate_words, templates, frontend)
    auc_c = float(roc_auc(car_scores, labels))
    sep_c = float(score_separation(car_scores[labels == 1], car_scores[labels == 0]))
    log(f"zh CAR gate: AUC={auc_c:.4f} sep={sep_c:.3f}")

    verdict = {
        "criterion_auc": "verifier AUC >= CAR AUC + 0.03",
        "criterion_sep": "Mode B separation >= 2 sigma",
        "auc_verifier": round(auc_v, 4),
        "auc_car": round(auc_c, 4),
        "auc_margin": round(auc_v - auc_c, 4),
        "auc_pass": bool(auc_v >= auc_c + 0.03),
        "separation_verifier": round(sep_v, 4),
        "separation_car": round(sep_c, 4),
        "sep_pass": bool(sep_v >= 2.0),
    }
    verdict["go"] = bool(verdict["auc_pass"] or verdict["sep_pass"])
    log(f"zh gate2 verdict: go={verdict['go']} "
        f"(auc_pass={verdict['auc_pass']}, sep_pass={verdict['sep_pass']})")

    cross_tts = np.asarray([bool(it.get("cross_tts")) for it in gate_items])
    calib_report = calibrate_and_report(v["s"], labels, cross_tts)
    log(f"zh calibration: ECE isotonic={calib_report['ece_isotonic']} "
        f"platt={calib_report['ece_platt']}")

    results = {
        "meta": {
            "seed": int(cfg["seed"]), "config": cfg, "gpu": gpu_name,
            "n_params_M": round(n_params / 1e6, 2),
            "size": {"d_model": vcfg.d_model, "n_layers": vcfg.n_layers,
                     "n_heads": vcfg.n_heads,
                     "pred_n_layers": vcfg.pred_n_layers or vcfg.n_layers,
                     "mask_pred_n_layers": vcfg.mask_pred_n_layers or vcfg.n_layers,
                     "patch_frames": vcfg.patch_frames, "ffn_mult": vcfg.ffn_mult},
            "peak_vram_mb": (round(torch.cuda.max_memory_allocated() / 2**20, 1)
                             if torch.cuda.is_available() else None),
            "lang": "zh", "vocab": str(VOCAB_ZH_NM),
            "train_set": "inserted_zh/train",
            "n_train_items": len(train_items), "n_gate_items": len(gate_items),
            "gmm_entropy": round(float(entropy), 4) if entropy is not None else None,
            "ms_per_syllable": list(ZH_MS_PER_SYLLABLE),
        },
        "per_class": per_class,
        "modeb": modeb,
        "verifier": {
            "auc": round(auc_v, 4),
            "fpr_at_95tpr": round(float(fpr_at_tpr(v["s"], labels, 0.95)), 4),
            "separation": round(sep_v, 4),
        },
        "car_baseline": {"auc": round(auc_c, 4), "separation": round(sep_c, 4)},
        "verdict": verdict,
        "calibration": calib_report,
    }
    common.write_json(out_dir / "gate2_results.json", results)
    np.savez_compressed(
        out_dir / "gate2_scores.npz",
        s=v["s"], r_a=v["r_a_raw"], labels=labels, car=car_scores,
        class_ids=np.asarray(v["class_ids"]), cross_tts=cross_tts,
        **{k: v[k] for k in ("disc_logit", "disc_prob", "s_contrast")
           if v.get(k) is not None},
    )
    # NOTE: no `del torch` here -- a `del` on a module-level name inside this
    # function makes it local and raises UnboundLocalError after all outputs
    # are written (cost us one chain restart on 2026-12-23).
    log(f"results -> {out_dir / 'gate2_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())