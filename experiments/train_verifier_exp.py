"""Verifier v0 training + Gate 2 evaluation (proposal §12.3, RQ1).

Trains the JEPA-Bias verifier (S-JEPA-style soft-grounded encoder +
conditional predictor + text tower, Mode A/B residuals, GMM anchor) on the
insertion train set, then measures the Gate-2 go/no-go criteria:

- three-class discrimination (present / absent / near-miss decoy) AUC of
  the Mode B score vs the CAR-style heuristic baseline on IDENTICAL windows;
- score separation (mean gap in pooled-σ units, criterion >= 2σ);
- calibration quality (ECE) and target-FPR gate behaviour on held-out halves.

Outputs land in ``outputs/experiments/verifier_v0/`` (checkpoint, history,
gate2_results.json with score arrays for the report).

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/train_verifier_exp.py [--steps N]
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
from common import OUT_DIR, log
from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p

from jepa_bias.data.gmm import DiagonalGMM
from jepa_bias.eval.verifier_eval import ece, fpr_at_tpr, roc_auc, score_separation
from jepa_bias.models.calibrator import (
    CalibratedGate,
    GateConfig,
    IsotonicCalibrator,
    PlattCalibrator,
)
from jepa_bias.models.text_tower import build_vocab
from jepa_bias.training.train_verifier import (
    VerifierConfig,
    VerifierModel,
    set_global_seed,
    train_verifier,
)

VERIFIER_DIR = OUT_DIR / "verifier_v0"

# Scaled-down proposal Appendix D values (single-GPU budget; see PLAN.md).
EXP_CONFIG = {
    "seed": 20261221,
    "encoder": {"d_model": 192, "n_layers": 4, "n_heads": 6, "ffn_mult": 2, "patch_frames": 3},
    "predictor": {"max_win": 512, "n_layers": 4, "d_hotword": 256},
    "text_tower": {"phoneme_dim": 48, "char_dim": 16, "d_out": 256},
    "gmm": {"n_clusters": 64},
    "frontend": {"n_mels": 128},
    "training": {
        "steps": 4000,
        "lr_predictor": 5e-4,
        "lr_tower": 5e-4,
        "lr_encoder": 1e-4,
        "lam_m": 0.5,
        "margin": 0.5,
        "anchor_weight_start": 1.0,
        "anchor_weight_end": 0.1,
        "anchor_decay_frac": 0.3,
        "grad_clip": 1.0,
        "warmup_frac": 0.05,
        "bf16": True,
        "control_windows": 8,
    },
}

ALPHAS = (0.005, 0.01, 0.02)


def build_exp_vocab(vocab: dict, g2p_fn) -> tuple[dict, dict]:
    """Build phoneme/char vocabs covering every word any split may score.

    Args:
        vocab: Experiment vocab dict (core / distractors / nm_variants).
        g2p_fn: CMU-based G2P.

    Returns:
        Tuple (phoneme_vocab, char_vocab).
    """
    words = set(vocab["core"]) | set(vocab["distractors"])
    for variants in vocab.get("nm_variants", {}).values():
        words.update(variants)
    return build_vocab(sorted(words), g2p_fn=g2p_fn)


def fit_gmm(batches: list[dict], n_clusters: int, seed: int, max_frames: int = 20000) -> DiagonalGMM:
    """Fit the anchor GMM on a subsample of training mel frames.

    Args:
        batches: Training batches (mel tensors).
        n_clusters: Component count K.
        seed: RNG seed.
        max_frames: EM subsample cap.

    Returns:
        Fitted DiagonalGMM.
    """
    frames = np.concatenate(
        [b["mel"].numpy().transpose(0, 2, 1).reshape(-1, b["mel"].shape[1]) for b in batches]
    )
    if len(frames) > max_frames:
        idx = np.random.default_rng(seed).choice(len(frames), max_frames, replace=False)
        frames = frames[idx]
    gmm = DiagonalGMM(n_components=n_clusters, seed=seed)
    gmm.fit(frames)
    return gmm


def make_gmm_posterior_fn(gmm: DiagonalGMM):
    """Build the mel -> GMM soft-posterior callable for anchor training.

    Args:
        gmm: Fitted DiagonalGMM.

    Returns:
        Callable (B, M, T) tensor -> (B, T, K) tensor.
    """

    def fn(mel: torch.Tensor) -> torch.Tensor:
        b, m, t = mel.shape
        frames = mel.detach().cpu().numpy().transpose(0, 2, 1).reshape(-1, m)
        post = gmm.soft_posteriors(frames).reshape(b, t, -1)
        return torch.from_numpy(post.astype(np.float32))

    return fn


def car_scores_for_gate(
    gate_waveforms: list[np.ndarray],
    gate_items: list[dict],
    spans: list,
    words: list[str],
    templates: dict[str, np.ndarray],
    frontend,
) -> np.ndarray:
    """Score CAR-style cosine on the SAME windows the verifier scored.

    Args:
        gate_waveforms: Gate-set waveforms.
        gate_items: Gate-set meta (word per item).
        spans: Candidate frame spans from the verifier collation.
        words: Query word per item (aligned).
        templates: Word -> mel template vectors.
        frontend: Log-mel frontend.

    Returns:
        (n_items,) CAR scores.
    """
    import car_baseline

    # Frame-level coverage similarity on sequence templates (centered) -- the
    # mean-pool cosine collapsed to AUC 0.34 (absent scored ABOVE present).
    scores = []
    for wav, item, cand in zip(gate_waveforms, gate_items, spans):
        word = item["word"]
        tmpl = templates.get(word)
        if tmpl is None:
            scores.append(0.0)
            continue
        s, e = cand[0]  # candidate_spans is a per-item list with one span
        win = car_baseline.window_mel_seq(frontend, wav, (s, e))
        scores.append(car_baseline.car_score_coverage(win, tmpl, center=True))
    return np.asarray(scores)


def calibrate_and_report(
    scores: np.ndarray,
    labels: np.ndarray,
    cross_tts: np.ndarray,
    alphas: tuple = ALPHAS,
) -> dict:
    """Fit calibrators on half, report gate behaviour + ECE on the other half.

    Args:
        scores: Mode B scores (all gate items).
        labels: Binary labels (present=1).
        cross_tts: Per-item cross-TTS-holdout flags.
        alphas: Target FPR operating points.

    Returns:
        Dict with calib/eval splits, per-alpha thresholds + achieved FPR/TPR,
        ECE per calibrator, and cross-TTS slice metrics.
    """
    n = len(scores)
    idx = np.arange(n)
    rng = np.random.default_rng(7)
    rng.shuffle(idx)
    half = n // 2
    calib_idx, eval_idx = idx[:half], idx[half:]
    out: dict = {"n_calib": int(half), "n_eval": int(n - half)}

    for name, calib in (("isotonic", IsotonicCalibrator()), ("platt", PlattCalibrator())):
        gate0 = CalibratedGate(calib, GateConfig(target_fpr=0.01, min_val_occurrences=0))
        gate0.fit(scores[calib_idx], labels[calib_idx])
        probs_eval = gate0.predict_proba(scores[eval_idx])
        out[f"ece_{name}"] = round(float(ece(probs_eval, labels[eval_idx])), 4)
        per_alpha = {}
        for a in alphas:
            gate = CalibratedGate(
                type(calib)(), GateConfig(target_fpr=float(a), min_val_occurrences=0)
            )
            gate.fit(scores[calib_idx], labels[calib_idx])
            p_eval = gate.predict_proba(scores[eval_idx])
            neg = labels[eval_idx] == 0
            pos = labels[eval_idx] == 1
            fpr = float(np.mean(p_eval[neg] >= gate.threshold)) if neg.any() else 0.0
            tpr = float(np.mean(p_eval[pos] >= gate.threshold)) if pos.any() else 0.0
            per_alpha[str(a)] = {
                "target_fpr": float(a),
                "threshold": round(float(gate.threshold), 6),
                "achieved_fpr": round(fpr, 4),
                "tpr": round(tpr, 4),
                # Calibration-split truth next to the target (F-2): the
                # max-probability fallback returns normally when no
                # threshold meets the target -- never quote the target as
                # achieved without these.
                "calib_achieved_fpr": round(float(gate.achieved_fpr), 4)
                if gate.achieved_fpr is not None else None,
                "calib_achieved_tpr": round(float(gate.achieved_tpr), 4)
                if gate.achieved_tpr is not None else None,
                "infeasible": bool(gate.infeasible),
            }
        out[f"gate_{name}"] = per_alpha

    # cross-TTS slice separation (verifier-only, no calibration)
    pos_mask = (labels == 1)
    if pos_mask.any() and (~pos_mask).any():
        out["separation_all"] = round(float(score_separation(scores[pos_mask], scores[~pos_mask])), 4)
        ct = cross_tts.astype(bool)
        if ct.any() and (~ct).any():
            out["separation_cross_tts"] = round(
                float(score_separation(scores[pos_mask & ct], scores[(~pos_mask) & ct])), 4
            )
            out["separation_train_voices"] = round(
                float(score_separation(scores[pos_mask & ~ct], scores[(~pos_mask) & ~ct])), 4
            )
    return out


def main() -> int:
    """Train verifier v0 and run the Gate-2 evaluation suite.

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=None, help="Override training steps")
    parser.add_argument("--seed", type=int, default=None, help="Override seed")
    parser.add_argument("--skip-train", action="store_true", help="Load checkpoint, eval only")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--pretrained-encoder", type=str, default=None,
        help="Initialize the encoder from an S-JEPA pretraining checkpoint (Phase 2)",
    )
    parser.add_argument("--lam-m", type=float, default=None, help="Override margin loss weight")
    parser.add_argument("--lam-c", type=float, default=None, help="CED contrastive weight (improvement 1)")
    parser.add_argument("--ced-tau", type=float, default=None, help="CED InfoNCE temperature")
    parser.add_argument(
        "--include-negatives", action="store_true",
        help="Also train on non-inserted (absent-type) items as presence-label-0 "
        "negatives (Phase-1 Mode B data fix; default off)",
    )
    parser.add_argument(
        "--disc-head", action="store_true",
        help="Enable the discriminative presence head (Phase-1 improvement 1b; "
        "requires --include-negatives or batches carrying presence_label)",
    )
    parser.add_argument(
        "--lam-disc", type=float, default=None,
        help="BCE weight for the discriminative head (default 1.0 when --disc-head)",
    )
    parser.add_argument(
        "--residual-mode", type=str, default=None, choices=["mean", "phoneme_max"],
        help="Residual pooling: phoneme-aligned max (Phase-1 improvement 1a)",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Override output dir (default outputs/experiments/verifier_v0)")
    parser.add_argument(
        "--train-set", type=str, default="train",
        help="Insertion train-set name under experiments/data/inserted/ "
             "(default 'train'; experiment B uses 'train_nm' / 'train_nm_abs')",
    )
    common.add_size_args(parser)
    args = parser.parse_args()

    global VERIFIER_DIR
    if args.output_dir:
        VERIFIER_DIR = Path(args.output_dir)

    device, gpu_name = common.get_device()
    log(f"device: {gpu_name}")
    VERIFIER_DIR.mkdir(parents=True, exist_ok=True)

    cfg = dict(EXP_CONFIG)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.steps is not None:
        cfg["training"]["steps"] = args.steps
    if args.lam_m is not None:
        cfg["training"]["lam_m"] = args.lam_m
    if args.lam_c is not None:
        cfg["training"]["lam_c"] = args.lam_c
    if args.ced_tau is not None:
        cfg["training"]["tau"] = args.ced_tau
    if args.include_negatives:
        cfg["training"]["include_negatives"] = True
    if args.disc_head:
        cfg["training"]["disc_head"] = True
    if args.lam_disc is not None:
        cfg["training"]["lam_disc"] = args.lam_disc
    elif args.disc_head:
        cfg["training"]["lam_disc"] = 1.0  # head needs a weight to train at all
    if args.residual_mode is not None:
        cfg["training"]["residual_mode"] = args.residual_mode
    common.apply_size_args(cfg, args)
    common.set_seed(int(cfg["seed"]))

    vocab = common.read_json(common.DATA_DIR / "vocab" / "vocab.json")
    cmu = load_cmudict(ensure_cmudict(common.DATA_DIR / "cmu"))
    g2p = make_en_g2p(cmu)
    phoneme_vocab, char_vocab = build_exp_vocab(vocab, g2p)
    log(f"vocab: phonemes={len(phoneme_vocab)} chars={len(char_vocab)}")

    frontend = scoring.make_frontend()
    train_waves, train_items = scoring.load_set(args.train_set)
    gate_waves, gate_items = scoring.load_set("gate")
    log(f"train set={args.train_set} items={len(train_items)} gate items={len(gate_items)}")

    vcfg = VerifierConfig.from_dict(cfg)
    vcfg.n_phonemes = len(phoneme_vocab)
    vcfg.n_chars = len(char_vocab)
    model = VerifierModel(vcfg)
    if args.pretrained_encoder:
        pt = torch.load(args.pretrained_encoder, map_location="cpu", weights_only=False)
        model.encoder.load_state_dict(pt["encoder"])
        log(f"loaded pretrained encoder (step {pt.get('step')}) from {args.pretrained_encoder}")
    n_params = sum(p.numel() for p in model.parameters())
    log(f"model params: {n_params/1e6:.2f}M")

    checkpoint = VERIFIER_DIR / "checkpoint.pt"
    entropy = None
    if args.skip_train and checkpoint.exists():
        from jepa_bias.training.train_verifier import load_checkpoint

        model = load_checkpoint(checkpoint, vcfg, device=device)
        hist = {"history": {}, "val_history": []}
    else:
        batches = scoring.build_training_batches(
            train_waves, train_items, frontend, phoneme_vocab, char_vocab, g2p,
            control_windows=vcfg.control_windows, batch_size=args.batch_size,
            nm_fallback=vocab["distractors"], seed=int(cfg["seed"]),
            include_negatives=bool(cfg["training"].get("include_negatives", False)),
        )
        log(f"training batches: {len(batches)}")
        gmm = fit_gmm(batches, int(cfg["gmm"]["n_clusters"]), int(cfg["seed"]))
        entropy = gmm.cluster_utilization_entropy(
            np.concatenate(
                [b["mel"].numpy().transpose(0, 2, 1).reshape(-1, b["mel"].shape[1]) for b in batches]
            )[:4000]
        )
        log(f"gmm fitted; utilization entropy={entropy:.4f}")
        # Precompute GMM anchor posteriors per batch (they depend only on the
        # fixed clean mel) -- the per-step numpy posterior was the CPU
        # bottleneck idling the GPU (same fix as pretrain_encoder.py).
        gmm_fn_pre = make_gmm_posterior_fn(gmm)
        for b in batches:
            b["gmm_posteriors"] = gmm_fn_pre(b["mel"])

        # quick val eval for the training curve — BALANCED subset: the gate
        # set is class-ordered (present first), so a contiguous slice would
        # be all-positive and roc_auc would raise.
        per_class_n = 100
        eval_idx = []
        for cls in ("present", "absent", "nearmiss"):
            idx = [i for i, it in enumerate(gate_items) if it["class"] == cls][:per_class_n]
            eval_idx.extend(idx)
        eval_waves = [gate_waves[i] for i in eval_idx]
        eval_items = [gate_items[i] for i in eval_idx]

        def eval_fn(_model):
            v = scoring.score_gate_set(
                _model, eval_waves, eval_items, frontend, phoneme_vocab, char_vocab,
                g2p, control_windows=vcfg.control_windows, batch_size=16, seed=5,
            )
            pos = v["s"][v["labels"] == 1]
            neg = v["s"][v["labels"] == 0]
            return {
                "val_auc": float(roc_auc(v["s"], v["labels"])),
                "val_sep": float(score_separation(pos, neg)) if len(pos) and len(neg) else 0.0,
                # WS-D D1.3: early-stop / convergence monitor on the gate
                # operating metric (balanced subset, target FPR 5%).
                "val_fpr_at_95tpr": float(fpr_at_tpr(v["s"], v["labels"], 0.95)),
            }

        with common.Timer() as t:
            hist = train_verifier(
                model, batches, vcfg, device=device,
                gmm_posteriors_fn=make_gmm_posterior_fn(gmm),
                eval_fn=eval_fn, eval_every=500,
                checkpoint_path=checkpoint,
            )
        log(f"training done in {t.elapsed/60:.1f} min")
        vram_mb = (round(torch.cuda.max_memory_allocated() / 2**20, 1)
                   if torch.cuda.is_available() else None)
        best_val = max(hist["val_history"], key=lambda r: r.get("val_auc", 0.0),
                      default=None)
        common.write_json(VERIFIER_DIR / "history.json", {
            "history": hist["history"],
            "val_history": hist["val_history"],
            "config": cfg,
            "n_params": n_params,
            "train_seconds": round(t.elapsed, 1),
            "peak_vram_mb": vram_mb,
            "steps_to_best_val_auc": best_val["step"] if best_val else None,
            "gpu": gpu_name,
        })

    model.eval()

    # ---- Gate 2: full gate-set scoring (verifier) --------------------------
    with common.Timer() as t:
        v = scoring.score_gate_set(
            model, gate_waves, gate_items, frontend, phoneme_vocab, char_vocab,
            g2p, control_windows=vcfg.control_windows, batch_size=16, seed=11,
        )
    log(f"gate scoring done in {t.elapsed:.1f}s")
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
    log(f"verifier gate: AUC={auc_v:.4f} sep={sep_v:.3f} per-class={per_class}")

    # ---- Mode B diagnostics: present-vs-rest AND present-vs-nearmiss AUC ----
    # The near-miss cut is the Mode B acceptance metric (docs/MODEB_
    # DIAGNOSIS_AND_IMPROVEMENTS.md D2/D3): nearmiss items are labelled 0,
    # present items 1; absent items are excluded from this subset.
    class_arr = np.asarray(v["class_ids"])
    nm_mask = np.isin(class_arr, ["present", "nearmiss"])
    nm_labels = (class_arr[nm_mask] == "present").astype(int)
    modeb = {
        "present_vs_rest_s": round(auc_v, 4),
        "present_vs_nearmiss_s": round(float(roc_auc(v["s"][nm_mask], nm_labels)), 4),
    }
    for key in ("disc_logit", "s_contrast"):
        arr = v.get(key)
        if arr is not None:
            modeb[f"present_vs_rest_{key}"] = round(float(roc_auc(arr, labels)), 4)
            modeb[f"present_vs_nearmiss_{key}"] = round(
                float(roc_auc(arr[nm_mask], nm_labels)), 4
            )
    log(f"modeb AUCs: {modeb}")

    # ---- Gate 2: CAR baseline on identical windows -------------------------
    import car_baseline

    gate_words = sorted({it["word"] for it in gate_items})
    templates = car_baseline.build_templates_seq(
        gate_words + sorted(set(vocab["nm_map"].get(w, "") for w in gate_words)),
        voices=["piper:en_US-lessac-high", "piper:en_US-ryan-medium", "piper:en_US-amy-medium", "piper:en_US-danny-low"],
        frontend=frontend,
        cache_path=common.DATA_DIR / "car_templates_gate_seq.npz",
    )
    car_scores = car_scores_for_gate(gate_waves, gate_items, v["cand_spans"], gate_words, templates, frontend)
    auc_c = float(roc_auc(car_scores, labels))
    sep_c = float(score_separation(car_scores[labels == 1], car_scores[labels == 0]))
    log(f"CAR gate: AUC={auc_c:.4f} sep={sep_c:.3f}")

    # ---- Gate 2 verdict -----------------------------------------------------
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
    verdict["fallback_if_fail"] = "proposal §8 R1: residual demoted to auxiliary gating signal"
    log(f"gate2 verdict: go={verdict['go']} (auc_pass={verdict['auc_pass']}, sep_pass={verdict['sep_pass']})")

    # ---- calibration + operating points + cross-TTS -------------------------
    cross_tts = np.asarray([bool(it.get("cross_tts")) for it in gate_items])
    calib_report = calibrate_and_report(v["s"], labels, cross_tts)
    log(f"calibration: ECE isotonic={calib_report['ece_isotonic']} platt={calib_report['ece_platt']}")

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
            "train_set": args.train_set,
            "n_train_items": len(train_items), "n_gate_items": len(gate_items),
            "gmm_entropy": round(float(entropy), 4) if entropy is not None else None,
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
    common.write_json(VERIFIER_DIR / "gate2_results.json", results)
    npz_extra = {
        "disc_logit": v["disc_logit"], "disc_prob": v["disc_prob"],
        "s_contrast": v["s_contrast"],
    }
    np.savez_compressed(
        VERIFIER_DIR / "gate2_scores.npz",
        s=v["s"], r_a=v["r_a_raw"], labels=labels, car=car_scores,
        class_ids=np.asarray(v["class_ids"]), cross_tts=cross_tts,
        **{k: arr for k, arr in npz_extra.items() if arr is not None},
    )
    log(f"results -> {VERIFIER_DIR / 'gate2_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())