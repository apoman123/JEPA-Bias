"""Real ablation runs through the repo matrix runner (proposal §6.5, scaled).

Covers the retraining specs with >= 3 seeds each:

- A1_objective   JEPA soft grounding / hard-cluster (GMM-argmax CE) /
                 contrastive (e_h <-> window margin, random-projection
                 dimension match)   <- RQ3 core
- A2_mode        Mode B (default) / Mode A (-z(r_a) presence score)
- A3_anchor      schedule on / off / constant 1.0
- A7_windows     control windows K in {2, 4, 8}

A5 (calibrator) and A14 (alpha operating point) are eval-side only and are
measured inside train_verifier_exp / run_e2e instead (no retraining).
S1-S4 stress specs have no data consumer in this repo yet (roadmap debt)
and are out of scope for this round — recorded honestly in the report.

Deviation from full RQ3: the encoder is NOT pre-trained separately per
objective (that is the M2-scale job); the objective variants act as the
auxiliary grounding signal in the joint verifier+encoder training. This
tests the same soft-vs-hard-vs-contrastive question inside joint training.

Runs are parallelized across GPU processes with ``--group {0,1,2}``
(small models share the 96 GB GPU comfortably); each group writes its own
ledger JSON, and per-item eval scores are saved for paired analysis.

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/run_ablations_real.py --group all
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import scoring
from common import OUT_DIR, log
from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p

from prever_bias.ablations.matrix import AblationLevel, AblationMatrix, AblationSpec, merge_overrides
from prever_bias.ablations.runner import run_matrix
from prever_bias.eval.verifier_eval import fpr_at_tpr, roc_auc, score_separation
from prever_bias.models.text_tower import build_vocab
from prever_bias.training.losses import anchor_weight_schedule, window_residual
from prever_bias.training.masking import residual_normalize
from prever_bias.training.train_verifier import (
    VerifierConfig,
    VerifierModel,
    set_global_seed,
)

ABL_DIR = OUT_DIR / "ablations_real"

BASE_CFG = {
    "seed": 20261221,
    "encoder": {"d_model": 192, "n_layers": 4, "n_heads": 6, "ffn_mult": 2, "patch_frames": 3},
    "predictor": {"max_win": 512, "n_layers": 4, "d_hotword": 256},
    "text_tower": {"phoneme_dim": 48, "char_dim": 16, "d_out": 256},
    "gmm": {"n_clusters": 64},
    "frontend": {"n_mels": 128},
    "training": {
        "steps": 2000,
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

EVAL_SUBSET = 600  # gate items (200/class), identical across runs (paired)
TRAIN_BATCH_FRAC = 0.5  # half of the train batches per ablation run

SPECS = (
    AblationSpec(
        name="A1_objective",
        family="core",
        description="Training objective: JEPA soft grounding vs hard-cluster vs contrastive (RQ3)",
        levels=(
            AblationLevel(id="soft", overrides={"ablation.objective": "soft"}),
            AblationLevel(id="hard", overrides={"ablation.objective": "hard"}),
            AblationLevel(id="contrastive", overrides={"ablation.objective": "contrastive"}),
        ),
        seeds=(0, 1, 2),
    ),
    AblationSpec(
        name="A2_mode",
        family="core",
        description="Scoring mode: Mode B counterfactual vs Mode A presence-only",
        levels=(
            AblationLevel(id="mode_b", overrides={"ablation.mode": "B"}),
            AblationLevel(id="mode_a", overrides={"ablation.mode": "A"}),
        ),
        seeds=(0, 1, 2),
    ),
    AblationSpec(
        name="A3_anchor",
        family="core",
        description="GMM anchor weight schedule: decay / off / constant 1.0",
        levels=(
            AblationLevel(id="schedule", overrides={"ablation.anchor": "schedule"}),
            AblationLevel(id="off", overrides={"ablation.anchor": "off"}),
            AblationLevel(id="const", overrides={"ablation.anchor": "const"}),
        ),
        seeds=(0, 1, 2),
    ),
    AblationSpec(
        name="A7_windows",
        family="robustness",
        description="Control-window count K for residual normalization",
        levels=(
            AblationLevel(id="k2", overrides={"training.control_windows": 2}),
            AblationLevel(id="k4", overrides={"training.control_windows": 4}),
            AblationLevel(id="k8", overrides={"training.control_windows": 8}),
        ),
        seeds=(0, 1, 2),
    ),
)


def build_matrix(groups: int, group: int):
    """Filter SPECS into parallel groups.

    Args:
        groups: Total number of groups.
        group: This process's group index.

    Returns:
        AblationMatrix for this group (None when the group has no specs).
    """
    specs = tuple(s for i, s in enumerate(SPECS) if i % groups == group)
    if not specs:
        return None
    return AblationMatrix(
        source=f"<run_ablations_real:group {group}/{groups}>",
        defaults={"seeds": [0, 1, 2]},
        specs=specs,
    )


def custom_train_step(
    model: VerifierModel,
    batch: dict,
    device: str,
    config: VerifierConfig,
    lam_k: float,
    objective: str,
    mode: str,
    gmm_posteriors: torch.Tensor | None,
    contrast_R: torch.Tensor | None,
) -> tuple[torch.Tensor, dict]:
    """One training step with pluggable objective/mode variants.

    Args:
        model: Verifier model.
        batch: Training batch (repo format).
        device: Torch device.
        config: Verifier config (lam_m, margin).
        lam_k: Anchor weight for this step (schedule applied by caller).
        objective: ``soft`` (GMM KL) / ``hard`` (argmax CE) / ``contrastive``.
        mode: ``B`` (counterfactual score) / ``A`` (presence-only score).
        gmm_posteriors: (B, T, K) frozen GMM soft posteriors (soft/hard).
        contrast_R: Fixed random projection (d_model -> d_out) for the
            contrastive variant.

    Returns:
        Tuple (total loss tensor, parts dict of floats).
    """
    mel = batch["mel"].to(device)
    outputs = model(
        mel,
        batch["candidate_spans"],
        batch["control_spans"],
        batch["phoneme_ids"].to(device),
        batch["char_ids"].to(device),
        batch["nm_phoneme_ids"].to(device),
        batch["nm_char_ids"].to(device),
    )
    r_a, r_ctrl = outputs["r_a_raw"], outputs["r_controls"]
    z_a = residual_normalize(r_a, r_ctrl)
    if mode == "A":
        score = -z_a
    else:
        z_nm = residual_normalize(outputs["r_nm_raw"], r_ctrl)
        score = z_nm - z_a
    loss_margin = torch.relu(config.margin - score).mean()
    loss_pred = torch.nn.functional.mse_loss(outputs["pred_pos"], outputs["target"])

    loss_anchor = torch.zeros((), device=device)
    if objective == "soft" and gmm_posteriors is not None:
        post = gmm_posteriors.to(device)
        logp = torch.log_softmax(outputs["anchor_logits"], dim=-1)
        loss_anchor = -(post * logp).sum(dim=-1).mean()
    elif objective == "hard" and gmm_posteriors is not None:
        post = gmm_posteriors.to(device)
        hard = post.argmax(dim=-1)
        loss_anchor = torch.nn.functional.cross_entropy(
            outputs["anchor_logits"].transpose(1, 2), hard
        )
    elif objective == "contrastive":
        e_h = model.tower(batch["phoneme_ids"].to(device), batch["char_ids"].to(device))
        e_nm = model.tower(batch["nm_phoneme_ids"].to(device), batch["nm_char_ids"].to(device))
        pool_pos = outputs["target"].mean(dim=1)  # (B, d_model)
        pool_proj = pool_pos @ contrast_R  # (B, d_out) fixed random projection
        e_h_n = torch.nn.functional.normalize(e_h, dim=-1)
        e_nm_n = torch.nn.functional.normalize(e_nm, dim=-1)
        pool_n = torch.nn.functional.normalize(pool_proj, dim=-1)
        sim_pos = (e_h_n * pool_n).sum(dim=-1)
        sim_nm = (e_nm_n * pool_n).sum(dim=-1)
        loss_anchor = torch.relu(0.2 - (sim_pos - sim_nm)).mean()

    lam_k_eff = lam_k if objective != "contrastive" else 1.0
    total = loss_pred + config.lam_m * loss_margin + lam_k_eff * loss_anchor
    parts = {
        "total": float(total.item()),
        "l_pred": float(loss_pred.item()),
        "l_margin": float(loss_margin.item()),
        "l_anchor": float(loss_anchor.item()) if objective != "contrastive" else float(loss_anchor.item()),
    }
    return total, parts


def make_pipeline_fn(ctx: dict):
    """Build the run_matrix pipeline function over shared experiment data.

    Args:
        ctx: Shared context dict (batches, gate eval data, vocabs, gmm,
            device, config base).

    Returns:
        pipeline_fn(run) -> {"metrics": ..., "paired_diffs": None}.
    """

    def pipeline_fn(run: dict) -> dict:
        overrides = run.get("overrides", {})
        objective = overrides.get("ablation.objective", "soft")
        mode = overrides.get("ablation.mode", "B")
        anchor = overrides.get("ablation.anchor", "schedule")
        run_cfg = merge_overrides(BASE_CFG, {k: v for k, v in overrides.items()
                                             if not k.startswith("ablation.")})
        vcfg = VerifierConfig.from_dict(run_cfg)
        vcfg.n_phonemes = ctx["n_phonemes"]
        vcfg.n_chars = ctx["n_chars"]
        set_global_seed(int(run["seed"]) * 977 + 13)
        model = VerifierModel(vcfg)
        device = ctx["device"]
        model.to(device)

        # A7: the control-window count also shapes the TRAINING batches (the
        # normalization inside score() consumes the batch's control spans) —
        # rebuild (and cache) when the level overrides K.
        k_override = overrides.get("training.control_windows")
        if k_override is not None and int(k_override) != 8:
            cache = ctx.setdefault("batch_cache", {})
            key = int(k_override)
            if key not in cache:
                cache[key] = scoring.build_training_batches(
                    ctx["train_waves"], ctx["train_items"], ctx["frontend"],
                    ctx["phoneme_vocab"], ctx["char_vocab"], ctx["g2p"],
                    control_windows=key, batch_size=8,
                    nm_fallback=ctx["nm_fallback"], seed=20261221,
                )[: len(ctx["batches"])]
            batches = cache[key]
        else:
            batches = ctx["batches"]
        optimizer = torch.optim.AdamW(
            [
                {"params": list(model.predictor.parameters()), "lr": vcfg.lr_predictor},
                {"params": list(model.tower.parameters()), "lr": vcfg.lr_tower},
                {"params": list(model.encoder.parameters()), "lr": vcfg.lr_encoder},
            ]
        )
        warmup = int(vcfg.warmup_frac * vcfg.steps)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda s: (s + 1) / max(1, warmup) if s < warmup
            else 0.5 * (1 + np.cos(np.pi * min(1.0, (s - warmup) / max(1, vcfg.steps - warmup)))),
        )
        use_amp = bool(vcfg.bf16 and device.startswith("cuda") and torch.cuda.is_available())
        # fixed random projection for the contrastive variant
        gen = torch.Generator().manual_seed(42)
        contrast_R = torch.randn(vcfg.d_model, vcfg.d_out, generator=gen).to(device) / np.sqrt(vcfg.d_model)

        model.train()
        loss_hist = []
        for step in range(vcfg.steps):
            batch = batches[step % len(batches)]
            if anchor == "off":
                lam_k = 0.0
            elif anchor == "const":
                lam_k = vcfg.anchor_weight_start
            else:
                lam_k = anchor_weight_schedule(
                    step, vcfg.steps, vcfg.anchor_weight_start, vcfg.anchor_weight_end,
                    vcfg.anchor_decay_frac,
                )
            with torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext():
                posteriors = None
                if objective in ("soft", "hard"):
                    posteriors = ctx["gmm_posteriors_fn"](batch["mel"].cpu())
                loss, parts = custom_train_step(
                    model, batch, device, vcfg, lam_k, objective, mode,
                    posteriors, contrast_R,
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if vcfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), vcfg.grad_clip)
            optimizer.step()
            scheduler.step()
            loss_hist.append(parts["total"])

        # ---- eval on the shared gate subset --------------------------------
        model.eval()
        gw, gi = ctx["gate_waves"], ctx["gate_items"]
        v = scoring.score_gate_set(
            model, gw, gi, ctx["frontend"], ctx["phoneme_vocab"], ctx["char_vocab"],
            ctx["g2p"], control_windows=vcfg.control_windows, batch_size=16, seed=5,
        )
        if mode == "A":
            # Mode A presence score must match the training loss: -z(r_a)
            # (z-normalized against the control windows), NOT the raw residual.
            # score_gate_set returns numpy arrays; residual_normalize operates
            # on tensors, so convert (and back) around the call.
            r_a_t = torch.from_numpy(np.asarray(v["r_a_raw"], dtype=np.float32))
            r_c_t = torch.from_numpy(np.asarray(v["r_controls"], dtype=np.float32))
            z_a = residual_normalize(r_a_t, r_c_t).numpy()
            v_scores = -z_a
        else:
            v_scores = v["s"]
        labels = v["labels"]
        pos = v_scores[labels == 1]
        neg = v_scores[labels == 0]
        nm_mask = np.asarray([c == "nearmiss" for c in v["class_ids"]])
        pos_nm = v_scores[(labels == 1)]
        neg_nm = v_scores[nm_mask]
        metrics = {
            "val_auc": float(roc_auc(v_scores, labels)),
            "val_auc_pos_nm": float(roc_auc(np.concatenate([pos_nm, neg_nm]),
                                            np.concatenate([np.ones(len(pos_nm)), np.zeros(len(neg_nm))]))),
            "val_separation": float(score_separation(pos, neg)) if len(pos) and len(neg) else 0.0,
            "val_fpr95": float(fpr_at_tpr(v_scores, labels, 0.95)),
            "train_loss_last": float(np.mean(loss_hist[-50:])),
        }
        # save per-item scores for paired analysis in the report
        run_dir = ABL_DIR / run["spec"] / run["level"]
        run_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            run_dir / f"seed{run['seed']}.npz",
            scores=v_scores, labels=labels, class_ids=np.asarray(v["class_ids"]),
            loss_hist=np.asarray(loss_hist),
        )
        return {"metrics": metrics, "paired_diffs": None}

    return pipeline_fn


def main() -> int:
    """Load shared data once, then run this group's matrix.

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", default="all", help="0/1/2 or 'all' (serial)")
    args = parser.parse_args()

    device, gpu_name = common.get_device()
    ABL_DIR.mkdir(parents=True, exist_ok=True)
    log(f"device: {gpu_name}")

    vocab = common.read_json(common.DATA_DIR / "vocab" / "vocab.json")
    cmu = load_cmudict(ensure_cmudict(common.DATA_DIR / "cmu"))
    g2p = make_en_g2p(cmu)
    words = sorted(
        set(vocab["core"]) | set(vocab["distractors"])
        | {w for ws in vocab.get("nm_variants", {}).values() for w in ws}
    )
    phoneme_vocab, char_vocab = build_vocab(words, g2p_fn=g2p)

    frontend = scoring.make_frontend()
    train_waves, train_items = scoring.load_set("train")
    gate_waves_all, gate_items_all = scoring.load_set("gate")
    # shared eval subset: first EVAL_SUBSET items (balanced by construction)
    per_class = EVAL_SUBSET // 3
    eval_idx = []
    for cls in ("present", "absent", "nearmiss"):
        idx = [i for i, it in enumerate(gate_items_all) if it["class"] == cls][:per_class]
        eval_idx.extend(idx)
    gate_waves = [gate_waves_all[i] for i in eval_idx]
    gate_items = [gate_items_all[i] for i in eval_idx]
    log(f"ablation data: train={len(train_items)} gate_eval={len(gate_items)}")

    batches = scoring.build_training_batches(
        train_waves, train_items, frontend, phoneme_vocab, char_vocab, g2p,
        control_windows=8, batch_size=8, nm_fallback=vocab["distractors"], seed=20261221,
    )
    n_train_batches = max(1, int(len(batches) * TRAIN_BATCH_FRAC))
    batches = batches[:n_train_batches]
    log(f"train batches (subset): {len(batches)}")

    # GMM for anchor posteriors
    from train_verifier_exp import fit_gmm, make_gmm_posterior_fn

    gmm = fit_gmm(batches, 64, 20261221)
    ctx = {
        "batches": batches,
        "train_waves": train_waves,
        "train_items": train_items,
        "nm_fallback": vocab["distractors"],
        "gate_waves": gate_waves,
        "gate_items": gate_items,
        "frontend": frontend,
        "phoneme_vocab": phoneme_vocab,
        "char_vocab": char_vocab,
        "g2p": g2p,
        "n_phonemes": len(phoneme_vocab),
        "n_chars": len(char_vocab),
        "device": device,
        "gmm_posteriors_fn": make_gmm_posterior_fn(gmm),
    }

    if args.group == "all":
        groups = [(0, 1)]  # all specs, one process
        matrix = AblationMatrix(
            source="<run_ablations_real:all>",
            defaults={"seeds": [0, 1, 2]},
            specs=SPECS,
        )
    else:
        g = int(args.group)
        matrix = build_matrix(4, g)
        groups = [(g, 4)]
        if matrix is None:
            log(f"group {g}: no specs, exit")
            return 0

    with common.Timer() as t:
        ledger = run_matrix(matrix, make_pipeline_fn(ctx), n_boot=200)
    out = ABL_DIR / f"ledger_group{groups[0][0]}.json"
    common.write_json(out, ledger)
    log(f"matrix done in {t.elapsed/60:.1f} min: n_runs={ledger['n_runs']} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())