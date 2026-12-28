"""WS-B follow-up task 5 -- GRL ADVERSARIAL speaker-invariance (Agent C).

B's cheapest-first removal order (§7.2): nuisance-subspace projection
first (task 3), then adversarial speaker-invariance via gradient reversal
on the encoder. This script retrains the S-size verifier (production
recipe, random init, 4000 steps, batch 8, seed 20261221) with a GRL
branch: a small speaker-classifier head reads the POOLED CLEAN UTTERANCE
states through a gradient-reversal layer, so the encoder is pushed to
remove speaker identity from the global (utterance-pool) representation
-- where B measured the strongest holdout-voice leakage (utt pool).

PRE-REGISTERED DESIGN:
- nuisance target: speaker identity of the 4 TRAIN voices (the holdout
  voice never appears in train data -- the encoder cannot be adversarially
  trained on it, and must not need to). EN backend GRL n/a (EN gate is
  all-piper; documented). ZH run uses speaker-only too (backend and voice
  are partially confounded in ZH -- B §6 caveat 8).
- GRL head: Linear(d_model -> n_train_voices) on mean-pooled clean
  utterance states; gradient reversal lambda: DANN schedule
  lambda(p) = 2/(1+exp(-gamma*p)) - 1, gamma=10, p=step/steps (primary);
  sensitivity arm: constant lambda=0.5 (--lam-mode const).
- everything else = production recipe verbatim (losses, GMM anchor,
  lr groups, eval cadence).

Criteria (B's retrain criteria, pre-registered):
- gate metrics NOT degraded: disc p-vs-rest >= production baseline - 0.01
  (EN 0.744 / ZH 0.7637; ladder 3-seed band +-0.003);
- nuisance SUPPRESSED: speaker probe (5-class macro-OvR win_L4 OR
  holdout-binary utt_L4) drops >= 0.15 vs the same-language production
  baseline (B battery JSONs);
- content RETAINED: presence probe win_L4 drops <= 0.02.
Honest negative results are reportable (B: the disc head is already
voice-invariant -- GRL may buy nothing at the gate and cost content).

GPU gating (project rules): refuse when GPU1 used >= 60GB or a
pretrain_encoder process is running; S-size retrain (~2-3GB VRAM, light
class by VRAM) otherwise allowed with nvidia-smi/ps checks logged.

Usage (server):
    CUDA_VISIBLE_DEVICES=1 $PY experiments/wsb_followup_grl.py \
        --lang en --out outputs/experiments/verifier_wsb_grl_en_s1
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import scoring
import wsb_followup_common as W
from common import DATA_DIR, log

RUN_SEED = W.RUN_SEED


class _GradReverseFn(torch.autograd.Function):
    """Identity forward; backward multiplied by -lam (DANN)."""

    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lam, None


def grl(x: torch.Tensor, lam: float) -> torch.Tensor:
    return _GradReverseFn.apply(x, lam)


def dann_lambda(step: int, steps: int, gamma: float = 10.0) -> float:
    p = step / max(1, steps)
    return float(2.0 / (1.0 + np.exp(-gamma * p)) - 1.0)


def gpu_gate() -> dict:
    """Project GPU rule check; raises when blocked."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used",
         "--format=csv,noheader,nounits", "-i", "1"],
        capture_output=True, text=True, check=False)
    used_gb = (float(out.stdout.strip().split("\n")[0]) / 1024
               if out.returncode == 0 else 999.0)
    ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True)
    pretrain_running = "pretrain_encoder" in ps.stdout
    wsd_running = any(k in ps.stdout for k in ("wsd_", "run_v2"))
    log(f"[grl] GPU1 used={used_gb:.1f}GB pretrain={pretrain_running} "
        f"wsd/harness={wsd_running}")
    if used_gb >= 60.0 or pretrain_running:
        raise RuntimeError(
            f"GPU gate blocked: used={used_gb:.1f}GB "
            f"pretrain_running={pretrain_running} (project rule)")
    return {"used_gb": round(used_gb, 1), "pretrain_running": pretrain_running,
            "wsd_running": wsd_running}


def build_lang_assets(lang: str):
    """(frontend, g2p, vocabs, train/gate sets, ms) mirroring the trainers."""
    frontend = scoring.make_frontend()
    if lang == "en":
        from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p
        from train_verifier_exp import build_exp_vocab

        cmu = load_cmudict(ensure_cmudict(DATA_DIR / "cmu"))
        g2p = make_en_g2p(cmu)
        vocab = common.read_json(DATA_DIR / "vocab" / "vocab.json")
        phoneme_vocab, char_vocab = build_exp_vocab(vocab, g2p)
        train_waves, train_items = scoring.load_set("train")
        gate_waves, gate_items = scoring.load_set("gate")
        ms = (60.0, 80.0)
    else:
        import zh_lang
        from train_verifier_zh import build_zh_vocab

        g2p = zh_lang.zh_g2p
        vocab = common.read_json(DATA_DIR / "vocab" / "vocab_zh_nm.json")
        phoneme_vocab, char_vocab = build_zh_vocab(vocab)
        train_waves, train_items = scoring.load_set(
            "train", root=DATA_DIR / "inserted_zh")
        gate_waves, gate_items = scoring.load_set(
            "gate", root=DATA_DIR / "inserted_zh")
        ms = zh_lang.ZH_MS_PER_SYLLABLE
    return frontend, g2p, phoneme_vocab, char_vocab, vocab, ms, \
        train_waves, train_items, gate_waves, gate_items


def train_grl(lang: str, out_root: Path, lam_mode: str, steps: int,
              batch_size: int) -> dict:
    """Production-recipe retrain + GRL speaker branch."""
    from jepa_bias.eval.verifier_eval import fpr_at_tpr, roc_auc, score_separation
    from jepa_bias.training.losses import anchor_weight_schedule, verifier_loss
    from jepa_bias.training.train_verifier import (VerifierConfig,
                                                  VerifierModel,
                                                  build_param_groups,
                                                  lr_lambda)
    from train_verifier_exp import (calibrate_and_report, fit_gmm,
                                    make_gmm_posterior_fn)

    gpu_gate_info = gpu_gate()
    device, gpu_name = common.get_device()
    common.set_seed(RUN_SEED)
    (frontend, g2p, phoneme_vocab, char_vocab, vocab, ms,
     train_waves, train_items, gate_waves, gate_items) = build_lang_assets(lang)

    from train_verifier_exp import EXP_CONFIG
    cfg = dict(EXP_CONFIG)
    cfg["seed"] = RUN_SEED
    cfg["training"]["include_negatives"] = True
    cfg["training"]["disc_head"] = True
    cfg["training"]["lam_disc"] = 1.0
    cfg["training"]["steps"] = steps
    vcfg = VerifierConfig.from_dict(cfg)
    vcfg.n_phonemes = len(phoneme_vocab)
    vcfg.n_chars = len(char_vocab)
    model = VerifierModel(vcfg)

    batches = scoring.build_training_batches(
        train_waves, train_items, frontend, phoneme_vocab, char_vocab, g2p,
        control_windows=vcfg.control_windows, batch_size=batch_size,
        nm_fallback=vocab["distractors"], seed=RUN_SEED,
        include_negatives=True, ms_per_phoneme=ms)

    # speaker labels per batch: replicate build_training_batches record
    # order (item order -> default_rng(seed) shuffle -> chunks of batch_size)
    records = []
    for i, it in enumerate(train_items):
        if it.get("inserted") and it.get("pos_span_s") and it.get("word"):
            records.append(i)
        elif not it.get("inserted") and it.get("word"):
            records.append(i)
    order = np.random.default_rng(RUN_SEED).permutation(len(records))
    records = [records[int(k)] for k in order]
    train_voices = sorted({train_items[i].get("voice") for i in records})
    v_idx = {v: k for k, v in enumerate(train_voices)}
    spk_ids_per_batch = [
        torch.tensor([v_idx[train_items[i].get("voice")]
                      for i in records[b:b + batch_size]], dtype=torch.long)
        for b in range(0, len(records), batch_size)]
    assert len(spk_ids_per_batch) == len(batches)
    log(f"[grl {lang}] train voices={train_voices}")

    gmm = fit_gmm(batches, int(cfg["gmm"]["n_clusters"]), RUN_SEED)
    gmm_fn = make_gmm_posterior_fn(gmm)
    for b in batches:
        b["gmm_posteriors"] = gmm_fn(b["mel"])

    # GRL speaker head (adversarial; tied to encoder lr)
    spk_head = nn.Linear(vcfg.d_model, len(train_voices))
    groups = build_param_groups(model, vcfg)
    groups.append({"params": list(spk_head.parameters()),
                   "lr": vcfg.lr_encoder})
    model.to(device)
    spk_head.to(device)
    optimizer = torch.optim.AdamW(groups)
    warmup = int(vcfg.warmup_frac * steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_lambda(s, warmup, steps))

    per_class_n = 100
    eval_idx = []
    for c in ("present", "absent", "nearmiss"):
        idx = [i for i, it in enumerate(gate_items) if it["class"] == c]
        eval_idx.extend(idx[:per_class_n])
    eval_waves = [gate_waves[i] for i in eval_idx]
    eval_items = [gate_items[i] for i in eval_idx]

    def eval_fn(_model):
        v = scoring.score_gate_set(_model, eval_waves, eval_items, frontend,
                                   phoneme_vocab, char_vocab, g2p,
                                   control_windows=vcfg.control_windows,
                                   batch_size=16, seed=5, ms_per_phoneme=ms)
        pos = v["s"][v["labels"] == 1]
        neg = v["s"][v["labels"] == 0]
        return {"val_auc": float(roc_auc(v["s"], v["labels"])),
                "val_sep": float(score_separation(pos, neg))
                if len(pos) and len(neg) else 0.0,
                "val_fpr_at_95tpr": float(fpr_at_tpr(v["s"], v["labels"], 0.95))}

    model.train()
    history = {"total": [], "l_grl": [], "lam": []}
    val_history = []
    use_amp = bool(vcfg.bf16 and device.startswith("cuda")
                   and torch.cuda.is_available())
    for step in range(steps):
        batch = batches[step % len(batches)]
        mel = batch["mel"].to(device)
        lam = (dann_lambda(step, steps) if lam_mode == "dann" else 0.5)
        import contextlib
        with torch.autocast("cuda", dtype=torch.bfloat16) if use_amp \
                else contextlib.nullcontext():
            outputs = model(
                mel, batch["candidate_spans"], batch["control_spans"],
                batch["phoneme_ids"].to(device), batch["char_ids"].to(device),
                batch["nm_phoneme_ids"].to(device),
                batch["nm_char_ids"].to(device))
            lam_k = anchor_weight_schedule(
                step, steps, vcfg.anchor_weight_start, vcfg.anchor_weight_end,
                vcfg.anchor_decay_frac)
            posteriors = batch.get("gmm_posteriors")
            if posteriors is not None:
                posteriors = posteriors.to(device)
            presence_label = batch.get("presence_label")
            if presence_label is not None:
                presence_label = presence_label.to(device)
            loss, parts = verifier_loss(
                outputs["pred_pos"], outputs["target"], outputs["s"],
                anchor_logits=outputs["anchor_logits"]
                if posteriors is not None else None,
                gmm_posteriors=posteriors, lam_m=vcfg.lam_m,
                lam_k=lam_k if posteriors is not None else 0.0,
                margin=vcfg.margin, ced_repr=outputs.get("ced_anchor"),
                pos_emb=outputs.get("e_h_pos"),
                neg_embs=outputs.get("neg_embs"), lam_c=vcfg.lam_c,
                tau=vcfg.tau, presence_labels=presence_label,
                disc_logit=outputs.get("disc_logit"),
                lam_disc=vcfg.lam_disc)
            # GRL branch: pooled CLEAN utterance states -> reversed -> speaker
            clean_states, _ = model.encoder(mel)
            pool = clean_states.mean(dim=1)  # (B, d)
            spk_logits = spk_head(grl(pool, lam))
            spk_ids = spk_ids_per_batch[step % len(batches)].to(device)
            l_grl = nn.functional.cross_entropy(spk_logits, spk_ids)
            total = loss + l_grl
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        if vcfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(spk_head.parameters()),
                vcfg.grad_clip)
        optimizer.step()
        scheduler.step()
        history["total"].append(float(total))
        history["l_grl"].append(float(l_grl))
        history["lam"].append(lam)
        for k, v in parts.items():
            history.setdefault(k, []).append(v)
        if (step + 1) % 500 == 0:
            model.eval()
            val_history.append({"step": step, **eval_fn(model)})
            model.train()
            log(f"[grl {lang}] step {step + 1}/{steps} "
                f"l_grl={float(l_grl):.3f} lam={lam:.3f}")

    model.eval()
    from jepa_bias.training.train_verifier import save_checkpoint
    save_checkpoint(model, None, vcfg, out_root / "checkpoint.pt")
    # GRL head is adversarial-only (not needed at inference); keep it
    # separately so the checkpoint stays harness-compatible.
    torch.save({"spk_head": spk_head.state_dict(),
                "train_voices": train_voices},
               out_root / "grl_head.pt")
    vram = (round(torch.cuda.max_memory_allocated() / 2**20, 1)
            if torch.cuda.is_available() else None)
    common.write_json(out_root / "history.json", {
        "history": history, "val_history": val_history, "config": cfg,
        "train_seconds": None, "peak_vram_mb": vram, "gpu": gpu_name,
        "lang": lang, "grl": {"lam_mode": lam_mode, "gamma": 10.0,
                              "n_voices": len(train_voices),
                              "pool": "clean utterance mean"},
    })

    # gate2 (verifier side)
    v = scoring.score_gate_set(model, gate_waves, gate_items, frontend,
                               phoneme_vocab, char_vocab, g2p,
                               control_windows=vcfg.control_windows,
                               batch_size=16, seed=11, ms_per_phoneme=ms)
    labels = v["labels"]
    class_arr = np.asarray(v["class_ids"])
    pm = np.isin(class_arr, ["present", "nearmiss"])
    nm_labels = (class_arr[pm] == "present").astype(int)
    modeb = {
        "present_vs_rest_s": round(float(roc_auc(v["s"], labels)), 4),
        "present_vs_rest_disc": round(float(roc_auc(v["disc_logit"], labels)), 4),
        "present_vs_nearmiss_s": round(float(roc_auc(v["s"][pm], nm_labels)), 4),
        "present_vs_nearmiss_disc": round(
            float(roc_auc(v["disc_logit"][pm], nm_labels)), 4),
    }
    calib = calibrate_and_report(
        v["s"], labels, np.asarray([bool(it.get("cross_tts"))
                                    for it in gate_items]))
    results = {"meta": {"lang": lang, "seed": RUN_SEED, "grl_lam_mode": lam_mode,
                        "steps": steps, "peak_vram_mb": vram},
               "modeb": modeb, "calibration": calib,
               "gpu_gate": gpu_gate_info}
    common.write_json(out_root / "gate2_results.json", results)
    log(f"[grl {lang}] modeb={modeb}")

    # light post-hoc: B-format extract + quick battery
    try:
        from d3_extract import extract as d3_extract_fn
        from d3_probe_battery import load_extract, run_battery

        d3_name = f"grl_{lang}_{lam_mode}"
        d3_extract_fn(d3_name, lang, str(out_root / "checkpoint.pt"),
                      W.FOLLOWUP_DIR)
        feats, meta = load_extract(W.FOLLOWUP_DIR / f"d3_extract_{d3_name}.npz")
        bat = run_battery(feats, meta, lang, d3_name, W.FOLLOWUP_DIR, quick=True)
        r = bat["results"]
        results["battery_quick"] = {
            "presence_rest_winL4": r["presence_rest"]["win_L4"].get("test_auc"),
            "speaker_5class_macro_winL4":
                r["nuisance"]["speaker_5class"]["win_L4"].get("macro_ovr_auc"),
            "speaker_holdout_uttL4":
                r["nuisance"]["speaker_holdout_binary"]["utt_L4"].get("test_auc"),
        }
        if lang == "zh":
            results["battery_quick"]["backend_uttL4"] = \
                r["nuisance"]["backend_binary"]["utt_L4"].get("test_auc")
    except Exception as exc:
        results["battery_quick"] = {"error": str(exc)}
        log(f"[grl {lang}] post-hoc battery failed: {exc}")
    common.write_json(out_root / "gate2_results.json", results)
    return results


def main() -> int:
    """CLI entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=["en", "zh"], required=True)
    parser.add_argument("--lam-mode", choices=["dann", "const"], default="dann")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out_root = Path(args.out) if args.out else \
        common.OUT_DIR / f"verifier_wsb_grl_{args.lang}_{args.lam_mode}"
    out_root.mkdir(parents=True, exist_ok=True)
    train_grl(args.lang, out_root, args.lam_mode, args.steps, args.batch_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())