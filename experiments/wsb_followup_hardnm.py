"""WS-B follow-up task 4 -- HARD NEAR-MISS NEGATIVES through the disc head.

B's priority-2 fix (WSB_REPRESENTATION_NOTES.md §7.1): attribution shows the
disc head is a z_W-only presence detector and the e_h interaction blocks are
dead weight; the head never sees near-miss-PRESENT audio during training
(inserted items train as label-1 at the pos anchor; the decoy occurrence is
never used as a negative candidate). This task trains the head on
near-miss-PRESENT negatives: query w, candidate window anchored at the
w'-decoy occurrence (exactly the gate near-miss construction), label 0 --
the head must REJECT acoustically-similar decoy audio.

ED-pair-confound avoidance (B §1.3 caveat) -- documented, per pre-reg:
- decoy words VARY per item (nm_map[w] over the train word pool; ED
  histogram reported), not a fixed fallback;
- voices: the 4 train voices cycle over items -> decoy renders span voices;
- the insertion pipeline applies PER-ITEM speed perturbation (0.9-1.1),
  SNR (5-25 dB), position and RIR (30%) -> the same (w', voice) base
  render is never re-used identically in the audio (residual confound:
  the base render IS cached per (word, voice); the sharing fraction is
  reported, and the perturbation chain breaks render-identity matching);
- backgrounds/crops differ per item.

PRE-REGISTERED VARIANTS (head-only phase; frozen encoder, task-1 protocol):
  V0 base      : production labels (inserted=1 @pos anchor / synthetic
                 absent-window negatives=0). In-protocol baseline.
  V1 +hardnm   : V0 UNION hard-nm records (decoy-anchored, label 0).
                 Primary comparison.
  V2 hardnm-neg: label-1 pos records + hard-nm records ONLY (synthetic
                 absent windows dropped; secondary).
  Layer: FINAL layer (isolates the negative-set variable vs production
  head input). Secondary (registered conditionally): best-mid layer from
  task 1 IF mid beat final by >= 0.01 at S.

Criteria (pre-registered):
  - movement: V1 p-vs-nearmiss AUC >= V0 + 0.05 (B treats <=0.01 as
    noise; +0.05 = the decoy-rejection signal is real, not probe jitter);
  - retention: V1 p-vs-rest AUC >= V0 - 0.02;
  - honest negative expected per B D3.5 (ed-1 acoustic detail is
    information-theoretically out of reach at representation level) --
    a chance-level V1 is a reportable result, not a failure.

--mode full (PHASE 1, memory-gated): full verifier retrain (S, production
recipe 4000 steps/batch 8/seed 20261221) on the AUGMENTED set (original
items + hard-nm duplicates with explicit presence_label=0 -- the
build_training_batches explicit-label path, no shared-code edits), then
gate2 + extraction + quick battery on the new checkpoint. GPU gating per
project rules: refuse when GPU1 used >= 60GB or a pretrain_encoder process
is running; S-size retrain is ~2-3GB VRAM (light class by VRAM).

Usage (server):
    $PY experiments/wsb_followup_hardnm.py --mode heads --names en_p1 zh_p1
    $PY experiments/wsb_followup_hardnm.py --mode full --names en_p1 zh_p1
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import scoring
import wsb_followup_common as W
from diagnose_modeb import phoneme_ed

NM_END_PAD_S = 0.4  # rebuild_result convention for nm spans (documented)


# --------------------------------------------------------------------------
# Degenerate-batch repair (Wave-1 fix F6)
# --------------------------------------------------------------------------

def _spans_cover_all(spans, n_frames: int) -> bool:
    """True when the union of full (start, end) spans covers [0, n_frames).

    Mirrors score()'s guard (train_verifier.py): window_key_mask uses the
    full span, not the win_len-truncated window.
    """
    covered = bytearray(n_frames)
    for s, e in spans:
        for f in range(max(0, s), min(n_frames, e)):
            covered[f] = 1
    return all(covered)


def repair_degenerate_batch(batch: dict) -> tuple[dict, int]:
    """Repair degenerate items in a collated batch in place-free fashion.

    An item is degenerate when candidate + control spans tile the whole
    utterance (score() raises "masked spans cover the entire utterance").
    Wave-1 fix F6: drop the *redundant control spans* of the offending
    item(s) (last-first, until one frame stays unmasked) instead of
    dropping the whole batch of 8. All other items and the offending
    item itself are retained; gmm_posteriors (mel-only) is unaffected.

    Returns (repaired batch dict, number of items repaired). The input
    batch is not mutated; span lists are copied. A batch whose candidate
    span alone covers all frames (unreachable for real window estimates)
    is returned unchanged so the score() guard still raises.
    """
    mel = batch.get("mel")
    if mel is None or "candidate_spans" not in batch \
            or "control_spans" not in batch:
        return batch, 0
    n_frames = int(mel.shape[-1])
    repaired = dict(batch)
    candidate_spans = [list(c) for c in batch["candidate_spans"]]
    control_spans = [list(c) for c in batch["control_spans"]]
    n_repaired = 0
    for j in range(len(candidate_spans)):
        if not _spans_cover_all(candidate_spans[j] + control_spans[j],
                                n_frames):
            continue
        while len(control_spans[j]) > 1 and _spans_cover_all(
                candidate_spans[j] + control_spans[j], n_frames):
            control_spans[j].pop()
        if _spans_cover_all(candidate_spans[j] + control_spans[j], n_frames):
            # Single remaining control still tiles with the candidate:
            # shorten it from the end until a frame stays unmasked.
            while len(control_spans[j]) == 1 and control_spans[j][0][1] \
                    - control_spans[j][0][0] > 1 \
                    and _spans_cover_all(candidate_spans[j] + control_spans[j],
                                         n_frames):
                s0, e0 = control_spans[j][0]
                control_spans[j][0] = (s0, e0 - 1)
        if _spans_cover_all(candidate_spans[j] + control_spans[j], n_frames):
            # Unrepairable by trimming (candidate alone, or a 1-frame
            # control covering the sole free frame): restore original
            # spans so the score() guard still raises / counts a skip.
            control_spans[j] = list(batch["control_spans"][j])
            continue
        n_repaired += 1
    repaired["candidate_spans"] = candidate_spans
    repaired["control_spans"] = control_spans
    return repaired, n_repaired


# --------------------------------------------------------------------------
# Phase A: head-only variants
# --------------------------------------------------------------------------

def confound_stats(name: str, lang: str) -> dict:
    """Document nm-negative diversity + residual rendering confound."""
    import wsb_followup_common as WC

    g2p, _, _, _ = WC.setup_lang(lang)
    _, meta_t = W.load_wsb_extract(name, "train")
    _, meta_nm = W.load_wsb_extract(name, "train_nm")
    nm_words = list(meta_nm["nm_word"])
    voices = meta_nm["voice"]
    eds = []
    for it_word, it_nm in zip(meta_nm["word"], nm_words):
        if not it_nm:
            continue
        try:
            eds.append(phoneme_ed(list(g2p(it_word)), list(g2p(it_nm))))
        except Exception:
            pass
    pair_counts = Counter(zip([w for w in nm_words if w], voices))
    shared = sum(c for c in pair_counts.values() if c >= 2)
    return {
        "n_hardnm_records": sum(1 for w in nm_words if w),
        "uniq_nm_words": len(set(nm_words)),
        "voice_distribution": dict(Counter(voices)),
        "ed_histogram": {str(k): v for k, v in sorted(Counter(eds).items())},
        "pair_(nm_word,voice)_sharing": {
            "n_pairs": len(pair_counts),
            "records_in_shared_pairs": shared,
            "share_frac": round(shared / max(1, len(nm_words)), 4),
            "note": "base render cached per (word,voice) BUT every inserted "
                    "instance carries per-item speed perturbation (0.9-1.1) "
                    "+ SNR (5-25dB) + position + RIR(30%) -> render identity "
                    "is not matchable across records (ED-pair confound "
                    "avoided at the audio level).",
        },
    }


def mode_heads(names: list[str], epochs: int, seed: int,
               mid_layer: str | None) -> dict:
    """V0/V1/V2 head-only comparison on final (+optional mid) layer."""
    report: dict = {"task": "hard-nm negatives (head-only)",
                    "protocol": {"head": "task-1 frozen-state protocol",
                                 "epochs": epochs, "seed": seed}}
    for name in names:
        spec = W.CHECKPOINTS[name]
        d_model = {"S": 192, "M": 384, "L": 768}[spec["size"]]
        tr, meta_t = W.load_wsb_extract(name, "train")
        nm, meta_nm = W.load_wsb_extract(name, "train_nm")
        gt, meta_g = W.load_wsb_extract(name, "gate")
        summary = common.read_json(W.FOLLOWUP_DIR /
                                   f"wsb_extract_{name}_summary.json")
        final_key = summary["layer_keys"][-1]
        layer_key = mid_layer or final_key
        cls = np.asarray(meta_g["cls"])
        voice = np.asarray(meta_g["voice"])
        cross = np.asarray(meta_g["cross_tts"]).astype(bool)

        # item-index -> position maps (train pass is in shuffled order)
        tr_idx = np.asarray(meta_t["idx"])
        pos_of = {int(i): p for p, i in enumerate(tr_idx)}
        nm_idx = np.asarray(meta_nm["idx"])

        z_pos = tr[f"tr_{layer_key}"]
        epos_tr, enm_tr = tr["tr_eh_pos"], tr["tr_eh_nm"]
        y_pos = tr["prod_label"].astype(np.float32)
        z_nm = nm[f"nm_{layer_key}"]
        epos_nm = np.stack([epos_tr[pos_of[int(i)]] for i in nm_idx])
        enm_nm = np.stack([enm_tr[pos_of[int(i)]] for i in nm_idx])
        y_nm = np.zeros(len(nm_idx), dtype=np.float32)
        epos_g, enm_g = gt["g_eh_pos"], gt["g_eh_nm"]
        z_g = gt[f"g_{layer_key}"]

        variants = {
            "V0_base": (z_pos, epos_tr, enm_tr, y_pos),
            "V1_plus_hardnm": (np.concatenate([z_pos, z_nm]),
                               np.concatenate([epos_tr, epos_nm]),
                               np.concatenate([enm_tr, enm_nm]),
                               np.concatenate([y_pos, y_nm])),
            "V2_hardnm_negatives": (
                np.concatenate([z_pos[y_pos == 1], z_nm]),
                np.concatenate([epos_tr[y_pos == 1], epos_nm]),
                np.concatenate([enm_tr[y_pos == 1], enm_nm]),
                np.concatenate([np.ones(int((y_pos == 1).sum()),
                                        dtype=np.float32), y_nm])),
        }
        entry: dict = {"layer": layer_key, "final_layer": final_key,
                       "n_records": {k: int(len(v[3]))
                                     for k, v in variants.items()},
                       "confound_stats": confound_stats(name, spec["lang"])}
        for vname, (z, ep, en, y) in variants.items():
            head, hist = W.train_head(W.head_input(z, ep, en),
                                      torch.tensor(y), d_model,
                                      seed=seed, epochs=epochs)
            logits = W.head_logits(head, z_g, epos_g, enm_g)
            entry[vname] = W.gate_metrics(logits, cls, voice, cross)
            entry[vname]["train_records"] = int(len(y))
            entry[vname]["train_auc"] = (hist["train_auc"][-1]["auc"]
                                         if hist["train_auc"] else None)
            common.log(f"[hardnm heads {name}/{vname}] "
                       f"p_rest={entry[vname]['p_vs_rest_auc']} "
                       f"p_nm={entry[vname].get('p_vs_nearmiss_auc')}")
        v0, v1 = entry["V0_base"], entry["V1_plus_hardnm"]
        entry["verdict"] = {
            "p_nm_delta_V1_minus_V0": round(
                (v1.get("p_vs_nearmiss_auc") or 0)
                - (v0.get("p_vs_nearmiss_auc") or 0), 4),
            "movement_ge_0.05": bool(
                (v1.get("p_vs_nearmiss_auc") or 0)
                - (v0.get("p_vs_nearmiss_auc") or 0) >= 0.05),
            "p_rest_retention_delta": round(
                v1["p_vs_rest_auc"] - v0["p_vs_rest_auc"], 4),
            "retention_ok": bool(v1["p_vs_rest_auc"] >= v0["p_vs_rest_auc"] - 0.02),
        }
        report[name] = entry
    return report


# --------------------------------------------------------------------------
# Phase B: full retrain on the augmented set (memory-gated)
# --------------------------------------------------------------------------

def mode_full(names: list[str], batch_size: int) -> dict:
    """Full verifier retrain (production recipe) on hard-nm-augmented items."""
    import subprocess

    from jepa_bias.eval.verifier_eval import fpr_at_tpr, roc_auc, \
        score_separation
    from jepa_bias.training.train_verifier import VerifierConfig, VerifierModel
    from train_verifier_exp import (calibrate_and_report, fit_gmm,
                                    make_gmm_posterior_fn)

    # GPU gate: refuse >=60GB used or a pretrain_encoder in ps
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "1"],
        capture_output=True, text=True, check=False)
    used_gb = float(out.stdout.strip().split("\n")[0]) / 1024 if out.returncode == 0 else 999
    ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True)
    pretrain_running = "pretrain_encoder" in ps.stdout
    wsd_running = "wsd_" in ps.stdout or "run_v2" in ps.stdout
    common.log(f"[hardnm full] GPU1 used={used_gb:.1f}GB "
               f"pretrain={pretrain_running} wsd/harness={wsd_running}")
    if used_gb >= 60.0 or pretrain_running:
        raise RuntimeError(
            f"GPU gate: used={used_gb:.1f}GB pretrain_running={pretrain_running}"
            " -- defer (project rule; S-retrain is light-class by VRAM but "
            "the pretrain process clause is absolute)")
    if wsd_running:
        common.log("[hardnm full] NOTE: wsd/harness processes present "
                   "(~3GB harness class). S-size retrain (~2-3GB VRAM) runs "
                   "as light-class-by-VRAM per the memory-gating rule; "
                   "interpretation documented in WSB_FOLLOWUP_NOTES.md.")

    device, gpu_name = common.get_device()
    report: dict = {"task": "hard-nm negatives (full retrain)",
                    "gpu_gate": {"used_gb": round(used_gb, 1),
                                 "pretrain_running": pretrain_running,
                                 "wsd_running": wsd_running}}
    for name in names:
        spec = W.CHECKPOINTS[name]
        lang = spec["lang"]
        out_root = common.OUT_DIR / f"verifier_wsb_hardnm_{lang}_s1"
        out_root.mkdir(parents=True, exist_ok=True)
        common.set_seed(W.RUN_SEED)
        frontend = scoring.make_frontend()
        if lang == "en":
            train_waves, train_items = scoring.load_set("train")
            gate_waves, gate_items = scoring.load_set("gate")
            from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p
            cmu = load_cmudict(ensure_cmudict(common.DATA_DIR / "cmu"))
            g2p = make_en_g2p(cmu)
            from train_verifier_exp import build_exp_vocab
            vocab = common.read_json(common.DATA_DIR / "vocab" / "vocab.json")
            phoneme_vocab, char_vocab = build_exp_vocab(vocab, g2p)
            ms = (60.0, 80.0)
        else:
            import zh_lang
            from train_verifier_zh import build_zh_vocab
            train_waves, train_items = scoring.load_set(
                "train", root=common.DATA_DIR / "inserted_zh")
            gate_waves, gate_items = scoring.load_set(
                "gate", root=common.DATA_DIR / "inserted_zh")
            g2p = zh_lang.zh_g2p
            vocab = common.read_json(common.DATA_DIR / "vocab" / "vocab_zh_nm.json")
            phoneme_vocab, char_vocab = build_zh_vocab(vocab)
            ms = zh_lang.ZH_MS_PER_SYLLABLE

        # ---- augmentation: duplicate inserted+nm items as hard-nm records
        aug_items = list(train_items)
        aug_waves = list(train_waves)
        n_dup = 0
        for i, it in enumerate(train_items):
            if (it.get("inserted") and it.get("nm_word")
                    and it.get("nm_span_s") is not None):
                dup = dict(it)
                dup["presence_label"] = 0
                dup["pos_span_s"] = [float(it["nm_span_s"]),
                                     float(it["nm_span_s"]) + NM_END_PAD_S]
                dup["nm_span_s"] = None
                aug_items.append(dup)
                aug_waves.append(train_waves[i])  # same audio (w' inside)
                n_dup += 1
        common.log(f"[hardnm full {name}] augmented {len(aug_items)} items "
                   f"(+{n_dup} hard-nm duplicates)")

        from train_verifier_exp import EXP_CONFIG
        cfg = dict(EXP_CONFIG)
        cfg["seed"] = W.RUN_SEED
        cfg["training"]["include_negatives"] = True
        cfg["training"]["disc_head"] = True
        cfg["training"]["lam_disc"] = 1.0
        vcfg = VerifierConfig.from_dict(cfg)
        vcfg.n_phonemes = len(phoneme_vocab)
        vcfg.n_chars = len(char_vocab)
        model = VerifierModel(vcfg)

        batches = scoring.build_training_batches(
            aug_waves, aug_items, frontend, phoneme_vocab, char_vocab, g2p,
            control_windows=vcfg.control_windows, batch_size=batch_size,
            nm_fallback=vocab["distractors"], seed=W.RUN_SEED,
            include_negatives=True, ms_per_phoneme=ms)
        common.log(f"[hardnm full {name}] batches={len(batches)}")
        gmm = fit_gmm(batches, int(cfg["gmm"]["n_clusters"]), W.RUN_SEED)
        gmm_fn = make_gmm_posterior_fn(gmm)
        for b in batches:
            b["gmm_posteriors"] = gmm_fn(b["mel"])

        per_class_n = 100
        eval_idx = []
        for c in ("present", "absent", "nearmiss"):
            idx = [i for i, it in enumerate(gate_items) if it["class"] == c]
            eval_idx.extend(idx[:per_class_n])
        eval_waves = [gate_waves[i] for i in eval_idx]
        eval_items = [gate_items[i] for i in eval_idx]

        def eval_fn(_model, ms_per_phoneme=ms, g2p_fn=g2p,
                    pv=phoneme_vocab, cv=char_vocab, cw=vcfg.control_windows,
                    ew=eval_waves, ei=eval_items):
            v = scoring.score_gate_set(_model, ew, ei, frontend, pv, cv,
                                       g2p_fn, control_windows=cw,
                                       batch_size=16, seed=5,
                                       ms_per_phoneme=ms_per_phoneme)
            pos = v["s"][v["labels"] == 1]
            neg = v["s"][v["labels"] == 0]
            return {"val_auc": float(roc_auc(v["s"], v["labels"])),
                    "val_sep": float(score_separation(pos, neg))
                    if len(pos) and len(neg) else 0.0,
                    "val_fpr_at_95tpr": float(fpr_at_tpr(v["s"], v["labels"], 0.95))}

        # ---- custom training loop: REPAIR degenerate batches (F6) -------
        # The augmented stream surfaced a latent pipeline edge the production
        # stream never hit: for one batch, a synthetic-negative candidate
        # window near the utterance end + 8 random control windows TILE the
        # whole utterance -> score()'s geometry guard raises ValueError
        # ("masked spans cover the entire utterance"). Wave-1 fix F6:
        # repair the offending item(s) in place (trim redundant control
        # spans via repair_degenerate_batch) instead of dropping the whole
        # batch of 8; data/seed/recipe unchanged. The ValueError catch
        # below is a last resort for unrepairable batches (counted +
        # logged); scheduler/lam_k advance on wall step either way.
        # Verified single occurrence (geometry scan: 1 bad item in 675
        # batches, a production non-inserted item).
        from jepa_bias.training.losses import anchor_weight_schedule, \
            verifier_loss
        from jepa_bias.training.train_verifier import build_param_groups, \
            lr_lambda

        model.to(device)
        optimizer = torch.optim.AdamW(build_param_groups(model, vcfg))
        steps_cfg = vcfg.steps
        warmup = int(vcfg.warmup_frac * steps_cfg)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda s: lr_lambda(s, warmup, steps_cfg))
        history = {"total": []}
        val_history = []
        use_amp = bool(vcfg.bf16 and device.startswith("cuda")
                       and torch.cuda.is_available())
        import contextlib
        n_skipped = 0
        n_repaired = 0
        model.train()
        with common.Timer() as t_train:
            for step in range(steps_cfg):
                batch, n_rep = repair_degenerate_batch(
                    batches[step % len(batches)])
                if n_rep:
                    n_repaired += n_rep
                    common.log(f"[hardnm full {name}] step {step}: "
                               f"repaired {n_rep} degenerate item(s) "
                               f"(control spans trimmed, batch kept)")
                mel = batch["mel"].to(device)
                try:
                    with torch.autocast("cuda", dtype=torch.bfloat16) if use_amp \
                            else contextlib.nullcontext():
                        outputs = model(
                            mel, batch["candidate_spans"], batch["control_spans"],
                            batch["phoneme_ids"].to(device),
                            batch["char_ids"].to(device),
                            batch["nm_phoneme_ids"].to(device),
                            batch["nm_char_ids"].to(device))
                        lam_k = anchor_weight_schedule(
                            step, steps_cfg, vcfg.anchor_weight_start,
                            vcfg.anchor_weight_end, vcfg.anchor_decay_frac)
                        posteriors = batch.get("gmm_posteriors")
                        if posteriors is not None:
                            posteriors = posteriors.to(device)
                        presence_label = batch.get("presence_label")
                        if presence_label is not None:
                            presence_label = presence_label.to(device)
                        loss, parts = verifier_loss(
                            outputs["pred_pos"], outputs["target"],
                            outputs["s"],
                            anchor_logits=outputs["anchor_logits"]
                            if posteriors is not None else None,
                            gmm_posteriors=posteriors, lam_m=vcfg.lam_m,
                            lam_k=lam_k if posteriors is not None else 0.0,
                            margin=vcfg.margin,
                            ced_repr=outputs.get("ced_anchor"),
                            pos_emb=outputs.get("e_h_pos"),
                            neg_embs=outputs.get("neg_embs"), lam_c=vcfg.lam_c,
                            tau=vcfg.tau, presence_labels=presence_label,
                            disc_logit=outputs.get("disc_logit"),
                            lam_disc=vcfg.lam_disc)
                except ValueError as exc:
                    if "masked spans cover the entire utterance" in str(exc):
                        n_skipped += 1
                        common.log(f"[hardnm full {name}] step {step}: "
                                   "degenerate batch skipped (utterance "
                                   "fully masked)")
                        continue
                    raise
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if vcfg.grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(),
                                             vcfg.grad_clip)
                optimizer.step()
                scheduler.step()
                for k, v in parts.items():
                    history.setdefault(k, []).append(v)
                if (step + 1) % 500 == 0:
                    model.eval()
                    val_history.append({"step": step, **eval_fn(model)})
                    model.train()
        t_elapsed = t_train.elapsed
        from jepa_bias.training.train_verifier import save_checkpoint
        save_checkpoint(model, None, vcfg, out_root / "checkpoint.pt")
        vram = (round(torch.cuda.max_memory_allocated() / 2**20, 1)
                if torch.cuda.is_available() else None)
        common.log(f"[hardnm full {name}] trained in {t_elapsed:.0f}s "
                   f"(repaired {n_repaired} degenerate item(s); "
                   f"skipped {n_skipped} unrepairable batches)")
        common.write_json(out_root / "history.json", {
            "history": history, "val_history": val_history,
            "config": cfg, "train_seconds": round(t_elapsed, 1),
            "peak_vram_mb": vram, "gpu": gpu_name, "lang": lang,
            "augmentation": f"hard-nm duplicates +{n_dup}",
            "n_items_augmented": len(aug_items),
            "degenerate_items_repaired": n_repaired,
            "degenerate_batches_skipped": n_skipped})

        # ---- gate2 (verifier side) on the new checkpoint -----------------
        model.eval()
        v = scoring.score_gate_set(model, gate_waves, gate_items, frontend,
                                   phoneme_vocab, char_vocab, g2p,
                                   control_windows=vcfg.control_windows,
                                   batch_size=16, seed=11, ms_per_phoneme=ms)
        labels = v["labels"]
        class_arr = np.asarray(v["class_ids"])
        modeb = {"present_vs_rest_s": round(float(roc_auc(v["s"], labels)), 4),
                 "present_vs_rest_disc": round(
                     float(roc_auc(v["disc_logit"], labels)), 4)}
        pm = np.isin(class_arr, ["present", "nearmiss"])
        nm_labels = (class_arr[pm] == "present").astype(int)
        modeb["present_vs_nearmiss_s"] = round(
            float(roc_auc(v["s"][pm], nm_labels)), 4)
        modeb["present_vs_nearmiss_disc"] = round(
            float(roc_auc(v["disc_logit"][pm], nm_labels)), 4)
        calib = calibrate_and_report(v["s"], labels,
                                     np.asarray([bool(it.get("cross_tts"))
                                                 for it in gate_items]))
        results = {"meta": {"lang": lang, "seed": W.RUN_SEED,
                            "n_items_augmented": len(aug_items),
                            "n_hardnm_duplicates": n_dup,
                            "degenerate_items_repaired": n_repaired,
                            "degenerate_batches_skipped": n_skipped,
                            "peak_vram_mb": vram,
                            "train_seconds": round(t_elapsed, 1)},
                   "modeb": modeb, "calibration": calib}
        common.write_json(out_root / "gate2_results.json", results)
        report[name] = results
        common.log(f"[hardnm full {name}] modeb={modeb}")

        # ---- light post-hoc: B-format extract + quick battery on new ckpt --
        try:
            from d3_extract import extract as d3_extract_fn
            from d3_probe_battery import load_extract, run_battery

            d3_name = f"hardnm_{lang}_full"
            d3_extract_fn(d3_name, lang, str(out_root / "checkpoint.pt"),
                          W.FOLLOWUP_DIR)
            feats, meta = load_extract(W.FOLLOWUP_DIR /
                                       f"d3_extract_{d3_name}.npz")
            bat = run_battery(feats, meta, lang, d3_name, W.FOLLOWUP_DIR,
                              quick=True)
            r = bat["results"]
            report[name]["battery_quick"] = {
                "presence_rest_winL4": r["presence_rest"]["win_L4"].get("test_auc"),
                "speaker_5class_macro_winL4":
                    r["nuisance"]["speaker_5class"]["win_L4"].get("macro_ovr_auc"),
                "gate_nearmiss_ed": {
                    k: (v.get("win_L4") or {}).get("test_auc")
                    for k, v in r["gate_nearmiss_ed"].items()
                    if isinstance(v, dict)},
            }
        except Exception as exc:  # extraction/battery is post-hoc, non-fatal
            common.log(f"[hardnm full {name}] post-hoc battery failed: {exc}")
            report[name]["battery_quick"] = {"error": str(exc)}
    return report


def main() -> int:
    """CLI entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["heads", "full"], required=True)
    parser.add_argument("--names", nargs="+", default=["en_p1", "zh_p1"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mid-layer", default=None,
                        help="layer key for the secondary mid-layer run "
                             "(e.g. L2; conditional on task-1 mid win)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", default=str(W.FOLLOWUP_DIR))
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "heads":
        report = mode_heads(args.names, args.epochs, args.seed, args.mid_layer)
        path = out_dir / "wsb_hardnm_heads.json"
    else:
        report = mode_full(args.names, args.batch_size)
        path = out_dir / "wsb_hardnm_full.json"
    common.write_json(path, report)
    common.log(f"results -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())