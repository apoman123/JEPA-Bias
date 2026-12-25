"""Run the AFG-Bias mechanism adaptation (Whisper) arm on the JEPA-Bias harness.

ROLE IN THE PAPER (WS-C C4.1): SUPERSEDED as headline baseline — results are
deviation/ablation evidence (learned-space data-scale limitation) motivating
the WS-A faithful reproduction; see docs/AFG_BIAS_WHISPER_ADAPTATION.md.

Replaces the simplified mel-cosine strawman (``car_baseline.py``) with a
faithful realization of the AFG-Bias mechanism (Interspeech 2026 wu26i)
adapted to frozen Whisper-large-v3: learned cross-modal projector space +
CAR sliding-window retrieval (Eq. 1-2) + HotwordBiasModule (LSTM / attentions /
gate / W_vocab) + per-step sparse-masked learned-bias logits fusion.

Same datasets / protocol as ``run_v2_core.py`` (EN LibriSpeech rare5k) and
``run_v2_zh.py`` (zh AISHELL-1): same bias-list construction (target + seeded
distractors, N sweep, seeds 20261221-22-23), same frozen-Whisper greedy decode,
same additive logits fusion, same corrected references and metric blocks.

Stages (``--stage``):
  cache     encoder features (train items + TTS renders + e2e) + teacher-forced
            decoder hidden states for module training
  train     trainproj -> taucal -> trainmod -> alpha (chain)
  trainproj contrastive projector training (TRAIN-block + distractor words only)
  taucal    tau sweep by deployment-matched retrieval AUC (TRAIN split)
  trainmod  HotwordModule training (L_hw + 0.2 L_gate, backbone frozen)
  alpha     fusion-scale grid on the harness subset criterion (F1 - anti-FA)
  score     CAR top-K per (seed, N, set) on the harness bias lists
  e2e       decode + evaluate per (seed, N) -> v2-schema results
  analyze   merge with existing v2 / v2zh results -> comparison tables
  smoke     bounded end-to-end plumbing check (tiny limits)
  all       cache + train + score + e2e + analyze

Design doc + deviation list: docs/AFG_BIAS_WHISPER_ADAPTATION.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from common import DATA_DIR, OUT_DIR, REPO_ROOT, get_device, log, read_json, \
    set_seed, write_json

import afgbias_whisper as afg
from afgbias_whisper import (AfgConfig, CrossModalProjector, HotwordBiasModule,
                             TextEmbeddingIndex, build_item_state,
                             build_training_reference, calibrate_tau,
                             car_scores, collate_states, decoder_prompt_ids,
                             l2n, load_checkpoint, save_checkpoint,
                             tokenize_reference, transcribe_afgbias,
                             train_module, train_projectors, valid_frames,
                             word_subword_ids)

SEEDS = (20261221, 20261222, 20261223)
ALPHA_GRID = (0.4, 0.8, 1.6, 3.2, 4.0)
ALPHA_N_BIAS = 100          # bias-list size for alpha selection
ALPHA_N_POS, ALPHA_N_ANTI = 30, 15   # harness subset convention
SUBSETS = {500: (250, 200), 1000: (150, 100), 2000: (100, 100)}

LANG_CFG = {
    "en": {
        "vocab": DATA_DIR / "vocab" / "vocab.json",
        "inserted": DATA_DIR / "inserted",
        "tts_root": DATA_DIR / "piper_cache",
        "voices": ["piper:en_US-lessac-high", "piper:en_US-ryan-medium",
                   "piper:en_US-amy-medium", "piper:en_US-danny-low"],
        "lang": "en",
        "mask_bare_only": False,
        "segments_split": "test",
        "n_sweep": (0, 100, 500, 1000, 2000),
        "tag": "afgb",
    },
    "zh": {
        "vocab": DATA_DIR / "vocab" / "vocab_zh_nm.json",
        "inserted": DATA_DIR / "inserted_zh",
        "tts_root": DATA_DIR / "tts_cache_zh",
        "voices": ["piper:zh_CN-huayan-medium", "zh-CN-XiaoxiaoNeural",
                   "zh-CN-YunxiNeural", "zh-CN-YunyangNeural"],
        "lang": "zh",
        "mask_bare_only": True,
        "segments_split": "aishell_test",
        "n_sweep": (0, 100),
        "tag": "afgbzh",
    },
}


_SMOKE = False  # set by stage_smoke: redirect all outputs to a smoke subdir


def effective_vocab(vocab: dict, n_bias: int) -> dict:
    """Bias-list pool for a given N (mirror of run_v2_core.effective_vocab).

    N above the base pool (core+distractors) extends deterministically with
    the Rare5k ``rare_extra`` words via ws2_arms.extend_pool (verified
    block-disjoint), so N=2000 lists match the v2/WS2 protocol exactly.

    Args:
        vocab: Vocab dict.
        n_bias: Bias-list size.

    Returns:
        The original vocab, or a copy with the extended distractor pool.
    """
    base = len(vocab["core"]) + len(vocab["distractors"])
    if n_bias > base and vocab.get("rare_pool"):
        import ws2_arms
        return ws2_arms.extend_pool(vocab)
    return vocab


def af_dir(lang: str) -> Path:
    """Output directory for one language arm (smoke-isolated when set)."""
    base = OUT_DIR / "afgbias_baseline" / lang
    if _SMOKE:
        base = base / "smoke"
    base.mkdir(parents=True, exist_ok=True)
    return base


def block_words(vocab: dict, lang: str) -> tuple[list[str], list[str], list[str]]:
    """(train, gate, e2e) block hotword lists for one language.

    EN blocks store indices into ``core``; zh blocks store words directly
    (val->gate, test->e2e per the vocab roles map).

    Args:
        vocab: Vocab dict.
        lang: "en" or "zh".

    Returns:
        Tuple of block word lists.
    """
    core, blocks = vocab["core"], vocab["blocks"]
    if lang == "en":
        return ([core[i] for i in blocks["train"]],
                [core[i] for i in blocks["gate"]],
                [core[i] for i in blocks["e2e"]])
    return (list(blocks["train"]), list(blocks["val"]), list(blocks["test"]))


def voice_prefix(voice: str) -> str:
    """TTS-cache filename prefix for a voice spec.

    Args:
        voice: e.g. "piper:en_US-lessac-high" or "zh-CN-XiaoxiaoNeural".

    Returns:
        Filename prefix ("en_US_lessac_high", "zh_CN_XiaoxiaoNeural").
    """
    return voice.split("piper:")[-1].replace("-", "_")


def load_asr(device):
    """Load the frozen Whisper adapter (model + processor)."""
    from whisper_asr import WhisperASR
    return WhisperASR(REPO_ROOT / "models" / "whisper-large-v3", device=device)


def load_features(path: Path) -> list[torch.Tensor]:
    """Load a cached encoder-feature npz (valid-frame slices)."""
    blob = np.load(path)
    flat, offs, nv = blob["feats"], blob["offsets"], blob["n_valid"]
    return [torch.from_numpy(flat[offs[i]:offs[i + 1]]).reshape(-1, afg.D_DEC)
            .float() for i in range(len(nv))]


def seg_durations_for(lang: str) -> dict[str, float]:
    """Segment-id -> duration map for the e2e background pool."""
    import pivot_protocol as pp
    if lang == "en":
        return pp.load_seg_durations(DATA_DIR, "test")
    with open(DATA_DIR / "segments" / "aishell_test.json", encoding="utf-8") as f:
        metas = json.load(f)
    return {str(m["id"]): float(m.get("duration_s", 0.0)) for m in metas}


def load_items(lang: str, name: str):
    """Load an inserted-set split (waves, items) for one language."""
    import scoring
    root = LANG_CFG[lang]["inserted"]
    return scoring.load_set(name, root=root)


# --------------------------------------------------------------------------
# Stage: cache
# --------------------------------------------------------------------------

def stage_cache(args) -> int:
    """Encode all training/inference audio + teacher-forced decoder states."""
    cfg_l = LANG_CFG[args.lang]
    lang = cfg_l["lang"]
    device, gpu = get_device()
    set_seed(AfgConfig().seed)
    log(f"[{args.lang}] device: {gpu}")
    asr = load_asr(device)
    processor, tokenizer = asr.processor, asr.processor.tokenizer
    out = af_dir(args.lang)
    cache_dir = out / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if ((cache_dir / "manifest.json").exists()
            and (cache_dir / "features_tts_hdec.npz").exists()
            and (cache_dir / "tts_refs.json").exists()
            and not args.no_cache):
        log(f"[{args.lang}] cache present -- skipping encode "
            "(--no-cache to redo)")
        return 0

    # ---- train items: encoder features + TF decoder hidden states ----
    train_waves, train_items = load_items(args.lang, "train")
    if args.limit_train:
        train_waves, train_items = train_waves[:args.limit_train], \
            train_items[:args.limit_train]
    seg_dur = seg_durations_for(args.lang)
    prompt = decoder_prompt_ids(tokenizer, lang)
    feats, hdecs, refs = [], [], []
    h_flat, h_offs, h_tdec = [], [0], []
    bs = args.batch
    t0 = time.time()
    for b0 in range(0, len(train_waves), bs):
        chunk = [np.asarray(w, dtype=np.float32) for w in train_waves[b0:b0 + bs]]
        chunk_items = train_items[b0:b0 + len(chunk)]
        try:
            inputs = processor(audio=chunk, sampling_rate=16000, padding=True,
                               return_tensors="pt").to(device)
        except (TypeError, ValueError):
            inputs = processor(raw_speech=chunk, sampling_rate=16000,
                               padding=True, return_tensors="pt").to(device)
        feat = inputs["input_features"].to(asr.model.dtype)
        if feat.shape[-1] < 3000:
            feat = F.pad(feat, (0, 3000 - feat.shape[-1]))
        with torch.no_grad():
            eo = asr.model.model.encoder(input_features=feat).last_hidden_state
            for r, it in enumerate(chunk_items):
                dur = float(len(chunk[r]) ) / 16000.0
                nv = valid_frames(dur)
                feats.append(eo[r, :nv].float().cpu())
                ref = build_training_reference(lang, it, tokenizer, seg_dur)
                tok = tokenize_reference(lang, ref, tokenizer) if ref else None
                if tok is None:
                    refs.append({"usable": False})
                    continue
                dec_input = prompt + tok["ref_ids"] + [afg.EOS_ID]
                dec_ids = torch.tensor([dec_input], dtype=torch.long, device=device)
                do = asr.model.model.decoder(input_ids=dec_ids,
                                             encoder_hidden_states=eo[r:r + 1])
                h = do.last_hidden_state[0].half().cpu()
                hdecs.append(h)
                h_flat.append(h.reshape(-1).numpy())
                h_offs.append(h_offs[-1] + h.numel())
                h_tdec.append(h.shape[0])
                refs.append({"usable": True, "word": it.get("word"),
                             "ref_ids": tok["ref_ids"],
                             "hw_positions": tok["hw_positions"],
                             "n_valid": nv})
        if (b0 // bs) % 20 == 0:
            log(f"[{args.lang}] cache train {b0 + len(chunk)}/{len(train_waves)}"
                f" ({time.time() - t0:.0f}s)")
    n_usable = sum(1 for r in refs if r["usable"])
    flat_tr = torch.cat([f.reshape(-1) for f in feats])
    offs_tr = np.zeros(len(feats) + 1, dtype=np.int64)
    nv_tr = np.zeros(len(feats), dtype=np.int64)
    for i, f in enumerate(feats):
        offs_tr[i + 1] = offs_tr[i] + f.shape[0] * afg.D_DEC
        nv_tr[i] = f.shape[0]
    np.savez(cache_dir / "features_train.npz", feats=flat_tr.numpy(),
                        offsets=offs_tr, n_valid=nv_tr)
    np.savez(cache_dir / "hdec_train.npz",
                        feats=np.concatenate(h_flat) if h_flat else
                        np.zeros(0, dtype=np.float16),
                        offsets=np.asarray(h_offs, dtype=np.int64),
                        tdec=np.asarray(h_tdec, dtype=np.int64))
    write_json(cache_dir / "refs_train.json", refs)
    log(f"[{args.lang}] train items: {len(refs)} ({n_usable} usable for module "
        f"training), {time.time() - t0:.0f}s")

    # ---- TTS isolated renders (projector positives) ----
    vocab = read_json(cfg_l["vocab"])
    train_block, gate_block, e2e_block = block_words(vocab, lang)
    train_pool = sorted(set(train_block) | set(vocab["distractors"]))
    tts_root = cfg_l["tts_root"]
    clips = []
    n_words = 0
    for w in train_pool:
        if args.limit_tts_words and n_words >= args.limit_tts_words:
            break
        got = False
        for v in cfg_l["voices"]:
            m = sorted(tts_root.glob(f"{voice_prefix(v)}__{w}__*.npy"))
            if m:
                clips.append((w, m[0]))
                got = True
        if got:
            n_words += 1
    tts_waves = [np.load(p).astype(np.float32).reshape(-1) for _, p in clips]
    tts_feats = []
    ht_flat, ht_offs, ht_tdec = [], [0], []
    tts_refs_out = []
    t0 = time.time()
    for b0 in range(0, len(tts_waves), bs):
        chunk = tts_waves[b0:b0 + bs]
        try:
            inputs = processor(audio=chunk, sampling_rate=16000, padding=True,
                               return_tensors="pt").to(device)
        except (TypeError, ValueError):
            inputs = processor(raw_speech=chunk, sampling_rate=16000,
                               padding=True, return_tensors="pt").to(device)
        feat = inputs["input_features"].to(asr.model.dtype)
        if feat.shape[-1] < 3000:
            feat = F.pad(feat, (0, 3000 - feat.shape[-1]))
        with torch.no_grad():
            eo = asr.model.model.encoder(input_features=feat).last_hidden_state
            for r in range(len(chunk)):
                w = clips[b0 + r][0]
                dur = float(len(chunk[r])) / 16000.0
                nv = valid_frames(dur)
                tts_feats.append(eo[r, :nv].float().cpu())
                # TTS pseudo-item for module training: the isolated word
                # rendering IS the hotword utterance (ref = word tokens,
                # every position hotword-aligned).
                ids = word_subword_ids(tokenizer, w)
                if not ids:
                    tts_refs_out.append(None)
                    continue
                dec_input = prompt + ids + [afg.EOS_ID]
                dec_ids = torch.tensor([dec_input], dtype=torch.long,
                                       device=device)
                do = asr.model.model.decoder(input_ids=dec_ids,
                                             encoder_hidden_states=eo[r:r + 1])
                h = do.last_hidden_state[0].half().cpu()
                ht_flat.append(h.reshape(-1).numpy())
                ht_offs.append(ht_offs[-1] + h.numel())
                ht_tdec.append(h.shape[0])
                tts_refs_out.append({"word": w, "ref_ids": ids,
                                     "hw_positions": list(range(len(ids))),
                                     "hdec_k": len(ht_tdec) - 1})
    flat_tt = torch.cat([f.reshape(-1) for f in tts_feats]) if tts_feats \
        else torch.zeros(0)
    offs_tt = np.zeros(len(tts_feats) + 1, dtype=np.int64)
    nv_tt = np.zeros(len(tts_feats), dtype=np.int64)
    for i, f in enumerate(tts_feats):
        offs_tt[i + 1] = offs_tt[i] + f.shape[0] * afg.D_DEC
        nv_tt[i] = f.shape[0]
    np.savez(cache_dir / "features_tts.npz", feats=flat_tt.numpy(),
             offsets=offs_tt, n_valid=nv_tt)
    np.savez(cache_dir / "features_tts_hdec.npz",
             feats=np.concatenate(ht_flat) if ht_flat
             else np.zeros(0, dtype=np.float16),
             offsets=np.asarray(ht_offs, dtype=np.int64),
             tdec=np.asarray(ht_tdec, dtype=np.int64))
    write_json(cache_dir / "tts_refs.json", tts_refs_out)
    tts_pairs = [{"word": w, "feat_idx": i, "span": None}
                 for i, (w, _) in enumerate(clips)]
    write_json(cache_dir / "tts_pairs.json", tts_pairs)
    n_pseudo = sum(1 for r in tts_refs_out if r is not None)
    log(f"[{args.lang}] TTS clips: {len(clips)} ({n_pseudo} pseudo-items, "
        f"{time.time() - t0:.0f}s)")

    # ---- e2e pos/anti features ----
    for set_name in ("e2e_pos", "e2e_anti"):
        waves, _items = load_items(args.lang, set_name)
        if args.limit_e2e:
            waves = waves[:args.limit_e2e]
        enc = []
        t0 = time.time()
        for b0 in range(0, len(waves), bs):
            chunk = [np.asarray(w, dtype=np.float32) for w in waves[b0:b0 + bs]]
            try:
                inputs = processor(audio=chunk, sampling_rate=16000,
                                   padding=True, return_tensors="pt").to(device)
            except (TypeError, ValueError):
                inputs = processor(raw_speech=chunk, sampling_rate=16000,
                                   padding=True, return_tensors="pt").to(device)
            feat = inputs["input_features"].to(asr.model.dtype)
            if feat.shape[-1] < 3000:
                feat = F.pad(feat, (0, 3000 - feat.shape[-1]))
            with torch.no_grad():
                eo = asr.model.model.encoder(input_features=feat).last_hidden_state
            for r in range(len(chunk)):
                dur = float(len(chunk[r]) ) / 16000.0
                nv = valid_frames(dur)
                enc.append(eo[r, :nv].float().cpu())
        fl = torch.cat([f.reshape(-1) for f in enc]) if enc else torch.zeros(0)
        of = np.zeros(len(enc) + 1, dtype=np.int64)
        nvv = np.zeros(len(enc), dtype=np.int64)
        for i, f in enumerate(enc):
            of[i + 1] = of[i] + f.shape[0] * afg.D_DEC
            nvv[i] = f.shape[0]
        np.savez(cache_dir / f"features_{set_name}.npz",
                            feats=fl.numpy(), offsets=of, n_valid=nvv)
        log(f"[{args.lang}] {set_name} features: {len(enc)} "
            f"({time.time() - t0:.0f}s)")
    write_json(cache_dir / "manifest.json", {
        "lang": args.lang, "n_train": len(refs), "n_train_usable": n_usable,
        "n_tts": len(clips), "train_pool": train_pool,
        "groups": {"train": len(feats), "tts": len(tts_feats)},
    })
    return 0


# --------------------------------------------------------------------------
# Pair building (shared by trainproj / taucal)
# --------------------------------------------------------------------------

def build_pairs(args, lang: str) -> tuple[list[dict], list[dict], list[str],
                                          dict]:
    """Assemble contrastive pairs + word holdout + global distractor pool.

    Returns:
        (train_pairs, val_pairs, allowed_words, group_offsets).
    """
    cfg_l = LANG_CFG[lang]
    cache_dir = af_dir(lang) / "cache"
    manifest = read_json(cache_dir / "manifest.json")
    offs = {"train": 0, "tts": manifest["groups"]["train"]}
    vocab = read_json(cfg_l["vocab"])
    train_block, gate_block, e2e_block = block_words(vocab, lang)
    held_out = set(gate_block) | set(e2e_block)
    # Allowed positive words: train pool + nm variants of train-block words,
    # never gate/e2e block words (word-list isolation).
    allowed = set(train_block) | set(vocab["distractors"])
    nm_var = vocab.get("nm_variants", {})
    for w, variants in nm_var.items():
        if w in set(train_block):
            allowed |= {v for v in variants if v not in held_out}
    allowed = sorted(allowed - held_out)

    feats_train_n = manifest["groups"]["train"]
    pairs = []
    tts_pairs = read_json(cache_dir / "tts_pairs.json")
    for p in tts_pairs:
        pairs.append({"group": "tts", "feat_idx": offs["tts"] + p["feat_idx"],
                      "word": p["word"], "span": None})
    refs = read_json(cache_dir / "refs_train.json")
    _waves, train_items = load_items(lang, "train")
    if args.limit_train:
        train_items = train_items[:args.limit_train]
    seg_dur = seg_durations_for(lang)
    n_span = 0
    for i, it in enumerate(train_items):
        if i >= len(refs):
            break
        occ = (it.get("meta") or {}).get("per_occurrence") or []
        spans = [(o.get("word"), o.get("start_s"), o.get("end_s"))
                 for o in occ if o.get("word") and o.get("start_s") is not None]
        if not spans and it.get("inserted") and it.get("pos_span_s"):
            spans = [(it["word"], it["pos_span_s"][0], it["pos_span_s"][1])]
        for w, s0, s1 in spans:
            if w in allowed:
                pairs.append({"group": "train", "feat_idx": i, "word": w,
                              "span": (float(s0), float(s1))})
                n_span += 1
    # Word-level 90/10 holdout over the allowed pool.
    rng = np.random.default_rng(AfgConfig().seed)
    pool_sorted = sorted(allowed)
    n_val = max(1, len(pool_sorted) // 10)
    val_words = set(rng.choice(pool_sorted, size=n_val, replace=False).tolist())
    train_pairs = [p for p in pairs if p["word"] not in val_words]
    val_pairs = [p for p in pairs if p["word"] in val_words]
    return train_pairs, val_pairs, allowed, offs


def load_combined_feats(args, lang: str, offs: dict) -> list[torch.Tensor]:
    """Concatenate cached feature groups in manifest order."""
    cache_dir = af_dir(lang) / "cache"
    f_train = load_features(cache_dir / "features_train.npz")
    f_tts = load_features(cache_dir / "features_tts.npz")
    return f_train + f_tts


# --------------------------------------------------------------------------
# Stage: trainproj
# --------------------------------------------------------------------------

def stage_trainproj(args) -> int:
    """Contrastive training of the acoustic/text projectors."""
    lang = LANG_CFG[args.lang]["lang"]
    device, _ = get_device()
    set_seed(AfgConfig().seed)
    asr = load_asr(device)
    tokenizer = asr.processor.tokenizer
    embed = asr.model.model.decoder.embed_tokens
    out = af_dir(args.lang)
    train_pairs, val_pairs, allowed, offs = build_pairs(args, args.lang)
    afg._GLOBAL_POOL = allowed
    feats = load_combined_feats(args, args.lang, offs)
    cfg = AfgConfig(seed=AfgConfig().seed)
    if args.epochs:
        cfg.proj_epochs = args.epochs
    proj_a = CrossModalProjector(afg.D_DEC, cfg).to(device)
    proj_t = CrossModalProjector(afg.D_DEC, cfg).to(device)
    log(f"[{args.lang}] trainproj: {len(train_pairs)} pairs "
        f"({len(val_pairs)} val), pool={len(allowed)}")
    hist = train_projectors(train_pairs, feats, proj_a, proj_t, embed,
                            tokenizer, cfg, device, val_pairs=val_pairs,
                            log=log)
    save_checkpoint(out / "checkpoints" / "projector.pt", cfg, proj_a, proj_t,
                    None, {"lang": args.lang, "stage": "trainproj",
                           "n_pairs": len(train_pairs),
                           "n_val": len(val_pairs), "history": hist["history"]})
    log(f"[{args.lang}] trainproj done in {hist['elapsed_s']:.0f}s")
    return 0


# --------------------------------------------------------------------------
# Stage: taucal
# --------------------------------------------------------------------------

def stage_taucal(args) -> int:
    """Calibrate tau (Whisper 50 fps frames) by retrieval AUC on TRAIN."""
    lang = LANG_CFG[args.lang]["lang"]
    device, _ = get_device()
    set_seed(AfgConfig().seed)
    asr = load_asr(device)
    tokenizer = asr.processor.tokenizer
    embed = asr.model.model.decoder.embed_tokens
    out = af_dir(args.lang)
    train_pairs, val_pairs, allowed, offs = build_pairs(args, args.lang)
    afg._GLOBAL_POOL = allowed
    feats = load_combined_feats(args, args.lang, offs)
    cfg, proj_a, proj_t, _, meta = load_checkpoint(
        out / "checkpoints" / "projector.pt", device, with_module=False)
    # Calibrate on VAL pairs (word-level holdout): deployment-matched scoring
    # on UNSEEN words. In-sample (train-pair) AUC saturates at 1.0 once the
    # projector fits, which degenerates the tau selection to the grid minimum.
    rng = np.random.default_rng(cfg.seed)
    idx = rng.permutation(len(val_pairs))[:min(300, len(val_pairs))]
    cal = [val_pairs[i] for i in idx]
    log(f"[{args.lang}] taucal on {len(cal)} held-out-WORD TRAIN pairs")
    res = calibrate_tau(cal, feats, proj_a, proj_t, embed, tokenizer, device,
                        log=log)
    write_json(out / "taucal.json", res)
    cfg.tau = res["tau"]
    meta = dict(meta)
    meta["taucal"] = res
    save_checkpoint(out / "checkpoints" / "projector.pt", cfg, proj_a, proj_t,
                    None, meta)
    log(f"[{args.lang}] tau={res['tau']} (AUC={res['auc']:.4f})")
    return 0


# --------------------------------------------------------------------------
# Stage: trainmod
# --------------------------------------------------------------------------

def stage_trainmod(args) -> int:
    """Train the HotwordBiasModule (backbone + projectors frozen)."""
    lang = LANG_CFG[args.lang]["lang"]
    device, _ = get_device()
    set_seed(AfgConfig().seed)
    asr = load_asr(device)
    tokenizer = asr.processor.tokenizer
    embed = asr.model.model.decoder.embed_tokens
    out = af_dir(args.lang)
    cache_dir = out / "cache"
    _tp, _vp, allowed, _offs = build_pairs(args, args.lang)
    afg._GLOBAL_POOL = allowed
    cfg, proj_a, proj_t, _, meta = load_checkpoint(
        out / "checkpoints" / "projector.pt", device, with_module=False)
    if args.epochs:
        cfg.module_epochs = args.epochs
    feats = load_features(cache_dir / "features_train.npz")
    refs = read_json(cache_dir / "refs_train.json")
    hb = np.load(cache_dir / "hdec_train.npz")
    usable = [i for i, r in enumerate(refs) if r["usable"]]
    hdecs = [torch.from_numpy(hb["feats"][hb["offsets"][k]:hb["offsets"][k + 1]])
             .reshape(-1, afg.D_DEC).float()
             for k in range(len(usable))]
    # offsets index the usable-sequence (hdec npz stored per usable item)
    ref_cache = [{"ref_ids": refs[i]["ref_ids"],
                  "hw_positions": refs[i]["hw_positions"]} for i in usable]
    items = [{"word": refs[i]["word"]} for i in usable]
    feats_mod = [feats[i] for i in usable]
    # TTS pseudo-items: isolated renderings of pool words (ref = the word's
    # tokens, every position hotword-aligned). Expands module-training
    # hotword-vocabulary coverage (train-block + distractor words) without
    # touching gate/e2e targets -- the bias-generation pathway must learn
    # word-agnostic (subword-compositional) mapping to transfer to unseen
    # e2e-block words (diagnosed: train-word-only training left the learned
    # bias ineffective on e2e words).
    tts_feats = load_features(cache_dir / "features_tts.npz")
    tb = np.load(cache_dir / "features_tts_hdec.npz")
    tts_refs = read_json(cache_dir / "tts_refs.json")
    n_pseudo = 0
    for k, ref in enumerate(tts_refs):
        if ref is None:
            continue
        kk = ref["hdec_k"]
        items.append({"word": ref["word"]})
        feats_mod.append(tts_feats[k])
        hdecs.append(torch.from_numpy(
            tb["feats"][tb["offsets"][kk]:tb["offsets"][kk + 1]])
            .reshape(-1, afg.D_DEC).float())
        ref_cache.append({"ref_ids": ref["ref_ids"],
                          "hw_positions": ref["hw_positions"]})
        n_pseudo += 1
    module = HotwordBiasModule(cfg).to(device)
    log(f"[{args.lang}] trainmod: {len(items)} items ({n_pseudo} TTS "
        f"pseudo), tau={cfg.tau}, pool={len(allowed)}")
    hist = train_module(items, feats_mod, proj_a, proj_t, embed, tokenizer,
                        hdecs, ref_cache, module, cfg, device, allowed,
                        log=log)
    save_checkpoint(out / "checkpoints" / "checkpoint.pt", cfg, proj_a, proj_t,
                    module, {"lang": args.lang, "stage": "trainmod",
                             "n_items": len(items), "history": hist["history"],
                             "prev_meta": meta})
    log(f"[{args.lang}] trainmod done in {hist['elapsed_s']:.0f}s")
    return 0


# --------------------------------------------------------------------------
# Shared inference helpers
# --------------------------------------------------------------------------

def load_full(args):
    """Load checkpoint + ASR + tokenizer for inference stages."""
    device, _ = get_device()
    out = af_dir(args.lang)
    cfg, proj_a, proj_t, module, meta = load_checkpoint(
        out / "checkpoints" / "checkpoint.pt", device, with_module=True)
    asr = load_asr(device)
    return device, cfg, proj_a, proj_t, module, meta, asr


def e2e_features(args, lang: str, set_name: str) -> list[torch.Tensor]:
    """Cached e2e encoder features for one set."""
    return load_features(af_dir(args.lang) / "cache" /
                         f"features_{set_name}.npz")


def build_mask_fn(asr, lang: str):
    """Word -> fused bias-mask token ids (harness convention per language)."""
    bare_only = LANG_CFG[lang]["mask_bare_only"]
    cache: dict[str, list[int]] = {}

    def fn(word: str) -> list[int]:
        if word not in cache:
            cache[word] = asr.words_to_token_ids([word], bare_only=bare_only)[word]
        return cache[word]
    return fn


def car_topk_for_item(a: torch.Tensor, cands: list[str], tix: TextEmbeddingIndex,
                      tau: int, k: int, device) -> tuple[list[str], list[float], list[int]]:
    """CAR top-K words + sorted scores + full descending order for one item.

    Args:
        a: (T, d) projected acoustic frames.
        cands: Candidate words (the item's bias list).
        tix: Text embedding index.
        tau: Receptive field in frames.
        k: Top-K count.
        device: Compute device.

    Returns:
        (topk_words, scores_in_sorted_order, order_indices).
    """
    if not cands:
        return [], [], []
    embs, lens = tix.batch(cands, device)
    with torch.no_grad():
        sc = car_scores(a, embs, lens, tau)
    order = torch.argsort(sc, descending=True, stable=True).tolist()
    topk = [cands[i] for i in order[:min(k, len(cands))]]
    return topk, [float(sc[i]) for i in order], order


# --------------------------------------------------------------------------
# Stage: score
# --------------------------------------------------------------------------

def stage_score(args) -> int:
    """CAR top-K retrieval per (seed, N, set) on the harness bias lists."""
    lang = LANG_CFG[args.lang]["lang"]
    device, cfg, proj_a, proj_t, module, meta, asr = load_full(args)
    tokenizer = asr.processor.tokenizer
    embed = asr.model.model.decoder.embed_tokens
    tix = TextEmbeddingIndex(embed, proj_t, tokenizer)
    vocab = read_json(LANG_CFG[args.lang]["vocab"])
    out = af_dir(args.lang)
    score_dir = out / "car"
    score_dir.mkdir(parents=True, exist_ok=True)
    from run_e2e import build_bias_lists
    if args.lang == "zh":
        from run_v2_zh import build_bias_lists_zh as blf
    else:
        blf = build_bias_lists

    for set_name, root_key in (("e2e_pos", "pos"), ("e2e_anti", "anti")):
        waves, items = load_items(args.lang, set_name)
        if args.limit_e2e:
            items = items[:args.limit_e2e]
        feats = e2e_features(args, args.lang, set_name)[:len(items)]
        a_list = [l2n(proj_a(f.to(device))) for f in feats]
        for seed in args.seeds:
            for n in args.n_sweep:
                path = score_dir / f"car_topk_{args.lang}_s{seed}_n{n}_{root_key}.json"
                if path.exists() and not args.no_cache:
                    continue
                s = seed if root_key == "pos" else seed + 7919
                bias = blf(items, effective_vocab(vocab, n), n, seed=s)
                topks, ranks, recalls = [], [], []
                for i, bl in enumerate(bias):
                    topk, _sc, order = car_topk_for_item(a_list[i], bl, tix,
                                                         cfg.tau, cfg.top_k,
                                                         device)
                    topks.append(topk)
                    true_w = items[i].get("word")
                    if root_key == "pos" and true_w and true_w in bl:
                        rank = order.index(bl.index(true_w))
                        ranks.append(rank)
                        recalls.append(1.0 if rank < cfg.top_k else 0.0)
                blob = {"topk": topks, "true_ranks": ranks,
                        "retrieval_recall_at_k": float(np.mean(recalls))
                        if recalls else None, "n": n, "seed": seed,
                        "set": root_key, "tau": cfg.tau, "k": cfg.top_k}
                write_json(path, blob)
                if recalls:
                    log(f"[{args.lang}] score s{seed} n{n} {root_key}: "
                        f"retr@{cfg.top_k}={blob['retrieval_recall_at_k']:.3f}")
    return 0


# --------------------------------------------------------------------------
# Stage: e2e
# --------------------------------------------------------------------------

def subset_for(n_bias: int, n_pos: int, n_anti: int) -> tuple[int, int]:
    """(pos, anti) eval counts for a bias-list size (harness SUBSETS)."""
    if n_bias in SUBSETS:
        k_pos, k_anti = SUBSETS[n_bias]
        return min(k_pos, n_pos), min(k_anti, n_anti)
    return n_pos, n_anti


def build_refs(args, lang: str):
    """Corrected pos references (+ zh spans) and anti references."""
    import pivot_protocol as pp
    import zh_lang
    cfg_l = LANG_CFG[lang]
    pos_waves, pos_items = load_items(lang, "e2e_pos")
    anti_waves, anti_items = load_items(lang, "e2e_anti")
    if args.limit_e2e:
        pos_waves, pos_items = pos_waves[:args.limit_e2e], pos_items[:args.limit_e2e]
        anti_waves, anti_items = anti_waves[:args.limit_e2e], anti_items[:args.limit_e2e]
    seg_dur = seg_durations_for(lang)
    if lang == "en":
        pos_refs = [pp.build_spoken_reference(it, seg_dur,
                                              audio_dur_s=float(len(w)) / 16000.0)
                    for it, w in zip(pos_items, pos_waves)]
        pos_spans = [None] * len(pos_refs)
        anti_refs = None  # filled by caller with tokenize_words
    else:
        pairs = [zh_lang.build_spoken_reference_zh(it, seg_dur,
                                                   audio_dur_s=float(len(w)) / 16000.0)
                 for it, w in zip(pos_items, pos_waves)]
        pos_refs = [r for r, _ in pairs]
        pos_spans = [s for _, s in pairs]
        anti_refs = None
    return pos_waves, pos_items, anti_waves, anti_items, pos_refs, pos_spans


def stage_e2e(args) -> int:
    """Decode + evaluate the AFG arm per (seed, N); v2-schema results."""
    import zh_lang
    from whisper_asr import tokenize_words
    lang = LANG_CFG[args.lang]["lang"]
    device, cfg, proj_a, proj_t, module, meta, asr = load_full(args)
    tokenizer = asr.processor.tokenizer
    embed = asr.model.model.decoder.embed_tokens
    tix = TextEmbeddingIndex(embed, proj_t, tokenizer)
    mask_fn = build_mask_fn(asr, args.lang)
    alpha_path = af_dir(args.lang) / "alpha.json"
    alpha = read_json(alpha_path)["alpha"] if alpha_path.exists() else 1.0
    vocab = read_json(LANG_CFG[args.lang]["vocab"])
    out = af_dir(args.lang)
    score_dir = out / "car"
    tokenize_fn = zh_lang.tokenize_zh if args.lang == "zh" else tokenize_words
    pos_waves, pos_items, anti_waves, anti_items, pos_refs, pos_spans = \
        build_refs(args, lang)
    if args.lang == "en":
        anti_refs = [tokenize_words(it["text"]) for it in anti_items]
    else:
        anti_refs = [zh_lang.tokenize_zh(it["text"]) for it in anti_items]
    from run_e2e import build_bias_lists
    if args.lang == "zh":
        from run_v2_zh import build_bias_lists_zh as blf
    else:
        blf = build_bias_lists
    if args.lang == "zh":
        from run_v2_zh import evaluate_block_zh
    else:
        from run_pivot_e2e import evaluate_block

    a_pos_feats = e2e_features(args, args.lang, "e2e_pos")
    a_anti_feats = e2e_features(args, args.lang, "e2e_anti")
    a_pos_all = [l2n(proj_a(f.to(device))) for f in a_pos_feats]
    a_anti_all = [l2n(proj_a(f.to(device))) for f in a_anti_feats]

    for seed in args.seeds:
        res_path = out / f"afgb_results_s{seed}__{LANG_CFG[args.lang]['tag']}.json"
        results = read_json(res_path) if res_path.exists() and not args.no_cache \
            else {"meta": {}, "seed_results": {}}
        results["meta"] = {"lang": args.lang, "method": "afgbias_whisper",
                           "seed": seed, "alpha": alpha, "tau": cfg.tau,
                           "k": cfg.top_k,
                           "n_sweep": sorted(set(results["meta"].get("n_sweep", []))
                                             | set(args.n_sweep))}
        for n in args.n_sweep:
            k_pos, k_anti = subset_for(n, len(pos_items), len(anti_items))
            vocab_n = effective_vocab(vocab, n)
            bias_pos = blf(pos_items[:k_pos], vocab_n, n, seed=seed)[:k_pos]
            bias_anti = blf(anti_items[:k_anti], vocab_n, n,
                            seed=seed + 7919)[:k_anti]
            topk_pos = read_json(score_dir /
                                 f"car_topk_{args.lang}_s{seed}_n{n}_pos.json")["topk"][:k_pos]
            topk_anti = read_json(score_dir /
                                  f"car_topk_{args.lang}_s{seed}_n{n}_anti.json")["topk"][:k_anti]
            # states
            states_pos = [build_item_state(module, a_pos_all[i],
                                           topk_pos[i], tix, mask_fn, device)
                          for i in range(k_pos)]
            states_anti = [build_item_state(module, a_anti_all[i],
                                            topk_anti[i], tix, mask_fn, device)
                           for i in range(k_anti)]
            hyps_pos, t_pos, diag_pos = transcribe_afgbias(
                asr.model, asr.processor, tokenizer,
                pos_waves[:k_pos], states_pos, alpha, module, lang=lang,
                tokenize_fn=tokenize_fn, device=device)
            hyps_anti, t_anti, diag_anti = transcribe_afgbias(
                asr.model, asr.processor, tokenizer,
                anti_waves[:k_anti], states_anti, alpha, module, lang=lang,
                tokenize_fn=tokenize_fn, device=device)
            if diag_pos["mismatch_batches"] or diag_anti["mismatch_batches"]:
                log(f"[{args.lang}] WARNING hook/processor mismatch: "
                    f"{diag_pos} {diag_anti}")
            if args.lang == "zh":
                block = evaluate_block_zh(
                    "afgbias_whisper", pos_refs[:k_pos], pos_spans[:k_pos],
                    hyps_pos, pos_items[:k_pos], bias_pos, topk_pos,
                    anti_refs[:k_anti], hyps_anti, anti_items[:k_anti],
                    bias_anti, topk_anti)
            else:
                block = evaluate_block(
                    "afgbias_whisper", pos_refs[:k_pos], hyps_pos,
                    pos_items[:k_pos], bias_pos, topk_pos,
                    anti_refs[:k_anti], hyps_anti, anti_items[:k_anti],
                    bias_anti, topk_anti)
            results["seed_results"][str(n)] = {"afgbias_whisper": block}
            log(f"[{args.lang}] e2e s{seed} n{n}: recall="
                f"{block.get('hotword_recall'):.3f} fa="
                f"{block.get('anti_false_accept'):.3f} "
                f"({'cer' if args.lang == 'zh' else 'wer'}="
                f"{block.get('overall_cer', block.get('overall_wer')):.3f}) "
                f"[{t_pos + t_anti:.0f}s]")
        save_json_safe(results, res_path)
    return 0


def save_json_safe(obj, path: Path) -> None:
    """write_json with parent mkdir."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, obj)


# --------------------------------------------------------------------------
# Stage: alpha
# --------------------------------------------------------------------------

def stage_alpha(args) -> int:
    """Select the fusion scale alpha on the harness subset criterion."""
    import zh_lang
    from whisper_asr import tokenize_words
    lang = LANG_CFG[args.lang]["lang"]
    device, cfg, proj_a, proj_t, module, meta, asr = load_full(args)
    tokenizer = asr.processor.tokenizer
    embed = asr.model.model.decoder.embed_tokens
    tix = TextEmbeddingIndex(embed, proj_t, tokenizer)
    mask_fn = build_mask_fn(asr, args.lang)
    vocab = read_json(LANG_CFG[args.lang]["vocab"])
    out = af_dir(args.lang)
    pos_waves, pos_items, anti_waves, anti_items, pos_refs, pos_spans = \
        build_refs(args, lang)
    import zh_lang as zl
    tokenize_fn = zl.tokenize_zh if args.lang == "zh" else tokenize_words
    if args.lang == "zh":
        from run_v2_zh import build_bias_lists_zh as blf
        anti_refs = [zl.tokenize_zh(it["text"]) for it in anti_items]
    else:
        from run_e2e import build_bias_lists as blf
        anti_refs = [tokenize_words(it["text"]) for it in anti_items]
    from run_pivot_e2e import evaluate_block
    from run_v2_zh import evaluate_block_zh

    seed = SEEDS[0]
    n_pos = min(ALPHA_N_POS, len(pos_items))
    n_anti = min(ALPHA_N_ANTI, len(anti_items))
    bias_pos = blf(pos_items[:n_pos], vocab, ALPHA_N_BIAS, seed=seed)
    bias_anti = blf(anti_items[:n_anti], vocab, ALPHA_N_BIAS,
                    seed=seed + 7919)
    pos_feats = e2e_features(args, args.lang, "e2e_pos")
    anti_feats = e2e_features(args, args.lang, "e2e_anti")
    a_pos = [l2n(proj_a(f.to(device))) for f in pos_feats[:n_pos]]
    a_anti = [l2n(proj_a(f.to(device))) for f in anti_feats[:n_anti]]

    def topks(a_list, biases):
        outs = []
        for i, bl in enumerate(biases):
            tk, _sc, _order = car_topk_for_item(a_list[i], bl, tix, cfg.tau,
                                                cfg.top_k, device)
            outs.append(tk)
        return outs

    tk_pos = topks(a_pos, bias_pos)
    tk_anti = topks(a_anti, bias_anti)
    states_pos = [build_item_state(module, a_pos[i], tk_pos[i], tix, mask_fn,
                                   device) for i in range(n_pos)]
    states_anti = [build_item_state(module, a_anti[i], tk_anti[i], tix, mask_fn,
                                    device) for i in range(n_anti)]
    grid = ALPHA_GRID
    table = []
    best = None
    for alpha in grid:
        hyps_pos, _, _ = transcribe_afgbias(asr.model, asr.processor, tokenizer,
                                            pos_waves[:n_pos], states_pos,
                                            alpha, module, lang=lang,
                                            tokenize_fn=tokenize_fn,
                                            device=device)
        hyps_anti, _, _ = transcribe_afgbias(asr.model, asr.processor, tokenizer,
                                             anti_waves[:n_anti],
                                             states_anti, alpha, module,
                                             lang=lang, tokenize_fn=tokenize_fn,
                                             device=device)
        if args.lang == "zh":
            block = evaluate_block_zh("afgbias_whisper", pos_refs[:n_pos],
                                      pos_spans[:n_pos], hyps_pos,
                                      pos_items[:n_pos], bias_pos, tk_pos,
                                      anti_refs[:n_anti], hyps_anti,
                                      anti_items[:n_anti], bias_anti,
                                      tk_anti)
        else:
            block = evaluate_block("afgbias_whisper", pos_refs[:n_pos],
                                   hyps_pos, pos_items[:n_pos], bias_pos,
                                   tk_pos, anti_refs[:n_anti], hyps_anti,
                                   anti_items[:n_anti], bias_anti,
                                   tk_anti)
        crit = block["hotword_f1"] - block["anti_false_accept"]
        table.append({"alpha": alpha, "f1": block["hotword_f1"],
                      "anti_fa": block["anti_false_accept"], "criterion": crit})
        log(f"[{args.lang}] alpha={alpha}: F1={block['hotword_f1']:.3f} "
            f"anti_fa={block['anti_false_accept']:.3f} crit={crit:.3f}")
        if best is None or crit > best[1]:
            best = (alpha, crit)
    write_json(out / "alpha.json", {"alpha": best[0], "grid": list(grid),
                                    "table": table, "lang": args.lang})
    log(f"[{args.lang}] alpha*={best[0]}")
    return 0


# --------------------------------------------------------------------------
# Stage: analyze
# --------------------------------------------------------------------------

def stage_analyze(args) -> int:
    """Merge AFG results with the existing v2 / v2zh arms -> comparison."""
    lang = args.lang
    out = af_dir(lang)
    if lang == "en":
        v2_dir = OUT_DIR / "v2_core"
        tag = "v2"
    else:
        v2_dir = OUT_DIR / "v2_ws3_bilingual"
        tag = "v2zh"
    arms_order = ["no_gate", "always_boost", "car_word_gate", "car_utt_gate",
                  "jepa_word_gate", "jepa_utt_gate", "afgbias_whisper"]
    rows = []
    for seed in SEEDS:
        v2_path = v2_dir / f"{'v2_results' if lang == 'en' else 'v2zh_results'}_s{seed}__{tag}.json"
        af_path = out / f"afgb_results_s{seed}__{LANG_CFG[lang]['tag']}.json"
        v2 = read_json(v2_path) if v2_path.exists() else {"seed_results": {}}
        afb = read_json(af_path) if af_path.exists() else {"seed_results": {}}
        ns = sorted({int(k) for k in v2.get("seed_results", {})} |
                    {int(k) for k in afb.get("seed_results", {})})
        for n in ns:
            for arm in arms_order:
                blk = (v2.get("seed_results", {}).get(str(n), {}) or {}).get(arm) \
                    or (afb.get("seed_results", {}).get(str(n), {}) or {}).get(arm)
                if not blk:
                    continue
                rows.append({"seed": seed, "n": n, "arm": arm,
                             **{k: blk.get(k) for k in (
                                 "hotword_recall", "hotword_f1",
                                 "anti_false_accept", "overall_wer", "overall_cer",
                                 "b_wer", "b_cer", "u_wer", "u_cer",
                                 "gate_tpr_true", "gate_any_fa_anti")}})
    if not rows:
        log(f"[{lang}] analyze: no results yet")
        return 1
    # mean +- std over seeds per (n, arm)
    import csv
    summary: dict[tuple, dict] = {}
    for r in rows:
        key = (r["n"], r["arm"])
        summary.setdefault(key, []).append(r)
    with open(out / f"comparison_{lang}.csv", "w", newline="") as f:
        wcsv = csv.writer(f)
        cols = ["n", "arm", "hotword_recall", "hotword_f1",
                "anti_false_accept", "overall_wer", "overall_cer", "b_wer",
                "b_cer", "u_wer", "u_cer", "gate_tpr_true", "n_seeds"]
        wcsv.writerow(cols)
        for (n, arm), rs in sorted(summary.items()):
            row = [n, arm]
            for c in cols[2:-1]:
                vals = [r[c] for r in rs if isinstance(r.get(c), (int, float))]
                row.append(f"{np.mean(vals):.3f}±{np.std(vals):.3f}"
                           if vals else "")
            row.append(len(rs))
            wcsv.writerow(row)
    lines = [f"# AFG-Bias (Whisper) vs JEPA-Bias comparison -- {lang}", ""]
    lines.append("| N | arm | recall | F1 | anti-FA | WER/CER | b | u | gate_tpr |")
    lines.append("|---|-----|--------|----|----------|---------|---|---|-----------|")
    for (n, arm), rs in sorted(summary.items()):
        def m(c):
            vals = [r[c] for r in rs if isinstance(r.get(c), (int, float))]
            return f"{np.mean(vals):.3f}" if vals else "--"
        wer = m("overall_wer") if m("overall_wer") != "--" else m("overall_cer")
        b = m("b_wer") if m("b_wer") != "--" else m("b_cer")
        u = m("u_wer") if m("u_wer") != "--" else m("u_cer")
        lines.append(f"| {n} | {arm} | {m('hotword_recall')} | {m('hotword_f1')}"
                     f" | {m('anti_false_accept')} | {wer} | {b} | {u} "
                     f"| {m('gate_tpr_true')} |")
    (out / f"comparison_{lang}.md").write_text("\n".join(lines) + "\n")
    log(f"[{lang}] analyze: wrote comparison_{lang}.md/.csv ({len(rows)} rows)")
    return 0


# --------------------------------------------------------------------------
# Stage: smoke
# --------------------------------------------------------------------------

def stage_smoke(args) -> int:
    """Bounded end-to-end plumbing check (tiny limits, 1-2 epochs)."""
    global _SMOKE
    _SMOKE = True
    args.limit_train = args.limit_train or 60
    args.limit_tts_words = args.limit_tts_words or 8
    args.limit_e2e = args.limit_e2e or 24
    args.epochs = args.epochs or 2
    args.seeds = (SEEDS[0],)
    args.n_sweep = (100,)
    args.no_cache = True
    for st in (stage_cache, stage_trainproj, stage_taucal, stage_trainmod,
               stage_alpha, stage_score, stage_e2e):
        rc = st(args)
        if rc != 0:
            return rc
    log("[smoke] OK")
    return 0


# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", choices=("en", "zh"), default="en")
    ap.add_argument("--stage", default="all",
                    choices=("cache", "train", "trainproj", "taucal",
                             "trainmod", "alpha", "score", "e2e", "analyze",
                             "smoke", "all"))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--n-sweep", nargs="+", type=int, default=None)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-tts-words", type=int, default=0)
    ap.add_argument("--limit-e2e", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--smoke-isolate", action="store_true",
                    help="redirect outputs to the smoke subdir (stage-level "
                         "smoke runs without re-running the whole chain)")
    args = ap.parse_args()
    global _SMOKE
    if args.smoke_isolate:
        _SMOKE = True
    if args.n_sweep is None:
        args.n_sweep = list(LANG_CFG[args.lang]["n_sweep"])
    if args.stage == "all":
        for st in (stage_cache, None, stage_score, stage_e2e, stage_analyze):
            if st is None:
                for sub in (stage_trainproj, stage_taucal, stage_trainmod,
                            stage_alpha):
                    rc = sub(args)
                    if rc != 0:
                        return rc
                continue
            rc = st(args)
            if rc != 0:
                return rc
        return 0
    if args.stage == "train":
        for sub in (stage_trainproj, stage_taucal, stage_trainmod,
                    stage_alpha):
            rc = sub(args)
            if rc != 0:
                return rc
        return 0
    if args.stage == "smoke":
        return stage_smoke(args)
    fn = {"cache": stage_cache, "trainproj": stage_trainproj,
          "taucal": stage_taucal, "trainmod": stage_trainmod,
          "alpha": stage_alpha, "score": stage_score, "e2e": stage_e2e,
          "analyze": stage_analyze}[args.stage]
    return fn(args)


if __name__ == "__main__":
    raise SystemExit(main())