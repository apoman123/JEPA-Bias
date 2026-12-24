"""Run the SCALED faithful AFG-Bias (Whisper) baseline on the EN harness.

English side of the V2.2 pivot: reproduce the AFG-Bias METHOD (Interspeech
2026 wu26i) on English by RETRAINING the same language-agnostic mechanism
(CAR Eq.1-2 + HotwordBiasModule gating + sparse-mask logits fusion, reused
from ``afgbias_whisper.py``) on ENGLISH data at scale, then evaluate on OUR
LibriSpeech rare5k EN harness (N-sweep + anti-FA), mirroring run_v2_core.py.

Difference vs the superseded ``run_afgbias_baseline.py --lang en`` (prior
~1.3-2.3k-word train vocab, recall-inert): the training hotword vocabulary is
expanded to the full rare-domain pool (``train_vocab_en_scale.json``, ~4.7k
words, all pre-rendered in piper_cache) and the in-context insertion set is
regenerated over it (``inserted_en_scale/train``), directly attacking the
diagnosed data-scale bottleneck. Eval protocol / bias lists / seeds / metrics
are IDENTICAL to run_v2_core.py so the comparison is apples-to-apples.

Backbone: frozen Whisper-large-v3 (EN-capable, verified WER~1.25% on dev).
Arm name: ``afgbias_en``. Outputs: ``outputs/experiments/afgbias_en/``.

Stages (``--stage``): cache / trainproj / taucal / trainmod / alpha / score /
e2e / analyze / smoke / all / train (=trainproj+taucal+trainmod+alpha).
"""
from __future__ import annotations

import argparse
import json
import os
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
ALPHA_N_BIAS = 100
ALPHA_N_POS, ALPHA_N_ANTI = 30, 15
SUBSETS = {500: (250, 200), 1000: (150, 100), 2000: (100, 100)}
ARM = "afgbias_en"
TAG = "afgen"
N_SWEEP = (0, 100, 500, 1000, 2000)

SCALE_DIR = DATA_DIR / "inserted_en_scale"
TRAIN_VOCAB_PATH = DATA_DIR / "vocab" / "train_vocab_en_scale.json"
VOCAB_PATH = DATA_DIR / "vocab" / "vocab.json"
PIPER_CACHE = DATA_DIR / "piper_cache"
VOICES = ["piper:en_US-lessac-high", "piper:en_US-ryan-medium",
          "piper:en_US-amy-medium", "piper:en_US-danny-low"]
OUT_ROOT = OUT_DIR / "afgbias_en"
_SMOKE = False


def out_dir() -> Path:
    base = OUT_ROOT / "smoke" if _SMOKE else OUT_ROOT
    base.mkdir(parents=True, exist_ok=True)
    return base


def voice_prefix(voice: str) -> str:
    return voice.split("piper:")[-1].replace("-", "_")


def effective_vocab(vocab: dict, n_bias: int) -> dict:
    base = len(vocab["core"]) + len(vocab["distractors"])
    if n_bias > base and vocab.get("rare_pool"):
        import ws2_arms
        return ws2_arms.extend_pool(vocab)
    return vocab


def load_asr(device):
    """Load the frozen Whisper-large-v3 backbone.

    Model dir defaults to ``<repo>/models/whisper-large-v3``; override with
    env ``JEPA_WHISPER_DIR`` for other machines (e.g. nano4:
    /work/apoman123/models/whisper-large-v3 — see experiments/slurm/).
    """
    from whisper_asr import WhisperASR
    model_dir = Path(os.environ.get(
        "JEPA_WHISPER_DIR", str(REPO_ROOT / "models" / "whisper-large-v3")))
    return WhisperASR(model_dir, device=device)


def load_features(path: Path) -> list[torch.Tensor]:
    blob = np.load(path)
    flat, offs, nv = blob["feats"], blob["offsets"], blob["n_valid"]
    return [torch.from_numpy(flat[offs[i]:offs[i + 1]]).reshape(-1, afg.D_DEC)
            .float() for i in range(len(nv))]


def load_train_items():
    import scoring
    return scoring.load_set("train", root=SCALE_DIR)


def load_e2e_items(name: str):
    import scoring
    return scoring.load_set(name)


def seg_durations_en() -> dict:
    import pivot_protocol as pp
    return pp.load_seg_durations(DATA_DIR, "test")


def build_mask_fn(asr):
    cache: dict[str, list[int]] = {}

    def fn(word: str) -> list[int]:
        if word not in cache:
            cache[word] = asr.words_to_token_ids([word], bare_only=False)[word]
        return cache[word]
    return fn


def car_topk_for_item(a, cands, tix, tau, k, device):
    if not cands:
        return [], [], []
    embs, lens = tix.batch(cands, device)
    with torch.no_grad():
        sc = car_scores(a, embs, lens, tau)
    order = torch.argsort(sc, descending=True, stable=True).tolist()
    topk = [cands[i] for i in order[:min(k, len(cands))]]
    return topk, [float(sc[i]) for i in order], order


def subset_for(n_bias: int, n_pos: int, n_anti: int) -> tuple[int, int]:
    if n_bias in SUBSETS:
        k_pos, k_anti = SUBSETS[n_bias]
        return min(k_pos, n_pos), min(k_anti, n_anti)
    return n_pos, n_anti


# --------------------------------------------------------------------------
# Stage: cache
# --------------------------------------------------------------------------

def _encode_chunk(asr, processor, device, chunk):
    try:
        inputs = processor(audio=chunk, sampling_rate=16000, padding=True,
                           return_tensors="pt").to(device)
    except (TypeError, ValueError):
        inputs = processor(raw_speech=chunk, sampling_rate=16000, padding=True,
                           return_tensors="pt").to(device)
    feat = inputs["input_features"].to(asr.model.dtype)
    if feat.shape[-1] < 3000:
        feat = F.pad(feat, (0, 3000 - feat.shape[-1]))
    with torch.no_grad():
        return asr.model.model.encoder(input_features=feat).last_hidden_state


def _save_feat_group(path: Path, feats: list[torch.Tensor]) -> None:
    flat = torch.cat([f.reshape(-1) for f in feats]) if feats else torch.zeros(0)
    offs = np.zeros(len(feats) + 1, dtype=np.int64)
    nv = np.zeros(len(feats), dtype=np.int64)
    for i, f in enumerate(feats):
        offs[i + 1] = offs[i] + f.shape[0] * afg.D_DEC
        nv[i] = f.shape[0]
    np.savez(path, feats=flat.numpy(), offsets=offs, n_valid=nv)


def stage_cache(args) -> int:
    device, gpu = get_device()
    set_seed(AfgConfig().seed)
    log(f"[en-scale] device: {gpu}")
    asr = load_asr(device)
    processor, tokenizer = asr.processor, asr.processor.tokenizer
    cache_dir = out_dir() / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if ((cache_dir / "manifest.json").exists()
            and (cache_dir / "features_tts_hdec.npz").exists()
            and (cache_dir / "tts_refs.json").exists() and not args.no_cache):
        log("[en-scale] cache present -- skipping (--no-cache to redo)")
        return 0
    train_vocab = read_json(TRAIN_VOCAB_PATH)["words"]
    prompt = decoder_prompt_ids(tokenizer, "en")
    seg_dur = seg_durations_en()
    bs = args.batch

    # ---- in-context train items: encoder feats + TF decoder hidden states ----
    train_waves, train_items = load_train_items()
    if args.limit_train:
        train_waves, train_items = train_waves[:args.limit_train], \
            train_items[:args.limit_train]
    feats, refs = [], []
    h_flat, h_offs, h_tdec = [], [0], []
    t0 = time.time()
    for b0 in range(0, len(train_waves), bs):
        chunk = [np.asarray(w, dtype=np.float32) for w in train_waves[b0:b0 + bs]]
        chunk_items = train_items[b0:b0 + len(chunk)]
        eo = _encode_chunk(asr, processor, device, chunk)
        with torch.no_grad():
            for r, it in enumerate(chunk_items):
                dur = float(len(chunk[r])) / 16000.0
                nv = valid_frames(dur)
                feats.append(eo[r, :nv].float().cpu())
                ref = build_training_reference("en", it, tokenizer, seg_dur)
                tok = tokenize_reference("en", ref, tokenizer) if ref else None
                if tok is None:
                    refs.append({"usable": False})
                    continue
                dec_input = prompt + tok["ref_ids"] + [afg.EOS_ID]
                dec_ids = torch.tensor([dec_input], dtype=torch.long, device=device)
                do = asr.model.model.decoder(input_ids=dec_ids,
                                             encoder_hidden_states=eo[r:r + 1])
                h = do.last_hidden_state[0].half().cpu()
                h_flat.append(h.reshape(-1).numpy())
                h_offs.append(h_offs[-1] + h.numel())
                h_tdec.append(h.shape[0])
                refs.append({"usable": True, "word": it.get("word"),
                             "ref_ids": tok["ref_ids"],
                             "hw_positions": tok["hw_positions"], "n_valid": nv})
        if (b0 // bs) % 20 == 0:
            log(f"[en-scale] cache train {b0 + len(chunk)}/{len(train_waves)} "
                f"({time.time() - t0:.0f}s)")
    n_usable = sum(1 for r in refs if r["usable"])
    _save_feat_group(cache_dir / "features_train.npz", feats)
    np.savez(cache_dir / "hdec_train.npz",
             feats=np.concatenate(h_flat) if h_flat else np.zeros(0, dtype=np.float16),
             offsets=np.asarray(h_offs, dtype=np.int64),
             tdec=np.asarray(h_tdec, dtype=np.int64))
    write_json(cache_dir / "refs_train.json", refs)
    log(f"[en-scale] train items: {len(refs)} ({n_usable} usable), "
        f"{time.time() - t0:.0f}s")

    # ---- TTS isolated pseudo-items (EXPANDED vocab; up to 1 clip/word/voice) ----
    clips = []
    vocab_for_tts = train_vocab
    if args.limit_tts_words:
        vocab_for_tts = train_vocab[:args.limit_tts_words]
    for w in vocab_for_tts:
        for v in VOICES:
            m = sorted(PIPER_CACHE.glob(f"{voice_prefix(v)}__{w.lower()}__*.npy"))
            if m:
                clips.append((w, m[0]))
    tts_waves = [np.load(p).astype(np.float32).reshape(-1) for _, p in clips]
    tts_feats, ht_flat, ht_offs, ht_tdec, tts_refs_out = [], [], [0], [], []
    t0 = time.time()
    for b0 in range(0, len(tts_waves), bs):
        chunk = tts_waves[b0:b0 + bs]
        eo = _encode_chunk(asr, processor, device, chunk)
        with torch.no_grad():
            for r in range(len(chunk)):
                w = clips[b0 + r][0]
                dur = float(len(chunk[r])) / 16000.0
                nv = valid_frames(dur)
                tts_feats.append(eo[r, :nv].float().cpu())
                ids = word_subword_ids(tokenizer, w)
                if not ids:
                    tts_refs_out.append(None)
                    continue
                dec_input = prompt + ids + [afg.EOS_ID]
                dec_ids = torch.tensor([dec_input], dtype=torch.long, device=device)
                do = asr.model.model.decoder(input_ids=dec_ids,
                                             encoder_hidden_states=eo[r:r + 1])
                h = do.last_hidden_state[0].half().cpu()
                ht_flat.append(h.reshape(-1).numpy())
                ht_offs.append(ht_offs[-1] + h.numel())
                ht_tdec.append(h.shape[0])
                tts_refs_out.append({"word": w, "ref_ids": ids,
                                     "hw_positions": list(range(len(ids))),
                                     "hdec_k": len(ht_tdec) - 1})
        if (b0 // bs) % 40 == 0:
            log(f"[en-scale] cache tts {b0 + len(chunk)}/{len(tts_waves)} "
                f"({time.time() - t0:.0f}s)")
    _save_feat_group(cache_dir / "features_tts.npz", tts_feats)
    np.savez(cache_dir / "features_tts_hdec.npz",
             feats=np.concatenate(ht_flat) if ht_flat else np.zeros(0, dtype=np.float16),
             offsets=np.asarray(ht_offs, dtype=np.int64),
             tdec=np.asarray(ht_tdec, dtype=np.int64))
    write_json(cache_dir / "tts_refs.json", tts_refs_out)
    write_json(cache_dir / "tts_pairs.json",
               [{"word": w, "feat_idx": i, "span": None} for i, (w, _) in enumerate(clips)])
    n_pseudo = sum(1 for r in tts_refs_out if r is not None)
    log(f"[en-scale] TTS clips: {len(clips)} ({n_pseudo} pseudo, "
        f"{len(train_vocab)} words), {time.time() - t0:.0f}s")

    # ---- e2e pos/anti features (shared eval sets) ----
    for set_name in ("e2e_pos", "e2e_anti"):
        waves, items = load_e2e_items(set_name)
        if args.limit_e2e:
            waves = waves[:args.limit_e2e]
        enc, t0 = [], time.time()
        for b0 in range(0, len(waves), bs):
            chunk = [np.asarray(w, dtype=np.float32) for w in waves[b0:b0 + bs]]
            eo = _encode_chunk(asr, processor, device, chunk)
            for r in range(len(chunk)):
                dur = float(len(chunk[r])) / 16000.0
                enc.append(eo[r, :valid_frames(dur)].float().cpu())
        _save_feat_group(cache_dir / f"features_{set_name}.npz", enc)
        log(f"[en-scale] {set_name} features: {len(enc)} ({time.time() - t0:.0f}s)")
    write_json(cache_dir / "manifest.json", {
        "lang": "en", "scale": True, "n_train": len(refs),
        "n_train_usable": n_usable, "n_tts": len(clips),
        "train_vocab_n": len(train_vocab),
        "groups": {"train": len(feats), "tts": len(tts_feats)},
    })
    return 0


# --------------------------------------------------------------------------
# Pair building
# --------------------------------------------------------------------------

def build_pairs(args):
    cache_dir = out_dir() / "cache"
    manifest = read_json(cache_dir / "manifest.json")
    offs = {"train": 0, "tts": manifest["groups"]["train"]}
    allowed = sorted(set(read_json(TRAIN_VOCAB_PATH)["words"]))
    allowed_set = set(allowed)
    pairs = []
    for p in read_json(cache_dir / "tts_pairs.json"):
        pairs.append({"group": "tts", "feat_idx": offs["tts"] + p["feat_idx"],
                      "word": p["word"], "span": None})
    _waves, train_items = load_train_items()
    if args.limit_train:
        train_items = train_items[:args.limit_train]
    n_span = 0
    for i, it in enumerate(train_items):
        occ = (it.get("meta") or {}).get("per_occurrence") or []
        spans = [(o.get("word"), o.get("start_s"), o.get("end_s"))
                 for o in occ if o.get("word") and o.get("start_s") is not None]
        if not spans and it.get("inserted") and it.get("pos_span_s"):
            spans = [(it["word"], it["pos_span_s"][0], it["pos_span_s"][1])]
        for w, s0, s1 in spans:
            if w in allowed_set:
                pairs.append({"group": "train", "feat_idx": i, "word": w,
                              "span": (float(s0), float(s1))})
                n_span += 1
    rng = np.random.default_rng(AfgConfig().seed)
    n_val = max(1, len(allowed) // 10)
    val_words = set(rng.choice(allowed, size=n_val, replace=False).tolist())
    train_pairs = [p for p in pairs if p["word"] not in val_words]
    val_pairs = [p for p in pairs if p["word"] in val_words]
    log(f"[en-scale] pairs: {len(train_pairs)} train / {len(val_pairs)} val "
        f"({n_span} in-context spans, pool={len(allowed)})")
    return train_pairs, val_pairs, allowed, offs


def load_combined_feats(args):
    cache_dir = out_dir() / "cache"
    return (load_features(cache_dir / "features_train.npz")
            + load_features(cache_dir / "features_tts.npz"))


# --------------------------------------------------------------------------
# Training stages
# --------------------------------------------------------------------------

def stage_trainproj(args) -> int:
    device, _ = get_device()
    set_seed(AfgConfig().seed)
    asr = load_asr(device)
    tokenizer = asr.processor.tokenizer
    embed = asr.model.model.decoder.embed_tokens
    out = out_dir()
    train_pairs, val_pairs, allowed, _ = build_pairs(args)
    afg._GLOBAL_POOL = allowed
    feats = load_combined_feats(args)
    cfg = AfgConfig(seed=AfgConfig().seed)
    if args.epochs:
        cfg.proj_epochs = args.epochs
    proj_a = CrossModalProjector(afg.D_DEC, cfg).to(device)
    proj_t = CrossModalProjector(afg.D_DEC, cfg).to(device)
    log(f"[en-scale] trainproj: {len(train_pairs)} pairs ({len(val_pairs)} val)")
    hist = train_projectors(train_pairs, feats, proj_a, proj_t, embed,
                            tokenizer, cfg, device, val_pairs=val_pairs, log=log)
    save_checkpoint(out / "checkpoints" / "projector.pt", cfg, proj_a, proj_t,
                    None, {"lang": "en", "scale": True, "stage": "trainproj",
                           "n_pairs": len(train_pairs), "n_val": len(val_pairs),
                           "history": hist["history"]})
    log(f"[en-scale] trainproj done in {hist['elapsed_s']:.0f}s")
    return 0


def stage_taucal(args) -> int:
    device, _ = get_device()
    set_seed(AfgConfig().seed)
    asr = load_asr(device)
    tokenizer = asr.processor.tokenizer
    embed = asr.model.model.decoder.embed_tokens
    out = out_dir()
    _tp, val_pairs, allowed, _ = build_pairs(args)
    afg._GLOBAL_POOL = allowed
    feats = load_combined_feats(args)
    cfg, proj_a, proj_t, _, meta = load_checkpoint(
        out / "checkpoints" / "projector.pt", device, with_module=False)
    rng = np.random.default_rng(cfg.seed)
    idx = rng.permutation(len(val_pairs))[:min(300, len(val_pairs))]
    cal = [val_pairs[i] for i in idx]
    log(f"[en-scale] taucal on {len(cal)} held-out-WORD pairs")
    res = calibrate_tau(cal, feats, proj_a, proj_t, embed, tokenizer, device,
                        log=log)
    write_json(out / "taucal.json", res)
    cfg.tau = res["tau"]
    meta = dict(meta); meta["taucal"] = res
    save_checkpoint(out / "checkpoints" / "projector.pt", cfg, proj_a, proj_t,
                    None, meta)
    log(f"[en-scale] tau={res['tau']} (AUC={res['auc']:.4f})")
    return 0


def stage_trainmod(args) -> int:
    device, _ = get_device()
    set_seed(AfgConfig().seed)
    asr = load_asr(device)
    tokenizer = asr.processor.tokenizer
    embed = asr.model.model.decoder.embed_tokens
    out = out_dir()
    cache_dir = out / "cache"
    _tp, _vp, allowed, _ = build_pairs(args)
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
             .reshape(-1, afg.D_DEC).float() for k in range(len(usable))]
    ref_cache = [{"ref_ids": refs[i]["ref_ids"],
                  "hw_positions": refs[i]["hw_positions"]} for i in usable]
    items = [{"word": refs[i]["word"]} for i in usable]
    feats_mod = [feats[i] for i in usable]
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
    log(f"[en-scale] trainmod: {len(items)} items ({n_pseudo} TTS pseudo), "
        f"tau={cfg.tau}, pool={len(allowed)}")
    hist = train_module(items, feats_mod, proj_a, proj_t, embed, tokenizer,
                        hdecs, ref_cache, module, cfg, device, allowed, log=log)
    save_checkpoint(out / "checkpoints" / "checkpoint.pt", cfg, proj_a, proj_t,
                    module, {"lang": "en", "scale": True, "stage": "trainmod",
                             "n_items": len(items), "history": hist["history"],
                             "prev_meta": meta})
    log(f"[en-scale] trainmod done in {hist['elapsed_s']:.0f}s")
    return 0


# --------------------------------------------------------------------------
# Inference stages
# --------------------------------------------------------------------------

def load_full(args):
    device, _ = get_device()
    out = out_dir()
    cfg, proj_a, proj_t, module, meta = load_checkpoint(
        out / "checkpoints" / "checkpoint.pt", device, with_module=True)
    asr = load_asr(device)
    return device, cfg, proj_a, proj_t, module, meta, asr


def e2e_features(args, set_name: str) -> list[torch.Tensor]:
    return load_features(out_dir() / "cache" / f"features_{set_name}.npz")


def build_refs(args):
    import pivot_protocol as pp
    from whisper_asr import tokenize_words
    pos_waves, pos_items = load_e2e_items("e2e_pos")
    anti_waves, anti_items = load_e2e_items("e2e_anti")
    if args.limit_e2e:
        pos_waves, pos_items = pos_waves[:args.limit_e2e], pos_items[:args.limit_e2e]
        anti_waves, anti_items = anti_waves[:args.limit_e2e], anti_items[:args.limit_e2e]
    seg_dur = seg_durations_en()
    pos_refs = [pp.build_spoken_reference(it, seg_dur,
                                          audio_dur_s=float(len(w)) / 16000.0)
                for it, w in zip(pos_items, pos_waves)]
    pos_spans = [None] * len(pos_refs)
    anti_refs = [tokenize_words(it["text"]) for it in anti_items]
    return pos_waves, pos_items, anti_waves, anti_items, pos_refs, pos_spans, anti_refs


def stage_score(args) -> int:
    device, cfg, proj_a, proj_t, module, meta, asr = load_full(args)
    tokenizer = asr.processor.tokenizer
    embed = asr.model.model.decoder.embed_tokens
    tix = TextEmbeddingIndex(embed, proj_t, tokenizer)
    vocab = read_json(VOCAB_PATH)
    score_dir = out_dir() / "car"
    score_dir.mkdir(parents=True, exist_ok=True)
    from run_e2e import build_bias_lists
    for set_name, root_key in (("e2e_pos", "pos"), ("e2e_anti", "anti")):
        waves, items = load_e2e_items(set_name)
        if args.limit_e2e:
            items = items[:args.limit_e2e]
        feats = e2e_features(args, set_name)[:len(items)]
        a_list = [l2n(proj_a(f.to(device))) for f in feats]
        for seed in args.seeds:
            for n in args.n_sweep:
                path = score_dir / f"car_topk_en_s{seed}_n{n}_{root_key}.json"
                if path.exists() and not args.no_cache:
                    continue
                s = seed if root_key == "pos" else seed + 7919
                bias = build_bias_lists(items, effective_vocab(vocab, n), n, seed=s)
                topks, ranks, recalls = [], [], []
                for i, bl in enumerate(bias):
                    topk, _sc, order = car_topk_for_item(a_list[i], bl, tix,
                                                         cfg.tau, cfg.top_k, device)
                    topks.append(topk)
                    true_w = items[i].get("word")
                    if root_key == "pos" and true_w and true_w in bl:
                        rank = order.index(bl.index(true_w))
                        ranks.append(rank)
                        recalls.append(1.0 if rank < cfg.top_k else 0.0)
                blob = {"topk": topks, "true_ranks": ranks,
                        "retrieval_recall_at_k": float(np.mean(recalls)) if recalls else None,
                        "n": n, "seed": seed, "set": root_key,
                        "tau": cfg.tau, "k": cfg.top_k}
                write_json(path, blob)
                if recalls:
                    log(f"[en-scale] score s{seed} n{n} {root_key}: "
                        f"retr@{cfg.top_k}={blob['retrieval_recall_at_k']:.3f}")
    return 0


def stage_e2e(args) -> int:
    from whisper_asr import tokenize_words
    from run_e2e import build_bias_lists
    from run_pivot_e2e import evaluate_block
    device, cfg, proj_a, proj_t, module, meta, asr = load_full(args)
    tokenizer = asr.processor.tokenizer
    embed = asr.model.model.decoder.embed_tokens
    tix = TextEmbeddingIndex(embed, proj_t, tokenizer)
    mask_fn = build_mask_fn(asr)
    alpha_path = out_dir() / "alpha.json"
    alpha = read_json(alpha_path)["alpha"] if alpha_path.exists() else 1.0
    vocab = read_json(VOCAB_PATH)
    out = out_dir()
    score_dir = out / "car"
    pos_waves, pos_items, anti_waves, anti_items, pos_refs, pos_spans, anti_refs = \
        build_refs(args)
    a_pos_all = [l2n(proj_a(f.to(device))) for f in e2e_features(args, "e2e_pos")]
    a_anti_all = [l2n(proj_a(f.to(device))) for f in e2e_features(args, "e2e_anti")]
    for seed in args.seeds:
        res_path = out / f"{TAG}_results_s{seed}__{TAG}.json"
        results = read_json(res_path) if res_path.exists() and not args.no_cache \
            else {"meta": {}, "seed_results": {}}
        results["meta"] = {"lang": "en", "scale": True, "method": ARM,
                           "seed": seed, "alpha": alpha, "tau": cfg.tau,
                           "k": cfg.top_k,
                           "n_sweep": sorted(set(results["meta"].get("n_sweep", []))
                                             | set(args.n_sweep))}
        for n in args.n_sweep:
            k_pos, k_anti = subset_for(n, len(pos_items), len(anti_items))
            vocab_n = effective_vocab(vocab, n)
            bias_pos = build_bias_lists(pos_items[:k_pos], vocab_n, n, seed=seed)[:k_pos]
            bias_anti = build_bias_lists(anti_items[:k_anti], vocab_n, n,
                                         seed=seed + 7919)[:k_anti]
            topk_pos = read_json(score_dir / f"car_topk_en_s{seed}_n{n}_pos.json")["topk"][:k_pos]
            topk_anti = read_json(score_dir / f"car_topk_en_s{seed}_n{n}_anti.json")["topk"][:k_anti]
            states_pos = [build_item_state(module, a_pos_all[i], topk_pos[i], tix,
                                           mask_fn, device) for i in range(k_pos)]
            states_anti = [build_item_state(module, a_anti_all[i], topk_anti[i],
                                            tix, mask_fn, device) for i in range(k_anti)]
            hyps_pos, t_pos, dp = transcribe_afgbias(
                asr.model, asr.processor, tokenizer, pos_waves[:k_pos],
                states_pos, alpha, module, lang="en", tokenize_fn=tokenize_words,
                device=device)
            hyps_anti, t_anti, da = transcribe_afgbias(
                asr.model, asr.processor, tokenizer, anti_waves[:k_anti],
                states_anti, alpha, module, lang="en", tokenize_fn=tokenize_words,
                device=device)
            if dp["mismatch_batches"] or da["mismatch_batches"]:
                log(f"[en-scale] WARNING hook/processor mismatch: {dp} {da}")
            block = evaluate_block(ARM, pos_refs[:k_pos], hyps_pos,
                                   pos_items[:k_pos], bias_pos, topk_pos,
                                   anti_refs[:k_anti], hyps_anti,
                                   anti_items[:k_anti], bias_anti, topk_anti)
            results["seed_results"][str(n)] = {ARM: block}
            log(f"[en-scale] e2e s{seed} n{n}: recall={block.get('hotword_recall'):.3f} "
                f"fa={block.get('anti_false_accept'):.3f} "
                f"(wer={block.get('overall_wer'):.3f}) [{t_pos + t_anti:.0f}s]")
        write_json(res_path, results)
    return 0


def stage_alpha(args) -> int:
    from whisper_asr import tokenize_words
    from run_e2e import build_bias_lists
    from run_pivot_e2e import evaluate_block
    device, cfg, proj_a, proj_t, module, meta, asr = load_full(args)
    tokenizer = asr.processor.tokenizer
    embed = asr.model.model.decoder.embed_tokens
    tix = TextEmbeddingIndex(embed, proj_t, tokenizer)
    mask_fn = build_mask_fn(asr)
    vocab = read_json(VOCAB_PATH)
    out = out_dir()
    pos_waves, pos_items, anti_waves, anti_items, pos_refs, _ps, anti_refs = \
        build_refs(args)
    n_pos = min(ALPHA_N_POS, len(pos_items))
    n_anti = min(ALPHA_N_ANTI, len(anti_items))
    seed = SEEDS[0]
    bias_pos = build_bias_lists(pos_items[:n_pos], vocab, ALPHA_N_BIAS, seed=seed)
    bias_anti = build_bias_lists(anti_items[:n_anti], vocab, ALPHA_N_BIAS,
                                 seed=seed + 7919)
    a_pos = [l2n(proj_a(f.to(device))) for f in e2e_features(args, "e2e_pos")[:n_pos]]
    a_anti = [l2n(proj_a(f.to(device))) for f in e2e_features(args, "e2e_anti")[:n_anti]]

    def topks(a_list, biases):
        return [car_topk_for_item(a_list[i], biases[i], tix, cfg.tau, cfg.top_k,
                                  device)[0] for i in range(len(biases))]

    tk_pos = topks(a_pos, bias_pos)
    tk_anti = topks(a_anti, bias_anti)
    states_pos = [build_item_state(module, a_pos[i], tk_pos[i], tix, mask_fn, device)
                  for i in range(n_pos)]
    states_anti = [build_item_state(module, a_anti[i], tk_anti[i], tix, mask_fn, device)
                   for i in range(n_anti)]
    table, best = [], None
    for alpha in ALPHA_GRID:
        hyps_pos, _, _ = transcribe_afgbias(asr.model, asr.processor, tokenizer,
                                            pos_waves[:n_pos], states_pos, alpha,
                                            module, lang="en",
                                            tokenize_fn=tokenize_words, device=device)
        hyps_anti, _, _ = transcribe_afgbias(asr.model, asr.processor, tokenizer,
                                             anti_waves[:n_anti], states_anti, alpha,
                                             module, lang="en",
                                             tokenize_fn=tokenize_words, device=device)
        block = evaluate_block(ARM, pos_refs[:n_pos], hyps_pos, pos_items[:n_pos],
                               bias_pos, tk_pos, anti_refs[:n_anti], hyps_anti,
                               anti_items[:n_anti], bias_anti, tk_anti)
        crit = block["hotword_f1"] - block["anti_false_accept"]
        table.append({"alpha": alpha, "f1": block["hotword_f1"],
                      "anti_fa": block["anti_false_accept"], "criterion": crit})
        log(f"[en-scale] alpha={alpha}: F1={block['hotword_f1']:.3f} "
            f"anti_fa={block['anti_false_accept']:.3f} crit={crit:.3f}")
        if best is None or crit > best[1]:
            best = (alpha, crit)
    write_json(out / "alpha.json", {"alpha": best[0], "grid": list(ALPHA_GRID),
                                    "table": table, "lang": "en"})
    log(f"[en-scale] alpha*={best[0]}")
    return 0


def stage_analyze(args) -> int:
    import csv
    out = out_dir()
    v2_dir = OUT_DIR / "v2_core"
    arms_order = ["no_gate", "always_boost", "car_word_gate", "car_utt_gate",
                  "jepa_word_gate", "jepa_utt_gate", ARM]
    rows = []
    for seed in SEEDS:
        v2 = read_json(v2_dir / f"v2_results_s{seed}__v2.json") \
            if (v2_dir / f"v2_results_s{seed}__v2.json").exists() else {"seed_results": {}}
        afp = out / f"{TAG}_results_s{seed}__{TAG}.json"
        afb = read_json(afp) if afp.exists() else {"seed_results": {}}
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
                                 "hotword_recall", "hotword_f1", "anti_false_accept",
                                 "overall_wer", "b_wer", "u_wer", "gate_tpr_true")}})
    if not rows:
        log("[en-scale] analyze: no results yet")
        return 1
    summary: dict = {}
    for r in rows:
        summary.setdefault((r["n"], r["arm"]), []).append(r)
    cols = ["hotword_recall", "hotword_f1", "anti_false_accept", "overall_wer",
            "b_wer", "u_wer", "gate_tpr_true"]
    with open(out / "comparison_en_scale.csv", "w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["n", "arm"] + cols + ["n_seeds"])
        for (n, arm), rs in sorted(summary.items()):
            row = [n, arm]
            for c in cols:
                vals = [r[c] for r in rs if isinstance(r.get(c), (int, float))]
                row.append(f"{np.mean(vals):.3f}±{np.std(vals):.3f}" if vals else "")
            row.append(len(rs))
            wcsv.writerow(row)
    lines = [f"# AFG-Bias (Whisper, SCALED EN vocab) vs JEPA-Bias -- en", "",
             "| N | arm | recall | F1 | anti-FA | WER | b | u | gate_tpr |",
             "|---|-----|--------|----|---------|-----|---|---|-----------|"]
    for (n, arm), rs in sorted(summary.items()):
        def m(c):
            vals = [r[c] for r in rs if isinstance(r.get(c), (int, float))]
            return f"{np.mean(vals):.3f}" if vals else "--"
        lines.append(f"| {n} | {arm} | {m('hotword_recall')} | {m('hotword_f1')}"
                     f" | {m('anti_false_accept')} | {m('overall_wer')} | {m('b_wer')}"
                     f" | {m('u_wer')} | {m('gate_tpr_true')} |")
    (out / "comparison_en_scale.md").write_text("\n".join(lines) + "\n")
    log(f"[en-scale] analyze: wrote comparison_en_scale.md/.csv ({len(rows)} rows)")
    return 0


def stage_smoke(args) -> int:
    global _SMOKE
    _SMOKE = True
    args.limit_train = args.limit_train or 80
    args.limit_tts_words = args.limit_tts_words or 40
    args.limit_e2e = args.limit_e2e or 24
    args.epochs = args.epochs or 1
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", default="all",
                    choices=("cache", "train", "trainproj", "taucal", "trainmod",
                             "alpha", "score", "e2e", "analyze", "smoke", "all"))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--n-sweep", nargs="+", type=int, default=None)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-tts-words", type=int, default=0)
    ap.add_argument("--limit-e2e", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--smoke-isolate", action="store_true")
    args = ap.parse_args()
    global _SMOKE
    if args.smoke_isolate:
        _SMOKE = True
    if args.n_sweep is None:
        args.n_sweep = list(N_SWEEP)
    if args.stage == "all":
        for st in (stage_cache, None, stage_score, stage_e2e, stage_analyze):
            if st is None:
                for sub in (stage_trainproj, stage_taucal, stage_trainmod, stage_alpha):
                    rc = sub(args)
                    if rc != 0:
                        return rc
                continue
            rc = st(args)
            if rc != 0:
                return rc
        return 0
    if args.stage == "train":
        for sub in (stage_trainproj, stage_taucal, stage_trainmod, stage_alpha):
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