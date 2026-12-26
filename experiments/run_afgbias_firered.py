"""Faithful AFG-Bias reproduction runner: FireRedASR-LLM-L backbone.

Implements the full pipeline of the faithful baseline described in
experiments/afgbias_firered.py (design doc: that module's docstring; the
superseded Whisper adaptation lives in experiments/afgbias_whisper.py +
docs/AFG_BIAS_WHISPER_ADAPTATION.md and is kept for reference only).

Stages (``--stage``):
  smoke     GPU sanity: prompt tokenization, decode 4 AISHELL-1 test wavs,
            teacher-forced hidden-position formula check (lm_head top-1
            agreement with the reference), adapter frame-rate sanity.
  carprobe  Native-adapter-space CAR retrieval probe on SeACo Dev items
            (true hotword vs 20 distractors): retrieval@5 + pairwise AUC
            with the FROZEN backbone (no training needed -- CAR rides the
            paper's native shared space).
  cache     AISHELL-1 TRAIN -> feature shards: adapter frames E_s (fp16),
            teacher-forced Qwen2 hidden states h (fp16), ref token ids,
            cleaned transcripts, durations + distractor span pool.
  train     HotwordModuleFR training from cache shards (L_hw + 0.2 L_gate,
            backbone frozen, inner dim 256, dynamic char-span hotwords).
  eval      SeACo Aishell1-NE dev/test (paper public comparison) + our zh
            harness (inserted_zh e2e pos/anti, N-distractor sweep,
            anti-FA) -- frozen-backbone greedy decode, base vs +AFG arms.
  analyze   Print reproduction table vs the paper's reported levels.
  all       smoke -> carprobe -> cache -> train -> eval -> analyze

Training-data deviation (honest flag): the paper trains on AISHELL-1 +
KeSpeech (~1720 h). KeSpeech is NOT obtainable from this server (official
distribution is Baidu Pan behind a usage agreement; all Hugging Face
mirrors carry test-split only; modelscope.cn unreachable). Fallback:
AISHELL-1 TRAIN split only (~150 h, 120,418 utts) -- ~9% of the paper's
data volume. Reported as deviation #1.

Usage (server, GPU1; GPU0 only if nvidia-smi shows >=50 GB free):
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/tmp/FireRedASR \
        .venv-gpu/bin/python experiments/run_afgbias_firered.py --stage all
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import afgbias_firered as afr
from afgbias_firered import (AfgFRConfig, FireRedBackbone,
                             HotwordBiasModuleFR, LLMHiddenCapture,
                             AfgFRBiasProcessor, QwenTextIndex,
                             clean_ref_text, collate_states,
                             build_item_state, car_scores, l2n,
                             sample_hotword_spans, span_token_positions,
                             save_checkpoint, load_checkpoint)
from common import DATA_DIR, OUT_DIR, log
from jepa_bias.eval.e2e_eval import edit_distance

# Paths default to the original dev-server layout; override via env for
# other machines (e.g. nano4: JEPA_FR_MODEL_DIR=/work/apoman123/models/
# FireRedASR-LLM-L, JEPA_AISH_ROOT=<repo>/data/raw/aishell1/data_aishell,
# JEPA_SEACO_VOCAB=<repo>/data/vocabs/seaco_aishell1 — see
# experiments/slurm/README.md).
MODEL_DIR = Path(os.environ.get(
    "JEPA_FR_MODEL_DIR", "/data/apoman/models/FireRedASR-LLM-L"))
AISH_ROOT = Path(os.environ.get(
    "JEPA_AISH_ROOT",
    "/home/apoman/JEPA-Bias/data/raw/aishell1/data_aishell"))
SEACO_VOCAB = Path(os.environ.get(
    "JEPA_SEACO_VOCAB", "/home/apoman/JEPA-Bias/data/vocabs/seaco_aishell1"))
CACHE_DIR = DATA_DIR / "afgb_fr_cache"
OUT_ROOT = OUT_DIR / "afgbias_firered"
TRAIN_SEEDS = (20261221, 20261222, 20261223)   # harness seeds (zh)
N_SWEEP = (0, 100)                              # harness zh N sweep
ALPHA_GRID = (0.4,)                             # paper value; grid optional
# Decode repetition_penalty (env-overridable, repo convention). Default 3.0 =
# official FireRedASR example default -- the ADOPTED ZH-track decode protocol
# since 2026-12-26 (canonical-basis unification): it suppresses the
# repetition-loop CER explosion from our under-calibrated bias (probe
# 2026-12-26: seaco afg CER 14.0% -> 3.2% at 3.0, recall unchanged; the
# rep1.0 batch>1 loop damage is quantified in bc_probe.json: cer_batch64
# 0.1608 vs cer_batch1 0.0265). The 1.0-era artifacts
# (eval_results_rep1_baseline.json, rep1 cache tags) stay on disk for
# provenance; JEPA_REP_PENALTY=1.0 still reproduces that era exactly.
REP_PENALTY = float(os.environ.get("JEPA_REP_PENALTY", "3.0"))


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_transcript() -> dict[str, str]:
    tr: dict[str, str] = {}
    with open(AISH_ROOT / "transcript" / "aishell_transcript_v0.8.txt",
              encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                tr[parts[0]] = " ".join(parts[1:])
    return tr


def train_wav_list() -> list[tuple[str, str]]:
    """(uttid, wav_path) for the AISHELL-1 TRAIN split (sorted)."""
    out = []
    root = AISH_ROOT / "wav" / "train"
    for sp in sorted(root.iterdir()):
        if not sp.is_dir():
            continue
        for w in sorted(sp.glob("*.wav")):
            out.append((w.stem, str(w)))
    return out


def load_wav(path: str) -> np.ndarray:
    import soundfile as sf
    w, sr = sf.read(path, dtype="float32")
    assert sr == 16000, f"{path}: sr={sr}"
    return w


def waves_to_fbank(backbone: FireRedBackbone,
                   waves: list[np.ndarray]):
    """fbank via the released extractor's in-memory path (no disk I/O)."""
    return backbone.fbank_waves(waves)


def seaco_items(split: str) -> tuple[list[dict], list[str], list[str]]:
    """SeACo Aishell1-NE items: metas, bias hotword list, wav paths.

    References come from the official AISHELL-1 transcript (the dev uttid
    file carries no inline text; the test file does -- use the transcript
    for both for consistency).
    """
    tr = load_transcript()
    root = SEACO_VOCAB / split
    metas = []
    with open(root / "uttid", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            uid, _, text = line.partition(" ")
            metas.append({"uttid": uid,
                          "ref": tr.get(uid) or text.strip()})
    # Paper Table 1 hotword counts (Dev 371 / Test 226) match r1-hotword.txt
    # exactly; hotword.txt (600/400) is the broader SeACo list -> use r1.
    hw_file = root / "r1-hotword.txt"
    if not hw_file.exists():
        hw_file = root / "hotword.txt"
    hw = [w.strip() for w in
          open(hw_file, encoding="utf-8").read().split()
          if w.strip()]
    split_dir = "dev" if split == "dev" else "test"
    wavs = []
    for m in metas:
        uid = m["uttid"]
        sp = uid[6:11]  # BAC009S0724W0121 -> S0724
        p = AISH_ROOT / "wav" / split_dir / sp / f"{uid}.wav"
        if not p.exists():
            # fallback: search
            hits = list((AISH_ROOT / "wav" / split_dir).glob(f"*/{uid}.wav"))
            p = hits[0] if hits else None
        wavs.append(str(p) if p else "")
    return metas, hw, wavs


def harness_items(name: str):
    """(waves, items) from the inserted_zh harness sets (inline loader;
    avoids the heavy scoring/run_v2_zh import chains)."""
    root = DATA_DIR / "inserted_zh"
    blob = np.load(root / f"{name}.npz")
    flat, offsets = blob["waveforms"], blob["offsets"]
    waves = [flat[o:(offsets[i + 1] if i + 1 < len(offsets) else flat.size)]
             for i, o in enumerate(offsets)]
    items = json.loads((root / f"{name}.json").read_text())
    return waves, items


def build_bias_lists_zh_local(items: list[dict], vocab: dict, n_bias: int,
                              seed: int) -> list[list[str]]:
    """Local mirror of run_v2_zh.build_bias_lists_zh (true word first, then
    seeded distractors excluding words present in the utterance text)."""
    import zh_lang
    from jepa_bias.data.hotwords import distractor_sampling
    pool = vocab["core"] + vocab["distractors"]
    out = []
    for i, it in enumerate(items):
        present = set(zh_lang.bias_words_in_text(it.get("text", ""), pool))
        candidates = [w for w in pool if w not in present]
        true_word = it.get("word")
        rng = np.random.default_rng(seed + 1000 * i)
        if true_word and true_word not in present:
            extra = distractor_sampling(
                candidates, max(0, n_bias - 1), exclude={true_word},
                seed=int(rng.integers(1 << 30)),
            )
            out.append([true_word] + extra)
        else:
            out.append(distractor_sampling(candidates, n_bias,
                                           seed=int(rng.integers(1 << 30))))
    return out


def decode_batch(backbone: FireRedBackbone, waves: list[np.ndarray],
                 proc=None, max_new_tokens: int = 0,
                 repetition_penalty: float = REP_PENALTY) -> list[str]:
    """Greedy decode a wave batch (shared prompt -> identical input_ids)."""
    feats, lengths, _ = waves_to_fbank(backbone, waves)
    gen = backbone.generate(feats, lengths,
                            logits_processor=[proc] if proc else None,
                            max_new_tokens=max_new_tokens,
                            repetition_penalty=repetition_penalty)
    return backbone.tokenizer.batch_decode(gen, skip_special_tokens=True)


# --------------------------------------------------------------------------
# Stage: smoke
# --------------------------------------------------------------------------

def stage_smoke(args) -> int:
    device = get_device()
    bb = FireRedBackbone(MODEL_DIR, device)
    log(f"[smoke] vocab={bb.vocab_size} prompt_ids={len(bb.prompt_ids)}")
    tr = load_transcript()
    wavs = sorted((AISH_ROOT / "wav" / "test").glob("*/*.wav"))[:4]
    texts = decode_batch(bb, [load_wav(str(w)) for w in wavs])
    for w, t in zip(wavs, texts):
        log(f"[smoke] {w.stem} REF={tr.get(w.stem, '')[:40]} HYP={t[:60]}")
    # teacher-forced hidden position check: lm_head(h[j]) top-1 vs ref token
    import torch.nn.functional as F
    w0 = load_wav(str(wavs[0]))
    feats, lengths, durs = waves_to_fbank(bb, [w0])
    es = bb.adapter_frames(feats, lengths)[0]
    log(f"[smoke] dur={durs[0]:.2f}s adapter_frames={es.shape[0]} "
        f"(expect ~{durs[0] * afr.ADAPTER_FPS:.0f})")
    ref_clean = clean_ref_text(tr[wavs[0].stem])
    enc = bb.tokenizer(ref_clean, add_special_tokens=False,
                       return_offsets_mapping=True)
    ref_ids = [int(i) for i in enc["input_ids"]]
    h = bb.teacher_force_hidden(es, ref_ids)
    lm_head = bb.model.llm.base_model.model.lm_head
    agree = 0
    with torch.no_grad():
        for j, tid in enumerate(ref_ids):
            logits = lm_head(h[j].to(device, bb.dtype).unsqueeze(0))[0]
            if int(logits.argmax().item()) == tid:
                agree += 1
    log(f"[smoke] TF top-1 agreement {agree}/{len(ref_ids)} "
        f"({agree / max(1, len(ref_ids)):.2f}) -- position formula check")
    return 0 if agree / max(1, len(ref_ids)) > 0.5 else 1


# --------------------------------------------------------------------------
# Stage: carprobe (native-space CAR retrieval, frozen backbone)
# --------------------------------------------------------------------------

def stage_carprobe(args) -> int:
    device = get_device()
    cfg = AfgFRConfig()
    bb = FireRedBackbone(MODEL_DIR, device)
    tix = QwenTextIndex(bb.model.llm.get_input_embeddings(),
                        bb.tokenizer, device)
    metas, hw, wavs = seaco_items("dev")
    # items whose ref contains >=1 hotword
    idxs = [i for i, m in enumerate(metas)
            if any(w in m["ref"] for w in hw) and wavs[i]]
    rng = random.Random(cfg.seed)
    limit = args.limit or 60
    idxs = idxs[:limit]
    waves = [load_wav(wavs[i]) for i in idxs]
    feats, lengths, _ = waves_to_fbank(bb, waves)
    es_list = bb.adapter_frames(feats, lengths)
    hits5, aucs = [], []
    for k, i in enumerate(idxs):
        ref = metas[i]["ref"]
        present = [w for w in hw if w in ref]
        if not present:
            continue
        true_w = present[0]
        dist = [w for w in rng.sample(hw, min(40, len(hw)))
                if w != true_w][:20]
        cands = [true_w] + dist
        embs, lens = tix.batch(cands)
        sc = car_scores(es_list[k].to(device), embs, lens, cfg.tau)
        topk = torch.topk(sc, cfg.top_k).indices.tolist()
        hits5.append(1.0 if 0 in topk else 0.0)
        s = sc.tolist()
        aucs.append(np.mean([1.0 if s[0] > x else 0.5 if s[0] == x else 0.0
                             for x in s[1:]]))
    log(f"[carprobe] n={len(hits5)} retrieval@5={np.mean(hits5):.3f} "
        f"pairwise AUC={np.mean(aucs):.3f} (tau={cfg.tau}, NATIVE space, "
        f"frozen backbone, NO training)")
    out = OUT_ROOT / "carprobe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n": len(hits5),
                               "retrieval_at_k": float(np.mean(hits5)),
                               "auc": float(np.mean(aucs)),
                               "tau": cfg.tau, "k": cfg.top_k}, indent=1))
    return 0


# --------------------------------------------------------------------------
# Stage: cache (AISHELL-1 TRAIN -> shards)
# --------------------------------------------------------------------------

def stage_cache(args) -> int:
    device = get_device()
    cfg = AfgFRConfig()
    bb = FireRedBackbone(MODEL_DIR, device)
    tr = load_transcript()
    utts = train_wav_list()
    # 2-process sharding (GPU0+GPU1): process k takes utts[k::stride] and
    # writes shard indices k, k+stride, ... with a PER-PROCESS manifest to
    # avoid concurrent-write races on manifest.json.
    stride = max(1, args.shard_stride)
    off = args.shard_offset % stride
    utts = utts[off::stride]
    shard_i = off
    shard_sz = args.shard_size or 10000
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = CACHE_DIR / f"manifest_p{off}.json"
    manifest = (json.loads(manifest_path.read_text())
                if manifest_path.exists() else {"shards": [], "n_utts": 0})
    done = {s["path"] for s in manifest["shards"]}
    t0 = time.time()
    buf = []

    def flush(shard_i: int, buf: list[dict]) -> None:
        path = CACHE_DIR / f"shard_{shard_i:05d}.npz"
        if str(path) in done and not args.no_cache:
            log(f"[cache] shard {shard_i} exists, skip")
            return
        if not buf:
            return
        n = len(buf)
        es_flat = np.concatenate([b["es"].astype(np.float16).reshape(-1)
                                  for b in buf])
        es_off = np.zeros(n + 1, np.int64)
        h_flat = np.concatenate([b["h"].astype(np.float16).reshape(-1)
                                 for b in buf])
        h_off = np.zeros(n + 1, np.int64)
        rid_flat = np.concatenate([np.asarray(b["ref_ids"], np.int32)
                                   for b in buf])
        rid_off = np.zeros(n + 1, np.int64)
        for i, b in enumerate(buf):
            es_off[i + 1] = es_off[i] + b["es"].size
            h_off[i + 1] = h_off[i] + b["h"].size
            rid_off[i + 1] = rid_off[i] + len(b["ref_ids"])
        np.savez(path, es=es_flat, es_off=es_off, h=h_flat, h_off=h_off,
                 rid=rid_flat, rid_off=rid_off,
                 texts=np.asarray([b["text"] for b in buf]),
                 durs=np.asarray([b["dur"] for b in buf], np.float64))
        manifest["shards"].append({"path": str(path), "n": n})
        manifest["n_utts"] = sum(s["n"] for s in manifest["shards"])
        manifest_path.write_text(json.dumps(manifest, indent=1))
        log(f"[cache] shard {shard_i}: {n} utts "
            f"({time.time() - t0:.0f}s elapsed)")

    batch = []
    for uid, path in utts:
        if args.limit and len(buf) + len(batch) >= args.limit:
            break
        text = clean_ref_text(tr.get(uid, ""))
        if len(text) < 4:
            continue
        try:
            w = load_wav(path)
        except Exception:
            continue
        batch.append((uid, w, text))
        if len(batch) >= 16:
            buf, shard_i = _cache_batch(bb, batch, buf, shard_i, shard_sz,
                                        flush, stride)
            batch = []
    if batch:
        buf, shard_i = _cache_batch(bb, batch, buf, shard_i, shard_sz,
                                    flush, stride)
    if buf:
        flush(shard_i, buf)
    # distractor span pool (deviation #5): random char spans from train texts
    # (per-process file; stage_train merges all pools)
    pool_path = CACHE_DIR / f"distractor_pool_p{off}.json"
    if not pool_path.exists() or args.no_cache:
        rng = random.Random(cfg.seed)
        texts = []
        for s in manifest["shards"]:
            blob = np.load(s["path"], allow_pickle=True)
            texts.extend(str(t) for t in blob["texts"])
        pool = []
        tries = 0
        while len(pool) < 20000 and tries < 200000:
            tries += 1
            t = texts[rng.randrange(len(texts))]
            if len(t) < cfg.span_min:
                continue
            ln = rng.randint(cfg.span_min, min(cfg.span_max, len(t)))
            s0 = rng.randrange(0, len(t) - ln + 1)
            span = t[s0:s0 + ln]
            if span not in pool:
                pool.append(span)
        tmp = pool_path.with_suffix(f".p{off}.tmp")
        tmp.write_text(json.dumps(pool, ensure_ascii=False))
        tmp.rename(pool_path)
        log(f"[cache] distractor pool: {len(pool)} spans")
    log(f"[cache] DONE shards={len(manifest['shards'])} "
        f"utts={manifest['n_utts']} ({time.time() - t0:.0f}s)")
    return 0


def _cache_batch(bb: FireRedBackbone, batch: list[tuple[str, np.ndarray, str]],
                 buf: list[dict], shard_i: int, shard_sz: int,
                 flush, stride: int = 1) -> tuple[list[dict], int]:
    """fbank+adapter+teacher-force one wave batch; flush full shards.

    Returns:
        (buf, shard_i) after appending (shards are flushed + reset when
        buf reaches shard_sz).
    """
    waves = [b[1] for b in batch]
    feats, lengths, durs = waves_to_fbank(bb, waves)
    es_list = bb.adapter_frames(feats, lengths)
    for (uid, w, text), es, dur in zip(batch, es_list, durs):
        enc = bb.tokenizer(text, add_special_tokens=False,
                           return_offsets_mapping=True)
        ref_ids = [int(i) for i in enc["input_ids"]]
        if not ref_ids:
            continue
        h = bb.teacher_force_hidden(es, ref_ids)
        buf.append({"uid": uid, "es": es.numpy().astype(np.float16),
                    "h": h.numpy().astype(np.float16),
                    "ref_ids": ref_ids, "text": text, "dur": float(dur)})
        if len(buf) >= shard_sz:
            flush(shard_i, buf)
            shard_i += stride
            buf = []
    return buf, shard_i


# --------------------------------------------------------------------------
# Stage: train
# --------------------------------------------------------------------------

def load_shards(max_items: int | None = None):
    shards = []
    for mf in sorted(CACHE_DIR.glob("manifest_p*.json")):
        shards.extend(json.loads(mf.read_text())["shards"])
    items = []
    for s in shards:
        blob = np.load(s["path"], allow_pickle=True)
        es, eo = blob["es"], blob["es_off"]
        h, ho = blob["h"], blob["h_off"]
        rid, ro = blob["rid"], blob["rid_off"]
        texts, durs = blob["texts"], blob["durs"]
        for i in range(len(eo) - 1):
            items.append({
                # fp16 in RAM (halves memory); cast per batch at train time
                "es": torch.from_numpy(es[eo[i]:eo[i + 1]]
                                       .reshape(-1, afr.ADAPTER_DIM)),
                "h": torch.from_numpy(h[ho[i]:ho[i + 1]]
                                      .reshape(-1, afr.LLM_DIM)),
                "ref_ids": [int(x) for x in rid[ro[i]:ro[i + 1]]],
                "text": str(texts[i]), "dur": float(durs[i]),
            })
            if max_items and len(items) >= max_items:
                return items
    return items


def stage_train(args) -> int:
    device = get_device()
    cfg = AfgFRConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    bb = FireRedBackbone(MODEL_DIR, device)
    tix = QwenTextIndex(bb.model.llm.get_input_embeddings(),
                        bb.tokenizer, device)
    items = load_shards(args.max_items)
    log(f"[train] {len(items)} cached items")
    pool: list[str] = []
    seen_pool: set[str] = set()
    for pf in sorted(CACHE_DIR.glob("distractor_pool_p*.json")):
        for w in json.loads(pf.read_text()):
            if w not in seen_pool:
                seen_pool.add(w)
                pool.append(w)
    if not pool:
        raise SystemExit("no distractor pools found -- run --stage cache first")
    module = HotwordBiasModuleFR(cfg, bb.vocab_size).to(device)
    opt = torch.optim.AdamW(
        [p for p in module.parameters() if p.requires_grad], lr=cfg.module_lr)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    history = []
    rng = random.Random(cfg.seed)
    offset_cache: dict[str, list] = {}
    t0 = time.time()
    n = cfg.module_batch
    epochs = args.epochs or cfg.module_epochs
    for epoch in range(epochs):
        order = list(range(len(items)))
        rng.shuffle(order)
        module.train()
        tot = {"hw": 0.0, "gate": 0.0, "loss": 0.0}
        nb = rh = 0
        for i0 in range(0, len(order), n):
            idxs = order[i0:i0 + n]
            batch = _train_batch(bb, module, items, [items[i] for i in idxs],
                                 idxs, epoch, pool, tix, cfg, device,
                                 offset_cache)
            if batch is None:
                continue
            loss_hw, loss_gate, loss, hits = \
                _train_step(module, batch, opt, cfg, device)
            tot["hw"] += loss_hw
            tot["gate"] += loss_gate
            tot["loss"] += loss
            rh += hits
            nb += 1
        rec = {"epoch": epoch,
               "loss_hw": round(tot["hw"] / max(1, nb), 4),
               "loss_gate": round(tot["gate"] / max(1, nb), 4),
               "loss": round(tot["loss"] / max(1, nb), 4),
               "retrieval_at_k": round(rh / max(1, len(items)), 4),
               "elapsed_s": round(time.time() - t0, 1)}
        history.append(rec)
        log(f"[train] epoch {epoch}: L_hw={rec['loss_hw']} "
            f"L_gate={rec['loss_gate']} retr@{cfg.top_k}="
            f"{rec['retrieval_at_k']} ({rec['elapsed_s']}s)")
        save_checkpoint(OUT_ROOT / "module.pt", cfg, module,
                        {"history": history, "n_items": len(items),
                         "backbone": str(MODEL_DIR)})
    log(f"[train] DONE ({time.time() - t0:.0f}s)")
    return 0


def _train_batch(bb, module, items, batch_items, idxs, epoch, pool, tix,
                 cfg, device, offset_cache: dict | None = None):
    """Collate one training minibatch (CAR retrieval + module inputs)."""
    b = len(batch_items)
    tmax = max(it["es"].shape[0] for it in batch_items)
    a3584 = torch.zeros(b, tmax, afr.ADAPTER_DIM, device=device)
    a_mask = torch.ones(b, tmax, dtype=torch.bool, device=device)
    for r, it in enumerate(batch_items):
        es = it["es"].to(device)
        a3584[r, : es.shape[0]] = es
        a_mask[r, : es.shape[0]] = False
    with torch.no_grad():
        a256 = module.project_acoustic(a3584)
    tdec_max = max(it["h"].shape[0] for it in batch_items)
    h_pad = torch.zeros(b, tdec_max, afr.LLM_DIM, device=device)
    dec_valid = torch.zeros(b, tdec_max, dtype=torch.bool, device=device)
    g_lab = torch.zeros(b, tdec_max, device=device)
    hw_idx = torch.full((b, 16), -1, dtype=torch.long, device=device)
    hw_tgt = torch.full((b, 16), -100, dtype=torch.long, device=device)
    hw_valid = torch.zeros(b, 16, dtype=torch.bool, device=device)
    sub_words: list[list[str]] = []
    sub_lens: list[list[int]] = []
    hits = 0
    for r, (i, it) in enumerate(zip(idxs, batch_items)):
        t = it["h"].shape[0]
        h_pad[r, :t] = it["h"].to(device)
        dec_valid[r, :t] = True
        # dynamic spans (paper §2.4): seeded per item per epoch
        erng = random.Random(cfg.seed + 1000 * epoch + i)
        spans = sample_hotword_spans(list(it["text"]), erng, cfg)
        if not spans:
            # No hotword sampled for this item (paper: 0.25 of items):
            # gate-only contribution (all-zero labels), empty candidate row.
            sub_words.append([])
            sub_lens.append([])
            continue
        chars = list(it["text"])
        words = ["".join(chars[s:e]) for s, e in spans]
        # token positions (overlap rule); tokenizer results cached per text
        if offset_cache is not None and it["text"] in offset_cache:
            offs = offset_cache[it["text"]]
        else:
            enc = bb.tokenizer(it["text"], add_special_tokens=False,
                               return_offsets_mapping=True)
            offs = [tuple(o) for o in enc["offset_mapping"]]
            if offset_cache is not None:
                offset_cache[it["text"]] = offs
        pos = span_token_positions(offs, spans)
        ref_ids = it["ref_ids"]
        for jj, j in enumerate(pos[:16]):
            if j < t:
                hw_idx[r, jj] = j
                hw_tgt[r, jj] = ref_ids[j] if j < len(ref_ids) else -100
                hw_valid[r, jj] = True
        for j in pos:
            if j < t:
                g_lab[r, j] = 1.0
        # candidates: true hotwords + distractors -> CAR top-K
        erng = np.random.default_rng(cfg.seed + 1000 * epoch + i)
        dist = [w for w in erng.choice(len(pool), size=cfg.n_distractors_train * 3,
                                       replace=True).tolist()]
        dist_words = []
        seen = set(words)
        for di in dist:
            w = pool[di]
            if w not in seen and w not in dist_words:
                dist_words.append(w)
            if len(dist_words) >= cfg.n_distractors_train:
                break
        cands = words + dist_words
        with torch.no_grad():
            embs, lens = tix.batch(cands)
            sc = car_scores(it["es"].to(device).float(), embs, lens, cfg.tau)
        topk = torch.topk(sc, min(cfg.top_k, len(cands))).indices.tolist()
        topk_words = [cands[t] for t in topk]
        if any(w in topk_words for w in words):
            hits += 1
            # retrieval-conditional L_hw: only when a true hotword is in top-K
            # (paper does not specify; mirrors the whisper adaptation)
        else:
            hw_valid[r] = False
        sub_words.append(topk_words)
        sub_lens.append([len(tix.ids(w)) or 1 for w in topk_words])
    if not sub_words:
        return None
    lmax_sub = max([1] + [max((len(tix.ids(w)) or 1) for w in sw)
                          for sw in sub_words if sw])
    sub_pad = torch.zeros(b, cfg.top_k, lmax_sub, afr.ADAPTER_DIM,
                          device=device)
    sub_len = torch.zeros(b, cfg.top_k, dtype=torch.long, device=device)
    for r in range(b):
        for c, w in enumerate(sub_words[r][:cfg.top_k]):
            e = tix.get(w)
            if e is None:
                continue
            e = e.to(device)
            sub_pad[r, c, : e.shape[0]] = e
            sub_len[r, c] = e.shape[0]
    return {"a256": a256, "a_mask": a_mask, "h_pad": h_pad,
            "dec_valid": dec_valid, "g_lab": g_lab, "hw_idx": hw_idx,
            "hw_tgt": hw_tgt, "hw_valid": hw_valid, "sub_pad": sub_pad,
            "sub_len": sub_len, "hits": hits, "b": b}


def _train_step(module, batch, opt, cfg, device):
    H = module.encode_hotwords(batch["sub_pad"], batch["sub_len"])
    C = module.enhance(H, batch["a256"], batch["a_mask"])
    c_sum = C.sum(dim=1)
    _, p = module.gate(batch["h_pad"], batch["a256"], batch["a_mask"])
    p = p * batch["dec_valid"].unsqueeze(-1)
    z = module.bias_logits(p, c_sum)  # (B, T, V) dense, pre-mask/pre-ReLU
    flat_valid = batch["hw_valid"].reshape(-1)
    rows = flat_valid.nonzero(as_tuple=True)[0] // 16
    cols = flat_valid.nonzero(as_tuple=True)[0] % 16
    z_hw = z[rows, batch["hw_idx"].reshape(-1)[rows * 16 + cols]]
    tgt = batch["hw_tgt"].reshape(-1)[rows * 16 + cols]
    loss_hw = (F.cross_entropy(z_hw, tgt) if tgt.numel() > 0
               else torch.zeros((), device=device))
    # L_gate: plain token-level BCE (paper Eq. 8: (1/T) sum BCE(p, g))
    p_v = p.squeeze(-1)[batch["dec_valid"]].clamp(1e-6, 1 - 1e-6)
    g_v = batch["g_lab"][batch["dec_valid"]]
    loss_gate = F.binary_cross_entropy(p_v, g_v)
    loss = loss_hw + cfg.lambda_gate * loss_gate
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        [q for q in module.parameters() if q.requires_grad], 1.0)
    opt.step()
    return (loss_hw.item(), loss_gate.item(), loss.item(), batch["hits"])


# --------------------------------------------------------------------------
# Stage: eval
# --------------------------------------------------------------------------

def _metric_block(recalls, f1s, cers, anti_fas, overall_ed, overall_ref,
                  precs: list[float] | None = None,
                  per_item: dict | None = None) -> dict:
    """One arm's aggregate metric block (+ optional per-item export).

    ``precs`` (per-item precision from :func:`zh_lang.zh_hotword_recall_f1`)
    and ``per_item`` (per-item arrays) are ADDITIVE optional exports added
    by the 2026-12-26 canonical-basis unification: downstream fragments
    derive macro precision by exact per-item F1 inversion
    (scripts/final_v23_fill_headline.derive_precision_from_items) and the
    unified ZH numbers script replays arms from caches on CPU -- neither
    is possible from aggregates alone. ``overall_ed``/``overall_ref`` must
    be the REAL pooled edit-distance / reference-length totals (the old
    call sites passed 0/0, pinning ``overall_cer`` at 0.0 -- a placeholder
    bug, fixed 2026-12-26).
    """
    def _m(xs):
        return round(float(np.mean(xs)), 4) if xs else 0.0
    block = {"hotword_recall": _m(recalls), "hotword_f1": _m(f1s),
             "cer": _m(cers), "anti_false_accept": _m(anti_fas),
             "overall_cer": round(overall_ed / max(1, overall_ref), 4)}
    if precs is not None:
        block["hotword_precision"] = _m(precs)
    if per_item is not None:
        block["per_item"] = per_item
    return block


def eval_seaco(args, bb, module, cfg, split: str, alpha: float) -> dict:
    """SeACo Aishell1-NE: base vs +AFG arms; recall/F1/CER."""
    import zh_lang
    metas, hw, wavs = seaco_items(split)
    device = bb.device
    tix = QwenTextIndex(bb.model.llm.get_input_embeddings(),
                        bb.tokenizer, device)
    limit = args.limit_seaco
    if limit:
        metas, hw_list, wavs = metas[:limit], hw, wavs[:limit]
    res = {"split": split, "n": len(metas)}
    for arm in ("base", "afg"):
        recalls, f1s, precs, cers = [], [], [], []
        overall_ed = overall_ref = 0
        t0 = time.time()
        bs = args.batch
        for i0 in range(0, len(metas), bs):
            chunk = list(range(i0, min(i0 + bs, len(metas))))
            waves = [load_wav(wavs[i]) for i in chunk]
            proc = None
            if arm == "afg" and module is not None:
                feats, lengths, _ = waves_to_fbank(bb, waves)
                es_list = bb.adapter_frames(feats, lengths)
                states = []
                for i, es in zip(chunk, es_list):
                    # SeACo protocol: the FULL r1 hotword list is the bias
                    # list per utterance; recall is measured on the words
                    # present in each reference.
                    bl = hw
                    embs, lens = tix.batch(bl)
                    sc = car_scores(es.to(device), embs, lens, cfg.tau)
                    topk = torch.topk(sc, min(cfg.top_k, len(bl))).indices
                    topk_words = [bl[t] for t in topk.tolist()]
                    states.append(build_item_state(module, es, topk_words,
                                                   tix, device))
                coll = collate_states(states, bb.vocab_size, device)
                capture = LLMHiddenCapture(bb._llm_inner)
                proc = AfgFRBiasProcessor(capture, module, coll["a_pad"],
                                          coll["a_mask"], coll["c_sum"],
                                          coll["mask"], alpha)
            texts = decode_batch(bb, waves, proc)
            if proc is not None:
                capture.remove()
                log(f"[eval:{split}:{arm}] hook={capture.n_calls} "
                    f"proc={proc.n_calls} mismatch="
                    f"{abs(capture.n_calls - proc.n_calls)}")
            for i, t in zip(chunk, texts):
                ref = metas[i]["ref"]
                ref_toks = zh_lang.tokenize_zh(ref)
                hyp_toks = zh_lang.tokenize_zh(t)
                # occ detection must match the recall counter: AISHELL refs are
                # space-segmented (v0.8), so a raw `w in ref` substring check
                # misses multi-char hotwords spanning segment boundaries
                # (probe 2026-12-26: 85.4% of hotword occurrences missed, which
                # depressed reported recall). Use the space-stripped tokens.
                occ = [(w, 0.0, 0.0) for w in hw
                       if zh_lang._count_subseq(ref_toks, list(w)) > 0]
                r, p, f1 = zh_lang.zh_hotword_recall_f1(occ, ref_toks,
                                                        hyp_toks, hw)
                recalls.append(r)
                precs.append(p)
                f1s.append(f1)
                cers.append(zh_lang.zh_cer(ref_toks, hyp_toks))
                overall_ed += edit_distance(ref_toks, hyp_toks)
                overall_ref += len(ref_toks)
        res[arm] = _metric_block(recalls, f1s, cers, [], overall_ed,
                                 overall_ref, precs=precs)
        res[arm]["wall_s"] = round(time.time() - t0, 1)
        log(f"[eval:{split}:{arm}] {res[arm]}")
    return res


def _harness_hyp_tokens(texts: list[str]) -> list[list[str]]:
    """Tokenize raw decoded harness hypotheses for the zh metrics.

    ``_decode_harness`` returns RAW decoded strings, but ``zh_hotword_recall_f1``
    / ``_count_subseq`` / ``zh_cer`` expect token LISTS (``tokenize_zh`` output).
    Passing a raw string made ``_count_subseq`` compare a ``str`` slice against a
    list of chars -- always False -- pinning recall & anti_false_accept at 0.0
    and inflating CER with unstripped punctuation/spaces. Tokenize at the metric
    boundary. (fix 2026-12-26, zh track harness arm)
    """
    import zh_lang
    return [zh_lang.tokenize_zh(t) for t in texts]


def _harness_metrics(pos_refs: list[list[str]], pos_hyps: list[list[str]],
                     pos_items: list[dict], bias_pos: list[list[str]],
                     anti_refs: list[list[str]],
                     anti_hyps: list[list[str]],
                     bias_anti: list[list[str]]) -> dict:
    """Metric block for ONE harness arm at the canonical zh boundary.

    Extracted from the ``eval_harness`` sweep/base loops (2026-12-26
    canonical-basis unification) so the AFG harness, ``run_v2_zh``
    and ``run_cbcb_zh`` are provably one metric boundary: same occ
    construction (``pos_span_s``), same :func:`zh_lang.zh_hotword_recall_f1`
    (per-item recall/precision/F1 with bias-list false-insert counting),
    same per-item macro ``zh_cer``, same ``_count_subseq`` anti-FA rule --
    plus a REAL pooled micro ``overall_cer`` (pos+anti ed/ref; the old
    inline loops passed 0/0 -> placeholder 0.0) and a per-item export for
    downstream precision derivation / CPU replay.

    Args:
        pos_refs: Corrected reference token lists (positive set).
        pos_hyps: Hypothesis token lists (positive set, tokenize_zh'd).
        pos_items: Positive-set metas (``word`` / ``pos_span_s``).
        bias_pos: Per-item bias lists (positive set); ``[]`` entries or an
            all-empty pool disable false-insert counting for that item.
        anti_refs: Anti-set reference token lists.
        anti_hyps: Anti-set hypothesis token lists.
        bias_anti: Per-item bias lists (anti set); pass ``[]`` per item
            for a no-bias control arm (FA then 0 by definition).

    Returns:
        Metric block (``_metric_block`` schema + ``per_item`` arrays).
    """
    import zh_lang
    recalls, precs, f1s, cers = [], [], [], []
    pos_ed = pos_ref = 0
    for r, h, it, bl in zip(pos_refs, pos_hyps, pos_items, bias_pos):
        occ = ([(it["word"], it["pos_span_s"][0], it["pos_span_s"][1])]
               if it.get("word") else [])
        rec, p, f1 = zh_lang.zh_hotword_recall_f1(occ, r, h, bl)
        recalls.append(rec)
        precs.append(p)
        f1s.append(f1)
        cers.append(zh_lang.zh_cer(r, h))
        pos_ed += edit_distance(r, h)
        pos_ref += len(r)
    antis, anti_ed, anti_ref = [], 0, 0
    for r, h, bl in zip(anti_refs, anti_hyps, bias_anti):
        if any(zh_lang._count_subseq(h, list(w)) > 0
               and zh_lang._count_subseq(r, list(w)) == 0 for w in bl):
            antis.append(1.0)
        else:
            antis.append(0.0)
        anti_ed += edit_distance(r, h)
        anti_ref += len(r)
    return _metric_block(recalls, f1s, cers, antis,
                         pos_ed + anti_ed, pos_ref + anti_ref,
                         precs=precs,
                         per_item={"recall": recalls, "precision": precs,
                                   "f1": f1s, "cer": cers,
                                   "anti_fa": antis})


def eval_harness(args, bb, module, cfg) -> dict:
    """Our zh dataset: inserted_zh e2e pos/anti, N sweep, anti-FA."""
    import zh_lang
    vocab = json.loads((DATA_DIR / "vocab" / "vocab_zh_nm.json")
                       .read_text())
    pos_waves, pos_items = harness_items("e2e_pos")
    anti_waves, anti_items = harness_items("e2e_anti")
    if args.limit_harness:
        pos_waves, pos_items = pos_waves[:args.limit_harness], \
            pos_items[:args.limit_harness]
        anti_waves, anti_items = anti_waves[:args.limit_harness], \
            anti_items[:args.limit_harness]
    seg_dur = {str(m["id"]): float(m.get("duration_s", 0.0))
               for m in json.loads((DATA_DIR / "segments" /
                                    "aishell_test.json").read_text())}
    device = bb.device
    tix = QwenTextIndex(bb.model.llm.get_input_embeddings(),
                        bb.tokenizer, device)
    out = {"n_pos": len(pos_items), "n_anti": len(anti_items)}
    # base arm (no bias) -- shared across N/seeds. _decode_harness returns RAW
    # strings; _harness_hyp_tokens tokenizes them for the zh metric boundary.
    base_pos_hyps = _harness_hyp_tokens(_decode_harness(
        bb, pos_waves, None, None, cfg, tix, args.batch, "base"))
    base_anti_hyps = _decode_harness(bb, anti_waves, None, None, cfg, tix,
                                     args.batch, "base-anti")
    pos_refs, pos_spans = [], []
    for it, w in zip(pos_items, pos_waves):
        r, s = zh_lang.build_spoken_reference_zh(
            it, seg_dur, audio_dur_s=float(len(w)) / 16000.0)
        pos_refs.append(r)
        pos_spans.append(s)
    anti_refs = [zh_lang.tokenize_zh(it.get("text", ""))
                 for it in anti_items]
    sweep = [(s, n) for s in TRAIN_SEEDS for n in N_SWEEP]
    # paper Fig-4-style scalability points (single seed, large N);
    # 0/100/500/1000/2000 mirrors the JEPA-Bias run_v2_core sweep protocol
    sweep += [(TRAIN_SEEDS[0], n) for n in (500, 1000, 2000)]
    for seed, n_bias in sweep:
            arm = f"afg_n{n_bias}_s{seed}"
            bias_pos = build_bias_lists_zh_local(pos_items, vocab, n_bias,
                                           seed=seed)
            bias_anti = build_bias_lists_zh_local(anti_items, vocab, n_bias,
                                            seed=seed + 7919)
            pos_hyps = _harness_hyp_tokens(_decode_harness(
                bb, pos_waves, bias_pos, module, cfg,
                tix, args.batch, arm, alpha=cfg.alpha))
            anti_hyps = _harness_hyp_tokens(_decode_harness(
                bb, anti_waves, bias_anti, module,
                cfg, tix, args.batch, arm + "-anti",
                alpha=cfg.alpha))
            out[arm] = _harness_metrics(pos_refs, pos_hyps, pos_items,
                                        bias_pos, anti_refs, anti_hyps,
                                        bias_anti)
            log(f"[eval:harness:{arm}] {out[arm]}")
    # base metrics for reference (no bias lists -> anti-FA 0 by definition)
    base_bl_pos = [[it["word"]] if it.get("word") else []
                   for it in pos_items]
    base_bl_anti = [[] for _ in anti_items]
    out["base"] = _harness_metrics(pos_refs, base_pos_hyps, pos_items,
                                   base_bl_pos, anti_refs, base_anti_hyps,
                                   base_bl_anti)
    log(f"[eval:harness:base] {out['base']}")
    return out


def _decode_harness(bb, waves, bias_lists, module, cfg, tix, batch,
                    tag, alpha=0.4):
    """Decode harness waves; optionally with per-item AFG bias fusion."""
    device = bb.device
    texts: list[str] = []
    for i0 in range(0, len(waves), batch):
        chunk = list(range(i0, min(i0 + batch, len(waves))))
        cw = [waves[i] for i in chunk]
        proc = None
        capture = None
        if bias_lists is not None and module is not None:
            feats, lengths, _ = waves_to_fbank(bb, cw)
            es_list = bb.adapter_frames(feats, lengths)
            states = []
            for es, bl in zip(es_list, [bias_lists[i] for i in chunk]):
                embs, lens = tix.batch(bl)
                sc = car_scores(es.to(device), embs, lens, cfg.tau)
                topk = torch.topk(sc, min(cfg.top_k, len(bl))).indices
                topk_words = [bl[t] for t in topk.tolist()]
                states.append(build_item_state(module, es, topk_words, tix,
                                               device))
            coll = collate_states(states, bb.vocab_size, device)
            capture = LLMHiddenCapture(bb._llm_inner)
            proc = AfgFRBiasProcessor(capture, module, coll["a_pad"],
                                      coll["a_mask"], coll["c_sum"],
                                      coll["mask"], alpha)
        texts.extend(decode_batch(bb, cw, proc))
        if capture is not None:
            if abs(capture.n_calls - proc.n_calls) > 0:
                log(f"[warn:{tag}] hook/proc mismatch {capture.n_calls} "
                    f"vs {proc.n_calls}")
            capture.remove()
    return texts


# --------------------------------------------------------------------------
# Stage: analyze
# --------------------------------------------------------------------------

PAPER_LEVELS = {
    "seaco_test_base": {"cer": 1.85, "recall": 71.6, "f1": 83.3},
    "seaco_test_afg": {"cer": 1.91, "recall": 76.4, "f1": 86.5},
    "seaco_dev_base": {"cer": 1.74, "recall": 71.1, "f1": 82.9},
    "seaco_dev_afg": {"cer": 1.57, "recall": 79.4, "f1": 88.3},
}


def stage_analyze(args) -> int:
    path = OUT_ROOT / "eval_results.json"
    if not path.exists():
        log("[analyze] no eval_results.json yet")
        return 1
    res = json.loads(path.read_text())
    print("=" * 78)
    print("AFG-Bias faithful reproduction (FireRedASR-LLM-L) vs paper")
    print("=" * 78)
    for split in ("dev", "test"):
        for arm in ("base", "afg"):
            got = res.get(f"seaco_{split}", {}).get(arm)
            paper = PAPER_LEVELS.get(f"seaco_{split}_{arm}")
            if got and paper:
                print(f"SeACo-{split:4s} {arm:4s} | ours: CER {got['cer']*100:5.2f}% "
                      f"R {got['hotword_recall']*100:5.1f} F1 {got['hotword_f1']*100:5.1f}"
                      f" | paper: CER {paper['cer']:5.2f}% R {paper['recall']:5.1f}"
                      f" F1 {paper['f1']:5.1f}")
    for k, v in res.items():
        if k.startswith("harness"):
            print(f"{k}: {json.dumps(v, ensure_ascii=False)}")
    print("-" * 78)
    print("Deviations: (1) training data AISHELL-1-train only (~150h vs "
          "paper ~1720h; KeSpeech unobtainable); (2) K-aggregation "
          "C_sum+union-mask; (3) per-hotword LSTM; (4) module input "
          "projections trained; (5) transcript-span distractors; "
          "(6) bf16 backbone; (7) Financial/Medical internal sets not "
          "reproducible.")
    return 0


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["smoke", "carprobe", "cache", "train", "eval",
                             "analyze", "all"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--limit-seaco", type=int, default=0)
    ap.add_argument("--limit-harness", type=int, default=0)
    ap.add_argument("--shard-size", type=int, default=10000)
    ap.add_argument("--shard-offset", type=int, default=0)
    ap.add_argument("--shard-stride", type=int, default=1)
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    stages = (["smoke", "carprobe", "cache", "train", "eval", "analyze"]
              if args.stage == "all" else [args.stage])
    rc = 0
    eval_results = {}
    for st in stages:
        log(f"=== stage {st} ===")
        if st == "eval":
            device = get_device()
            cfg, module, meta = load_checkpoint(
                OUT_ROOT / "module.pt",
                vocab_size=_vocab_size(), device=device) \
                if (OUT_ROOT / "module.pt").exists() else (AfgFRConfig(), None, {})
            bb = FireRedBackbone(MODEL_DIR, device)
            if module is None:
                module = HotwordBiasModuleFR(cfg, bb.vocab_size).to(device)
                log("[eval] WARNING: no module checkpoint -- untrained module")
            for split in ("dev", "test"):
                eval_results[f"seaco_{split}"] = eval_seaco(
                    args, bb, module, cfg, split, cfg.alpha)
            eval_results["harness"] = eval_harness(args, bb, module, cfg)
            # Basis provenance stamp (canonical-basis unification
            # 2026-12-26): every eval_results.json must identify the decode
            # basis that produced it -- the four-era ZH split was partly an
            # unstamped-provenance problem (backbone / rep_penalty / batch
            # were invisible in the artifacts).
            try:
                import subprocess
                git_head = subprocess.run(
                    ["git", "-C",
                     str(Path(__file__).resolve().parents[1]),
                     "rev-parse", "--short", "HEAD"],
                    capture_output=True, text=True, timeout=10,
                ).stdout.strip() or None
            except Exception:  # noqa: BLE001 -- provenance must never crash eval
                git_head = None
            eval_results["meta"] = {
                "backbone": str(MODEL_DIR),
                "rep_penalty": REP_PENALTY,
                "batch": args.batch,
                "git_head": git_head,
                "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                             time.gmtime()),
                "protocol": ("inserted_zh e2e_pos/e2e_anti harness; macro "
                             "zh_lang metrics + per_item export; pooled "
                             "micro overall_cer"),
            }
            (OUT_ROOT / "eval_results.json").write_text(
                json.dumps(eval_results, ensure_ascii=False, indent=1))
        elif st == "analyze":
            rc |= stage_analyze(args)
        elif st == "smoke":
            rc |= stage_smoke(args)
        elif st == "carprobe":
            rc |= stage_carprobe(args)
        elif st == "cache":
            rc |= stage_cache(args)
        elif st == "train":
            rc |= stage_train(args)
        if rc:
            break
    return rc


def _vocab_size() -> int:
    """Vocab size without loading the model (tokenizer files only)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR / "Qwen2-7B-Instruct"))
    tok.add_special_tokens({"additional_special_tokens": [afr.DEFAULT_SPEECH_TOKEN]})
    return int(len(tok))


if __name__ == "__main__":
    sys.exit(main())