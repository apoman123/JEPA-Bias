"""WS-B follow-up task 6 -- SPEAKER-INVARIANCE CONTRAST (Agent C).

B's last-and-costliest removal option (§7.2): pull same-text-different-voice
representations together, push different-text apart. B noted the TTS cache
renders each word per voice -- but the ACTUAL train items pair each word
with exactly ONE voice (builder: word = train_words[i % n_words], voice =
VOICES_TRAIN[i % 4], and n_words % 4 == 0 -> deterministic word-voice
pairing; verified 0 words with >=2 voices in both train sets). So same-word
cross-voice pairs must be BUILT, not harvested.

PRE-REGISTERED DESIGN (two-stage; deviation from B's "pairs exist in the
train set" assumption documented):

Stage 0 (--rebuild): rebuild the train set with DECORRELATED voice-word
pairing -- identical rng(777) stream (same crops, same words, same insert
flags, same per-item pipeline seeds), only the voice assignment changes to
VOICES_TRAIN[(i // n_words) % 4] so each word recurs across 2-4 voices.
Renderings come from the existing per-(word, voice) TTS caches (offline);
insertion pipeline per-item speed/SNR/position/RIR perturbation applies as
in the original build. Verified: word/seg/insert-flag identity vs the
original set + same-word-cross-voice pair count > 0. Output:
experiments/data/inserted{,_zh}/train_contrast/ (gitignored data).

Stage 1 (--finetune): ENCODER-ONLY contrast fine-tune from the production
checkpoint on the rebuilt set (inserted items only, batch 64, 1000 steps,
lr 1e-5, seed 20261221):
  - z_i = mean-pooled final-layer clean states over the candidate window;
  - PULL: in-batch same-word different-voice pairs, margin cosine
    loss max(0, 0.8 - cos(z_i, z_j));
  - PUSH: sampled different-word in-batch pairs (2x batch), margin loss
    max(0, cos - 0.3);
  - total = pull + push (weights 1.0); only encoder params trained.
  Rationale for two-stage: batch-8 production protocol cannot supply
  in-batch same-word pairs (300 words); Stage 2 then retrains the verifier
  with the production recipe from this encoder init (the --pretrained-
  encoder init-axis pattern already used by the ws4 ladder), on the
  ORIGINAL production train set -> comparable to the production baseline.

Stage 2 (documented commands, run after Stage 1):
    EN: CUDA_VISIBLE_DEVICES=1 $PY experiments/train_verifier_exp.py \
        --pretrained-encoder outputs/experiments/wsb_contrast_en_s1/encoder.pt \
        --disc-head --include-negatives --lam-disc 1.0 \
        --output-dir outputs/experiments/verifier_wsb_contrast_en_s2
    ZH: same via train_verifier_zh.py -> verifier_wsb_contrast_zh_s2
  Eval: gate2 (trainer) + d3 extract + quick battery -> speaker/content
  deltas vs the production baseline battery.

Criteria (B's retrain criteria): gate metrics not degraded (disc p-vs-rest
>= baseline - 0.01), nuisance suppressed (speaker probe drop >= 0.15 on
>=1 primary metric), content retained (presence probe drop <= 0.02).
Honest negative results reportable.

GPU gating: same rules as wsb_followup_grl.py (refuse >=60GB used or
pretrain_encoder in ps).

Usage (server):
    $PY experiments/wsb_followup_contrast.py --rebuild --lang en
    CUDA_VISIBLE_DEVICES=1 $PY experiments/wsb_followup_contrast.py \
        --finetune --lang en --base-ckpt outputs/experiments/verifier_p1_improved/checkpoint.pt
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import scoring
import wsb_followup_common as W
from common import DATA_DIR, SAMPLE_RATE, SEGMENT_SECONDS, log

RUN_SEED = W.RUN_SEED
HOP = W.HOP


# --------------------------------------------------------------------------
# Stage 0: dataset rebuild with decorrelated voice-word pairing
# --------------------------------------------------------------------------

def rebuild(lang: str) -> dict:
    """Rebuild the train set with voice = VOICES[(i // n_words) % 4]."""
    import build_experiment_data as BED

    if lang == "en":
        from tts_backend import make_backend

        vocab = common.read_json(DATA_DIR / "vocab" / "vocab.json")
        train_words = BED._block_words(vocab, "train")
        voices_train = BED.VOICES_TRAIN
        backends = {v: make_backend(v, BED.PIPER_CACHE, BED.PIPER_MODELS)
                    for v in BED.ALL_VOICES}
        seg_waves, seg_items = BED._load_npz(DATA_DIR / "segments" / "train")
        out_root = DATA_DIR / "inserted" / "train_contrast"
        nm_get = lambda w: vocab["nm_map"].get(w)  # noqa: E731
    else:
        import build_experiment_data_zh as BEDZH

        vocab = common.read_json(DATA_DIR / "vocab" / "vocab_zh_nm.json")
        train_words = list(vocab["blocks"]["train"])
        voices_train = BEDZH.VOICES_TRAIN_ZH
        backends = BEDZH._backends()
        seg_waves_raw, seg_metas = BEDZH._load_segment_npz("train")
        texts = BEDZH._load_arrow_texts()
        seg_items = BEDZH._attach_texts(seg_waves_raw, seg_metas, texts)
        seg_waves = seg_waves_raw
        out_root = DATA_DIR / "inserted_zh" / "train_contrast"
        nm_get = lambda w: vocab["nm_map"].get(w)  # noqa: E731

    n_train = 3000
    rng = np.random.default_rng(777)  # GLOBAL_SEED: identical stream
    # idempotent TTS fill (cached renders; offline) -- train voices only
    # (the holdout voice never appears in a train rebuild)
    needed = sorted(set(train_words)
                    | {nm_get(w) for w in train_words if nm_get(w)})
    for voice in voices_train:
        report = backends[voice].synthesize_many(needed)
        if report["n_failed"]:
            log(f"[contrast rebuild {lang}] tts[{voice}] failed: "
                f"{report['failed'][:5]}")

    waves, items = [], []
    n_words = len(train_words)
    for i in range(n_train):
        seg_i = i % len(seg_waves)
        crop = BED._crop(seg_waves[seg_i], SEGMENT_SECONDS, rng)
        word = train_words[i % n_words]
        insert = rng.uniform() < 0.8
        # THE intervention: decorrelated voice assignment
        voice = voices_train[(i // n_words) % len(voices_train)]
        from jepa_bias.data.insertion import InsertionPipeline
        pipeline = InsertionPipeline(
            sample_rate=SAMPLE_RATE, snr_db=(5.0, 25.0),
            speed_perturb_range=(0.9, 1.1), rir_prob=0.3,
            rng=np.random.default_rng(9000 + i))
        if insert:
            nm = nm_get(word)
            res = pipeline.insert_utterance(crop, word, nm, backends[voice])
            pos = next((o for o in res.occurrences if o.kind == "pos"), None)
            items.append({
                "seg_id": seg_items[seg_i]["id"], "text": seg_items[seg_i]["text"],
                "word": word, "nm_word": nm, "voice": voice, "inserted": True,
                "pos_span_s": [pos.start_s, pos.end_s] if pos else None,
                "nm_span_s": next((o.start_s for o in res.occurrences
                                   if o.kind == "near_miss"), None),
                "cross_tts": False, "meta": res.meta,
            })
        else:
            items.append({
                "seg_id": seg_items[seg_i]["id"], "text": seg_items[seg_i]["text"],
                "word": word, "nm_word": None, "voice": voice,
                "inserted": False, "pos_span_s": None, "nm_span_s": None,
                "cross_tts": False, "meta": {},
            })
        waves.append(res.audio if insert else crop)

    # verification vs the original set
    orig_root = DATA_DIR / ("inserted" if lang == "en" else "inserted_zh")
    _, orig_items = scoring.load_set("train", root=orig_root)
    mism = 0
    for a, b in zip(orig_items, items):
        if (a.get("seg_id") != b.get("seg_id")
                or a.get("word") != b.get("word")
                or bool(a.get("inserted")) != bool(b.get("inserted"))):
            mism += 1
    wv = defaultdict(set)
    for it in items:
        if it.get("inserted") and it.get("word"):
            wv[it["word"]].add(it["voice"])
    multi = sum(1 for vs in wv.values() if len(vs) >= 2)

    out_root.mkdir(parents=True, exist_ok=True)
    flat = np.concatenate([np.asarray(w, dtype=np.float32).reshape(-1)
                           for w in waves])
    offsets, cursor = [], 0
    for w in waves:
        offsets.append(cursor)
        cursor += w.size
    np.savez_compressed(out_root.with_suffix(".npz"), waveforms=flat,
                        offsets=np.asarray(offsets, dtype=np.int64))
    import json
    with open(out_root.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False)
    summary = {
        "lang": lang, "out": str(out_root), "n_items": len(items),
        "n_words": n_words, "structure_mismatches_vs_original": mism,
        "uniq_inserted_words": len(wv),
        "words_with_ge2_voices": multi,
        "voice_multiplicity_hist": {str(k): v for k, v in
                                    sorted(Counter(len(vs) for vs in wv.values()).items())},
        "note": "same rng(777) stream -> same crops/words/insert-flags/"
                "pipeline seeds; only voice assignment decorrelated; "
                "renderings from the per-(word,voice) TTS cache.",
    }
    log(f"[contrast rebuild {lang}] mismatches={mism} "
        f"words>=2voices={multi}/{len(wv)}")
    return summary


# --------------------------------------------------------------------------
# Stage 1: encoder-only contrast fine-tune
# --------------------------------------------------------------------------

def finetune(lang: str, base_ckpt: str, out_root: Path, steps: int,
             batch_size: int, lr: float, seed: int,
             pull_margin: float, push_margin: float) -> dict:
    """Encoder-only same-word-cross-voice pull / different-word push."""
    from wsb_followup_grl import gpu_gate

    gpu_gate()
    device, gpu_name = common.get_device()
    common.set_seed(seed)
    out_root.mkdir(parents=True, exist_ok=True)

    from jepa_bias.data.insertion import collate_scoring_batch
    from jepa_bias.training.train_verifier import (VerifierConfig,
                                                  VerifierModel, load_checkpoint)

    root = DATA_DIR / ("inserted" if lang == "en" else "inserted_zh")
    waves, items = scoring.load_set("train_contrast", root=root)
    ins_idx = [i for i, it in enumerate(items)
               if it.get("inserted") and it.get("pos_span_s") and it.get("word")]
    log(f"[contrast finetune {lang}] inserted items={len(ins_idx)}")

    g2p, phoneme_vocab, char_vocab, ms = W.setup_lang(lang)
    frontend = scoring.make_frontend()
    blob_cfg = torch.load(base_ckpt, map_location="cpu",
                          weights_only=False)["config"]
    vcfg = VerifierConfig(**blob_cfg)
    vcfg.n_phonemes = len(phoneme_vocab)
    vcfg.n_chars = len(char_vocab)
    model = load_checkpoint(base_ckpt, vcfg, device=device)
    enc = model.encoder
    for p in model.parameters():
        p.requires_grad_(False)
    for p in enc.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(enc.parameters(), lr=lr)

    stats = {"pull_pairs": [], "push_pairs": [], "pull_loss": [],
             "push_loss": [], "cos_same": [], "cos_diff": []}
    order = np.random.default_rng(seed).permutation(len(ins_idx))
    n_ins = len(order)
    for step in range(steps):
        idxs = [(step * batch_size + k) % n_ins for k in range(batch_size)]
        chunk_idx = [int(ins_idx[int(order[i])]) for i in idxs]
        batch = collate_scoring_batch(
            waveforms=[waves[i] for i in chunk_idx],
            candidate_spans_s=[(float(items[i]["pos_span_s"][0]), 0.0)
                               for i in chunk_idx],
            candidate_words=[items[i]["word"] for i in chunk_idx],
            nm_words=[items[i].get("nm_word") or items[i]["word"]
                      for i in chunk_idx],
            frontend=frontend, phoneme_vocab=phoneme_vocab,
            char_vocab=char_vocab, control_windows=vcfg.control_windows,
            ms_per_phoneme=ms, hop=HOP, sample_rate=SAMPLE_RATE,
            rng=np.random.default_rng(seed + 30000 + step), g2p_fn=g2p)
        mel = batch["mel"].to(device)
        spans = batch["candidate_spans"]
        x = enc.patch(mel).transpose(1, 2)
        x = enc.pos(x)
        for layer in enc.encoder.layers:
            x = layer(x)
        final = x  # (B, T, d)
        zs = []
        for j in range(len(chunk_idx)):
            s, e = spans[j][0]
            zs.append(final[j, s:e, :].mean(dim=0))
        Z = torch.stack(zs)  # (B, d)
        Zn = torch.nn.functional.normalize(Z, dim=-1)
        words = [items[i]["word"] for i in chunk_idx]
        voices = [items[i].get("voice") for i in chunk_idx]
        B = len(chunk_idx)
        # pull: same-word different-voice in-batch pairs
        pull_terms, cos_same = [], []
        for a in range(B):
            for b in range(a + 1, B):
                if words[a] == words[b] and voices[a] != voices[b]:
                    cos_t = (Zn[a] * Zn[b]).sum()
                    cos_same.append(float(cos_t))
                    pull_terms.append(
                        torch.clamp(pull_margin - cos_t, min=0.0))
        # push: sampled different-word pairs (2x batch)
        push_terms, cos_diff = [], []
        rngp = np.random.default_rng(seed + 40000 + step)
        for _ in range(2 * B):
            a, b = rngp.integers(0, B, 2)
            if int(a) == int(b) or words[a] == words[b]:
                continue
            cos_t = (Zn[a] * Zn[b]).sum()
            cos_diff.append(float(cos_t))
            push_terms.append(torch.clamp(cos_t - push_margin, min=0.0))
        pull = torch.stack(pull_terms).mean() if pull_terms else torch.zeros(())
        push = torch.stack(push_terms).mean() if push_terms else torch.zeros(())
        loss = pull + push
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        opt.step()
        if pull_terms:
            stats["pull_pairs"].append(len(pull_terms))
            stats["pull_loss"].append(float(pull))
            stats["cos_same"].append(float(np.mean(cos_same)))
        if push_terms:
            stats["push_pairs"].append(len(push_terms))
            stats["push_loss"].append(float(push))
            stats["cos_diff"].append(float(np.mean(cos_diff)))
        if (step + 1) % 200 == 0:
            log(f"[contrast finetune {lang}] step {step + 1}/{steps} "
                f"pull={float(pull):.4f} push={float(push):.4f} "
                f"cos_same={np.mean(stats['cos_same']) if stats['cos_same'] else float('nan'):.3f} "
                f"cos_diff={np.mean(stats['cos_diff']) if stats['cos_diff'] else float('nan'):.3f}")

    torch.save({"encoder": enc.state_dict(), "step": steps,
                "meta": {"lang": lang, "base_ckpt": base_ckpt, "seed": seed,
                         "pull_margin": pull_margin,
                         "push_margin": push_margin, "lr": lr,
                         "batch_size": batch_size, "steps": steps}},
               out_root / "encoder.pt")
    summary = {
        "lang": lang, "base_ckpt": base_ckpt, "steps": steps,
        "n_steps_with_pull_pairs": len(stats["pull_pairs"]),
        "mean_pull_pairs_per_step": float(np.mean(stats["pull_pairs"]))
        if stats["pull_pairs"] else 0.0,
        "cos_same_first50": float(np.mean(stats["cos_same"][:50]))
        if stats["cos_same"] else None,
        "cos_same_last50": float(np.mean(stats["cos_same"][-50:]))
        if stats["cos_same"] else None,
        "cos_diff_first50": float(np.mean(stats["cos_diff"][:50]))
        if stats["cos_diff"] else None,
        "cos_diff_last50": float(np.mean(stats["cos_diff"][-50:]))
        if stats["cos_diff"] else None,
        "stage2_commands": [
            "CUDA_VISIBLE_DEVICES=1 $PY experiments/train_verifier_exp.py "
            "--pretrained-encoder "
            f"{out_root / 'encoder.pt'} --disc-head --include-negatives "
            "--lam-disc 1.0 --output-dir "
            f"{common.OUT_DIR / f'verifier_wsb_contrast_{lang}_s2'}",
        ],
    }
    common.write_json(out_root / "finetune_summary.json", summary)
    log(f"[contrast finetune {lang}] done -> {out_root / 'encoder.pt'}")
    return summary


def main() -> int:
    """CLI entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--finetune", action="store_true")
    parser.add_argument("--lang", choices=["en", "zh"], required=True)
    parser.add_argument("--base-ckpt", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=RUN_SEED)
    parser.add_argument("--pull-margin", type=float, default=0.8)
    parser.add_argument("--push-margin", type=float, default=0.3)
    args = parser.parse_args()
    if args.rebuild:
        s = rebuild(args.lang)
        common.write_json(W.FOLLOWUP_DIR / f"wsb_contrast_rebuild_{args.lang}.json", s)
    if args.finetune:
        base = args.base_ckpt or (
            "outputs/experiments/verifier_p1_improved/checkpoint.pt"
            if args.lang == "en"
            else "outputs/experiments/verifier_zh_p1/checkpoint.pt")
        out_root = Path(args.out) if args.out else \
            common.OUT_DIR / f"wsb_contrast_{args.lang}_s1"
        s = finetune(args.lang, base, out_root, args.steps, args.batch_size,
                     args.lr, args.seed, args.pull_margin, args.push_margin)
        common.write_json(W.FOLLOWUP_DIR / f"wsb_contrast_finetune_{args.lang}.json", s)
    if not args.rebuild and not args.finetune:
        parser.error("need --rebuild and/or --finetune")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())