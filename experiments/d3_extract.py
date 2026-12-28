"""WS-D D3.1 representation extraction: per-layer pooled states + metadata.

Extracts, for every gate item of a verifier checkpoint, the representation
features the D3 probe battery consumes, plus the nuisance/content metadata
labels. GPU-light single pass over the 1800-item gate set (~seconds); all
probe/attribution analysis then runs from the cached .npz on CPU.

Per item we store (final layer = L{n_layers}, derived from the checkpoint
config -- NOT hardcoded L4):
- win pools: mean of encoder states over the item's candidate span, for the
  patch+pos embedding ("embed") and each transformer layer output
  L1..L{n_layers}; `win_L4` is present whenever n_layers >= 4 and is kept
  as a compat alias, but it is the final layer only at S (n_layers=4);
- utt_L{n_layers} / ctx_L{n_layers}: mean over ALL frames / over frames
  OUTSIDE the candidate span at the final layer -- global
  speaker/channel/context features;
- disc-head input blocks exactly as VerifierModel.score builds them
  (z_w_pooled [score()-truncated window], e_h_pos, e_h_nm, diff) + disc_logit.
  score() truncates every window in a batch to the batch-minimum span
  length, so `disc_zw` is batch-dependent and is NOT equal to the
  per-item `win_L{n_layers}` pool even at S; the per-item truncation
  length is recorded as `win_len` so the discrepancy is auditable.
  `win_L{n_layers}` (full candidate span, per-item deterministic) is the
  deterministic per-item equivalent.
- anchor-head per-frame posteriors summary (mean entropy, argmax histogram);
- gate scores recomputed with the gate2 protocol (seed 11+77+b) for the
  voice-slice leakage analysis;
- metadata: class, voice, cross_tts, seg_id, word, nm_word, phoneme ED
  (word vs nm_word), background-text word count, waveform noise-floor proxy
  (p10 of per-frame mean log-mel -- a PROXY, true insertion SNR is not
  recorded per item).

Usage (server, GPU1):
    CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/d3_extract.py \
        --name en_p1 --lang en --checkpoint outputs/experiments/verifier_p1_improved/checkpoint.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import scoring
from common import DATA_DIR, log
from diagnose_modeb import phoneme_ed

HOP = 160


def final_layer_keys(n_layers: int) -> tuple[str, str, str]:
    """Return (win, utt, ctx) feature keys for the final encoder layer.

    Args:
        n_layers: Encoder depth from the checkpoint config.

    Returns:
        Keys derived from ``n_layers`` (e.g. L6/L12 for M/L), never a
        hardcoded L4.
    """
    return (f"win_L{n_layers}", f"utt_L{n_layers}", f"ctx_L{n_layers}")


def infer_n_layers(feats: dict) -> int | None:
    """Infer encoder depth from cached ``win_L{k}`` keys, else None."""
    layers = []
    for k in feats:
        if k.startswith("win_L"):
            try:
                layers.append(int(k[5:]))
            except ValueError:
                pass
    return max(layers) if layers else None


def setup_lang(lang: str):
    """Return (vcfg_base, g2p, phoneme_vocab, char_vocab, waves, items, ms_per_phoneme).

    Args:
        lang: "en" or "zh".

    Returns:
        Tuple used by the extraction loop (config dict + data assets).
    """
    from train_verifier_exp import EXP_CONFIG, build_exp_vocab

    cfg = dict(EXP_CONFIG)
    if lang == "en":
        from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p

        cmu = load_cmudict(ensure_cmudict(DATA_DIR / "cmu"))
        g2p = make_en_g2p(cmu)
        vocab = common.read_json(DATA_DIR / "vocab" / "vocab.json")
        phoneme_vocab, char_vocab = build_exp_vocab(vocab, g2p)
        waves, items = scoring.load_set("gate")
        ms = (60.0, 80.0)
    elif lang == "zh":
        import zh_lang
        from train_verifier_zh import build_zh_vocab

        g2p = zh_lang.zh_g2p
        vocab = common.read_json(DATA_DIR / "vocab" / "vocab_zh_nm.json")
        phoneme_vocab, char_vocab = build_zh_vocab(vocab)
        waves, items = scoring.load_set("gate", root=DATA_DIR / "inserted_zh")
        ms = zh_lang.ZH_MS_PER_SYLLABLE
    else:
        raise ValueError(f"unknown lang {lang}")
    return cfg, g2p, phoneme_vocab, char_vocab, waves, items, ms


def extract(name: str, lang: str, checkpoint: str, out_dir: Path,
            batch_size: int = 32, args_limit: int | None = None) -> None:
    """Run the extraction pass and cache features + metadata to an npz.

    Args:
        name: Short run name (output file suffix).
        lang: "en" or "zh".
        checkpoint: Path to checkpoint.pt.
        out_dir: Destination directory for the npz/json.
        batch_size: Collation batch size.
    """
    from jepa_bias.data.insertion import collate_scoring_batch
    from jepa_bias.training.train_verifier import VerifierConfig, load_checkpoint

    device, gpu_name = common.get_device()
    log(f"device: {gpu_name}")
    cfg, g2p, phoneme_vocab, char_vocab, waves, items, ms = setup_lang(lang)
    # Use the CHECKPOINT's own config (p1 runs carry disc_head=True etc.
    # that EXP_CONFIG lacks) so the rebuilt model matches the weights.
    blob_cfg = torch.load(checkpoint, map_location="cpu",
                          weights_only=False)["config"]
    vcfg = VerifierConfig(**blob_cfg)
    vcfg.n_phonemes = len(phoneme_vocab)
    vcfg.n_chars = len(char_vocab)
    model = load_checkpoint(Path(checkpoint), vcfg, device=device)
    model.eval()
    n_layers = vcfg.n_layers
    if args_limit is not None and args_limit < len(waves):
        waves = waves[:args_limit]
        items = items[:args_limit]
        log(f"LIMITED to {args_limit} items (smoke test)")
    log(f"checkpoint={checkpoint} lang={lang} n_layers={n_layers} "
        f"disc_head={vcfg.disc_head}")

    frontend = scoring.make_frontend()
    enc = model.encoder
    n = len(waves)
    acc: dict[str, list] = defaultdict(list)

    for b in range(0, n, batch_size):
        chunk = list(range(b, min(b + batch_size, n)))
        rng = np.random.default_rng(11 + 77 + b)  # gate2 protocol seed
        batch = collate_scoring_batch(
            waveforms=[waves[i] for i in chunk],
            candidate_spans_s=[items[i]["span_s"] for i in chunk],
            candidate_words=[items[i]["word"] for i in chunk],
            nm_words=[items[i]["nm_word"] for i in chunk],
            frontend=frontend, phoneme_vocab=phoneme_vocab, char_vocab=char_vocab,
            control_windows=vcfg.control_windows, ms_per_phoneme=ms,
            hop=HOP, sample_rate=common.SAMPLE_RATE, rng=rng, g2p_fn=g2p,
        )
        cand_spans = batch["candidate_spans"]  # per item: [(s, e)]
        ctrl_spans = batch.get("control_spans", [[] for _ in cand_spans])
        # score() truncates every span in the batch to this batch-min length.
        _all_lens = [e - s for spans in list(cand_spans) + list(ctrl_spans)
                     for (s, e) in spans]
        win_len = max(1, min(_all_lens)) if _all_lens else 1
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                 for k, v in batch.items()}
        mel = batch["mel"]
        with torch.no_grad():
            out = model.score(
                batch["mel"], batch["candidate_spans"], batch["control_spans"],
                batch["phoneme_ids"], batch["char_ids"],
                batch["nm_phoneme_ids"], batch["nm_char_ids"],
            )
            # clean encoder pass, layer-by-layer capture (mirrors
            # JEPAEncoder.forward without the mask).
            x = enc.patch(mel).transpose(1, 2)
            x = enc.pos(x)
            layer_outs = [x]  # index 0 = patch+pos embedding
            for layer in enc.encoder.layers:
                x = layer(x)
                layer_outs.append(x)
            final = layer_outs[-1]
            anchor_logits = enc.anchor_head(final)
            anchor_post = torch.softmax(anchor_logits, dim=-1)  # (B, T, K)

        t = mel.shape[2]
        # noise-floor proxy: p10 over frames of per-frame mean log-mel.
        frame_energy = mel.mean(dim=1).cpu().numpy()  # (B, T)
        noise_p10 = np.percentile(frame_energy, 10, axis=1)

        for j, i in enumerate(chunk):
            s, e = cand_spans[j][0]
            it = items[i]
            # window pools per layer (candidate span)
            for li, lo in enumerate(layer_outs):
                key = "embed" if li == 0 else f"L{li}"
                acc[f"win_{key}"].append(
                    lo[j, s:e, :].mean(dim=0).cpu().numpy())
            # global pools (final layer)
            mask_ctx = torch.ones(t, dtype=torch.bool, device=device)
            mask_ctx[s:e] = False
            # Final-layer pools derived from n_layers (no L4 alias: for
            # M/L an utt_L4/ctx_L4 key would mislabel layer 4 as final).
            _fw, _fu, _fc = final_layer_keys(n_layers)
            acc[_fu].append(final[j].mean(dim=0).cpu().numpy())
            acc[_fc].append(
                (final[j, mask_ctx, :].sum(dim=0) / max(1, int(mask_ctx.sum()))).cpu().numpy())
            acc["win_len"].append(int(win_len))
            acc["span_len"].append(int(e - s))
            # disc-head input blocks (exact score() construction; z_w uses
            # the batch-min win_len truncation above, hence != win_L{n})
            z_w = out["target"][j].mean(dim=0)  # (d,) score()-truncated window
            e_pos = out["e_h_pos"][j]
            e_nm = out["neg_embs"][j, 0]
            acc["disc_zw"].append(z_w.cpu().numpy())
            acc["disc_epos"].append(e_pos.cpu().numpy())
            acc["disc_enm"].append(e_nm.cpu().numpy())
            if "disc_logit" in out:  # absent on pre-disc-head ckpts (116h)
                acc["disc_logit"].append(float(out["disc_logit"][j]))
                acc["disc_prob"].append(float(out["disc_prob"][j]))
            else:
                acc["disc_logit"].append(float("nan"))
                acc["disc_prob"].append(float("nan"))
            acc["s"].append(float(out["s"][j]))
            acc["r_a"].append(float(out["r_a_raw"][j]))
            # anchor summary (per item)
            post = anchor_post[j].cpu().numpy()  # (T, K)
            ent = -(np.clip(post, 1e-12, None) * np.log(np.clip(post, 1e-12, None))).sum(-1)
            acc["anchor_entropy_mean"].append(float(ent.mean()))
            acc["anchor_argmax_hist"].append(
                np.bincount(post.argmax(-1), minlength=post.shape[1]).astype(np.float32))
            acc["noise_p10"].append(float(noise_p10[j]))
            # metadata
            acc["idx"].append(i)
            acc["cls"].append(it["class"])
            acc["voice"].append(it.get("voice") or "")
            acc["cross_tts"].append(bool(it.get("cross_tts", False)))
            acc["seg_id"].append(str(it.get("seg_id", "")))
            acc["word"].append(it["word"] or "")
            acc["nm_word"].append(it.get("nm_word") or "")
            acc["text"].append(str(it.get("text", "")))
            try:
                ed = phoneme_ed(list(g2p(it["word"])), list(g2p(it["nm_word"]))) \
                    if it.get("nm_word") else -1
            except Exception:
                ed = -1
            acc["ed"].append(int(ed))
            acc["text_nwords"].append(len(str(it.get("text", "")).split()))

    feats = {k: np.stack(v) for k, v in acc.items()
             if k not in ("cls", "voice", "cross_tts", "seg_id", "word",
                          "nm_word", "text")}
    meta = {k: np.asarray(acc[k]) for k in ("cls", "voice", "cross_tts", "seg_id",
                                            "word", "nm_word", "text")}
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"d3_extract_{name}.npz", **feats)
    with open(out_dir / f"d3_extract_{name}_meta.json", "w", encoding="utf-8") as f:
        json.dump({k: v.tolist() for k, v in meta.items()}, f, ensure_ascii=False)
    log(f"extracted n={n} -> {out_dir / f'd3_extract_{name}.npz'} "
        f"(win keys: {[k for k in feats if k.startswith('win_')]})")


def main() -> int:
    """CLI entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--lang", choices=["en", "zh"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir",
                        default=str(common.OUT_DIR / "d3_representation"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None,
                        help="smoke-test: only extract the first N items")
    args = parser.parse_args()
    extract(args.name, args.lang, args.checkpoint, Path(args.output_dir),
            batch_size=args.batch_size, args_limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
