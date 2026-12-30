#!/usr/bin/env python3
"""Window-bias diagnostic (cause (1) check).

For held-out pos items, score ALL windows of the TRUE hotword with the
frozen production verifier (same sliding-window machinery as
disc_rank_extract.extract_one), then ask: does the production
disc_logit's top-3 window set cover the ground-truth insertion span
pos_span_s? If rarely, the top-k-by-disc_logit feature protocol
excludes the aligned window -- the retrained head never sees it.

GPU1, small job (default 30 items, true candidate only).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_v2_core as v2
import scoring
from common import log
from jepa_bias.training.masking import estimate_window_frames

FRAME_S = scoring.HOP / scoring.SAMPLE_RATE  # seconds per mel frame


def score_all_windows(model, mel, word, nm, g2p, pv, cv, seed,
                      stride_frac: float = 0.5, batch_size: int = 256):
    """Return list of (start_frame, end_frame, disc_logit) for one word."""
    t = mel.shape[1]
    rng = np.random.default_rng(seed)
    n_ph = max(1, len(g2p(word)))
    win = estimate_window_frames(
        n_ph, hop=scoring.HOP, sample_rate=scoring.SAMPLE_RATE,
        ms_per_phoneme=(60.0, 80.0), rng=rng)
    if win >= t:
        return []
    win = max(2, win)
    stride = max(1, int(win * stride_frac))
    specs = [(word, nm, s, min(s + win, t))
             for s in range(0, max(1, t - win + 1), stride)]
    device = mel.device
    out_rows: list[tuple[int, int, float]] = []
    for b in range(0, len(specs), batch_size):
        chunk = specs[b:b + batch_size]
        try:
            batch = scoring.build_window_batch(
                mel, chunk, pv, cv, g2p, control_windows=8,
                rng=np.random.default_rng(seed + b))
            with torch.no_grad():
                out = model(batch["mel"].to(device),
                            batch["candidate_spans"],
                            batch["control_spans"],
                            batch["phoneme_ids"].to(device),
                            batch["char_ids"].to(device),
                            batch["nm_phoneme_ids"].to(device),
                            batch["nm_char_ids"].to(device))
            for (w, _nm, s, e), lg in zip(
                    chunk, out["disc_logit"].tolist()):
                out_rows.append((s, e, float(lg)))
        except (ValueError, RuntimeError) as ex:
            log(f"  batch {b} fallback singles: {ex}")
            for spec in chunk:
                try:
                    batch1 = scoring.build_window_batch(
                        mel, [spec], pv, cv, g2p, control_windows=8,
                        rng=np.random.default_rng(seed + b))
                    with torch.no_grad():
                        out1 = model(batch1["mel"].to(device),
                                     batch1["candidate_spans"],
                                     batch1["control_spans"],
                                     batch1["phoneme_ids"].to(device),
                                     batch1["char_ids"].to(device),
                                     batch1["nm_phoneme_ids"].to(device),
                                     batch1["nm_char_ids"].to(device))
                    out_rows.append((spec[2], spec[3],
                                     float(out1["disc_logit"].tolist()[0])))
                except (ValueError, RuntimeError):
                    pass
    return out_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()

    class _A:
        checkpoint_dir = None
        limit_pos = 0
        limit_anti = 0
        tag = "v2"

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    ctx = v2.build_ctx(_A(), need_model=True, need_asr=False)
    model = ctx["model"].eval()
    g2p, pv, cv = ctx["g2p"], ctx["phoneme_vocab"], ctx["char_vocab"]
    nm_map = ctx.get("nm_map") or {}
    pos_items = ctx["pos_items"][:args.n]
    pos_waves = ctx["pos_waves"][:args.n]
    from common import get_device
    device = get_device()

    stats = {"top1_overlap": 0, "topk_overlap": 0, "any_overlap": 0,
             "n": 0, "span_window_frac": 0.0, "span_windows": 0,
             "all_windows": 0}
    for i, (item, wave) in enumerate(zip(pos_items, pos_waves)):
        word = item.get("word")
        span = item.get("pos_span_s")
        if not word or not span:
            continue
        mel = ctx["frontend"](
            torch.from_numpy(np.asarray(wave, dtype=np.float32))
            .unsqueeze(0)).to(ctx["device"]).squeeze(0)
        nm = nm_map.get(word) or word
        rows = score_all_windows(model, mel, word, nm, g2p, pv, cv,
                                 seed=args.seed + i)
        if not rows:
            continue
        span_s, span_e = float(span[0]), float(span[1])
        overlap = [(s, e, lg) for (s, e, lg) in rows
                   if s * FRAME_S < span_e and e * FRAME_S > span_s]
        topk = sorted(rows, key=lambda r: -r[2])[:args.topk]
        top1_in = bool(topk) and topk[0][0] * FRAME_S < span_e \
            and topk[0][1] * FRAME_S > span_s
        topk_in = any(s * FRAME_S < span_e and e * FRAME_S > span_s
                      for (s, e, _lg) in topk)
        stats["n"] += 1
        stats["top1_overlap"] += int(top1_in)
        stats["topk_overlap"] += int(topk_in)
        stats["any_overlap"] += int(bool(overlap))
        stats["span_windows"] += len(overlap)
        stats["all_windows"] += len(rows)
    n = max(1, stats["n"])
    print(f"items={stats['n']} frame_s={FRAME_S}")
    print(f"top-1 window overlaps pos_span_s: "
          f"{stats['top1_overlap']/n:.4f}")
    print(f"top-{args.topk} windows overlap pos_span_s: "
          f"{stats['topk_overlap']/n:.4f}")
    print(f"any window overlaps span: {stats['any_overlap']/n:.4f}")
    print(f"span windows / all windows: "
          f"{stats['span_windows']}/{stats['all_windows']} = "
          f"{stats['span_windows']/max(1, stats['all_windows']):.4f}")


if __name__ == "__main__":
    main()
