"""Quick EN-ASR capability sanity check for the chosen backbone (Whisper-large-v3).

Decodes N natural LibriSpeech dev utterances (segments_960h/dev) and reports
WER against the normalized transcript. Confirms the backbone is genuinely
English-capable before committing it as the AFG-Bias EN baseline.
"""
from __future__ import annotations
import json, re, sys, time
from pathlib import Path
import numpy as np
import torch

REPO = Path("/home/apoman/JEPA-Bias")
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "src"))

from whisper_asr import WhisperASR, tokenize_words

D = REPO / "experiments" / "data"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 16

def norm_wer(ref: str, hyp: str) -> tuple[int, int, int, float]:
    r = tokenize_words(ref.lower())
    h = tokenize_words(hyp.lower())
    # Levenshtein
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1): d[i][0] = i
    for j in range(len(h) + 1): d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            c = 0 if r[i-1] == h[j-1] else 1
            d[i][j] = min(d[i-1][j] + 1, d[i][j-1] + 1, d[i-1][j-1] + c)
    n = len(r)
    return d[len(r)][len(h)], n, d[len(r)][len(h)], (d[len(r)][len(h)] / n if n else 0.0)

def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading Whisper-large-v3 on {dev} ...", flush=True)
    asr = WhisperASR(REPO / "models" / "whisper-large-v3", device=dev)
    blob = np.load(D / "segments_960h" / "dev.npz")
    flat, offs = blob["waveforms"], blob["offsets"]
    metas = json.load(open(D / "segments_960h" / "dev.json"))
    # pick N utterances spread across the set, 6-14s
    idxs = [int(i) for i in np.linspace(0, len(metas) - 1, min(N * 3, len(metas))) ]
    sel = []
    for i in idxs:
        dur = float(metas[i].get("duration_s", 0))
        if 6.0 <= dur <= 14.0:
            sel.append(i)
        if len(sel) >= N: break
    waves = [np.asarray(flat[offs[i]:offs[i+1]], dtype=np.float32) for i in sel]
    print(f"decoding {len(waves)} utterances ...", flush=True)
    hyps, dt = asr.transcribe(waves, language="en")
    tot_e = tot_n = 0
    for k, i in enumerate(sel):
        ref = metas[i]["text"]; hyp = " ".join(hyps[k])
        e, n, _, w = norm_wer(ref, hyp)
        tot_e += e; tot_n += n
        if k < 6:
            print(f"  [{metas[i]['id']}] ref: {ref[:80]}")
            print(f"           hyp: {hyp[:80]}  (wer={w:.2f})")
    print(f"\nEN sanity: {len(waves)} utts in {dt:.1f}s | corpus WER = {tot_e}/{tot_n} = {tot_e/max(1,tot_n):.4f}")
    print("VERDICT:", "PASS (English-capable)" if tot_e / max(1, tot_n) < 0.15 else "REVIEW (WER high)")

if __name__ == "__main__":
    main()