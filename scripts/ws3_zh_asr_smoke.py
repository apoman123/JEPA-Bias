"""WS3 S3.3 smoke: frozen Whisper-large-v3 zh decoding sanity on GPU1.

Real GPU run (no TTS dependency): decodes aishell_test segments with
language="zh", measures RTF, checks truncation headroom, and exercises the
hotword logits-fusion path with CJK bias words.

Usage (server):
    CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python scripts/ws3_zh_asr_smoke.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "src"))

import common  # noqa: E402
import zh_lang  # noqa: E402
from datasets import load_from_disk  # noqa: E402
from whisper_asr import WhisperASR  # noqa: E402

N_ITEMS = 12


def main() -> int:
    """Decode smoke test; prints CER, RTF, truncation and bias-fusion sanity."""
    device, gpu_name = common.get_device()
    print(f"[smoke] device: {gpu_name}", flush=True)

    # references joined from the arrow dataset (segment json has no text)
    items = json.load(open(REPO / "experiments/data/segments/aishell_test.json"))[:N_ITEMS]
    ds = load_from_disk(str(REPO / "data/hf/aishell1")).select_columns(["audio_id", "text"])
    tmap = {}
    for row in ds:
        aid = row["audio_id"]
        tmap[aid.split(":", 1)[-1] if aid.startswith("aishell1:") else aid] = row["text"]
    refs = [zh_lang.tokenize_zh(tmap.get(it["id"], "")) for it in items]

    blob = np.load(REPO / "experiments/data/segments/aishell_test.npz", allow_pickle=True)
    flat, offsets = blob["waveforms"], blob["offsets"]
    waves = [
        flat[o : (offsets[i + 1] if i + 1 < len(offsets) else flat.size)]
        for i, o in enumerate(offsets[:N_ITEMS])
    ]
    print(f"[smoke] {len(waves)} items, total {sum(len(w) for w in waves)/16000:.1f}s", flush=True)

    asr = WhisperASR(REPO / "models" / "whisper-large-v3", device=device)

    # 1) unbiased decode, language hint zh
    t0 = time.time()
    hyps_raw, elapsed = _transcribe_raw(asr, waves, language="zh", max_new_tokens=128)
    rtf = asr.rtf(waves, elapsed)
    cer = float(np.mean([zh_lang.zh_cer(r, zh_lang.tokenize_zh(h)) for r, h in zip(refs, hyps_raw)]))
    print(f"[smoke] unbiased: CER={cer:.4f} RTF={rtf:.3f} elapsed={elapsed:.1f}s", flush=True)
    for it, r, h in zip(items[:4], refs[:4], hyps_raw[:4]):
        print(f"  {it['id']}\n    ref: {''.join(r)[:60]}\n    hyp: {h[:60]}", flush=True)

    # 2) truncation headroom: 128 vs 256 tokens on the same items
    hyps_256, _ = _transcribe_raw(asr, waves, language="zh", max_new_tokens=256)
    n_diff = sum(1 for a, b in zip(hyps_raw, hyps_256) if a != b)
    print(f"[smoke] truncation: {n_diff}/{len(waves)} items differ at 128 vs 256 tokens", flush=True)

    # 3) hotword bias fusion with CJK words (alpha 4.0, val-block words)
    vocab = json.load(open(REPO / "experiments/data/vocab/vocab_zh_nm.json"))
    words = vocab["blocks"]["val"][:5]
    lists = [[w] + vocab["distractors"][i * 7 : i * 7 + 4] for i, w in enumerate(words)]
    t0 = time.time()
    hyps_bias, elapsed_b = _transcribe_raw(
        asr, waves[:4], bias_words_per_item=lists[:4], alpha_gate=4.0,
        language="zh", max_new_tokens=128,
    )
    print(f"[smoke] bias fused: elapsed={elapsed_b:.1f}s", flush=True)
    for w, h0, hb in zip(words, hyps_raw[:4], hyps_bias[:4]):
        print(f"  word={w} in_nb={w in ''.join(h0)} in_bias={''.join(hb).find(w) >= 0}", flush=True)
        print(f"    hyp_bias: {hb[:60]}", flush=True)
    print("[smoke] DONE", flush=True)
    return 0


def _transcribe_raw(asr: WhisperASR, waves, bias_words_per_item=None,
                    alpha_gate: float = 0.0, language: str = "en",
                    max_new_tokens: int = 128) -> tuple[list[str], float]:
    """Decode and return RAW texts (zh tokenizing happens downstream).

    Mirrors WhisperASR.transcribe but keeps the decoded string so the zh
    tokenizer (zh_lang.tokenize_zh) can be applied by the caller; the EN
    path tokenizes with the English word regex, which is empty for CJK.

    Args:
        asr: Loaded WhisperASR.
        waves: Waveforms.
        bias_words_per_item: Optional per-item bias word lists.
        alpha_gate: Fusion magnitude.
        language: Decoding language hint.
        max_new_tokens: Generation cap.

    Returns:
        Tuple (list of raw hypothesis strings, wall seconds).
    """
    import torch

    from whisper_asr import HotwordBiasProcessor

    t0 = time.time()
    texts: list[str] = []
    bs = 4
    for b in range(0, len(waves), bs):
        chunk = waves[b : b + bs]
        batch_bias = bias_words_per_item[b : b + len(chunk)] if bias_words_per_item else None
        inputs = asr.processor(
            audio=[np.asarray(w, dtype=np.float32) for w in chunk],
            sampling_rate=16000, padding=True, return_tensors="pt",
        ).to(asr.device)
        if "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(asr.model.dtype)
        processors = None
        if batch_bias and any(batch_bias) and alpha_gate > 0:
            bias = asr.build_bias_matrix(batch_bias, alpha_gate)
            processors = [HotwordBiasProcessor(bias)]
        with torch.inference_mode():
            generated = asr.model.generate(
                input_features=inputs["input_features"],
                attention_mask=inputs.get("attention_mask"),
                max_new_tokens=max_new_tokens,
                num_beams=1, do_sample=False,
                language=language, task="transcribe",
                logits_processor=processors, return_timestamps=False,
            )
        texts.extend(asr.processor.tokenizer.batch_decode(generated, skip_special_tokens=True))
    return texts, time.time() - t0


if __name__ == "__main__":
    sys.exit(main())