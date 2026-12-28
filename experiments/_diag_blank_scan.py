"""Diagnose the zh CTC blank scan (degenerate CER 0.79 across blanks)."""
from __future__ import annotations
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "src", REPO / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import common
import numpy as np

XLSR = common.REPO_ROOT / "models/wav2vec2-large-xlsr-53-chinese-zh-cn"
sys.path.insert(0, str(REPO / "experiments"))
import ws2_arms as ws2
from jepa_bias.integration.dyn_vocab import ctc_greedy_decode

import torch
model, processor = ws2.load_ctc(model_dir=XLSR, device="cuda")
vocab = dict(processor.tokenizer.get_vocab())
inv = {i: t for t, i in vocab.items()}
print("id0:", repr(inv.get(0)), "id1:", repr(inv.get(1)), "id2:", repr(inv.get(2)))

# one cal item
import run_v2_zh
ctx = run_v2_zh.build_ctx_zh(
    __import__("argparse").Namespace(tag="v2zh", limit_pos=None,
                                     limit_anti=None, checkpoint_dir=None),
    need_model=False, need_asr=False)
wav = ctx["cal_waves"][0]
it = ctx["cal_items"][0]
ref = str(it.get("text", ""))
print("ref:", repr(ref[:60]))

inputs = processor(audio=np.asarray(wav, dtype=np.float32),
                   sampling_rate=16000, return_tensors="pt")
inputs = {k: v.to("cuda") for k, v in inputs.items() if hasattr(v, "to")}
if "input_values" in inputs:
    inputs["input_values"] = inputs["input_values"].to(model.dtype)
with torch.inference_mode():
    logits = model(**inputs).logits[0].float()
print("logits shape:", tuple(logits.shape))
for cand in (0, 1, 2):
    ids = ctc_greedy_decode(logits, cand)
    ids = list(ids)
    hyp = processor.tokenizer.decode(ids, skip_special_tokens=True)
    print(f"blank={cand}: ids[:20]={ids[:20]}")
    print(f"  hyp={repr(hyp[:60])}")
# what do the top argmax ids look like (blank-free)?
am = logits.argmax(-1)
vals, counts = torch.unique(am, return_counts=True)
top = sorted(zip(counts.tolist(), vals.tolist()), reverse=True)[:8]
print("top argmax ids:", [(int(v), int(c), repr(inv.get(int(v), '?')))
                          for c, v in top])