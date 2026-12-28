"""WS-B B1.2: FireRedASR-AED family injection wiring + zh subset eval.

Plan §4 B1.2: "AED family (FireRedASR-AED): dynamic vocabulary / span
boosting -- reuse src/jepa_bias/integration/dyn_vocab.py path."

Acquisition (2026-12-28): FireRedASR-AED-L (Apache-2.0, 1.1B) downloaded
via the resilient hf-mirror pattern (scripts/aed_download_resilient.sh;
model.pth.tar 4.68GB) to /data/apoman/models/FireRedASR-AED-L; load +
decode smoke PASSED (experiments/afg_aed_smoke.py: AISHELL-1 dev char CER
0.0083, 4.74 GiB peak VRAM, ~0.7s/utt greedy). The local FireRedASR
package supports asr_type "aed" natively.

Wiring decision (documented boundary): the AED decoder is autoregressive
(Conformer encoder + Transformer decoder, batch_beam_search), NOT CTC --
the dyn_vocab.py SPAN-BOOST functions actuate on (T, V) CTC logits and
therefore do not apply to AED decoding directly; they remain the CTC-base
actuation path (§4.3 path b, Parakeet-class). The zh CTC posteriors that
the DVPA/span mechanisms need are now available via the C2.4 spotter
(wav2vec2-large-xlsr-53-chinese-zh-cn, char-level CJK vocab) -- that
track runs in experiments/run_ws2_zh_ctc.py. For the AED family, the
reusable injection semantics are the gate-delegated sparse logits fusion
(the B1.1/B1.3 pattern): verified (gate-passed) hotword token ids carry
an additive bonus on the decoder's per-step logits. Implementation: a
forward hook on ``decoder.tgt_word_prj`` adds the per-item bias matrix
in-place before the step's log_softmax -- NO third-party package files
are edited (the hook is registered/deregistered around each batch).
Greedy decoding only (beam_size=1: rows map 1:1 to items; beam>1 would
need bias-row replication -- documented limitation).

Attribution (C2.5/task-2 link): this arm is JEPA-Bias's OWN injection
path on the AED family (proposal §4.3a logits fusion) -- it is NOT the
DVPA mechanism (Lin et al. IS 2025 §2.3 activation, which needs CTC
path confidences); dyn_vocab.py's module header + registry note carry
the distinction verbatim.

Arms (zh harness protocol, N=100, seed in args, full 400/300 sets):
  - aed_no_gate:          frozen AED baseline decode.
  - aed_always_boost:     full bias lists, fusion alpha=ALPHA_GATE_DEFAULT.
  - aed_jepa_word_gated:  PRODUCTION JEPA word-gate injection lists
    (injection_lists("jepa_word_gate", ...) on the cached e2e disc/CAR
    scores + compute_gate_thresholds_zh resolutions -- cache-only, no
    verifier/GPU needed for the gate side).
Metrics: evaluate_block_zh (harness zh metrics) + comparison vs the
recorded Whisper-base zh arms (BACKBONE contrast -- different base model,
labelled as such, not a same-base head-to-head).

Run (server): CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python
experiments/run_wsb_aed_zh.py --seeds 20261221 --n-sweep 100
Outputs: outputs/experiments/wsb_aed/{results.json,summary.md};
log logs/planrem_aed_zh.log
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "src", REPO / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
FIRERED_SRC = Path("/home/apoman/FireRedASR")
if str(FIRERED_SRC) not in sys.path:
    sys.path.insert(0, str(FIRERED_SRC))

import common  # noqa: E402
import run_v2_core as v2  # noqa: E402

OUT_DIR = common.OUT_DIR / "wsb_aed"
AED_MODEL_DIR = "/data/apoman/models/FireRedASR-AED-L"
ALPHA = v2.ALPHA_GATE_DEFAULT  # 4.0 -- harness fusion magnitude
BATCH = 8


def log(msg: str) -> None:
    print(f"[aed-zh {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _dump_wavs(waves: list, tmpdir: Path) -> list[str]:
    paths = []
    for i, w in enumerate(waves):
        p = tmpdir / f"utt_{i:05d}.wav"
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(
                (np.clip(np.asarray(w, dtype=np.float32), -1, 1) * 32767
                 ).astype(np.int16).tobytes())
        paths.append(str(p))
    return paths


def _aed_decode(fr, paths: list[str], bias: np.ndarray | None) -> list[str]:
    """One batch: feat-extract + greedy AED decode with optional fusion.

    ``bias``: (N, V) additive decoder-logit bonus matrix (None = no bias).
    The forward hook on tgt_word_prj adds it in-place to the per-step
    logits before log_softmax (the AED analog of the Whisper
    HotwordBiasProcessor path).
    """
    import torch

    feats, lengths, _durs = fr.feat_extractor(paths)
    feats, lengths = feats.cuda(), lengths.cuda()
    fr.model.cuda()
    hook = None
    if bias is not None and bias.any():
        prj = fr.model.decoder.tgt_word_prj
        b = torch.as_tensor(bias, dtype=torch.float32)

        def _hook(module, inp, out):
            out.add_(b.to(device=out.device, dtype=out.dtype))

        hook = prj.register_forward_hook(_hook)
    try:
        # decode_max_len=128 (harness max_new_tokens convention): caps the
        # beam-cache growth -- decode_max_len=0 lets maxlen run to the
        # encoder length (~250+ steps), and the gated arm (longer
        # generations, delayed EOS) accumulated ~32GB and OOM'd at N=100.
        hyps = fr.model.transcribe(feats, lengths, 1, 1, 128, 1.0, 0.0, 1.0)
    finally:
        if hook is not None:
            hook.remove()
    texts = []
    for h in hyps:
        hyp_ids = [int(i) for i in h[0]["yseq"].cpu().tolist()]
        texts.append(fr.tokenizer.detokenize(hyp_ids))
    return texts


def _bias_matrix(fr, bias_lists: list[list[str]], alpha: float,
                 vocab_size: int) -> np.ndarray:
    b = np.zeros((len(bias_lists), vocab_size), dtype=np.float32)
    for i, words in enumerate(bias_lists):
        for w in words:
            if not w:
                continue
            _tokens, ids = fr.tokenizer.tokenize(w)
            for tid in ids:
                if 0 <= tid < vocab_size:
                    b[i, tid] = max(b[i, tid], float(alpha))
    return b


def _decode_arm_cache(fr, waves, lists, alpha, tag, seed, n_bias, set_name,
                      arm, no_cache, tokenizer_zh):
    """Cached arm decode (hypothesis token lists)."""
    import zh_lang
    cache_dir = common.OUT_DIR / "cache"
    path = cache_dir / (f"hyps_aedzh_s{seed}_n{n_bias}__{tag}_{set_name}"
                        f"_{arm}_a{alpha:g}.json")
    if path.exists() and not no_cache:
        return json.loads(path.read_text(encoding="utf-8"))
    tmpdir = Path(tempfile.mkdtemp(prefix=f"aedzh_{arm}_{set_name}_"))
    paths = _dump_wavs(waves, tmpdir)
    vocab_size = int(fr.model.decoder.tgt_word_prj.out_features)
    t0 = time.time()
    texts: list[str] = []
    for b in range(0, len(paths), BATCH):
        chunk_paths = paths[b:b + BATCH]
        chunk_lists = lists[b:b + BATCH] if lists else None
        bias = None
        if chunk_lists:
            bias = _bias_matrix(fr, chunk_lists, alpha, vocab_size)
        texts.extend(_aed_decode(fr, chunk_paths, bias))
    hyps = [tokenizer_zh(t) for t in texts]
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(hyps, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    log(f"decoded {len(paths)} {set_name} items arm={arm} N={n_bias} "
        f"({time.time() - t0:.0f}s)")
    return hyps


def main() -> int:
    global OUT_DIR
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="20261221")
    ap.add_argument("--n-sweep", default="100")
    ap.add_argument("--tag", default="v2zh")
    ap.add_argument("--limit-pos", type=int, default=None)
    ap.add_argument("--limit-anti", type=int, default=None)
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    OUT_DIR = Path(args.out_dir)
    seeds = [int(s) for s in args.seeds.split(",")]
    ns = [int(x) for x in args.n_sweep.split(",")]

    import run_v2_zh
    import zh_lang
    vargs = argparse.Namespace(tag=args.tag, limit_pos=args.limit_pos,
                               limit_anti=args.limit_anti,
                               checkpoint_dir=args.checkpoint_dir)
    ctx = run_v2_zh.build_ctx_zh(vargs, need_model=False, need_asr=False)
    # production word-gate thresholds (cache-only). Only the N=100
    # calibration blob exists on this server (cal_scores_zh_n100__v2zh);
    # restrict ns to cached, positive N values.
    cached_ns = tuple(n for n in ns if n > 0) or (100,)
    thr = run_v2_zh.compute_gate_thresholds_zh(ctx, ns=cached_ns)

    import torch
    torch.serialization.add_safe_globals([argparse.Namespace])
    from fireredasr.models.fireredasr import FireRedAsr
    fr = FireRedAsr.from_pretrained("aed", AED_MODEL_DIR)
    log(f"AED loaded; decoder vocab = "
        f"{fr.model.decoder.tgt_word_prj.out_features}")

    results: dict = {"meta": {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": seeds, "n_sweep": ns, "alpha": ALPHA,
        "model": AED_MODEL_DIR,
        "acquisition": "FireRedASR-AED-L (Apache-2.0) via "
                       "scripts/aed_download_resilient.sh (hf-mirror, "
                       "resumable); smoke CER 0.0083 dev / 4.74GiB",
        "wiring": "gate-delegated sparse logits fusion via tgt_word_prj "
                  "forward hook (greedy only; no third-party edits); "
                  "span-boost path remains CTC-base (dyn_vocab.py header)",
        "attribution": "JEPA-Bias's own injection path on the AED family "
                       "(proposal §4.3a) -- NOT DVPA (Lin et al. IS 2025 "
                       "§2.3, needs CTC confidences; zh CTC now available "
                       "via C2.4 spotter)",
    }, "runs": {}}

    for seed in seeds:
        for n_bias in ns:
            k_pos, k_anti = run_v2_zh.subset_for(
                n_bias, len(ctx["pos_waves"]), len(ctx["anti_waves"]))
            pos_w, anti_w = ctx["pos_waves"][:k_pos], ctx["anti_waves"][:k_anti]
            pos_items = ctx["pos_items"][:k_pos]
            anti_items = ctx["anti_items"][:k_anti]
            pos_refs = ctx["pos_refs"][:k_pos]
            pos_spans = ctx["pos_spans"][:k_pos]
            anti_refs = ctx["anti_refs"][:k_anti]
            bias_pos, bias_anti, _nm = run_v2_zh.bias_lists_for_zh(
                seed, n_bias, ctx)
            bias_pos, bias_anti = bias_pos[:k_pos], bias_anti[:k_anti]
            disc_pos, car_pos = run_v2_zh.get_e2e_scores_zh(
                seed, n_bias, "pos", ctx)
            disc_anti, car_anti = run_v2_zh.get_e2e_scores_zh(
                seed, n_bias, "anti", ctx)
            inj_gated_pos = v2.injection_lists(
                "jepa_word_gate", disc_pos, car_pos, bias_pos, thr, n_bias)
            inj_gated_anti = v2.injection_lists(
                "jepa_word_gate", disc_anti, car_anti, bias_anti, thr,
                n_bias)
            n_fired = sum(len(x) for x in inj_gated_pos)
            log(f"N={n_bias}: gated injection fires {n_fired} words over "
                f"{k_pos} pos items")

            arm_lists = {
                "aed_no_gate": (None, None),
                "aed_always_boost": (bias_pos, bias_anti),
                "aed_jepa_word_gated": (inj_gated_pos, inj_gated_anti),
            }
            block: dict = {}
            for arm, (lp, la) in arm_lists.items():
                hp = _decode_arm_cache(fr, pos_w, lp, ALPHA, args.tag, seed,
                                       n_bias, "pos", arm, args.no_cache,
                                       zh_lang.tokenize_zh)
                ha = _decode_arm_cache(fr, anti_w, la, ALPHA, args.tag, seed,
                                       n_bias, "anti", arm, args.no_cache,
                                       zh_lang.tokenize_zh)
                inj_p = lp if arm != "aed_no_gate" else None
                inj_a = la if arm != "aed_no_gate" else None
                m = run_v2_zh.evaluate_block_zh(
                    arm, pos_refs, pos_spans, hp, pos_items, bias_pos,
                    inj_p, anti_refs, ha, anti_items, bias_anti, inj_a)
                block[arm] = {k: v for k, v in m.items() if k != "per_item"}
                log(f"{arm} N={n_bias}: recall={m['hotword_recall']} "
                    f"anti_fa={m['anti_false_accept']} "
                    f"overall_cer={m.get('overall_cer')}")
            results["runs"][f"{seed}_{n_bias}"] = block

    # comparison vs recorded Whisper-base zh arms (backbone contrast)
    comp: dict = {}
    for seed in seeds:
        p = (common.OUT_DIR / "v2_ws3_bilingual" /
             f"v2zh_results_s{seed}__{args.tag}.json")
        if p.exists():
            prev = json.loads(p.read_text(encoding="utf-8"))
            for n_s, blk in prev.get("seed_results", {}).items():
                if n_s not in [str(x) for x in ns]:
                    continue
                comp[f"{seed}_N{n_s}"] = {
                    arm: {k: v for k, v in blk[arm].items()
                          if k in ("hotword_recall", "hotword_f1",
                                   "anti_false_accept", "b_cer", "u_cer",
                                   "overall_cer", "b_wer", "u_wer",
                                   "overall_wer")}
                    for arm in blk}
    results["comparison_whisper_base_arms"] = comp

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=1,
                                                     ensure_ascii=False))
    lines = ["# B1.2 FireRedASR-AED injection wiring + zh eval", ""]
    lines += [f"model: {AED_MODEL_DIR} (Apache-2.0; smoke CER 0.0083, "
              f"4.74GiB)", f"fusion alpha={ALPHA}; greedy decode; "
              "tgt_word_prj forward-hook fusion (no third-party edits)", ""]
    lines += ["| run | arm | recall | F1 | anti_fa | b_cer | u_cer | "
              "overall_cer |", "|---|---|---|---|---|---|---|---|"]
    for key, block in results["runs"].items():
        for arm, m in block.items():
            lines.append(f"| {key} | {arm} | {m.get('hotword_recall')} | "
                         f"{m.get('hotword_f1')} | "
                         f"{m.get('anti_false_accept')} | {m.get('b_cer')} | "
                         f"{m.get('u_cer')} | {m.get('overall_cer')} |")
    if comp:
        lines += ["", "## Recorded Whisper-base zh arms (BACKBONE contrast "
                  "-- different base, not same-base head-to-head)", "",
                  "| run | arm | recall | F1 | anti_fa |",
                  "|---|---|---|---|---|"]
        for key, arms in comp.items():
            for arm, m in arms.items():
                lines.append(f"| {key} | {arm} | {m.get('hotword_recall')} | "
                             f"{m.get('hotword_f1')} | "
                             f"{m.get('anti_false_accept')} |")
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n",
                                        encoding="utf-8")
    log(f"done -> {OUT_DIR}")
    print("\n".join(lines[:30]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())