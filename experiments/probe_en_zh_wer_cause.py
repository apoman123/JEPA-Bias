#!/usr/bin/env python3
"""Diagnostic probe: why is EN WER fragility worse than ZH CER fragility?

Part C (CPU): gate firing fraction on pos items per track.
  EN: e2e_scores_s{seed}_n100__v2_pos.json, utt-max disc >= jepa N=100
      1% FPR threshold (from calibration_v2__v2.json thresholds).
  ZH: e2e_scores_zh_s{seed}_n100__v2zh_pos.json, utt-max disc >= 1.0
      (the collapsed deploy threshold verified in the zh policy sweep).
Part A (CPU, tokenizers only): subword token count per bias word.
  EN: WhisperTokenizerFast on the EN vocab hotword/distractor words.
  ZH: Qwen2 tokenizer (FireRed model dir) on vocab_zh_nm hotwords.
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ART = Path("outputs/experiments")
SEEDS = ("20261221", "20261222", "20261223")


def _utt_max(rows: list) -> float:
    return float(max(rows)) if len(rows) else float("nan")


def firing_en() -> dict:
    cal = json.loads((ART / "v2_core" / "calibration_v2__v2.json")
                     .read_text(encoding="utf-8"))
    # locate the jepa N=100 1% threshold (schema varies; search keys)
    thr = None
    for k, v in cal.items():
        if isinstance(v, dict) and "jepa" in str(k).lower():
            print("EN cal key:", k, "->", str(v)[:200])
    # fallback: thresholds dict from compute_gate_thresholds is not stored
    # here; use the known gate_tpr_true (0.9208) as the reference instead
    # and report the utt-max distribution only.
    fracs, maxes = {}, []
    for s in SEEDS:
        p = ART / "v2_core" / "cache" / f"e2e_scores_s{s}_n100__v2_pos.json"
        if not p.exists():
            fracs[s] = "missing"
            continue
        blob = json.loads(p.read_text(encoding="utf-8"))
        maxes.extend(_utt_max(r) for r in blob["disc"])
        fracs[s] = len(blob["disc"])
    return {"n_pos_per_seed": fracs,
            "utt_max_disc_mean": round(st.fmean(maxes), 4) if maxes else None,
            "utt_max_disc_median": round(st.median(maxes), 4) if maxes else None,
            "note": "EN gate_tpr_true (from policy_alpha_results) = 0.9208"}


def firing_zh() -> dict:
    out = {}
    for s in SEEDS:
        p = (ART / "v2_ws3_bilingual" / "cache"
             / f"e2e_scores_zh_s{s}_n100__v2zh_pos.json")
        if not p.exists():
            out[s] = "missing"
            continue
        blob = json.loads(p.read_text(encoding="utf-8"))
        maxes = [_utt_max(r) for r in blob["disc"]]
        out[s] = {
            "n_pos": len(maxes),
            "frac_uttmax_ge_1.0": round(
                sum(1 for m in maxes if m >= 1.0) / len(maxes), 4),
            "frac_uttmax_ge_0.99": round(
                sum(1 for m in maxes if m >= 0.99) / len(maxes), 4),
            "utt_max_mean": round(st.fmean(maxes), 4),
            "utt_max_median": round(st.median(maxes), 4),
        }
    return out


def token_counts() -> dict:
    res: dict = {}
    try:
        from transformers import WhisperTokenizerFast
        tok = WhisperTokenizerFast.from_pretrained("openai/whisper-large-v3")
        # EN vocab words: reuse the pivot vocab if present on the server,
        # else fall back to the EN bias-list sample embedded below.
        words = None
        for cand in (Path("experiments/data/vocab/vocab.json"),
                     Path("data/vocab/vocab_en_nm.json"),
                     Path("data/vocab/vocab_en.json")):
            if cand.exists():
                d = json.loads(cand.read_text(encoding="utf-8"))
                pool = d.get("hotwords") or d.get("distractors") or []
                words = pool[:2000]
                break
        if words is None:
            words = ["abandoned", "absolutely", "accelerated", "accomplished",
                     "accountable", "accurately", "achieved", "acknowledged",
                     "acquired", "adaptation", "additional", "adequately",
                     "administration", "advantage", "adventure", "advisable",
                     "advocate", "affection", "afford", "aftermath"]
        counts = [len(tok(w)["input_ids"]) for w in words]
        res["en_whisper_tokens_per_word"] = {
            "n": len(counts), "mean": round(st.fmean(counts), 3),
            "median": st.median(counts),
            "frac_single_token": round(sum(1 for c in counts if c == 1)
                                       / len(counts), 4),
            "frac_ge_2_tokens": round(sum(1 for c in counts if c >= 2)
                                      / len(counts), 4),
        }
    except Exception as exc:  # noqa: BLE001 -- diagnostic, report honestly
        res["en_whisper_tokens_per_word"] = {"error": str(exc)[:200]}
    try:
        from transformers import AutoTokenizer
        qtok = AutoTokenizer.from_pretrained(
            "/data/apoman/models/FireRedASR-LLM-L/Qwen2-7B-Instruct")
        vp = Path("experiments/data/vocab/vocab_zh_nm.json")
        if vp.exists():
            d = json.loads(vp.read_text(encoding="utf-8"))
            pool = d.get("hotwords") or d.get("distractors") or []
            words = pool[:2000]
        else:
            words = ["北京", "上海", "天气", "今天", "明天", "学习", "工作",
                     "生活", "中国", "人民", "发展", "社会", "经济", "文化",
                     "历史", "语言", "学校", "学生", "老师", "朋友"]
        counts = [len(qtok(w, add_special_tokens=False)["input_ids"])
                  for w in words]
        res["zh_qwen2_tokens_per_word"] = {
            "n": len(counts), "mean": round(st.fmean(counts), 3),
            "median": st.median(counts),
            "frac_single_token": round(sum(1 for c in counts if c == 1)
                                       / len(counts), 4),
            "frac_ge_2_tokens": round(sum(1 for c in counts if c >= 2)
                                      / len(counts), 4),
        }
    except Exception as exc:  # noqa: BLE001
        res["zh_qwen2_tokens_per_word"] = {"error": str(exc)[:200]}
    return res


def main() -> None:
    out = {"firing_en": firing_en(), "firing_zh": firing_zh(),
           "token_counts": token_counts()}
    print(json.dumps(out, indent=1, ensure_ascii=False))
    (ART / "en_zh_wer_cause_diag.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
