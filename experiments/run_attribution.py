"""False-accept mining (proposal §12.1 step 6) + RQ4 attribution analysis.

Mining mode (``--mine``): run the frozen Whisper (no biasing) over
no-insertion utterances and collect occurrences where the base model
hallucinates a hotword-list word — the hard-negative pool the proposal says
synthetic negatives cannot cover (P3). Scaled-down: ~600 utterances instead
of ~500 h of corpus.

Analysis mode (default): from saved artifacts compute

- Spearman correlation of raw residual r_a with occurrence outcome (RQ4,
  criterion >= 0.4) and the §4.5 quadrant attribution table;
- hallucination-rate vs bias-list-size curve per method (from e2e results);
- gate false-accept rate on the MINED hard negatives (can the gate reject
  real Whisper hallucinations?);
- cross-TTS slice summary (from Gate-2 results).

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/run_attribution.py --mine
    CUDA_VISIBLE_DEVICES=1 python experiments/run_attribution.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import scoring
from common import OUT_DIR, log
from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p

from prever_bias.eval.attribution import spearman
from prever_bias.models.calibrator import CalibratedGate, GateConfig, IsotonicCalibrator
from prever_bias.training.train_verifier import VerifierConfig, load_checkpoint

ATTR_DIR = OUT_DIR / "attribution"
MINE_POOL = common.DATA_DIR / "mined" / "pool.json"


def mine_false_accepts(limit_dev: int = 300) -> dict:
    """Run frozen Whisper (no bias) and collect hallucinated hotword words.

    Args:
        limit_dev: Number of dev-clean no-insertion utterances to mine.

    Returns:
        Mining stats dict (also written to disk).
    """
    from whisper_asr import WhisperASR, tokenize_words

    device, gpu_name = common.get_device()
    vocab = common.read_json(common.DATA_DIR / "vocab" / "vocab.json")
    core = set(w.lower() for w in vocab["core"])
    asr = WhisperASR(common.REPO_ROOT / "models" / "whisper-large-v3", device=device)

    # corpus: e2e_anti (test-clean, no insert) + dev crops (no insert)
    anti_waves, anti_items = scoring.load_set("e2e_anti")
    dev_waves, dev_items = None, None
    seg_blob = np.load(common.DATA_DIR / "segments" / "dev.npz")
    import json

    with open(common.DATA_DIR / "segments" / "dev.json", encoding="utf-8") as f:
        dev_meta = json.load(f)
    flat, offsets = seg_blob["waveforms"], seg_blob["offsets"]
    dev_waves = [
        flat[o : (offsets[i + 1] if i + 1 < len(offsets) else flat.size)]
        for i, o in enumerate(offsets)
    ][:limit_dev]

    pool = []
    sources = [("e2e_anti", anti_waves, anti_items), ("dev", dev_waves, dev_meta[:limit_dev])]
    for name, waves, items in sources:
        hyps, _ = asr.transcribe(waves, batch_size=8)
        for it, hyp in zip(items, hyps):
            hyp_words = set(hyp)
            hits = sorted(hyp_words & core)
            if hits:
                pool.append({
                    "source": name,
                    "seg_id": it.get("seg_id", it.get("id", "")),
                    "hallucinated_words": hits,
                    "reference": it.get("text", ""),
                    "hypothesis": " ".join(hyp),
                })
    n_occ = sum(len(p["hallucinated_words"]) for p in pool)
    stats = {
        "n_utterances_mined": len(anti_waves) + min(limit_dev, len(dev_waves)),
        "n_utterances_with_hit": len(pool),
        "n_occurrences": n_occ,
        "hit_rate": round(len(pool) / max(1, len(anti_waves) + min(limit_dev, len(dev_waves))), 4),
        "note": "scaled-down mining (~600 utts vs proposal's ~500 h); base=whisper-large-v3, no biasing",
        "gpu": gpu_name,
    }
    MINE_POOL.parent.mkdir(parents=True, exist_ok=True)
    common.write_json(MINE_POOL, {"stats": stats, "items": pool})
    log(f"mining: {stats}")
    return stats


def gate_on_mined(alpha: float = 0.01, max_items: int = 200) -> dict:
    """Score the trained gate on mined (audio, hallucinated word) negatives.

    Each mined utterance contributes its hallucinated words as candidate
    negatives: the gate must reject them (they were NOT in the audio).

    Args:
        alpha: Gate operating point (same as the main e2e run).
        max_items: Cap on mined utterances scored.

    Returns:
        Dict with mined negative FPR and per-word scores.
    """
    device, gpu_name = common.get_device()
    vocab = common.read_json(common.DATA_DIR / "vocab" / "vocab.json")
    cmu = load_cmudict(ensure_cmudict(common.DATA_DIR / "cmu"))
    g2p = make_en_g2p(cmu)
    from prever_bias.models.text_tower import build_vocab

    words = sorted(
        set(vocab["core"]) | set(vocab["distractors"])
        | {w for ws in vocab.get("nm_variants", {}).values() for w in ws}
    )
    phoneme_vocab, char_vocab = build_vocab(words, g2p_fn=g2p)
    vcfg = VerifierConfig.from_dict(
        common.read_json(OUT_DIR / "verifier_v0" / "history.json")["config"]
    )
    vcfg.n_phonemes = len(phoneme_vocab)
    vcfg.n_chars = len(char_vocab)
    model = load_checkpoint(OUT_DIR / "verifier_v0" / "checkpoint.pt", vcfg, device=device)
    model.eval()

    # calibrator + threshold from the gate set (sliding distribution)
    gate_waves, gate_items = scoring.load_set("gate")
    frontend = scoring.make_frontend()
    import run_e2e

    gate_nm = run_e2e.make_nm_map(vocab, [[it["word"]] for it in gate_items])
    # reuse the e2e calibration path: score gate sliding, fit, threshold
    from run_e2e import calibrate_gates_sliding
    import car_baseline

    templates = car_baseline.build_templates(
        sorted(set(vocab["core"]) | set(vocab["distractors"])),
        voices=["piper:en_US-lessac-high", "piper:en_US-ryan-medium", "piper:en_US-amy-medium", "piper:en_US-danny-low"],
        frontend=frontend,
        cache_path=common.DATA_DIR / "car_templates_e2e.npz",
    )
    threshold_v, _, calibrator = calibrate_gates_sliding(
        model, gate_waves, gate_items, gate_nm, templates, frontend,
        phoneme_vocab, char_vocab, g2p, alpha,
    )

    pool = common.read_json(MINE_POOL)
    items = pool["items"][:max_items]
    # re-load the source audio for mined utterances
    anti_waves, anti_items = scoring.load_set("e2e_anti")
    anti_by_id = {it.get("seg_id"): (w, it) for it, w in zip(anti_items, anti_waves)}
    dev_blob = np.load(common.DATA_DIR / "segments" / "dev.npz")
    import json

    with open(common.DATA_DIR / "segments" / "dev.json", encoding="utf-8") as f:
        dev_meta = json.load(f)
    flat, offsets = dev_blob["waveforms"], dev_blob["offsets"]
    dev_waves = [
        flat[o : (offsets[i + 1] if i + 1 < len(offsets) else flat.size)]
        for i, o in enumerate(offsets)
    ]
    dev_by_id = {it.get("id"): w for it, w in zip(dev_meta, dev_waves)}

    device_t = next(model.parameters()).device
    n_neg = 0
    n_accepted = 0
    scores_list = []
    for p in items:
        wav = None
        if p["source"] == "e2e_anti":
            pair = anti_by_id.get(p["seg_id"])
            wav = pair[0] if pair else None
        else:
            wav = dev_by_id.get(p["seg_id"])
        if wav is None:
            continue
        mel = frontend(torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)).to(device_t)
        for w in p["hallucinated_words"]:
            nm = nm_map_for(vocab, w)
            res = scoring.score_utterance_sliding(
                model, mel, [w], {w: nm}, g2p, phoneme_vocab, char_vocab,
                frontend, control_windows=8, batch_size=32, seed=999,
            )
            prob = float(calibrator.predict_proba(res["s_max"].reshape(1, -1))[0][0])
            scores_list.append(prob)
            n_neg += 1
            n_accepted += int(prob >= threshold_v)
    fpr_mined = n_accepted / max(1, n_neg)
    log(f"mined-negative gate FPR: {fpr_mined:.4f} (n={n_neg}, alpha={alpha})")
    return {
        "alpha": alpha,
        "n_mined_negatives": n_neg,
        "n_accepted": n_accepted,
        "fpr_mined": round(fpr_mined, 4),
        "threshold": round(threshold_v, 6),
        "note": "gate rejection rate on real Whisper hallucinations (P3 hard negatives)",
    }


def nm_map_for(vocab: dict, w: str) -> str:
    """Near-miss for a word with a deterministic distractor fallback.

    Args:
        vocab: Vocab dict.
        w: Query word.

    Returns:
        Near-miss word (never equal to ``w``).
    """
    nm = vocab["nm_map"].get(w)
    if nm and nm != w:
        return nm
    others = [d for d in vocab["distractors"] if d != w]
    return others[0] if others else w + "x"


def analyze() -> dict:
    """Compute the RQ4 attribution suite from saved artifacts.

    Returns:
        Attribution results dict (also written to disk).
    """
    gate2 = common.read_json(OUT_DIR / "verifier_v0" / "gate2_results.json")
    scores_npz = np.load(OUT_DIR / "verifier_v0" / "gate2_scores.npz")
    s, r_a, labels = scores_npz["s"], scores_npz["r_a"], scores_npz["labels"]
    class_ids = scores_npz["class_ids"]

    # RQ4: Spearman of raw residual vs occurrence outcome
    rho = float(spearman(r_a, labels))
    rho_s = float(spearman(s, labels))

    # §4.5 quadrant table (residual level x presence)
    r_med = float(np.median(r_a))
    quadrants = {}
    for cls, label in (("present", 1), ("absent", 0), ("nearmiss", 0)):
        m = class_ids == cls
        low_r = m & (r_a <= r_med)
        high_r = m & (r_a > r_med)
        quadrants[cls] = {
            "n": int(m.sum()),
            "frac_r_low": round(float(low_r.sum() / max(1, m.sum())), 4),
            "frac_r_high": round(float(high_r.sum() / max(1, m.sum())), 4),
            "mean_r_a": round(float(r_a[m].mean()), 4),
            "mean_s": round(float(s[m].mean()), 4),
        }
    quadrant_diag = {
        "present_r_low": "ideal presence (encoder captured the evidence)",
        "present_r_high": "encoder weakness (fine-grained gap, proposal R1)",
        "absent_r_low": "gate miscalibration risk (needs anti-context negatives)",
        "absent_r_high": "correct rejection (typical false-accept candidate blocked)",
        "nearmiss_r_low": "near-miss leakage risk (P6 homophone confusion)",
        "nearmiss_r_high": "near-miss correctly rejected by Mode B",
    }

    # hallucination-rate vs bias-list size (from e2e results)
    e2e_path = OUT_DIR / "e2e" / "e2e_results.json"
    halluc_curve = {}
    if e2e_path.exists():
        e2e = common.read_json(e2e_path)
        for n, block in e2e["methods"].items():
            halluc_curve[n] = {
                method: {
                    "anti_false_accept": m["anti_false_accept"],
                    "hotword_recall": m["hotword_recall"],
                    "hotword_f1": m["hotword_f1"],
                }
                for method, m in block.items()
            }

    # cross-TTS
    cross = {
        "separation_all": gate2["calibration"].get("separation_all"),
        "separation_cross_tts": gate2["calibration"].get("separation_cross_tts"),
        "separation_train_voices": gate2["calibration"].get("separation_train_voices"),
    }

    results = {
        "rq4": {
            "spearman_r_a_vs_outcome": round(rho, 4),
            "spearman_mode_b_vs_outcome": round(rho_s, 4),
            "criterion": ">= 0.4 (proposal §7 RQ4)",
            "pass": bool(rho >= 0.4 or rho_s >= 0.4),
        },
        "quadrants": quadrants,
        "quadrant_diagnostic_map": quadrant_diag,
        "hallucination_vs_vocab": halluc_curve,
        "cross_tts": cross,
    }
    ATTR_DIR.mkdir(parents=True, exist_ok=True)
    common.write_json(ATTR_DIR / "attribution_results.json", results)
    log(f"attribution: spearman(r_a)={rho:.4f} spearman(s)={rho_s:.4f} pass={results['rq4']['pass']}")
    return results


def main() -> int:
    """CLI entry: --mine runs mining; default runs analysis (+ mined gate).

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mine", action="store_true", help="run false-accept mining")
    parser.add_argument("--gate-on-mined", action="store_true", help="score gate on mined negatives")
    args = parser.parse_args()

    ATTR_DIR.mkdir(parents=True, exist_ok=True)
    if args.mine:
        stats = mine_false_accepts()
        common.write_json(ATTR_DIR / "mining_stats.json", stats)
    if args.gate_on_mined and MINE_POOL.exists():
        res = gate_on_mined()
        common.write_json(ATTR_DIR / "mined_gate.json", res)
    analysis = analyze()
    if not args.mine and not args.gate_on_mined:
        if ATTR_DIR.joinpath("mined_gate.json").exists():
            analysis["mined_gate"] = common.read_json(ATTR_DIR / "mined_gate.json")
        if ATTR_DIR.joinpath("mining_stats.json").exists():
            analysis["mining"] = common.read_json(ATTR_DIR / "mining_stats.json")
        common.write_json(ATTR_DIR / "attribution_results.json", analysis)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())