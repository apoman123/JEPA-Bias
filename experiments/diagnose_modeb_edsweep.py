"""ED-sweep diagnostic: does the Mode B residual gap grow with near-miss distance?

D4 found emb_sim/pred_sim < 1 (embeddings and predictor outputs DO differ between
true-word and near-miss conditioning) yet res_gap = r_nm - r_a ~= 0 at ed-1/ed-2.
Two explanations were considered (H-sim / H-ign); this script no longer
adjudicates between them -- see the trend-summary note below.

This probe holds the audio fixed (present items: the query word IS in the
utterance) and sweeps the near-miss word's phoneme edit distance from 1 to 5,
re-scoring each time. It REPORTS res_gap (signed mean and std), |s|, and
pred_sim vs ED descriptively. No binary H-sim/H-ign verdict is issued:
signed-mean flatness alone does not establish "predictor ignores e_h"
(|s| and pred_sim can move with ED while the signed res_gap mean stays
~0), and any 1.5x threshold on a signed mean is arbitrary.

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/diagnose_modeb_edsweep.py \
        --checkpoint outputs/experiments/verifier_116h/checkpoint.pt
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import scoring
from common import DATA_DIR, log
from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p
from jepa_bias.data.insertion import collate_scoring_batch
from jepa_bias.models.text_tower import encode_sequences
from jepa_bias.training.train_verifier import VerifierConfig, load_checkpoint
from train_verifier_exp import EXP_CONFIG, build_exp_vocab
from diagnose_modeb import phoneme_ed

HOP = 160
ED_LEVELS = (1, 2, 3, 4, 5)


def load_checkpoint_config(checkpoint: Path) -> tuple[dict, str]:
    """Return (config, source) for a checkpoint.

    Prefers ``history.json`` next to the checkpoint (carries M/L sizes);
    falls back to the S-sized EXP_CONFIG.
    """
    hist_path = Path(checkpoint).parent / "history.json"
    if hist_path.exists():
        try:
            return common.read_json(hist_path)["config"], str(hist_path)
        except (KeyError, TypeError, ValueError):
            log(f"WARN: could not read config from {hist_path}; using EXP_CONFIG")
    return dict(EXP_CONFIG), "EXP_CONFIG (S-sized default)"


def score_subset(
    model, vcfg, waves, spans_s, words, nms, frontend, phoneme_vocab, char_vocab,
    g2p, device, batch_size=32, seed=11,
) -> dict[str, np.ndarray]:
    """Score (waveform, span, query, near-miss) subsets; return residual arrays.

    Args:
        model: eval-mode VerifierModel.
        vcfg: verifier config (control_windows).
        waves: per-item 1-D waveforms (equal length).
        spans_s: per-item candidate span in seconds.
        words: per-item query (positive) word.
        nms: per-item near-miss word (the counterfactual prior).
        frontend: log-mel frontend.
        phoneme_vocab, char_vocab: text-tower vocabs.
        g2p: grapheme-to-phoneme function.
        device: torch device.
        batch_size: items per collation/scoring batch.
        seed: control-window sampling seed base.

    Returns:
        Dict with s, r_a, r_nm, res_gap, pred_sim arrays (len = n items).
    """
    n = len(waves)
    out_acc: dict[str, list] = defaultdict(list)
    for b in range(0, n, batch_size):
        chunk = list(range(b, min(b + batch_size, n)))
        rng = np.random.default_rng(seed + 77 + b)
        batch = collate_scoring_batch(
            waveforms=[waves[i] for i in chunk],
            candidate_spans_s=[spans_s[i] for i in chunk],
            candidate_words=[words[i] for i in chunk],
            nm_words=[nms[i] for i in chunk],
            frontend=frontend, phoneme_vocab=phoneme_vocab, char_vocab=char_vocab,
            control_windows=vcfg.control_windows, hop=HOP,
            sample_rate=common.SAMPLE_RATE, rng=rng, g2p_fn=g2p,
        )
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                 for k, v in batch.items()}
        with torch.no_grad():
            out = model.score(
                batch["mel"], batch["candidate_spans"], batch["control_spans"],
                batch["phoneme_ids"], batch["char_ids"],
                batch["nm_phoneme_ids"], batch["nm_char_ids"],
            )
        pred_sim = F.cosine_similarity(out["pred_pos"], out["pred_nm"], dim=-1).mean(dim=1)
        for j in range(len(chunk)):
            out_acc["s"].append(float(out["s"][j]))
            out_acc["r_a"].append(float(out["r_a_raw"][j]))
            out_acc["r_nm"].append(float(out["r_nm_raw"][j]))
            out_acc["res_gap"].append(float(out["r_nm_raw"][j]) - float(out["r_a_raw"][j]))
            out_acc["pred_sim"].append(float(pred_sim[j]))
    return {k: np.asarray(v) for k, v in out_acc.items()}


def main() -> int:
    """Sweep near-miss ED on fixed present-audio; report residual-gap trend."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=str,
                        default="outputs/experiments/verifier_116h/checkpoint.pt")
    parser.add_argument("--output-dir", type=str,
                        default=str(common.OUT_DIR / "diagnose_modeb"))
    parser.add_argument("--max-items", type=int, default=400,
                        help="cap present items for speed")
    args = parser.parse_args()

    device, gpu_name = common.get_device()
    log(f"device: {gpu_name}")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = common.read_json(DATA_DIR / "vocab" / "vocab.json")
    cmu = load_cmudict(ensure_cmudict(DATA_DIR / "cmu"))
    g2p = make_en_g2p(cmu)
    phoneme_vocab, char_vocab = build_exp_vocab(vocab, g2p)
    frontend = scoring.make_frontend()
    gate_waves, gate_items = scoring.load_set("gate")

    cfg, cfg_source = load_checkpoint_config(Path(args.checkpoint))
    log(f"model config source: {cfg_source}")
    vcfg = VerifierConfig.from_dict(cfg)
    vcfg.n_phonemes = len(phoneme_vocab)
    vcfg.n_chars = len(char_vocab)
    model = load_checkpoint(Path(args.checkpoint), vcfg, device=device)
    model.eval()

    # present items only (query word IS in the audio -> fixed target z_W).
    pres_idx = [i for i, it in enumerate(gate_items) if it["class"] == "present"]
    rng = np.random.default_rng(0)
    if len(pres_idx) > args.max_items:
        pres_idx = list(rng.choice(pres_idx, args.max_items, replace=False))
    log(f"present items for sweep: {len(pres_idx)}")

    waves = [gate_waves[i] for i in pres_idx]
    spans_s = [gate_items[i]["span_s"] for i in pres_idx]
    query_words = [gate_items[i]["word"] for i in pres_idx]

    # word pool for near-miss substitution (distractors + core, dedup).
    pool = sorted(set(vocab["distractors"]) | set(vocab["core"]))

    def safe_phon(w: str) -> list[str] | None:
        try:
            return list(g2p(w))
        except Exception:
            return None

    pool = [w for w in pool if safe_phon(w) is not None]
    pool_phon = [safe_phon(w) for w in pool]
    query_phon = [safe_phon(w) for w in query_words]

    # ED matrix: for each present item, distance to every pool word (once).
    log("computing ED matrix (present x pool) ...")
    ed_matrix = []
    for qi, qp in enumerate(query_phon):
        if qp is None:
            ed_matrix.append(None)
            continue
        ed_matrix.append([phoneme_ed(qp, pp) for pp in pool_phon])
    log("ED matrix done")

    # choose a near-miss word per (item, ED level): pool word with that exact ED.
    nm_by_level: dict[int, list[str | None]] = {K: [] for K in ED_LEVELS}
    for qi in range(len(pres_idx)):
        row = ed_matrix[qi]
        eligible = {K: [] for K in ED_LEVELS}
        if row is not None:
            for j, d in enumerate(row):
                if d in eligible:
                    eligible[d].append(j)
        r2 = np.random.default_rng(100 + qi)
        for K in ED_LEVELS:
            if eligible[K]:
                nm_by_level[K].append(pool[int(r2.choice(eligible[K]))])
            else:
                nm_by_level[K].append(None)  # no pool word at this exact ED

    report: dict = {"meta": {"checkpoint": args.checkpoint, "n_present": len(pres_idx),
                             "ed_levels": list(ED_LEVELS)}}
    print("\n" + "=" * 72)
    print("ED-SWEEP: residual gap vs near-miss phoneme ED (present audio fixed)")
    print("=" * 72)
    print(f"{'ED':>3} {'n':>5} {'res_gap(mean±std)':>22} {'|s|(mean)':>12} "
          f"{'pred_sim':>10} {'r_a':>8} {'r_nm':>8}")
    for K in ED_LEVELS:
        nms = [nm_by_level[K][i] for i in range(len(pres_idx)) if nm_by_level[K][i]]
        idx = [i for i in range(len(pres_idx)) if nm_by_level[K][i]]
        if len(nms) < 20:
            print(f"{K:>3} {len(nms):>5}   (insufficient eligible items)")
            report[f"ed{K}"] = {"n": len(nms), "note": "insufficient"}
            continue
        res = score_subset(model, vcfg, [waves[i] for i in idx], [spans_s[i] for i in idx],
                           [query_words[i] for i in idx], nms, frontend,
                           phoneme_vocab, char_vocab, g2p, device)
        rg = res["res_gap"]; ps = res["pred_sim"]; s = res["s"]
        ra = res["r_a"]; rn = res["r_nm"]
        print(f"{K:>3} {len(nms):>5}   {rg.mean():+.4f}±{rg.std():.4f}      "
              f"{np.abs(s).mean():.4f}     {ps.mean():.4f}    {ra.mean():.4f}  {rn.mean():.4f}")
        report[f"ed{K}"] = {"n": len(nms),
                            "res_gap_mean": round(float(rg.mean()), 4),
                            "res_gap_std": round(float(rg.std()), 4),
                            "abs_s_mean": round(float(np.abs(s).mean()), 4),
                            "pred_sim_mean": round(float(ps.mean()), 4),
                            "r_a_mean": round(float(ra.mean()), 4),
                            "r_nm_mean": round(float(rn.mean()), 4)}

    # Descriptive trend summary only -- NO binary H-sim/H-ign verdict.
    # Signed res_gap mean can stay flat while |s| and pred_sim move with
    # ED; report all three so flat signed-mean is not read as "no ED
    # response".
    ed1 = report.get("ed1", {}); ed5 = report.get("ed5", {})
    if ed1 and ed5:
        summary = {
            "res_gap_mean_ed1_to_ed5": [ed1.get("res_gap_mean"), ed5.get("res_gap_mean")],
            "res_gap_std_ed1_to_ed5": [ed1.get("res_gap_std"), ed5.get("res_gap_std")],
            "abs_s_mean_ed1_to_ed5": [ed1.get("abs_s_mean"), ed5.get("abs_s_mean")],
            "pred_sim_mean_ed1_to_ed5": [ed1.get("pred_sim_mean"), ed5.get("pred_sim_mean")],
        }
        if ed1.get("abs_s_mean") and ed5.get("abs_s_mean"):
            summary["abs_s_ed5_over_ed1"] = round(ed5["abs_s_mean"] / ed1["abs_s_mean"], 3)
        report["trend_summary"] = summary
        print(f"\ntrend summary (descriptive only, no H-sim/H-ign verdict): {summary}")
    print("=" * 72)

    common.write_json(out_dir / "diagnose_modeb_edsweep.json", report)
    log(f"results -> {out_dir / 'diagnose_modeb_edsweep.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())