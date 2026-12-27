"""Mode B failure root-cause diagnostics (RQ1 / proposal §6.5 post-mortem).

Mode B scores presence with the counterfactual gap s = z(r_nm) - z(r_a), where
r_a and r_nm are cosine residuals of the predictor conditioned on the true-word
embedding e_h vs the near-miss embedding e_h_nm, both against the SAME clean
window latents z_W. Empirically s sits at ~0.5 AUC across encoder scales
(9.75h 0.527, 116h 0.515) with present ~= nearmiss. These four probes localize
WHERE the discriminative signal dies in the pipeline:

  D1 encoder separability : linear probe on pooled clean window latents z_W —
     does the frozen encoder representation carry the w-vs-w' acoustic
     difference at all (representation-level acoustic-equivalence test)?
  D2 score distribution   : s / r_a / r_nm distributions by class x ED; the
     present-vs-nearmiss overlap in pooled-sigma units + permutation baseline.
  D3 ED-stratified AUC    : Mode B AUC recomputed inside phoneme-ED strata
     (ed-1 / ed-2 / ed-3+). Core hypothesis: ed-1 near-misses are acoustically
     equivalent so s carries no signal, while dissimilar pairs are easy — a
     mixed pool averages to ~0.5.
  D4 where the signal dies: cos(e_h, e_h_nm) (text-tower embedding sim) vs
     cos(pred_pos, pred_nm) (predictor output sim), stratified by ED — localizes
     the failure to text-tower / predictor / encoder.

Outputs a JSON + a printed summary under outputs/experiments/diagnose_modeb/.

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/diagnose_modeb.py \
        --checkpoint outputs/experiments/verifier_116h/checkpoint.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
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
from jepa_bias.eval.verifier_eval import roc_auc, score_separation
from jepa_bias.training.train_verifier import (
    VerifierConfig,
    VerifierModel,
    load_checkpoint,
)
from train_verifier_exp import EXP_CONFIG, build_exp_vocab

HOP = 160  # 10 ms at 16 kHz (matches scoring.HOP)
ED_STRATA = (("ed1", 1, 1), ("ed2", 2, 2), ("ed3plus", 3, 99))


def phoneme_ed(a: list[str], b: list[str]) -> int:
    """Levenshtein edit distance between two phoneme-symbol sequences.

    Args:
        a: First phoneme sequence (e.g. CMU symbols for the query word).
        b: Second phoneme sequence (near-miss word).

    Returns:
        Integer edit distance (substitution / insertion / deletion cost 1).
    """
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def linear_probe_auc(
    features: np.ndarray, labels: np.ndarray, seed: int = 0, epochs: int = 400
) -> tuple[float, float]:
    """Train a standardized linear probe (logistic regression), report AUCs.

    Args:
        features: (N, d) probe input (pooled window latents).
        labels: (N,) binary targets {0, 1}.
        seed: RNG seed for the train/test split.
        epochs: Adam steps on the training half.

    Returns:
        Tuple (test_auc, train_auc). NaN if a class is missing in a split.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(features))
    half = len(idx) // 2
    tr, te = idx[:half], idx[half:]
    if len(np.unique(labels[tr])) < 2 or len(np.unique(labels[te])) < 2:
        return float("nan"), float("nan")
    X = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    X = (X - mu) / sd
    probe = torch.nn.Linear(X.shape[1], 1)
    opt = torch.optim.Adam(probe.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(probe(X[tr]).squeeze(-1), y[tr])
        loss.backward()
        opt.step()
    with torch.no_grad():
        p_te = torch.sigmoid(probe(X[te]).squeeze(-1)).numpy()
        p_tr = torch.sigmoid(probe(X[tr]).squeeze(-1)).numpy()
    return float(roc_auc(p_te, labels[te])), float(roc_auc(p_tr, labels[tr]))


def _stats(x: list[float] | np.ndarray) -> dict:
    """Mean / std / count summary for a score array."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return {"n": 0, "mean": None, "std": None}
    return {"n": int(len(x)), "mean": round(float(x.mean()), 4), "std": round(float(x.std()), 4)}


def main() -> int:
    """Run the four Mode B diagnostics and write a JSON + summary report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=str,
        default="outputs/experiments/verifier_116h/checkpoint.pt",
        help="Verifier checkpoint to diagnose",
    )
    parser.add_argument("--output-dir", type=str,
                        default=str(common.OUT_DIR / "diagnose_modeb"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device, gpu_name = common.get_device()
    log(f"device: {gpu_name}")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- setup (mirrors train_verifier_exp.py) ----------------------------
    vocab = common.read_json(DATA_DIR / "vocab" / "vocab.json")
    cmu = load_cmudict(ensure_cmudict(DATA_DIR / "cmu"))
    g2p = make_en_g2p(cmu)
    phoneme_vocab, char_vocab = build_exp_vocab(vocab, g2p)
    frontend = scoring.make_frontend()
    gate_waves, gate_items = scoring.load_set("gate")
    log(f"gate items={len(gate_items)}")

    cfg = dict(EXP_CONFIG)
    # WS-D D1.4b: for scaling-ladder checkpoints (M/L sizes), rebuild the
    # model from the training-run config recorded next to the checkpoint --
    # EXP_CONFIG is S-sized and would fail to load larger state dicts.
    hist_path = Path(args.checkpoint).parent / "history.json"
    cfg_source = "EXP_CONFIG (S-sized default)"
    if hist_path.exists():
        try:
            cfg = common.read_json(hist_path)["config"]
            cfg_source = str(hist_path)
        except (KeyError, TypeError, ValueError):
            log(f"WARN: could not read config from {hist_path}; using EXP_CONFIG")
    log(f"model config source: {cfg_source}")
    vcfg = VerifierConfig.from_dict(cfg)
    vcfg.n_phonemes = len(phoneme_vocab)
    vcfg.n_chars = len(char_vocab)
    model = load_checkpoint(Path(args.checkpoint), vcfg, device=device)
    model.eval()
    log(f"loaded checkpoint {args.checkpoint}")

    # ---- score the gate set, extracting every intermediate ----------------
    n = len(gate_waves)
    rec: dict[str, list] = defaultdict(list)
    for b in range(0, n, args.batch_size):
        chunk = list(range(b, min(b + args.batch_size, n)))
        rng = np.random.default_rng(11 + 77 + b)  # match score_gate_set seed
        batch = collate_scoring_batch(
            waveforms=[gate_waves[i] for i in chunk],
            candidate_spans_s=[gate_items[i]["span_s"] for i in chunk],
            candidate_words=[gate_items[i]["word"] for i in chunk],
            nm_words=[gate_items[i]["nm_word"] for i in chunk],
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
        e_h_pos, e_h_nm = out["e_h_pos"], out["neg_embs"][:, 0]
        emb_sim = F.cosine_similarity(e_h_pos, e_h_nm, dim=-1)          # (B,)
        pred_sim = F.cosine_similarity(out["pred_pos"], out["pred_nm"], dim=-1).mean(dim=1)
        zW_pooled = out["target"].mean(dim=1)                           # (B, d)
        for j, i in enumerate(chunk):
            it = gate_items[i]
            w, nmw = it["word"], it["nm_word"]
            try:
                ed = phoneme_ed(list(g2p(w)), list(g2p(nmw)))
            except Exception:
                ed = -1
            rec["s"].append(float(out["s"][j]))
            rec["r_a"].append(float(out["r_a_raw"][j]))
            rec["r_nm"].append(float(out["r_nm_raw"][j]))
            rec["res_gap"].append(float(out["r_nm_raw"][j]) - float(out["r_a_raw"][j]))
            rec["emb_sim"].append(float(emb_sim[j]))
            rec["pred_sim"].append(float(pred_sim[j]))
            rec["zW"].append(zW_pooled[j].cpu().numpy())
            rec["cls"].append(it["class"])
            rec["word"].append(w)
            rec["nm_word"].append(nmw)
            rec["ed"].append(ed)

    s = np.asarray(rec["s"]); r_a = np.asarray(rec["r_a"]); r_nm = np.asarray(rec["r_nm"])
    res_gap = np.asarray(rec["res_gap"])
    emb_sim = np.asarray(rec["emb_sim"]); pred_sim = np.asarray(rec["pred_sim"])
    zW = np.stack(rec["zW"])
    cls = np.asarray(rec["cls"]); ed = np.asarray(rec["ed"])
    label = np.asarray([1 if c == "present" else 0 for c in cls])

    report: dict = {"meta": {"checkpoint": args.checkpoint, "n": int(n),
                             "class_counts": dict(Counter(cls.tolist())),
                             "ed_counts": dict(Counter(ed.tolist()))}}

    # ---- D3: ED-stratified Mode B AUC -------------------------------------
    d3: dict = {}
    for name, lo, hi in ED_STRATA:
        m = (ed >= lo) & (ed <= hi)
        if m.sum() < 20 or len(np.unique(label[m])) < 2:
            d3[name] = {"n": int(m.sum()), "note": "insufficient"}
            continue
        auc_all = float(roc_auc(s[m], label[m]))
        # present vs nearmiss only (the core Mode B question)
        pm = m & ((cls == "present") | (cls == "nearmiss"))
        auc_pm = (float(roc_auc(s[pm], (cls[pm] == "present").astype(int)))
                  if len(np.unique((cls[pm] == "present").astype(int))) == 2 else None)
        d3[name] = {"n": int(m.sum()), "auc_present_vs_rest": round(auc_all, 4),
                    "auc_present_vs_nearmiss": round(auc_pm, 4) if auc_pm is not None else None,
                    "mean_s": _stats(s[m])}
    report["D3_ed_stratified_auc"] = d3

    # ---- D4: where the signal dies (embedding vs predictor sim) -----------
    d4: dict = {}
    for name, lo, hi in ED_STRATA:
        m = (ed >= lo) & (ed <= hi)
        if m.sum() < 5:
            d4[name] = {"n": int(m.sum()), "note": "insufficient"}
            continue
        d4[name] = {
            "n": int(m.sum()),
            "emb_sim_cos_eh_ehnm": _stats(emb_sim[m]),
            "pred_sim_cos_pos_nm": _stats(pred_sim[m]),
            "res_gap_rnm_ra": _stats(res_gap[m]),
        }
    # correlation: bigger embedding difference -> bigger residual gap?
    d4["corr_emb_sim_vs_res_gap"] = round(float(np.corrcoef(emb_sim, res_gap)[0, 1]), 4)
    d4["corr_pred_sim_vs_res_gap"] = round(float(np.corrcoef(pred_sim, res_gap)[0, 1]), 4)
    report["D4_signal_localization"] = d4

    # ---- D2: score distribution by class + present/nearmiss overlap -------
    d2: dict = {}
    for c in ("present", "absent", "nearmiss"):
        m = cls == c
        d2[c] = {"s": _stats(s[m]), "r_a": _stats(r_a[m]), "r_nm": _stats(r_nm[m]),
                 "res_gap": _stats(res_gap[m])}
    pm = (cls == "present") | (cls == "nearmiss")
    pres = s[cls == "present"]; near = s[cls == "nearmiss"]
    d2["present_vs_nearmiss_separation_pooled_sigma"] = round(
        float(score_separation(pres, near)), 4)
    d2["present_vs_nearmiss_mean_gap"] = round(float(pres.mean() - near.mean()), 4)
    # permutation baseline for the present-vs-nearmiss AUC (is it above chance?)
    rng = np.random.default_rng(0)
    perm_aucs = []
    y_pm = (cls[pm] == "present").astype(int)
    for _ in range(200):
        yp = rng.permutation(y_pm)
        if len(np.unique(yp)) == 2:
            perm_aucs.append(roc_auc(s[pm], yp))
    d2["present_vs_nearmiss_auc"] = round(float(roc_auc(s[pm], y_pm)), 4)
    d2["permutation_baseline_auc_mean"] = round(float(np.mean(perm_aucs)), 4)
    d2["permutation_baseline_auc_p95"] = round(float(np.percentile(perm_aucs, 95)), 4)
    report["D2_distribution"] = d2

    # ---- D1: encoder separability probe on pooled z_W ---------------------
    d1: dict = {}
    for name, lo, hi in ED_STRATA:
        m = (ed >= lo) & (ed <= hi)
        pmask = m & ((cls == "present") | (cls == "nearmiss"))
        if pmask.sum() < 40:
            d1[name] = {"n": int(pmask.sum()), "note": "insufficient"}
            continue
        feats = zW[pmask]
        labs = (cls[pmask] == "present").astype(int)
        te_auc, tr_auc = linear_probe_auc(feats, labs, seed=1)
        # permutation baseline (shuffle labels)
        rngp = np.random.default_rng(2)
        perm = []
        for _ in range(30):
            lp = rngp.permutation(labs)
            if len(np.unique(lp)) == 2:
                perm.append(linear_probe_auc(feats, lp, seed=3)[0])
        d1[name] = {"n": int(pmask.sum()),
                    "probe_test_auc_present_vs_nearmiss": round(te_auc, 4) if te_auc == te_auc else None,
                    "probe_train_auc": round(tr_auc, 4) if tr_auc == tr_auc else None,
                    "probe_perm_baseline_mean": round(float(np.nanmean(perm)), 4)}
    report["D1_encoder_probe"] = d1

    # ---- write + summary ---------------------------------------------------
    common.write_json(out_dir / "diagnose_modeb_results.json", report)
    log(f"results -> {out_dir / 'diagnose_modeb_results.json'}")

    print("\n" + "=" * 72)
    print("MODE B FAILURE DIAGNOSTICS — SUMMARY")
    print("=" * 72)
    print(f"class counts: {report['meta']['class_counts']}")
    print(f"ED counts:    {report['meta']['ed_counts']}")
    print("\n--- D3: ED-stratified Mode B AUC (core hypothesis test) ---")
    for name, _, _ in ED_STRATA:
        v = d3.get(name, {})
        print(f"  {name:9s} n={v.get('n'):>4}  "
              f"present_vs_rest={v.get('auc_present_vs_rest')}  "
              f"present_vs_nearmiss={v.get('auc_present_vs_nearmiss')}")
    print("\n--- D4: where the signal dies (cosine sims, by ED) ---")
    for name, _, _ in ED_STRATA:
        v = d4.get(name, {})
        es = v.get("emb_sim_cos_eh_ehnm", {}); ps = v.get("pred_sim_cos_pos_nm", {})
        rg = v.get("res_gap_rnm_ra", {})
        print(f"  {name:9s} emb_sim={es.get('mean')}±{es.get('std')}  "
              f"pred_sim={ps.get('mean')}±{ps.get('std')}  res_gap={rg.get('mean')}±{rg.get('std')}")
    print(f"  corr(emb_sim, res_gap)={d4['corr_emb_sim_vs_res_gap']}  "
          f"corr(pred_sim, res_gap)={d4['corr_pred_sim_vs_res_gap']}")
    print("\n--- D2: present-vs-nearmiss overlap ---")
    print(f"  AUC={d2['present_vs_nearmiss_auc']}  "
          f"perm_baseline_mean={d2['permutation_baseline_auc_mean']} "
          f"p95={d2['permutation_baseline_auc_p95']}")
    print(f"  separation(pooled sigma)={d2['present_vs_nearmiss_separation_pooled_sigma']}  "
          f"mean_gap={d2['present_vs_nearmiss_mean_gap']}")
    for c in ("present", "absent", "nearmiss"):
        print(f"  {c:9s} s={d2[c]['s']['mean']}±{d2[c]['s']['std']}  "
              f"r_a={d2[c]['r_a']['mean']}  r_nm={d2[c]['r_nm']['mean']}  "
              f"res_gap={d2[c]['res_gap']['mean']}")
    print("\n--- D1: encoder probe on pooled z_W (present vs nearmiss) ---")
    for name, _, _ in ED_STRATA:
        v = d1.get(name, {})
        print(f"  {name:9s} n={v.get('n'):>4}  probe_test_auc={v.get('probe_test_auc_present_vs_nearmiss')}  "
              f"train={v.get('probe_train_auc')}  perm_baseline={v.get('probe_perm_baseline_mean')}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())