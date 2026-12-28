"""C3.4: conformal LTT/CRC threshold-selection evaluation on gate score arrays.

WS-C C3.4 (pivot plan §5). Evaluates the NEW conformal rank rule and the LTT
rule (src/jepa_bias/eval/conformal_threshold.py) against the incumbent
strict + ceiling-aware rank rules on the REAL gate score artifacts:

  A. gate2_scores.npz family (outputs/experiments/*/gate2_scores.npz),
     score keys {disc_prob, disc_logit, s, s_contrast, car}:
       A1 "gate2-half"  -- rng(7) shuffle, first half calib / second half
           eval (same protocol as train_verifier_exp.calibrate_and_report);
       A2 "crossfit5"   -- rng(11) 5-fold cross-fitting (calibrate on 4/5,
           evaluate on 1/5, pooled realized metrics).
     Targets 0.005/0.01/0.02/0.025/0.05; per rule: realized eval FPR
     (coverage of the target), eval TPR (tightness), eval overshoot.
  B. Harness utt reconstruction -- cal_scores_zh_n100__{v2zh,wsdS1}.json
     (per-candidate disc rows -> utt-max statistic): replicates the recorded
     rank-rule overshoots (+0.0125 v2zh / +0.025 wsdS1, tie mass > 1%
     target) and shows the conformal rule's behavior in the censored
     prob space (inert, never overshooting) + the effective FPR floor.
  C. Logit-space resolution -- disc_prob (float32-saturated, tie mass) vs
     disc_logit (atomless): conformal threshold selected in raw space,
     mapped through sigmoid for prob-space artifact comparability;
     quantifies the TPR/FPR recovery vs prob-space rules.
  D. Cross-TTS exchangeability stress -- eval FPR on cross_tts negatives
     vs same-voice negatives (production tags, target 0.01): the empirical
     check of the exchangeability assumption the guarantee is conditional
     on (voice shift -> slice-level FA drift reported as-is).

Citations: LTT = Angelopoulos/Bates/Candès/Jordan/Lei arXiv:2110.01052;
CRC = Angelopoulos/Bates/Fisch/Lei/Schuster arXiv:2208.02814 (author lists
verified against arXiv metadata 2026-12-28; see module docstring for the
task-memo citation discrepancies).

CPU/numpy only (no GPU). Run on the server:
    ~/JEPA-Bias/.venv-gpu/bin/python experiments/run_conformal_threshold.py
Outputs (gitignored artifacts dir):
    outputs/experiments/conformal_threshold/{results.json, summary.csv, summary.md}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from jepa_bias.eval.conformal_threshold import (  # noqa: E402
    compare_rules,
    conformal_rank_threshold,
    sigmoid,
)
from jepa_bias.eval.recalibration import ceiling_tie_mass  # noqa: E402

TARGETS = (0.005, 0.01, 0.02, 0.025, 0.05)
SCORE_KEYS = ("disc_prob", "disc_logit", "s", "s_contrast", "car")
RULES = ("strict", "rank", "conformal", "ltt")
PRODUCTION_TAGS = ("verifier_p1_improved", "verifier_zh_p1")
HARNESS_TAGS = ("v2zh", "wsdS1")
OUT_DIR = REPO / "outputs" / "experiments" / "conformal_threshold"
EXP_DIR = REPO / "outputs" / "experiments"


def log(msg: str) -> None:
    print(f"[conformal {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _eval_at(thr: float | None, te_s: np.ndarray, te_l: np.ndarray,
             target: float) -> dict:
    """Realized eval FPR/TPR/overshoot for one rule's threshold."""
    if thr is None:
        return {"eval_fpr": None, "eval_tpr": None, "overshoot_eval": None,
                "covers_target": None}
    neg = te_s[te_l == 0]
    pos = te_s[te_l == 1]
    fpr = float((neg >= thr).mean()) if neg.size else 0.0
    tpr = float((pos >= thr).mean()) if pos.size else 0.0
    return {
        "eval_fpr": round(fpr, 6),
        "eval_tpr": round(tpr, 4),
        "overshoot_eval": round(fpr - target, 6),
        "covers_target": bool(fpr <= target + 1e-12),
    }


def evaluate_split(cal_s: np.ndarray, cal_l: np.ndarray,
                   te_s: np.ndarray, te_l: np.ndarray,
                   targets=TARGETS, delta: float = 0.05) -> dict:
    """All rules x targets on one (calibration, eval) split pair."""
    out: dict = {"n_cal": int(len(cal_s)), "n_eval": int(len(te_s)),
                 "n_cal_neg": int((cal_l == 0).sum()),
                 "n_eval_neg": int((te_l == 0).sum()), "by_target": {}}
    for a in targets:
        cmp = compare_rules(cal_s, cal_l, float(a), delta=delta)
        row: dict = {"diagnosis": cmp["diagnosis"]}
        for rule in RULES:
            thr = cmp[rule]["threshold"]
            r = {k: v for k, v in cmp[rule].items() if k != "threshold"}
            r["threshold"] = thr
            r.update(_eval_at(thr, te_s, te_l, float(a)))
            row[rule] = r
        out["by_target"][str(a)] = row
    return out


def protocol_half_split(s: np.ndarray, l: np.ndarray, seed: int = 7) -> dict:
    idx = np.arange(len(s))
    np.random.default_rng(seed).shuffle(idx)
    half = len(idx) // 2
    return evaluate_split(s[idx[:half]], l[idx[:half]],
                          s[idx[half:]], l[idx[half:]])


def protocol_crossfit(s: np.ndarray, l: np.ndarray, k: int = 5,
                      seed: int = 11, targets=TARGETS,
                      delta: float = 0.05) -> dict:
    """K-fold cross-fit: thresholds from k-1 folds, realized metrics on the
    held-out fold; eval decisions pooled across folds (each item evaluated
    exactly once per target)."""
    n = len(s)
    idx = np.arange(n)
    np.random.default_rng(seed).shuffle(idx)
    folds = np.array_split(idx, k)
    pooled = {str(a): {rule: {"fire_neg": 0, "fire_pos": 0, "n_neg": 0,
                              "n_pos": 0, "folds": []} for rule in RULES}
              for a in targets}
    diag = None
    for f in range(k):
        te_idx = folds[f]
        cal_idx = np.concatenate([folds[j] for j in range(k) if j != f])
        cmp_all = {a: compare_rules(s[cal_idx], l[cal_idx], float(a),
                                    delta=delta) for a in targets}
        diag = cmp_all[targets[0]]["diagnosis"]
        te_s, te_l = s[te_idx], l[te_idx]
        for a in targets:
            for rule in RULES:
                thr = cmp_all[a][rule]["threshold"]
                ev = _eval_at(thr, te_s, te_l, float(a))
                slot = pooled[str(a)][rule]
                slot["folds"].append(ev)
                if thr is not None:
                    neg_m = te_l == 0
                    pos_m = te_l == 1
                    slot["fire_neg"] += int((te_s[neg_m] >= thr).sum())
                    slot["fire_pos"] += int((te_s[pos_m] >= thr).sum())
                    slot["n_neg"] += int(neg_m.sum())
                    slot["n_pos"] += int(pos_m.sum())
    out: dict = {"protocol": f"crossfit{k}", "n": n, "by_target": {}}
    for a in targets:
        row: dict = {"diagnosis": diag}
        for rule in RULES:
            slot = pooled[str(a)][rule]
            fpr = slot["fire_neg"] / slot["n_neg"] if slot["n_neg"] else None
            tpr = slot["fire_pos"] / slot["n_pos"] if slot["n_pos"] else None
            row[rule] = {
                "eval_fpr": None if fpr is None else round(fpr, 6),
                "eval_tpr": None if tpr is None else round(tpr, 4),
                "overshoot_eval": None if fpr is None else round(fpr - a, 6),
                "covers_target": None if fpr is None else bool(fpr <= a + 1e-12),
                "fold_covers": [f["covers_target"] for f in slot["folds"]],
            }
        out["by_target"][str(a)] = row
    return out


# --------------------------------------------------------------------------
# A. gate2 family
# --------------------------------------------------------------------------

def run_gate2_family(tags: list[str]) -> dict:
    out: dict = {}
    for tag in tags:
        path = EXP_DIR / tag / "gate2_scores.npz"
        if not path.exists():
            continue
        z = np.load(path)
        l = z["labels"]
        entry: dict = {"n": int(len(l)), "n_pos": int(l.sum()),
                       "n_neg": int((l == 0).sum()), "scores": {}}
        for key in SCORE_KEYS:
            if key not in z.files:
                continue
            s = z[key].astype(np.float64)
            entry["scores"][key] = {
                "half_split": protocol_half_split(s, l),
                "crossfit5": protocol_crossfit(s, l),
            }
            log(f"gate2 {tag}/{key}: done")
        out[tag] = entry
    return out


# --------------------------------------------------------------------------
# B. harness utt reconstruction
# --------------------------------------------------------------------------

def _utt_max(blob: dict) -> tuple[np.ndarray, np.ndarray]:
    rows = blob["disc"]
    stat = np.full(len(rows), -np.inf)
    for i, r in enumerate(rows):
        if len(r):
            stat[i] = float(np.max(np.asarray(r, dtype=np.float64)))
    labels = np.array([1 if c == "present" else 0 for c in blob["classes"]],
                      dtype=np.int64)
    fin = np.isfinite(stat)
    return stat[fin], labels[fin]


def run_harness_utt() -> dict:
    out: dict = {}
    for tag in HARNESS_TAGS:
        path = EXP_DIR / "v2_ws3_bilingual" / "cache" / \
            f"cal_scores_zh_n100__{tag}.json"
        if not path.exists():
            log(f"harness utt {tag}: cache missing, skipped")
            continue
        blob = json.loads(path.read_text())
        stat, labels = _utt_max(blob)
        diag = ceiling_tie_mass(stat.tolist(), labels.tolist())
        entry: dict = {
            "n": int(len(stat)), "n_pos": int(labels.sum()),
            "n_neg": int((labels == 0).sum()),
            "tie_mass_frac": diag["tie_mass_frac"],
            "negatives_at_ceiling": diag["n_neg_at_max"],
            "min_feasible_target": diag["tie_mass_frac"],
            "targets": {},
        }
        for a in (0.01, 0.025):
            entry["targets"][str(a)] = evaluate_split(
                stat, labels, stat, labels, targets=(a,))
            # NOTE: same-split evaluation replicates the harness deployment
            # resolution (threshold chosen and reported on the cal split);
            # coverage across fresh draws comes from the crossfit below.
        entry["crossfit5"] = protocol_crossfit(stat, labels, targets=(0.01, 0.025))
        out[tag] = entry
        log(f"harness utt {tag}: tie_mass={diag['tie_mass_frac']}")
    return out


# --------------------------------------------------------------------------
# C. logit-space resolution (production tags)
# --------------------------------------------------------------------------

def run_logit_resolution(tags: list[str]) -> dict:
    out: dict = {}
    for tag in tags:
        path = EXP_DIR / tag / "gate2_scores.npz"
        if not path.exists():
            continue
        z = np.load(path)
        if "disc_logit" not in z.files:
            continue
        prob, raw, l = (z["disc_prob"].astype(np.float64),
                        z["disc_logit"].astype(np.float64), z["labels"])
        idx = np.arange(len(l))
        np.random.default_rng(7).shuffle(idx)
        half = len(idx) // 2
        cal_i, ev_i = idx[:half], idx[half:]
        row: dict = {"n_cal": int(half), "n_eval": int(len(ev_i)),
                     "tie_mass_prob_cal": None, "by_target": {}}
        diag_p = ceiling_tie_mass(prob[cal_i].tolist(), l[cal_i].tolist())
        row["tie_mass_prob_cal"] = diag_p["tie_mass_frac"]
        for a in (0.01, 0.025):
            cf_prob = conformal_rank_threshold(prob[cal_i], l[cal_i], a)
            cf_raw = conformal_rank_threshold(raw[cal_i], l[cal_i], a)
            thr_raw = cf_raw.get("threshold")
            # Raw-space decision mapped to prob space for artifact comparison.
            thr_prob_equiv = None if thr_raw is None else sigmoid(thr_raw)
            ev = _eval_at(thr_raw, raw[ev_i], l[ev_i], a)
            ev_prob = _eval_at(cf_prob.get("threshold"), prob[ev_i], l[ev_i], a)
            cf_rank_prob = compare_rules(prob[cal_i], l[cal_i], a)
            row["by_target"][str(a)] = {
                "conformal_raw": {**cf_raw, **ev},
                "conformal_prob_equiv_threshold": thr_prob_equiv,
                "conformal_prob_space": {**cf_rank_prob["conformal"], **ev_prob},
                "rank_prob_space": {**cf_rank_prob["rank"],
                                    **_eval_at(cf_rank_prob["rank"]["threshold"],
                                               prob[ev_i], l[ev_i], a)},
            }
        out[tag] = row
        log(f"logit resolution {tag}: done")
    return out


# --------------------------------------------------------------------------
# D. cross-TTS exchangeability stress
# --------------------------------------------------------------------------

def run_cross_tts(tags: list[str]) -> dict:
    """Exchangeability stress: voice-shifted negatives vs same-voice negatives.

    Uses disc_logit (atomless): the prob-space statistic is ceiling-saturated
    and the conformal rule is inert there, which would make the slice
    comparison uninformative. drift = conformal FPR(cross_tts) -
    conformal FPR(same_voice) is the empirical read on whether the
    guarantee's exchangeability assumption holds across the voice holdout.
    """
    out: dict = {}
    for tag in tags:
        path = EXP_DIR / tag / "gate2_scores.npz"
        if not path.exists():
            continue
        z = np.load(path)
        if "cross_tts" not in z.files or "disc_logit" not in z.files:
            continue
        stat, l, xt = (z["disc_logit"].astype(np.float64), z["labels"],
                       z["cross_tts"].astype(bool))
        idx = np.arange(len(l))
        np.random.default_rng(7).shuffle(idx)
        half = len(idx) // 2
        cal_i, ev_i = idx[:half], idx[half:]
        a = 0.01
        cf = conformal_rank_threshold(stat[cal_i], l[cal_i], a)
        rk = compare_rules(stat[cal_i], l[cal_i], a)["rank"]
        row: dict = {"target": a, "statistic": "disc_logit", "slices": {}}
        for name, mask in (("cross_tts", xt[ev_i]),
                           ("same_voice", ~xt[ev_i])):
            m = (l[ev_i] == 0) & mask
            thr_cf, thr_rk = cf.get("threshold"), rk["threshold"]
            row["slices"][name] = {
                "n_neg": int(m.sum()),
                "conformal_fpr": None if thr_cf is None else
                round(float((stat[ev_i][m] >= thr_cf).mean()), 6),
                "rank_fpr": None if thr_rk is None else
                round(float((stat[ev_i][m] >= thr_rk).mean()), 6),
            }
        cf_x = row["slices"]["cross_tts"]["conformal_fpr"]
        cf_s = row["slices"]["same_voice"]["conformal_fpr"]
        row["conformal_slice_drift"] = (None if cf_x is None or cf_s is None
                                        else round(cf_x - cf_s, 6))
        out[tag] = row
        log(f"cross-TTS {tag}: done")
    return out


# --------------------------------------------------------------------------
# summary rendering
# --------------------------------------------------------------------------

def render_summary(results: dict) -> tuple[str, list[list]]:
    lines: list[str] = []
    csv_rows: list[list] = [["section", "tag", "score", "protocol", "target",
                             "rule", "eval_fpr", "eval_tpr", "overshoot_eval",
                             "covers_target", "threshold", "cal_fpr"]]

    def add(section, tag, score, protocol, target, rule, d):
        csv_rows.append([section, tag, score, protocol, target, rule,
                         d.get("eval_fpr"), d.get("eval_tpr"),
                         d.get("overshoot_eval"), d.get("covers_target"),
                         d.get("threshold"), d.get("cal_fpr")])

    # Production headline table (target 0.01, half-split + crossfit).
    lines.append("## Production gates @ target FPR 0.01\n")
    lines.append("| tag | score | protocol | rule | eval FPR | eval TPR | "
                 "overshoot | covers |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for tag in PRODUCTION_TAGS:
        e = results["gate2"].get(tag)
        if not e:
            continue
        for key in ("disc_prob", "disc_logit"):
            for proto in ("half_split", "crossfit5"):
                row = e["scores"].get(key, {}).get(proto, {}).get(
                    "by_target", {}).get("0.01")
                if not row:
                    continue
                for rule in RULES:
                    d = row[rule]
                    lines.append(
                        f"| {tag} | {key} | {proto} | {rule} | "
                        f"{d.get('eval_fpr')} | {d.get('eval_tpr')} | "
                        f"{d.get('overshoot_eval')} | "
                        f"{d.get('covers_target')} |")
                    add("production", tag, key, proto, "0.01", rule, d)
    # Harness replication.
    lines.append("\n## Harness utt_n100 replication (deploy target 0.01)\n")
    lines.append("| tag | tie mass | rule | thr | eval FPR | overshoot | "
                 "covers |")
    lines.append("|---|---|---|---|---|---|---|")
    for tag, e in results.get("harness_utt", {}).items():
        row = e["targets"]["0.01"]["by_target"]["0.01"]
        for rule in RULES:
            d = row[rule]
            lines.append(
                f"| {tag} | {e['tie_mass_frac']} | {rule} | "
                f"{d.get('threshold')} | {d.get('eval_fpr')} | "
                f"{d.get('overshoot_eval')} | {d.get('covers_target')} |")
            add("harness_utt", tag, "disc_prob_uttmax", "same_split", "0.01",
                rule, {**d, "threshold": d.get("threshold")})
    # Logit resolution.
    lines.append("\n## Logit-space resolution (production tags, half-split)\n")
    lines.append("| tag | target | rule/space | thr | eval FPR | eval TPR | "
                 "overshoot |")
    lines.append("|---|---|---|---|---|---|---|")
    for tag, e in results.get("logit_resolution", {}).items():
        for a, row in e["by_target"].items():
            for name in ("conformal_raw", "conformal_prob_space",
                         "rank_prob_space"):
                d = row[name]
                lines.append(
                    f"| {tag} | {a} | {name} | {d.get('threshold')} | "
                    f"{d.get('eval_fpr')} | {d.get('eval_tpr')} | "
                    f"{d.get('overshoot_eval')} |")
                add("logit_resolution", tag, "disc", "half_split", a, name, d)
    # Cross-TTS.
    lines.append("\n## Cross-TTS exchangeability stress (target 0.01)\n")
    lines.append("| tag | slice | n_neg | conformal FPR | rank FPR |")
    lines.append("|---|---|---|---|---|")
    for tag, e in results.get("cross_tts", {}).items():
        for name, sl in e["slices"].items():
            lines.append(f"| {tag} | {name} | {sl['n_neg']} | "
                         f"{sl['conformal_fpr']} | {sl['rank_fpr']} |")
            add("cross_tts", tag, "disc_prob", "half_split", "0.01", name,
                {"eval_fpr": sl["conformal_fpr"]})
    # Family aggregate for disc_prob/disc_logit at 0.01 (crossfit).
    lines.append("\n## Family aggregates @ 0.01 (crossfit5, mean eval FPR / "
                 "TPR)\n")
    lines.append("| family | score | n_tags | conformal FPR | conformal TPR | "
                 "rank FPR | rank TPR | strict FPR | ltt FPR |")
    lines.append("|---|---|---|---|---|---|---|---|---|")

    def family(tag: str) -> str:
        for pref in ("verifier_scale_en_", "verifier_scale_zh_",
                     "verifier_scale_", "ws4_gate_", "verifier_p1_",
                     "verifier_9h", "verifier_116h", "verifier_v0",
                     "expB_"):
            if tag.startswith(pref):
                return pref.rstrip("_")
        return tag

    fam_acc: dict = {}
    for tag, e in results["gate2"].items():
        for key in ("disc_prob", "disc_logit"):
            sc = e["scores"].get(key)
            if not sc:
                continue
            row = sc["crossfit5"]["by_target"].get("0.01")
            if not row:
                continue
            acc = fam_acc.setdefault((family(tag), key),
                                     {r: {"f": [], "t": []} for r in RULES})
            for r in RULES:
                if row[r].get("eval_fpr") is not None:
                    acc[r]["f"].append(row[r]["eval_fpr"])
                if row[r].get("eval_tpr") is not None:
                    acc[r]["t"].append(row[r]["eval_tpr"])
    for (fam, key), acc in sorted(fam_acc.items()):
        def fmt(r, which):
            vals = acc[r][which]
            return f"{np.mean(vals):.4f}" if vals else "--"
        n_tags_f = len(acc["strict"]["f"])
        lines.append(
            f"| {fam} | {key} | {n_tags_f} | "
            f"{fmt('conformal', 'f')} | {fmt('conformal', 't')} | "
            f"{fmt('rank', 'f')} | {fmt('rank', 't')} | {fmt('strict', 'f')} | "
            f"{fmt('ltt', 'f')} |")
        add("family_agg", fam, key, "crossfit5", "0.01", "conformal",
            {"eval_fpr": fmt("conformal", "f"), "eval_tpr": fmt("conformal", "t")})
    return "\n".join(lines) + "\n", csv_rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tags", default=None,
                    help="comma-separated gate2 tag filter (default: all)")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    all_tags = sorted(p.parent.name for p in EXP_DIR.glob("*/gate2_scores.npz"))
    if args.tags:
        want = {t.strip() for t in args.tags.split(",")}
        tags = [t for t in all_tags if t in want]
    else:
        tags = all_tags
    log(f"gate2 tags: {len(tags)}")

    t0 = time.time()
    results: dict = {
        "meta": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "targets": list(TARGETS), "rules": list(RULES),
            "score_keys": list(SCORE_KEYS),
            "protocols": {"half_split": "rng(7) shuffle, halves (gate2 "
                                          "calibrate_and_report protocol)",
                          "crossfit5": "rng(11) 5-fold cross-fit, pooled"},
            "citations": {
                "ltt": "Angelopoulos/Bates/Candes/Jordan/Lei, Learn then "
                       "Test, arXiv:2110.01052",
                "crc": "Angelopoulos/Bates/Fisch/Lei/Schuster, Conformal "
                       "Risk Control, arXiv:2208.02814",
            },
            "n_tags": len(tags),
        },
        "gate2": run_gate2_family(tags),
        "harness_utt": run_harness_utt(),
        "logit_resolution": run_logit_resolution(
            [t for t in PRODUCTION_TAGS if t in tags] or tags[:2]),
        "cross_tts": run_cross_tts(
            [t for t in PRODUCTION_TAGS if t in tags] or tags[:2]),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    summary_md, csv_rows = render_summary(results)
    (out_dir / "summary.md").write_text(summary_md)
    import csv as _csv
    with open(out_dir / "summary.csv", "w", newline="") as f:
        _csv.writer(f).writerows(csv_rows)
    log(f"done in {time.time() - t0:.0f}s -> {out_dir}")
    print(summary_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())