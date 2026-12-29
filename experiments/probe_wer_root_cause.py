#!/usr/bin/env python3
"""Root-cause probe: why does JEPA-Bias overall WER lose to no_gate / CAR / AFG?

Decomposes the WER regression by injection strength (alpha), by
pos/anti firing, and by B-WER vs U-WER, using only existing artifacts
(no GPU, no re-decode). Writes outputs/experiments/wer_root_cause.json
and prints a compact report.

Hypotheses tested:
  H1 (alpha-driven, not gate-driven): gate_tpr_true is identical across
      alpha (same gate/thresholds); WER rises with alpha only.
  H2 (damage confined to fired pos items): anti_background_wer flat
      across alpha; pos_background_wer rises with alpha.
  H3 (U-WER dominates): b_wer falls with alpha (hotwords fixed) while
      u_wer rises (background words damaged); overall WER tracks u_wer
      because hotwords are rare.
  H4 (cost per recall): WER cost per unit recall gained vs no_gate is
      similar across firing methods (damage is inherent to firing),
      or JEPA's logit-fusion injection is costlier than DVPA's gate.
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ART = Path("outputs/experiments")
SEEDS = ("20261221", "20261222", "20261223")


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _agg(vals: list[float]) -> dict:
    return {"mean": round(st.fmean(vals), 4), "std": round(st.pstdev(vals), 4)}


def _block_agg(blocks: list[dict], key: str) -> dict:
    return _agg([float(b[key]) for b in blocks])


def alpha_table() -> dict:
    """Per-alpha decomposition from policy_alpha_results.json (N=100)."""
    d = _load(ART / "v2_phase4_ablations" / "policy_alpha_results.json")
    out = {}
    for alpha in sorted(d["seeds"][SEEDS[0]].keys(), key=float):
        blocks = [d["seeds"][s][alpha] for s in SEEDS]
        out[alpha] = {
            "recall": _block_agg(blocks, "hotword_recall"),
            "b_wer": _block_agg(blocks, "b_wer"),
            "u_wer": _block_agg(blocks, "u_wer"),
            "pos_background_wer": _block_agg(blocks, "pos_background_wer"),
            "anti_background_wer": _block_agg(blocks, "anti_background_wer"),
            "overall_wer": _block_agg(blocks, "overall_wer"),
            "gate_tpr_true": _block_agg(blocks, "gate_tpr_true"),
            "anti_false_accept": _block_agg(blocks, "anti_false_accept"),
        }
    return out


def topk_table() -> dict:
    """Per-top-K decomposition from policy_topk_results.json (N=100, alpha=4)."""
    d = _load(ART / "v2_phase4_ablations" / "policy_topk_results.json")
    out = {}
    for k in sorted(d["seeds"][SEEDS[0]].keys(), key=int):
        blocks = [d["seeds"][s][k] for s in SEEDS]
        out[k] = {
            "recall": _block_agg(blocks, "hotword_recall"),
            "b_wer": _block_agg(blocks, "b_wer"),
            "u_wer": _block_agg(blocks, "u_wer"),
            "pos_background_wer": _block_agg(blocks, "pos_background_wer"),
            "anti_background_wer": _block_agg(blocks, "anti_background_wer"),
            "overall_wer": _block_agg(blocks, "overall_wer"),
            "gate_tpr_true": _block_agg(blocks, "gate_tpr_true"),
        }
    return out


def cross_method_table() -> dict:
    """N=100 arms from v2_core + ws2 (dvpa) + tcpogen_en + afgbias_en."""
    out: dict[str, dict] = {}
    v2 = _load(ART / "v2_core" / "v2_results__v2.json")
    for arm in ("no_gate", "always_boost", "car_word_gate", "car_utt_gate",
                "jepa_word_gate", "jepa_utt_gate"):
        blocks = [v2["seeds"][s]["100"][arm] for s in SEEDS]
        out[arm] = {
            "recall": _block_agg(blocks, "hotword_recall"),
            "b_wer": _block_agg(blocks, "b_wer"),
            "u_wer": _block_agg(blocks, "u_wer"),
            "overall_wer": _block_agg(blocks, "overall_wer"),
            "source": "v2_core",
        }
    for name, path, key in (
        ("dvpa_conf_gate", ART / "ws2" / "ws2_results_s20261221__ws2.json",
         "dvpa_conf_gate"),
        ("tcpogen_en", ART / "tcpogen_en" / "tcpogen_results_s20261221__tcpogen.json",
         "tcpogen_en"),
        ("afgbias_en", ART / "afgbias_en" / "afgen_results_s20261221__afgen.json",
         "afgbias_en"),
    ):
        try:
            # ws2/tcpogen/afgen store per-seed files; aggregate over seeds.
            if "ws2" in str(path):
                per_seed = []
                for s in ("20261221", "20261222", "20261223"):
                    dd = _load(ART / "ws2" / f"ws2_results_s{s}__ws2.json")
                    per_seed.append(dd["seed_results"]["100"][key])
            elif "tcpogen" in str(path):
                per_seed = []
                for s in ("20261221", "20261222", "20261223"):
                    dd = _load(ART / "tcpogen_en"
                               / f"tcpogen_results_s{s}__tcpogen.json")
                    per_seed.append(dd["seed_results"]["100"][key])
            else:
                per_seed = []
                for s in ("20261221", "20261222", "20261223"):
                    dd = _load(ART / "afgbias_en"
                               / f"afgen_results_s{s}__afgen.json")
                    per_seed.append(dd["seed_results"]["100"][key])
            out[name] = {
                "recall": _block_agg(per_seed, "hotword_recall"),
                "b_wer": _block_agg(per_seed, "b_wer"),
                "u_wer": _block_agg(per_seed, "u_wer"),
                "overall_wer": _block_agg(per_seed, "overall_wer"),
                "source": str(path.parent.name),
            }
        except (OSError, KeyError) as exc:
            out[name] = {"error": str(exc)}
    return out


def cost_per_recall(cross: dict) -> dict:
    """WER regression per unit recall gained vs no_gate (N=100)."""
    base = cross.get("no_gate", {}).get("overall_wer", {}).get("mean")
    base_r = cross.get("no_gate", {}).get("recall", {}).get("mean")
    out = {}
    if base is None or base_r is None:
        return out
    for name, row in cross.items():
        if "overall_wer" not in row:
            continue
        dr = row["recall"]["mean"] - base_r
        dw = row["overall_wer"]["mean"] - base
        out[name] = {
            "delta_recall": round(dr, 4),
            "delta_wer": round(dw, 4),
            "wer_cost_per_recall": round(dw / dr, 4) if abs(dr) > 1e-9 else None,
            "u_wer_delta": round(row["u_wer"]["mean"]
                                 - cross["no_gate"]["u_wer"]["mean"], 4),
            "b_wer_delta": round(row["b_wer"]["mean"]
                                 - cross["no_gate"]["b_wer"]["mean"], 4),
        }
    return out


def fired_vs_unfired() -> dict:
    """Per-item: pos_wer for hotword-hit (recall=1) vs miss (recall=0) items,
    by alpha (seed 20261221 only; per_item is per-seed)."""
    d = _load(ART / "v2_phase4_ablations" / "policy_alpha_results.json")
    out = {}
    for alpha in sorted(d["seeds"][SEEDS[0]].keys(), key=float):
        b = d["seeds"][SEEDS[0]][alpha]
        pi = b.get("per_item") or {}
        rec, pw = pi.get("recall", []), pi.get("pos_wer", [])
        if not rec or not pw:
            continue
        hit = [w for r, w in zip(rec, pw) if r >= 0.99]
        miss = [w for r, w in zip(rec, pw) if r < 0.99]
        out[alpha] = {
            "n_hit": len(hit), "pos_wer_hit_mean": round(st.fmean(hit), 4) if hit else None,
            "n_miss": len(miss), "pos_wer_miss_mean": round(st.fmean(miss), 4) if miss else None,
        }
    return out


def main() -> None:
    alpha = alpha_table()
    topk = topk_table()
    cross = cross_method_table()
    result = {
        "alpha_decomposition": alpha,
        "topk_decomposition": topk,
        "cross_method_n100": cross,
        "wer_cost_per_recall": cost_per_recall(cross),
        "fired_vs_unfired_seed20261221": fired_vs_unfired(),
    }
    out_path = ART / "wer_root_cause.json"
    out_path.write_text(json.dumps(result, indent=1, ensure_ascii=False),
                        encoding="utf-8")
    print("alpha decomposition (N=100, 3 seeds):")
    for a, r in alpha.items():
        print(f"  alpha={a}: recall {r['recall']['mean']} b_wer "
              f"{r['b_wer']['mean']} u_wer {r['u_wer']['mean']} "
              f"pos_bg {r['pos_background_wer']['mean']} "
              f"anti_bg {r['anti_background_wer']['mean']} "
              f"overall {r['overall_wer']['mean']} "
              f"gate_tpr {r['gate_tpr_true']['mean']}")
    print("top-K decomposition (alpha=4.0):")
    for k, r in topk.items():
        print(f"  K={k}: recall {r['recall']['mean']} b_wer "
              f"{r['b_wer']['mean']} u_wer {r['u_wer']['mean']} "
              f"pos_bg {r['pos_background_wer']['mean']} "
              f"anti_bg {r['anti_background_wer']['mean']} "
              f"overall {r['overall_wer']['mean']}")
    print("WER cost per recall gained vs no_gate:")
    for name, r in result["wer_cost_per_recall"].items():
        print(f"  {name}: d_recall {r['delta_recall']} d_wer {r['delta_wer']} "
              f"cost/recall {r['wer_cost_per_recall']} "
              f"d_u_wer {r['u_wer_delta']} d_b_wer {r['b_wer_delta']}")
    print("fired vs unfired pos_wer (seed 20261221):")
    for a, r in result["fired_vs_unfired_seed20261221"].items():
        print(f"  alpha={a}: hit n={r['n_hit']} pos_wer "
              f"{r['pos_wer_hit_mean']} | miss n={r['n_miss']} "
              f"pos_wer {r['pos_wer_miss_mean']}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
