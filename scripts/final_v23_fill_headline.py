#!/usr/bin/env python3
"""Fill the v2.3 final headline artifact from experiment artifacts.

Parses the per-seed result JSONs (v2_core / ws2 / afgbias_en) and derives
every EN-track cell of ``final_v23/final_headline__v23.json`` at the N=100
operating point. Aggregates are mean±std (population std, matching the
runners' np.std convention) over the 3 protocol seeds; decode-level
precision is obtained by EXACT per-item inversion of the harness F1
definition (see :func:`derive_precision_from_items`) — the runners store
per-item recall/f1 but never exported precision.

ZH-track cells are ingested from the canonical-basis fragment
(final_v23/zh_unified__v23.json, basis firered-zh-v1 — see docs/
ZH_CANONICAL_BASIS.md; the audit resolved the Dec-23-vs-Dec-26 split as a
different-frozen-backbone artifact: the WS3 bilingual suite ran
Whisper-large-v3 on the ZH audio while AFG/CBCB run FireRedASR-LLM-L).
Pending fragment markers degrade to ⟨pending⟩. TCPGen cells stay pending
until its training chain lands. No number is hand-transcribed.

Usage:
    python3 scripts/final_v23_fill_headline.py \
        --artifacts-dir outputs/experiments [--out PATH]

Raises:
    ValueError: when a required artifact file/key is missing, a per-item
        array disagrees with the stored aggregate, or lengths mismatch.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

SEEDS = (20261221, 20261222, 20261223)
OPERATING_N = "100"
TIE_BAND = 0.005

# (main_table method key, artifact source, arm key in the results JSON).
# car_style = the word-level CAR gate (the WS2 Tier-1 arm); the
# utterance-level variant is reported in §7.6, not the main table.
# jepa = the utterance-level calibrated gate (primary deployment signal).
EN_SOURCES = (
    ("no_gate", "v2_core", "no_gate"),
    ("always_boost", "v2_core", "always_boost"),
    ("car_style", "v2_core", "car_word_gate"),
    ("afg_en", "afgen", "afgbias_en"),
    ("dvpa_en", "ws2", "dvpa_conf_gate"),
    ("jepa", "v2_core", "jepa_utt_gate"),
)
# tcpogen_en: intentionally absent — training chain pending; the renderer
# degrades the missing block to ⟨pending⟩ per cell.

METRIC_KEYS = ("recall", "f1", "precision", "false_accept", "wer")


def derive_precision_from_items(r_list, f1_list):
    """Invert the harness F1 definition per item to recover precision.

    The harness computes per-item ``(recall, precision, f1)`` with
    ``f1 = 2PR/(P+R)`` (:func:`jepa_bias.eval.e2e_eval.hotword_recall_f1`
    and its zh_lang analog). Per item the map is exactly invertible for
    ``R > 0``::

        P = R * F1 / (2R - F1)

    The denominator equals ``2R^2/(P+R) >= 0`` and vanishes only at
    ``R = 0``, where the 0.0-safe code path yields ``P = 0``. Macro
    precision = mean over items. Deriving precision at the MACRO level
    from macro R/F1 would be invalid (the mean of a nonlinear map is not
    the map of means).

    Args:
        r_list: Per-item recall values.
        f1_list: Per-item F1 values (same length/order as ``r_list``).

    Returns:
        List of per-item precision floats.

    Raises:
        ValueError: On length mismatch between the two arrays.
    """
    if len(r_list) != len(f1_list):
        raise ValueError(
            f"per-item length mismatch: {len(r_list)} vs {len(f1_list)}")
    precs = []
    for r, f in zip(r_list, f1_list):
        if r <= 0.0:
            precs.append(0.0)
            continue
        den = 2.0 * r - f
        precs.append(r * f / den if den > 1e-12 else 0.0)
    return precs


def h2h_verdict(metric: str, delta: float) -> str:
    """Classify a head-to-head delta (ours − AFG) as win/loss/tie.

    Args:
        metric: "precision" or "recall" (higher better) or "false_accept"
            (lower better).
        delta: ours mean − AFG mean.

    Returns:
        "win" | "loss" | "tie"; |delta| <= TIE_BAND counts as tie (below
        the resolution of the 400-item pos set at the operating point).
    """
    signed = -delta if metric == "false_accept" else delta
    if signed > TIE_BAND:
        return "win"
    if signed < -TIE_BAND:
        return "loss"
    return "tie"


def _mean_std(vals):
    """Format floats as a 'mean±std' string (4 decimals, population std).

    Args:
        vals: Non-empty sequence of floats.

    Returns:
        Formatted string, e.g. "0.3042±0.0024".
    """
    m = statistics.fmean(vals)
    s = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.4f}±{s:.4f}"


def load_arm_block(art: Path, source: str, seed: int, n_key: str,
                   arm: str) -> dict:
    """Load one arm's metric block from the right per-seed artifact.

    Args:
        art: Artifacts directory (contains v2_core/, ws2/, afgbias_en/).
        source: "v2_core" (all seeds in v2_results__v2.json under
            seeds[seed][n][arm]), "ws2" (ws2_results_s{seed}__ws2.json
            under seed_results[n][arm]), or "afgen"
            (afgbias_en/afgen_results_s{seed}__afgen.json, same layout).
        seed: Protocol seed int.
        n_key: N-sweep key as a string (e.g. "100").
        arm: Arm key inside the results.

    Returns:
        The arm's metric block dict.

    Raises:
        ValueError: On unknown source or a missing file/key.
    """
    try:
        if source == "v2_core":
            p = art / "v2_core" / "v2_results__v2.json"
            d = json.loads(p.read_text(encoding="utf-8"))
            return d["seeds"][str(seed)][n_key][arm]
        if source == "ws2":
            p = art / "ws2" / f"ws2_results_s{seed}__ws2.json"
            d = json.loads(p.read_text(encoding="utf-8"))
            return d["seed_results"][n_key][arm]
        if source == "afgen":
            p = art / "afgbias_en" / f"afgen_results_s{seed}__afgen.json"
            d = json.loads(p.read_text(encoding="utf-8"))
            return d["seed_results"][n_key][arm]
    except (OSError, KeyError) as exc:
        raise ValueError(f"{source}/{arm} seed={seed} n={n_key}: {exc}") from exc
    raise ValueError(f"unknown source: {source}")


def en_cell(art: Path, source: str, arm: str):
    """Aggregate one EN-track arm at N=100 into schema cells + numerics.

    Per seed: recall/f1/false_accept/overall_wer come from the stored
    aggregates; precision is derived per item (exact F1 inversion) and
    macro-averaged. The derived macro recall is cross-checked against the
    stored aggregate (guards against per-item misalignment).

    Args:
        art: Artifacts directory.
        source: Artifact source key (see :func:`load_arm_block`).
        arm: Arm key inside the results.

    Returns:
        Tuple (numerics, cells): numerics maps metric -> per-seed mean
        float list; cells maps metric key -> "mean±std" string.

    Raises:
        ValueError: On per-item/aggregate disagreement or length mismatch.
    """
    per_metric = {k: [] for k in
                  ("recall", "f1", "precision", "false_accept", "wer")}
    for seed in SEEDS:
        b = load_arm_block(art, source, seed, OPERATING_N, arm)
        per_metric["recall"].append(float(b["hotword_recall"]))
        per_metric["f1"].append(float(b["hotword_f1"]))
        per_metric["false_accept"].append(float(b["anti_false_accept"]))
        per_metric["wer"].append(float(b["overall_wer"]))
        pi = b.get("per_item") or {}
        if "recall" not in pi or "f1" not in pi:
            raise ValueError(f"{source}/{arm} seed={seed}: per_item "
                             "recall/f1 arrays missing")
        if len(pi["recall"]) != int(b.get("n_pos", len(pi["recall"]))):
            raise ValueError(
                f"{source}/{arm} seed={seed}: per_item recall length "
                f"{len(pi['recall'])} != n_pos {b.get('n_pos')}")
        precs = derive_precision_from_items(pi["recall"], pi["f1"])
        per_metric["precision"].append(statistics.fmean(precs))
        # Cross-check: macro per-item recall must match the stored value.
        macro_r = statistics.fmean(float(x) for x in pi["recall"])
        if abs(macro_r - float(b["hotword_recall"])) > 1e-3:
            raise ValueError(
                f"{source}/{arm} seed={seed}: per-item recall mean "
                f"{macro_r:.6f} != stored {b['hotword_recall']}")
    cells = {k: _mean_std(per_metric[k]) for k in METRIC_KEYS}
    return per_metric, cells


# ZH canonical-basis fragment (docs/ZH_CANONICAL_BASIS.md, basis_id
# firered-zh-v1), produced by scripts/unify_zh_numbers.py on the server.
ZH_FRAGMENT = Path("final_v23") / "zh_unified__v23.json"

# Fragment method key -> ws6 schema method key (the ZH-track JEPA row is
# the utterance-level gate — the same primary-config convention as EN).
FRAG_TO_METHOD = {
    "no_gate": "no_gate",
    "always_boost": "always_boost",
    "car_style": "car_style",
    "afg_zh": "afg_zh",
    "cbcb_zh": "cbcb_zh",
    "jepa_utt": "jepa",
}

# Flip to "final" when no pending cells remain (phase-2/3 completion).
HEADLINE_STATUS = "interim"


def _clean_cell(value):
    """Normalize one fragment cell to a schema cell string or None.

    Args:
        value: Raw cell value from the ZH fragment.

    Returns:
        The cell string when it is a real value; None when missing, empty,
        or a pending marker (the ws6 renderer degrades None to ⟨pending⟩).
    """
    if value is None:
        return None
    s = str(value).strip()
    if not s or s.lower().startswith("pending"):
        return None
    return s


def zh_blocks_from_fragment(art: Path) -> dict:
    """Load the canonical-basis ZH fragment into schema main_table blocks.

    Args:
        art: Artifacts directory.

    Returns:
        Dict schema-method -> {"zh": {metric: cell}}: pending cells
        dropped, fragment keys remapped (jepa_utt -> jepa). Unknown
        fragment keys (cbcb_zh_cascade, car_utt_gate, jepa_word) are
        ignored for the main table — they stay documented in the fragment
        and §7. Empty dict when the fragment is absent.
    """
    p = art / ZH_FRAGMENT
    if not p.exists():
        return {}
    frag = json.loads(p.read_text(encoding="utf-8"))
    out: dict = {}
    for frag_key, block in (frag.get("main_table") or {}).items():
        method = FRAG_TO_METHOD.get(frag_key)
        if method is None:
            continue
        zh = {k: v for k, v in
              ((k, _clean_cell(v))
               for k, v in (block.get("zh") or {}).items()) if v}
        if zh:
            out.setdefault(method, {})["zh"] = zh
    return out


def build(art: Path) -> dict:
    """Build the full headline artifact dict.

    EN-track cells are parsed from the per-seed result JSONs; ZH-track
    cells come from the canonical-basis fragment
    (final_v23/zh_unified__v23.json, basis firered-zh-v1 — see
    docs/ZH_CANONICAL_BASIS.md) with pending markers dropped so the
    renderer degrades them to ⟨pending⟩. TCPGen cells stay pending until
    its chain lands. The ZH head-to-head fills automatically once both
    sides exist on the canonical basis.

    Args:
        art: Artifacts directory.

    Returns:
        Dict with meta / main_table / head_to_head per the ws6 schema.

    Raises:
        ValueError: Propagated from :func:`en_cell` on bad artifacts.
    """
    main_table: dict = {}
    en_numeric: dict = {}
    for method, source, arm in EN_SOURCES:
        numerics, cells = en_cell(art, source, arm)
        main_table[method] = {"en": cells}
        en_numeric[method] = numerics

    for method, blocks in zh_blocks_from_fragment(art).items():
        main_table.setdefault(method, {}).update(blocks)

    h2h_en = {}
    for metric in ("precision", "recall", "false_accept"):
        j = statistics.fmean(en_numeric["jepa"][metric])
        a = statistics.fmean(en_numeric["afg_en"][metric])
        delta = j - a
        h2h_en[metric] = {
            "jepa": main_table["jepa"]["en"][metric],
            "afg": main_table["afg_en"]["en"][metric],
            "delta": f"{delta:+.4f}",
            "verdict": h2h_verdict(metric, delta),
        }
    h2h: dict = {"en": h2h_en}

    # ZH head-to-head: fills automatically once BOTH sides exist on the
    # canonical FireRed basis (phase-2 batch). Cells are mean±std strings;
    # delta/verdict come from the means.
    jepa_zh = main_table.get("jepa", {}).get("zh") or {}
    afg_zh = main_table.get("afg_zh", {}).get("zh") or {}
    h2h_zh = {}
    for metric in ("precision", "recall", "false_accept"):
        if metric in jepa_zh and metric in afg_zh:
            j = float(jepa_zh[metric].split("±")[0])
            a = float(afg_zh[metric].split("±")[0])
            delta = j - a
            h2h_zh[metric] = {
                "jepa": jepa_zh[metric], "afg": afg_zh[metric],
                "delta": f"{delta:+.4f}",
                "verdict": h2h_verdict(metric, delta),
            }
    if h2h_zh:
        h2h["zh"] = h2h_zh

    meta = {
        "seeds": "20261221-22-23 (3 protocol seeds)",
        "protocol": ("unified harness: same bias lists, deploy target FPR "
                     "1%, anti-FA; EN = Whisper-large-v3 / LibriSpeech "
                     "rare5k / WER family; ZH = FireRedASR-LLM-L / "
                     "AISHELL-1 / CER family"),
        "operating_point": ("N=100 distractors (full N-sweep in §7; EN "
                            "N=1000 rows carry the known gate-sentinel "
                            "caveat and stay out of §F scope)"),
        "status": HEADLINE_STATUS,
        "pending": ("phase-2 GPU batch queued after the TCPGen chain: ZH "
                    "WS-B/FireRed glue decodes (car_style, jepa_utt, "
                    "jepa_word) + afg_zh precision re-eval + always_boost "
                    "true-alpha sweep (est. 2026-12-27 ~04:00-05:00 CST); "
                    "tcpogen_en cells await the training chain (est. "
                    "~03:00-04:00 CST). always_boost ZH = labeled "
                    "alpha=1.0 proxy until the sweep lands"),
        "notes": ("car_style = word-level CAR gate (WS2 Tier-1 arm); utt "
                  "variant in §7.6. jepa = utterance-level calibrated "
                  "gate (primary config). EN precision derived by exact "
                  "per-item inversion of the harness F1 (round-trip "
                  "unit-tested). ZH track = canonical FireRed basis "
                  "firered-zh-v1 (docs/ZH_CANONICAL_BASIS.md; parent "
                  "sign-off 2026-12-26): frozen FireRedASR-LLM-L + "
                  "rep_penalty 3.0 + batch 8 pinned + post-fix code + "
                  "full 400/300 subsets; the Whisper-Ws3 bilingual "
                  "numbers (no_gate 0.3025 / jepa_utt 0.4492 etc.) are a "
                  "SECONDARY basis kept in §7.7, never mixed into F.1b. "
                  "cbcb_zh row = the paper-faithful detector arm; the "
                  "cascade variant (recall 0.1617±0.0024) is documented "
                  "in the fragment and §7."),
    }
    return {"meta": meta, "main_table": main_table, "head_to_head": h2h}


def main() -> int:
    """CLI entry: build and write the headline artifact.

    Returns:
        0 on success.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--artifacts-dir", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None,
                    help="default: <artifacts-dir>/final_v23/"
                         "final_headline__v23.json")
    args = ap.parse_args()
    out = args.out or (args.artifacts_dir / "final_v23"
                       / "final_headline__v23.json")
    data = build(args.artifacts_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"wrote {out}")
    for method, block in data["main_table"].items():
        en = block.get("en") or {}
        zh = block.get("zh") or {}
        parts = []
        if en:
            parts.append(f"en: recall={en.get('recall')} "
                         f"p={en.get('precision')} "
                         f"fa={en.get('false_accept')}")
        if zh:
            parts.append(f"zh: recall={zh.get('recall')} "
                         f"p={zh.get('precision')} "
                         f"fa={zh.get('false_accept')}")
        print(f"  {method} | " + " | ".join(parts))
    for metric, blk in data["head_to_head"]["en"].items():
        print(f"  h2h.en.{metric}: jepa={blk['jepa']} afg={blk['afg']} "
              f"delta={blk['delta']} verdict={blk['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())