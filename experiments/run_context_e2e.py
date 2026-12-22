"""Context-enhanced biasing E2E + near-miss disambiguation experiments.

Implements docs/CONTEXT_DISAMBIQ_PLAN.md on the FIXED pivot E2E protocol
(b_tokens>0 corrected references, identical bias-list builder / alpha_gate /
tau_utt / seeds as ``pivot_results__s3.json``):

Track 1 (e2e): context-filtered injection methods on top of the unchanged
calibrated acoustic utt-gate (Mode A):

- ``b6_ctx_topk``   inject top-k (k=10) candidates by FUSED context score
                    (DistilBERT cloze + phonesim trace, z-fused 0.5/0.5)
- ``b7_ctx_thresh`` inject candidates with fused score >= theta (calibrated
                    on pivot_cal at candidate FPR <= 5%)
- ``b8_pstopk``     top-10 by phonesim trace only (LM-off ablation)
- ``b9_lmtopk``     top-10 by LM cloze only (trace-off ablation)
- ``b10_randtopk``  top-10 by seeded random scores (negative control)
Baselines b0..b5 are REUSED from the pivot s3 results (identical protocol;
read-only reuse of their caches/hypotheses where keys match).

Track 2 (nearmiss): NM-A (w'-inserted audio; query w unspoken; conditions
A1 [w+distractors] / A2 [w, w'+distractors]) and NM-B (semantically-
informative template sentences; ranking + injection accuracy).

Ablations: k in {5, 10, 20}, fusion weights (0.3/0.7, 0.7/0.3), and
context-window K in {2, 5} around the insertion point (seed-0 / N=100,
clearly labeled in the artifacts).

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/run_context_e2e.py --stage all
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import pivot_protocol as pp
import scoring
from build_nearmiss_e2e import NM_A_NAME, NM_B_NAME, stage_nm_a, stage_nm_b
from common import DATA_DIR, OUT_DIR, log
from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p

from prever_bias.data.hotwords import distractor_sampling
from prever_bias.eval.e2e_eval import b_wer, u_wer, wer
from prever_bias.models.context_scorer import (
    ClozeContextScorer,
    LexicalTraceScorer,
    threshold_at_fpr,
    topk_mask,
)
from run_e2e import build_bias_lists, make_nm_map
from run_pivot_e2e import (
    evaluate_block,
    score_words_sliding,
)
from whisper_asr import WhisperASR

CTX_DIR = OUT_DIR / "context_e2e"
CTX_CACHE = CTX_DIR / "cache"
PIVOT_CACHE = OUT_DIR / "pivot_e2e" / "cache"
BASELINE_RESULTS = OUT_DIR / "pivot_e2e" / "pivot_results__s3.json"
BASELINE_HYBRID = OUT_DIR / "pivot_e2e" / "hybrid_summary__s3.json"

SEEDS_DEFAULT = (20261221, 20261222, 20261223)
N_SWEEP_DEFAULT = (0, 100)
GATE_FPR = 0.01
ALPHA_GATE = 4.0  # baseline-selected fusion magnitude (pivot s3 meta)
K_TOPK = 10
THETA_FPR_TARGET = 0.05  # candidate-level FPR for the b7 threshold rule
N_DISTRACT_CAL = 20  # calibration distractors per utterance (tune_hybrid parity)
CAL_SEED_HYB = 777  # tune_hybrid distractor seed (parity)
BASELINE_METHODS = (
    "b0_no_bias", "b1_always_boost", "b2_car_gate", "b3_modea_gate",
    "b3u_modea_utt", "b4_gate_lm", "b5_utt_lm",
)
CTX_METHODS = (
    "b6_ctx_topk", "b7_ctx_thresh", "b8_pstopk", "b9_lmtopk", "b10_randtopk",
    "b11_ctx_compare", "b12_ctx_cmpnm", "b13_ctx_both",
)
# ablation families (user directive 2026-12-22: Mode B's counterfactual
# insight moved from the acoustic domain (RC1-dead) to the linguistic one):
#   (a) independent scoring only      -> b7_ctx_thresh
#   (b) comparison / counterfactual   -> b11_ctx_compare, b12_ctx_cmpnm
#   (c) both                          -> b13_ctx_both
FUSION_WEIGHTS = {"cloze": 0.5, "psim": 0.5}
TIDY_SKIP = {"method", "per_item", "band_stats", "utt_detect", "pos_offset_diag",
             "n_pos", "n_anti", "source", "rule", "condition", "n_items",
             "alias_of", "family", "note", "theta", "tau_lo_raw", "tau_hi_raw"}


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def _ctx_cache_path(name: str) -> Path:
    """Return a cache file path under CTX_CACHE (created on demand).

    Args:
        name: Cache file name.

    Returns:
        Path CTX_CACHE/<name>.
    """
    CTX_CACHE.mkdir(parents=True, exist_ok=True)
    return CTX_CACHE / name


def _load_json(path: Path) -> object:
    """Read a JSON file.

    Args:
        path: Source file.

    Returns:
        Parsed object.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: Path, obj: object) -> None:
    """Write JSON (indent=2), creating parents.

    Args:
        path: Destination file.
        obj: JSON-serializable object.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _mean(xs) -> float:
    """Mean of a list (0.0 when empty).

    Args:
        xs: Numeric list.

    Returns:
        Arithmetic mean rounded to 4 decimals.
    """
    return round(float(np.mean(xs)), 4) if len(xs) else 0.0


def get_hyps(
    asr,
    waves: list,
    pivot_key: str | None,
    ctx_key: str,
    bias_lists: list | None = None,
    alpha: float = 0.0,
    no_cache: bool = False,
) -> list:
    """First-pass/decoded hypotheses with pivot-cache reuse (read-only).

    Resolution order: (1) the named file under the shared pivot cache (when
    ``pivot_key`` matches a baseline artifact, e.g. ``hyps_b0_pos_n400__s3``),
    (2) the context cache under CTX_CACHE, (3) a fresh decode cached to
    CTX_CACHE. The pivot cache is never written by this runner.

    Args:
        asr: WhisperASR instance.
        waves: Utterance waveforms.
        pivot_key: Optional pivot-cache file stem to reuse (read-only).
        ctx_key: Context-cache file stem (under CTX_CACHE).
        bias_lists: Per-item bias word lists (None = unbiased decoding).
        alpha: Fusion magnitude for biased decoding.
        no_cache: Force recomputation.

    Returns:
        List of hypothesis word lists.
    """
    if pivot_key:
        ppath = PIVOT_CACHE / f"{pivot_key}.json"
        if ppath.exists():
            return _load_json(ppath)
    cpath = _ctx_cache_path(f"{ctx_key}.json")
    if cpath.exists() and not no_cache:
        return _load_json(cpath)
    h, _ = asr.transcribe(waves, bias_lists, alpha_gate=alpha, batch_size=8)
    _save_json(cpath, h)
    log(f"hyps cached -> {ctx_key}")
    return h


# ---------------------------------------------------------------------------
# context scoring infrastructure
# ---------------------------------------------------------------------------

def _ins_idx(item: dict, hyp_len: int, seg_durations: dict) -> int:
    """Insertion-mapped position in the hypothesis (proportional mapping).

    Args:
        item: e2e/NM item meta (``pos_span_s`` / ``seg_id``).
        hyp_len: Hypothesis token count.
        seg_durations: seg_id -> background duration map.

    Returns:
        Clamped word index in [0, hyp_len) (0 when no span is known).
    """
    span = item.get("pos_span_s")
    if not span or hyp_len <= 0:
        return 0
    dur = seg_durations.get(item.get("seg_id"), 0.0)
    if dur <= 0:
        dur = 5.0
    frac = float(span[0]) / dur
    return max(0, min(int(round(frac * hyp_len)), hyp_len - 1))


def compute_set_scores(
    cloze: ClozeContextScorer,
    hyps: list[list[str]],
    words_per_item: list[list[str]],
    g2p_fn,
    cache_name: str,
    window_k: int | None = None,
    ins_indices: list[int] | None = None,
    no_cache: bool = False,
) -> list[dict]:
    """Per-item cloze/phonesim/lexical scores for a candidate list (cached).

    Args:
        cloze: LM cloze scorer.
        hyps: First-pass hypotheses (seed-independent).
        words_per_item: Candidate words per item.
        g2p_fn: Grapheme-to-phoneme function (phonesim adapter).
        cache_name: Cache file name under CTX_CACHE.
        window_k: When set, restrict cloze positions to insertion ±K
            (``ins_indices`` required).
        ins_indices: Per-item insertion-mapped hypothesis positions.
        no_cache: Force recomputation.

    Returns:
        List of per-item dicts: ``cloze_pos`` (n_words, n_pos matrix),
        ``cloze`` (max-aggregated), ``psim``, ``lex`` arrays.
    """
    path = _ctx_cache_path(cache_name)
    if path.exists() and not no_cache:
        log(f"context scores: loaded cache {cache_name}")
        return _load_json(path)
    psim_cache: dict = {}
    lex = LexicalTraceScorer()
    out: list[dict] = []
    for i, (hyp, words) in enumerate(zip(hyps, words_per_item)):
        ht = [str(t).lower() for t in hyp]
        if window_k is not None and ins_indices is not None:
            lo = max(0, ins_indices[i] - window_k)
            hi = min(len(ht), ins_indices[i] + window_k + 1)
            positions = list(range(lo, max(lo + 1, hi)))
        else:
            positions = None
        per_pos = cloze.per_position_scores(ht, words, positions)
        out.append({
            "cloze_pos": per_pos.tolist(),
            "cloze": (per_pos.max(axis=1) if per_pos.shape[1] else np.zeros(len(words))).tolist(),
            "psim": [float(pp.first_pass_confirmation(ht, w, g2p_fn, psim_cache)) for w in words],
            "lex": lex.score_words(ht, words).tolist(),
        })
        if (i + 1) % 50 == 0:
            log(f"context scores {cache_name}: {i + 1}/{len(hyps)}")
    _save_json(path, out)
    log(f"context scores: cached -> {cache_name}")
    return out


def union_candidates(
    items: list[dict],
    vocab: dict,
    seeds: list[int],
    n_bias: int,
    builder=None,
) -> list[list[str]]:
    """Union of per-item bias-list words across seeds (scoring efficiency).

    Args:
        items: Item metas.
        vocab: Vocab dict.
        seeds: Run seeds whose bias lists are unioned.
        n_bias: Bias-list size per seed.
        builder: Optional custom bias-list builder (items, vocab, n, seed).

    Returns:
        Per-item union word lists (first seed's order, then new words).
    """
    bld = builder or build_bias_lists
    per_seed = [bld(items, vocab, n_bias, seed=s) for s in seeds]
    union: list[list[str]] = []
    for i in range(len(items)):
        seen: list[str] = list(per_seed[0][i])
        for bl in per_seed[1:]:
            for w in bl[i]:
                if w not in seen:
                    seen.append(w)
        union.append(seen)
    return union


def fused_from_item(
    cloze_arr: np.ndarray,
    psim_arr: np.ndarray,
    stats: dict[str, tuple[float, float]],
    weights: dict[str, float],
) -> np.ndarray:
    """Z-normalized weighted fusion of cached component arrays.

    Args:
        cloze_arr: Cloze scores per candidate.
        psim_arr: Phonesim scores per candidate.
        stats: Component -> (mean, std) calibration statistics.
        weights: Component -> fusion weight.

    Returns:
        Fused score array (n_candidates,).
    """
    out = np.zeros(len(cloze_arr))
    for comp, arr in (("cloze", cloze_arr), ("psim", psim_arr)):
        w = weights.get(comp, 0.0)
        if w == 0.0:
            continue
        mu, sd = stats[comp]
        out += w * (np.asarray(arr, dtype=np.float64) - mu) / (sd or 1.0)
    return out


# ---------------------------------------------------------------------------
# selection rules (fusion with the acoustic utt-gate; gate unchanged)
# ---------------------------------------------------------------------------

def seeded_item_seed(base_seed: int, item_idx: int) -> int:
    """Deterministic per-item RNG seed for tie-breaking.

    Args:
        base_seed: Run seed.
        item_idx: Item index.

    Returns:
        Integer seed (deterministic across processes; no salted hash()).
    """
    return (base_seed * 1000003 + item_idx * 9176 + 17) % (2**31 - 1)


def det_seed(*parts: str) -> int:
    """Deterministic seed from string parts (crc32, process-salt-free).

    Args:
        *parts: String fragments to combine.

    Returns:
        Integer seed.
    """
    return zlib.crc32("|".join(parts).encode()) % (2**31 - 1)


def select_inject(
    detected: bool,
    scores: np.ndarray,
    words: list[str],
    rule: str,
    base_seed: int,
    item_idx: int,
    k: int = K_TOPK,
    theta: float | None = None,
) -> list[str]:
    """Apply the word-selection rule given utterance-gate detection.

    Args:
        detected: Whether the acoustic utt-gate fired.
        scores: Per-candidate context scores (component or fused array).
        words: Candidate word list (bias-list order).
        rule: One of ``topk`` / ``thresh`` / ``random`` / ``all``.
        base_seed: Run seed (tie-breaking / random control).
        item_idx: Item index.
        k: Top-k size.
        theta: Threshold for ``thresh``.

    Returns:
        Injected word list (empty when the gate did not fire).
    """
    if not detected or not words:
        return []
    s = np.asarray(scores, dtype=np.float64)
    if rule == "all":
        return list(words)
    if rule == "random":
        rng = np.random.default_rng(seeded_item_seed(base_seed, item_idx))
        s = rng.uniform(size=len(words))
        rule = "topk"  # random scores + top-k selection
    if rule == "topk":
        mask = topk_mask(s, k, rng_seed=seeded_item_seed(base_seed, item_idx))
    elif rule == "thresh":
        mask = s >= float(theta)
    else:
        raise ValueError(f"unknown rule {rule!r}")
    return [w for w, m in zip(words, mask) if m]


def compute_twin_scores(
    ctx: dict,
    hyps: list[list[str]],
    bias_lists: list[list[str]],
    nm_map: dict[str, str],
    g2p_fn,
    cache_name: str,
    no_cache: bool = False,
) -> list[dict]:
    """Context scores for each candidate's phonological near-miss twin.

    The counterfactual comparison rules (b12/b13) need ctx(twin(w)) for
    every candidate w; twins are (by the fix_nm_map convention) NOT in the
    bias lists, so they are missing from the union score caches and scored
    here on the fly (cached per set/seed/N).

    Args:
        ctx: Shared context (``cloze`` scorer).
        hyps: First-pass hypotheses per item.
        bias_lists: Per-item candidate word lists.
        nm_map: Word -> near-miss twin (fix_nm_map convention).
        g2p_fn: Grapheme-to-phoneme function (phonesim for twins).
        cache_name: Cache file name under CTX_CACHE.
        no_cache: Force recomputation.

    Returns:
        Per-item dicts: ``twins`` (word list), ``cloze`` (max-aggregated),
        ``psim`` arrays aligned with the bias lists.
    """
    path = _ctx_cache_path(cache_name)
    if path.exists() and not no_cache:
        return _load_json(path)
    psim_cache: dict = {}
    out: list[dict] = []
    for i, (hyp, bl) in enumerate(zip(hyps, bias_lists)):
        ht = [str(t).lower() for t in hyp]
        twins = [nm_map.get(w, w) for w in bl]
        per = ctx["cloze"].per_position_scores(ht, twins)
        cloze = (per.max(axis=1) if per.shape[1] else np.zeros(len(twins))).tolist()
        psim = [float(pp.first_pass_confirmation(ht, t, g2p_fn, psim_cache)) for t in twins]
        out.append({"twins": twins, "cloze": cloze, "psim": psim})
        if (i + 1) % 100 == 0:
            log(f"twin scores {cache_name}: {i + 1}/{len(hyps)}")
    _save_json(path, out)
    log(f"twin scores: cached -> {cache_name}")
    return out


def compare_inject(
    detected: bool,
    bl: list[str],
    disc: np.ndarray,
    fused: np.ndarray,
    twin_fused: np.ndarray,
    rule: str,
    base_seed: int,
    item_idx: int,
    tau_lo: float,
    tau_hi: float,
    theta: float | None = None,
) -> list[str]:
    """Comparison-based (counterfactual-linguistic) injection rule.

    Mode B's counterfactual STRUCTURE (relative comparison, not absolute
    scores) moved from the acoustic domain (RC1-dead: w/w' are acoustically
    equivalent) to the linguistic domain:

    - ``compare`` (b11): gate fired -> inject clear acoustic accepts
      (word disc >= tau_hi) PLUS the winner of a relative linguistic-fit
      comparison among the borderline band candidates (tau_lo <= disc <
      tau_hi): winner-take-all argmax of the fused context score, seeded
      tie-breaking, no absolute threshold.
    - ``cmpnm`` (b12): gate fired -> inject w iff the context prefers w
      over its phonological twin: ctx(w) >= ctx(twin(w)) (seeded coin on
      ties) -- the linguistic-domain counterfactual s = ctx(w') - ctx(w).
    - ``both`` (b13): gate fired -> inject w iff the independent threshold
      passes (ctx(w) >= theta) AND the twin counterfactual passes.

    Args:
        detected: Whether the acoustic utt-gate fired.
        bl: Candidate word list.
        disc: Word-level disc scores aligned with ``bl``.
        fused: Fused context scores aligned with ``bl``.
        twin_fused: Fused context scores of the twins, aligned with ``bl``.
        rule: ``compare`` / ``cmpnm`` / ``both``.
        base_seed: Run seed (tie-breaking).
        item_idx: Item index.
        tau_lo: Band-entry raw disc threshold.
        tau_hi: Clear-accept raw disc threshold.
        theta: Fused-score threshold (``both`` rule).

    Returns:
        Injected word list (empty when the gate did not fire).
    """
    if not detected or not bl:
        return []
    rng = np.random.default_rng(seeded_item_seed(base_seed, item_idx))
    s = np.asarray(disc, dtype=np.float64)
    if rule == "compare":
        clear = s >= tau_hi
        band = (s >= tau_lo) & (~clear)
        keep = clear.copy()
        if band.any():
            idx_band = np.where(band)[0]
            keys = fused[idx_band] + rng.uniform(0.0, 1e-9, size=len(idx_band))
            keep[idx_band[int(np.argmax(keys))]] = True
        return [w for w, k in zip(bl, keep) if k]
    if rule in ("cmpnm", "both"):
        keep = []
        f = np.asarray(fused, dtype=np.float64)
        t = np.asarray(twin_fused, dtype=np.float64)
        for j, w in enumerate(bl):
            if rule == "both" and theta is not None and f[j] < float(theta):
                continue
            win = f[j] > t[j] or (f[j] == t[j] and rng.uniform() < 0.5)
            if win:
                keep.append(w)
        return keep
    raise ValueError(f"unknown comparison rule {rule!r}")


# ---------------------------------------------------------------------------
# gate scores (pivot cache reuse, read-only) + fallback computation
# ---------------------------------------------------------------------------

def fix_nm_map(vocab: dict, bias_lists: list[list[str]]) -> dict[str, str]:
    """Near-miss map with the run_e2e convention (in-list collision fix-up).

    Args:
        vocab: Vocab dict (nm_map + distractors).
        bias_lists: All bias lists (collision source).

    Returns:
        Word -> near-miss word (always != word, never in the item's list).
    """
    nm_map = make_nm_map(vocab, bias_lists)
    for bl in bias_lists:
        for w in bl:
            if nm_map.get(w) in bl:
                alt = [d for d in vocab["distractors"] if d != w and d not in bl]
                nm_map[w] = alt[0] if alt else w
    return nm_map


def load_gate_scores(
    seed: int,
    n_bias: int,
    set_name: str,
    ctx: dict,
    waves: list,
    bias_lists: list[list[str]],
) -> list[np.ndarray]:
    """Load disc-head gate scores from the pivot cache (or recompute).

    Reuses ``outputs/experiments/pivot_e2e/cache/e2e_scores_s{seed}_n{n}
    __s3_{set}.json`` when present so utt-gate detections match the baseline
    b3u/b4/b5 runs exactly; otherwise recomputes with the same sliding
    scorer and nm_map convention.

    Args:
        seed: Run seed.
        n_bias: Bias-list size.
        set_name: ``pos`` or ``anti``.
        ctx: Shared context (model/frontend/vocab/g2p...).
        waves: Waveforms to score (fallback path).
        bias_lists: Per-item bias lists (fallback path).

    Returns:
        Per-item disc score arrays.
    """
    path = PIVOT_CACHE / f"e2e_scores_s{seed}_n{n_bias}__s3_{set_name}.json"
    if path.exists() and not ctx.get("no_cache", False):
        blob = _load_json(path)
        return [np.asarray(x) for x in blob["disc"]]
    log(f"gate scores: pivot cache missing for s{seed}/n{n_bias}/{set_name} -> recomputing")
    nm_map = fix_nm_map(ctx["vocab"], bias_lists)
    disc, _ = score_words_sliding(
        ctx["model"], waves, bias_lists, nm_map, ctx["frontend"],
        ctx["phoneme_vocab"], ctx["char_vocab"], ctx["g2p"], seed_base=seed + 31,
    )
    return disc


def utt_detect(disc_scores: list[np.ndarray], tau_utt: float) -> list[bool]:
    """Utterance-level insertion detections at threshold tau_utt.

    Args:
        disc_scores: Per-item sliding disc-head score arrays.
        tau_utt: Raw-score threshold (calibration operating point).

    Returns:
        Per-item boolean detection list.
    """
    return [bool(len(s) and float(np.max(s)) >= tau_utt) for s in disc_scores]


# ---------------------------------------------------------------------------
# baseline reuse
# ---------------------------------------------------------------------------

def load_baseline(tag: str = "s3") -> dict:
    """Load baseline pivot results + gate operating points (read-only).

    Args:
        tag: Baseline run tag.

    Returns:
        Dict with ``blocks`` (seed -> n -> method -> metrics), ``tau_utt``,
        ``theta5``, ``tau_hi_raw``/``tau_lo_raw`` (word-level band edges at
        the target FPR), ``alpha_gate``.
    """
    suffix = f"__{tag}" if tag else ""
    res = _load_json(OUT_DIR / "pivot_e2e" / f"pivot_results{suffix}.json")
    hyb = _load_json(OUT_DIR / "pivot_e2e" / f"hybrid_summary{suffix}.json")
    pa = hyb["per_alpha"][str(GATE_FPR)]
    return {
        "blocks": res["seeds"],
        "tau_utt": hyb["utt_gate"]["operating_points"][str(GATE_FPR)]["tau_utt_raw"],
        "theta5": hyb["utt_lm_select"]["theta_best"],
        "tau_hi_raw": pa["tau_hi_raw"],
        "tau_lo_raw": pa["tau_lo_raw"],
        "alpha_gate": res.get("alpha_gate") or ALPHA_GATE,
    }


# ---------------------------------------------------------------------------
# stage: lmcal (calibration of theta + fusion stats on pivot_cal, gate words)
# ---------------------------------------------------------------------------

def stage_lmcal(ctx: dict, no_cache: bool = False) -> dict:
    """Calibrate context-selection thresholds/fusion stats on pivot_cal.

    Candidates mirror ``tune_hybrid`` (query word + 20 seeded distractors
    per calibration utterance; gate-block words -- disjoint from e2e).
    Reports per-scorer candidate AUC, fusion z-stats, and theta at target
    candidate FPRs. Writes ``context_cal_summary.json``.

    Args:
        ctx: Shared context (cal waves/items/hyps, cloze scorer, g2p...).
        no_cache: Force recomputation.

    Returns:
        Calibration summary dict.
    """
    cal_items = ctx["cal_items"]
    cal_hyps = ctx["cal_hyps"]
    vocab = ctx["vocab"]
    # key by cal-set size: quick (200) and full (800) splits must not collide
    cache_name = f"ctx_cal_n{N_DISTRACT_CAL}_s{CAL_SEED_HYB}_cal{len(cal_items)}.json"
    path = _ctx_cache_path(cache_name)

    rng = np.random.default_rng(CAL_SEED_HYB)
    cand_words: list[list[str]] = []
    for it in cal_items:
        ref_words = set(pp.tokenize_words(it.get("text", "")))
        word = it["word"]
        candidates = [
            w for w in vocab["distractors"]
            if w.lower() not in ref_words and w != word
        ]
        extra = distractor_sampling(
            candidates, N_DISTRACT_CAL, exclude={word},
            seed=int(rng.integers(1 << 30)),
        )
        cand_words.append([word] + extra)

    if path.exists() and not no_cache:
        scores = _load_json(path)
        log("lmcal: loaded cached candidate scores")
    else:
        log(f"lmcal: scoring {sum(len(c) for c in cand_words)} calibration candidates...")
        scores = compute_set_scores(
            ctx["cloze"], cal_hyps, cand_words, ctx["g2p"], cache_name,
            no_cache=no_cache,
        )

    labels: list[int] = []
    for i, it in enumerate(cal_items):
        q = 1 if it["class"] == "present" else 0
        labels.extend([q] + [0] * (len(cand_words[i]) - 1))
    l_all = np.asarray(labels)

    def _flat(comp: str) -> np.ndarray:
        return np.asarray(
            [v for row in scores for v in row[comp]], dtype=np.float64
        )

    pooled_c = _flat("cloze")
    pooled_p = _flat("psim")
    stats = {
        "cloze": (float(pooled_c.mean()), float(pooled_c.std())),
        "psim": (float(pooled_p.mean()), float(pooled_p.std())),
    }
    summary: dict = {
        "n_items": len(cal_items),
        "n_candidates": int(len(l_all)),
        "n_distract": N_DISTRACT_CAL,
        "seed": CAL_SEED_HYB,
        "auc": {
            "cloze": round(pp.auc_score(pooled_c, l_all), 4),
            "psim": round(pp.auc_score(pooled_p, l_all), 4),
            "lex": round(pp.auc_score(_flat("lex"), l_all), 4),
        },
        "fusion_stats": {
            "cloze": [round(stats["cloze"][0], 6), round(stats["cloze"][1], 6)],
            "psim": [round(stats["psim"][0], 6), round(stats["psim"][1], 6)],
        },
        "theta": {},
    }
    fused_all = np.concatenate([
        fused_from_item(np.asarray(row["cloze"]), np.asarray(row["psim"]),
                        stats, FUSION_WEIGHTS)
        for row in scores
    ])
    summary["auc"]["fused"] = round(pp.auc_score(fused_all, l_all), 4)
    for target in (0.01, THETA_FPR_TARGET):
        thr, tpr, fpr = threshold_at_fpr(fused_all, l_all, target)
        summary["theta"][str(target)] = {
            "theta_fused": round(float(thr), 6), "tpr": round(tpr, 4), "fpr": round(fpr, 4),
        }
    for comp, arr in (("cloze", pooled_c), ("psim", pooled_p)):
        thr, tpr, fpr = threshold_at_fpr(arr, l_all, THETA_FPR_TARGET)
        summary["theta"][f"{comp}_fpr{THETA_FPR_TARGET}"] = {
            "theta": round(float(thr), 6), "tpr": round(tpr, 4), "fpr": round(fpr, 4),
        }
    log(f"lmcal: AUC cloze={summary['auc']['cloze']} psim={summary['auc']['psim']} "
        f"fused={summary['auc']['fused']} | "
        f"theta@5%={summary['theta'][str(THETA_FPR_TARGET)]['theta_fused']}")
    return summary


# ---------------------------------------------------------------------------
# stage: e2e (Track 1)
# ---------------------------------------------------------------------------

def run_e2e_block(
    seed: int,
    n_bias: int,
    ctx: dict,
    baseline: dict,
    cal_summary: dict,
    variants: list[dict] | None = None,
) -> dict:
    """Run the context methods for one (seed, n_bias) config.

    At N=0 every top-k rule degenerates to inject-on-detect (single
    candidate), so the top-k methods are decoded once and aliased (saves
    redundant passes; noted in the blocks).

    Args:
        seed: Run seed.
        n_bias: Bias-list size.
        ctx: Shared context.
        baseline: Loaded baseline dict (tau_utt etc.).
        cal_summary: lmcal summary (theta/stats).
        variants: Optional ablation variants (kind: ``k`` / ``weights`` /
            ``kwindow``).

    Returns:
        Dict method -> metrics block (context methods only).
    """
    vocab = ctx["vocab"]
    asr = ctx["asr"]
    pos_waves, pos_items = ctx["pos_waves"], ctx["pos_items"]
    anti_waves, anti_items = ctx["anti_waves"], ctx["anti_items"]
    pos_refs, anti_refs = ctx["pos_refs"], ctx["anti_refs"]
    seg_durations = ctx["seg_durations"]
    tag = ctx.get("tag", "")
    no_cache = ctx.get("no_cache", False)
    hyps_pos, hyps_anti = ctx["hyps_pos_b0"], ctx["hyps_anti_b0"]

    bias_pos = build_bias_lists(pos_items, vocab, n_bias, seed=seed)
    bias_anti = build_bias_lists(anti_items, vocab, n_bias, seed=seed + 7919)

    disc_pos = load_gate_scores(seed, n_bias, "pos", ctx, pos_waves, bias_pos)
    disc_anti = load_gate_scores(seed, n_bias, "anti", ctx, anti_waves, bias_anti)
    tau_utt = baseline["tau_utt"]
    det_pos = utt_detect(disc_pos, tau_utt)
    det_anti = utt_detect(disc_anti, tau_utt)

    # ---- context scores (union across seeds for N>0; cached) ----------------
    # NOTE: the anti builder runs at seed+7919 (run_e2e_config convention) --
    # the union MUST use the same offsets or words mismatch.
    seeds = ctx["seeds"]
    if n_bias == 0:
        union_pos = [[it["word"]] for it in pos_items]
        union_anti = [list(bl) for bl in bias_anti]
        cache_pos = f"ctx_pos_n0{tag}.json"
        cache_anti = f"ctx_anti_n0{tag}.json"
    else:
        union_pos = union_candidates(pos_items, vocab, seeds, n_bias)
        union_anti = union_candidates(
            anti_items, vocab, [s + 7919 for s in seeds], n_bias)
        cache_pos = f"ctx_pos_n{n_bias}_union{tag}.json"
        cache_anti = f"ctx_anti_n{n_bias}_union{tag}.json"

    full_pos = compute_set_scores(ctx["cloze"], hyps_pos, union_pos, ctx["g2p"],
                                  cache_pos, no_cache=no_cache)
    full_anti = compute_set_scores(ctx["cloze"], hyps_anti, union_anti, ctx["g2p"],
                                   cache_anti, no_cache=no_cache)
    idx_pos = [{w: j for j, w in enumerate(words)} for words in union_pos]
    idx_anti = [{w: j for j, w in enumerate(words)} for words in union_anti]

    stats = {
        "cloze": tuple(cal_summary["fusion_stats"]["cloze"]),
        "psim": tuple(cal_summary["fusion_stats"]["psim"]),
    }
    theta = cal_summary["theta"][str(THETA_FPR_TARGET)]["theta_fused"]

    def _item_scores(i: int, full: list[dict], idx: list[dict], bl: list[str]):
        """(cloze, psim, fused) arrays aligned to one bias list."""
        row = full[i]
        jmap = idx[i]
        c = np.asarray([row["cloze"][jmap[w]] for w in bl], dtype=np.float64)
        p = np.asarray([row["psim"][jmap[w]] for w in bl], dtype=np.float64)
        return c, p

    def _hyps(method: str, waves, lists, set_name: str):
        return get_hyps(
            asr, waves, None,
            f"hyps_{method}_s{seed}_n{n_bias}{tag}_{set_name}_a{ALPHA_GATE}",
            bias_lists=lists, alpha=ALPHA_GATE, no_cache=no_cache,
        )

    blocks: dict = {}

    def _emit(name: str, inj_pos: list[list[str]], inj_anti: list[list[str]],
              extra: dict | None = None):
        hp = _hyps(name, pos_waves, inj_pos, "pos")
        ha = _hyps(name, anti_waves, inj_anti, "anti")
        blk = evaluate_block(
            name, pos_refs, hp, pos_items, bias_pos, inj_pos,
            anti_refs, ha, anti_items, bias_anti, inj_anti,
        )
        if extra:
            blk.update(extra)
        blocks[name] = blk

    def _mk_scores(i: int, det: bool, bl: list[str], full, idx, comp: str,
                   weights: dict | None):
        c, p = _item_scores(i, full, idx, bl)
        if comp == "cloze":
            return c
        if comp == "psim":
            return p
        return fused_from_item(c, p, stats, weights or FUSION_WEIGHTS)

    # ---- comparison-based (counterfactual-linguistic) injection (b11/b12/b13)
    # Mode B's counterfactual STRUCTURE moved to the linguistic domain
    # (user directive 2026-12-22): relative comparison instead of absolute
    # scores. Families: (a) independent = b7, (b) comparison = b11/b12,
    # (c) both = b13.
    tau_lo, tau_hi = baseline["tau_lo_raw"], baseline["tau_hi_raw"]
    # twin map WITHOUT the in-list fix-up: the counterfactual comparison must
    # use the phonological near-miss of w even when that twin is itself a
    # list member (the A2 w-vs-w' case is exactly what we compare).
    nm_map_t = make_nm_map(vocab, bias_pos + bias_anti)
    twin_pos = compute_twin_scores(
        ctx, hyps_pos, bias_pos, nm_map_t, ctx["g2p"],
        f"ctx_twin_pos_s{seed}_n{n_bias}{tag}.json", no_cache)
    twin_anti = compute_twin_scores(
        ctx, hyps_anti, bias_anti, nm_map_t, ctx["g2p"],
        f"ctx_twin_anti_s{seed}_n{n_bias}{tag}.json", no_cache)

    def _cmp_injections(rule: str):
        """Per-set injection lists for one comparison rule."""
        inj_pos, inj_anti = [], []
        for i in range(len(pos_items)):
            bl = bias_pos[i]
            c, p = _item_scores(i, full_pos, idx_pos, bl)
            f = fused_from_item(c, p, stats, FUSION_WEIGHTS)
            tf = fused_from_item(np.asarray(twin_pos[i]["cloze"]),
                                 np.asarray(twin_pos[i]["psim"]),
                                 stats, FUSION_WEIGHTS)
            inj_pos.append(compare_inject(det_pos[i], bl, disc_pos[i], f, tf,
                                          rule, seed, i, tau_lo, tau_hi, theta))
        for i in range(len(anti_items)):
            bl = bias_anti[i]
            c, p = _item_scores(i, full_anti, idx_anti, bl)
            f = fused_from_item(c, p, stats, FUSION_WEIGHTS)
            tf = fused_from_item(np.asarray(twin_anti[i]["cloze"]),
                                 np.asarray(twin_anti[i]["psim"]),
                                 stats, FUSION_WEIGHTS)
            inj_anti.append(compare_inject(det_anti[i], bl, disc_anti[i], f, tf,
                                           rule, seed, i, tau_lo, tau_hi, theta))
        return inj_pos, inj_anti

    COMPARISON_FAMILIES = {
        "b11_ctx_compare": ("compare", "(b) comparison: band winner-take-all by linguistic fit"),
        "b12_ctx_cmpnm": ("cmpnm", "(b) counterfactual: ctx(w) vs ctx(twin(w))"),
        "b13_ctx_both": ("both", "(c) both: independent threshold AND twin counterfactual"),
    }

    def _emit_comparisons():
        for name, (rule, fam) in COMPARISON_FAMILIES.items():
            inj_pos, inj_anti = _cmp_injections(rule)
            _emit(name, inj_pos, inj_anti,
                  {"rule": f"comparison:{rule}", "family": fam,
                   "tau_lo_raw": tau_lo, "tau_hi_raw": tau_hi, "theta": theta})

    # N=0 shortcut: every top-k rule == inject-on-detect (single candidate),
    # which is EXACTLY the baseline b3u injection -> alias its block (no
    # redundant decodes); only the threshold rule differs and is decoded.
    if n_bias == 0:
        base_b3u = ctx.get("baseline_blocks", {}).get(str(seed), {}).get(str(n_bias), {}).get("b3u_modea_utt")
        for m in ("b6_ctx_topk", "b8_pstopk", "b9_lmtopk", "b10_randtopk"):
            if base_b3u is not None:
                blocks[m] = {
                    **base_b3u, "method": m, "alias_of": "b3u_modea_utt",
                    "note": ("N=0: single candidate -> top-k/random selection == "
                             "inject-on-detect == b3u injection (aliased, not re-decoded)"),
                }
            else:
                inj0p = [list(bl) if d else [] for bl, d in zip(bias_pos, det_pos)]
                inj0a = [list(bl) if d else [] for bl, d in zip(bias_anti, det_anti)]
                _emit(m, inj0p, inj0a, {"note": "N=0 inject-on-detect fallback"})
        inj_pos7 = [
            select_inject(det_pos[i], _mk_scores(i, det_pos[i], bias_pos[i], full_pos, idx_pos, "fused", None),
                          bias_pos[i], "thresh", seed, i, theta=theta)
            for i in range(len(pos_items))
        ]
        inj_anti7 = [
            select_inject(det_anti[i], _mk_scores(i, det_anti[i], bias_anti[i], full_anti, idx_anti, "fused", None),
                          bias_anti[i], "thresh", seed, i, theta=theta)
            for i in range(len(anti_items))
        ]
        _emit("b7_ctx_thresh", inj_pos7, inj_anti7, {"rule": f"thresh theta={theta}"})
        _emit_comparisons()
        log(f"N={n_bias} seed={seed}: recall " + " ".join(f"{m}={blocks[m]['hotword_recall']}" for m in blocks))
        return blocks

    def _mk_full(rule: str, k: int = K_TOPK, weights: dict | None = None,
                 comp: str = "fused"):
        """Two-sided rule factory over (pos, anti) score caches."""
        def fn_pair():
            inj_pos = [
                select_inject(det_pos[i],
                              _mk_scores(i, det_pos[i], bias_pos[i], full_pos, idx_pos, comp, weights),
                              bias_pos[i], rule, seed, i, k=k, theta=theta)
                for i in range(len(pos_items))
            ]
            inj_anti = [
                select_inject(det_anti[i],
                              _mk_scores(i, det_anti[i], bias_anti[i], full_anti, idx_anti, comp, weights),
                              bias_anti[i], rule, seed, i, k=k, theta=theta)
                for i in range(len(anti_items))
            ]
            return inj_pos, inj_anti
        return fn_pair

    for name, comp, weights, rule, k in (
        ("b6_ctx_topk", "fused", None, "topk", K_TOPK),
        ("b7_ctx_thresh", "fused", None, "thresh", K_TOPK),
        ("b8_pstopk", "psim", None, "topk", K_TOPK),
        ("b9_lmtopk", "cloze", None, "topk", K_TOPK),
        ("b10_randtopk", "fused", None, "random", K_TOPK),
    ):
        fn_pair = _mk_full(rule, k=k, weights=weights, comp=comp)
        inj_pos, inj_anti = fn_pair()
        extra = {"rule": f"{rule} k={k} {comp}"}
        if weights:
            extra["rule"] += f" weights={weights}"
        _emit(name, inj_pos, inj_anti, extra)

    # ---- comparison-based families (b) compare / (b) counterfactual / (c) both
    _emit_comparisons()

    # ---- ablation variants ---------------------------------------------------
    for v in (variants or []):
        kind = v.get("kind")
        if kind == "k":
            fn_pair = _mk_full("topk", k=v["k"])
            inj_pos, inj_anti = fn_pair()
            _emit(v["name"], inj_pos, inj_anti, {"rule": f"topk k={v['k']} fused"})
        elif kind == "weights":
            fn_pair = _mk_full("topk", k=v.get("k", K_TOPK), weights=v["weights"])
            inj_pos, inj_anti = fn_pair()
            _emit(v["name"], inj_pos, inj_anti, {"rule": f"topk weights={v['weights']}"})
        elif kind == "kwindow":
            kw = v["kwindow"]
            ins_pos = [_ins_idx(it, len(hyps_pos[i]), seg_durations)
                       for i, it in enumerate(pos_items)]
            ins_anti = [len(hyps_anti[i]) // 2 for i in range(len(anti_items))]
            full_pos_w = compute_set_scores(
                ctx["cloze"], hyps_pos, union_pos, ctx["g2p"],
                f"ctx_pos_n{n_bias}_win{kw}{tag}.json",
                window_k=kw, ins_indices=ins_pos, no_cache=no_cache)
            full_anti_w = compute_set_scores(
                ctx["cloze"], hyps_anti, union_anti, ctx["g2p"],
                f"ctx_anti_n{n_bias}_win{kw}{tag}.json",
                window_k=kw, ins_indices=ins_anti, no_cache=no_cache)

            def _win_scores(i, full_w, jmap, bl):
                out = []
                for w in bl:
                    vals = full_w[i]["cloze_pos"][jmap[w]]
                    out.append(max(vals) if vals else 0.0)
                return np.asarray(out, dtype=np.float64)

            inj_pos = [
                select_inject(det_pos[i], _win_scores(i, full_pos_w, idx_pos[i], bias_pos[i]),
                              bias_pos[i], "topk", seed, i, k=K_TOPK)
                for i in range(len(pos_items))
            ]
            inj_anti = [
                select_inject(det_anti[i], _win_scores(i, full_anti_w, idx_anti[i], bias_anti[i]),
                              bias_anti[i], "topk", seed, i, k=K_TOPK)
                for i in range(len(anti_items))
            ]
            _emit(v["name"], inj_pos, inj_anti,
                  {"rule": f"topk k={K_TOPK} cloze window ±{kw}"})
        else:
            raise ValueError(f"unknown variant kind {kind!r}")

    log(
        f"N={n_bias} seed={seed}: recall "
        + " ".join(f"{m}={blocks[m]['hotword_recall']}" for m in blocks)
        + f" | u_wer " + " ".join(f"{m}={blocks[m]['u_wer']}" for m in blocks)
    )
    return blocks


def _write_tidy(results: dict, path: Path) -> None:
    """Write the tidy (seed, n_bias, method, metric, value, source) CSV.

    Args:
        results: Nested results dict.
        path: Destination CSV.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["seed", "n_bias", "method", "metric", "value", "source"])
        w.writeheader()
        for seed_s, n_block in results.get("seeds", {}).items():
            for n_s, methods in n_block.items():
                for method, blk in methods.items():
                    src = blk.get("source", "")
                    for k, v in blk.items():
                        if k in TIDY_SKIP or isinstance(v, (dict, list)):
                            continue
                        w.writerow({"seed": seed_s, "n_bias": n_s, "method": method,
                                    "metric": k, "value": v, "source": src})


def stage_e2e(ctx: dict, baseline: dict, cal_summary: dict, seeds: list[int],
              n_sweep: list[int], variants_extra: dict | None = None) -> dict:
    """Run Track 1 across seeds/N and merge reused baseline blocks.

    Args:
        ctx: Shared context.
        baseline: Baseline dict (tau_utt, blocks).
        cal_summary: lmcal summary.
        seeds: Run seeds.
        n_sweep: Bias-list sizes.
        variants_extra: Optional ablation variants (labeled seed/N subset).

    Returns:
        Results dict (seeds -> n -> method -> block, with ``source`` tags).
    """
    results: dict = {
        "meta": {
            "protocol": "pivot fixed protocol (b_tokens>0 corrected refs)",
            "seeds": seeds, "n_sweep": n_sweep, "gate_fpr": GATE_FPR,
            "alpha_gate": ALPHA_GATE, "tau_utt": baseline["tau_utt"],
            "baseline_source": str(BASELINE_RESULTS),
            "baseline_methods_reused": list(BASELINE_METHODS),
            "context_methods": list(CTX_METHODS),
            "model": "whisper-large-v3 (frozen)",
            "lm": "distilbert-base-uncased (frozen, cloze scorer)",
        },
        "calibration": cal_summary,
        "seeds": {},
    }
    for seed in seeds:
        for n in n_sweep:
            base_block = baseline["blocks"].get(str(seed), {}).get(str(n))
            if base_block is None:
                log(f"WARNING: baseline missing seed={seed} N={n}")
                continue
            results["seeds"].setdefault(str(seed), {})[str(n)] = {
                m: {**base_block[m], "source": "pivot_s3_reuse"}
                for m in BASELINE_METHODS if m in base_block
            }
    for seed in seeds:
        for n in n_sweep:
            vs = None
            if (variants_extra and seed in variants_extra.get("seeds", [])
                    and n in variants_extra.get("n", [])):
                vs = variants_extra["variants"]
            blocks = run_e2e_block(seed, n, ctx, baseline, cal_summary, variants=vs)
            for blk in blocks.values():
                blk["source"] = "context_run"
            results["seeds"].setdefault(str(seed), {})[str(n)] = {
                **results["seeds"].get(str(seed), {}).get(str(n), {}),
                **blocks,
            }
            _save_json(CTX_DIR / "context_e2e_results.json", results)
            _write_tidy(results, CTX_DIR / "context_e2e_results_tidy.csv")
            log(f"saved seed={seed} N={n}")
    return results


# ---------------------------------------------------------------------------
# stage: nearmiss (Track 2)
# ---------------------------------------------------------------------------

def _spoken_reference(item: dict, seg_durations: dict) -> list[str]:
    """Corrected reference for an NM item (base text + SPOKEN word).

    Args:
        item: NM item meta (``word``=query, ``spoken_word``/``spoken``).
        seg_durations: seg_id -> duration map.

    Returns:
        Reference word tokens containing the spoken near-miss word.
    """
    pseudo = dict(item)
    pseudo["word"] = item.get("spoken_word") or item.get("spoken")
    return pp.build_spoken_reference(pseudo, seg_durations)


def evaluate_nm_block(
    method: str,
    items: list[dict],
    refs: list[list[str]],
    hyps: list[list[str]],
    bias_lists: list[list[str]],
    injected: list[list[str]] | None,
    condition: str,
) -> dict:
    """Metrics for one NM method/condition (spoken recall, leakage, WERs).

    Args:
        method: Method label.
        items: NM item metas (``word``=query w, ``spoken_word``=w').
        refs: Corrected references (base + spoken word).
        hyps: Hypothesis word lists.
        bias_lists: Per-item bias lists.
        injected: Per-item injected word lists (None for no-bias methods).
        condition: Condition label (``A1`` / ``A2`` / ``B``).

    Returns:
        Metrics dict with per-item arrays (for downstream CIs).
    """
    spoken_recall, leak_query, b_wers, u_wers, wers = [], [], [], [], []
    for ref, hyp, it, bl in zip(refs, hyps, items, bias_lists):
        spoken = (it.get("spoken_word") or it.get("spoken") or "").lower()
        query = (it.get("word") or "").lower()
        hyp_cf = [str(t).lower() for t in hyp]
        ref_cf = [str(t).lower() for t in ref]
        spoken_recall.append(1.0 if spoken and spoken in hyp_cf else 0.0)
        leak_query.append(1.0 if query and query not in ref_cf and query in hyp_cf else 0.0)
        bias_set = {str(w).lower() for w in bl} | ({spoken} if spoken else set())
        b_wers.append(b_wer(ref, hyp, bias_set))
        u_wers.append(u_wer(ref, hyp, bias_set))
        wers.append(wer(ref, hyp))
    out = {
        "method": method,
        "condition": condition,
        "spoken_recall": _mean(spoken_recall),
        "leak_query": _mean(leak_query),
        "b_wer": _mean(b_wers),
        "u_wer": _mean(u_wers),
        "overall_wer": _mean(wers),
        "n_items": len(items),
        "per_item": {
            "spoken_recall": spoken_recall, "leak_query": leak_query,
            "b_wer": b_wers, "u_wer": u_wers,
        },
    }
    if injected is not None:
        disamb, no_leak, n_inj = [], [], []
        for it, inj in zip(items, injected):
            spoken = (it.get("spoken_word") or it.get("spoken") or "").lower()
            query = (it.get("word") or "").lower()
            inj_cf = {str(w).lower() for w in inj}
            n_inj.append(len(inj))
            if condition == "A2":
                disamb.append(1.0 if (spoken in inj_cf and query not in inj_cf) else 0.0)
            else:
                disamb.append(1.0 if query not in inj_cf else 0.0)
            no_leak.append(1.0 if query not in inj_cf else 0.0)
        out["inject_disambig_accuracy"] = _mean(disamb)
        out["inject_no_leak"] = _mean(no_leak)
        out["inject_mean_count"] = _mean(n_inj)
    return out


def build_nm_bias_lists(
    items: list[dict],
    vocab: dict,
    n_bias: int,
    seed: int,
    condition: str,
) -> list[list[str]]:
    """Per-item NM bias lists for condition A1 (query only) or A2 (both).

    Distractors exclude base-text words, the query w and the spoken w'
    (leakage/recall measurements stay clean).

    Args:
        items: NM item metas.
        vocab: Vocab dict.
        n_bias: Target list size.
        seed: Sampling seed.
        condition: ``A1`` (w + distractors) or ``A2`` (w, w' + distractors).

    Returns:
        Per-item bias word lists.
    """
    import re

    pool = vocab["core"] + vocab["distractors"]
    out = []
    for i, it in enumerate(items):
        text_toks = set(re.findall(r"[a-z0-9]+", str(it.get("text", "")).lower()))
        w = it["word"].lower()
        wp = (it.get("spoken_word") or "").lower()
        forbidden = text_toks | {w, wp}
        candidates = [x for x in pool if x.lower() not in forbidden]
        rng = np.random.default_rng(seed + 1000 * i)
        head = [w] + ([wp] if condition == "A2" and wp and wp not in text_toks else [])
        extra = distractor_sampling(
            candidates, max(0, n_bias - len(head)), exclude=set(head),
            seed=int(rng.integers(1 << 30)),
        )
        out.append(head + extra)
    return out


def stage_nearmiss(ctx: dict, baseline: dict, cal_summary: dict, seeds: list[int],
                   n_bias: int = 100, limit: int | None = None) -> dict:
    """Run NM-A (w'-inserted audio) and NM-B (informative sentences).

    Args:
        ctx: Shared context.
        baseline: Baseline dict (tau_utt).
        cal_summary: lmcal summary (theta/stats).
        seeds: Run seeds (NM-A bias-list sampling; audio is seed-free).
        n_bias: NM-A bias-list size.
        limit: Optional item cap (smoke runs).

    Returns:
        Near-miss results dict.
    """
    results: dict = {
        "meta": {"n_bias": n_bias, "seeds": seeds, "gate_fpr": GATE_FPR,
                 "alpha_gate": ALPHA_GATE, "tau_utt": baseline["tau_utt"]},
        "A1": {}, "A2": {}, "B": {},
    }
    vocab = ctx["vocab"]
    asr = ctx["asr"]
    seg_durations = ctx["seg_durations"]
    stats = {
        "cloze": tuple(cal_summary["fusion_stats"]["cloze"]),
        "psim": tuple(cal_summary["fusion_stats"]["psim"]),
    }
    theta = cal_summary["theta"][str(THETA_FPR_TARGET)]["theta_fused"]
    tau_utt = baseline["tau_utt"]
    no_cache = ctx.get("no_cache", False)

    # ---------------- NM-A ----------------
    nm_waves, nm_items = scoring.load_set(NM_A_NAME)
    if limit:
        nm_waves, nm_items = nm_waves[:limit], nm_items[:limit]
    nm_refs = [_spoken_reference(it, seg_durations) for it in nm_items]
    nm_hyps = get_hyps(asr, nm_waves, None, f"hyps_{NM_A_NAME}_n{len(nm_items)}")
    log(f"NM-A: {len(nm_items)} items")

    # union over the ACTUAL per-item bias lists (build_nm_bias_lists uses
    # seed + 1000*i per item -- single-item calls would mismatch)
    union: list[list[str]] = []
    for it in nm_items:
        seen = [it["word"]]
        wp = it.get("spoken_word")
        if wp and wp not in seen:
            seen.append(wp)
        union.append(seen)
    for seed in seeds:
        for cond in ("A1", "A2"):
            full_lists = build_nm_bias_lists(nm_items, vocab, n_bias, seed, cond)
            for i, bl in enumerate(full_lists):
                for w in bl:
                    if w not in union[i]:
                        union[i].append(w)
    nm_scores = compute_set_scores(
        ctx["cloze"], nm_hyps, union, ctx["g2p"], f"ctx_{NM_A_NAME}_union_n{len(nm_items)}.json",
        no_cache=no_cache,
    )
    nm_map = fix_nm_map(vocab, union)
    # twin map for the counterfactual comparison: raw near-miss (no in-list
    # fix-up -- twin(w) must stay the phonological near-miss even when it is
    # itself a list member, i.e. the A2 w-vs-w' case).
    nm_map_twin = make_nm_map(vocab, union)
    disc_path = _ctx_cache_path(f"nm_a_disc_union_n{len(nm_items)}.json")
    if disc_path.exists() and not no_cache:
        disc_all = [np.asarray(x) for x in _load_json(disc_path)]
    else:
        log("NM-A: sliding disc-head scoring on union candidates...")
        disc_all, _ = score_words_sliding(
            ctx["model"], nm_waves, union, nm_map, ctx["frontend"],
            ctx["phoneme_vocab"], ctx["char_vocab"], ctx["g2p"], seed_base=9100,
        )
        _save_json(disc_path, [x.tolist() for x in disc_all])
    tau_lo, tau_hi = baseline["tau_lo_raw"], baseline["tau_hi_raw"]
    results.setdefault("pairwise", {})

    def _pairwise_nm(i: int, jmap: dict, spoken: str, query: str) -> dict:
        """Spoken-vs-query linguistic comparison outcome (w' vs w).

        Args:
            i: Item index.
            jmap: Union word -> index map.
            spoken: Spoken near-miss word (w').
            query: Unspoken query hotword (w).

        Returns:
            Dict scorer -> winner accuracy contribution (1.0 = comparison
            picks the spoken word; seeded coin on ties).
        """
        row = nm_scores[i]
        j_sp, j_q = jmap.get(spoken.lower()), jmap.get(query.lower())
        out = {}
        if j_sp is None or j_q is None:
            return {"cloze": 0.0, "psim": 0.0, "fused": 0.0}
        c_sp, c_q = row["cloze"][j_sp], row["cloze"][j_q]
        p_sp, p_q = row["psim"][j_sp], row["psim"][j_q]
        f_sp = float(fused_from_item(np.asarray([c_sp]), np.asarray([p_sp]), stats, FUSION_WEIGHTS)[0])
        f_q = float(fused_from_item(np.asarray([c_q]), np.asarray([p_q]), stats, FUSION_WEIGHTS)[0])
        coin = np.random.default_rng(seeded_item_seed(i, 7)).uniform()
        for comp, (a, b) in (("cloze", (c_sp, c_q)), ("psim", (p_sp, p_q)),
                             ("fused", (f_sp, f_q))):
            if a > b:
                out[comp] = 1.0
            elif b > a:
                out[comp] = 0.0
            else:
                out[comp] = 1.0 if coin < 0.5 else 0.0
        return out

    for cond in ("A1", "A2"):
        results[cond] = {}
        for seed in seeds:
            bl = build_nm_bias_lists(nm_items, vocab, n_bias, seed, cond)
            idx_map = [{w: j for j, w in enumerate(words)} for words in union]
            det = utt_detect(disc_all, tau_utt)
            hyps0 = get_hyps(asr, nm_waves, None, f"hyps_{NM_A_NAME}_b0_n{len(nm_items)}")
            results[cond][str(seed)] = {}
            results[cond][str(seed)]["b0_no_bias"] = evaluate_nm_block(
                "b0_no_bias", nm_items, nm_refs, hyps0, bl, None, cond)
            hyps1 = get_hyps(asr, nm_waves, None,
                             f"hyps_nm_b1_{cond}_s{seed}_n{len(nm_items)}_a{ALPHA_GATE}",
                             bias_lists=bl, alpha=ALPHA_GATE, no_cache=no_cache)
            results[cond][str(seed)]["b1_inject_all"] = evaluate_nm_block(
                "b1_inject_all", nm_items, nm_refs, hyps1, bl,
                [list(x) for x in bl], cond)
            inj_g = [list(x) if d else [] for x, d in zip(bl, det)]
            hyps_g = get_hyps(asr, nm_waves, None,
                              f"hyps_nm_gate_{cond}_s{seed}_n{len(nm_items)}_a{ALPHA_GATE}",
                              bias_lists=inj_g, alpha=ALPHA_GATE, no_cache=no_cache)
            blk_g = evaluate_nm_block("nm_gate_injectall", nm_items, nm_refs,
                                      hyps_g, bl, inj_g, cond)
            blk_g["utt_detect_rate"] = _mean([1.0 if d else 0.0 for d in det])
            results[cond][str(seed)]["nm_gate_injectall"] = blk_g
            for name, comp, rule in (
                ("nm_fused_topk", "fused", "topk"),
                ("nm_psim_topk", "psim", "topk"),
                ("nm_fused_thresh", "fused", "thresh"),
            ):
                inj = []
                for i, (x, d) in enumerate(zip(bl, det)):
                    row = nm_scores[i]
                    jmap = idx_map[i]
                    c = np.asarray([row["cloze"][jmap[w]] for w in x])
                    p = np.asarray([row["psim"][jmap[w]] for w in x])
                    sc = c if comp == "cloze" else (
                        p if comp == "psim" else fused_from_item(c, p, stats, FUSION_WEIGHTS))
                    inj.append(select_inject(d, sc, x, rule, seed, i,
                                             k=K_TOPK, theta=theta))
                hyps_c = get_hyps(asr, nm_waves, None,
                                  f"hyps_nm_{name}_{cond}_s{seed}_n{len(nm_items)}_a{ALPHA_GATE}",
                                  bias_lists=inj, alpha=ALPHA_GATE, no_cache=no_cache)
                blk = evaluate_nm_block(name, nm_items, nm_refs, hyps_c, bl, inj, cond)
                blk["utt_detect_rate"] = _mean([1.0 if d else 0.0 for d in det])
                results[cond][str(seed)][name] = blk

            # ---- pairwise counterfactual comparison metric (w' vs w) --------
            # Direct test of Mode B's structure in the linguistic domain:
            # does the context comparison pick the SPOKEN near-miss over the
            # unspoken query? (score-only; no decoding)
            pw: dict[str, list[float]] = {"cloze": [], "psim": [], "fused": []}
            for i, it in enumerate(nm_items):
                out = _pairwise_nm(i, idx_map[i],
                                   it.get("spoken_word") or "", it["word"])
                for k2, v in out.items():
                    pw[k2].append(v)
            results.setdefault("pairwise", {}).setdefault(cond, {})[str(seed)] = {
                k2: _mean(v) for k2, v in pw.items()}

            # ---- comparison-based injection methods (b11/b12/b13 analogues) --
            twin_rows = compute_twin_scores(
                ctx, nm_hyps, bl, nm_map_twin, ctx["g2p"],
                f"ctx_twin_nm_{cond}_s{seed}_n{len(nm_items)}.json", no_cache)
            for name, crule in (
                ("nm_b11_compare", "compare"),
                ("nm_b12_cmpnm", "cmpnm"),
                ("nm_b13_both", "both"),
            ):
                inj = []
                for i, (x, d) in enumerate(zip(bl, det)):
                    row = nm_scores[i]
                    jmap = idx_map[i]
                    c = np.asarray([row["cloze"][jmap[w]] for w in x])
                    p = np.asarray([row["psim"][jmap[w]] for w in x])
                    f = fused_from_item(c, p, stats, FUSION_WEIGHTS)
                    tf = fused_from_item(np.asarray(twin_rows[i]["cloze"]),
                                         np.asarray(twin_rows[i]["psim"]),
                                         stats, FUSION_WEIGHTS)
                    disc_i = np.asarray([disc_all[i][jmap[w]] for w in x])
                    inj.append(compare_inject(d, x, disc_i, f, tf, crule, seed, i,
                                              tau_lo, tau_hi, theta))
                hyps_c = get_hyps(asr, nm_waves, None,
                                  f"hyps_nm_{name}_{cond}_s{seed}_n{len(nm_items)}_a{ALPHA_GATE}",
                                  bias_lists=inj, alpha=ALPHA_GATE, no_cache=no_cache)
                blk = evaluate_nm_block(name, nm_items, nm_refs, hyps_c, bl, inj, cond)
                blk["utt_detect_rate"] = _mean([1.0 if d else 0.0 for d in det])
                results[cond][str(seed)][name] = blk
            log(f"NM-{cond} seed={seed}: " + " ".join(
                f"{m}: rec={results[cond][str(seed)][m]['spoken_recall']} "
                f"leak={results[cond][str(seed)][m]['leak_query']}"
                for m in results[cond][str(seed)]))
        _save_json(CTX_DIR / "nearmiss_results.json", results)
        _write_nm_tidy(results, CTX_DIR / "nearmiss_results_tidy.csv")

    # ---------------- NM-B ----------------
    nm_b_waves, nm_b_items = scoring.load_set(NM_B_NAME)
    if limit:
        nm_b_waves, nm_b_items = nm_b_waves[:limit], nm_b_items[:limit]
    nm_b_hyps = get_hyps(asr, nm_b_waves, None, f"hyps_{NM_B_NAME}_n{len(nm_b_items)}")
    rng = np.random.default_rng(4242)
    rank_items: list[dict] = []
    for it in nm_b_items:
        text_toks = set(pp.tokenize_words(it["sentence"]))
        pool = [w for w in vocab["distractors"] if w.lower() not in text_toks]
        distr = distractor_sampling(pool, 20, exclude={it["spoken"], it["alt"]},
                                    seed=int(rng.integers(1 << 30)))
        rank_items.append({"item": it, "cands": [it["spoken"], it["alt"]] + distr})
    nm_b_scores = compute_set_scores(
        ctx["cloze"], nm_b_hyps, [r["cands"] for r in rank_items], ctx["g2p"],
        f"ctx_{NM_B_NAME}_union_n{len(nm_b_items)}.json", no_cache=no_cache,
    )
    rank_acc: dict[str, list[float]] = {
        k: [] for k in ("cloze", "psim", "lex", "random", "fused",
                        "cloze_pairwise", "psim_pairwise", "fused_pairwise")}
    tie_rng = np.random.default_rng(20261222)
    for r, row in zip(rank_items, nm_b_scores):
        it = r["item"]
        spoken, alt = it["spoken"], it["alt"]
        cands = r["cands"]
        arrs = {
            "cloze": np.asarray(row["cloze"]),
            "psim": np.asarray(row["psim"]),
            "lex": np.asarray(row["lex"]),
            "random": np.random.default_rng(det_seed(spoken, alt)).uniform(size=len(cands)),
        }
        arrs["fused"] = fused_from_item(arrs["cloze"], arrs["psim"], stats, FUSION_WEIGHTS)
        for comp, arr in arrs.items():
            # seeded tie-breaking: list order must NOT decide (spoken is first)
            keys = -arr + tie_rng.uniform(0.0, 1e-9, size=len(cands))
            order = np.argsort(keys, kind="stable")
            rank_acc[comp].append(1.0 if cands[order[0]].lower() == spoken.lower() else 0.0)
        i_sp, i_alt = cands.index(spoken), cands.index(alt)
        for comp in ("cloze", "psim", "fused"):
            rank_acc[f"{comp}_pairwise"].append(
                1.0 if arrs[comp][i_sp] > arrs[comp][i_alt] else 0.0)
    results["B"] = {
        "n_items": len(nm_b_items),
        "ranking_accuracy": {k: _mean(v) for k, v in rank_acc.items()},
        "note": ("spoken-member-first accuracy; pairwise = spoken vs alt "
                 "head-to-head; random = negative control; NM-B is a "
                 "controlled synthetic probe (templates + clean TTS)"),
    }
    # E2E injection demo: bias list [alt, spoken] + 20 distractors; inject the
    # pair member each scorer family prefers; measure spoken-output rate.
    # (distractors REUSE the ranking draw so score lookups stay aligned)
    inj_methods: dict[str, list[list[str]]] = {
        "cloze_top1": [], "psim_top1": [], "fused_top1": [], "both": []}
    idx_b: list[dict[str, int]] = []
    for it, r, row in zip(nm_b_items, rank_items, nm_b_scores):
        distr = r["cands"][2:]
        bl = [it["alt"], it["spoken"]] + distr  # alt FIRST: spoken must win selection
        idx_b.append({w: j for j, w in enumerate(r["cands"])})
        c = np.asarray([row["cloze"][idx_b[-1][w]] for w in bl])
        p = np.asarray([row["psim"][idx_b[-1][w]] for w in bl])
        f = fused_from_item(c, p, stats, FUSION_WEIGHTS)
        i_sp, i_alt = bl.index(it["spoken"]), bl.index(it["alt"])

        def _pick(a: np.ndarray, i1: int, i2: int) -> int:
            """Winner of a head-to-head with seeded random tie-breaking."""
            if a[i1] > a[i2]:
                return i1
            if a[i2] > a[i1]:
                return i2
            return i1 if tie_rng.uniform() < 0.5 else i2

        inj_methods["cloze_top1"].append([bl[_pick(c, i_sp, i_alt)]])
        inj_methods["psim_top1"].append([bl[_pick(p, i_sp, i_alt)]])
        inj_methods["fused_top1"].append([bl[_pick(f, i_sp, i_alt)]])
        inj_methods["both"].append([it["alt"], it["spoken"]])
    spoken_out: dict[str, list[float]] = {m: [] for m in inj_methods}
    for m, injs in inj_methods.items():
        hyps_b = get_hyps(asr, nm_b_waves, None, f"hyps_nm_nmb_{m}_n{len(nm_b_items)}_a{ALPHA_GATE}",
                          bias_lists=injs, alpha=ALPHA_GATE, no_cache=no_cache)
        for it, hyp in zip(nm_b_items, hyps_b):
            spoken_out[m].append(
                1.0 if it["spoken"].lower() in [str(t).lower() for t in hyp] else 0.0)
    results["B"]["injection_demo"] = {
        m: {"spoken_output_rate": _mean(v)} for m, v in spoken_out.items()}
    _save_json(CTX_DIR / "nearmiss_results.json", results)
    _write_nm_tidy(results, CTX_DIR / "nearmiss_results_tidy.csv")
    log(f"NM-B: ranking cloze={results['B']['ranking_accuracy']['cloze']} "
        f"psim={results['B']['ranking_accuracy']['psim']} "
        f"pairwise cloze={results['B']['ranking_accuracy']['cloze_pairwise']} "
        f"psim={results['B']['ranking_accuracy']['psim_pairwise']}")
    return results


def _write_nm_tidy(results: dict, path: Path) -> None:
    """Write the near-miss tidy CSV (condition, seed, method, metric, value).

    Args:
        results: Near-miss results dict.
        path: Destination CSV.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "seed", "method", "metric", "value"])
        for cond in ("A1", "A2"):
            for seed_s, methods in results.get(cond, {}).items():
                for method, blk in methods.items():
                    for k, v in blk.items():
                        if k in TIDY_SKIP or isinstance(v, (dict, list)):
                            continue
                        w.writerow([cond, seed_s, method, k, v])
        b = results.get("B", {})
        for k, v in b.get("ranking_accuracy", {}).items():
            w.writerow(["B", "0", "ranking", k, v])
        for m, d in b.get("injection_demo", {}).items():
            w.writerow(["B", "0", m, "spoken_output_rate", d["spoken_output_rate"]])


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    """Run the requested context-experiment stages.

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all",
                        choices=["lmcal", "e2e", "nearmiss", "all"])
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS_DEFAULT))
    parser.add_argument("--n-sweep", default=",".join(str(n) for n in N_SWEEP_DEFAULT))
    parser.add_argument("--limit-pos", type=int, default=None)
    parser.add_argument("--limit-anti", type=int, default=None)
    parser.add_argument("--limit-nm", type=int, default=None)
    parser.add_argument("--nm-bias", type=int, default=100)
    parser.add_argument("--tag", default="")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    device, gpu_name = common.get_device()
    CTX_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s]
    n_sweep = [int(s) for s in args.n_sweep.split(",") if s]
    if args.quick:
        args.limit_pos = args.limit_pos or 40
        args.limit_anti = args.limit_anti or 30
        args.limit_nm = args.limit_nm or 30
        n_sweep = [5]
        seeds = seeds[:1]
    tag_suffix = f"__{args.tag}" if args.tag else ""

    log(f"device: {gpu_name}")
    vocab = _load_json(DATA_DIR / "vocab" / "vocab.json")
    cmu = load_cmudict(ensure_cmudict(DATA_DIR / "cmu"))
    g2p = make_en_g2p(cmu)
    from prever_bias.models.text_tower import build_vocab

    words = sorted(
        set(vocab["core"]) | set(vocab["distractors"])
        | {w for ws in vocab.get("nm_variants", {}).values() for w in ws}
    )
    phoneme_vocab, char_vocab = build_vocab(words, g2p_fn=g2p)

    pos_waves, pos_items = scoring.load_set("e2e_pos")
    anti_waves, anti_items = scoring.load_set("e2e_anti")
    if args.limit_pos:
        pos_waves, pos_items = pos_waves[: args.limit_pos], pos_items[: args.limit_pos]
    if args.limit_anti:
        anti_waves, anti_items = anti_waves[: args.limit_anti], anti_items[: args.limit_anti]
    log(f"e2e sets: pos={len(pos_items)} anti={len(anti_items)}")

    seg_durations = pp.load_seg_durations(common.DATA_DIR, "test")
    pos_refs = [
        pp.build_spoken_reference(it, seg_durations, audio_dur_s=float(len(w)) / 16000.0)
        for it, w in zip(pos_items, pos_waves)
    ]
    anti_refs = [pp.tokenize_words(it["text"]) for it in anti_items]

    from run_pivot_e2e import CAL_N_ABSENT, CAL_N_PRESENT, build_pivot_calibration_set
    from prever_bias.training.train_verifier import VerifierConfig, load_checkpoint

    ckpt_dir = OUT_DIR / "verifier_p1_improved"
    vcfg = VerifierConfig.from_dict(_load_json(ckpt_dir / "history.json")["config"])
    vcfg.n_phonemes = len(phoneme_vocab)
    vcfg.n_chars = len(char_vocab)
    model = load_checkpoint(ckpt_dir / "checkpoint.pt", vcfg, device=device)
    model.eval()
    frontend = scoring.make_frontend()
    asr = WhisperASR(common.REPO_ROOT / "models" / "whisper-large-v3", device=device)
    log("whisper-large-v3 loaded (frozen)")

    cloze = ClozeContextScorer(device=device)
    log("DistilBERT cloze scorer loaded")

    cal_waves, cal_items = build_pivot_calibration_set(
        vocab, pos_items, anti_items,
        n_present=(100 if args.quick else CAL_N_PRESENT),
        n_absent=(100 if args.quick else CAL_N_ABSENT),
        name="pivot_cal_quick" if args.quick else "pivot_cal",
    )
    cal_hyps = get_hyps(asr, cal_waves, f"hyps_pivot_cal_n{len(cal_items)}",
                        f"ctx_hyps_pivot_cal_n{len(cal_items)}")

    baseline = load_baseline("s3")
    log(f"baseline: tau_utt={baseline['tau_utt']:.6f} alpha_gate={baseline['alpha_gate']}")

    ctx = {
        "vocab": vocab, "asr": asr, "model": model, "frontend": frontend,
        "g2p": g2p, "phoneme_vocab": phoneme_vocab, "char_vocab": char_vocab,
        "pos_waves": pos_waves, "pos_items": pos_items,
        "anti_waves": anti_waves, "anti_items": anti_items,
        "pos_refs": pos_refs, "anti_refs": anti_refs,
        "seg_durations": seg_durations, "seeds": seeds,
        "hyps_pos_b0": get_hyps(asr, pos_waves, f"hyps_b0_pos_n{len(pos_items)}__s3",
                                f"ctx_hyps_b0_pos_n{len(pos_items)}"),
        "hyps_anti_b0": get_hyps(asr, anti_waves, f"hyps_b0_anti_n{len(anti_items)}__s3",
                                 f"ctx_hyps_anti_b0_n{len(anti_items)}"),
        "cal_items": cal_items, "cal_hyps": cal_hyps, "cloze": cloze,
        "no_cache": args.no_cache, "tag": tag_suffix,
        "baseline_blocks": baseline["blocks"],
    }

    cal_summary = None
    if args.stage in ("lmcal", "e2e", "nearmiss", "all"):
        cal_summary = stage_lmcal(ctx, no_cache=args.no_cache)
        if args.stage in ("lmcal", "all"):
            # only the lmcal/all entry point writes the summary file -- the
            # e2e and nearmiss stages may run as parallel processes on the
            # same GPU and must not race on this write
            _save_json(CTX_DIR / f"context_cal_summary{tag_suffix}.json", cal_summary)

    if args.stage in ("e2e", "all"):
        variants_extra = None
        if not args.quick:
            variants_extra = {
                "seeds": [seeds[0]], "n": [100],
                "variants": [
                    {"name": "b6_ctx_topk5", "kind": "k", "k": 5},
                    {"name": "b6_ctx_topk20", "kind": "k", "k": 20},
                    {"name": "b6_ctx_w_psim70", "kind": "weights",
                     "weights": {"cloze": 0.3, "psim": 0.7}},
                    {"name": "b6_ctx_w_lm70", "kind": "weights",
                     "weights": {"cloze": 0.7, "psim": 0.3}},
                    {"name": "b9_lmtopk_w2", "kind": "kwindow", "kwindow": 2},
                    {"name": "b9_lmtopk_w5", "kind": "kwindow", "kwindow": 5},
                ],
            }
        stage_e2e(ctx, baseline, cal_summary, seeds, n_sweep, variants_extra)

    if args.stage in ("nearmiss", "all"):
        if not (DATA_DIR / "inserted" / f"{NM_A_NAME}.npz").exists():
            stage_nm_a(n_items=240)
        if not (DATA_DIR / "inserted" / f"{NM_B_NAME}.npz").exists():
            stage_nm_b()
        stage_nearmiss(ctx, baseline, cal_summary, seeds,
                       n_bias=args.nm_bias, limit=args.limit_nm)

    log(f"context experiment done -> {CTX_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())