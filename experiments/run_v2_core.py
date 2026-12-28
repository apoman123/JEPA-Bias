"""V2.0 core experiment: JEPA-calibrated verification gate vs heuristic gates.

Implements docs/V2_PRECISION_PLAN.md Phases 0-3 on ONE shared skeleton
(same bias lists / same frozen Whisper / same logits-fusion injection /
same seeds / same anti-context; ONLY the gate varies -- proposal §6.6.5):

    bias list B_i (true word + N-1 seeded distractors)
      -> candidate scoring (CAR coverage sliding-window max; Mode-A disc head)
      -> gate decides the injected subset
      -> plug-in logits fusion into frozen Whisper-large-v3 (alpha_gate)
      -> transcription -> precision/false-accept evaluation

Arms (the P3.2 comparison):
    no_gate        frozen Whisper, no biasing (base)
    always_boost   every candidate injected (over-biasing negative control)
    car_word_gate  CAR-style heuristic gate (AFG-Bias-inspired; hand-crafted
                   mel-coverage proxy, NOT the faithful AFG-Bias reproduction
                   -- that is WS-A, pending) at target FPR
                   (pivot s3 convention -> hyps cache reuse)
    car_utt_gate   CAR-style heuristic gate (AFG-Bias-inspired), utterance-level
                   max threshold at target FPR
    jepa_word_gate Mode-A disc head -> isotonic calibration -> P(present)
                   (CalibratedGate target-FPR decision, repo asset)
    jepa_utt_gate  utt-max disc statistic -> isotonic P(insertion); raw-space
                   threshold at target FPR (exact calibration-split FPR
                   control -- pivot plateau lesson), probability reported

Decision discipline: utterance-level gates threshold the RAW statistic at the
per-N calibration split (isotonic is a step function; probability-space
decisions undermine the calibrated empirical false-accept control via
plateaus -- pivot smoke lesson). The word-level JEPA arm routes decisions
through the fitted CalibratedGate (probability semantics; the claim is
calibrated empirical false-accept control, NOT a distribution-free
probabilistic guarantee -- LTT/CRC threshold selection is future work,
plan C3.4).

Word-list isolation (hard clause): calibration uses GATE-block words
(pivot_cal set); e2e uses e2e-block words; the disc head was trained on
TRAIN-block words (pairwise disjoint -- verified in --stage verify).

The utterance-level max statistic shifts with the candidate count N (max over
N+1 samples), so per-N recalibration on calibration items carrying N
candidates is the deployment protocol; the 21-candidate hybrid split calibrates
the word-level gates (word-level scores are candidate-count invariant).

Usage (server, GPU1 only):
    CUDA_VISIBLE_DEVICES=1 bash experiments/v2_launch.sh
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import pivot_protocol as pp
import run_pivot_e2e as rpe
import scoring
from common import DATA_DIR, OUT_DIR, log
from g2p_cmudict import ensure_cmudict, load_cmudict, make_en_g2p

from jepa_bias.eval.recalibration import rank_threshold, strict_feasibility
from jepa_bias.eval.verifier_eval import fpr_at_tpr, roc_auc
from jepa_bias.models.calibrator import CalibratedGate, GateConfig, IsotonicCalibrator
from jepa_bias.training.train_verifier import VerifierConfig, load_checkpoint
from run_e2e import build_bias_lists, make_nm_map
from whisper_asr import WhisperASR, tokenize_words

V2_DIR = OUT_DIR / "v2_core"
PIVOT_CACHE = OUT_DIR / "pivot_e2e" / "cache"
PIVOT_RESULTS = OUT_DIR / "pivot_e2e"

ARMS = (
    "no_gate",
    "always_boost",
    "car_word_gate",
    "car_utt_gate",
    "jepa_word_gate",
    "jepa_utt_gate",
)

# Display names for report tables / paper text (baseline audit §5 P0 relabel,
# WS-C C1). INTERNAL ARM KEYS above are FROZEN -- result artifacts, JSON and
# configs key on them; only DISPLAY labels change.
ARM_DISPLAY_NAMES = {
    "no_gate": "no_gate (control)",
    "always_boost": "always_boost (control)",
    "car_word_gate": "CAR-style heuristic gate (AFG-Bias-inspired), word-level",
    "car_utt_gate": "CAR-style heuristic gate (AFG-Bias-inspired), utterance-level",
    "jepa_word_gate": "JEPA-calibrated gate (ours), word-level",
    "jepa_utt_gate": "JEPA-calibrated gate (ours), utterance-level",
    # WS2 unified-harness baseline arms (experiments/ws2_arms.py):
    "lm_shallow_fusion": "LM-weighted static hotword boosting (ungated)",
    "ctc_ws_gate": "off-the-shelf CTC spotter-score gate (CTC-WS-inspired)",
    # DVPA baseline arm (Lin et al., Proc. Interspeech 2025; §2.3
    # confidence-activated decoding on CTC-spotter evidence -- adaptation,
    # NOT the trained bias-module system; docs/DVPA_ARM_NOTES.md):
    "dvpa_conf_gate": ("confidence-activated phrase gate (DVPA, Lin et al. "
                       "IS 2025), CTC-spotter adaptation"),
    # TCPGen tree-constrained biasing baseline (Sun et al., arXiv:2306.01942;
    # official BriansIDP/WhisperBiasing code -- faithful port on frozen
    # Whisper, EN track only; deviations D1-D10 documented in
    # experiments/tcpogen_arms.py docstring):
    "tcpogen_en": ("TCPGen tree-constrained biasing (Sun et al. 2023), "
                   "faithful port"),
}
GATED_ARMS = ("car_word_gate", "car_utt_gate", "jepa_word_gate", "jepa_utt_gate")

SEEDS_DEFAULT = (20261221, 20261222, 20261223)
N_SWEEP_DEFAULT = (0, 100, 500, 1000)
# Subset (pos, anti) item counts for the large-N points -- bounds the disc-head
# scoring cost (O(N) candidates per utterance) while keeping >=100 anti items
# for false-accept measurement; N in {0, 100} use the full sets (s3 protocol).
# N=2000 is the WS2 S2.5 sweep point (needs the rare_extra pool extension --
# see ws2_arms.extend_pool, applied automatically when n_bias exceeds the
# base core+distractors pool).
SUBSETS = {500: (250, 200), 1000: (150, 100), 2000: (100, 100)}
# Calibration items per class (present/absent) for the per-N utt-level sets.
CAL_N_ITEMS = {100: (400, 400), 500: (200, 200), 1000: (150, 150), 2000: (100, 100)}
# Utterance-level calibration candidate counts that exist on disk.
UTT_CAL_NS = (0, 100, 500, 1000, 2000)
ALPHA_GATE_DEFAULT = 4.0  # pivot s3 grid selection; re-verified in --stage verify
DEPLOY_FPR = 0.01  # single deployment operating point for the e2e decode passes
HYBRID_SEED = 777  # tune_hybrid distractor-sampling seed (calibration candidates)
HYBRID_N_CAND = 21  # pivot hybrid calibration: query + 20 distractors
# Pivot cache filenames count DISTRACTORS only (run_pivot_e2e.py naming
# ``hybrid_cand_v1_n{n_distract}_s{seed}_cal{n}.json``); the total candidate
# count is HYBRID_N_CAND = n_distract + 1.
HYBRID_N_DISTRACT = HYBRID_N_CAND - 1
BOOT_N = 10000
K_GRID = (5, 10, 20, 50)  # CAR top-K retrieval-recall diagnostic grid

KEY_METRICS = (
    "hotword_recall", "hotword_f1", "occurrence_ker", "b_wer", "u_wer",
    "pos_background_wer",
    "anti_false_accept", "anti_background_wer", "overall_wer",
    "gate_tpr_true", "gate_fpr_cand_pos", "gate_fpr_cand_anti", "gate_any_fa_anti",
)
CONTRASTS = (
    ("jepa_utt_gate", "car_word_gate"),
    ("jepa_utt_gate", "car_utt_gate"),
    ("jepa_word_gate", "car_word_gate"),
    ("jepa_utt_gate", "no_gate"),
)


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def _cache_path(name: str) -> Path:
    """Return the v2 cache file path for a name (under V2_DIR/cache).

    Args:
        name: Cache file stem.

    Returns:
        Path V2_DIR/cache/<name> (parents created).
    """
    (V2_DIR / "cache").mkdir(parents=True, exist_ok=True)
    return V2_DIR / "cache" / name


def save_json(path: Path, obj: object) -> None:
    """Write JSON atomically (tmp file + rename), creating parents.

    Atomicity matters: parallel per-seed workers share the cache directory.

    Args:
        path: Destination file.
        obj: JSON-serializable object.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def load_json(path: Path) -> object:
    """Read a JSON file.

    Args:
        path: Source file.

    Returns:
        Parsed object.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# shared context
# ---------------------------------------------------------------------------

def build_ctx(args: argparse.Namespace, need_model: bool = True,
              need_asr: bool = True) -> dict:
    """Load every shared asset for the v2 stages (models, data, references).

    Args:
        args: Parsed CLI args (checkpoint_dir, limit_pos, limit_anti).
        need_model: Load the verifier (disc-head) model.
        need_asr: Load frozen Whisper.

    Returns:
        Context dict shared by the stage functions.

    Raises:
        RuntimeError: When a required checkpoint file is missing.
    """
    import car_baseline

    device, gpu_name = common.get_device()
    V2_DIR.mkdir(parents=True, exist_ok=True)
    log(f"device: {gpu_name}")
    vocab = common.read_json(DATA_DIR / "vocab" / "vocab.json")
    cmu = load_cmudict(ensure_cmudict(DATA_DIR / "cmu"))
    g2p = make_en_g2p(cmu)
    from jepa_bias.models.text_tower import build_vocab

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

    seg_durations = pp.load_seg_durations(DATA_DIR, "test")
    pos_refs = [
        pp.build_spoken_reference(it, seg_durations, audio_dur_s=float(len(w)) / 16000.0)
        for it, w in zip(pos_items, pos_waves)
    ]
    anti_refs = [tokenize_words(it["text"]) for it in anti_items]

    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else OUT_DIR / "verifier_p1_improved"
    model = None
    if need_model:
        if not (ckpt_dir / "checkpoint.pt").exists():
            raise RuntimeError(f"verifier checkpoint missing: {ckpt_dir}")
        vcfg = VerifierConfig.from_dict(common.read_json(ckpt_dir / "history.json")["config"])
        vcfg.n_phonemes = len(phoneme_vocab)
        vcfg.n_chars = len(char_vocab)
        model = load_checkpoint(ckpt_dir / "checkpoint.pt", vcfg, device=device)
        model.eval()
        log(f"verifier checkpoint: {ckpt_dir}")
    frontend = scoring.make_frontend()
    templates = car_baseline.build_templates_seq(
        sorted(set(vocab["core"]) | set(vocab["distractors"])),
        voices=["piper:en_US-lessac-high", "piper:en_US-ryan-medium",
                "piper:en_US-amy-medium", "piper:en_US-danny-low"],
        frontend=frontend,
        cache_path=DATA_DIR / "car_templates_e2e_seq.npz",
    )
    # WS2 (guarded, additive): merge the rare_extra template cache when it
    # exists (built by ws2_build_ext_templates.py) so CAR scoring covers the
    # N=2000 extended pool fairly. Absent file -> behavior bit-identical to
    # pre-WS2 runs; N<=1500 bias lists never query the extra words anyway.
    ext_path = DATA_DIR / "car_templates_e2e_seq_ext.npz"
    if ext_path.exists():
        ext_blob = np.load(ext_path, allow_pickle=True)
        templates = {
            **templates,
            **{str(w): ext_blob[f"seq_{i}"]
               for i, w in enumerate(ext_blob["words"])},
        }
        log(f"merged rare_extra CAR templates: {len(ext_blob['words'])} words")
    asr = None
    if need_asr:
        asr = WhisperASR(common.REPO_ROOT / "models" / "whisper-large-v3", device=device)

    gate_waves, gate_items = scoring.load_set("gate")
    cal_waves, cal_items = rpe.build_pivot_calibration_set(vocab, pos_items, anti_items,
                                                           name="pivot_cal")
    nm_cal = make_nm_map(vocab, [[it["word"]] for it in gate_items + cal_items])

    return {
        "device": device, "gpu_name": gpu_name, "vocab": vocab, "g2p": g2p,
        "phoneme_vocab": phoneme_vocab, "char_vocab": char_vocab,
        "pos_waves": pos_waves, "pos_items": pos_items,
        "anti_waves": anti_waves, "anti_items": anti_items,
        "pos_refs": pos_refs, "anti_refs": anti_refs,
        "model": model, "frontend": frontend, "templates": templates, "asr": asr,
        "ckpt_dir": str(ckpt_dir), "tag": args.tag,
        "gate_waves": gate_waves, "gate_items": gate_items,
        "cal_waves": cal_waves, "cal_items": cal_items, "nm_cal": nm_cal,
    }


def subset_for(n_bias: int, n_pos: int, n_anti: int) -> tuple[int, int]:
    """Return the (pos, anti) evaluation item counts for a bias-list size.

    Args:
        n_bias: Bias-list size N.
        n_pos: Available positive items.
        n_anti: Available anti items.

    Returns:
        Tuple (n_pos_eval, n_anti_eval) -- full sets for N in {0, 100},
        SUBSETS sizes for the large-N points.
    """
    if n_bias in SUBSETS:
        k_pos, k_anti = SUBSETS[n_bias]
        return min(k_pos, n_pos), min(k_anti, n_anti)
    return n_pos, n_anti


def effective_vocab(vocab: dict, n_bias: int) -> dict:
    """Return the bias-list pool vocab for a given N (WS2 N=2000 extension).

    The base pool (core + distractors = 1500 words) cannot fill bias lists
    larger than 1500 -- ``distractor_sampling`` would silently cap the list.
    When ``n_bias`` exceeds the base pool, the Rare5k ``rare_extra`` words
    (same rarity band; verified pairwise-disjoint from train/gate/e2e blocks)
    extend the pool deterministically via :func:`ws2_arms.extend_pool`.

    ``n_bias`` <= base-pool size returns ``vocab`` unchanged, so every
    pre-WS2 run (N in {0, 100, 500, 1000}) stays bit-identical.

    Args:
        vocab: Vocab dict (core / distractors / rare_pool / blocks).
        n_bias: Bias-list (or calibration candidate) size.

    Returns:
        The original vocab, or a copy with the extended distractor pool.
    """
    base = len(vocab["core"]) + len(vocab["distractors"])
    if n_bias > base and vocab.get("rare_pool"):
        import ws2_arms

        return ws2_arms.extend_pool(vocab)
    return vocab


def bias_lists_for(seed: int, n_bias: int, ctx: dict) -> tuple[list, list, dict]:
    """Build the per-item bias lists + nm_map exactly as the pivot s3 protocol.

    Args:
        seed: Run seed (bias-list sampling).
        n_bias: Bias-list size N.
        ctx: Shared context (vocab / pos_items / anti_items).

    Returns:
        Tuple (bias_pos, bias_anti, nm_map) with the s3 near-miss fix-up applied.
    """
    vocab = effective_vocab(ctx["vocab"], n_bias)
    bias_pos = build_bias_lists(ctx["pos_items"], vocab, n_bias, seed=seed)
    bias_anti = build_bias_lists(ctx["anti_items"], vocab, n_bias, seed=seed + 7919)
    nm_map = make_nm_map(vocab, bias_pos + bias_anti)
    # s3 near-miss fix-up, set-accelerated: identical results (membership and
    # first-match order preserved) but O(N) per word instead of O(N^2), which
    # is what made N=500/1000 lists stall for tens of minutes.
    distractors = vocab["distractors"]
    for bl in bias_pos + bias_anti:
        bl_set = set(bl)
        for w in bl:
            if nm_map.get(w) in bl_set:
                alt = next(
                    (d for d in distractors if d != w and d not in bl_set), w
                )
                nm_map[w] = alt
    return bias_pos, bias_anti, nm_map


# ---------------------------------------------------------------------------
# gate scoring (e2e sets) with pivot-cache reuse
# ---------------------------------------------------------------------------

def get_e2e_scores(seed: int, n_bias: int, set_name: str, ctx: dict,
                   reuse_s3: bool = True) -> tuple[list, list]:
    """Load (or compute+cache) per-candidate disc/CAR scores for one e2e set.

    N in {0, 100} scores are identical to the pivot s3 cache (same checkpoint,
    bias lists, nm_map and seed_base=seed+31), so the s3 files are copied into
    the v2 cache instead of recomputed; larger N are scored fresh on the
    (possibly subsetted) waveforms.

    Args:
        seed: Run seed.
        n_bias: Bias-list size N.
        set_name: "pos" or "anti".
        ctx: Shared context (model / frontend / templates / waves).
        reuse_s3: Allow copying the pivot s3 score cache for N in {0, 100}.

    Returns:
        Tuple (disc_rows, car_rows) of per-item score arrays aligned with the
        (subsetted) bias lists.
    """
    tag = ctx.get("tag", "v2")
    path = _cache_path(f"e2e_scores_s{seed}_n{n_bias}__{tag}_{set_name}.json")
    if path.exists():
        blob = load_json(path)
        return ([np.asarray(x) for x in blob["disc"]],
                [np.asarray(x) for x in blob["car"]])
    n_ref = len(ctx["pos_waves"]) if set_name == "pos" else len(ctx["anti_waves"])
    k_pos, k_anti = subset_for(n_bias, n_ref, n_ref)
    k = k_pos if set_name == "pos" else k_anti
    waves = (ctx["pos_waves"] if set_name == "pos" else ctx["anti_waves"])[:k]
    bias_pos, bias_anti, nm_map = bias_lists_for(seed, n_bias, ctx)
    lists = (bias_pos if set_name == "pos" else bias_anti)[:k]
    if reuse_s3 and n_bias in (0, 100):
        s3_path = PIVOT_CACHE / f"e2e_scores_s{seed}_n{n_bias}__s3_{set_name}.json"
        if s3_path.exists():
            shutil.copyfile(s3_path, path)
            log(f"N={n_bias} seed={seed}: {set_name} scores reused from pivot s3 cache")
            blob = load_json(path)
            return ([np.asarray(x) for x in blob["disc"]],
                    [np.asarray(x) for x in blob["car"]])
    log(f"N={n_bias} seed={seed}: scoring {set_name} "
        f"({len(waves)} items x ~{len(lists[0]) if lists else 0} cands)...")
    disc, ra = rpe.score_words_sliding(
        ctx["model"], waves, lists, nm_map, ctx["frontend"],
        ctx["phoneme_vocab"], ctx["char_vocab"], ctx["g2p"], seed_base=seed + 31,
    )
    car = rpe.car_scores_sliding(waves, lists, ctx["templates"], ctx["frontend"], ctx["g2p"])
    save_json(path, {"disc": [x.tolist() for x in disc],
                     "ra": [x.tolist() for x in ra],
                     "car": [x.tolist() for x in car]})
    log(f"N={n_bias} seed={seed}: {set_name} gate scores cached")
    return disc, car


# ---------------------------------------------------------------------------
# calibration splits (per-N utt-level + hybrid word-level)
# ---------------------------------------------------------------------------

def build_cal_candidate_lists(vocab: dict, cal_items: list, n_cand: int,
                              exclude_words: set | None = None,
                              seed: int = HYBRID_SEED) -> list:
    """Build per-calibration-item candidate lists (query + n_cand-1 distractors).

    The distractor pool mirrors the deployment ``build_bias_lists`` pool
    (core + distractors) minus the item's reference words, the query word and
    ``exclude_words`` (the e2e hotwords -- word-list isolation: no e2e-block
    word may appear in a calibration candidate list).

    Args:
        vocab: Vocab dict (core + distractor pools).
        cal_items: Calibration item metas (with ``text`` / ``word``).
        n_cand: Candidate list size per item.
        exclude_words: Words that must never enter a calibration list.
        seed: Base RNG seed.

    Returns:
        List of per-item candidate word lists (query word first).
    """
    exclude_words = exclude_words or set()
    pool = list(vocab["core"]) + list(vocab["distractors"])
    rng = np.random.default_rng(seed)
    out: list = []
    for it in cal_items:
        ref_words = set(tokenize_words(it.get("text", "")))
        word = it["word"]
        candidates = [
            w for w in pool
            if w.lower() not in ref_words and w != word and w not in exclude_words
        ]
        extra = rpe.distractor_sampling(
            candidates, max(0, n_cand - 1), exclude={word},
            seed=int(rng.integers(1 << 30)),
        )
        out.append([word] + extra)
    return out


def cal_subset_indices(cal_items: list, n_present: int, n_absent: int) -> list:
    """Return deterministic indices slicing n_present present + n_absent absent items.

    The pivot_cal set is ordered (present block first, then absent); the slice
    keeps the first n_present present and first n_absent absent items.

    Args:
        cal_items: Calibration item metas (with ``class``).
        n_present: Present items to keep.
        n_absent: Absent items to keep.

    Returns:
        Sorted list of item indices into ``cal_items``.
    """
    pres = [i for i, it in enumerate(cal_items) if it["class"] == "present"][:n_present]
    abs_ = [i for i, it in enumerate(cal_items) if it["class"] == "absent"][:n_absent]
    return sorted(pres + abs_)


def score_calibration_at_n(ctx: dict, n_cand: int) -> dict:
    """Score (or load cached) disc+CAR candidate scores for one calibration N.

    Calibration items carry ``n_cand`` candidates (query + distractors) so the
    utterance-level max statistic matches the deployment candidate count; the
    CAR pass is CPU-only and cheap next to the disc-head GPU pass.

    Args:
        ctx: Shared context (cal_waves / cal_items / model / templates...).

    Returns:
        Dict with ``n_cand``, ``classes``, ``cand_words``, ``disc``, ``car``.

    Raises:
        RuntimeError: When the model is needed but not loaded and no cache hit.
    """
    path = _cache_path(f"cal_scores_v2_n{n_cand}__{ctx.get('tag', 'v2')}.json")
    if path.exists():
        return load_json(path)
    if ctx.get("model") is None:
        raise RuntimeError(f"calibration cache missing for N={n_cand} and no model loaded")
    n_pres, n_abs = CAL_N_ITEMS.get(n_cand, (400, 400))
    idx = cal_subset_indices(ctx["cal_items"], n_pres, n_abs)
    items = [ctx["cal_items"][i] for i in idx]
    waves = [ctx["cal_waves"][i] for i in idx]
    e2e_hotwords = {str(it.get("word")) for it in ctx["pos_items"] if it.get("word")}
    cand_words = build_cal_candidate_lists(effective_vocab(ctx["vocab"], n_cand),
                                           items, n_cand,
                                           exclude_words=e2e_hotwords)
    log(f"calibration N={n_cand}: scoring {len(items)} items x {n_cand} cands...")
    disc, _ra = rpe.score_words_sliding(
        ctx["model"], waves, cand_words, ctx["nm_cal"], ctx["frontend"],
        ctx["phoneme_vocab"], ctx["char_vocab"], ctx["g2p"], seed_base=901 + n_cand,
    )
    car = rpe.car_scores_sliding(waves, cand_words, ctx["templates"],
                                 ctx["frontend"], ctx["g2p"])
    blob = {
        "n_cand": n_cand,
        "classes": [it["class"] for it in items],
        "cand_words": cand_words,
        "disc": [x.tolist() for x in disc],
        "car": [x.tolist() for x in car],
    }
    save_json(path, blob)
    log(f"calibration N={n_cand}: cached -> {path.name}")
    return blob


def hybrid_blob(ctx: dict) -> dict:
    """Load the pivot 21-candidate hybrid calibration blob (+ cached CAR pass).

    The CAR pass on the same candidate lists is computed once (CPU) and cached,
    so the word-level CAR gate calibrates on the identical candidate
    distribution as the word-level JEPA gate.

    Args:
        ctx: Shared context (cal_waves / cal_items / templates...).

    Returns:
        Dict with ``cand_words``, ``disc``, ``car`` (and ``classes`` when the
        pivot blob carried them).

    Raises:
        RuntimeError: When the pivot hybrid disc cache is missing.
    """
    disc_path = PIVOT_CACHE / f"hybrid_cand_v1_n{HYBRID_N_DISTRACT}_s{HYBRID_SEED}_cal800.json"
    if not disc_path.exists():
        raise RuntimeError(f"pivot hybrid cache missing: {disc_path}")
    blob = load_json(disc_path)
    car_path = _cache_path(f"hybrid_car_v1_n{HYBRID_N_CAND}__{ctx.get('tag', 'v2')}.json")
    if car_path.exists():
        blob = dict(blob)
        blob["car"] = load_json(car_path)
        return blob
    if ctx.get("model") is None:
        raise RuntimeError(f"hybrid CAR cache missing: {car_path}")
    idx = cal_subset_indices(ctx["cal_items"], 400, 400)
    waves = [ctx["cal_waves"][i] for i in idx]
    log(f"hybrid calibration: scoring CAR on {len(waves)} x {HYBRID_N_CAND} cands...")
    car = rpe.car_scores_sliding(waves, blob["cand_words"], ctx["templates"],
                                 ctx["frontend"], ctx["g2p"])
    save_json(car_path, [x.tolist() for x in car])
    blob = dict(blob)
    blob["car"] = [x.tolist() for x in car]
    return blob


def _utt_rows(rows: list) -> np.ndarray:
    """Reduce per-item candidate score rows to the utterance-level max statistic.

    Empty candidate rows (anti items at N=0 carry no bias words) map to -inf
    so the gate never fires on them.

    Args:
        rows: Ragged list of per-item score arrays.

    Returns:
        1-D float array of per-item max statistics (-inf for empty rows).
    """
    out = np.full(len(rows), -np.inf)
    for i, r in enumerate(rows):
        if len(r):
            out[i] = float(np.max(np.asarray(r, dtype=np.float64)))
    return out


def _hybrid_classes(ctx: dict, n_rows: int) -> list:
    """Return the class label per hybrid calibration row (pivot blob order).

    The pivot hybrid cache stores rows in pivot_cal order (present block first,
    then absent); classes are recovered from the cal_items metas.

    Args:
        ctx: Shared context (cal_items).
        n_rows: Number of hybrid calibration rows.

    Returns:
        List of class strings ("present"/"absent"), length ``n_rows``.
    """
    return [ctx["cal_items"][i]["class"] for i in range(n_rows)]


def _reliability_bins(calibrator: IsotonicCalibrator, scores: np.ndarray,
                      labels: np.ndarray, n_bins: int = 10) -> list:
    """Compute reliability-diagram bins (mean predicted P vs empirical frequency).

    Args:
        calibrator: Fitted isotonic calibrator.
        scores: Raw calibration scores.
        labels: 0/1 ground-truth labels.
        n_bins: Number of equal-width probability bins.

    Returns:
        List of per-bin dicts (bin_center, mean_p, frac_pos, count).
    """
    probs = np.asarray(calibrator.predict(scores), dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    out = []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs > lo) & (probs <= hi) if lo > 0 else (probs >= lo) & (probs <= hi)
        if not mask.any():
            continue
        out.append({
            "bin_center": round(float((lo + hi) / 2), 3),
            "mean_p": round(float(probs[mask].mean()), 4),
            "frac_pos": round(float(labels[mask].mean()), 4),
            "count": int(mask.sum()),
        })
    return out


def fit_all_gates(ctx: dict, target_fprs: tuple,
                  ns: tuple = UTT_CAL_NS) -> dict:
    """Fit every gate's calibration on the cached calibration blobs.

    Word-level gates calibrate on the 21-candidate hybrid split (candidate-level
    labels: query positive on present items, distractors always negative);
    utterance-level gates calibrate per-N on pivot_cal slices carrying the
    deployment candidate count (N=0 reuses the cached single-candidate split).

    Args:
        ctx: Shared context.
        target_fprs: Target FPRs to report operating points for.
        ns: Utterance-level calibration counts to fit (subset of
            :data:`UTT_CAL_NS`; 0 may be included for the single-candidate
            split).

    Returns:
        Dict mapping gate names to JSON-serializable summaries; in-memory
        calibrators live under the ``_fit`` key.
    """
    hyb = hybrid_blob(ctx)
    classes = hyb.get("classes") or _hybrid_classes(ctx, len(hyb["disc"]))
    lab_word = np.asarray([
        (1 if classes[i] == "present" else 0) if j == 0 else 0
        for i in range(len(hyb["disc"])) for j in range(len(hyb["disc"][i]))
    ])
    gates: dict = {"_fit": {}}
    for name, which in (("jepa_word", "disc"), ("car_word", "car")):
        s = np.asarray([v for row in hyb[which] for v in row])
        fit = rpe.fit_calibration(s, lab_word, list(target_fprs))
        gates[name] = {k: v for k, v in fit.items() if "calibrator" not in k}
        gates[name]["reliability"] = _reliability_bins(fit["calibrator_iso"], s, lab_word)
        gates["_fit"][name] = fit

    # CAR word-gate deployment threshold: target-FPR quantile of the SAME
    # hybrid 21-candidate negative pool the JEPA word gate is calibrated on
    # (condition alignment -- both word gates run at the matched target FPR;
    # only the score signal + decision rule vary). The s3-convention pivot_cal
    # single-query quantile is kept as a diagnostic for comparability.
    cal_blob = load_json(PIVOT_CACHE / "cal_scores_v1_n800.json")
    c_car = np.asarray(cal_blob["c_car"])
    labels0 = np.asarray([1 if it["class"] == "present" else 0 for it in ctx["cal_items"]])
    gates["car_word"]["deploy_threshold_raw_pivot_cal_s3_diag"] = {
        str(a): float(np.quantile(c_car[labels0 == 0], 1.0 - a)) for a in target_fprs
    }
    hyb_car = hyb.get("car")
    if hyb_car is not None:
        car_neg = np.asarray([
            v for i, row in enumerate(hyb_car) for j, v in enumerate(row)
            if not (classes[i] == "present" and j == 0)
        ])
        gates["car_word"]["deploy_threshold_raw"] = {
            str(a): float(np.quantile(car_neg, 1.0 - a)) for a in target_fprs
        }

    for n_cand in ns:
        if n_cand == 0:
            rows_disc = [np.asarray([v]) for v in np.asarray(cal_blob["c_disc"])]
            rows_car = [np.asarray([v]) for v in c_car]
            labels = labels0
        else:
            blob = score_calibration_at_n(ctx, n_cand)
            rows_disc = [np.asarray(r) for r in blob["disc"]]
            rows_car = [np.asarray(r) for r in blob["car"]]
            labels = np.asarray([1 if c == "present" else 0 for c in blob["classes"]])
        utt_disc = _utt_rows(rows_disc)
        utt_car = _utt_rows(rows_car)
        fin_d = np.isfinite(utt_disc)
        fin_c = np.isfinite(utt_car)
        fit_d = rpe.fit_calibration(utt_disc[fin_d], labels[fin_d], list(target_fprs))
        fit_c = rpe.fit_calibration(utt_car[fin_c], labels[fin_c], list(target_fprs))
        key = f"utt_n{n_cand}"
        gates[key] = {
            "jepa": {k: v for k, v in fit_d.items() if "calibrator" not in k},
            "car": {k: v for k, v in fit_c.items() if "calibrator" not in k},
            "jepa_reliability": _reliability_bins(fit_d["calibrator_iso"], utt_disc[fin_d], labels[fin_d]),
        }
        gates["_fit"][key] = {"jepa": fit_d, "car": fit_c,
                              "_rows_disc": rows_disc, "_rows_car": rows_car,
                              "_labels": labels}
    return gates


# ---------------------------------------------------------------------------
# gate thresholds (deployment operating points)
# ---------------------------------------------------------------------------

def _pivot_cal_classes(tag: str) -> list:
    """Return the per-item class labels of the cached pivot_cal calibration split.

    Reads the builder meta (``pivot_cal.json``) so the present/absent order is
    taken from disk rather than assumed.

    Args:
        tag: Unused (kept for signature symmetry with the cache helpers).

    Returns:
        List of class strings ("present"/"absent") aligned with the cached
        single-candidate score columns.

    Raises:
        RuntimeError: When the pivot_cal meta file is missing.
    """
    del tag
    path = DATA_DIR / "inserted" / "pivot_cal.json"
    if not path.exists():
        raise RuntimeError(f"pivot_cal meta missing: {path}")
    return [str(it.get("class", "")) for it in load_json(path)]


def _utt_deploy_threshold(stat: np.ndarray, labels: np.ndarray,
                          deploy_fpr: float) -> tuple[float, dict]:
    """Resolve the deployment threshold for one utt-level calibration split.

    Strict rule (:func:`pivot_protocol.threshold_at_fpr`: smallest unique-score
    threshold with calibration FPR <= target) whenever it is feasible. When
    the tie mass at the score ceiling exceeds the target (disc-head
    saturation pins negatives at the 1.0 ceiling), NO threshold is feasible
    and the strict rule returns the inert sentinel ``max+1``: the gate then
    fires on nothing and the arm collapses onto no_gate. Fall back to the
    documented ceiling-aware rank rule
    (:func:`jepa_bias.eval.recalibration.rank_threshold`): threshold at the
    ``k = ceil(target*n_neg)``-th highest calibration negative; ties fire
    together, so the achieved FPR can exceed the target and the overshoot
    is reported, never hidden. Mirrors ``run_v2_zh._utt_deploy_threshold``
    (shared semantics; EN port, F-2).

    Args:
        stat: Finite utt-max statistics of the calibration split.
        labels: 0/1 labels aligned with stat (1 = present).
        deploy_fpr: Deployment target false-accept rate.

    Returns:
        Tuple (threshold, meta); meta records the rule used plus achieved
        calibration tpr/fpr and (for the rank fallback) k / tie mass /
        overshoot, for artifact reporting.
    """
    feas = strict_feasibility(stat, labels, deploy_fpr)
    if feas["strict_feasible"]:
        t, tpr, fpr = pp.threshold_at_fpr(stat, labels, deploy_fpr)
        return float(t), {"rule": "strict", "threshold": float(t),
                          "tpr": float(tpr), "fpr": float(fpr),
                          "target_fpr": float(deploy_fpr), "overshoot": None}
    rk = rank_threshold(stat, labels, deploy_fpr)
    if rk["threshold"] is None:  # degenerate split (no negatives/positives)
        t, tpr, fpr = pp.threshold_at_fpr(stat, labels, deploy_fpr)
        return float(t), {"rule": "strict_degenerate", "threshold": float(t),
                          "tpr": float(tpr), "fpr": float(fpr),
                          "target_fpr": float(deploy_fpr), "overshoot": None}
    t = float(rk["threshold"])
    log(f"utt gate: strict target-FPR rule infeasible at {deploy_fpr} "
        f"(ceiling tie mass {feas['tie_mass_frac']:.4f} > target; "
        f"{feas['negatives_at_ceiling']} negatives at the ceiling); "
        f"rank fallback thr={t:.8f} cal_tpr={rk['tpr']:.4f} "
        f"cal_fpr={rk['fpr_achieved']:.4f} overshoot={rk['overshoot']:+.4f} "
        f"(reported as-is)")
    return t, {"rule": "rank", "threshold": t, "tpr": float(rk["tpr"]),
               "fpr": float(rk["fpr_achieved"]),
               "target_fpr": float(deploy_fpr), "k": rk["k"],
               "overshoot": float(rk["overshoot"]),
               "tie_mass_frac": feas["tie_mass_frac"]}


def compute_gate_thresholds(tag: str, deploy_fpr: float = DEPLOY_FPR,
                            ns: tuple = UTT_CAL_NS) -> dict:
    """Resolve every arm's deployment threshold from the cached calibration blobs.

    Utterance-level thresholds live in raw-score space at the per-N calibration
    split (exact FPR control); the word-level JEPA threshold is the fitted
    CalibratedGate probability threshold (P(present) semantics).

    Args:
        tag: Run tag (cache file suffix).
        deploy_fpr: Deployment target false-accept rate.
        ns: Utterance-level calibration counts to resolve (subset of
            :data:`UTT_CAL_NS`; lets early runs skip not-yet-scored N).

    Returns:
        Dict with ``car_word`` (raw thresholds per target-FPR string),
        ``utt`` ((gate, n) -> raw threshold) and ``jepa_word_gate`` (fitted
        CalibratedGate).

    Raises:
        RuntimeError: When a calibration cache is missing.
    """
    cal_blob = load_json(PIVOT_CACHE / "cal_scores_v1_n800.json")
    c_car = np.asarray(cal_blob["c_car"])
    labels0 = np.asarray([1 if c == "present" else 0 for c in _pivot_cal_classes(tag)])
    if len(labels0) != len(c_car):
        raise RuntimeError(
            f"pivot_cal class/meta length mismatch: {len(labels0)} vs {len(c_car)}")
    # Word-gate deployment thresholds, BOTH on the identical hybrid 21-candidate
    # negative distribution (condition alignment: only the gate signal/rule
    # varies). JEPA keeps its CalibratedGate P(present) semantics; CAR uses the
    # raw target-FPR quantile (the heuristic). The s3-convention pivot_cal
    # single-query quantile is reported as a diagnostic only. The hybrid CAR
    # pass is cached by --stage calscore (hybrid_blob); require it here.
    hyb_path = PIVOT_CACHE / f"hybrid_cand_v1_n{HYBRID_N_DISTRACT}_s{HYBRID_SEED}_cal800.json"
    car_path = _cache_path(f"hybrid_car_v1_n{HYBRID_N_CAND}__{tag}.json")
    if not car_path.exists():
        raise RuntimeError(
            f"hybrid CAR cache missing: {car_path} (run --stage calscore first)")
    hyb = load_json(hyb_path)
    hyb_car = load_json(car_path)
    classes = _pivot_cal_classes(tag)
    if len(classes) != len(hyb["disc"]) or len(hyb_car) != len(hyb["disc"]):
        raise RuntimeError(
            f"hybrid class length mismatch: {len(classes)} vs {len(hyb['disc'])}")
    car_hyb_neg = np.asarray([
        v for i, row in enumerate(hyb_car) for j, v in enumerate(row)
        if not (classes[i] == "present" and j == 0)
    ])
    thr = {"car_word": {}, "utt": {}, "utt_meta": {}, "jepa_word_gate": None}
    for a in (deploy_fpr, 0.05):
        thr["car_word"][str(a)] = float(np.quantile(car_hyb_neg, 1.0 - a))
    for gate in ("car", "jepa"):
        for n_cand in ns:
            if n_cand == 0:
                rows = [np.asarray([v]) for v in
                        (cal_blob["c_car"] if gate == "car" else cal_blob["c_disc"])]
                labels = labels0
            else:
                path = _cache_path(f"cal_scores_v2_n{n_cand}__{tag}.json")
                if not path.exists():
                    raise RuntimeError(f"per-N calibration cache missing: {path}")
                blob = load_json(path)
                rows = [np.asarray(r) for r in (blob["car"] if gate == "car" else blob["disc"])]
                labels = np.asarray([1 if c == "present" else 0 for c in blob["classes"]])
            stat = _utt_rows(rows)
            fin = np.isfinite(stat)
            # Strict target-FPR rule when feasible; ceiling-aware rank
            # fallback (honest overshoot) when the disc-head ceiling tie
            # mass makes it infeasible -- EN port of the ZH fix (F-2).
            # Previously the inert max+1 sentinel silently collapsed
            # large-N utt arms onto no_gate.
            t, meta = _utt_deploy_threshold(stat[fin], labels[fin], deploy_fpr)
            thr["utt"][(gate, n_cand)] = float(t)
            thr["utt_meta"][(gate, n_cand)] = meta
    # word-level JEPA: CalibratedGate fit on the hybrid candidate-level scores
    hyb_path = PIVOT_CACHE / f"hybrid_cand_v1_n{HYBRID_N_DISTRACT}_s{HYBRID_SEED}_cal800.json"
    hyb = load_json(hyb_path)
    classes = hyb.get("classes") or [
        "present" if c == "present" else "absent" for c in _pivot_cal_classes(tag)
    ]
    if len(classes) != len(hyb["disc"]):
        raise RuntimeError(
            f"hybrid class length mismatch: {len(classes)} vs {len(hyb['disc'])}")
    lab_word = np.asarray([
        (1 if classes[i] == "present" else 0) if j == 0 else 0
        for i in range(len(hyb["disc"])) for j in range(len(hyb["disc"][i]))
    ])
    s_word = np.asarray([v for row in hyb["disc"] for v in row])
    word_gate = CalibratedGate(
        calibrator=IsotonicCalibrator(), config=GateConfig(target_fpr=deploy_fpr),
    )
    word_gate.fit(s_word, lab_word)
    thr["jepa_word_gate"] = word_gate
    return thr


# ---------------------------------------------------------------------------
# gate decisions -> injection lists
# ---------------------------------------------------------------------------

def injection_lists(arm: str, disc_rows: list, car_rows: list, bias_lists: list,
                    thr: dict, n_bias: int) -> list:
    """Compute the per-item injected word lists for one arm.

    Args:
        arm: Arm name (one of :data:`ARMS`).
        disc_rows: Per-item disc-head candidate scores.
        car_rows: Per-item CAR candidate scores.
        bias_lists: Per-item candidate word lists.
        thr: Deployment thresholds from :func:`compute_gate_thresholds`.
        n_bias: Bias-list size N (selects the per-N utt calibration; unseen N
            falls back to the N=100 calibration -- smoke only).

    Returns:
        Per-item injected word lists (aligned with ``bias_lists``).

    Raises:
        KeyError: When the arm is unknown.
    """
    if arm == "no_gate":
        return [[] for _ in bias_lists]
    if arm == "always_boost":
        return [list(bl) for bl in bias_lists]
    if arm == "car_word_gate":
        t = thr["car_word"][str(DEPLOY_FPR)]
        return [[w for w, s in zip(bl, np.asarray(row, dtype=np.float64).tolist()) if s >= t]
                for bl, row in zip(bias_lists, car_rows)]
    n_cal = n_bias if n_bias in UTT_CAL_NS else 100
    if arm == "car_utt_gate":
        t = thr["utt"][("car", n_cal)]
        utt = _utt_rows(car_rows)
        return [list(bl) if (np.isfinite(u) and u >= t) else []
                for bl, u in zip(bias_lists, utt)]
    if arm == "jepa_utt_gate":
        t = thr["utt"][("jepa", n_cal)]
        utt = _utt_rows(disc_rows)
        return [list(bl) if (np.isfinite(u) and u >= t) else []
                for bl, u in zip(bias_lists, utt)]
    if arm == "jepa_word_gate":
        gate = thr["jepa_word_gate"]
        injected = []
        for row, bl in zip(disc_rows, bias_lists):
            if len(row) == 0:
                injected.append([])
                continue
            keep = gate.verify(np.asarray(row, dtype=np.float64))
            injected.append([w for w, k in zip(bl, keep.tolist()) if k])
        return injected
    raise KeyError(f"unknown arm: {arm}")


# ---------------------------------------------------------------------------
# pivot hypothesis reuse
# ---------------------------------------------------------------------------

def _reuse_pivot_hyps(arm: str, seed: int, n_bias: int, set_name: str,
                      my_injected: list, ctx: dict) -> Path | None:
    """Return a pivot s3 hypothesis cache to reuse for an arm, or None.

    no_gate / always_boost lists are identical to the pivot b0 / b1 policies by
    construction; car_word_gate is verified list-for-list against the pivot b2
    rule (same cached CAR scores + same pivot_cal quantile threshold) before
    its hypotheses are reused.

    Args:
        arm: v2 arm name.
        seed: Run seed.
        n_bias: Bias-list size N.
        set_name: "pos" or "anti".
        my_injected: The v2 injection lists for this arm/set.
        ctx: Shared context.

    Returns:
        Source cache path when reuse is valid, else None.
    """
    alpha = ctx["alpha_gate"]
    if arm == "no_gate":
        src = PIVOT_CACHE / f"hyps_b0_{set_name}_n{len(my_injected)}__s3.json"
        return src if src.exists() else None
    if arm == "always_boost":
        src = PIVOT_CACHE / f"hyps_b1_s{seed}_n{n_bias}__s3_{set_name}_a{alpha}.json"
        return src if src.exists() and n_bias in (0, 100) else None
    if arm == "car_word_gate":
        src = PIVOT_CACHE / f"hyps_b2_s{seed}_n{n_bias}__s3_{set_name}_a{alpha}.json"
        if not src.exists() or n_bias not in (0, 100):
            return None
        s3_cal = load_json(PIVOT_RESULTS / "calibration_summary__s3.json")
        s3_thr = s3_cal["car_pivot_cal"]["operating_points"][str(DEPLOY_FPR)]["threshold"]
        _disc, car_rows = get_e2e_scores(seed, n_bias, set_name, ctx)
        bias_pos, bias_anti, _nm = bias_lists_for(seed, n_bias, ctx)
        ref_lists = (bias_pos if set_name == "pos" else bias_anti)[: len(my_injected)]
        s3_lists = rpe.apply_car_gate(car_rows[: len(my_injected)], ref_lists, s3_thr)
        return src if s3_lists == my_injected else None
    return None


# ---------------------------------------------------------------------------
# e2e stage
# ---------------------------------------------------------------------------

def run_v2_e2e_config(seed: int, n_bias: int, ctx: dict, thr: dict) -> dict:
    """Run every arm for one (seed, N) config and evaluate on corrected references.

    Pipeline: bias lists (seeded) -> gate scores (cache / s3 reuse / fresh) ->
    per-arm injection lists -> cached/fresh Whisper decode -> pivot metrics.

    Args:
        seed: Run seed.
        n_bias: Bias-list size N.
        ctx: Shared context (waves / refs / asr / alpha_gate / tag...).
        thr: Deployment thresholds from :func:`compute_gate_thresholds`.

    Returns:
        Dict arm -> metrics block (evaluate_block schema + gate internals).
    """
    asr = ctx["asr"]
    tag = ctx["tag"]
    k_pos, k_anti = subset_for(n_bias, len(ctx["pos_waves"]), len(ctx["anti_waves"]))
    pos_waves, pos_items = ctx["pos_waves"][:k_pos], ctx["pos_items"][:k_pos]
    anti_waves, anti_items = ctx["anti_waves"][:k_anti], ctx["anti_items"][:k_anti]
    pos_refs, anti_refs = ctx["pos_refs"][:k_pos], ctx["anti_refs"][:k_anti]
    if (k_pos, k_anti) != (len(ctx["pos_items"]), len(ctx["anti_items"])):
        log(f"N={n_bias}: subset {k_pos} pos / {k_anti} anti")

    bias_pos, bias_anti, _nm = bias_lists_for(seed, n_bias, ctx)
    bias_pos, bias_anti = bias_pos[:k_pos], bias_anti[:k_anti]
    disc_pos, car_pos = get_e2e_scores(seed, n_bias, "pos", ctx)
    disc_anti, car_anti = get_e2e_scores(seed, n_bias, "anti", ctx)

    b0_key_pos = f"b0_pos_n{k_pos}__{tag}"
    b0_key_anti = f"b0_anti_n{k_anti}__{tag}"
    hyps_pos0 = rpe.first_pass_hypotheses(asr, pos_waves, b0_key_pos)
    hyps_anti0 = rpe.first_pass_hypotheses(asr, anti_waves, b0_key_anti)

    def _hyps(arm: str, waves: list, lists: list, set_name: str,
              hyps_first: list) -> list:
        path = _cache_path(
            f"hyps_{arm}_s{seed}_n{n_bias}__{tag}_{set_name}_a{ctx['alpha_gate']}.json")
        if path.exists() and not ctx.get("no_cache"):
            return load_json(path)
        src = _reuse_pivot_hyps(arm, seed, n_bias, set_name, lists, ctx)
        if src is not None:
            save_json(path, load_json(src))
            log(f"N={n_bias} seed={seed}: {arm}/{set_name} hyps reused from pivot s3")
            return load_json(path)
        if not any(lists):
            # empty injection == no biasing: identical to the first-pass decode
            save_json(path, hyps_first)
            return hyps_first
        h, _t = asr.transcribe(waves, lists, alpha_gate=ctx["alpha_gate"], batch_size=8)
        save_json(path, h)
        return h

    blocks: dict = {}
    for arm in ARMS:
        if arm == "no_gate":
            inj_pos, inj_anti = None, None
            hyps_pos, hyps_anti = hyps_pos0, hyps_anti0
        elif arm == "always_boost":
            inj_pos = [list(bl) for bl in bias_pos]
            inj_anti = [list(bl) for bl in bias_anti]
            hyps_pos = _hyps(arm, pos_waves, inj_pos, "pos", hyps_pos0)
            hyps_anti = _hyps(arm, anti_waves, inj_anti, "anti", hyps_anti0)
        else:
            inj_pos = injection_lists(arm, disc_pos, car_pos, bias_pos, thr, n_bias)
            inj_anti = injection_lists(arm, disc_anti, car_anti, bias_anti, thr, n_bias)
            hyps_pos = _hyps(arm, pos_waves, inj_pos, "pos", hyps_pos0)
            hyps_anti = _hyps(arm, anti_waves, inj_anti, "anti", hyps_anti0)
        gate_pos = inj_pos if arm in GATED_ARMS else None
        gate_anti = inj_anti if arm in GATED_ARMS else None
        blocks[arm] = rpe.evaluate_block(
            arm, pos_refs, hyps_pos, pos_items, bias_pos, gate_pos,
            anti_refs, hyps_anti, anti_items, bias_anti, gate_anti,
        )
    log(
        f"N={n_bias} seed={seed}: recall "
        + " ".join(f"{a}={blocks[a]['hotword_recall']}" for a in ARMS)
        + " | anti_fa " + " ".join(f"{a}={blocks[a]['anti_false_accept']}" for a in ARMS)
    )
    return blocks


def stage_b0(args: argparse.Namespace) -> int:
    """Precompute the seed-independent first-pass (no-bias) hypotheses once.

    Avoids a parallel-worker race on the shared b0 cache when several seeds
    start at the same time.

    Args:
        args: Parsed CLI args.

    Returns:
        Exit code (0 ok).
    """
    ctx = build_ctx(args, need_model=False)
    ctx["alpha_gate"] = ALPHA_GATE_DEFAULT
    for n in args.n_sweep:
        k_pos, k_anti = subset_for(n, len(ctx["pos_waves"]), len(ctx["anti_waves"]))
        rpe.first_pass_hypotheses(ctx["asr"], ctx["pos_waves"][:k_pos],
                                  f"b0_pos_n{k_pos}__{ctx['tag']}")
        rpe.first_pass_hypotheses(ctx["asr"], ctx["anti_waves"][:k_anti],
                                  f"b0_anti_n{k_anti}__{ctx['tag']}")
    return 0


def stage_e2e(args: argparse.Namespace) -> int:
    """Run the decode+evaluation sweep for ONE seed (all N, all arms).

    Writes a per-seed results file (parallel-safe); --stage analyze merges.

    Args:
        args: Parsed CLI args (seeds -- single, n_sweep, alpha_gate).

    Returns:
        Exit code (0 ok).
    """
    if len(args.seeds) != 1:
        raise ValueError("stage e2e runs one seed per process (parallel-safe); got "
                         f"{args.seeds}")
    seed = args.seeds[0]
    ctx = build_ctx(args)
    ctx["alpha_gate"] = args.alpha_gate or ALPHA_GATE_DEFAULT
    # resolve only the utt-calibration counts this sweep needs (early runs can
    # execute N in {0, 100} before the large-N calibration scoring finished)
    thr = compute_gate_thresholds(ctx["tag"], ns=_utt_ns_for(args))
    out_path = V2_DIR / f"v2_results_s{seed}__{ctx['tag']}.json"
    results: dict = {"meta": {"seed": seed, "n_sweep": args.n_sweep,
                              "arms": list(ARMS), "deploy_fpr": DEPLOY_FPR,
                              "alpha_gate": ctx["alpha_gate"],
                              "model": "whisper-large-v3 (frozen)",
                              "checkpoint": ctx["ckpt_dir"],
                              "gpu": ctx["gpu_name"],
                              "subsets": {str(k): v for k, v in SUBSETS.items()}},
                     "seed_results": {}}
    if out_path.exists() and not args.no_cache:
        results = load_json(out_path)
    # merge (never clobber) the sweep list across incremental e2e runs
    prev_ns = [int(x) for x in results["meta"].get("n_sweep", [])]
    results["meta"]["n_sweep"] = sorted(set(prev_ns) | set(args.n_sweep))
    for n in args.n_sweep:
        results["seed_results"][str(n)] = run_v2_e2e_config(seed, n, ctx, thr)
        save_json(out_path, results)
        log(f"saved seed={seed} N={n} -> {out_path.name}")
    return 0


# ---------------------------------------------------------------------------
# diagnostics: CAR top-K retrieval recall (P1.1 skeleton diagnostic)
# ---------------------------------------------------------------------------

def retrieval_recall_at_k(car_rows: list, bias_lists: list, true_words: list,
                          k_grid: tuple = K_GRID) -> dict:
    """Measure how often CAR top-K retrieval keeps the true word (pos items).

    Args:
        car_rows: Per-item CAR candidate scores (aligned with bias lists).
        bias_lists: Per-item candidate word lists (true word first on pos items).
        true_words: Per-item true hotword (None/"" for anti items are skipped).
        k_grid: Top-K values to evaluate.

    Returns:
        Dict K -> retrieval recall (fraction of pos items whose true word sits
        inside the top-K CAR candidates), plus n_pos.
    """
    hits = {k: 0 for k in k_grid}
    n_pos = 0
    for idx, (row, bl, tw) in enumerate(zip(car_rows, bias_lists, true_words)):
        if not tw or len(row) == 0:
            continue
        if len(row) != len(bl):
            raise ValueError(
                f"retrieval_recall_at_k: item {idx} score-row length "
                f"{len(row)} != bias-list length {len(bl)} -- the cached CAR "
                f"scores were computed against a different candidate list "
                f"(e.g. raw vs effective_vocab pool when N exceeds the base "
                f"pool size); rebuild the bias lists with the same pool the "
                f"scorer used")
        n_pos += 1
        order = np.argsort(-np.asarray(row, dtype=np.float64), kind="stable")
        rank = {bl[j]: r for r, j in enumerate(order.tolist())}
        r = rank.get(str(tw).lower())
        if r is None:
            continue
        for k in k_grid:
            if r < k:
                hits[k] += 1
    out = {str(k): (round(hits[k] / n_pos, 4) if n_pos else None) for k in k_grid}
    out["n_pos"] = n_pos
    return out


# ---------------------------------------------------------------------------
# paired bootstrap (P3.4)
# ---------------------------------------------------------------------------

def paired_bootstrap_ci(per_item_a: list, per_item_b: list,
                        n_boot: int = BOOT_N, seed: int = 0) -> dict:
    """Paired bootstrap CI for the mean difference of two per-item metric series.

    Resamples item indices with replacement (paired: the same resampled items
    feed both arms) and reports the 95% percentile CI of the mean difference.

    Args:
        per_item_a: Per-item values for arm A.
        per_item_b: Per-item values for arm B.
        n_boot: Number of bootstrap resamples.
        seed: RNG seed.

    Returns:
        Dict with diff_mean, ci95 (low, high), n_boot, n_items.
    """
    a = np.asarray(per_item_a, dtype=np.float64)
    b = np.asarray(per_item_b, dtype=np.float64)
    d = a - b
    n = len(d)
    if n == 0:
        return {"diff_mean": None, "ci95": [None, None], "n_boot": n_boot, "n_items": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "diff_mean": round(float(d.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "n_boot": n_boot,
        "n_items": n,
    }


def _pooled_wer_boot_split(ed_pos_a: list, ref_pos_a: list, ed_anti_a: list,
                           ref_anti_a: list, ed_pos_b: list, ref_pos_b: list,
                           ed_anti_b: list, ref_anti_b: list,
                           n_boot: int = BOOT_N, seed: int = 0) -> dict:
    """Paired bootstrap CI for the difference of two pooled (ED-weighted) WERs.

    Pools the positive and anti item sets (the overall-WER definition); the two
    sets are resampled independently but with identical indices for both arms
    (paired), which keeps the CI valid when the set sizes differ.

    Args:
        ed_pos_a: Per-pos-item edit distances, arm A.
        ref_pos_a: Per-pos-item reference lengths, arm A.
        ed_anti_a: Per-anti-item edit distances, arm A.
        ref_anti_a: Per-anti-item reference lengths, arm A.
        ed_pos_b: Per-pos-item edit distances, arm B.
        ref_pos_b: Per-pos-item reference lengths, arm B.
        ed_anti_b: Per-anti-item edit distances, arm B.
        ref_anti_b: Per-anti-item reference lengths, arm B.
        n_boot: Number of bootstrap resamples.
        seed: RNG seed.

    Returns:
        Dict with diff_mean, ci95, n_boot, n_pos, n_anti.
    """
    arrs = [np.asarray(x, dtype=np.float64) for x in
            (ed_pos_a, ref_pos_a, ed_anti_a, ref_anti_a,
             ed_pos_b, ref_pos_b, ed_anti_b, ref_anti_b)]
    (ed_pa, ref_pa, ed_aa, ref_aa, ed_pb, ref_pb, ed_ab, ref_ab) = arrs
    n_pos, n_anti = len(ed_pa), len(ed_aa)
    if n_pos == 0 and n_anti == 0:
        return {"diff_mean": None, "ci95": [None, None], "n_boot": n_boot,
                "n_pos": 0, "n_anti": 0}

    def _pooled(ed_p: np.ndarray, ref_p: np.ndarray, ed_a: np.ndarray,
                ref_a: np.ndarray, ip: np.ndarray, ia: np.ndarray) -> np.ndarray:
        num = (ed_p[ip].sum(axis=1) if n_pos else 0.0) + \
              (ed_a[ia].sum(axis=1) if n_anti else 0.0)
        den = (ref_p[ip].sum(axis=1) if n_pos else 0.0) + \
              (ref_a[ia].sum(axis=1) if n_anti else 0.0)
        return num / np.maximum(den, 1.0)

    rng = np.random.default_rng(seed)
    ip = rng.integers(0, n_pos, size=(n_boot, n_pos)) if n_pos else None
    ia = rng.integers(0, n_anti, size=(n_boot, n_anti)) if n_anti else None
    d = (_pooled(ed_pa, ref_pa, ed_aa, ref_aa, ip, ia)
         - _pooled(ed_pb, ref_pb, ed_ab, ref_ab, ip, ia))
    lo, hi = np.quantile(d, [0.025, 0.975])
    point = float(
        (ed_pa.sum() + (ed_aa.sum() if n_anti else 0.0))
        / max(ref_pa.sum() + (ref_aa.sum() if n_anti else 0.0), 1.0)
        - (ed_pb.sum() + (ed_ab.sum() if n_anti else 0.0))
        / max(ref_pb.sum() + (ref_ab.sum() if n_anti else 0.0), 1.0)
    )
    return {
        "diff_mean": round(point, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "n_boot": n_boot,
        "n_pos": n_pos,
        "n_anti": n_anti,
    }


# ---------------------------------------------------------------------------
# stages: phase 0 verification + smoke
# ---------------------------------------------------------------------------

def stage_verify(args: argparse.Namespace) -> int:
    """Run the Phase-0 asset verification (P0.1-P0.4) and write the report.

    Checks: fixed-protocol b_tokens>0 for every (seed, N); CAR baseline
    computable + calibration-split AUCs reproduced; Mode-A checkpoint loads and
    scores deterministically against the cached s3 values (identical nm_map
    construction); calibration infra (iso/platt + target-FPR + ECE) reproduces
    the pivot operating points; anti-context references stay base-text.

    Args:
        args: Parsed CLI args.

    Returns:
        Exit code (0 ok, 1 when a check fails).
    """
    ctx = build_ctx(args)
    tag = ctx["tag"]
    report: dict = {"meta": {"gpu": ctx["gpu_name"], "checkpoint": ctx["ckpt_dir"]},
                    "checks": {}}
    checks = report["checks"]
    log("verify: protocol regression (b_tokens>0, anti U-side)")

    # P0.4 / P0.1: fixed protocol regression (b_tokens > 0) + anti U-side intact
    proto: dict = {"fixed_protocol": {}, "anti_side": {}}
    base_refs = [tokenize_words(it["text"]) for it in ctx["pos_items"]]
    proto["buggy_base_text_protocol"] = pp.b_tokens_verification(
        base_refs, build_bias_lists(ctx["pos_items"], ctx["vocab"], 100,
                                    seed=SEEDS_DEFAULT[0]))
    for seed in SEEDS_DEFAULT:
        for n in N_SWEEP_DEFAULT:
            bp, _ba, _nm = bias_lists_for(seed, n, ctx)
            proto["fixed_protocol"][f"s{seed}_n{n}"] = pp.b_tokens_verification(ctx["pos_refs"], bp)
    proto["anti_side"] = {
        "n_items": len(ctx["anti_items"]),
        "any_item_has_hotword": any(it.get("word") for it in ctx["anti_items"]),
        "refs_are_base_text": all(
            ar == tokenize_words(it["text"])
            for ar, it in zip(ctx["anti_refs"], ctx["anti_items"])
        ),
    }
    checks["p0_protocol_regression"] = proto
    log("verify: CAR baseline AUCs + smoke scoring")

    # P0.1: CAR baseline -- AUCs on the cached pivot_cal split + smoke scoring
    cal_blob = load_json(PIVOT_CACHE / "cal_scores_v1_n800.json")
    c_disc = np.asarray(cal_blob["c_disc"])
    c_car = np.asarray(cal_blob["c_car"])
    labels = np.asarray([1 if it["class"] == "present" else 0 for it in ctx["cal_items"]])
    disc_auc = round(pp.auc_score(c_disc, labels), 4)
    car_auc = round(pp.auc_score(c_car, labels), 4)
    checks["p0_car_baseline"] = {
        "car_auc_pivot_cal": car_auc,
        "disc_auc_pivot_cal_word": disc_auc,
        "reproduces_s3": {"disc": disc_auc == 0.9761, "car": car_auc == 0.5973},
    }
    log(f"verify: CAR AUCs disc={disc_auc} car={car_auc} -> smoke scoring")
    smoke_lists = build_bias_lists(ctx["pos_items"][:5], ctx["vocab"], 20,
                                   seed=SEEDS_DEFAULT[0])
    smoke_car = rpe.car_scores_sliding(
        ctx["pos_waves"][:5], smoke_lists, ctx["templates"], ctx["frontend"], ctx["g2p"])
    checks["p0_car_baseline"]["car_smoke_scores_ok"] = bool(
        len(smoke_car) == 5 and all(len(r) == len(bl) for r, bl in zip(smoke_car, smoke_lists)))
    log("verify: Mode A checkpoint smoke scoring vs s3 cache")

    # P0.2: Mode A checkpoint load + deterministic scoring vs the s3 cache
    # (identical nm_map construction as s3: bias lists of the full seed run)
    bias_pos0, _bias_anti0, nm0 = bias_lists_for(SEEDS_DEFAULT[0], 0, ctx)
    s3_pos = load_json(PIVOT_CACHE / f"e2e_scores_s{SEEDS_DEFAULT[0]}_n0__s3_pos.json")
    smoke_disc, _ = rpe.score_words_sliding(
        ctx["model"], ctx["pos_waves"][:5], bias_pos0[:5], nm0, ctx["frontend"],
        ctx["phoneme_vocab"], ctx["char_vocab"], ctx["g2p"],
        seed_base=SEEDS_DEFAULT[0] + 31,
    )
    diffs = [
        abs(float(a[0]) - float(b[0]))
        for a, b in zip(smoke_disc, s3_pos["disc"][:5]) if len(a) and len(b)
    ]
    checks["p0_modea_checkpoint"] = {
        "disc_range_ok": bool(all(0.0 <= float(v[0]) <= 1.0 for v in smoke_disc if len(v))),
        "max_abs_diff_vs_s3_cache": round(max(diffs), 6) if diffs else None,
        "n_compared": len(diffs),
    }

    # P0.3: calibration infra -- iso/platt + target-FPR + ECE reproduce s3 ops
    fit = rpe.fit_calibration(c_disc, labels, [0.01, 0.05])
    s3_ops = load_json(PIVOT_RESULTS / "calibration_summary__s3.json")["pivot_cal_e2elen"]["operating_points"]
    checks["p0_calibration_infra"] = {
        "auc": fit["auc"],
        "ece_iso_cv5": fit["ece_iso_cv5"],
        "ece_platt_cv5": fit["ece_platt_cv5"],
        "operating_points": {
            str(a): {
                "threshold_raw": fit["operating_points"][str(a)]["threshold_raw"],
                "s3_threshold_raw": s3_ops[str(a)]["threshold_raw"],
                "tpr": fit["operating_points"][str(a)]["tpr"],
                "s3_tpr": s3_ops[str(a)]["tpr"],
            } for a in (0.01, 0.05)
        },
    }

    # skeleton diagnostic: alpha_gate grid re-verification (s3 selected 4.0)
    if args.alpha_gate is None:
        k = min(30, len(ctx["pos_items"]))
        ka = min(15, len(ctx["anti_items"]))
        alpha = rpe.select_alpha_gate(
            ctx["asr"], ctx["pos_waves"][:k], ctx["pos_items"][:k], ctx["pos_refs"][:k],
            ctx["anti_waves"][:ka], ctx["anti_items"][:ka], ctx["anti_refs"][:ka],
            ctx["vocab"])
        checks["alpha_gate_grid"] = {"selected": alpha, "s3_selected": ALPHA_GATE_DEFAULT}
    else:
        checks["alpha_gate_grid"] = {"selected": args.alpha_gate,
                                     "s3_selected": ALPHA_GATE_DEFAULT}

    ok = (
        all(v["pass"] for v in proto["fixed_protocol"].values())
        and proto["anti_side"]["refs_are_base_text"]
        and not proto["anti_side"]["any_item_has_hotword"]
        and checks["p0_car_baseline"]["car_smoke_scores_ok"]
        and checks["p0_modea_checkpoint"]["disc_range_ok"]
    )
    report["pass"] = bool(ok)
    save_json(V2_DIR / f"phase0_verification__{tag}.json", report)
    log(f"phase0 verification: pass={ok} -> phase0_verification__{tag}.json")
    return 0 if ok else 1


def stage_smoke(args: argparse.Namespace) -> int:
    """Run the P1.4 skeleton smoke test (injection effective, recall not hurt).

    Args:
        args: Parsed CLI args (limit_pos / limit_anti optional).

    Returns:
        Exit code (0 ok, 1 when the skeleton fails the smoke criteria).
    """
    from jepa_bias.eval.e2e_eval import hotword_recall_f1

    args.limit_pos = args.limit_pos or 12
    args.limit_anti = args.limit_anti or 8
    ctx = build_ctx(args, need_model=False)
    seed = SEEDS_DEFAULT[0]
    n = 5
    bias_pos, _bias_anti, _nm = bias_lists_for(seed, n, ctx)
    asr = ctx["asr"]
    hyps0, _ = asr.transcribe(ctx["pos_waves"][:args.limit_pos], batch_size=8)
    inj_boost = [list(bl) for bl in bias_pos]
    hyps1, _ = asr.transcribe(ctx["pos_waves"][:args.limit_pos], inj_boost,
                              alpha_gate=ALPHA_GATE_DEFAULT, batch_size=8)

    def _recalls(hyps: list) -> float:
        rs = []
        for it, ref, hyp in zip(ctx["pos_items"][:args.limit_pos],
                                ctx["pos_refs"][:args.limit_pos], hyps):
            occ = ([(it["word"], it["pos_span_s"][0], it["pos_span_s"][1])]
                   if it.get("word") else [])
            r, _p, _f = hotword_recall_f1(occ, ref, hyp, {it["word"]} if it.get("word") else set())
            rs.append(r)
        return float(np.mean(rs))

    r0, r1 = _recalls(hyps0), _recalls(hyps1)
    ok = bool(any(inj_boost) and r1 >= r0)
    report = {
        "n_items": args.limit_pos, "n_bias": n,
        "injection_nonempty": bool(any(inj_boost)),
        "recall_no_bias": round(r0, 4), "recall_always_boost": round(r1, 4),
        "pass": ok,
    }
    save_json(V2_DIR / f"smoke__{ctx['tag']}.json", report)
    log(f"smoke: {report}")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# stages: scoring / calibration / gate metrics
# ---------------------------------------------------------------------------

def stage_score(args: argparse.Namespace) -> int:
    """Compute (or reuse) e2e gate scores for the given seeds and N sweep.

    Args:
        args: Parsed CLI args (seeds, n_sweep).

    Returns:
        Exit code (0 ok).
    """
    ctx = build_ctx(args, need_asr=False)
    for seed in args.seeds:
        for n in args.n_sweep:
            get_e2e_scores(seed, n, "pos", ctx, reuse_s3=n in (0, 100))
            get_e2e_scores(seed, n, "anti", ctx, reuse_s3=n in (0, 100))
    return 0


def stage_calscore(args: argparse.Namespace) -> int:
    """Score the per-N utterance-level calibration splits (+ hybrid CAR pass).

    Args:
        args: Parsed CLI args (``--ns`` selects the calibration N values; the
            worker covering N=100 also computes the hybrid CAR pass).

    Returns:
        Exit code (0 ok).
    """
    ctx = build_ctx(args, need_asr=False)
    for n in args.ns:
        score_calibration_at_n(ctx, n)
    if 100 in args.ns:
        hybrid_blob(ctx)
    return 0


def _utt_ns_for(args: argparse.Namespace) -> tuple:
    """Return the utt-level calibration counts implied by the CLI sweep.

    Maps every N in ``args.n_sweep`` to its calibration candidate count (unseen
    N falls back to 100) and always includes 0 (the cached single-candidate
    split, needed for N=0 deployment).

    Args:
        args: Parsed CLI args.

    Returns:
        Sorted tuple of calibration counts to fit/resolve.
    """
    return tuple(sorted({n if n in UTT_CAL_NS else 100 for n in args.n_sweep} | {0}))


def stage_calibrate(args: argparse.Namespace) -> int:
    """Fit all gate calibrations and write the calibration report.

    Args:
        args: Parsed CLI args (target_fprs, n_sweep).

    Returns:
        Exit code (0 ok).
    """
    ctx = build_ctx(args, need_model=False, need_asr=False)
    gates = fit_all_gates(ctx, args.target_fprs, ns=_utt_ns_for(args))
    summary = {k: v for k, v in gates.items() if k != "_fit"}
    save_json(V2_DIR / f"calibration_v2__{ctx['tag']}.json", summary)
    log(f"calibration_v2 written: gates={sorted(summary)}")
    return 0


def stage_gate_eval(args: argparse.Namespace) -> int:
    """Compute the gate-level precision/false-accept metrics per gate x N.

    Args:
        args: Parsed CLI args (target_fprs).

    Returns:
        Exit code (0 ok).

    Raises:
        RuntimeError: When a required calibration cache is missing.
    """
    ctx = build_ctx(args, need_model=False, need_asr=False)
    ns = _utt_ns_for(args)
    gates = fit_all_gates(ctx, args.target_fprs, ns=ns)
    out: dict = {"meta": {"deploy_fpr": DEPLOY_FPR, "target_fprs": list(args.target_fprs)},
                 "gates": {}}
    hyb = hybrid_blob(ctx)
    classes = hyb.get("classes") or _hybrid_classes(ctx, len(hyb["disc"]))
    for name, which in (("jepa_word", "disc"), ("car_word", "car")):
        s = np.asarray([v for row in hyb[which] for v in row])
        lab = np.asarray([
            (1 if classes[i] == "present" else 0) if j == 0 else 0
            for i in range(len(hyb[which])) for j in range(len(hyb[which][i]))
        ])
        out["gates"][name] = _gate_summary(s, lab, gates[name], args.target_fprs,
                                           gates[name].get("reliability"))
    for n_cand in ns:
        key = f"utt_n{n_cand}"
        for gate_name in ("jepa", "car"):
            fit = gates["_fit"][key][gate_name]
            rows = gates["_fit"][key]["_rows_car" if gate_name == "car" else "_rows_disc"]
            lab = gates["_fit"][key]["_labels"]
            stat = _utt_rows(rows)
            fin = np.isfinite(stat)
            summary = _gate_summary(stat[fin], lab[fin], fit, args.target_fprs,
                                    gates[key].get("jepa_reliability") if gate_name == "jepa" else None)
            # Deployed-rule transparency (mirror of ZH gate-eval): record
            # the threshold actually deployed at DEPLOY_FPR -- identical
            # under the strict rule, rank fallback (+ honest overshoot)
            # when ceiling tie mass makes the strict rule infeasible.
            _dep_t, dep_meta = _utt_deploy_threshold(stat[fin], lab[fin], DEPLOY_FPR)
            summary["deploy_threshold"] = dep_meta
            out["gates"][f"{gate_name}_utt_n{n_cand}"] = summary
    save_json(V2_DIR / f"gate_metrics__{ctx['tag']}.json", out)
    _write_gate_csv(out, V2_DIR / f"gate_metrics__{ctx['tag']}.csv")
    log(f"gate metrics written -> gate_metrics__{ctx['tag']}.json/csv")
    return 0


def _gate_summary(scores: np.ndarray, labels: np.ndarray, fit: dict,
                  target_fprs: tuple, reliability: list | None) -> dict:
    """Summarize one gate's discrimination + calibration on a split.

    Args:
        scores: Raw gate scores.
        labels: 0/1 labels (1 = present).
        fit: Fitted calibration dict from :func:`rpe.fit_calibration`.
        target_fprs: Target FPRs whose operating points to include.
        reliability: Optional reliability-bin list to attach.

    Returns:
        JSON-serializable metrics dict (AUC, FPR@95%TPR, recall@FPR, ECEs,
        operating points, reliability bins).
    """
    out = {
        "n": int(len(scores)),
        "n_pos": int((labels == 1).sum()),
        "auc": round(roc_auc(scores, labels), 4),
        "fpr_at_95tpr": round(fpr_at_tpr(scores, labels, 0.95), 4),
        "ece_iso_cv5": fit.get("ece_iso_cv5"),
        "ece_platt_cv5": fit.get("ece_platt_cv5"),
        "operating_points": {},
    }
    for a in target_fprs:
        thr, tpr, fpr = pp.threshold_at_fpr(scores, labels, a)
        out["operating_points"][str(a)] = {
            "threshold_raw": round(float(thr), 6), "tpr": round(tpr, 4),
            "fpr": round(fpr, 4),
        }
    if reliability:
        out["reliability"] = reliability
    return out


def _write_gate_csv(out: dict, path: Path) -> None:
    """Write the gate-metrics dict as a tidy CSV (gate, metric, value).

    Args:
        out: Gate metrics dict from :func:`stage_gate_eval`.
        path: Destination CSV path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gate", "metric", "value"])
        for gate, d in out["gates"].items():
            for k, v in d.items():
                if isinstance(v, dict):
                    for k2, v2 in v.items():
                        if isinstance(v2, dict):
                            for k3, v3 in v2.items():
                                w.writerow([gate, f"{k}.{k2}.{k3}", v3])
                        else:
                            w.writerow([gate, f"{k}.{k2}", v2])
                elif not isinstance(v, list):
                    w.writerow([gate, k, v])


# ---------------------------------------------------------------------------
# analyze stage: merge + tables + figures + bootstrap + verdict
# ---------------------------------------------------------------------------

def _merge_results(args: argparse.Namespace) -> dict:
    """Merge the per-seed results files into one nested results dict.

    Args:
        args: Parsed CLI args (seeds, n_sweep, tag).

    Returns:
        Merged results dict with ``meta`` and ``seeds`` sections.

    Raises:
        FileNotFoundError: When a per-seed results file is missing.
    """
    tag = args.tag
    merged: dict = {"meta": None, "seeds": {}}
    for seed in args.seeds:
        path = V2_DIR / f"v2_results_s{seed}__{tag}.json"
        if not path.exists():
            raise FileNotFoundError(f"missing per-seed results: {path}")
        blob = load_json(path)
        if merged["meta"] is None:
            merged["meta"] = blob["meta"]
        merged["seeds"][str(seed)] = blob["seed_results"]
    merged["meta"]["seeds"] = [int(s) for s in args.seeds]
    return merged


def _write_tidy(results: dict, path: Path) -> None:
    """Flatten the nested results dict into a tidy (seed, n, arm, metric) CSV.

    Args:
        results: Nested results dict (seeds -> n -> arm -> block).
        path: Destination CSV path.
    """
    skip = {"method", "per_item", "n_pos", "n_anti", "band_stats", "utt_detect",
            "pos_offset_diag"}
    rows = []
    for seed_s, n_block in results.get("seeds", {}).items():
        for n_s, arms in n_block.items():
            for arm, block in arms.items():
                for k, v in block.items():
                    if k in skip or isinstance(v, (dict, list)):
                        continue
                    rows.append({"seed": seed_s, "n_bias": n_s, "arm": arm,
                                 "metric": k, "value": v})
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "n_bias", "arm", "metric", "value"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def stage_analyze(args: argparse.Namespace) -> int:
    """Merge per-seed results into summary tables, bootstrap CIs, figures, verdict.

    Args:
        args: Parsed CLI args.

    Returns:
        Exit code (0 ok).
    """
    tag = args.tag
    results = _merge_results(args)
    gm_path = V2_DIR / f"gate_metrics__{tag}.json"
    gate_metrics = load_json(gm_path) if gm_path.exists() else None
    seeds = args.seeds
    n_sweep = sorted(set(args.n_sweep)
                     | {int(x) for x in results["meta"].get("n_sweep", [])})

    # ---- cross-seed mean+-std per (N, arm) --------------------------------
    summary: dict = {}
    for n in n_sweep:
        summary[str(n)] = {}
        for arm in ARMS:
            per_seed = [
                results["seeds"][str(s)][str(n)][arm]
                for s in seeds if str(n) in results["seeds"].get(str(s), {})
            ]
            if not per_seed:
                continue
            agg = {"n_seeds": len(per_seed)}
            for k in KEY_METRICS:
                vals = [b[k] for b in per_seed
                        if k in b and not isinstance(b[k], (dict, list)) and b[k] is not None]
                if vals:
                    agg[k] = {"mean": round(float(np.mean(vals)), 4),
                              "std": round(float(np.std(vals)), 4)}
            summary[str(n)][arm] = agg
    results["summary"] = summary

    # ---- paired bootstrap CIs (seed-averaged per-item series) --------------
    boot: dict = {}
    for n in n_sweep:
        boot[str(n)] = {}
        per_arm_items: dict = {}
        blocks_by_arm = {}
        for arm in ARMS:
            blocks = [results["seeds"][str(s)][str(n)][arm]
                      for s in seeds if str(n) in results["seeds"].get(str(s), {})]
            if blocks:
                blocks_by_arm[arm] = blocks
        for arm, blocks in blocks_by_arm.items():
            pi = blocks[0].get("per_item")
            if not pi:
                continue
            n_items = len(pi["recall"])
            per_arm_items[arm] = {}
            for metric in ("recall", "b_wer", "u_wer"):
                per_arm_items[arm][metric] = [
                    round(float(np.mean([b["per_item"][metric][i] for b in blocks])), 4)
                    for i in range(n_items)
                ]
            per_arm_items[arm]["_ed_pos"] = [
                float(np.mean([b["per_item"]["pos_ed"][i] for b in blocks]))
                for i in range(n_items)
            ]
            per_arm_items[arm]["_ref_pos"] = [
                float(np.mean([b["per_item"]["pos_ref_len"][i] for b in blocks]))
                for i in range(n_items)
            ]
            n_anti = len(blocks[0]["per_item"]["anti_ed"])
            per_arm_items[arm]["_ed_anti"] = [
                float(np.mean([b["per_item"]["anti_ed"][i] for b in blocks]))
                for i in range(n_anti)
            ]
            per_arm_items[arm]["_ref_anti"] = [
                float(np.mean([b["per_item"]["anti_ref_len"][i] for b in blocks]))
                for i in range(n_anti)
            ]
        for a_arm, b_arm in CONTRASTS:
            if a_arm not in per_arm_items or b_arm not in per_arm_items:
                continue
            key = f"{a_arm}__minus__{b_arm}"
            boot[str(n)][key] = {}
            for metric in ("recall", "b_wer", "u_wer"):
                if metric in per_arm_items[a_arm] and metric in per_arm_items[b_arm]:
                    boot[str(n)][key][metric] = paired_bootstrap_ci(
                        per_arm_items[a_arm][metric], per_arm_items[b_arm][metric], seed=n)
            boot[str(n)][key]["overall_wer"] = _pooled_wer_boot_split(
                per_arm_items[a_arm]["_ed_pos"], per_arm_items[a_arm]["_ref_pos"],
                per_arm_items[a_arm]["_ed_anti"], per_arm_items[a_arm]["_ref_anti"],
                per_arm_items[b_arm]["_ed_pos"], per_arm_items[b_arm]["_ref_pos"],
                per_arm_items[b_arm]["_ed_anti"], per_arm_items[b_arm]["_ref_anti"],
                seed=n)
    results["bootstrap"] = boot

    # ---- CAR top-K retrieval diagnostic ------------------------------------
    vocab = common.read_json(DATA_DIR / "vocab" / "vocab.json")
    pos_items_full = scoring.load_set("e2e_pos")[1]
    retrieval: dict = {}
    for n in n_sweep:
        k_pos, _ = subset_for(n, len(pos_items_full), 300)
        retrieval[str(n)] = {}
        for s in seeds:
            path = _cache_path(f"e2e_scores_s{s}_n{n}__{tag}_pos.json")
            if not path.exists():
                continue
            blob = load_json(path)
            # The cached scores were computed against effective_vocab(n) bias
            # lists (pool extended with rare_extra once n > base-pool size),
            # so rebuild them with the SAME pool -- using the raw vocab here
            # yields short lists at N=2000 and index out of range in
            # retrieval_recall_at_k (bl[j] with j up to len(row)-1).
            bl = build_bias_lists(pos_items_full[:k_pos], effective_vocab(vocab, n),
                                  n, seed=int(s))
            retrieval[str(n)][str(s)] = retrieval_recall_at_k(
                [np.asarray(r) for r in blob["car"]], bl,
                [it.get("word") for it in pos_items_full[:k_pos]])
    save_json(V2_DIR / f"bootstrap_ci__{tag}.json", boot)
    save_json(V2_DIR / f"retrieval_diag__{tag}.json", retrieval)
    save_json(V2_DIR / f"v2_results__{tag}.json", results)
    _write_tidy(results, V2_DIR / f"v2_results__{tag}_tidy.csv")

    # ---- figures + markdown -------------------------------------------------
    fig_dir = V2_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _make_figures(summary, gate_metrics, boot, retrieval, fig_dir, tag)
    md = _summary_markdown(results, summary, gate_metrics, boot, retrieval)
    (V2_DIR / f"v2_summary__{tag}.md").write_text(md, encoding="utf-8")
    log(f"analysis written -> v2_summary__{tag}.md")
    print(md)
    return 0


def _make_figures(summary: dict, gate_metrics: dict | None, boot: dict,
                  retrieval: dict, fig_dir: Path, tag: str) -> None:
    """Render the v2 figures (N-scaling, reliability, retrieval) as PNG.

    Args:
        summary: Cross-seed mean+-std summary.
        gate_metrics: Gate-level metrics dict (may be None).
        boot: Bootstrap CI dict (reserved for future figures).
        retrieval: CAR top-K retrieval diagnostic dict.
        fig_dir: Destination directory.
        tag: Run tag (filename suffix).
    """
    del boot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("matplotlib unavailable -- skipping figures")
        return

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ns = sorted(int(n) for n in summary)
    panels = (("hotword_recall", "Hotword recall"),
              ("anti_false_accept", "Anti-context false-accept"),
              ("u_wer", "U-WER (background)"),
              ("overall_wer", "Overall WER"))
    for ax, (metric, title) in zip(axes.ravel(), panels):
        for arm in ARMS:
            xs, ys = [], []
            for n in ns:
                v = summary.get(str(n), {}).get(arm, {}).get(metric)
                if v is not None:
                    xs.append(n)
                    ys.append(v["mean"])
            if xs:
                ax.plot(xs, ys, marker="o", label=arm)
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.set_xlabel("N (distractors per bias list)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    axes[0, 0].set_title("V2 core: gate comparison vs distractor count (mean over seeds)")
    fig.tight_layout()
    fig.savefig(fig_dir / f"v2_n_scaling__{tag}.png", dpi=140)
    plt.close(fig)

    if gate_metrics:
        gkeys = [k for k in gate_metrics.get("gates", {}) if gate_metrics["gates"][k]]
        prefer = [k for k in ("jepa_utt_n1000", "jepa_utt_n100", "jepa_utt_n0",
                              "jepa_word", "car_utt_n100", "car_word") if k in gkeys]
        panels_r = tuple((k, gate_metrics["gates"][k].get("title", k))
                         for k in (prefer or gkeys)[:3])
        if panels_r:
            fig_r, axes_r = plt.subplots(1, len(panels_r),
                                         figsize=(4.5 * len(panels_r), 4))
            axes_r = np.atleast_1d(axes_r)
            for ax, (key, title) in zip(axes_r, panels_r):
                d = gate_metrics["gates"][key]
                bins = d.get("reliability") or []
                ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
                if bins:
                    ax.plot([b["mean_p"] for b in bins], [b["frac_pos"] for b in bins],
                            "o-", label="isotonic-calibrated")
                ax.set_xlabel("mean predicted P(present)")
                ax.set_ylabel("empirical frequency")
                ax.set_title(f"{key}  (AUC {d.get('auc')})", fontsize=9)
                ax.legend(fontsize=7)
                ax.grid(alpha=0.3)
            fig_r.tight_layout()
            fig_r.savefig(fig_dir / f"v2_reliability__{tag}.png", dpi=140)
            plt.close(fig_r)

    if retrieval:
        fig_t, ax_t = plt.subplots(figsize=(6, 4))
        ks = list(K_GRID)
        for n_s, per_seed in sorted(retrieval.items(), key=lambda kv: int(kv[0])):
            ys = [float(np.mean([d[str(k)] for d in per_seed.values()
                                 if d.get(str(k)) is not None])) for k in ks]
            ax_t.plot(ks, ys, marker="o", label=f"N={n_s}")
        ax_t.set_xlabel("K (CAR top-K)")
        ax_t.set_ylabel("retrieval recall of the true word")
        ax_t.set_title("CAR top-K retrieval diagnostic (skeleton)")
        ax_t.legend()
        ax_t.grid(alpha=0.3)
        fig_t.tight_layout()
        fig_t.savefig(fig_dir / f"v2_retrieval__{tag}.png", dpi=140)
        plt.close(fig_t)


def _core_verdict_lines(summary: dict, gate_metrics: dict | None,
                        boot: dict) -> list:
    """Render the core-question verdict against the plan's primary criterion.

    Criterion (docs/V2_PRECISION_PLAN.md): the JEPA-calibrated gate beats the
    heuristic gate on precision/false-accept when FPR@95%TPR is lower or ROC
    AUC is >= +0.05 higher, ECE stays < 0.05, recall is preserved, and the
    gain survives N=1000.

    Args:
        summary: Cross-seed mean+-std summary keyed by N string.
        gate_metrics: Gate-level metrics dict (may be None).
        boot: Bootstrap CI dict keyed by N string.

    Returns:
        List of markdown lines (empty when inputs are insufficient).
    """
    lines = ["## Core verdict: JEPA-calibrated vs heuristic gate", ""]
    if not gate_metrics:
        lines.append("- (gate metrics not available yet)")
        return lines
    gates = gate_metrics.get("gates", {})
    pairs = (("jepa_utt", "car_utt"), ("jepa_word", "car_word"))
    any_cmp = False
    for j_name, h_name in pairs:
        j_keys = [k for k in gates if k.startswith(j_name)]
        h_keys = [k for k in gates if k.startswith(h_name)]
        for jk in sorted(j_keys):
            hk = next((h for h in sorted(h_keys) if h.endswith(jk[len(j_name):])), None)
            if hk is None:
                continue
            any_cmp = True
            j, h = gates[jk], gates[hk]
            dauc = (j.get("auc") or 0) - (h.get("auc") or 0)
            dfpr = (h.get("fpr_at_95tpr") or 1) - (j.get("fpr_at_95tpr") or 1)
            ece = j.get("ece_iso_cv5")
            win_auc = dauc >= 0.05
            win_fpr = dfpr > 0
            ece_ok = ece is not None and ece < 0.05
            lines.append(
                f"- {jk} vs {hk}: ΔAUC {dauc:+.4f} ({'WIN' if win_auc else 'no'}), "
                f"ΔFPR@95TPR {dfpr:+.4f} ({'WIN' if win_fpr else 'no'}), "
                f"ECE(iso) {ece} ({'OK' if ece_ok else 'FAIL'} <0.05)")
    # e2e level: recall preserved + false-accept at N=1000 if present
    for n_s in sorted(summary, key=int):
        b = boot.get(n_s, {}).get("jepa_utt_gate__minus__car_utt_gate", {})
        rc = b.get("recall", {})
        if rc.get("ci95") and rc["ci95"][0] is not None:
            lines.append(
                f"- e2e N={n_s}: Δrecall (jepa_utt - car_utt) {rc['diff_mean']:+.4f} "
                f"CI [{rc['ci95'][0]:+.4f}, {rc['ci95'][1]:+.4f}]"
                + (" (preserved)" if rc["ci95"][0] >= -0.02 else " (RECALL LOSS)"))
        j = summary[n_s].get("jepa_utt_gate", {}).get("hotword_recall")
        ab = summary[n_s].get("always_boost", {}).get("hotword_recall")
        ng = summary[n_s].get("no_gate", {}).get("hotword_recall")
        if j and ab and ng and ab["mean"] > 0:
            lines.append(
                f"- e2e N={n_s}: jepa_utt recall {j['mean']:.4f} = "
                f"{100 * j['mean'] / ab['mean']:.1f}% of always-boost ceiling "
                f"({ab['mean']:.4f}), +{j['mean'] - ng['mean']:.4f} over no-gate "
                f"({ng['mean']:.4f})")
    if n1000 := summary.get("1000"):
        j = n1000.get("jepa_utt_gate", {}).get("anti_false_accept")
        h = n1000.get("car_utt_gate", {}).get("anti_false_accept")
        if j and h:
            lines.append(
                f"- N=1000 anti false-accept: jepa_utt {j['mean']:.4f} vs "
                f"car_utt {h['mean']:.4f} ({'survives' if j['mean'] <= h['mean'] else 'REGRESSION'})")
    if not any_cmp:
        lines.append("- (no comparable gate pairs yet)")
    lines.append("")
    return lines


def _summary_markdown(results: dict, summary: dict, gate_metrics: dict | None,
                      boot: dict, retrieval: dict) -> str:
    """Render the markdown summary (headline tables + bootstrap + diagnostics).

    Args:
        results: Full merged results dict (meta).
        summary: Cross-seed mean+-std summary.
        gate_metrics: Gate-level metrics dict (may be None).
        boot: Bootstrap CI dict.
        retrieval: CAR top-K retrieval diagnostic.

    Returns:
        Markdown string.
    """
    lines = ["# V2.0 core experiment summary", ""]
    meta = results["meta"]
    seed_list = results.get("seeds")
    seeds_str = (", ".join(sorted(seed_list))
                 if isinstance(seed_list, dict) and seed_list else meta.get("seed"))
    lines.append(f"- seeds: {seeds_str}, N sweep: {meta['n_sweep']}")
    lines.append(f"- deploy target FPR: {meta['deploy_fpr']}, alpha_gate: {meta['alpha_gate']}")
    lines.append(f"- subsets (pos/anti): {meta['subsets']}")
    lines.append("")
    lines.append("| N | arm | " + " | ".join(KEY_METRICS) + " |")
    lines.append("|---|---|" + "---|" * len(KEY_METRICS))
    for n_s in sorted(summary, key=int):
        for arm in ARMS:
            agg = summary[n_s].get(arm)
            if not agg:
                continue
            cells = []
            for m in KEY_METRICS:
                v = agg.get(m)
                cells.append(f"{v['mean']:.3f}±{v['std']:.3f}" if v else "—")
            lines.append(f"| {n_s} | {arm} | " + " | ".join(cells) + " |")
    lines.append("")
    if gate_metrics:
        lines += [
            "## Gate-level discrimination + calibration (calibration splits)", "",
            "| gate | AUC | FPR@95%TPR | ECE(iso,CV5) | ECE(platt,CV5) | recall@FPR1% | recall@FPR5% |",
            "|---|---|---|---|---|---|---|"]
        for gate, d in gate_metrics["gates"].items():
            op = d.get("operating_points", {})
            r1 = op.get("0.01", {}).get("tpr")
            r5 = op.get("0.05", {}).get("tpr")
            lines.append(f"| {gate} | {d.get('auc')} | {d.get('fpr_at_95tpr')} | "
                         f"{d.get('ece_iso_cv5')} | {d.get('ece_platt_cv5')} | {r1} | {r5} |")
        lines.append("")
    lines += ["## Paired bootstrap (95% CI of mean per-item difference, seed-averaged)", ""]
    for n_s in sorted(boot, key=int):
        for key, mets in boot[n_s].items():
            for metric, ci in mets.items():
                if isinstance(ci, dict) and ci.get("ci95", [None])[0] is not None:
                    lines.append(f"- N={n_s} {key} / {metric}: "
                                 f"Δ={ci['diff_mean']:+.4f} CI [{ci['ci95'][0]:+.4f}, {ci['ci95'][1]:+.4f}]")
    lines.append("")
    lines += _core_verdict_lines(summary, gate_metrics, boot)
    if retrieval:
        lines += ["## CAR top-K retrieval recall (skeleton diagnostic, mean over seeds)", ""]
        for n_s in sorted(retrieval, key=int):
            per_seed = retrieval[n_s]
            if not per_seed:
                continue
            means = {k: round(float(np.mean(
                [d[str(k)] for d in per_seed.values() if d.get(str(k)) is not None])), 4)
                for k in K_GRID}
            lines.append(f"- N={n_s}: " + ", ".join(f"R@{k}={v}" for k, v in means.items()))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    """Parse args and dispatch the requested v2 stages.

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all",
                        choices=["verify", "calscore", "score", "b0", "calibrate",
                                 "smoke", "e2e", "gate-eval", "analyze", "all"])
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS_DEFAULT))
    parser.add_argument("--n-sweep", default=",".join(str(n) for n in N_SWEEP_DEFAULT))
    parser.add_argument("--ns", default="100,500,1000",
                        help="calibration candidate counts for --stage calscore")
    parser.add_argument("--target-fprs", default="0.01,0.05")
    parser.add_argument("--alpha-gate", type=float, default=None,
                        help="fixed fusion bias (default: re-verify the s3 grid pick)")
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--limit-pos", type=int, default=None)
    parser.add_argument("--limit-anti", type=int, default=None)
    parser.add_argument("--tag", default="v2")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    args.seeds = [int(s) for s in args.seeds.split(",") if s]
    args.n_sweep = [int(s) for s in args.n_sweep.split(",") if s]
    args.ns = [int(s) for s in args.ns.split(",") if s]
    args.target_fprs = tuple(float(s) for s in args.target_fprs.split(",") if s)
    if args.quick:
        args.n_sweep = [5]
        args.ns = [20]
        args.limit_pos = args.limit_pos or 20
        args.limit_anti = args.limit_anti or 15

    stages = {
        "verify": stage_verify, "calscore": stage_calscore, "score": stage_score,
        "b0": stage_b0, "calibrate": stage_calibrate, "smoke": stage_smoke,
        "e2e": stage_e2e, "gate-eval": stage_gate_eval, "analyze": stage_analyze,
    }
    if args.stage == "all":
        rc = 0
        chain = ("verify", "calscore", "score", "b0", "calibrate", "smoke",
                 "gate-eval")
        for name in chain:
            log(f"=== stage {name} ===")
            rc |= stages[name](args)
            if rc:
                break
        if rc == 0:
            log("=== stage e2e (per seed) ===")
            for seed in args.seeds:
                args.seeds = [seed]
                rc |= stage_e2e(args)
                if rc:
                    break
        if rc == 0:
            log("=== stage analyze ===")
            rc |= stage_analyze(args)
        return rc
    return stages[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())