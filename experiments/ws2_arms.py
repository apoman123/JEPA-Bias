"""WS2 (unified-harness baseline comparison) Tier-1 arm implementations.

NOTE ON NAMING (baseline audit §5 P0 relabel, WS-C C1): the internal arm
KEYS below are frozen (result artifacts/JSON key on them); their DISPLAY
names in report tables / paper text are:
  - ``lm_shallow_fusion`` -> "LM-weighted static hotword boosting (ungated)"
  - ``ctc_ws_gate``       -> "off-the-shelf CTC spotter-score gate
    (CTC-WS-inspired)"
Neither arm is the vendor implementation, and neither supports a
"beats <paper method>" claim (audit §2.1/§2.2):

- ``lm_shallow_fusion`` (display: LM-weighted static hotword boosting,
  ungated): per-word boost magnitude = beta * relative character-LM weight,
  with the character LM estimated on LibriSpeech train-clean-100 transcripts.
  Beta is grid-selected by the same F1-minus-anti-FA criterion the harness
  used for alpha_gate. MANDATORY disclosures (audit §2.1/§3.2): beta=8.0 was
  selected AT THE GRID BOUNDARY on a subset whose anti_FA was degenerate
  (criterion collapsed to max-F1), and the arm injects at up to ~2x the
  magnitude of the other arms (beta=8.0*weight vs alpha=4.0) -- cross-arm
  comparisons are NOT operating-point-matched. Claim scope: the ungated
  boosting foil, NOT Zhao19/TurboBias/Harding23-style constrained boosting.
- ``ctc_ws_gate`` (display: off-the-shelf CTC spotter-score gate,
  CTC-WS-inspired): CTC word-spotting scores (blank-aware CTC Viterbi
  alignment likelihood over frame posteriors of a pretrained CTC ASR,
  length-normalized) gating the SAME injection path at the SAME target FPR
  as the CAR word gate (hybrid 21-candidate calibration split, raw-score
  quantile) -- an adapted spotter-score-gate representative under the
  unified protocol, NOT Andrusenko24's context-graph + greedy-comparison
  system. MANDATORY scoping (audit §3.1): the pooled AUC ~0.50 is a GENUINE
  property of (off-the-shelf base-960h + TTS-inserted domain + pooled
  absolute-threshold protocol), not a misimplementation -- the per-row
  spoken-vs-random control AUC is 0.816 (mechanism verified sound); the
  pooled-vs-per-row gap is utterance-level score-scale swamping. Scope:
  EN-only (wav2vec2-base-960h is an English model).

- ``dvpa_conf_gate`` (display: confidence-activated phrase gate (DVPA,
  Lin et al. IS 2025), CTC-spotter adaptation): implements the paper's
  §2.3 confidence-activated decoding DECISION RULE -- phrase-level
  best-path CTC log-confidence with the §2.3 length-scaled threshold
  (fire iff P(path) > k_i * tau, equivalently logconf - log(k_i) >
  log(tau)) -- on off-the-shelf wav2vec2-base-960h frame posteriors,
  gating the SAME injection path at the SAME target FPR / hybrid
  21-candidate calibration split as ctc_ws_gate. MANDATORY scoping: the
  paper's TRAINED bias module (§2.1-2.2: context encoder + bias-aware
  module + extended V+n dynamic-vocabulary output + bias loss, TA
  labeling; base frozen, module optimized on 960h/1000h per §3.1) is NOT
  reproducible under the frozen-backbone hard clause -- the arm
  reproduces the inference-time activation mechanism only, with the
  bias-token-anchored span search (§2.3, j in [k_i-2, k_i+2]) subsumed
  by the global best-path maximum (no bias head exists to anchor spans)
  and tau calibrated at the harness target FPR (the paper tunes it on
  dev, publishes no value). The paper's reported numbers (-28.31%/-23.49%
  rel WER, -72.04%/-75.69% phrase WER) are THEIR protocol (trained bias
  module + their Wenet base + their bias lists) and NOT comparable
  (registry: the marker). Scope: EN-only (wav2vec2-base-960h is an
  English model); the ZH track is blocked on a Mandarin CTC posterior
  source (docs/DVPA_ARM_NOTES.md).

Also provides WS2 analysis helpers: the N=2000 distractor-pool
extension (rare_extra words, deterministic) and the exact McNemar
test (S2.5 significance, no scipy dependency).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from common import DATA_DIR, OUT_DIR, log

WS2_OUT_DIR = OUT_DIR / "ws2"
WS2_CACHE = WS2_OUT_DIR / "cache"

# The two Tier-1 rerun arms + their calibration artifacts (shared by
# run_ws2_sota.py and ws2_build_tables.py -- single source of truth).
ARMS_WS2 = ("lm_shallow_fusion", "ctc_ws_gate")
LM_BETA_PATH = WS2_OUT_DIR / "lm_beta.json"
CTC_HYB_PATH = WS2_OUT_DIR / "ctc_hybrid.json"

# DVPA arm (Dynamic Vocabulary Prediction & Activation; Lin, Huang, Ren,
# Yang, Xie, "Contextualized Automatic Speech Recognition with Dynamic
# Vocabulary Prediction and Activation", Proc. Interspeech 2025, pp.
# 3174-3178, doi:10.21437/Interspeech.2025-1785; arXiv:2505.23077):
# confidence-activated phrase gate implementing the paper's §2.3 decision
# rule (src/jepa_bias/integration/dyn_vocab.py::dvpa_*). Kept SEPARATE
# from ARMS_WS2 (the two frozen Tier-1 arm keys) so existing result
# artifacts/tables are untouched; ws2_build_tables merges both lists.
# MANDATORY scoping: the paper's TRAINED bias module (§2.1-2.2) is not
# reproducible under the frozen-backbone clause -- the arm reproduces the
# inference-time ACTIVATION mechanism on off-the-shelf CTC evidence;
# deviations D1-D3 documented in dyn_vocab.py + docs/DVPA_ARM_NOTES.md.
ARMS_DVPA = ("dvpa_conf_gate",)
DVPA_HYB_PATH = WS2_OUT_DIR / "dvpa_hybrid.json"

# CTC spotter model (pretrained English CTC ASR; Tier-1-style spotter
# signal, NOT the harness base model -- transcription stays frozen
# Whisper-large-v3 for every arm).
CTC_MODEL_DIRNAME = "wav2vec2-base-960h"

# LM training-text source: the rare5k conversion keeps the official
# LibriSpeech splits; train.100 = train-clean-100 transcripts.
LM_ARROW_GLOB = str(common.REPO_ROOT / "data" / "hf" /
                    "librispeech_rare5k" / "*.arrow")
LM_SPLIT = "train.100"

# Alphabet for the character LM / CTC spotter (the pool vocabulary is
# pure [a-z]; transcripts are lowercased and filtered to it).
LM_ALPHABET = "abcdefghijklmnopqrstuvwxyz'"
LM_ORDERS = (1, 2, 3, 4)
LM_INTERP_WEIGHT = 0.5  # geometric interpolation decay per order
LM_SMOOTH_ALPHA = 0.5   # add-alpha smoothing mass
LM_V = len(LM_ALPHABET)  # smoothing denominator alphabet size


# ---------------------------------------------------------------------------
# N=2000 distractor-pool extension (S2.5)
# ---------------------------------------------------------------------------

def rare_extra_words(vocab: dict) -> list[str]:
    """Deterministic Rare5k extension pool for bias lists larger than 1500.

    ``core`` (500) + ``distractors`` (1000) = 1500 words cannot fill an
    N=2000 bias list; ``distractor_sampling`` would silently cap the list.
    The extension is the full Rare5k ``rare_pool`` minus core/distractors
    (3359 words, same rarity band / same source protocol). Block words can
    never enter: blocks are verified pairwise-disjoint from rare_pool.

    Args:
        vocab: Vocab dict (core / distractors / rare_pool / blocks).

    Returns:
        Sorted list of extra pool words (deterministic across processes).

    Raises:
        ValueError: When a block word leaks into the extension pool (that
            would break the word-list isolation hard clause).
    """
    core = set(vocab["core"])
    distractors = set(vocab["distractors"])
    extra = sorted(set(vocab.get("rare_pool", [])) - core - distractors)
    block_words = set()
    for block in vocab.get("blocks", {}).values():
        block_words.update(block)
    leak = block_words & set(extra)
    if leak:
        raise ValueError(
            f"block words leaked into rare_extra pool: {sorted(leak)[:5]}")
    return extra


def extend_pool(vocab: dict) -> dict:
    """Return a copy of ``vocab`` whose distractor pool includes rare_extra.

    Only the bias-list / calibration candidate pool changes; every other
    vocab field (core, blocks, nm_map, stats) is carried over untouched.

    Args:
        vocab: Original vocab dict.

    Returns:
        New vocab dict with ``distractors`` = core-pool distractors +
        rare_extra (sorted union, deduplicated, deterministic order).
    """
    extra = rare_extra_words(vocab)
    combined = list(vocab["distractors"]) + extra
    # dedupe preserving order (rare_extra is already disjoint by
    # construction; dedupe is a belt-and-braces guard)
    seen: set[str] = set()
    deduped: list[str] = []
    for w in combined:
        if w not in seen:
            seen.add(w)
            deduped.append(w)
    out = dict(vocab)
    out["distractors"] = deduped
    return out


# ---------------------------------------------------------------------------
# Character n-gram LM over train transcripts (LM-SF arm prior)
# ---------------------------------------------------------------------------

def _arrow_train_texts(arrow_glob: str = LM_ARROW_GLOB,
                       split: str = LM_SPLIT) -> list[str]:
    """Stream the ``text`` column of the arrow shards for one split.

    Args:
        arrow_glob: Glob of the rare5k arrow shards.
        split: Split label to keep (``train.100`` = train-clean-100).

    Returns:
        List of transcript strings.
    """
    import glob as _glob

    import pyarrow as pa
    import pyarrow.ipc as ipc

    texts: list[str] = []
    for path in sorted(_glob.glob(arrow_glob)):
        with pa.memory_map(path) as src:
            try:
                # HF datasets writes stream-format arrow files
                reader = ipc.open_stream(src)
                batches = _iter_stream(reader)
            except Exception:  # noqa: BLE001 - file-format fallback
                src.seek(0)
                fr = ipc.open_file(src)
                batches = (fr.get_batch(i) for i in range(fr.num_batches))
            for batch in batches:
                if "split" not in batch.schema.names:
                    continue
                splits = batch.column("split").to_pylist()
                row_texts = batch.column("text").to_pylist()
                texts.extend(t for t, s in zip(row_texts, splits) if s == split)
    return texts


def _iter_stream(reader):
    """Yield batches from a pyarrow stream reader until exhausted.

    Args:
        reader: pa.ipc.RecordBatchStreamReader.

    Yields:
        Record batches (StopIteration ends the generator).
    """
    while True:
        try:
            batch = reader.read_next_batch()
        except StopIteration:
            return
        if batch is None:  # pyarrow stream readers signal EOF with None
            return
        yield batch


def _filter_chars(text: str) -> str:
    """Lowercase and keep only LM-alphabet characters."""
    return "".join(c for c in text.lower() if c in LM_ALPHABET)


def build_lm_counts(texts: list[str]) -> tuple[dict[int, dict], dict[int, int]]:
    """Count character n-grams (orders 1..4) over the texts.

    Each utterance becomes ``^^^ + chars + $`` so word-initial histories
    see boundary symbols. Returns per-order gram-count dicts and per-order
    total counts (for the unigram denominator).

    Args:
        texts: Raw transcript strings.

    Returns:
        Tuple (counts, totals): counts[order][gram] = count for grams of
        length ``order`` (gram string includes the predicted final char);
        totals[order] = sum of counts[order].values().
    """
    counts: dict[int, dict] = {k: {} for k in LM_ORDERS}
    totals: dict[int, int] = {}
    pad = "^" * (max(LM_ORDERS) - 1)
    for text in texts:
        chars = _filter_chars(text)
        if not chars:
            continue
        stream = pad + chars + "$"
        for order in LM_ORDERS:
            bucket = counts[order]
            for i in range(order - 1, len(stream)):
                key = stream[i - order + 1 : i + 1]
                bucket[key] = bucket.get(key, 0) + 1
    for order in LM_ORDERS:
        totals[order] = sum(counts[order].values())
    return counts, totals


def lm_score_word(counts: dict[int, dict], totals: dict[int, int],
                  word: str) -> float:
    """Mean per-character log2-probability of ``word`` under the LM.

    Interpolated (Jelinek-Mercer) estimate over orders 1..4 with
    geometrically decaying weights and add-alpha smoothing; boundaries
    ``^`` frame the word. The mean (not the sum) keeps scores comparable
    across word lengths.

    Args:
        counts: Per-order n-gram counts from :func:`build_lm_counts`.
        totals: Per-order total counts from :func:`build_lm_counts`.
        word: Lowercase alphabetic word.

    Returns:
        Mean log2-probability per character (finite for any input).
    """
    chars = _filter_chars(word)
    if not chars:
        return -20.0
    pad = "^" * (max(LM_ORDERS) - 1)
    stream = pad + chars
    weights = [LM_INTERP_WEIGHT ** (k - 1) for k in LM_ORDERS]
    wsum = sum(weights)
    total = 0.0
    for i, c in enumerate(chars):
        pos = len(pad) + i  # index of c inside stream
        logp = 0.0
        for k, w in zip(LM_ORDERS, weights):
            hist = stream[pos - k + 1 : pos]  # k-1 chars (may include ^)
            gram = hist + c                    # k chars
            if k == 1:
                denom = totals[1] + LM_SMOOTH_ALPHA * LM_V
                num = counts[1].get(c, 0) + LM_SMOOTH_ALPHA
            else:
                ctx_count = counts[k - 1].get(hist, 0)
                denom = ctx_count + LM_SMOOTH_ALPHA * LM_V
                num = counts[k].get(gram, 0) + LM_SMOOTH_ALPHA
            logp += w * math.log2(max(num / denom, 1e-12))
        total += logp / wsum
    return total / len(chars)


def load_or_build_lm_scores(cache_path: Path | None = None,
                            force: bool = False) -> dict[str, float]:
    """Load cached word LM scores, building them from train transcripts once.

    Scores every word of the bias-list pool (core + distractors +
    rare_extra), so any bias list can be weighted. Cached as JSON under
    ``outputs/experiments/ws2/``.

    Args:
        cache_path: Override destination (default: ws2 lm_word_scores.json).
        force: Rebuild even when the cache exists.

    Returns:
        Dict word -> mean log2-probability per character.
    """
    cache_path = Path(cache_path or WS2_OUT_DIR / "lm_word_scores.json")
    if cache_path.exists() and not force:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    vocab = common.read_json(DATA_DIR / "vocab" / "vocab.json")
    words = sorted(
        set(vocab["core"]) | set(vocab["distractors"])
        | set(rare_extra_words(vocab))
    )
    log(f"lm: building character LM from {LM_SPLIT} transcripts...")
    texts = _arrow_train_texts()
    counts, totals = build_lm_counts(texts)
    log(f"lm: {len(texts)} train texts; scoring {len(words)} words...")
    scores = {w: round(lm_score_word(counts, totals, w), 6) for w in words}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(scores), encoding="utf-8")
    tmp.replace(cache_path)
    log(f"lm: cached -> {cache_path}")
    return scores


def lm_rel_weights(words: list[str], lm_scores: dict[str, float],
                   floor: float = 0.05) -> dict[str, float]:
    """Per-list LM prior weights in (0, 1] relative to the list maximum.

    P(w) proportional to 2**score(w) (score = mean log2-prob per char);
    the weight is P(w)/max_list P(w), floored so every listed word keeps
    a nonzero boost.

    Args:
        words: The item's bias-list words.
        lm_scores: Word -> mean log2-probability per character.
        floor: Minimum relative weight.

    Returns:
        Dict word -> relative weight in [floor, 1.0].
    """
    probs = {w: 2.0 ** lm_scores.get(w, -20.0) for w in words}
    p_max = max(probs.values()) if probs else 1.0
    if p_max <= 0:
        return {w: 1.0 for w in words}
    return {w: max(probs[w] / p_max, floor) for w in words}


def select_beta(asr, pos_waves, pos_items, pos_refs, anti_waves, anti_items,
                anti_refs, vocab, lm_scores, grid=(1.0, 2.0, 4.0, 8.0),
                n_bias: int = 10, seed: int = 31) -> float:
    """Grid-select the LM-boost magnitude on a subset (same criterion as alpha).

    Criterion mirrors ``select_alpha_gate``: positive-set hotword F1 minus
    anti-set false-accept rate, then F1 as tie-break. Uses the weighted
    bias-matrix path (``word_weights``) through the standard transcribe.

    Args:
        asr: WhisperASR instance.
        pos_waves/pos_items/pos_refs: Positive subset (first ~30 items).
        anti_waves/anti_items/anti_refs: Anti subset (first ~15 items).
        vocab: Vocab dict.
        lm_scores: Word -> LM score (for relative weights).
        grid: Beta candidates.
        n_bias: Bias-list size for the selection pass.
        seed: Bias-list sampling seed.

    Returns:
        Selected beta.
    """
    from run_e2e import build_bias_lists
    from run_pivot_e2e import evaluate_block

    bias_pos = build_bias_lists(pos_items, vocab, n_bias, seed=seed)
    bias_anti = build_bias_lists(anti_items, vocab, n_bias, seed=seed + 1)
    best = None
    for beta in grid:
        # per-LIST relative weights (max-normalized within each item's list)
        ww_pos = [lm_rel_weights(bl, lm_scores) for bl in bias_pos]
        ww_anti = [lm_rel_weights(bl, lm_scores) for bl in bias_anti]
        hyps_pos, _ = asr.transcribe(
            pos_waves, bias_pos, alpha_gate=beta, batch_size=8,
            word_weights_per_item=ww_pos)
        hyps_anti, _ = asr.transcribe(
            anti_waves, bias_anti, alpha_gate=beta, batch_size=8,
            word_weights_per_item=ww_anti)
        m_pos = evaluate_block("grid", pos_refs, hyps_pos, pos_items, bias_pos,
                               None, [], [], [], [], None)
        m_anti = evaluate_block("grid", [], [], [], [], None, anti_refs,
                                hyps_anti, anti_items, bias_anti, None)
        key = (m_pos["hotword_f1"] - m_anti["anti_false_accept"],
               m_pos["hotword_f1"])
        log(f"beta grid: beta={beta} F1={m_pos['hotword_f1']} "
            f"anti_fa={m_anti['anti_false_accept']}")
        if best is None or key > best[0]:
            best = (key, beta)
    return float(best[1])


# ---------------------------------------------------------------------------
# CTC-WS arm: CTC word-spotting scores (S2.1)
# ---------------------------------------------------------------------------

_CTC_CACHE: dict = {}


def load_ctc(model_dir: str | Path | None = None, device: str = "cuda"):
    """Load (and memoize) the pretrained CTC ASR spotter + processor.

    Args:
        model_dir: Local snapshot dir (default: models/wav2vec2-base-960h).
        device: Torch device string.

    Returns:
        Tuple (model, processor).

    Raises:
        RuntimeError: When the model snapshot is missing (download first).
    """
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    model_dir = Path(model_dir or common.REPO_ROOT / "models" / CTC_MODEL_DIRNAME)
    key = (str(model_dir), device)
    if key in _CTC_CACHE:
        return _CTC_CACHE[key]
    if not (model_dir / "config.json").exists():
        raise RuntimeError(f"CTC spotter model missing: {model_dir}")
    processor = Wav2Vec2Processor.from_pretrained(str(model_dir))
    model = Wav2Vec2ForCTC.from_pretrained(str(model_dir), torch_dtype=torch.float16)
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _CTC_CACHE[key] = (model, processor)
    log(f"ctc spotter loaded: {model_dir} ({device})")
    return model, processor


def resolve_blank_id(processor) -> int:
    """Resolve the CTC blank-token id for the spotter processor.

    Preference order: ``<pad>`` (fairseq-converted wav2vec2 convention),
    then ``|``, then id 0. The choice is logged so runs record it.

    Args:
        processor: Wav2Vec2Processor.

    Returns:
        Blank token id.
    """
    tok = processor.tokenizer
    for candidate in ("<pad>", "|"):
        tid = tok.convert_tokens_to_ids(candidate)
        if tid is not None and tid != getattr(tok, "unk_token_id", None):
            log(f"ctc blank id: {candidate} -> {tid}")
            return int(tid)
    log("ctc blank id: fallback 0")
    return 0


def _word_char_ids(processor, words: list[str]):
    """Map words to CTC char-id rows (padded) + length mask.

    The 960h tokenizer vocabulary is UPPERCASE ('A'..'Z' + "'"), while
    the bias pool is lowercase -- characters are uppercased before the
    vocab lookup (an unmapped char would silently become the blank id).

    Args:
        processor: Wav2Vec2Processor (tokenizer for char mapping).
        words: Candidate words.

    Returns:
        Tuple (char_ids (n, L) int64 with 0-pad, lens (n,) int64).
    """
    tok = processor.tokenizer
    vocab = tok.get_vocab()
    rows = []
    for w in words:
        ids = [vocab.get(c.upper(), vocab.get(c, 0)) for c in w]
        rows.append(ids if ids else [0])
    lens = np.asarray([len(r) for r in rows], dtype=np.int64)
    width = max(len(r) for r in rows) if rows else 1
    char_ids = np.zeros((len(rows), width), dtype=np.int64)
    for i, r in enumerate(rows):
        char_ids[i, : len(r)] = r
    return char_ids, lens


def ctc_alignment_scores(logp: np.ndarray, char_ids: np.ndarray,
                         lens: np.ndarray, blank_id: int) -> np.ndarray:
    """Vectorized CTC Viterbi alignment score per word (blank-aware).

    States per frame t: ``B[t, l]`` (blank emitted, l chars done) and
    ``E[t, l]`` (char c_l emitted at t). Recurrences:
    ``B[t,l] = logP(blank|t) + max(B[t-1,l], E[t-1,l])``;
    ``E[t,l] = logP(c_l|t) + max(B[t-1,l-1], E[t-1,l-1] if c_l != c_{l-1})``
    (adjacent identical chars would collapse under CTC, so the E->E step
    requires a character change). Score = max over t of the final-state
    value at l = len(word) (trailing blanks absorbed by B); the running
    max over frames is tracked so the score is the best-prefix alignment
    likelihood, per CTC-WS convention.

    Args:
        logp: (T, V) log-softmax frame posteriors.
        char_ids: (n, L) padded char-id matrix (0 = pad/ignore).
        lens: (n,) true word lengths.
        blank_id: CTC blank token id.

    Returns:
        (n,) raw alignment log-probabilities (finite; -1e9 floor).
    """
    neg_inf = -1e9
    n, width = char_ids.shape
    log_blank = logp[:, blank_id]
    B = np.full((n, width + 1), neg_inf, dtype=np.float64)
    E = np.full((n, width + 1), neg_inf, dtype=np.float64)
    B[:, 0] = 0.0
    best = np.full((n, width + 1), neg_inf, dtype=np.float64)
    # adjacency validity for the E->E transition at char l (0-based col j):
    # c_{j+1} != c_j; l=1 (col 0) has no previous char (B-only entry).
    prev = np.concatenate([np.zeros((n, 1), dtype=np.int64), char_ids[:, :-1]],
                          axis=1)
    adjacent_ok = char_ids != prev
    col_idx = np.arange(width)
    for t in range(logp.shape[0]):
        lb = log_blank[t]
        B_new = lb + np.maximum(B, E)
        char_logp = logp[t, char_ids]  # (n, width); padded ids gather id 0
        char_logp = np.where(col_idx[None, :] < lens[:, None],
                             char_logp, neg_inf)
        from_e = np.where(adjacent_ok, E[:, :width], neg_inf)
        E_new = np.full((n, width + 1), neg_inf, dtype=np.float64)
        E_new[:, 1:] = char_logp + np.maximum(B[:, :width], from_e)
        B, E = B_new, E_new
        best = np.maximum(best, np.maximum(B, E))
    scores = best[np.arange(n), lens]
    return np.maximum(scores, neg_inf)


def ctc_word_scores(model, processor, device: str, waves: list[np.ndarray],
                    words_per_item: list[list[str]],
                    length_norm: bool = True,
                    blank_id: int | None = None) -> list[np.ndarray]:
    """CTC spotter scores for every candidate word of every utterance.

    Args:
        model: Wav2Vec2ForCTC (eval, fp16 on cuda).
        processor: Wav2Vec2Processor.
        device: Torch device string.
        waves: Utterance waveforms (16 kHz float32).
        words_per_item: Per-utterance candidate word lists.
        length_norm: Divide the raw alignment log-prob by the word length
            (per-char mean) so scores are comparable across word lengths
            before the shared FPR-quantile threshold.
        blank_id: Override the resolved CTC blank id.

    Returns:
        Ragged list of per-item score arrays aligned with words_per_item.
    """
    import torch

    if blank_id is None:
        blank_id = resolve_blank_id(processor)
    out: list[np.ndarray] = []
    for wav, words in zip(waves, words_per_item):
        if not words:
            out.append(np.zeros(0))
            continue
        inputs = processor(audio=np.asarray(wav, dtype=np.float32),
                           sampling_rate=16000, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}
        with torch.inference_mode():
            logits = model(**inputs).logits[0].float()
        logp = torch.log_softmax(logits, dim=-1).cpu().numpy()
        char_ids, lens = _word_char_ids(processor, words)
        scores = ctc_alignment_scores(logp, char_ids, lens, blank_id)
        if length_norm:
            scores = scores / np.maximum(lens, 1)
        out.append(np.asarray(scores, dtype=np.float64))
    return out


# ---------------------------------------------------------------------------
# Exact McNemar test (S2.5 significance; no scipy on the server)
# ---------------------------------------------------------------------------

def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant-pair counts.

    p = 2 * sum_{k<=min(b,c)} C(b+c, k) * 0.5^(b+c), capped at 1.0.
    Exact binomial (math.comb) -- valid for the per-item counts here
    (n <= a few hundred); no scipy dependency.

    Args:
        b: Count of items where arm A fired and arm B did not.
        c: Count of items where arm B fired and arm A did not.

    Returns:
        Two-sided p-value in [0, 1].
    """
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    k_max = min(int(b), int(c))
    tail = sum(math.comb(n, k) for k in range(k_max + 1))
    p = 2.0 * tail / (2 ** n)
    return float(min(max(p, 0.0), 1.0))