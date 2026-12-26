"""CBCB (Yang et al., Interspeech 2024, yang24j) -- faithful baseline arm.

Paper: "Contextual Biasing with Confidence-based Homophone Detector for
Mandarin End-to-End Speech Recognition"
https://www.isca-archive.org/interspeech_2024/yang24j_interspeech.pdf

Method map (paper -> this module), verified against the paper text:

* Confidence-based homophone detector (paper §2, §3.1, Algorithm 1, Fig. 1a):
  the ASR output token sequence tp = {{y_1..y_N}, {c_1..c_N}} carries a
  per-token confidence c_i = exp(log softmax) (Eq. 2, §3.1: "c_i are
  exp(log softmax)"), plus the context list tcp = {z_1..z_K} (Eq. 3).
  For each context phrase the pinyin of the phrase and of a hypothesis
  section are extracted and compared (§3.1, Alg. 1 lines 2-6):

      sn = alpha * (1 - M / max(|tcp_k|, |tp_n|))          (Eq. 4)

  where M is the edit distance between the two pinyin (syllable) sequences
  and alpha is Mandarin-specific (§3.1, Eq. 5, values §4.2):

      alpha = alpha_high (0.9)   if only the tone differs
      alpha = alpha_low  (0.75)  if phoneme & tone differ

  A section whose sn exceeds SIMth (0.7, §4.2) is a candidate context
  (Alg. 1 lines 7-8, §3.1: "When sn exceeds the set similarity threshold,
  we consider this part of the tokens as candidate contexts").

* CV filter (§2 Eq. 1, §3.1 lines 8-10, §4.2, Table 3): for a candidate
  section, c_Hv = sigma / mu is the coefficient of variation of the
  confidence distribution of its tokens (Eq. 1 -- "a section [with a few
  misrecognized homophone characters] tends to have a higher CV").  The
  paper's general-case threshold is c_Tv, the CV of the WHOLE sequence's
  confidence distribution (§3.1: "the coefficient of variation cTv for the
  entire sequence's confidence distribution can be computed ... If it is
  greater, it further indicates that the candidate context is the target
  context"; §4.2: "we chose cTv as CVth for general cases"; Table 3 shows
  cTv beats fixed 0.2/0.5).  Replacement fires iff c_Hv > c_Tv.

* Replacement + threshold bookkeeping (Alg. 1 lines 10-11): the erroneous
  section is replaced by the context phrase (ReplaceWord), and the maximum
  acceptable similarity threshold smax is updated to the triggering sn
  ("the maximum acceptable similarity threshold for this match is updated",
  §3.1).  smax starts at SIMth (Alg. 1 line 1).

* Two-stage context filtering for large lists (§3.1, inspired by [19, 23]:
  "for a larger context list, performing homophone detection at this stage
  can be time-consuming ... we apply the same filtering method to homophone
  detection").  The paper does not specify the filter; this module uses an
  EXACT toneless-pinyin hash prefilter instead (see the build_index
  closure in cbc_detect_and_correct):
  under Eq. 4/5 with SIMth=0.7 a candidate necessarily has toneless pinyin
  edit distance 0 to the phrase for phrase lengths <= 15, so the hash
  prefilter drops no true candidate at our pool lengths (2-7 chars) --
  strictly better recall of candidates than an unspecified learned filter,
  same asymptotic cost class.

* Syllable bias model (§3.2, Fig. 1b): NOT reimplemented -- it is a TRAINED
  CPPN-style syllable-level deep bias model (context encoder / bias layer /
  context decoder, syllable CTC loss weight 0.3, bias loss weight 0.03,
  deep bias score 2.0, §4.2) whose purpose is to induce phonetically
  similar substitutions in the ASR output so the detector has errors to
  correct.  Training it on the harness backbone is out of scope; the paper's
  own ablation (Table 4) bounds its contribution: swapping the syllable
  bias model for a general bias model moves Test-Aishell1-Large
  CER 5.19 -> 5.30 and B-CER 6.77 -> 7.14 (~5% relative), while removing
  the homophone detector moves B-CER 6.77 -> 10.84 -- the detector is the
  dominant component and IS implemented faithfully here.  Documented as
  deviation #1 in the runner docstring.

* Cascaded shallow fusion (paper §4.3, Table 2 "SF + CBCB"): CBCB is a
  POST-decode corrector applied to the output of a (possibly bias-augmented)
  ASR model -- Fig. 1a: "The ASR model can be either augmented with a bias
  module or not".  The runner therefore offers:
    - arm ``cbcb``          : unbiased frozen-backbone first pass +
                              detection/correction (the paper's CBCB row
                              structure, minus the syllable bias model);
    - arm ``cbcb_cascade``  : correction cascaded on top of a bias-augmented
                              decode (the SF+CBCB cascade STRUCTURE).  The
                              paper's base is WFST shallow fusion with
                              context-graph score 6.0 (§4.2), which has no
                              FireRedASR-LLM equivalent; the runner uses
                              ``HotwordBoostProcessor`` (uniform logits
                              boost over bias-list subword ids -- the
                              harness's shallow-fusion mechanism family,
                              same as whisper_asr.HotwordBiasProcessor).
                              The 6.0 WFST score is not transferable to
                              Qwen2 logits, so the boost magnitude is a
                              harness-side hyperparameter (documented
                              deviation #2 in run_cbcb_zh.py).

Deviations / operationalizations of underspecified paper points (all
flagged for the faithfulness notes):
  1. Syllable bias model not reimplemented (trained component; Table-4
     ablation bounds its contribution -- see above).
  2. Backbone is the frozen harness backbone (FireRedASR-LLM-L on
     AISHELL-1), not the paper's Wenet conformer -- a unified-harness
     constraint shared by every comparison arm.
  3. Section proposal: Alg. 1's inner loop variable is underspecified
     ("tpn = ExtractPinyin(yn)" with Eq. 2 tokens).  Operationalized as
     sliding windows of L = len(phrase syllables) consecutive hypothesis
     tokens over the hypothesis (§3.2: "each character corresponds to one
     syllable"), scanned in order; the FIRST window passing both filters
     triggers the replacement for that phrase (singular "the phrase ... is
     replaced", §3.1), then the next phrase is processed against the
     updated hypothesis (Alg. 1 mutates tp via ReplaceWord).
  4. Global smax across phrases (Alg. 1 line 11 as written): after a
     replacement smax = sn, so later phrases need a strictly higher sn.
     Since sn <= 1.0 (exact pinyin match), an earlier exact-pinyin
     replacement (sn = 1.0) blocks all later matches -- faithful to the
     pseudocode; noted because it bounds replacements per utterance.
  5. CV threshold mode: default cTv (whole-sequence CV, §4.2 general
     case); fixed-CVth mode (Table 3's 0.2/0.5 rows) available via config
     for ablation.  cTv is computed ONCE on the original first-pass
     confidences (the "entire sequence's confidence distribution" is a
     property of the decoded output, §3.1).
  6. Replaced sections keep their ORIGINAL positional confidences (the
     paper does not define confidence for inserted characters); cTv is
     computed before any replacement.
  7. Per-token confidence for the BPE backbone (FireRedASR-LLM/Qwen2):
     generated subword tokens are expanded to tokenize_zh-granularity
     units (CJK chars individually, alnum runs merged+lowercased,
     punctuation dropped -- zh_lang.tokenize_zh's exact rule); every unit
     in a subword token inherits that token's softmax probability (alnum
     runs: mean of their chars' token probabilities).  The paper's AED
     decoder emits ~char-level tokens, so this is the closest faithful
     mapping; the zh harness metric boundary consumes the same unit lists.
  8. Pinyin readings: repo asset zh_lang.zh_g2p (pypinyin Style.TONE3,
     per-character default reading) -- consistent with the harness g2p;
     the paper does not discuss heteronyms.
  9. EN applicability: the CV filter and the detect-correct structure are
     language-agnostic, but Eq. 4/5 (tone-aware alpha), SIMth/alpha values
     and the syllable bias model are Mandarin-specific, and the paper
     validates on Mandarin only (§5: generality in other languages is
     future work).  The core here accepts an injectable phoneme function
     and a tone_aware flag so an EN adaptation is mechanically possible,
     but any EN run would use re-derived, non-paper hyperparameters -- an
     adaptation, NOT a faithful reproduction.  CBCB is a ZH-track baseline;
     no EN arm is run (see run_cbcb_zh.py docstring).

Arm display names (report/paper text; internal keys frozen per repo
convention -- see ws2_arms.py naming note):
  - ``cbcb``         -> "CBCB confidence-CV homophone detection + correction
    (Yang24, faithful detector; syllable-bias model not reimplemented)"
  - ``cbcb_cascade`` -> "CBCB correction cascaded on harness bias decode
    (Yang24 SF+CBCB structure; AFG base, deviation)"
"""

from __future__ import annotations

import math
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

import zh_lang
from jepa_bias.eval.e2e_eval import edit_distance

# ---------------------------------------------------------------------------
# Paper hyperparameters (§3.1 Eq. 5, §4.2)
# ---------------------------------------------------------------------------
ALPHA_HIGH = 0.9   # alpha when only the tone differs (§4.2)
ALPHA_LOW = 0.75   # alpha when phoneme & tone differ (§4.2)
SIM_TH = 0.7       # SIMth similarity threshold (§4.2)
# Largest phrase length for which the toneless-pinyin hash prefilter is
# EXACT under Eq. 4/5.  A non-toneless-equal candidate (toneless edit
# distance M_t >= 1) uses alpha_low, so its best case is M_t = 1:
#   sn <= alpha_low * (1 - 1/L) > SIM_TH  requires  L > alpha_low /
#   (alpha_low - SIM_TH).  With the paper values (0.75, 0.7) that bound is
#   15, so for L <= 15 every passing candidate is toneless-equal and the
#   hash prefilter drops nothing.  Computed (not hardcoded); +1e-9 absorbs
#   the float representation of the exact integer boundary.
_PREFILTER_EXACT_MAX_L = int(math.floor(
    ALPHA_LOW / (ALPHA_LOW - SIM_TH) + 1e-9))  # = 15 for paper values

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_TONE_RE = re.compile(r"\d+$")


@dataclass
class CbcbConfig:
    """CBCB detector hyperparameters (paper values are the defaults).

    Attributes:
        alpha_high: Eq. 5 scaling when only tones differ (§4.2: 0.9).
        alpha_low: Eq. 5 scaling when phonemes & tones differ (§4.2: 0.75).
        sim_th: SIMth candidate-context similarity threshold (§4.2: 0.7).
        cv_mode: "ctv" -> CVth = c_Tv, the whole-sequence confidence CV
            (§4.2 general case, Table 3 best row); "fixed" -> CVth = cv_th
            (Table 3's 0.2/0.5 rows, ablation only).
        cv_th: Fixed CV threshold when cv_mode == "fixed".
        tone_aware: Eq. 5 tone handling.  True = Mandarin (paper); False
            disables the tone-only/high-alpha branch (EN-adaptation mode;
            NOT paper-faithful -- see module docstring deviation #9).
    """

    alpha_high: float = ALPHA_HIGH
    alpha_low: float = ALPHA_LOW
    sim_th: float = SIM_TH
    cv_mode: str = "ctv"
    cv_th: float = 0.5
    tone_aware: bool = True


# ---------------------------------------------------------------------------
# Eq. 1 -- coefficient of variation
# ---------------------------------------------------------------------------

def coefficient_of_variation(confs: list[float] | tuple) -> float:
    """CV = sigma / mu of a confidence distribution (paper Eq. 1).

    Population std (ddof=0; the paper does not specify sample vs
    population -- documented choice).  Degenerate means (mu <= 0 or
    mu < 1e-12) and single-element inputs return 0.0 (conservative: a
    zero CV never exceeds any positive threshold, so no replacement
    fires -- "avoid loss of general performance", §2 abstract).

    Args:
        confs: Confidence values (exp(log softmax), in (0, 1]).

    Returns:
        CV >= 0.0 (0.0 for degenerate inputs).
    """
    vals = [float(c) for c in confs]
    if not vals:
        return 0.0
    mu = statistics.fmean(vals)
    if mu < 1e-12:
        return 0.0
    sigma = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return sigma / mu


# ---------------------------------------------------------------------------
# Eq. 4/5 -- pronunciation similarity
# ---------------------------------------------------------------------------

def _toneless(syl: str) -> str:
    """Strip the trailing tone digit from a TONE3 pinyin syllable."""
    return _TONE_RE.sub("", syl)


def pronounce_similarity(py_phrase: list[str], py_section: list[str],
                         cfg: CbcbConfig) -> tuple[float, str]:
    """Phonetic-match degree sn between a phrase and a hypothesis section.

    Implements Eq. 4 (sn = alpha * (1 - M / max lengths), M = edit distance
    between the pinyin SYLLABLE sequences) with the Eq. 5 Mandarin alpha:
    alpha_high when the two sequences differ only in tone (toneless
    sequences equal), alpha_low otherwise.  ``tone_aware=False`` skips the
    tone branch (EN-adaptation mode; alpha_low always).

    Exact-pinyin case (M = 0): the paper's prose fixes "When sn = 1, it
    means the pronunciation of the two sequences are identical" (§3.1,
    below Eq. 5), while Eq. 4 with Eq. 5 would give sn = alpha (< 1).  The
    prose is the only place the identical-pronunciation value is defined,
    so M = 0 returns sn = 1.0; Eq. 4/5 apply for M > 0.  This is
    behaviourally near-invariant: both 1.0 and alpha_high (0.9) exceed
    SIMth = 0.7, and the global smax update (Alg. 1 line 11) blocks all
    later matches under either value (sn <= 1.0, strict >).

    Args:
        py_phrase: Pinyin/phoneme sequence of the context phrase (Eq. 3).
        py_section: Pinyin/phoneme sequence of the hypothesis section.
        cfg: Hyperparameters (alpha values, tone_aware).

    Returns:
        Tuple (sn, kind) with kind in {"exact", "tone_only", "phoneme",
        "empty"} -- records WHICH branch fired (diagnostics).
    """
    if not py_phrase or not py_section:
        return 0.0, "empty"
    m = edit_distance(py_phrase, py_section)
    length = max(len(py_phrase), len(py_section))
    if m == 0:
        return 1.0, "exact"  # identical pronunciation (§3.1 prose)
    if cfg.tone_aware:
        toneless_equal = ([_toneless(s) for s in py_phrase]
                          == [_toneless(s) for s in py_section])
        alpha = cfg.alpha_high if toneless_equal else cfg.alpha_low
        kind = "tone_only" if toneless_equal else "phoneme"
    else:
        alpha = cfg.alpha_low
        kind = "phoneme"
    sn = alpha * (1.0 - m / length)
    return sn, kind


# ---------------------------------------------------------------------------
# Algorithm 1 -- detection + correction
# ---------------------------------------------------------------------------

def cbc_detect_and_correct(tokens: list[str], confs: list[float],
                           context_words: list[str], g2p,
                           cfg: CbcbConfig | None = None
                           ) -> tuple[list[str], dict]:
    """Faithful CBCB confidence-CV homophone detection + correction.

    Algorithm 1 (paper §3.1) over ONE utterance: for each context phrase
    (Eq. 3, in list order) scan same-length hypothesis windows in order
    (deviation #3 operationalization); score each window with Eq. 4/5;
    the first window with sn > smax gets the CV-filter decision
    (c_Hv > CVth, Eq. 1 + §4.2 cTv rule); on pass, ReplaceWord swaps the
    window tokens for the phrase characters and smax = sn (Alg. 1 line 11)
    before the next phrase sees the updated hypothesis.

    The input lists are NOT mutated; the corrected token list and a
    diagnostics log are returned.

    Args:
        tokens: Hypothesis token list (zh_lang.tokenize_zh granularity).
        confs: Per-token confidence (exp(log softmax), Eq. 2), aligned
            1:1 with ``tokens``.
        context_words: Context list tcp = {z_1..z_K} (the item's bias list).
        g2p: Phoneme/pinyin extractor (zh_lang.zh_g2p for Mandarin; any
            str -> list[str] callable otherwise).
        cfg: Detector config (default: paper values, cTv mode).

    Returns:
        Tuple (corrected_tokens, log) where log has keys ``n_replacements``,
        ``replacements`` (per-replacement dicts: phrase, span, sn, kind,
        c_hv, threshold), ``c_tv``, ``n_candidates``.
    """
    cfg = cfg or CbcbConfig()
    hyp = list(tokens)
    hconf = [float(c) for c in confs]
    n = len(hyp)
    if n == 0 or not context_words:
        return hyp, {"n_replacements": 0, "replacements": [],
                     "c_tv": 0.0, "n_candidates": 0}

    # c_Tv: CV of the ENTIRE sequence's confidence distribution (§3.1,
    # computed on the decoded output before any replacement -- deviation
    # #6).  Fixed-CVth ablation mode ignores it.
    c_tv = coefficient_of_variation(hconf)

    # Per-character pinyin cache (zh_g2p is per-character; the replaced
    # sections insert phrase characters, whose readings are cached too).
    py_cache: dict[str, list[str]] = {}
    word_cache: dict[str, list[str]] = {}

    def syllables(ch: str) -> list[str]:
        if ch not in py_cache:
            py_cache[ch] = list(g2p(ch))
        return py_cache[ch]

    def word_pinyin(word: str) -> list[str]:
        if word not in word_cache:
            word_cache[word] = list(g2p(word))
        return word_cache[word]

    def section_pinyin(start: int, length: int) -> list[str]:
        out: list[str] = []
        for ch in hyp[start:start + length]:
            out.extend(syllables(ch))
        return out

    log: dict = {"n_replacements": 0, "replacements": [],
                 "c_tv": round(c_tv, 6), "n_candidates": 0}
    smax = cfg.sim_th  # Alg. 1 line 1

    # Distinct context-word lengths to index (pool lengths are small --
    # 2-7 chars on the zh harness -- so indexing ONLY those lengths keeps
    # build_index O(n * |lengths| * L_max) instead of O(n^3); the full
    # length spectrum is never needed because every phrase query asks for
    # exactly its own length).
    needed_lengths: set[int] = set()
    for word in context_words:
        if word:
            needed_lengths.add(len(word_pinyin(word)))

    def build_index() -> dict[tuple, list[int]]:
        """(length, toneless-tuple) -> window starts over the CURRENT hyp.

        Only windows whose tokens are all single-syllable are indexed
        (alnum-run tokens cannot contribute a pinyin syllable), and only
        for the lengths present in the context list.  Rebuilt after every
        replacement so windows see the mutated hypothesis.
        """
        index: dict[tuple, list[int]] = {}
        syls = [syllables(ch) for ch in hyp]
        single = [len(s) == 1 for s in syls]
        for i in range(n):
            if not single[i]:
                continue
            for l in needed_lengths:
                if l > n - i or not all(single[i + j]
                                        for j in range(l)):
                    continue
                key = (l, tuple(_toneless(syls[i + j][0])
                                for j in range(l)))
                index.setdefault(key, []).append(i)
        return index

    index = build_index()

    for word in context_words:
        if not word:
            continue
        py_w = word_pinyin(word)
        length = len(py_w)
        # Windows are `length` consecutive hypothesis TOKENS; each token
        # contributes its full pinyin list (CJK: one syllable per char,
        # §3.2; alnum runs: lowercased chars).  Only all-single-syllable
        # windows are indexed, so token-count windows and syllable-count
        # pinyin stay consistent (the AISHELL hypothesis is CJK-dominated).
        if length == 0 or length > n:
            continue
        if len(word) != length:
            # ReplaceWord is length-preserving only when g2p emits exactly
            # one token per character (zh_lang.zh_g2p does).  A g2p with
            # multiple symbols per character (e.g. EN phonemes) would
            # desynchronize hconf/positions -- skip such words rather than
            # corrupt the hypothesis (ZH track never hits this).
            continue
        # Exactness of the index lookup (module docstring): for L <= 15 a
        # candidate MUST be toneless-equal, so the hash lookup loses
        # nothing; for L > 15 fall back to a full scan (still exact).
        if length <= _PREFILTER_EXACT_MAX_L:
            starts = index.get((length, tuple(_toneless(s) for s in py_w)),
                               [])
        else:
            starts = [i for i in range(0, n - length + 1)
                      if all(len(syllables(hyp[i + j])) == 1
                             for j in range(length))]
        for i in starts:
            py_h = section_pinyin(i, length)
            if len(py_h) != length:
                continue  # granularity mismatch (unreachable via index)
            sn, kind = pronounce_similarity(py_w, py_h, cfg)
            if sn <= smax:
                continue
            log["n_candidates"] += 1
            c_hv = coefficient_of_variation(hconf[i:i + length])
            thr = c_tv if cfg.cv_mode == "ctv" else cfg.cv_th
            if c_hv > thr:
                hyp[i:i + length] = list(word)
                smax = sn  # Alg. 1 line 11 (global across phrases)
                log["n_replacements"] += 1
                log["replacements"].append({
                    "phrase": word, "start": i, "length": length,
                    "sn": round(sn, 4), "kind": kind,
                    "c_hv": round(c_hv, 4), "threshold": round(thr, 4),
                })
                index = build_index()  # mutated hyp -> rebuild
                break  # one replacement per phrase (§3.1 singular)
    return hyp, log


# ---------------------------------------------------------------------------
# Confidence extraction -- FireRedASR-LLM (lazy torch import; CPU-safe)
# ---------------------------------------------------------------------------

def generate_with_scores(bb, feats, lengths, logits_processor=None,
                         repetition_penalty: float = 1.0,
                         max_new_tokens: int = 0):
    """Greedy decode mirroring ``FireRedBackbone.generate`` WITH scores.

    Duplicates the backbone's generate pipeline (encoder -> projector ->
    speech-pad zeroing -> input merge -> ``llm.generate``) but adds
    ``return_dict_in_generate=True, output_scores=True`` so per-token
    confidence c_i = softmax(logits)[token_i] (exp(log softmax), Eq. 2)
    can be extracted.  Kept separate from afgbias_firered.py to avoid
    touching a file under concurrent edit; the shared pad-zeroing fix is
    imported from there (single source of truth).

    Args:
        bb: FireRedBackbone instance (frozen).
        feats: Padded fbank features (from ``bb.fbank_waves``).
        lengths: Feature lengths.
        logits_processor: Optional logits processors (cascade arm).
        repetition_penalty: Decode repetition penalty (repo convention).
        max_new_tokens: 0 -> backbone default (speech-frame cap).

    Returns:
        Tuple (sequences, scores): sequences (B, T_gen) -- the GENERATED
        tokens ONLY, no prompt prefix: ``generate`` is called with
        ``inputs_embeds`` and WITHOUT ``input_ids``, so HF initialises the
        internal input_ids empty and the prompt is never part of the output
        (the same tensor FireRedBackbone.generate returns and the working
        AFG decode_batch consumes via batch_decode as-is). scores is the
        per-step tuple ((B, V), ...) aligned 1:1 with the generated steps.
    """
    import torch
    from afgbias_firered import _zero_speech_padding

    m = bb.model
    feats = feats.to(device=bb.device, dtype=bb.dtype)
    lengths = lengths.to(bb.device)
    enc_outs, enc_lengths, _ = m.encoder(feats, lengths)
    speech, speech_lens = m.encoder_projector(enc_outs, enc_lengths)
    _zero_speech_padding(speech, speech_lens)
    input_ids = torch.tensor([bb.prompt_ids] * feats.shape[0],
                             device=bb.device)
    attention_mask = torch.ones_like(input_ids)
    embeds = m.llm.get_input_embeddings()(input_ids)
    merged, amask, _ = m._merge_input_ids_with_speech_features(
        speech.to(embeds.dtype), embeds, input_ids, attention_mask,
        speech_lens=speech_lens)
    cap = max_new_tokens if max_new_tokens > 0 else speech.shape[1]
    out = m.llm.generate(
        inputs_embeds=merged, max_new_tokens=cap, num_beams=1,
        do_sample=False, min_length=0, top_p=1.0,
        repetition_penalty=repetition_penalty,
        length_penalty=1.0, temperature=1.0,
        bos_token_id=m.llm.config.bos_token_id,
        eos_token_id=m.llm.config.eos_token_id,
        pad_token_id=m.llm.config.pad_token_id,
        logits_processor=logits_processor,
        return_dict_in_generate=True, output_scores=True,
    )
    return out.sequences, out.scores


def _units_from_pieces(pieces: list[tuple[str, float]]
                       ) -> tuple[list[str], list[float]]:
    """Expand (token_text, token_confidence) pieces to zh metric units.

    EXACTLY mirrors ``zh_lang.tokenize_zh`` on the concatenated decoded
    text: tokenize_zh first strips ``zh_lang._DROP_RE`` characters
    (whitespace + punctuation) from the WHOLE string, then splits into
    CJK characters (one token each) and ASCII-alnum runs (merged,
    lowercased) -- so alnum runs span punctuation/stripped characters
    (``'a1!b2' -> ['a1b2']``).  Per-piece flushing would NOT reproduce
    this (verified: tokenize_zh('abc，def') == ['abcdef']), so pieces are
    flattened to (char, confidence) pairs first (dropping _DROP_RE
    characters), then the tokenize_zh split rule is applied to the flat
    sequence.  A multi-char alnum run inherits the MEAN of its chars'
    token probabilities (deviation #7); CJK characters keep their own
    token's probability.

    Args:
        pieces: Per-generated-token (decoded text, confidence).

    Returns:
        Tuple (units, unit_confidences) == tokenize_zh(concatenated text)
        granularity, with one confidence per unit.
    """
    flat: list[tuple[str, float]] = []
    for text, conf in pieces:
        for ch in text:
            if zh_lang._DROP_RE.match(ch):
                continue  # tokenize_zh stage 1: strip whitespace/punct
            flat.append((ch, float(conf)))

    units: list[str] = []
    uconf: list[float] = []
    run: list[str] = []
    run_confs: list[float] = []

    def flush_run() -> None:
        if run:
            units.append("".join(run).lower())
            uconf.append(statistics.fmean(run_confs))
            run.clear()
            run_confs.clear()

    for ch, conf in flat:
        if CJK_RE.match(ch):
            flush_run()  # tokenize_zh stage 2: CJK char = own token
            units.append(ch)
            uconf.append(conf)
        elif ch.isalnum():
            run.append(ch)
            run_confs.append(conf)
        else:
            flush_run()  # surviving non-CJK/non-alnum: flush, drop char
    flush_run()
    return units, uconf


def decode_waves_with_confidence(bb, waves: list, logits_processor=None,
                                 repetition_penalty: float = 1.0,
                                 return_text: bool = False
                                 ):
    """Decode waves on the frozen backbone, returning per-utterance
    (units, confidences) at tokenize_zh granularity.

    Confidence per generated token = softmax of that step's logits at the
    selected token (exp(log softmax), Eq. 2).  Steps after a row's first
    EOS/pad are ignored.  ``sequences`` from generate_with_scores holds the
    GENERATED tokens only (no prompt prefix -- ``generate`` receives
    ``inputs_embeds`` without ``input_ids``, so HF returns gen-only
    sequences; the working AFG decode_batch decodes the same tensor
    directly).  Subword-token confidences are expanded to units via
    :func:`_units_from_pieces` (deviation #7).

    Args:
        bb: FireRedBackbone instance.
        waves: 16 kHz float32 waveforms.
        logits_processor: Optional processors (cascade arm bias fusion).
        repetition_penalty: Decode repetition penalty.
        return_text: Also return the raw decoded string per utterance
            (smoke-stage granularity check against tokenize_zh).

    Returns:
        List of (unit list, confidence list[, raw text]) aligned with
        ``waves`` (triple only when ``return_text``).
    """
    import torch

    feats, lengths, _durs = bb.fbank_waves(waves)
    sequences, scores = generate_with_scores(
        bb, feats, lengths, logits_processor=logits_processor,
        repetition_penalty=repetition_penalty)
    eos_id = bb.model.llm.config.eos_token_id
    pad_id = bb.model.llm.config.pad_token_id
    tokenizer = bb.tokenizer
    out: list = []
    b = sequences.shape[0]
    # ``sequences`` holds the GENERATED tokens ONLY -- no prompt prefix:
    # generate_with_scores calls llm.generate with ``inputs_embeds`` and
    # WITHOUT ``input_ids``, so HF initialises the internal input_ids empty
    # (generation/utils.py _maybe_initialize_input_ids_for_generation) and
    # the prompt is never part of the output. The working AFG decode_batch
    # batch_decodes the very same tensor directly. The previous
    # ``sequences[r, prompt_len:]`` slice therefore dropped the first
    # prompt_len REAL hypothesis tokens -> empty hyps whenever the decode
    # was <= prompt_len tokens (391/400 eval rows, 4/4 smoke wavs) and
    # misaligned scores[t] with gen[t]. len(scores) == the number of
    # generated steps; the trailing -n_gen slice is a no-op for gen-only
    # sequences and keeps gen/scores aligned even if some HF version ever
    # prepends the prompt.
    n_gen = len(scores)
    for r in range(b):
        gen = sequences[r, -n_gen:]
        valid = gen.shape[0]
        for t in range(valid):
            tid = int(gen[t].item())
            if tid == eos_id or (pad_id is not None and tid == pad_id):
                valid = t
                break
        pieces: list[tuple[str, float]] = []
        for t in range(valid):
            tid = int(gen[t].item())
            step_logits = scores[t][r].float()
            probs = torch.softmax(step_logits, dim=-1)
            conf = float(probs[tid].item())
            text = tokenizer.decode([tid], skip_special_tokens=True)
            pieces.append((text, conf))
        units, uconf = _units_from_pieces(pieces)
        if return_text:
            out.append((units, uconf, "".join(t for t, _ in pieces)))
        else:
            out.append((units, uconf))
    return out


# ---------------------------------------------------------------------------
# Cascade arm -- shallow-fusion-style bias decode (Yang24 SF+CBCB base)
# ---------------------------------------------------------------------------

class HotwordBoostProcessor:
    """Logits processor adding ``alpha`` to hotword subword token ids.

    The FireRedASR-LLM counterpart of the paper's WFST shallow-fusion base
    (context-graph score 6.0, §4.2): both modify the decode posterior
    explicitly toward the context list.  Per-row sparse boost over the
    union of each item's bias-list subword ids (bare Qwen2 encoding,
    ``afgbias_firered.word_subword_ids``).  The paper's 6.0 is a WFST
    graph score, not transferable to Qwen2 logits -- the magnitude is a
    harness-side hyperparameter (deviation; default mirrors the repo's
    ALPHA_GATE convention scaled to LLM logits, grid-checkable).

    Compatible with greedy batch decode: bias rows replicate batch-major
    when ``scores`` has more rows than the matrix (mirrors
    whisper_asr.HotwordBiasProcessor).
    """

    def __init__(self, bias_matrix) -> None:
        """Store the (B, V) boost matrix (zeros except hotword ids)."""
        self.bias_matrix = bias_matrix

    def __call__(self, input_ids, scores):
        """Add the boost to decoded-step logits.

        Args:
            input_ids: Generated token ids so far (unused).
            scores: (B', V) raw logits from the frozen model.

        Returns:
            Boost-added logits (same dtype/shape as input).
        """
        del input_ids
        import torch
        bias = self.bias_matrix
        dtype = scores.dtype
        bias = bias.to(scores.device, dtype=torch.float32)
        scores = scores.float()
        # Padded-vocab width guard: the Qwen2 lm_head is padded (e.g. 152064)
        # while bb.vocab_size / the tokenizer width is smaller (e.g. 151647),
        # so the boost matrix can be narrower than the decode logits. Zero-pad
        # (or trim) the bias vocab dim to scores' width so the add broadcasts;
        # padded ids are never generated, so a zero boost there is
        # mathematically neutral (same discipline as AfgFRBiasProcessor,
        # commit 739de45). Without this the cascade arm crashes with
        # "tensor a (152064) must match tensor b (151647) at dim 1".
        vb, vs = bias.shape[-1], scores.shape[-1]
        if vb != vs:
            padded = torch.zeros((*bias.shape[:-1], vs),
                                 dtype=bias.dtype, device=bias.device)
            width = min(vb, vs)
            padded[..., :width] = bias[..., :width]
            bias = padded
        if scores.shape[0] == bias.shape[0]:
            return (scores + bias).to(dtype)
        if scores.shape[0] % bias.shape[0] == 0:
            factor = scores.shape[0] // bias.shape[0]
            return (scores + bias.repeat_interleave(factor, dim=0)).to(dtype)
        raise ValueError(f"bias/scores batch mismatch: "
                         f"{scores.shape[0]} vs {bias.shape[0]}")


# Subword-id cache for build_boost_matrix: the same bias-pool words repeat
# across utterances/seeds/N (a word's bare Qwen2 encoding is constant), and
# at N=2000 the raw tokenizer-call count (~800k/epoch) dominates the cascade
# stage.  Single-tokenizer-per-process assumption holds for run_cbcb_zh.py.
_SUBWORD_CACHE: dict[str, list[int]] = {}


def build_boost_matrix(tokenizer, bias_words_per_item: list[list[str]],
                       alpha: float, vocab_size: int):
    """Dense (B, V) boost matrix: ``alpha`` on each word's subword ids.

    Mirrors whisper_asr.WhisperASR.build_bias_matrix (uniform magnitude,
    union of ids per item) for the FireRed/Qwen2 tokenizer.

    Args:
        tokenizer: FireRedASR LLM tokenizer.
        bias_words_per_item: Per-utterance bias lists (context list).
        alpha: Boost magnitude on hotword ids.
        vocab_size: Qwen2 vocab size (bb.vocab_size).

    Returns:
        Float tensor (B, V) on CPU.
    """
    import torch
    from afgbias_firered import word_subword_ids

    bias = torch.zeros(len(bias_words_per_item), vocab_size,
                       dtype=torch.float32)
    for i, ws in enumerate(bias_words_per_item):
        ids = set()
        for w in ws:
            if w not in _SUBWORD_CACHE:
                _SUBWORD_CACHE[w] = word_subword_ids(tokenizer, w)
            ids.update(_SUBWORD_CACHE[w])
        ids = sorted(t for t in ids if 0 <= t < vocab_size)
        if ids:
            bias[i, torch.tensor(ids, dtype=torch.long)] = float(alpha)
    return bias


# ---------------------------------------------------------------------------
# Display names (report/paper text; internal keys frozen -- ws2 convention)
# ---------------------------------------------------------------------------

CBCC_DISPLAY_NAMES = {
    "cbcb": ("CBCB confidence-CV homophone detection + correction "
             "(Yang24, faithful detector; syllable-bias model not "
             "reimplemented)"),
    "cbcb_cascade": ("CBCB correction cascaded on bias decode "
                     "(Yang24 SF+CBCB structure; logits-boost SF base, "
                     "deviation)"),
}
