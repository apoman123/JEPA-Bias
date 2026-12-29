"""Shared scoring/batching helpers for JEPA-Bias experiments.

Wraps the repo pipeline primitives (frontend, collation, masking) with the
experiment-dataset conventions from ``build_experiment_data.py``:

- insertion items are reconstructed into ``InsertionResult`` objects so the
  repo's ``build_training_batch`` can consume them unchanged;
- gate-set scoring aligns verifier windows with CAR-baseline windows
  (identical frame spans) for the Gate-2 / RQ1 comparison;
- sliding-window utterance scoring (max-pool presence detection) is used by
  the e2e runs, where candidate positions are unknown.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from common import DATA_DIR, SAMPLE_RATE

from jepa_bias.audio.frontend import LogMelFrontend
from jepa_bias.data.insertion import InsertionResult, Occurrence
from jepa_bias.models.text_tower import build_vocab, char_tokens, encode_sequences
from jepa_bias.training.masking import sample_control_windows

HOP = 160  # 10 ms at 16 kHz


def make_frontend(n_mels: int = 128) -> LogMelFrontend:
    """Build the standard experiment frontend (25 ms窗 / 10 ms hop / 128 mels).

    Args:
        n_mels: Mel bin count.

    Returns:
        Configured :class:`LogMelFrontend`.
    """
    return LogMelFrontend(sample_rate=SAMPLE_RATE, n_fft=400, hop=HOP, n_mels=n_mels)


def load_set(name: str, root: Path | None = None) -> tuple[list[np.ndarray], list[dict]]:
    """Load an insertion dataset (waveforms + meta) by set name.

    Args:
        name: Set directory name under ``experiments/data/inserted/``
            (``train`` / ``gate`` / ``e2e_pos`` / ``e2e_anti``), or under
            ``root`` when given (WS3 zh sets live in ``inserted_zh/``).
        root: Optional override for the insertion-set root directory.

    Returns:
        Tuple (list of 1-D float32 waveforms, list of meta dicts).
    """
    path = (root if root is not None else DATA_DIR / "inserted") / name
    blob = np.load(path.with_suffix(".npz"))
    flat, offsets = blob["waveforms"], blob["offsets"]
    waveforms = [
        flat[o : (offsets[i + 1] if i + 1 < len(offsets) else flat.size)]
        for i, o in enumerate(offsets)
    ]
    import json

    with open(path.with_suffix(".json"), encoding="utf-8") as f:
        items = json.load(f)
    return waveforms, items


def rebuild_result(waveform: np.ndarray, item: dict) -> InsertionResult:
    """Reconstruct an InsertionResult from builder metadata.

    Args:
        waveform: 1-D audio.
        item: Builder meta dict (word / pos_span_s / nm_word / nm_span_s).

    Returns:
        InsertionResult carrying the recorded occurrences.
    """
    occurrences = []
    if item.get("pos_span_s") and item.get("word"):
        s, e = item["pos_span_s"]
        occurrences.append(Occurrence(word=item["word"], start_s=s, end_s=e, kind="pos"))
    if item.get("nm_span_s") is not None and item.get("nm_word"):
        s = item["nm_span_s"]
        occurrences.append(Occurrence(word=item["nm_word"], start_s=s, end_s=s + 0.4, kind="near_miss"))
    return InsertionResult(audio=np.asarray(waveform, dtype=np.float32), occurrences=occurrences)


def build_training_batches(
    waveforms: list[np.ndarray],
    items: list[dict],
    frontend: LogMelFrontend,
    phoneme_vocab: dict,
    char_vocab: dict,
    g2p_fn,
    control_windows: int = 8,
    batch_size: int = 8,
    nm_fallback: list[str] | None = None,
    seed: int = 0,
    include_negatives: bool = False,
    ms_per_phoneme: tuple[float, float] = (60.0, 80.0),
) -> list[dict]:
    """Build verifier training batches from inserted train-set items.

    Items without a recorded near-miss decoy get a deterministic fallback
    word (from ``nm_fallback``) so the margin loss always has a valid
    counterfactual prior.

    When ``include_negatives`` is True, non-inserted (absent-type) items
    are also emitted as negative examples with presence label 0 (present
    items get label 1) -- the Phase-1 Mode B data fix for the 578
    discarded negatives. Negatives carry no recorded span, so a candidate
    window is CONSTRUCTED for them: a uniform random start frame over the
    utterance at the phoneme-count duration estimate (§12.3,
    :func:`jepa_bias.data.insertion.sample_negative_span_s`), sampled
    deterministically from ``seed``; the synthetic anchor occurrence is
    recorded as kind="pos" only so ``build_training_batch`` accepts it --
    it does not claim the word is present. Batches are then deterministically
    shuffled (``default_rng(seed)``) so present and negative items mix
    within each batch (stable BCE/margin statistics), and every batch
    carries a ``presence_label`` float tensor (B,).

    Items may ALSO carry an explicit ``presence_label`` field (experiment-B
    ``train_nm`` / ``train_nm_abs`` sets): the label then comes from the
    data rather than being derived from ``inserted``. Label-1 items use
    their recorded ``pos_span_s``; label-0 items with a recorded span use
    it as the real candidate anchor (near-miss items: the span is the
    w'-insertion occurrence, mirroring the gate near-miss construction),
    while label-0 items without a span fall back to the synthetic negative
    window above (absent-type negatives). Batches are shuffled whenever
    explicit labels are present (label mixing is required for BCE), so
    ``include_negatives`` is not needed for that. Items without the field
    keep the historical behaviour byte-for-byte.

    Default ``include_negatives=False`` keeps the historical present-only
    behaviour byte-for-byte (same order, same RNG streams, no
    ``presence_label`` key).

    Args:
        waveforms: Train-set waveforms (equal length by construction).
        items: Train-set meta dicts.
        frontend: Log-mel frontend.
        phoneme_vocab: Phoneme symbol -> id.
        char_vocab: Character -> id.
        g2p_fn: Grapheme-to-phoneme function (CMU-based).
        control_windows: K control windows per utterance.
        batch_size: Items per batch.
        nm_fallback: Fallback near-miss words (distractors).
        seed: Batch-construction RNG seed.
        include_negatives: Also emit non-inserted items as presence-label-0
            negatives (Phase-1 Mode B data fix).

    Returns:
        List of batch dicts (repo ``build_training_batch`` format).
    """
    from jepa_bias.data.insertion import build_training_batch, sample_negative_span_s

    records: list[tuple[int, int]] = []  # (item index, presence label)
    explicit_labels = False  # any item carries an explicit presence_label?
    for i, it in enumerate(items):
        pl = it.get("presence_label")
        if pl is not None and it.get("word"):
            # Explicit per-item presence labels (experiment-B train_nm sets):
            # the label comes from the data, not from `inserted`. Label-1
            # items must carry a recorded pos span; label-0 items keep their
            # recorded span when present (real near-miss anchor) and fall
            # back to the synthetic negative window otherwise.
            explicit_labels = True
            if int(pl) == 1:
                if it.get("pos_span_s"):
                    records.append((i, 1))
            else:
                records.append((i, 0))
        elif it.get("inserted") and it.get("pos_span_s") and it.get("word"):
            records.append((i, 1))
        elif include_negatives and not it.get("inserted") and it.get("word"):
            records.append((i, 0))
    if include_negatives or explicit_labels:
        # deterministic shuffle so each batch mixes labels
        order = np.random.default_rng(seed).permutation(len(records))
        records = [records[int(k)] for k in order]
    nm_fallback = nm_fallback or ["zzfallback"]
    batches = []
    for b in range(0, len(records), batch_size):
        chunk = records[b : b + batch_size]
        rng_neg = np.random.default_rng(seed + 90000 + b)  # negative window sampling
        results = []
        words_pos = []
        words_nm = []
        labels = []
        for j, (i, label) in enumerate(chunk):
            it = items[i]
            word = it["word"]
            nm = it.get("nm_word")
            if not nm or nm == word:
                nm = nm_fallback[(b + j) % len(nm_fallback)]
            words_pos.append(word)
            words_nm.append(nm)
            labels.append(float(label))
            if label == 1:
                results.append(rebuild_result(waveforms[i], it))
            elif it.get("pos_span_s"):
                # Recorded real span (experiment-B near-miss items): the
                # candidate window anchors at the w'-insertion occurrence --
                # exactly how the gate near-miss class is scored (span_s =
                # the decoy occurrence) -- so train-time and eval-time
                # constructions match.
                results.append(rebuild_result(waveforms[i], it))
            else:
                s_s, e_s = sample_negative_span_s(
                    len(waveforms[i]), word, g2p_fn,
                    hop=HOP, sample_rate=SAMPLE_RATE, rng=rng_neg,
                    ms_per_phoneme=ms_per_phoneme,
                )
                results.append(
                    InsertionResult(
                        audio=np.asarray(waveforms[i], dtype=np.float32),
                        occurrences=[Occurrence(word=word, start_s=s_s, end_s=e_s, kind="pos")],
                    )
                )
        batch = build_training_batch(
            results=results,
            frontend=frontend,
            words_pos=words_pos,
            words_nm=words_nm,
            phoneme_vocab=phoneme_vocab,
            char_vocab=char_vocab,
            control_windows=control_windows,
            ms_per_phoneme=ms_per_phoneme,
            hop=HOP,
            sample_rate=SAMPLE_RATE,
            rng=np.random.default_rng(seed + 500 + b),
            g2p_fn=g2p_fn,
        )
        if include_negatives or explicit_labels:
            batch["presence_label"] = torch.tensor(labels, dtype=torch.float32)
        batches.append(batch)
    return batches


def score_gate_set(
    model,
    waveforms: list[np.ndarray],
    items: list[dict],
    frontend: LogMelFrontend,
    phoneme_vocab: dict,
    char_vocab: dict,
    g2p_fn,
    control_windows: int = 8,
    batch_size: int = 16,
    seed: int = 0,
    ms_per_phoneme: tuple[float, float] = (60.0, 80.0),
) -> dict:
    """Score the 3-class gate set with Mode A/B residuals.

    All gate items are equal-length (4 s crops), so they batch directly.
    Returns per-item scores plus the candidate frame spans (shared with the
    CAR baseline for an apples-to-apples Gate-2 comparison).

    Args:
        model: VerifierModel (eval mode).
        waveforms: Gate-set waveforms.
        items: Gate-set meta dicts (class / word / nm_word / span_s).
        frontend: Log-mel frontend.
        phoneme_vocab: Phoneme symbol -> id.
        char_vocab: Character -> id.
        g2p_fn: Grapheme-to-phoneme function.
        control_windows: K control windows per item.
        batch_size: Scoring batch size.
        seed: RNG seed (control-window sampling).

    Returns:
        Dict with s, r_a_raw, labels, class_ids, cand_spans (list of
        (start, end) frame tuples), and nm_scores (s when nm==query,
        diagnostics), plus disc_logit / disc_prob / s_contrast arrays
        (None when the model/config does not produce them).
    """
    from jepa_bias.data.insertion import collate_scoring_batch

    class_ids = {"present": 1, "absent": 0, "nearmiss": 0}
    scores, r_as, labels, spans_out = [], [], [], []
    r_cs_out = []
    disc_logits, disc_probs, s_contrasts = [], [], []
    device = next(model.parameters()).device
    for b in range(0, len(waveforms), batch_size):
        chunk = list(range(b, min(b + batch_size, len(waveforms))))
        rng = np.random.default_rng(seed + 77 + b)
        batch = collate_scoring_batch(
            waveforms=[waveforms[i] for i in chunk],
            candidate_spans_s=[items[i]["span_s"] for i in chunk],
            candidate_words=[items[i]["word"] for i in chunk],
            nm_words=[items[i]["nm_word"] for i in chunk],
            frontend=frontend,
            phoneme_vocab=phoneme_vocab,
            char_vocab=char_vocab,
            control_windows=control_windows,
            ms_per_phoneme=ms_per_phoneme,
            hop=HOP,
            sample_rate=SAMPLE_RATE,
            rng=rng,
            g2p_fn=g2p_fn,
        )
        batch = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }
        with torch.no_grad():
            out = model(
                batch["mel"],
                batch["candidate_spans"],
                batch["control_spans"],
                batch["phoneme_ids"],
                batch["char_ids"],
                batch["nm_phoneme_ids"],
                batch["nm_char_ids"],
            )
        scores.extend(float(v) for v in out["s"].tolist())
        r_as.extend(float(v) for v in out["r_a_raw"].tolist())
        r_cs_out.append(out["r_controls"].detach().cpu())
        if "disc_logit" in out:  # Phase-1 improvement 1b
            disc_logits.extend(float(v) for v in out["disc_logit"].tolist())
            disc_probs.extend(float(v) for v in out["disc_prob"].tolist())
        if "s_contrast" in out:  # Phase-1 improvement 1c
            s_contrasts.extend(float(v) for v in out["s_contrast"].tolist())
        labels.extend(class_ids[items[i]["class"]] for i in chunk)
        spans_out.extend(batch["candidate_spans"])
    return {
        "s": np.asarray(scores),
        "r_a_raw": np.asarray(r_as),
        "r_controls": torch.cat(r_cs_out, dim=0).numpy() if r_cs_out else np.zeros((0, 0)),
        "labels": np.asarray(labels),
        "class_ids": [items[i]["class"] for i in range(len(items))],
        "cand_spans": spans_out,
        "disc_logit": np.asarray(disc_logits) if disc_logits else None,
        "disc_prob": np.asarray(disc_probs) if disc_probs else None,
        "s_contrast": np.asarray(s_contrasts) if s_contrasts else None,
    }


def build_window_batch(
    mel: torch.Tensor,
    word_specs: list[tuple[str, str, int, int]],
    phoneme_vocab: dict,
    char_vocab: dict,
    g2p_fn,
    control_windows: int = 8,
    rng: np.random.Generator | None = None,
) -> dict:
    """Collate (word, nm_word, span) specs over ONE utterance's mel.

    Used for sliding-window presence detection: every spec becomes a batch
    item sharing the same (replicated) utterance mel, with its own candidate
    span and sampled control windows.

    Args:
        mel: (128, T) log-mel of a single utterance.
        word_specs: (word, nm_word, start_frame, end_frame) tuples.
        phoneme_vocab: Phoneme symbol -> id.
        char_vocab: Character -> id.
        g2p_fn: Grapheme-to-phoneme function.
        control_windows: K control windows per item.
        rng: Sampling RNG (deterministic per call).

    Returns:
        Batch dict aligned with :meth:`VerifierModel.score` inputs.
    """
    r = rng if rng is not None else np.random.default_rng(0)
    t = mel.shape[1]
    mel_b = mel.unsqueeze(0).repeat(len(word_specs), 1, 1)
    candidate_spans = [[(s, e)] for _w, _n, s, e in word_specs]
    control_spans = [
        sample_control_windows(t, cand, k=control_windows, win_len=max(1, e - s), rng=r)
        for cand, (_w, _n, s, e) in zip(candidate_spans, word_specs)
    ]
    # Keep the batch stackable: VerifierModel.score requires every item to
    # carry the same number of control windows. sample_control_windows can
    # return [] (utterance too short to place non-overlapping controls, e.g.
    # a window clamped to the whole utterance) or fewer than k; pad short
    # lists by replication and give empty lists a deterministic fallback so
    # the stack stays rectangular.
    k = max([len(c) for c in control_spans] + [1])
    for item, (_w, _n, s, e) in zip(control_spans, word_specs):
        if not item:
            wl = max(1, e - s)
            if e + wl <= t:          # place the control after the candidate
                item.append((e, e + wl))
            elif s - wl >= 0:        # ... or before it
                item.append((s - wl, s))
            else:
                # Both same-length placements overflow: put the control on
                # the larger complementary side, one frame clear of the
                # candidate, so the joint mask can never cover the whole
                # utterance (score() guards against that). Unreachable for
                # real window estimates (win < t); keeps the stack safe.
                left, right = s, t - e
                if left >= 2 and left >= right:
                    item.append((0, max(1, min(wl, s - 1))))
                elif right >= 2:
                    item.append((e + 1, t))
                elif left >= 1:
                    item.append((0, 1))
                elif right >= 1:
                    item.append((t - 1, t))
                else:
                    item.append((0, 1))
        while len(item) < k:
            item.append(item[len(item) % len(item)])
    words = [w for w, _n, _s, _e in word_specs]
    nms = [n for _w, n, _s, _e in word_specs]
    return {
        "mel": mel_b,
        "candidate_spans": candidate_spans,
        "control_spans": control_spans,
        "phoneme_ids": encode_sequences([list(g2p_fn(w)) for w in words], phoneme_vocab),
        "char_ids": encode_sequences([char_tokens(w) for w in words], char_vocab),
        "nm_phoneme_ids": encode_sequences([list(g2p_fn(w)) for w in nms], phoneme_vocab),
        "nm_char_ids": encode_sequences([char_tokens(w) for w in nms], char_vocab),
    }


@torch.no_grad()
def score_utterance_sliding(
    model,
    mel: torch.Tensor,
    words: list[str],
    nm_map: dict,
    g2p_fn,
    phoneme_vocab: dict,
    char_vocab: dict,
    frontend: LogMelFrontend,
    waveform: np.ndarray | None = None,
    ms_per_phoneme: tuple = (60.0, 80.0),
    stride_frac: float = 0.5,
    control_windows: int = 8,
    batch_size: int = 64,
    seed: int = 0,
) -> dict:
    """Max-pool sliding-window Mode B presence detection for one utterance.

    For every word: estimate the window from its phoneme count (§12.3),
    tile the utterance with non-overlapping-ish windows (stride =
    ``stride_frac`` x window length), score all (word, window) items in
    batches, and max-pool the Mode B score per word.

    Args:
        model: VerifierModel (eval mode).
        mel: (128, T) utterance log-mel.
        words: Candidate words to test.
        nm_map: Word -> near-miss word (missing entries fall back to a
            fixed decoy list member passed via ``nm_fallback``).
        g2p_fn: Grapheme-to-phoneme function.
        phoneme_vocab: Phoneme symbol -> id.
        char_vocab: Character -> id.
        frontend: Frontend (used only when ``waveform`` is given and mel
            must be recomputed; mel is normally precomputed by caller).
        waveform: Optional raw waveform (unused when mel is provided).
        ms_per_phoneme: (min, max) ms per phoneme for window estimation.
        stride_frac: Window stride as a fraction of window length.
        control_windows: K control windows per item.
        batch_size: Items per scoring batch.
        seed: RNG seed.

    Returns:
        Dict with ``s_max`` (n_words,), ``s_all`` (list of per-window
        score arrays), ``r_a_max`` (n_words,) max-pooled Mode A presence
        score (-residual; higher = more present), ``disc_max`` (n_words,)
        max-pooled discriminative-head presence probability (present only
        when the model carries a ``disc_head``; else None), and ``win_lens``
        (list of window frame counts).
    """
    from jepa_bias.training.masking import estimate_window_frames

    del frontend, waveform  # mel-driven path only
    t = mel.shape[1]
    rng = np.random.default_rng(seed)
    specs: list[tuple[str, str, int, int]] = []
    win_lens: list[int] = []
    word_windows: dict[str, list[tuple[int, int]]] = {}
    for wi, w in enumerate(words):
        nm = nm_map.get(w) or (words[(wi + 1) % len(words)] if len(words) > 1 else w)
        n_ph = max(1, len(g2p_fn(w)))
        win = estimate_window_frames(
            n_ph, hop=HOP, sample_rate=SAMPLE_RATE, ms_per_phoneme=ms_per_phoneme, rng=rng
        )
        if win >= t:
            # Word window covers (or exceeds) the whole utterance: masking it
            # (plus any control windows) would leave the predictor no attention
            # context — such windows are unscoreable, so skip the word.
            win_lens.append(0)
            word_windows[w] = []
            continue
        win = max(2, win)
        stride = max(1, int(win * stride_frac))
        spans = []
        for s in range(0, max(1, t - win + 1), stride):
            e = min(s + win, t)
            spans.append((s, e))
            specs.append((w, nm, s, e))
        win_lens.append(win)
        word_windows[w] = spans
    s_all: list[list[float]] = [[] for _ in words]
    r_a_all: list[list[float]] = [[] for _ in words]  # Mode A presence = -residual
    disc_all: list[list[float]] | None = (
        [[] for _ in words] if getattr(model, "disc_head", None) is not None else None
    )
    # Pre-saturation disc logits (atomless): prob-space max-pooling ties at
    # float32 1.0 for logits >= ~16.6, breaking exact FPR control. Logit
    # max-pooling is the production harness statistic (Wave-2 F-5 fix).
    disc_logit_all: list[list[float]] | None = (
        [[] for _ in words] if getattr(model, "disc_head", None) is not None else None
    )
    device = mel.device
    word_index = {w: i for i, w in enumerate(words)}
    for b in range(0, len(specs), batch_size):
        chunk = specs[b : b + batch_size]
        try:
            batch = build_window_batch(
                mel, chunk, phoneme_vocab, char_vocab, g2p_fn,
                control_windows=control_windows, rng=np.random.default_rng(seed + b),
            )
            out = model(
                batch["mel"].to(device),
                batch["candidate_spans"],
                batch["control_spans"],
                batch["phoneme_ids"].to(device),
                batch["char_ids"].to(device),
                batch["nm_phoneme_ids"].to(device),
                batch["nm_char_ids"].to(device),
            )
            has_disc = disc_all is not None and "disc_prob" in out
            disc_vals = out["disc_prob"].tolist() if has_disc else None
            disc_logit_vals = (
                out["disc_logit"].tolist() if has_disc and "disc_logit" in out else None
            )
            for k, ((w, _n, _s, _e), v, ra) in enumerate(
                zip(chunk, out["s"].tolist(), out["r_a_raw"].tolist())
            ):
                i = word_index[w]
                s_all[i].append(float(v))
                r_a_all[i].append(-float(ra))
                if has_disc:
                    disc_all[i].append(float(disc_vals[k]))
                    if disc_logit_vals is not None:
                        disc_logit_all[i].append(float(disc_logit_vals[k]))
        except (ValueError, RuntimeError):
            # Degenerate window(s) in this chunk (e.g. candidate + controls
            # mask the whole utterance on a short clip, or a window exceeds
            # max_win): rescore individually so one bad window does not
            # discard the others. Unscoreable windows are excluded from the
            # per-word max-pool (s_max falls back to 0 if none score).
            for spec in chunk:
                try:
                    batch1 = build_window_batch(
                        mel, [spec], phoneme_vocab, char_vocab, g2p_fn,
                        control_windows=control_windows, rng=np.random.default_rng(seed + b),
                    )
                    out1 = model(
                        batch1["mel"].to(device),
                        batch1["candidate_spans"],
                        batch1["control_spans"],
                        batch1["phoneme_ids"].to(device),
                        batch1["char_ids"].to(device),
                        batch1["nm_phoneme_ids"].to(device),
                        batch1["nm_char_ids"].to(device),
                    )
                    i = word_index[spec[0]]
                    s_all[i].append(float(out1["s"][0]))
                    r_a_all[i].append(-float(out1["r_a_raw"][0]))
                    if disc_all is not None and "disc_prob" in out1:
                        disc_all[i].append(float(out1["disc_prob"][0]))
                        if "disc_logit" in out1:
                            disc_logit_all[i].append(float(out1["disc_logit"][0]))
                except (ValueError, RuntimeError):
                    pass
    s_max = np.asarray([max(vals) if vals else 0.0 for vals in s_all])
    # Mode A presence score: max-pool of -residual (higher = more present);
    # low fallback so unscoreable words are not boosted (avoid false accepts).
    r_a_max = np.asarray([max(vals) if vals else -10.0 for vals in r_a_all])
    disc_max = (
        np.asarray([max(vals) if vals else -10.0 for vals in disc_all])
        if disc_all is not None
        else None
    )
    disc_logit_max = (
        np.asarray([max(vals) if vals else -10.0 for vals in disc_logit_all])
        if disc_logit_all is not None
        else None
    )
    return {
        "s_max": s_max,
        "r_a_max": r_a_max,
        "disc_max": disc_max,
        "disc_logit_max": disc_logit_max,
        "s_all": s_all,
        "win_lens": win_lens,
        "word_windows": word_windows,
    }