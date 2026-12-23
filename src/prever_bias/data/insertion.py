"""TTS insertion pipeline (proposal §12.1 steps 3-5).

Pluggable TTS backends: :class:`SyntheticTTSBackend` produces deterministic
tone bursts so the whole pipeline is testable offline on CPU; real runs plug
in a neural TTS (edge-tts / FastSpeech2 / GPT-SoVITS ...) implementing the
same ``synthesize(word) -> np.ndarray`` interface. Voice hold-out between
train/test (§12.1 step 5) is enforced by giving each backend a stable
``voice_id``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from prever_bias.audio.resample import speed_perturb
from prever_bias.audio.vad import segment as vad_segment
from prever_bias.models.text_tower import (
    char_tokens,
    encode_sequences,
    stub_g2p,
)
from prever_bias.training.masking import estimate_window_frames, sample_control_windows


@dataclass
class Occurrence:
    """A hotword occurrence placed in an utterance.

    Attributes:
        word: The inserted word.
        start_s: Insertion start time in seconds.
        end_s: Insertion end time in seconds.
        kind: "pos" (true hotword) or "near_miss" (counterfactual decoy).
    """

    word: str
    start_s: float
    end_s: float
    kind: str = "pos"


@dataclass
class InsertionResult:
    """Output of one insertion.

    Attributes:
        audio: 1-D float32 waveform (may be longer than the background).
        occurrences: Placed occurrences (positive first).
        meta: Pipeline metadata (snr_db, speed_factor, rir, voice_id, ...).
    """

    audio: np.ndarray
    occurrences: list[Occurrence] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


class SyntheticTTSBackend:
    """Deterministic tone-burst 'speech' for offline pipeline tests.

    One tone segment per character: f0 derived from the char code, duration
    from ``sec_per_char``, Hann envelope per segment. NOT real speech --
    it exercises the insertion mechanics (position, SNR, perturbation,
    metadata) deterministically.

    Args:
        sample_rate: Output sample rate in Hz.
        sec_per_char: Duration of each character tone in seconds.
        f0_base: Base frequency in Hz.
        f0_span: Frequency spread in Hz (indexed by char code).
        amplitude: Peak amplitude of the burst.
        voice_id: Stable identifier for voice hold-out splits.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        sec_per_char: float = 0.12,
        f0_base: int = 220,
        f0_span: int = 160,
        amplitude: float = 0.5,
        voice_id: str = "synthetic-v0",
    ) -> None:
        self.sample_rate = sample_rate
        self.sec_per_char = sec_per_char
        self.f0_base = f0_base
        self.f0_span = f0_span
        self.amplitude = amplitude
        self.voice_id = voice_id

    def synthesize(self, word: str) -> np.ndarray:
        """Render a word as a sequence of character tone bursts.

        Args:
            word: Input word (any script; deterministic per char code).

        Returns:
            1-D float32 waveform in [-amplitude, amplitude].
        """
        sr = self.sample_rate
        pieces: list[np.ndarray] = []
        for ch in word:
            n = max(1, int(sr * self.sec_per_char))
            t = np.arange(n, dtype=np.float64) / sr
            f0 = self.f0_base + (ord(ch) % self.f0_span)
            tone = np.sin(2.0 * np.pi * f0 * t)
            envelope = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / max(1, n - 1))
            pieces.append((self.amplitude * tone * envelope).astype(np.float32))
        if not pieces:
            return np.zeros(1, dtype=np.float32)
        return np.concatenate(pieces)


def _simple_rir(rng: np.random.Generator, sample_rate: int, length_s: float = 0.05, decay: float = 60.0) -> np.ndarray:
    """Generate a synthetic exponentially-decaying noise RIR.

    Args:
        rng: Random generator.
        sample_rate: Sample rate in Hz.
        length_s: RIR length in seconds.
        decay: Exponential decay rate.

    Returns:
        1-D float32 impulse response (peak-normalized).
    """
    n = max(1, int(sample_rate * length_s))
    t = np.arange(n, dtype=np.float64)
    rir = rng.normal(size=n) * np.exp(-decay * t)
    peak = float(np.max(np.abs(rir)))
    return (rir / peak).astype(np.float32) if peak > 0 else rir.astype(np.float32)


class InsertionPipeline:
    """Insert synthesized hotword audio into background utterances.

    Implements proposal §12.1 steps 3 and 5: position choice (VAD boundary
    preferred, else uniform), SNR mixing in [snr_db range], speed
    perturbation, optional RIR convolution, and per-call metadata for
    occurrence-level annotation.

    Args:
        sample_rate: Pipeline sample rate in Hz.
        snr_db: (min, max) target insertion SNR range in dB.
        speed_perturb_range: (min, max) speed factors.
        rir_prob: Probability of convolving the inserted audio with an RIR.
        rng: Optional numpy Generator (seeded runs are deterministic).
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        snr_db: tuple[float, float] = (5.0, 25.0),
        speed_perturb_range: tuple[float, float] = (0.9, 1.1),
        rir_prob: float = 0.3,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.snr_db = snr_db
        self.speed_perturb_range = speed_perturb_range
        self.rir_prob = rir_prob
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def _pick_position(
        self,
        background: np.ndarray,
        word_len: int,
        avoid_range: tuple[float, float] | None = None,
    ) -> int:
        """Choose an insertion start sample index.

        Args:
            background: Background waveform.
            word_len: Length of the audio to insert, in samples.
            avoid_range: Optional (start_s, end_s) in seconds to keep clear
                (used to keep near-miss decoys disjoint from positives).

        Returns:
            Start index in samples (clamped so the insert fits).
        """
        max_start = max(0, len(background) - word_len)
        if max_start == 0:
            return 0
        word_dur_s = word_len / self.sample_rate
        hi_s = max(0.0, len(background) / self.sample_rate - word_dur_s)

        def fits(start_s: float) -> bool:
            if avoid_range is None:
                return True
            a0, a1 = avoid_range
            return start_s + word_dur_s <= a0 or start_s >= a1

        # prefer a VAD boundary, but always respect the avoid range
        segments = vad_segment(background, self.sample_rate, min_s=0.5, max_s=60.0)
        if segments:
            for k in self.rng.permutation(len(segments)):
                start_s = float(segments[int(k)][0])
                if start_s <= hi_s and fits(start_s):
                    return max(0, min(int(start_s * self.sample_rate), max_start))
        for _ in range(20):
            start_s = float(self.rng.uniform(0.0, hi_s)) if hi_s > 0 else 0.0
            if fits(start_s):
                return max(0, min(int(start_s * self.sample_rate), max_start))
        return max(0, min(int(hi_s * self.sample_rate), max_start))

    @staticmethod
    def _snr_scale(background: np.ndarray, word_audio: np.ndarray, start: int, snr_db: float) -> float:
        """Compute the gain that hits the target SNR against background energy.

        Args:
            background: Background waveform.
            word_audio: Word audio to be inserted.
            start: Insertion start sample index.
            snr_db: Target SNR in dB.

        Returns:
            Multiplicative gain for the word audio.
        """
        end = min(len(background), start + len(word_audio))
        region = background[start:end]
        if len(region) == 0:
            region = background
        p_bg = float(np.mean(region.astype(np.float64) ** 2))
        if p_bg <= 0:
            p_bg = float(np.mean(background.astype(np.float64) ** 2)) + 1e-8
        p_word = float(np.mean(word_audio.astype(np.float64) ** 2))
        if p_word <= 1e-12:
            return 1.0
        # SNR_dB = 10*log10(P_word/P_bg) => P_word = P_bg * 10^(snr_db/10).
        # BUG FIX: this divided (giving actual SNR = -snr_db, i.e. the hotword
        # 5-25 dB QUIETER than the background -> inaudible -> E2E recall=0 and a
        # weak present-class signal for the verifier). Multiply instead so the
        # hotword sits snr_db ABOVE the local background, as the protocol intends.
        target_p_word = p_bg * (10.0 ** (snr_db / 10.0))
        return float(np.sqrt(target_p_word / p_word))

    def insert(
        self,
        background: np.ndarray,
        word: str,
        backend,
        kind: str = "pos",
        position_s: float | None = None,
        avoid_range: tuple[float, float] | None = None,
    ) -> InsertionResult:
        """Insert one word into a background utterance.

        Args:
            background: 1-D background waveform.
            word: Word to insert.
            backend: TTS backend with ``synthesize(word) -> np.ndarray``.
            kind: "pos" or "near_miss".
            position_s: Explicit insertion start in seconds (default: auto).
            avoid_range: Optional (start_s, end_s) region to keep clear.

        Returns:
            InsertionResult with mixed audio, occurrence metadata, and
            pipeline meta (snr, speed, rir, voice).
        """
        background = np.asarray(background, dtype=np.float32)
        word_audio = np.asarray(backend.synthesize(word), dtype=np.float32)
        if len(word_audio) == 0:
            raise ValueError(f"backend produced empty audio for word '{word}'")

        speed = float(self.rng.uniform(*self.speed_perturb_range))
        word_audio = speed_perturb(word_audio, speed)

        use_rir = bool(self.rng.uniform() < self.rir_prob)
        if use_rir:
            rir = _simple_rir(self.rng, self.sample_rate)
            word_audio = np.convolve(word_audio, rir, mode="full").astype(np.float32)
            peak = float(np.max(np.abs(word_audio)))
            if peak > 0:
                word_audio = word_audio / peak * 0.9

        snr_db = float(self.rng.uniform(*self.snr_db))
        if position_s is not None:
            start = int(position_s * self.sample_rate)
        else:
            start = self._pick_position(background, len(word_audio), avoid_range=avoid_range)
        start = max(0, min(start, max(0, len(background) - 1)))

        # zero-pad background if the insert would run past the end
        end_needed = start + len(word_audio)
        if end_needed > len(background):
            background = np.pad(background, (0, end_needed - len(background)))

        gain = self._snr_scale(background, word_audio, start, snr_db)
        mixed = background.copy()
        seg = mixed[start : start + len(word_audio)]
        seg += word_audio * gain
        mixed[start : start + len(word_audio)] = np.clip(seg, -1.0, 1.0)

        occurrence = Occurrence(
            word=word,
            start_s=start / self.sample_rate,
            end_s=(start + len(word_audio)) / self.sample_rate,
            kind=kind,
        )
        meta = {
            "snr_db_target": snr_db,
            "speed_factor": speed,
            "rir": use_rir,
            "voice_id": getattr(backend, "voice_id", "unknown"),
            "start_s": occurrence.start_s,
            "end_s": occurrence.end_s,
        }
        return InsertionResult(audio=mixed, occurrences=[occurrence], meta=meta)

    def insert_utterance(
        self,
        background: np.ndarray,
        pos_word: str | None,
        nm_word: str | None,
        backend,
    ) -> InsertionResult:
        """Insert a positive word and optionally a near-miss decoy.

        The near-miss placement avoids the positive occurrence's time range
        (plus a 0.15 s margin) so both occurrences stay separately
        annotatable.

        Args:
            background: Background waveform.
            pos_word: Positive hotword (None skips the positive insert).
            nm_word: Near-miss decoy word (None skips).
            backend: TTS backend.

        Returns:
            InsertionResult with up to two occurrences (positive first).
        """
        result = InsertionResult(audio=np.asarray(background, dtype=np.float32))
        avoid: tuple[float, float] | None = None
        for word, kind in ((pos_word, "pos"), (nm_word, "near_miss")):
            if word is None:
                continue
            ins = self.insert(result.audio, word, backend, kind=kind, avoid_range=avoid)
            result.audio = ins.audio
            result.occurrences.extend(ins.occurrences)
            occ = ins.occurrences[-1]
            result.meta.setdefault("per_occurrence", []).append(
                {"word": occ.word, "kind": kind, "start_s": occ.start_s, "end_s": occ.end_s}
            )
            if kind == "pos":
                avoid = (occ.start_s - 0.15, occ.end_s + 0.15)
        return result


def collate_scoring_batch(
    waveforms: list[np.ndarray],
    candidate_spans_s: list[tuple[float, float]],
    candidate_words: list[str],
    nm_words: list[str],
    frontend,
    phoneme_vocab: dict[str, int],
    char_vocab: dict[str, int],
    control_windows: int = 8,
    ms_per_phoneme: tuple[float, float] = (60.0, 80.0),
    hop: int = 160,
    sample_rate: int = 16000,
    rng: np.random.Generator | None = None,
    g2p_fn=stub_g2p,
) -> dict:
    """Collate (waveform, span-in-seconds, candidate word) records into a batch.

    Candidate windows are re-anchored at the span start with a phoneme-count
    duration estimate (§12.3); control windows are sampled at the same
    length without overlapping the candidate. All utterances must share
    length (corpus-prep responsibility).

    Args:
        waveforms: List of 1-D waveforms (equal length).
        candidate_spans_s: Per-utterance (start_s, end_s) of the candidate.
        candidate_words: Per-utterance candidate hotword.
        nm_words: Per-utterance near-miss decoy word.
        frontend: LogMelFrontend instance.
        phoneme_vocab: Phoneme symbol -> id.
        char_vocab: Character -> id.
        control_windows: K control windows per utterance.
        ms_per_phoneme: (min, max) ms per phoneme for window estimation.
        hop: Frontend hop size in samples.
        sample_rate: Waveform sample rate in Hz.
        rng: Optional numpy Generator (deterministic sampling).
        g2p_fn: Grapheme-to-phoneme function.

    Returns:
        Batch dict: mel, candidate_spans, control_spans, phoneme_ids,
        char_ids, nm_phoneme_ids, nm_char_ids.
    """
    r = rng if rng is not None else np.random.default_rng(0)
    n_items = len(waveforms)
    if n_items == 0:
        raise ValueError("empty waveform list")
    if not (len(candidate_spans_s) == len(candidate_words) == len(nm_words) == n_items):
        raise ValueError("waveforms/spans/words lists must be aligned")
    lengths = {len(w) for w in waveforms}
    if len(lengths) != 1:
        raise ValueError(f"batch members must share length, got {sorted(lengths)}")

    mel = frontend(torch.from_numpy(np.stack(waveforms).astype(np.float32)))  # (B, M, T)
    n_frames = mel.shape[2]

    candidate_spans: list[list[tuple[int, int]]] = []
    control_spans: list[list[tuple[int, int]]] = []
    for (s_s, _e_s), word in zip(candidate_spans_s, candidate_words):
        n_ph = max(1, len(g2p_fn(word)))
        win = estimate_window_frames(
            n_ph, hop=hop, sample_rate=sample_rate, ms_per_phoneme=ms_per_phoneme, rng=r
        )
        s = max(0, min(int(s_s * sample_rate / hop), max(0, n_frames - 1)))
        e = max(s + 1, min(s + win, n_frames))
        cand = [(s, e)]
        controls = sample_control_windows(
            n_frames, cand, k=control_windows, win_len=max(1, e - s), rng=r
        )
        candidate_spans.append(cand)
        control_spans.append(controls)

    # normalise control count across the batch. sample_control_windows can
    # return [] (the candidate window is too long for a same-length control
    # to be placed without overlap -- e.g. zh syllable-scale windows in a
    # 4 s crop) or fewer than k. Empty lists get a deterministic fallback
    # control on the larger side complementary to the candidate, stopped one
    # frame short of / starting one frame past it, so the control never
    # overlaps the candidate and at least one frame stays unmasked (score()
    # guards against the joint mask covering the whole utterance). Short
    # lists are then repeat-padded. Without the empty-list branch the batch
    # stack is ragged and VerifierModel.score crashes on torch.stack.
    if control_spans:
        k = max([len(c) for c in control_spans] + [1])
        for item, cand in zip(control_spans, candidate_spans):
            if not item:
                s, e = cand[0]
                wl = max(1, e - s)
                left, right = s, n_frames - e
                if left >= 2 and left >= right:
                    a, b = 0, max(1, min(wl, s - 1))
                elif right >= 2:
                    a, b = e + 1, n_frames
                elif left >= 1:
                    a, b = 0, 1              # single free frame before cand
                elif right >= 1:
                    a, b = n_frames - 1, n_frames  # ... or after it
                else:
                    # candidate spans the whole utterance: unreachable for
                    # real window estimates (win < n_frames always); keep
                    # the stack rectangular with a 1-frame placeholder
                    a, b = 0, 1
                item.append((a, min(max(a + 1, b), n_frames)))
            while len(item) < k:
                item.append(item[len(item) % len(item)])

    phoneme_ids = encode_sequences([list(g2p_fn(w)) for w in candidate_words], phoneme_vocab)
    char_ids = encode_sequences([char_tokens(w) for w in candidate_words], char_vocab)
    nm_phoneme_ids = encode_sequences([list(g2p_fn(w)) for w in nm_words], phoneme_vocab)
    nm_char_ids = encode_sequences([char_tokens(w) for w in nm_words], char_vocab)

    return {
        "mel": mel,
        "candidate_spans": candidate_spans,
        "control_spans": control_spans,
        "phoneme_ids": phoneme_ids,
        "char_ids": char_ids,
        "nm_phoneme_ids": nm_phoneme_ids,
        "nm_char_ids": nm_char_ids,
    }


def build_training_batch(
    results: list[InsertionResult],
    frontend,
    words_pos: list[str],
    words_nm: list[str],
    phoneme_vocab: dict[str, int],
    char_vocab: dict[str, int],
    control_windows: int = 8,
    ms_per_phoneme: tuple[float, float] = (60.0, 80.0),
    hop: int = 160,
    sample_rate: int = 16000,
    rng: np.random.Generator | None = None,
    g2p_fn=stub_g2p,
) -> dict:
    """Collate insertion results (with positive occurrences) into a training batch.

    Candidate spans come from each result's "pos" occurrence; delegates to
    :func:`collate_scoring_batch`.

    Args:
        results: Insertion results; each must carry a "pos" occurrence.
        frontend: LogMelFrontend instance.
        words_pos: Positive hotword per result (aligned with results).
        words_nm: Near-miss hotword per result (aligned).
        phoneme_vocab: Phoneme symbol -> id.
        char_vocab: Character -> id.
        control_windows: K control windows per utterance (§12.3).
        ms_per_phoneme: (min, max) ms per phoneme for window estimation.
        hop: Frontend hop size in samples.
        sample_rate: Waveform sample rate in Hz.
        rng: Optional numpy Generator (deterministic sampling).
        g2p_fn: Grapheme-to-phoneme function.

    Returns:
        Batch dict as produced by :func:`collate_scoring_batch`.
    """
    if not results:
        raise ValueError("empty results list")
    spans_s: list[tuple[float, float]] = []
    for res in results:
        pos = next((o for o in res.occurrences if o.kind == "pos"), None)
        if pos is None:
            raise ValueError("every training utterance needs a positive occurrence")
        spans_s.append((pos.start_s, pos.end_s))
    return collate_scoring_batch(
        waveforms=[res.audio for res in results],
        candidate_spans_s=spans_s,
        candidate_words=words_pos,
        nm_words=words_nm,
        frontend=frontend,
        phoneme_vocab=phoneme_vocab,
        char_vocab=char_vocab,
        control_windows=control_windows,
        ms_per_phoneme=ms_per_phoneme,
        hop=hop,
        sample_rate=sample_rate,
        rng=rng,
        g2p_fn=g2p_fn,
    )


def sample_negative_span_s(
    n_samples: int,
    word: str,
    g2p_fn,
    hop: int = 160,
    sample_rate: int = 16000,
    ms_per_phoneme: tuple[float, float] = (60.0, 80.0),
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Sample a synthetic candidate window (start_s, end_s) for a negative item.

    Non-inserted (absent-type) train items carry no recorded span, so the
    candidate window must be CONSTRUCTED for them. Convention: a uniform
    random start frame over the utterance with the phoneme-count duration
    estimate (§12.3, same ``estimate_window_frames`` used for positives),
    clamped so the window fits; deterministic given ``rng``. The window is
    a scoring anchor for the hotword-conditioned predictor -- it does NOT
    claim the word is present (the presence label carries that).

    Args:
        n_samples: Waveform length in samples.
        word: Query hotword (drives the phoneme-count window estimate).
        g2p_fn: Grapheme-to-phoneme function.
        hop: Mel hop size in samples.
        sample_rate: Waveform sample rate in Hz.
        ms_per_phoneme: (min, max) ms per phoneme for the duration estimate.
        rng: Optional numpy Generator (deterministic sampling).

    Returns:
        Tuple (start_s, end_s) in seconds.
    """
    r = rng if rng is not None else np.random.default_rng(0)
    n_frames = max(1, int(n_samples) // hop)  # approximate mel frame count
    n_ph = max(1, len(g2p_fn(word)))
    win = estimate_window_frames(
        n_ph, hop=hop, sample_rate=sample_rate, ms_per_phoneme=ms_per_phoneme, rng=r
    )
    win = max(1, min(win, n_frames))
    hi = n_frames - win  # inclusive upper bound for the start frame
    s = int(r.integers(0, hi + 1)) if hi > 0 else 0
    return s * hop / sample_rate, (s + win) * hop / sample_rate


def make_synthetic_hotwords(
    n: int,
    rng: np.random.Generator | None = None,
    syllables: tuple[str, ...] = ("ka", "tu", "mi", "ro", "va", "sen", "dor", "phi"),
) -> list[str]:
    """Generate deterministic pseudo-hotwords for offline tests.

    Args:
        n: Number of words.
        rng: Optional numpy Generator.
        syllables: Syllable pool.

    Returns:
        List of n pseudo-words (e.g. "katoromi").
    """
    r = rng if rng is not None else np.random.default_rng(7)
    words = set()
    while len(words) < n:
        k = int(r.integers(2, 5))
        words.add("".join(syllables[int(r.integers(0, len(syllables)))] for _ in range(k)))
    return sorted(words)


def default_near_miss_pairs(words: list[str], n_variants: int = 1, seed: int = 0) -> list[tuple[str, str]]:
    """Convenience wrapper around :func:`build_near_miss_pairs` with the stub G2P.

    Args:
        words: Source vocabulary.
        n_variants: Near-miss variants per word.
        seed: Shuffle seed.

    Returns:
        List of (word, near_word) pairs.
    """
    from prever_bias.data.hotwords import build_near_miss_pairs

    return build_near_miss_pairs(words, n_variants=n_variants, seed=seed)