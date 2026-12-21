"""edge-tts backend for the repo insertion pipeline (real-speech hotwords).

Implements the ``synthesize(word) -> np.ndarray`` interface documented in
``prever_bias.data.insertion`` with a per-(voice, word) disk cache, plus an
async batch helper for pre-rendering word pools. Output is 16 kHz mono
float32, leading/trailing silence trimmed, peak-normalized.

Voice hold-out (proposal §12.1 step 5): every backend carries a stable
``voice_id``; the experiment designates one voice as the cross-TTS hold-out
and keeps it out of train/val voices.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from prever_bias.audio.resample import resample

TARGET_SR = 16000
EDGE_SR = 24000  # edge-tts renders 24 kHz mono mp3


def _safe_name(voice: str) -> str:
    """Map a voice name to a filesystem-safe cache prefix.

    Args:
        voice: edge-tts voice name (e.g. ``en-US-AriaNeural``).

    Returns:
        Sanitized name (non-alphanumerics -> ``_``).
    """
    return re.sub(r"[^A-Za-z0-9]+", "_", voice)


def _trim_silence(x: np.ndarray, sr: int, rel_thresh: float = 0.02, margin_ms: int = 30) -> np.ndarray:
    """Trim leading/trailing near-silence, keeping a small margin.

    Args:
        x: 1-D waveform.
        sr: Sample rate in Hz.
        rel_thresh: Threshold relative to peak amplitude.
        margin_ms: Silence margin kept on each side.

    Returns:
        Trimmed 1-D waveform (input unchanged if too short).
    """
    if x.size == 0:
        return x
    peak = float(np.max(np.abs(x)))
    if peak <= 1e-9:
        return x
    thresh = peak * rel_thresh
    idx = np.where(np.abs(x) > thresh)[0]
    if idx.size == 0:
        return x
    margin = int(sr * margin_ms / 1000)
    lo = max(0, int(idx[0]) - margin)
    hi = min(x.size, int(idx[-1]) + margin)
    return x[lo:hi]


class EdgeTTSBackend:
    """Cached edge-tts backend plugging into the repo insertion pipeline.

    Attributes:
        voice: edge-tts voice name.
        voice_id: Stable identifier consumed by the insertion pipeline meta.
        cache_dir: Directory holding ``<voice>__<md5>.npy`` waveforms.
    """

    def __init__(self, voice: str, cache_dir: Path, sample_rate: int = TARGET_SR) -> None:
        """Initialize the backend and create the cache directory.

        Args:
            voice: edge-tts voice name.
            cache_dir: Cache directory (created if missing).
            sample_rate: Output sample rate in Hz.
        """
        self.voice = voice
        self.voice_id = voice
        self.sample_rate = sample_rate
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def cache_path(self, word: str) -> Path:
        """Return the cache file path for (voice, word).

        Args:
            word: Word to look up.

        Returns:
            Path to the cached ``.npy`` waveform.
        """
        digest = hashlib.md5(word.encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"{_safe_name(self.voice)}__{word.lower()}__{digest}.npy"

    def has(self, word: str) -> bool:
        """Check whether (voice, word) is already synthesized.

        Args:
            word: Word to check.

        Returns:
            True when the cache file exists.
        """
        return self.cache_path(word).exists()

    def synthesize(self, word: str) -> np.ndarray:
        """Load the cached waveform for a word.

        Args:
            word: Word to synthesize (must be pre-rendered via
                :meth:`synthesize_many`).

        Returns:
            1-D float32 waveform at ``sample_rate``.

        Raises:
            FileNotFoundError: When the word was never cached.
        """
        path = self.cache_path(word)
        if not path.exists():
            raise FileNotFoundError(
                f"edge-tts cache miss for word '{word}' (voice {self.voice}); "
                f"run the tts stage first: {path}"
            )
        return np.load(path).astype(np.float32)

    async def _synth_one(self, sem: asyncio.Semaphore, word: str, text: str, retries: int = 3) -> bool:
        """Render one word with bounded concurrency and retries.

        Args:
            sem: Concurrency semaphore.
            word: Cache key word.
            text: Text to actually speak (may differ, e.g. punctuated).
            retries: Max attempts per word.

        Returns:
            True on success, False when every attempt failed.
        """
        import edge_tts

        async with sem:
            for attempt in range(retries):
                try:
                    chunks: list[bytes] = []
                    comm = edge_tts.Communicate(text, self.voice)
                    async for chunk in comm.stream():
                        if chunk.get("type") == "audio" and chunk.get("data"):
                            chunks.append(chunk["data"])
                    if not chunks:
                        raise RuntimeError("empty audio stream")
                    audio = b"".join(chunks)
                    import io

                    x, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=False)
                    if sr != TARGET_SR:
                        x = resample(np.asarray(x, dtype=np.float32), sr, TARGET_SR)
                    x = _trim_silence(np.asarray(x, dtype=np.float32), TARGET_SR)
                    if x.size < int(0.05 * TARGET_SR) or float(np.max(np.abs(x))) < 1e-3:
                        raise RuntimeError("degenerate audio (too short/quiet)")
                    peak = float(np.max(np.abs(x)))
                    x = (x / peak * 0.9).astype(np.float32)
                    np.save(self.cache_path(word), x)
                    return True
                except Exception:  # noqa: BLE001 - retry with backoff
                    if attempt == retries - 1:
                        return False
                    await asyncio.sleep(1.5 * (attempt + 1))
        return False

    def synthesize_many(self, words: list[str], concurrency: int = 8, pad: bool = False) -> dict:
        """Pre-render a word pool (skipping cached entries).

        Args:
            words: Words to synthesize.
            concurrency: Max parallel requests.
            pad: Speak ``"the word <w>."`` instead of the bare word (helps
                edge-tts prosody for very short/rare tokens).

        Returns:
            Dict with n_total, n_cached, n_new, n_failed, failed (word list).
        """
        todo = [w for w in words if not self.has(w)]
        failed: list[str] = []
        if todo:

            async def run() -> None:
                sem = asyncio.Semaphore(concurrency)
                tasks = [
                    self._synth_one(sem, w, f"the word {w}." if pad else w)
                    for w in todo
                ]
                results = await asyncio.gather(*tasks)
                failed.extend(w for w, ok in zip(todo, results) if not ok)

            asyncio.run(run())
        return {
            "n_total": len(words),
            "n_cached": len(words) - len(todo),
            "n_new": len(todo) - len(failed),
            "n_failed": len(failed),
            "failed": failed,
        }


def make_backend_for_voice(voice: str, cache_dir: Path) -> EdgeTTSBackend:
    """Convenience constructor for one voice.

    Args:
        voice: edge-tts voice name.
        cache_dir: Cache directory.

    Returns:
        Configured :class:`EdgeTTSBackend`.
    """
    return EdgeTTSBackend(voice, cache_dir)