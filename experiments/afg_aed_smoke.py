"""B1.2 smoke: FireRedASR-AED-L load + AISHELL zh decode sanity (CER).

Loads the freshly downloaded AED-L weights (Apache-2.0; /data/apoman/
models/FireRedASR-AED-L) through the FireRedASR package (asr_type "aed",
supported by the local clone), transcribes a few AISHELL-1 dev samples,
and reports CER against the arrow transcripts. Also reports VRAM +
decode speed for the B1.2 wiring budget.

Run (server): CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python
experiments/afg_aed_smoke.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FIRERED_SRC = Path("/home/apoman/FireRedASR")
MODEL_DIR = "/data/apoman/models/FireRedASR-AED-L"


def main() -> int:
    import numpy as np
    import torch

    if str(FIRERED_SRC) not in sys.path:
        sys.path.insert(0, str(FIRERED_SRC))
    torch.serialization.add_safe_globals([__import__("argparse").Namespace])
    from fireredasr.models.fireredasr import FireRedAsr

    t0 = time.time()
    model = FireRedAsr.from_pretrained("aed", MODEL_DIR)
    print(f"[aed-smoke] loaded in {time.time() - t0:.1f}s")

    # AISHELL-1 dev samples from the arrow dataset (text + audio bytes)
    import glob

    import pyarrow as pa
    import pyarrow.ipc as ipc
    texts, wavs = [], []
    for path in sorted(glob.glob(str(REPO / "data/hf/aishell1/data-*.arrow"))):
        if len(wavs) >= 8:
            break
        with pa.memory_map(path) as src:
            try:
                reader = ipc.open_stream(src)
            except Exception:  # noqa: BLE001
                continue
            while len(wavs) < 8:
                try:
                    batch = reader.read_next_batch()
                except StopIteration:
                    break
                if batch is None:
                    break
                splits = batch.column("split").to_pylist()
                for i, s in enumerate(splits):
                    if s != "dev" or len(wavs) >= 8:
                        continue
                    ab = batch.column("audio_bytes")[i].as_py()
                    sr = int(batch.column("sampling_rate")[i].as_py())
                    import io
                    import wave
                    with wave.open(io.BytesIO(ab), "rb") as wf:
                        assert wf.getframerate() == sr
                        frames = wf.readframes(wf.getnframes())
                    pcm = np.frombuffer(frames, dtype=np.int16).astype(
                        np.float32) / 32768.0
                    wavs.append(pcm)
                    texts.append(str(batch.column("text")[i].as_py()))
    print(f"[aed-smoke] samples: {len(wavs)}")

    # transcribe takes WAV PATHS -> dump to temp files
    import tempfile
    tmpdir = Path(tempfile.mkdtemp(prefix="aed_smoke_"))
    paths = []
    for i, w in enumerate(wavs):
        p = tmpdir / f"utt{i}.wav"
        import wave
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes((np.clip(w, -1, 1) * 32767).astype(np.int16).tobytes())
        paths.append(str(p))

    t0 = time.time()
    results = model.transcribe([f"utt{i}" for i in range(len(paths))], paths,
                               args={"use_gpu": True, "beam_size": 1})
    wall = time.time() - t0
    print(f"[aed-smoke] transcribed {len(paths)} in {wall:.1f}s")

    # results structure: list of (uttid, hyp, tokens?) -- inspect
    hyps = []
    for r in results:
        if isinstance(r, (tuple, list)):
            hyps.append(str(r[1]) if len(r) > 1 else str(r[0]))
        else:
            hyps.append(str(r))
    errs = tot = 0
    for hyp, ref in zip(hyps, texts):
        ref_c = ref.replace(" ", "")
        hyp_c = "".join(c for c in hyp if "\u4e00" <= c <= "\u9fff")
        e = abs(len(hyp_c) - len(ref_c))
        m = min(len(hyp_c), len(ref_c))
        e += sum(1 for a, b in zip(hyp_c[:m], ref_c[:m]) if a != b)
        errs += e
        tot += max(len(ref_c), 1)
    cer = errs / max(tot, 1)
    print(f"[aed-smoke] char CER (dev, greedy): {cer:.4f}")
    for h, r in list(zip(hyps, texts))[:3]:
        print(f"  hyp: {h[:60]}\n  ref: {r[:60]}")
    if torch.cuda.is_available():
        print(f"[aed-smoke] peak VRAM: "
              f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print("AED_SMOKE_OK" if cer < 0.15 else "AED_SMOKE_CER_HIGH")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())