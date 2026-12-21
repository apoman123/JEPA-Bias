"""Integration: unified arrow conversion round-trips (datasets + soundfile).

Covers records_to_arrow/verify_arrow_dir, convert_paired_wavs (OpenSLR-style
tree) and convert_lhotse_cuts (WenetSpeech-style jsonl.gz + tar.gz) on small
synthetic fixtures — no network, deterministic.
"""

import gzip
import io
import json
import tarfile

import numpy as np
import pytest

datasets = pytest.importorskip("datasets")
sf = pytest.importorskip("soundfile")

from prever_bias.data.download import (  # noqa: E402
    convert_lhotse_cuts,
    convert_paired_wavs,
    pair_transcripts_and_audio,
    records_to_arrow,
    row_to_record,
    verify_arrow_dir,
    wav_bytes_from_array,
)


def _tone_wav_bytes(sr: int = 16000, seconds: float = 0.5) -> bytes:
    """A deterministic 16 kHz tone as WAV bytes."""
    arr = (np.sin(np.linspace(0, 200, int(sr * seconds))) * 0.2).astype(np.float32)
    return wav_bytes_from_array(arr, sr)


def test_records_roundtrip(tmp_path):
    """record -> arrow -> verify keeps schema, rows, split and decodable audio."""
    rec = row_to_record(
        {"id": "u1", "text": "hello", "file": {"bytes": _tone_wav_bytes(), "path": None}},
        "test",
        "ds",
    )
    stats = records_to_arrow([rec], tmp_path / "ds")
    assert stats["n_rows"] == 1
    v = verify_arrow_dir(tmp_path / "ds")
    assert v["n_rows"] == 1
    assert v["splits"] == ["test"]
    assert v["audio_checks_ok"] is True
    assert v["hours"] == pytest.approx(0.5 / 3600, abs=1e-4)


def test_convert_paired_wavs(tmp_path):
    """OpenSLR-style extracted tree -> unified arrow (unpaired files skipped)."""
    root = tmp_path / "raw" / "spk1"
    root.mkdir(parents=True)
    (root / "u1.wav").write_bytes(_tone_wav_bytes())
    (root / "u1.trn").write_text("第一句話", encoding="utf-8")
    (root / "u2.trn").write_text("no audio here", encoding="utf-8")  # unpaired -> ignored
    pairs = pair_transcripts_and_audio(tmp_path / "raw")
    stats = convert_paired_wavs(pairs, tmp_path / "out", "st_cmds")
    assert stats["n_rows"] == 1 and stats["n_skipped"] == 0
    v = verify_arrow_dir(tmp_path / "out")
    assert v["n_rows"] == 1
    assert v["splits"] == ["test"]


def test_convert_lhotse_cuts(tmp_path):
    """WenetSpeech-style cuts: valid cut converted, bad json skipped, missing audio counted."""
    cuts = [
        {"id": "c1", "supervisions": [{"text": "測試", "start": 0.0, "duration": 0.5}], "recording": {"id": "uuid-1"}},
        {"id": "c2", "supervisions": [{"text": "missing", "start": 0.0, "duration": 0.5}], "recording": {"id": "uuid-X"}},
    ]
    jl = tmp_path / "cuts_TEST_fixed.00000000.jsonl.gz"
    with gzip.open(jl, "wt", encoding="utf-8") as f:
        f.write(json.dumps(cuts[0]) + "\n")
        f.write("not-json\n")
        f.write(json.dumps(cuts[1]) + "\n")
    tar_path = tmp_path / "cuts_TEST_fixed.00000000.tar.gz"
    payload = _tone_wav_bytes()
    with tarfile.open(tar_path, "w:gz") as tf:
        info = tarfile.TarInfo("uuid-1.wav")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    stats = convert_lhotse_cuts([(jl, "test")], [tar_path], tmp_path / "ws", "wenespeech_subset")
    assert stats["n_rows"] == 1
    assert stats["n_missing_audio"] == 1
    assert stats["n_skipped"] == 1
    v = verify_arrow_dir(tmp_path / "ws")
    assert v["splits"] == ["test"]
    assert v["n_rows"] == 1