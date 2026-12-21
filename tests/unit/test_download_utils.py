"""Unit tests: network-free dataset utilities (vocab builders, synthetic assets, parsers)."""

import io
import gzip
import json
import tarfile

import numpy as np
import pytest

from prever_bias.data.download import (
    FALLBACK_HOMOPHONES,
    entity_like_words,
    lhotse_cut_fields,
    pair_transcripts_and_audio,
    parse_openslr_archives,
    rare_words_from_transcripts,
    row_to_record,
    synthesize_noise,
    synthesize_rir,
    tokenize_en,
    zh_homophone_pairs,
    zh_hotword_candidates,
)


def test_tokenize_en():
    """Lowercase alphabetic tokenization keeps apostrophes."""
    assert tokenize_en("Hello, WORLD's 42!") == ["hello", "world's"]


def test_rare_words_deterministic_split():
    """Rare5k-style split: common block, then rare block, tie-break alphabetical."""
    texts = ["alpha beta beta", "gamma beta gamma delta", "epsilon zeta"]
    out = rare_words_from_transcripts(texts, n_common=1, n_rare=2)
    # freqs: beta 3, gamma 2, then alpha/delta/epsilon/zeta at 1 (alphabetical)
    assert out["common"] == ["beta"]
    assert out["rare"] == ["gamma", "alpha"]
    assert out["n_tokens"] == 9
    assert out == rare_words_from_transcripts(texts, n_common=1, n_rare=2)


def test_entity_like_words():
    """Non-initial capitalized tokens become candidates; sentence-initial excluded."""
    texts = [
        "The Quarterly Report shows growth.",
        "Amazon announced a merger with Yahoo.",
        "Report growth quarterly.",
    ]
    ents = entity_like_words(texts, n=10)
    assert "quarterly" in ents and "report" in ents and "yahoo" in ents
    assert "amazon" not in ents  # sentence-initial capitalization excluded
    assert "the" not in ents
    assert entity_like_words(["Apple pie is nice."], n=5) == []


def test_zh_hotword_candidates():
    """Character n-gram candidates respect min_freq and length bounds."""
    texts = ["机器学习模型", "机器学习很好", "深度学习方法"]
    cands = zh_hotword_candidates(texts, n=50, min_len=2, max_len=4, min_freq=2)
    assert "机器学习" in cands  # freq 3
    assert "机器" in cands
    assert all(len(c) >= 2 for c in cands)


def test_noise_generators_deterministic_and_bounded():
    """White/pink/brown noise: shape, dtype, determinism, amplitude bound."""
    a = synthesize_noise(0.5, sr=16000, kind="white", seed=1)
    b = synthesize_noise(0.5, sr=16000, kind="white", seed=1)
    assert a.shape == (8000,) and a.dtype == np.float32
    assert np.array_equal(a, b)
    assert float(np.max(np.abs(a))) <= 0.95 + 1e-6
    for kind in ("pink", "brown"):
        c = synthesize_noise(0.2, sr=16000, kind=kind, seed=2)
        assert c.size == 3200 and float(np.max(np.abs(c))) <= 0.95 + 1e-6
    with pytest.raises(ValueError):
        synthesize_noise(0.1, kind="purple")
    with pytest.raises(ValueError):
        synthesize_noise(0.0)


def test_rir_exponential_decay():
    """Synthetic RIR: peak-normalized, energy decays over time."""
    r = synthesize_rir(1.0, sr=16000, decay=8.0, seed=3)
    assert r.size == 16000 and r.dtype == np.float32
    assert float(np.max(np.abs(r))) == pytest.approx(1.0, abs=1e-5)
    half = r.size // 2
    rms_first = float(np.sqrt(np.mean(r[:half] ** 2)))
    rms_second = float(np.sqrt(np.mean(r[half:] ** 2)))
    assert rms_first > rms_second


def test_homophone_pairs_fallback_deterministic():
    """Fallback pairs come from bundled groups; deterministic given seed."""
    p1 = zh_homophone_pairs(None, n_pairs=10, seed=7)
    p2 = zh_homophone_pairs(None, n_pairs=10, seed=7)
    assert p1 == p2
    assert 0 < len(p1) <= 10
    groups = {s: set(cs) for s, cs in FALLBACK_HOMOPHONES}
    for pair in p1:
        assert pair["source"] == "fallback"
        assert pair["a"] != pair["b"]
        assert pair["a"] in groups[pair["syllable"]]
        assert pair["b"] in groups[pair["syllable"]]


def test_homophone_pairs_pypinyin_path():
    """With a pool containing homophones, pypinyin path produces pairs."""
    pytest.importorskip("pypinyin")
    pairs = zh_homophone_pairs("意思是容易", n_pairs=50, seed=0)
    assert pairs
    assert all(p["source"] == "pypinyin" for p in pairs)
    # 意/易 share syllable yì
    assert any(p["syllable"].startswith("y") for p in pairs)


def test_parse_openslr_archives():
    """Archive URL extraction keeps wanted extensions, sorted, unique."""
    html = (
        '<a href="https://x.org/resources/33/data_aishell.tgz">tgz</a>'
        '<a href="https://x.org/resources/33/data.zip">zip</a>'
        '<a href="https://x.org/other.txt">txt</a>'
        '<a href="https://x.org/resources/33/data.zip">dup</a>'
    )
    urls = parse_openslr_archives(html)
    assert urls == ["https://x.org/resources/33/data.zip", "https://x.org/resources/33/data_aishell.tgz"]


def test_pair_transcripts_and_audio(tmp_path):
    """Audio/transcript pairing by stem; unpaired audio ignored."""
    spk = tmp_path / "spk1"
    spk.mkdir()
    (spk / "utt1.wav").write_bytes(b"RIFF")
    (spk / "utt1.trn").write_text("hello", encoding="utf-8")
    (spk / "utt2.wav").write_bytes(b"RIFF")  # no transcript -> not paired
    pairs = pair_transcripts_and_audio(tmp_path)
    assert len(pairs) == 1
    assert pairs[0][0].name == "utt1.wav"
    assert pairs[0][1].name == "utt1.trn"


def test_lhotse_cut_fields():
    """Defensive lhotse cut parsing: valid cut, missing text, missing uuid."""
    cut = {
        "id": "c1",
        "supervisions": [{"text": "你好", "start": 0.5, "duration": 2.0}],
        "recording": {"id": "uuid-1"},
    }
    f = lhotse_cut_fields(cut)
    assert f is not None
    assert f["uuid"] == "uuid-1" and f["text"] == "你好" and f["start"] == 0.5
    assert f["duration"] == 2.0
    no_text = {"id": "c2", "supervisions": [{"text": ""}], "recording": {"id": "u"}}
    assert lhotse_cut_fields(no_text) is None
    no_uuid = {"id": "c3", "supervisions": [{"text": "x"}], "recording": {}}
    assert lhotse_cut_fields(no_uuid) is None


def test_row_to_record_with_wav_bytes():
    """HF row -> unified record: id/split/speaker/duration mapping."""
    sf = pytest.importorskip("soundfile")
    arr = (np.sin(np.linspace(0, 100, 8000)) * 0.1).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, arr, 16000, format="WAV", subtype="PCM_16")
    row = {"id": "utt-1", "text": "hello world", "file": {"bytes": buf.getvalue(), "path": None}, "speaker_id": "spk"}
    rec = row_to_record(row, "test-clean", "librispeech_rare5k", sr_target=16000)
    assert rec is not None
    assert rec["audio_id"] == "librispeech_rare5k:utt-1"
    assert rec["split"] == "test-clean" and rec["speaker"] == "spk"
    assert rec["duration_s"] == pytest.approx(0.5, abs=0.01)
    assert rec["text"] == "hello world"
    # empty text / missing audio -> None
    assert row_to_record({"id": "x", "text": "  ", "file": row["file"]}, "test", "p") is None
    assert row_to_record({"id": "x", "text": "hi"}, "test", "p") is None


def test_cuts_tar_roundtrip_fixture(tmp_path):
    """A synthetic cuts jsonl+tar fixture parses end to end via lhotse fields."""
    cut = {
        "id": "c1",
        "supervisions": [{"text": "測試", "start": 0.0, "duration": 0.25}],
        "recording": {"id": "uuid-9"},
    }
    jl = tmp_path / "cuts_TEST.00000000.jsonl.gz"
    with gzip.open(jl, "wt", encoding="utf-8") as f:
        f.write(json.dumps(cut) + "\n")
    sf = pytest.importorskip("soundfile")
    wav = io.BytesIO()
    sf.write(wav, np.zeros(4000, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
    tar_path = tmp_path / "cuts_TEST.00000000.tar.gz"
    payload = wav.getvalue()
    with tarfile.open(tar_path, "w:gz") as tf:
        info = tarfile.TarInfo("uuid-9.wav")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    # parse back through the same path the converter uses
    with gzip.open(jl, "rt", encoding="utf-8") as f:
        fields = lhotse_cut_fields(json.loads(f.readline()))
    assert fields and fields["uuid"] == "uuid-9"
    with tarfile.open(tar_path, "r:gz") as tf:
        names = {m.name for m in tf if m.isfile()}
    assert "uuid-9.wav" in names