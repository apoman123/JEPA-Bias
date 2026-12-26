"""Tests for the v2.3 headline filler + the track-grouped §F renderer.

Covers: exact per-item precision inversion (round-trip against the real
zh_lang harness function + randomized edge cases), the h2h verdict rule,
mean±std formatting, and the two-track table rendering (track-membership
filtering, ours-row highlight, ⟨pending⟩ degradation).
"""
from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "experiments"))

import final_v23_fill_headline as fill  # noqa: E402


def _load_ws6():
    """Import scripts/ws6_build_final_report.py by path (not a package).

    Returns:
        The imported ws6 module object.
    """
    spec = importlib.util.spec_from_file_location(
        "ws6_build_final_report",
        REPO / "scripts" / "ws6_build_final_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_precision_inversion_roundtrip_random():
    """The per-item F1 inversion recovers P exactly on the harness domain.

    Harness semantics: R=0 forces P=0 (nothing preserved), and for R>0 the
    denominator 2R-F1 = 2R^2/(P+R) > 0, so the inversion is well-defined.
    """
    rng = random.Random(123)
    for _ in range(300):
        r = rng.choice([0.0, 0.25, 0.5, 1.0, rng.random()])
        p = 0.0 if r == 0.0 else rng.choice(
            [0.0, 0.25, 0.5, 1.0, rng.random()])
        f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        got = fill.derive_precision_from_items([r], [f])[0]
        assert abs(got - p) < 1e-9, (p, r, f, got)


def test_precision_inversion_matches_zh_lang():
    """Round-trip against the real zh_lang harness metric (incl. false-ins)."""
    import zh_lang
    ref = list("北京天气")
    occ = [("北京", 0.0, 1.0)]
    cases = [
        # (hyp, bias list, expected precision from the harness definition)
        (list("北京北京天气"), ["北京"], 0.5),  # one false insertion
        (list("北京天气"), ["北京"], 1.0),      # clean preservation
        (list("上海天气"), ["北京"], 0.0),      # nothing preserved -> P=0
    ]
    for hyp, bias, expect_p in cases:
        r, p, f = zh_lang.zh_hotword_recall_f1(occ, ref, hyp, bias)
        assert abs(p - expect_p) < 1e-12, (hyp, p, expect_p)
        got = fill.derive_precision_from_items([r], [f])[0]
        assert abs(got - p) < 1e-12, (hyp, r, f, got, p)


def test_precision_inversion_length_mismatch_raises():
    """A per-item length mismatch must fail loudly, not silently."""
    try:
        fill.derive_precision_from_items([0.5, 1.0], [0.5])
    except ValueError:
        return
    raise AssertionError("expected ValueError on length mismatch")


def test_h2h_verdict_rule():
    """Higher-is-better for precision/recall; lower for false_accept."""
    assert fill.h2h_verdict("recall", 0.02) == "win"
    assert fill.h2h_verdict("recall", -0.02) == "loss"
    assert fill.h2h_verdict("recall", 0.001) == "tie"
    assert fill.h2h_verdict("precision", 0.006) == "win"
    assert fill.h2h_verdict("false_accept", -0.006) == "win"
    assert fill.h2h_verdict("false_accept", 0.006) == "loss"
    assert fill.h2h_verdict("false_accept", 0.0) == "tie"


def test_mean_std_format():
    """Cells format as mean±std with 4 decimals (population std)."""
    assert fill._mean_std([0.3042, 0.3042, 0.3042]) == "0.3042±0.0000"
    assert fill._mean_std([0.1, 0.2]).startswith("0.1500±")


def test_track_tables_render():
    """Two track tables: membership filtering + highlight + pending cells."""
    ws6 = _load_ws6()
    data = {"main_table": {"jepa": {"en": {"recall": "0.3042±0.0024"}}}}
    html_out = ws6.final_main_table_html(data)
    assert "F.1a EN track" in html_out and "F.1b ZH track" in html_out
    en_part, zh_part = html_out.split("F.1b ZH track")
    # EN-only methods appear in the EN table only
    assert "DVPA confidence gate" in en_part
    assert "DVPA confidence gate" not in zh_part
    assert "TCPGen" in en_part and "TCPGen" not in zh_part
    # ZH-only methods appear in the ZH table only
    assert "CBCB" in zh_part and "CBCB" not in en_part
    # ours-row highlight present in both tables
    assert "ours-row" in en_part and "ours-row" in zh_part
    # the filled EN recall cell renders; everything else degrades to pending
    assert "0.3042±0.0024" in en_part
    assert "⟨pending⟩" in html_out


def test_zh_fragment_ingestion():
    """Pending markers drop; jepa_utt remaps to the schema 'jepa' row."""
    import json as _json
    import tempfile
    frag = {"main_table": {
        "no_gate": {"zh": {
            "recall": "0.1300±0.0000", "f1": "0.1300±0.0000",
            "precision": "0.1300±0.0000", "false_accept": "0.0033±0.0000",
            "cer": "0.2663±0.0000"}},
        "afg_zh": {"zh": {"recall": "0.1742±0.0031",
                          "precision": "pending: per-item arrays missing"}},
        "jepa_utt": {"zh": {"recall": "pending: WS-B glue + GPU decode"}},
        "cbcb_zh_cascade": {"zh": {"recall": "0.1617±0.0024"}},
    }}
    with tempfile.TemporaryDirectory() as td:
        frag_dir = Path(td) / "final_v23"
        frag_dir.mkdir()
        (frag_dir / "zh_unified__v23.json").write_text(_json.dumps(frag))
        out = fill.zh_blocks_from_fragment(Path(td))
    # real cells survive; pending cells drop to nothing (renderer pending)
    assert out["no_gate"]["zh"]["recall"] == "0.1300±0.0000"
    assert out["afg_zh"]["zh"] == {"recall": "0.1742±0.0031"}
    # an all-pending fragment method produces no block at all
    assert "jepa" not in out
    # unknown fragment keys stay out of the main table
    assert "cbcb_zh_cascade" not in out


def test_zh_fragment_absent():
    """A missing fragment degrades to {} (all ZH cells render pending)."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        assert fill.zh_blocks_from_fragment(Path(td)) == {}


def test_headline_status_dynamic():
    """final only when every expected cell + both h2h blocks are filled."""
    import json as _json
    # main_table shape = method -> track -> cells (as the builder emits)
    data: dict = {}
    for m in fill.EXPECTED_EN_METHODS:
        data.setdefault(m, {})["en"] = {
            k: "0.1±0.0" for k in
            ("recall", "f1", "precision", "false_accept", "wer")}
    for m in fill.EXPECTED_ZH_METHODS:
        data.setdefault(m, {})["zh"] = {
            k: "0.1±0.0" for k in
            ("recall", "f1", "precision", "false_accept", "cer")}
    h2h = {lang: {m: {"jepa": "0.1", "afg": "0.1", "delta": "+0.0",
                      "verdict": "tie"}
                  for m in fill.H2H_METRICS} for lang in ("en", "zh")}
    assert fill._headline_status(data, h2h) == "final"
    # one missing EN cell -> interim (deep copy: never mutate the fixture)
    partial = _json.loads(_json.dumps(data))
    del partial["tcpogen_en"]["en"]["wer"]
    assert fill._headline_status(partial, h2h) == "interim"
    # a missing zh head-to-head block -> interim
    assert fill._headline_status(data, {"en": h2h["en"]}) == "interim"