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


def test_track_table_rows_have_td_cells():
    """Regression: every data row wraps all 5 metric cells in <td>.

    _track_table_html previously concatenated bare _hcell() text after the
    method <td>, rendering the numbers as a stray line above the table with
    empty cells. Assert structure, not just presence.
    """
    import re
    ws6 = _load_ws6()
    data = {"main_table": {"jepa": {"en": {"recall": "0.3042±0.0024",
                                           "f1": "0.2582±0.0021",
                                           "precision": "0.2572±0.0021",
                                           "false_accept": "0.0000±0.0000",
                                           "wer": "0.3586±0.0095"},
                                   "zh": {"recall": "0.1567±0.0024",
                                          "f1": "0.1567±0.0024",
                                          "precision": "0.1567±0.0024",
                                          "false_accept": "0.0033±0.0000",
                                          "cer": "0.2635±0.0018"}}}}
    html_out = ws6.final_main_table_html(data)
    rows = re.findall(r"<tr[^>]*>.*?</tr>", html_out, flags=re.S)
    data_rows = [r for r in rows if "<td>" in r]
    assert len(data_rows) >= 2  # at least one data row per track
    for row in data_rows:
        assert row.count("<td>") == 6, row
        assert row.count("</td>") == 6, row
        remainder = re.sub(r"<td>.*?</td>", "", row, flags=re.S)
        assert "±" not in remainder, f"bare numeric text outside <td>: {row}"
    # filled values land inside cells
    assert "<td>0.3042±0.0024</td>" in html_out
    assert "<td>0.2635±0.0018</td>" in html_out


def _sens_fixture():
    """Minimal sensitivity artifact: alpha4 control + alpha2 + topk10."""
    def pol(key, label, recall, wer, reg):
        return {
            "key": key, "label": label,
            "cells": {"recall": recall, "f1": "0.1967±0.0031",
                      "precision": "0.1967±0.0031", "false_accept": "0.0000±0.0000",
                      "wer": wer, "u_wer": "0.2311±0.0112", "b_wer": "0.8275±0.0020"},
            "ower_regression_vs_no_gate": reg,
        }
    return {"policies": [
        pol("alpha4", "JEPA-Bias @ alpha=4.0 (primary, F.1a)",
            "0.3042±0.0024", "0.3586±0.0095", "0.2430±0.0095"),
        pol("alpha3", "JEPA-Bias @ alpha=3.0 (full-list, F.1a primary)",
            "0.2492±0.0012", "0.2307±0.0062", "0.1151±0.0062"),
        pol("alpha2.25", "JEPA-Bias @ alpha=2.25 (full-list, F.1a primary)",
            "0.2058±0.0024", "0.1397±0.0033", "0.0241±0.0033"),
        pol("alpha2", "JEPA-Bias @ alpha=2.0 (full-list)",
            "0.1975±0.0020", "0.1397±0.0033", "0.0241±0.0033"),
        pol("topk10", "JEPA-Bias @ disc top-K 10",
            "0.2133±0.0072", "0.1755±0.0123", "0.0599±0.0123"),
    ]}


def test_operating_point_sensitivity_html():
    """Sensitivity table: 9 <td> per row, control highlighted, note injected."""
    import re
    ws6 = _load_ws6()
    html_out = ws6.final_operating_point_sensitivity_html(_sens_fixture())
    assert "F.1a 操作點敏感度" in html_out
    rows = re.findall(r"<tr[^>]*>.*?</tr>", html_out, flags=re.S)
    data_rows = [r for r in rows if "<td>" in r]
    assert len(data_rows) == 5
    for row in data_rows:
        assert row.count("<td>") == 9, row
        assert row.count("</td>") == 9, row
    assert "class='ours-row'" in data_rows[2]  # alpha2.25 Pareto primary
    assert "<td>0.2058±0.0024</td>" in html_out
    assert "<td>0.2492±0.0012</td>" in html_out
    assert "<td>0.1975±0.0020</td>" in html_out
    assert "<td>0.1397±0.0033</td>" in html_out
    assert "0.0241±0.0033" in html_out and "0.198-0.249" in html_out
    # absent artifact degrades to ""
    assert ws6.final_operating_point_sensitivity_html(None) == ""
    assert ws6.final_operating_point_sensitivity_html({}) == ""


def test_main_table_inserts_sensitivity_between_tracks():
    """Sensitivity renders between F.1a (EN) and F.1b (ZH) when provided."""
    ws6 = _load_ws6()
    data = {"main_table": {"jepa": {"en": {"recall": "0.3042±0.0024"},
                                    "zh": {"recall": "0.1567±0.0024"}}}}
    html_out = ws6.final_main_table_html(data, _sens_fixture())
    i_en = html_out.find("F.1a EN track")
    i_sens = html_out.find("operating-point sensitivity")
    i_zh = html_out.find("F.1b ZH track")
    assert 0 <= i_en < i_sens < i_zh
    # without sensitivity, only the two track tables render
    assert "operating-point sensitivity" not in ws6.final_main_table_html(data)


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


def _versatility_fixture():
    """Minimal realistic versatility artifact for the §G renderer tests."""
    return {
        "meta": {
            "gate_shared_note": "SHARED BY CONSTRUCTION: one gate.",
            "b3_scope_note": "bias lists are text/g2p-based.",
            "f1b_note": "F.1b stays firered-canonical.",
        },
        "gate_metrics_shared": {
            "car_utt_n100": {"auc": 0.5469, "fpr_at_95tpr": 0.89,
                             "ece_iso_cv5": 0.0519, "ece_platt_cv5": 0.055},
            "car_word": {"auc": 0.6622, "fpr_at_95tpr": 0.7741,
                         "ece_iso_cv5": 0.0027, "ece_platt_cv5": 0.0024},
            "jepa_utt_n100": {"auc": 0.9749, "fpr_at_95tpr": 0.1125,
                              "ece_iso_cv5": 0.0466, "ece_platt_cv5": 0.0719},
            "jepa_word": {"auc": 0.7572, "fpr_at_95tpr": 0.5082,
                          "ece_iso_cv5": 0.0133, "ece_platt_cv5": 0.0027},
        },
        "backbones": {
            "whisper-large-v3": {
                "basis_id": "whisper-ws3-bilingual-v1",
                "note": "SECONDARY decode basis.",
                "status": "filled",
                "arms": {
                    "no_gate": {"100": {"recall": "0.3025±0.0000",
                                        "false_accept": "0.0011±0.0016",
                                        "cer": "0.5628±0.0000"}},
                    "jepa_utt": {"100": {"recall": "0.4492±0.0096",
                                         "false_accept": "0.0000±0.0000",
                                         "cer": "0.7880±0.0077"}}},
            },
            "FireRedASR-LLM-L": {
                "basis_id": "firered-zh-v1", "note": "", "status": "filled",
                "arms": {
                    "no_gate": {"100": {"recall": "0.1300±0.0000",
                                        "false_accept": "0.0033±0.0000",
                                        "cer": "0.2663±0.0000"}},
                    "jepa_utt": {"100": {"recall": "0.1567±0.0024",
                                         "false_accept": "0.0033±0.0000",
                                         "cer": "0.2635±0.0018"}}},
            },
            "OSUM": {
                "basis_id": "osum-zh-v1", "note": "", "status": "filled",
                "arms": {
                    "no_gate": {"100": {"recall": "0.1350±0.0000",
                                        "false_accept": "0.0011±0.0016",
                                        "cer": "0.2553±0.0000"}},
                    "jepa_utt": {"100": {"recall": "0.1692±0.0012",
                                         "false_accept": "0.0011±0.0016",
                                         "cer": "0.2510±0.0004"}}},
            },
            "Kimi-Audio-7B": {
                "basis_id": "kimi-zh-v1", "note": "", "status": "pending",
                "arms": {},
            },
        },
    }


def test_wsb_versatility_renders_criterion_met():
    """§G: MET banner + computed verdicts/lifts + Kimi boundary block."""
    import json as _json
    import tempfile
    ws6 = _load_ws6()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "wsb_versatility"
        d.mkdir()
        (d / "versatility_table.json").write_text(
            _json.dumps(_versatility_fixture()))
        html_out = ws6.wsb_versatility_html(Path(td))
    # criterion banner: 2 filled non-whisper backbones -> MET
    assert "適用性判據 MET" in html_out
    assert "FireRedASR-LLM-L" in html_out and "OSUM" in html_out
    # gate verdicts computed from the fixture (not hand-typed)
    assert "+0.4280" in html_out       # AUC delta jepa_utt_n100 vs car_utt_n100
    assert "-87.4%" in html_out        # FPR@95%TPR delta percent
    assert "+0.0950" in html_out       # word-gate AUC delta
    assert "NOT MET" not in html_out   # every criterion met on this fixture
    # gate + e2e cells rendered verbatim from the artifact
    assert "0.9749" in html_out
    assert "0.4492±0.0096" in html_out
    assert "+0.1467" in html_out       # whisper lift 0.4492-0.3025
    assert "+0.0342" in html_out       # OSUM lift 0.1692-0.1350
    # Kimi pending -> qualitative boundary block, no fabricated cells
    assert "documented BOUNDARY" in html_out
    assert "SHARED BY CONSTRUCTION" in html_out


def test_wsb_versatility_verdict_computed_not_hardcoded():
    """Inverting the gate metrics must flip verdicts to NOT MET."""
    import json as _json
    import tempfile
    ws6 = _load_ws6()
    fix = _versatility_fixture()
    fix["gate_metrics_shared"]["jepa_utt_n100"] = {
        "auc": 0.50, "fpr_at_95tpr": 0.95,
        "ece_iso_cv5": 0.09, "ece_platt_cv5": 0.12}
    fix["gate_metrics_shared"]["jepa_word"] = {
        "auc": 0.60, "fpr_at_95tpr": 0.80,
        "ece_iso_cv5": 0.08, "ece_platt_cv5": 0.09}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "wsb_versatility"
        d.mkdir()
        (d / "versatility_table.json").write_text(_json.dumps(fix))
        html_out = ws6.wsb_versatility_html(Path(td))
    assert "NOT MET" in html_out
    # the >=2-backbone criterion is independent of gate metrics: still MET
    assert "適用性判據 MET" in html_out


def test_wsb_versatility_placeholder_when_absent():
    """No artifact -> graceful PENDING placeholder; nothing invented."""
    import tempfile
    ws6 = _load_ws6()
    with tempfile.TemporaryDirectory() as td:
        html_out = ws6.wsb_versatility_html(Path(td))
    assert "PENDING" in html_out
    assert "build_wsb_versatility.py" in html_out


def test_g1_table_renders_f1_precision_and_fa():
    """G.1 must carry recall/F1/precision/FA/CER for both arms (13 cells/row)."""
    import json
    import re
    import tempfile
    ws6 = _load_ws6()

    def block(recall, f1, precision, fa, cer):
        return {"recall": recall, "f1": f1, "precision": precision,
                "false_accept": fa, "cer": cer}

    data = {
        "meta": {},
        "gate_metrics_shared": {},
        "backbones": {
            "FireRedASR-LLM-L": {
                "status": "filled", "basis_id": "firered-zh-v1",
                "arms": {
                    "no_gate": {"100": block("0.1300±0.0000", "0.1300±0.0000",
                                             "0.1300±0.0000", "0.0033±0.0000",
                                             "0.2663±0.0000")},
                    "jepa_utt": {"100": block("0.1567±0.0024", "0.1567±0.0024",
                                              "0.1567±0.0024", "0.0033±0.0000",
                                              "0.2635±0.0018")},
                },
            },
        },
    }
    with tempfile.TemporaryDirectory() as td:
        art = Path(td)
        (art / "wsb_versatility").mkdir()
        (art / "wsb_versatility" / "versatility_table.json").write_text(
            json.dumps(data), encoding="utf-8")
        html_out = ws6.wsb_versatility_html(art)
    seg = html_out[html_out.find("G.1 依 backbone"):html_out.find("G.1 依 backbone") + 3000]
    for hdr in ("no_gate F1", "no_gate precision", "no_gate FA",
                "jepa_utt F1", "jepa_utt precision", "jepa_utt FA"):
        assert hdr in seg, hdr
    rows = re.findall(r"<tr[^>]*>.*?</tr>", seg, flags=re.S)
    data_rows = [r for r in rows if "<td>" in r]
    assert len(data_rows) == 1
    assert data_rows[0].count("<td>") == 13, data_rows[0]
    assert "<td>0.1567±0.0024</td>" in data_rows[0]  # jepa_utt F1/precision
    assert "<td>0.2635±0.0018</td>" in data_rows[0]  # jepa_utt CER
    assert "+0.0267" in data_rows[0]  # Δrecall lift


def test_en_jepa_primary_is_alpha225():
    """EN primary = balance-search Pareto point alpha=2.25 (same WER as 2.0)."""
    import final_v23_fill_headline as fill
    assert ("jepa", "phase4_balance", "full_list_a2.25") in fill.EN_SOURCES


def test_en_cell_phase4_alpha_deployable_point():
    """JEPA EN primary = Phase-4 alpha=2.0 block (deployable operating point).

    Fixture policy_alpha_results.json: identical per-seed blocks keyed by
    alpha string; en_cell must load the "2.0" block, invert precision per
    item, and format mean±std cells.
    """
    import json
    import tempfile

    def block():
        return {
            "hotword_recall": 2.0 / 3.0,
            "hotword_f1": 0.8,
            "anti_false_accept": 0.0,
            "overall_wer": 0.1397,
            "n_pos": 3,
            "per_item": {"recall": [1.0, 0.0, 1.0], "f1": [0.8, 0.0, 0.9]},
        }

    with tempfile.TemporaryDirectory() as td:
        art = Path(td)
        (art / "v2_phase4_ablations").mkdir()
        (art / "v2_phase4_ablations" / "policy_alpha_results.json").write_text(
            json.dumps({"seeds": {str(s): {"2.0": block()}
                                  for s in (20261221, 20261222, 20261223)}}),
            encoding="utf-8")
        _numerics, cells = fill.en_cell(art, "phase4_alpha", "2.0")
    assert cells["recall"] == "0.6667±0.0000"
    assert cells["f1"] == "0.8000±0.0000"
    assert cells["wer"] == "0.1397±0.0000"
    assert cells["false_accept"] == "0.0000±0.0000"
    # per-item inversion: (0.8/1.2 + 0 + 0.9/1.1) / 3 = 0.4949
    assert cells["precision"] == "0.4949±0.0000"


def _zh_sweep_fixture():
    """Minimal ZH policy sweep artifact: a1.0 loss + a2.0 win vs AFG."""
    def agg(r, f1, p, fa, cer):
        return {"hotword_recall": {"mean": r, "std": 0.0024},
                "hotword_f1": {"mean": f1, "std": 0.0024},
                "hotword_precision": {"mean": p, "std": 0.0024},
                "anti_false_accept": {"mean": fa, "std": 0.0},
                "cer": {"mean": cer, "std": 0.0018}}
    return {"grid": [
        {"point_id": "full_list_fpr0.01_a1",
         "point": {"policy": "full_list", "fpr": 0.01, "alpha": 1.0, "K": None},
         "aggregate": agg(0.1567, 0.1567, 0.1567, 0.0033, 0.2635),
         "afg_verdict": {"win": False, "per_metric": {
             "recall": "loss", "f1": "loss", "precision": "loss",
             "false_accept": "win", "cer": "win"}}},
        {"point_id": "full_list_fpr0.01_a2",
         "point": {"policy": "full_list", "fpr": 0.01, "alpha": 2.0, "K": None},
         "aggregate": agg(0.1783, 0.1783, 0.1783, 0.0033, 0.2662),
         "afg_verdict": {"win": True, "per_metric": {
             "recall": "win", "f1": "win", "precision": "win",
             "false_accept": "win", "cer": "win"}}},
        {"point_id": "full_list_fpr0.01_a3",
         "point": {"policy": "full_list", "fpr": 0.01, "alpha": 3.0, "K": None},
         "aggregate": agg(0.1933, 0.1931, 0.1929, 0.0033, 0.2666),
         "afg_verdict": {"win": True, "per_metric": {
             "recall": "win", "f1": "win", "precision": "win",
             "false_accept": "win", "cer": "win"}}},
    ]}


def test_zh_policy_sensitivity_html():
    """ZH sensitivity: 11-col grid, a2 highlighted, AFG verdicts rendered."""
    import json
    import re
    import tempfile
    ws6 = _load_ws6()
    with tempfile.TemporaryDirectory() as td:
        art = Path(td)
        (art / "wsb_zh").mkdir()
        (art / "wsb_zh" / "f1_zh_policy_sweep.json").write_text(
            json.dumps(_zh_sweep_fixture()), encoding="utf-8")
        html_out = ws6.final_zh_policy_sensitivity_html(art)
    assert "F.1b 操作點敏感度" in html_out
    rows = re.findall(r"<tr[^>]*>.*?</tr>", html_out, flags=re.S)
    data_rows = [r for r in rows if "<td>" in r]
    assert len(data_rows) == 3
    for row in data_rows:
        assert row.count("<td>") == 10, row
    assert "class='ours-row'" in data_rows[2]  # a3.0 sweep best point
    assert "<td>0.1933±0.0024</td>" in html_out
    assert "全勝 AFG" in html_out and "輸：" in html_out
    # absent artifact degrades to ""
    with tempfile.TemporaryDirectory() as td:
        assert ws6.final_zh_policy_sensitivity_html(Path(td)) == ""


def test_g1_firered_override_uses_alpha3():
    """G.1 FireRed jepa_utt must follow the F.1b alpha=3.0 best point."""
    import json
    import re
    import tempfile
    ws6 = _load_ws6()

    def block(recall, f1, precision, fa, cer):
        return {"recall": recall, "f1": f1, "precision": precision,
                "false_accept": fa, "cer": cer}

    data = {
        "meta": {},
        "gate_metrics_shared": {},
        "backbones": {
            "FireRedASR-LLM-L": {
                "status": "filled", "basis_id": "firered-zh-v1",
                "arms": {
                    "no_gate": {"100": block("0.1300±0.0000", "0.1300±0.0000",
                                             "0.1300±0.0000", "0.0033±0.0000",
                                             "0.2663±0.0000")},
                    "jepa_utt": {"100": block("0.1567±0.0024", "0.1567±0.0024",
                                              "0.1567±0.0024", "0.0033±0.0000",
                                              "0.2635±0.0018")},
                },
            },
        },
    }
    with tempfile.TemporaryDirectory() as td:
        art = Path(td)
        (art / "wsb_versatility").mkdir()
        (art / "wsb_versatility" / "versatility_table.json").write_text(
            json.dumps(data), encoding="utf-8")
        (art / "wsb_zh").mkdir()
        (art / "wsb_zh" / "f1_zh_policy_sweep.json").write_text(
            json.dumps(_zh_sweep_fixture()), encoding="utf-8")
        html_out = ws6.wsb_versatility_html(art)
    seg = html_out[html_out.find("G.1 依 backbone"):html_out.find("G.1 依 backbone") + 3000]
    rows = [r for r in re.findall(r"<tr[^>]*>.*?</tr>", seg, flags=re.S)
            if "<td>" in r]
    assert len(rows) == 1
    # alpha=3.0 sweep best-point cells, not the glue alpha=1.0 cells
    assert "<td>0.1933±0.0024</td>" in rows[0]
    assert "<td>0.2666±0.0018</td>" in rows[0]
    assert "0.1567±0.0024" not in rows[0]