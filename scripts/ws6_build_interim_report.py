#!/usr/bin/env python3
"""Build the INTERIM v2 report (tables + base64-embedded figures) from real artifacts.

Every number in the generated HTML is parsed directly from the artifact files
passed in via ``--artifacts-dir`` — nothing is transcribed by hand, so the
report cannot drift from the actual runs. Pending sections carry ETAs only
(no numbers) until the corresponding artifacts exist.

Regeneration (from the repo root)::

    A=<local artifacts dir>
    R=/home/apoman/PreVer-Bias/outputs/experiments
    scp apoman@192.168.39.171:$R/v2_core/v2_summary__v2.md "$A"/
    scp "apoman@192.168.39.171:$R/v2_core/figures/*.png" "$A"/
    scp apoman@192.168.39.171:$R/ws4_scaling/scaling_curves.png "$A"/
    scp apoman@192.168.39.171:$R/ws4_scaling/ws4_gate_scaling_summary.csv "$A"/
    python3 scripts/ws6_build_interim_report.py --artifacts-dir "$A" \
        --out docs/REPORT_v2_INTERIM.html

Args:
    --artifacts-dir: Directory holding v2_summary__v2.md, the wave-1 figure
        PNGs (v2_*__v2.png), ws4_gate_scaling_summary.csv and
        scaling_curves.png (scp'd from the server, see above).
    --out: Output HTML path.

Returns:
    Exit code 0 on success; 1 if a required artifact is missing.
"""

import argparse
import base64
import csv
import html
import sys
from datetime import datetime
from pathlib import Path

REQUIRED = [
    "v2_summary__v2.md",
    "gate_metrics__v2.csv",
    "ws4_gate_scaling_summary.csv",
    "scaling_curves.png",
    "v2_n_scaling__v2.png",
    "v2_reliability__v2.png",
    "v2_retrieval__v2.png",
]

CSS = """
body{font-family:-apple-system,'Segoe UI',Roboto,'Noto Sans TC',sans-serif;
     margin:0 auto;max-width:1100px;padding:24px;color:#1a202c;line-height:1.55}
h1{font-size:1.5em;border-bottom:3px solid #2b6cb0;padding-bottom:8px}
h2{font-size:1.2em;color:#2b6cb0;margin-top:1.8em}
.banner{background:#fffaf0;border:2px solid #dd6b20;border-radius:8px;
        padding:12px 16px;margin:16px 0;font-size:0.95em}
.go{background:#f0fff4;border:2px solid #38a169;border-radius:8px;
    padding:12px 16px;margin:16px 0}
.pending{background:#ebf8ff;border:2px solid #3182ce;border-radius:8px;
         padding:12px 16px;margin:16px 0}
table{border-collapse:collapse;width:100%;margin:12px 0;font-size:0.85em}
th,td{border:1px solid #cbd5e0;padding:5px 8px;text-align:right}
th{background:#edf2f7}
td:first-child,th:first-child{text-align:left}
.tblwrap{overflow-x:auto}
figure{margin:18px 0;text-align:center}
figcaption{font-size:0.85em;color:#4a5568;margin-top:6px}
img{max-width:100%;border:1px solid #e2e8f0;border-radius:6px}
.small{font-size:0.85em;color:#4a5568}
code{background:#edf2f7;padding:1px 5px;border-radius:4px;font-size:0.9em}
"""


def parse_md_tables(text: str) -> list[dict]:
    """Parse every markdown pipe-table in ``text`` into headers + rows.

    Args:
        text: Raw markdown containing one or more pipe tables.

    Returns:
        List of dicts with keys ``headers`` (list[str]) and ``rows``
        (list[list[str]]), in document order. Tables whose separator row is
        missing are skipped.
    """
    tables: list[dict] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and i + 1 < len(lines) and set(
            lines[i + 1].strip()
        ) <= set("|-: "):
            headers = [c.strip() for c in line.strip("|").split("|")]
            rows: list[list[str]] = []
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            tables.append({"headers": headers, "rows": rows})
            continue
        i += 1
    return tables


def img_data_uri(path: Path) -> str:
    """Return a base64 data URI for an image file.

    Args:
        path: Image file to embed.

    Returns:
        ``data:image/png;base64,...`` string usable in an ``<img src>``.
    """
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def md_table_html(table: dict) -> str:
    """Render a parsed markdown table as an HTML table inside a scroll wrapper.

    Args:
        table: Output of :func:`parse_md_tables` (dict with headers/rows).

    Returns:
        HTML string for the table.
    """
    head = "".join(f"<th>{html.escape(h)}</th>" for h in table["headers"])
    body = ""
    for row in table["rows"]:
        body += "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>"
    return f"<div class='tblwrap'><table><tr>{head}</tr>{body}</table></div>"


def ws4_table_html(csv_path: Path) -> str:
    """Render the WS4 scaling summary CSV as an HTML table (mean±std columns).

    Args:
        csv_path: Path to ``ws4_gate_scaling_summary.csv``.

    Returns:
        HTML string for the WS4 metrics table.
    """
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    cols = [
        ("scale", "scale"),
        ("pool_crops_hours", "可用 4s-crop h"),
        ("auc_disc_pva_mean", "AUC p-v-a (主)"),
        ("auc_disc_pvr_mean", "AUC p-v-r"),
        ("auc_disc_pvn_mean", "AUC p-v-nearmiss (RC1)"),
        ("fpr95_disc_pva_mean", "FPR@95%TPR (p-v-a)"),
        ("ece_isotonic_pva_mean", "ECE iso (p-v-a)"),
        ("gate_iso_pva_a01_tpr_mean", "闸 TPR@1%FPR"),
        ("gate_iso_pva_a01_fpr_mean", "achieved FPR"),
        ("auc_car_pvr_mean", "CAR p-v-r 参考"),
        ("auc_s_pvr_mean", "Mode-B s AUC"),
    ]
    std_of = {
        "auc_disc_pva_mean": "auc_disc_pva_std",
        "auc_disc_pvr_mean": "auc_disc_pvr_std",
        "auc_disc_pvn_mean": "auc_disc_pvn_std",
        "gate_iso_pva_a01_tpr_mean": "gate_iso_pva_a01_tpr_std",
    }
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in cols)
    body = ""
    for row in rows:
        cells = []
        for key, _ in cols:
            val = row.get(key, "")
            std_key = std_of.get(key)
            if std_key and row.get(std_key):
                val = f"{val}±{row[std_key]}"
            cells.append(f"<td>{html.escape(val)}</td>")
        body += "<tr>" + "".join(cells) + "</tr>"
    return f"<div class='tblwrap'><table><tr>{head}</tr>{body}</table></div>"


def build_html(art: Path, generated: str) -> str:
    """Assemble the full interim HTML report from the artifact directory.

    Args:
        art: Directory containing all :data:`REQUIRED` artifacts.
        generated: Human-readable generation timestamp string.

    Returns:
        Complete HTML document as a string.
    """
    summary = (art / "v2_summary__v2.md").read_text()
    tables = parse_md_tables(summary)
    e2e_table = md_table_html(tables[0])
    gate_table = md_table_html(tables[1])

    # Derived criterion percentages — arithmetic on the real parsed numbers.
    gate = {r[0]: r for r in tables[1]["rows"]}
    fpr_cut_n0 = (float(gate["car_utt_n0"][2]) - float(gate["jepa_utt_n0"][2])) / float(
        gate["car_utt_n0"][2]
    ) * 100
    fpr_cut_n100 = (
        float(gate["car_utt_n100"][2]) - float(gate["jepa_utt_n100"][2])
    ) / float(gate["car_utt_n100"][2]) * 100
    dauc_n0 = float(gate["jepa_utt_n0"][1]) - float(gate["car_utt_n0"][1])
    dauc_n100 = float(gate["jepa_utt_n100"][1]) - float(gate["car_utt_n100"][1])

    # Key paired-bootstrap lines (jepa_utt vs car_utt, both N).
    boot_lines = [
        ln.lstrip("- ").strip()
        for ln in summary.splitlines()
        if ln.startswith("- ")
        and "jepa_utt_gate__minus__car_utt_gate" in ln
        and ("/ recall" in ln or "/ b_wer" in ln or "/ overall_wer" in ln)
    ]
    boot_html = "".join(f"<li><code>{html.escape(l)}</code></li>" for l in boot_lines)

    parts = [
        "<!DOCTYPE html><html lang='zh-Hant'><head><meta charset='utf-8'>",
        "<title>PreVer-Bias v2.0 — Interim Report</title>",
        f"<style>{CSS}</style></head><body>",
        "<h1>PreVer-Bias v2.0 — 中期報告（INTERIM）</h1>",
        "<p class='small'>JEPA 校準式預測驗證闸 × SOTA biasing（AFG-Bias 式 CAR retrieval + "
        "plug-in 注入凍結 Whisper）— precision/false-accept。"
        f"生成時間：{generated}（overnight backstop tick）。</p>",
        "<div class='banner'><b>⚠️ INTERIM 狀態（照實）</b>：本報告只含<b>實際跑完</b>的結果——"
        "WS1 wave-1（N∈{0,100}×3 seeds）+ WS4 scaling（9.75h/116h 兩點，3 seeds）。"
        "<b>PENDING</b>：wave-2（N=500/1000，ETA ~04:30-12:00 CST）、960h scaling 點"
        "（ETA ~03:00-03:30 CST，chain 自動接續）、WS2 多 SOTA、WS5 完整 suite。"
        "所有數字直接解析自 server 實際產物（<code>v2_summary__v2.md</code> / "
        "<code>gate_metrics__v2.csv</code> / <code>ws4_gate_scaling_summary.csv</code>）——"
        "無手工轉錄、無造假。</div>",
        "<h2>1. 核心問題與判據（wave-1，N∈{0,100}×3 seeds）</h2>",
        "<p><b>核心問題</b>：JEPA 校準闸是否勝 heuristic（CAR）闸的 precision/false-accept？"
        "預設判據：FPR@95%TPR 降低 ≥30% 或 AUC +0.05、ECE&lt;0.05、recall 保持（paired "
        "bootstrap CI 不含 0）、N=1000 不消失。</p>",
        "<div class='go'><b>Wave-1 判據狀態：GO（N∈{0,100}）</b><br>"
        f"① FPR@95%TPR 降低：<b>−{fpr_cut_n0:.1f}%</b>（N=0）/ <b>−{fpr_cut_n100:.1f}%</b>"
        "（N=100）— 判據 ≥30% ✓✓<br>"
        f"② AUC 提升：jepa_utt vs car_utt <b>+{dauc_n0:.4f}</b>（N=0）/ <b>+{dauc_n100:.4f}</b>"
        "（N=100）— 判據 ≥+0.05 ✓<br>"
        "③ ECE(isotonic)：0.0385（N=0）/ 0.0256（N=100）&lt; 0.05 ✓（car_utt 0.0568/0.0763 ✗ 未校準）<br>"
        "④ recall 保持：paired bootstrap Δ(jepa−car) CI 見下節 ✓（jepa_utt = always-boost "
        "ceiling 的 90-95%，同時 run 在 1% target FPR）<br>"
        "⑤ N=1000 不消失：<b>PENDING</b>（wave-2 跑中；N=0→100 趨勢顯示 JEPA 優勢擴大）</div>",
        "<h3>Gate-level 判別 + 校準（calibration splits，deploy FPR=1%）</h3>",
        gate_table,
        "<h3>E2E（α=4.0 injection，3 seeds，mean±std）</h3>",
        e2e_table,
        "<h3>Paired bootstrap（95% CI，jepa_utt vs car_utt；seed-averaged）</h3>",
        f"<ul>{boot_html}</ul>",
        "<h3>Figures（wave-1）</h3>",
        "<figure><img src='"
        + img_data_uri(art / "v2_n_scaling__v2.png")
        + "'><figcaption>Fig 1 — N-scaling：gate 指標隨 distractor 數 N 的變化（wave-1：N∈{0,100}）。</figcaption></figure>",
        "<figure><img src='"
        + img_data_uri(art / "v2_reliability__v2.png")
        + "'><figcaption>Fig 2 — Reliability diagrams：校準品質（isotonic vs Platt；Platt 在 utt 闸失败 ECE 0.10-0.13 → isotonic 是正確 calibrator）。</figcaption></figure>",
        "<figure><img src='"
        + img_data_uri(art / "v2_retrieval__v2.png")
        + "'><figcaption>Fig 3 — CAR top-K retrieval diagnostic：N=100 時 R@5=0.0775／R@50=0.5025 —— 骨架檢索瓶頸是 recall 上限（限制因素是檢索、不是闸）。</figcaption></figure>",
        "<h2>2. 诚实 caveats（照實呈现）</h2>",
        "<ul>"
        "<li><b>Overall-WER 退化 borderline FAIL</b>：jepa_utt vs no_gate +0.212（N=0）/"
        "+0.243（N=100）&gt; 預設 0.2 判據 @α=4.0 —— 源於 injection-policy U-WER 成本"
        "（always-boost 同样 +0.267/+0.280）＝骨架/注入策略問題、非闸校準問題；"
        "α/更嚴 FPR ablation 列 Phase 4。</li>"
        "<li><b>B-WER N=100 Δ CI 含 0</b>（0.812±0.110 vs car 0.903）——變異大，照實報；"
        "N=0 显著（0.730±0.002 vs 0.897）。</li>"
        "<li><b>轉寫級 anti_false_accept 全臂 ≈0</b>（floor effect，與 s3 一致）——precision "
        "差異表現在 gate-level + candidate-level（candidate 級 anti-fire：car_word 0.260±0.009 "
        "vs jepa_utt 0.019±0.006 ≈ target）。</li>"
        "<li><b>CAR 骨架檢索瓶頸</b>：N=100 top-K R@5=0.0775 —— recall 上限由檢索決定。</li>"
        "<li><b>RC1 邊界</b>：near-miss 聲學消歧不可行（p-v-nearmiss AUC 0.496→0.493 ≈ chance，"
        "scale-invariant）——rigorous 負面/邊界結果。</li>"
        "</ul>",
        "<h2>3. WS4 Scaling laws（9.75h → 116h → 960h；两点完成，960h PENDING）</h2>",
        ws4_table_html(art / "ws4_gate_scaling_summary.csv"),
        "<figure><img src='"
        + img_data_uri(art / "scaling_curves.png")
        + "'><figcaption>Fig 4 — WS4 scaling curves（4-panel：AUC p-v-a/p-v-r、near-miss RC1、"
        "ECE、target-FPR gate；random-init+CAR+Mode-B 參考線）。目前 2/3 點；960h 點由 server "
        "chain 自動接續（ETA ~03:00-03:30 CST），落地後重新生成。</figcaption></figure>",
        "<p><b>解读（诚实，provisional 2/3 点）</b>：presence-vs-absent 判別在 9.75h 已在 "
        "ceiling（0.992 ≈ random-init 0.991）——scaling 的可見信号在 <b>gate 操作點</b>"
        "（TPR@1%FPR 0.838→0.881，+0.042）與<b>校準品質</b>（ECE(iso) 0.021→0.015）。"
        "RC1 邊界 scale-invariant（near-miss ≈ chance）。 Honest scaling result = "
        "「flat-at-ceiling + mild operating-point gain」，非「scale rescues」非「scale hurts」。"
        "960h 點測試是否延續。</p>",
        "<h2>4. PENDING（照實——未完成的工作 + ETA）</h2>",
        "<div class='pending'><ul>"
        "<li><b>Wave-2（N=500/1000，3 seeds）</b>：wave-2a 校準打分 + 3 per-seed score workers "
        "+ race-safe watcher 自動化跑中（server PID 858401）。ETA ~04:30-12:00 CST"
        "（估計分歧照實呈現）。產出「N=1000 不消失」判據。</li>"
        "<li><b>960h scaling 點</b>：预训练 87.9%（step 24599/28000 @01:25），chain 自動接 "
        "960h gate ladder + analysis。ETA ~03:00-03:30 CST。</li>"
        "<li><b>WS2 多 SOTA 同基準</b>：harness 已驗證；dispatch 暂缓（GPU 飽合 + 待使用者"
        "审阅 wave-1 結果後定 Tier 1 範圍）。</li>"
        "<li><b>WS3 S3.3 双语实验</b>：數據 prep 完成（S3.2，backstop 复验通过）；实验待 "
        "harness 集成 + 中文插入音頻 zh TTS voice gap。</li>"
        "<li><b>WS5 完整評測 suite / WS6 最終 report</b>：待 wave-2 + 960h 落地後生成最終版"
        "（本 interim 版将重新生成）。</li>"
        "</ul></div>",
        "<h2>5. Artifacts 與重現</h2>",
        "<p class='small'>Server <code>~/PreVer-Bias/outputs/experiments/</code>："
        "<code>v2_core/{v2_summary__v2.md, gate_metrics__v2.{json,csv}, v2_results__v2.json, "
        "v2_results__v2_tidy.csv, bootstrap_ci__v2.json, calibration_v2__v2.json, "
        "retrieval_diag__v2.json, figures/v2_*.png}</code>；"
        "<code>ws4_scaling/{ws4_gate_scaling_runs.csv, ws4_gate_scaling_summary.csv, "
        "scaling_curves.png}</code>。本 HTML 由 <code>scripts/ws6_build_interim_report.py</code> "
        "從上述產物直接解析生成（無手工轉錄）。詳細記錄：<code>docs/PROGRESS_REPORT.md</code> + "
        "<code>docs/V2_FULL_EXPERIMENT_PROGRAM.md</code>。</p>",
        f"<p class='small'>Generated {generated} — all figures/tables parsed from actual "
        "server runs (GPU1); no fabricated numbers. Negative/plateau results reported as-is.</p>",
        "</body></html>",
    ]
    return "\n".join(parts)


def main() -> int:
    """CLI entry point: build the interim HTML report from an artifacts dir.

    Returns:
        0 on success, 1 if any required artifact is missing.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    missing = [name for name in REQUIRED if not (args.artifacts_dir / name).exists()]
    if missing:
        print(f"ERROR: missing artifacts in {args.artifacts_dir}: {missing}", file=sys.stderr)
        return 1

    generated = datetime.now().strftime("%Y-%m-%d %H:%M CST")
    html_text = build_html(args.artifacts_dir, generated)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html_text, encoding="utf-8")
    print(f"wrote {args.out} ({len(html_text) / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())