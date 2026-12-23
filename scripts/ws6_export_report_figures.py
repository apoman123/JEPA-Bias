#!/usr/bin/env python3
"""WS6 — Export EVERY table and figure of docs/REPORT_V2_FINAL.html as
standalone image files into docs/figures/report/ (paper/visual reuse).

WHAT IT DOES
  1. FIGURES  — every <figure> in the report:
       * base64-embedded PNG  -> decoded to .png (byte-identical to the
         embedded report content; sha256 cross-checked against the source
         artifact under outputs/experiments/ when it still exists)
       * inline <svg>         -> saved as .svg AND rendered to .png
  2. TABLES   — every <table> (22 at time of writing):
       extracted together with its preceding heading, re-rendered in a
       minimal standalone HTML page that reuses the report's OWN <style>
       block (dark theme / booktabs), screenshotted with headless Chrome
       at 2x device scale, then auto-trimmed to the content bounding box.
       A measure pass detects (and fixes) any clipping.
  3. Writes docs/figures/report/MANIFEST.md (file -> section/heading/source)
     and prints the same manifest to stdout.

RERUNNABLE: when the report is updated (e.g. WS2 second update adds more
tables), just rerun — the output directory is cleared first so stale files
from renamed/removed items cannot survive. New tables without a curated
name override still get a deterministic auto-slug from their heading.

REQUIREMENTS: google-chrome (or chromium) on PATH, Pillow, python >= 3.10.

USAGE
  python3 scripts/ws6_export_report_figures.py
  python3 scripts/ws6_export_report_figures.py --report docs/REPORT_V2_FINAL.html \
      --out docs/figures/report --chrome google-chrome
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    from PIL import Image, ImageChops
except ImportError:
    sys.exit("Pillow is required: pip install pillow  (or run with a python that has it)")

REPO = Path(__file__).resolve().parents[1]
BG = (13, 17, 23)          # report body background #0d1117
BG_TOL = 12                # per-channel tolerance for "is background"
TRIM_MARGIN_CSS = 24       # px of background kept around trimmed content
SCALE = 2                  # device scale factor for final renders
MEASURE_W, MEASURE_H = 1400, 9000

# --------------------------------------------------------------------------
# Naming: curated slugs keyed by NORMALISED heading text (whitespace
# collapsed). Deterministic; falls back to auto-slug for new headings.
# --------------------------------------------------------------------------
TABLE_NAME_OVERRIDES = {
    "the 6 arms (gate variants)": "arms_gate_variants",
    "metric glossary": "metric_glossary",
    "1. 核心問題與判據核對（開跑前寫死）": "core_criteria_check",
    "2. gate-level 判別 + 校準（calibration splits，deploy fpr=1%）": "gate_level",
    "precision / recall / f1 / false-positive（gate-level，研究重點直視）": "gate_precision",
    "3. e2e（插入音訊，α=4.0，3 seeds mean±std，全 n×6 臂）": "e2e",
    "recall vs ceiling + overall-wer 退化（derived）": "e2e_recall_ceiling",
    "precision / f1 / false-accept（e2e，研究重點——derived + artifact）": "e2e_precision",
    "7. ws4 scaling laws（9.75h → 116h → 960h；三點完成）": "ws4_scaling",
    "recal e2e (n=1000, 3 seeds, alpha=4)": "phase4_recal_e2e",
    "policy table at alpha=4 (cached v2)": "phase4_policy_alpha",
    "alpha sweep (n=100)": "phase4_alpha_sweep",
    "top-k injection (n=100, alpha=4)": "phase4_topk_injection",
    "recal rank-1% gate + top-k injection (n=1000)": "phase4_recal_topk",
    "s5.1 cbias-style unified protocol (cached real decodes)": "ws5_unified_protocol",
    "s5.2 rtf (gated decode latency, gpu1)": "ws5_rtf",
    "s2.1 tier-1 rerun comparison (unified harness)": "tier1_rerun",
    "s2.3 full metrics suite (e2e)": "e2e_suite",
    "s2.3 gate-level precision": "gate_precision",
    "s2.5 n-sweep (unified harness, 8 arms × 5 n = 40 rows)": "sweep",
    "s2.5 paired-bootstrap 95% ci (per-item, seed-averaged)": "bootstrap_ci",
    "s2.5 exact mcnemar on per-item recall hits": "mcnemar",
    "tier 3 — 文獻引用表（21 entries；单独表 + caveats，不与本基准直接比）": "ws2_tier3_citations",
    "zh (aishell-1) 实验结果（real runs）": "ws3_zh_results",
    "gate-level discrimination + calibration (zh calibration splits)": "ws3_zh_gate_level",
    "双语对比 en vs zh（real artifacts）": "ws3_bilingual_compare",
    "gate-level (en vs zh)": "ws3_gate_en_vs_zh",
    "ws7 en — condition + arms（mean over 3 seeds）": "ws7_en_arms",
    "ws7 en — injection-level tiered false-accept（anti set）": "ws7_en_tiered_fa",
    "ws7 en — separability：best-f1 + recall_h vs exact chance（pos）": "ws7_en_separability",
    "ws7 en — calibration on homophone split + p(present) on anti items": "ws7_en_calibration",
    "ws7 zh — condition + arms（mean over 3 seeds）": "ws7_zh_arms",
    "ws7 zh — injection-level tiered false-accept（anti set）": "ws7_zh_tiered_fa",
    "ws7 zh — separability：best-f1 + recall_h vs exact chance（pos）": "ws7_zh_separability",
    "ws7 zh — calibration on homophone split + p(present) on anti items": "ws7_zh_calibration",
}

FIG_NAME_OVERRIDES = {1: "gate_auc_vs_n", 8: "ws7_tiered_fa_en", 9: "ws7_separability_en",
                      10: "ws7_reliability_en", 11: "ws7_gate_cal_tier_en",
                      12: "ws7_tiered_fa_zh", 13: "ws7_separability_zh",
                      14: "ws7_reliability_zh", 15: "ws7_gate_cal_tier_zh"}

# CJK -> ascii terms for the auto-slug fallback (longest first)
CJK_MAP = [
    ("重校準", "recal"), ("校準闸", "calib_gate"), ("校準閘", "calib_gate"),
    ("核心問題", "core_q"), ("判據核對", "criteria_check"), ("判據", "criteria"),
    ("實驗結果", "exp_results"), ("实验结果", "exp_results"), ("双语对比", "bilingual_compare"),
    ("双语", "bilingual"), ("對比", "compare"), ("对比", "compare"), ("重跑結果", "rerun_results"),
    ("重跑结果", "rerun_results"), ("文獻引用表", "lit_citations"), ("文獻", "lit"), ("文献", "lit"),
    ("操作點", "op_point"), ("操作点", "op_point"), ("注入政策", "policy"), ("骨架", "skeleton"),
    ("瓶頸", "bottleneck"), ("瓶頸", "bottleneck"), ("誠實", "honest"), ("完整清單", "full_list"),
    ("重現", "reproduce"), ("复现", "reproduce"), ("設置", "setup"), ("设置", "setup"),
    ("運行中", "running"), ("运行中", "running"), ("修復", "fixed"), ("修复", "fixed"),
    ("不可行", "infeasible"), ("權衡曲線", "tradeoff_curve"), ("權衡", "tradeoff"), ("权衡", "tradeoff"),
    ("判別", "discrim"), ("校準", "calib"), ("退化", "degen"), ("变化", "change"), ("變化", "change"),
    ("預訓練", "pretrain"), ("预训练", "pretrain"), ("實跑", "real_run"), ("实跑", "real_run"),
    ("結果", "results"), ("结果", "results"), ("实验", "exp"), ("執行", "run"), ("执行", "run"),
    ("中文", "zh"), ("闸", "gate"), ("閘", "gate"), ("臂", "arm"), ("插入音訊", "insert_audio"),
]
SLUG_STOP = {"the", "a", "an", "of", "and", "or", "vs", "at", "in", "on", "to", "for",
             "with", "all", "full", "real", "runs", "run", "derived", "artifact",
             "artifacts", "cached", "v2", "deploy", "direct"}
NUMtok = re.compile(r"^[\d.,%±×+→/-]+$")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def auto_slug(text: str) -> str:
    """Deterministic ascii slug from a (mixed CJK/latin) heading."""
    for cjk, en in CJK_MAP:
        text = text.replace(cjk, " " + en + " ")
    toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9._+-]*", text)
    out = []
    for t in toks:
        tl = t.lower().strip("._+-")
        if not tl or tl in SLUG_STOP or NUMtok.match(t):
            continue
        if len(tl) == 1:
            continue
        out.append(re.sub(r"[^a-z0-9]+", "_", tl).strip("_"))
    # cap length
    while len(out) > 5 or (out and len("_".join(out)) > 48):
        if len(out) <= 1:
            break
        out.pop()
    return "_".join(out) if out else "table"


def section_token(heading_text: str, parent_numbers: list[str]) -> str:
    """Section number for a filename: own heading number, else nearest
    ancestor h2/h1 number. '7.5'->'07_5', 'S5.1'->'s5_1', none->''.
    """
    m = re.match(r"^\s*(\d+(?:\.\d+)*)[.、\s]", heading_text)
    if m:
        parts = m.group(1).split(".")
        return parts[0].zfill(2) + "".join(f"_{p}" for p in parts[1:])
    m = re.match(r"^\s*S(\d+(?:\.\d+)*)\b", heading_text, re.I)
    if m:
        return "s" + "_".join(p for p in m.group(1).split("."))
    for num in reversed(parent_numbers):
        m = re.match(r"^\s*(\d+(?:\.\d+)*)[.、\s]", num)
        if m:
            parts = m.group(1).split(".")
            return parts[0].zfill(2) + "".join(f"_{p}" for p in parts[1:])
    return ""


# --------------------------------------------------------------------------
# HTML parsing (stdlib only)
# --------------------------------------------------------------------------
HEAD_RE = re.compile(r"<h([1-4])[^>]*>(.*?)</h\1>", re.S)
TAG_STRIP = re.compile(r"<[^>]+>")


def strip_tags(s: str) -> str:
    return re.sub(r"\s+", " ", TAG_STRIP.sub("", s)).strip()


def find_tables(html: str) -> list[tuple[int, int]]:
    """Nested-aware <table>...</table> spans."""
    spans = []
    for m in re.finditer(r"<table\b", html):
        depth = 0
        for t in re.finditer(r"<table\b|</table>", html[m.start():]):
            depth += 1 if t.group(0).startswith("<table") else -1
            if depth == 0:
                spans.append((m.start(), m.start() + t.end()))
                break
    return spans


def find_figures(html: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"<figure>(.*?)</figure>", html, re.S)]


# --------------------------------------------------------------------------
# Chrome rendering
# --------------------------------------------------------------------------
def chrome_shot(chrome: str, page: Path, out_png: Path, w: int, h: int, scale: int) -> Image.Image:
    """One headless-Chrome screenshot. Isolated per-call profile dir (never
    touches the user's Chrome profile), process-group kill + retry on hang."""
    cmd = [
        chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
        "--disable-crash-reporter", "--no-first-run", "--disable-dev-shm-usage",
        f"--user-data-dir={page.parent / 'profile'}",
        f"--force-device-scale-factor={scale}", f"--window-size={w},{h}",
        "--run-all-compositor-stages-before-draw", "--virtual-time-budget=4000",
        f"--screenshot={out_png}", page.resolve().as_uri(),
    ]
    last_err = None
    for attempt in range(3):
        if out_png.exists():
            out_png.unlink()
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.PIPE, text=True,
                                 start_new_session=True)
            try:
                _, err = p.communicate(timeout=90)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                p.communicate()
                last_err = f"chrome hung (attempt {attempt + 1})"
                continue
            if out_png.exists():
                return Image.open(out_png)
            last_err = f"chrome exit {p.returncode}: {(err or '')[-300:]}"
        except Exception as e:  # noqa: BLE001
            last_err = str(e)
    raise RuntimeError(f"chrome screenshot failed after retries: {last_err}")


def content_bbox(img: Image.Image):
    diff = ImageChops.difference(img.convert("RGB"), Image.new("RGB", img.size, BG))
    return diff.convert("L").point(lambda p: 255 if p > BG_TOL else 0).getbbox()


def render_html(html_str: str, out_png: Path, chrome: str, tmpdir: Path) -> dict:
    """Standalone page -> trimmed PNG at SCALE. Measure pass prevents clipping."""
    page = tmpdir / "page.html"
    page.write_text(html_str, encoding="utf-8")
    raw = tmpdir / "raw.png"
    w, h = MEASURE_W, MEASURE_H
    bbox = None
    clipped = True
    for _ in range(6):
        img = chrome_shot(chrome, page, raw, w, h, 1)
        bbox = content_bbox(img)
        if bbox is None:
            return {"ok": False, "why": "empty render"}
        clipped = bbox[2] >= w - 2 or bbox[3] >= h - 2
        if not clipped:
            break
        # tables wider than the viewport (report scrolls them in .tblwrap):
        # widen geometrically until the full min-content width fits
        w = max(int(w * 1.6), bbox[2] + 600)
        h = max(int(h * 1.4), bbox[3] + 600)
    if clipped:
        return {"ok": False, "why": f"content still clipped at {w}x{h}"}
    # final render at 2x, window tightened to measured content (+margin) so we
    # stay far below chrome's ~16384px limit; layout is window-height
    # independent and body width is capped by max-width, so this is safe.
    fw = min(w, max(1200, bbox[2] + 100))
    fh = min(h, bbox[3] + 100)
    img2 = chrome_shot(chrome, page, raw, fw, fh, SCALE)
    bbox = content_bbox(img2)
    if bbox is None:
        return {"ok": False, "why": "empty render"}
    m = TRIM_MARGIN_CSS * SCALE
    cw, chh = img2.size
    crop = img2.crop((max(0, bbox[0] - m), max(0, bbox[1] - m),
                      min(cw, bbox[2] + m), min(chh, bbox[3] + m)))
    crop.save(out_png)
    # honesty check: content must not touch the cropped edges (would mean the
    # raw screenshot clipped it)
    edges = [crop.getpixel((0, y)) for y in range(0, crop.size[1], 7)] + \
            [crop.getpixel((crop.size[0] - 1, y)) for y in range(0, crop.size[1], 7)] + \
            [crop.getpixel((x, 0)) for x in range(0, crop.size[0], 7)] + \
            [crop.getpixel((x, crop.size[1] - 1)) for x in range(0, crop.size[0], 7)]
    touches = any(max(abs(p[0] - BG[0]), abs(p[1] - BG[1]), abs(p[2] - BG[2])) > BG_TOL
                  for p in edges)
    return {"ok": True, "size": crop.size, "css_w": w, "css_h": h,
            "edge_touch": touches}


def standalone_table_page(report_css: str, heading_html: str, table_html: str) -> str:
    """Minimal page reusing the report's own CSS (dark theme, booktabs).
    .tblwrap overflow is relaxed so wide tables can never be silently clipped;
    the measure pass then guarantees the full width fits the window."""
    return f"""<!doctype html>
<html><head><meta charset="utf-8">
<style>{report_css}
html{{background:#0d1117}}
.tblwrap{{overflow:visible}}
h2,h3{{margin-top:0.4em}}
</style></head>
<body>{heading_html}<div class="tblwrap">{table_html}</div></body></html>"""


def standalone_svg_page(svg: str) -> str:
    return f"""<!doctype html>
<html><head><meta charset="utf-8">
<style>html,body{{background:#0d1117;margin:0}}</style></head>
<body><div style="padding:24px;display:inline-block">{svg}</div></body></html>"""


# --------------------------------------------------------------------------
# Main export
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", default=str(REPO / "docs/REPORT_V2_FINAL.html"))
    ap.add_argument("--out", default=str(REPO / "docs/figures/report"))
    ap.add_argument("--chrome", default=None,
                    help="chrome/chromium binary (default: auto-detect)")
    args = ap.parse_args()

    chrome = args.chrome or shutil.which("google-chrome") or shutil.which("chromium") \
        or shutil.which("chromium-browser")
    if not chrome:
        sys.exit("No chrome/chromium binary found (pass --chrome).")

    report_path = Path(args.report)
    out_dir = Path(args.out)
    html = report_path.read_text(encoding="utf-8")

    # clear output dir (rerunnable: no stale files from renamed items)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.iterdir():
        if f.is_file():
            f.unlink()

    report_css_m = re.search(r"<style[^>]*>(.*?)</style>", html, re.S)
    report_css = report_css_m.group(1) if report_css_m else ""

    heads = [(m.start(), int(m.group(1)), strip_tags(m.group(2)))
             for m in HEAD_RE.finditer(html)]
    tables = find_tables(html)
    figures = find_figures(html)

    manifest: list[dict] = []
    failures: list[str] = []

    # ---- source artifact hash index (for cross-checking decoded figures) --
    src_hashes: dict[str, Path] = {}
    for p in sorted((REPO / "outputs/experiments").rglob("*.png")):
        src_hashes[hashlib.sha256(p.read_bytes()).hexdigest()] = p

    # ---------------------------- TABLES ---------------------------------
    used_names: set[str] = set()
    seq = 0
    for (ta, tb) in tables:
        seq += 1
        table_html = html[ta:tb]
        prev = [h for h in heads if h[0] < ta]
        if not prev:
            failures.append(f"table #{seq}: no preceding heading found")
            continue
        _, lvl, text = prev[-1]
        # ancestor numbers: walk back through higher-level headings
        parents = []
        for _, l2, t2 in reversed(prev[:-1]):
            if l2 < lvl:
                parents.append(t2)
                lvl = l2
        # reuse the actual heading markup (same tag/levels as in the report)
        hm = next((m for m in HEAD_RE.finditer(html) if m.start() == prev[-1][0]), None)
        heading_html = hm.group(0) if hm else f"<h3>{text}</h3>"

        key = norm(text)
        slug = TABLE_NAME_OVERRIDES.get(key) or auto_slug(text)
        sec = section_token(text, parents)
        name = f"table_{sec}_{slug}" if sec else f"table_{seq:02d}_{slug}"
        name = re.sub(r"_+", "_", name).strip("_")
        base, n = name, 2
        while name in used_names:
            name = f"{base}_{n}"
            n += 1
        used_names.add(name)

        page = standalone_table_page(report_css, heading_html, table_html)
        try:
            with tempfile.TemporaryDirectory() as td:
                res = render_html(page, out_dir / f"{name}.png", chrome, Path(td))
        except RuntimeError as e:
            failures.append(f"{name}.png: {e}")
            continue
        if not res["ok"]:
            failures.append(f"{name}.png: {res['why']}")
            continue
        note = f"{res['size'][0]}x{res['size'][1]}px @2x"
        if res.get("edge_touch"):
            note += "; WARNING: content touches image edge (possible clipping)"
            failures.append(f"{name}.png: content touches cropped edge — verify")
        manifest.append({
            "file": f"{name}.png", "kind": "table",
            "section": text, "source": f"report <table> #{seq} (pos {ta})",
            "note": note,
        })
        print(f"[table] {name}.png  <- {text[:60]}")

    # ---------------------------- FIGURES ---------------------------------
    fig_seq = 0
    for (fa, fb) in figures:
        fig_seq += 1
        block = html[fa:fb]
        cap_m = re.search(r"<figcaption[^>]*>(.*?)</figcaption>", block, re.S)
        caption = strip_tags(cap_m.group(1)) if cap_m else ""
        num_m = re.search(r"Fig\s*(\d+)", caption)
        fignum = int(num_m.group(1)) if num_m else fig_seq

        svg_m = re.search(r"<svg\b.*?</svg>", block, re.S)
        img_m = re.search(r"<img[^>]*src='data:image/png;base64,([^']+)'", block) \
            or re.search(r'<img[^>]*src="data:image/png;base64,([^"]+)"', block)

        # preceding section heading for the manifest
        prev = [h for h in heads if h[0] < fa]
        section = prev[-1][2] if prev else ""

        if img_m:
            data = base64.b64decode(img_m.group(1))
            slug = FIG_NAME_OVERRIDES.get(fignum)
            src = src_hashes.get(hashlib.sha256(data).hexdigest())
            if not slug:
                if src:
                    stem = src.stem
                    stem = re.sub(r"^v2_", "", stem)
                    stem = re.sub(r"__v2$", "", stem)
                    slug = stem
                else:
                    slug = auto_slug(caption) or f"fig{fignum}"
            name = f"fig{fignum}_{slug}"
            out = out_dir / f"{name}.png"
            out.write_bytes(data)
            w, h = Image.open(out).size
            note = f"base64-decoded from report ({w}x{h}px)"
            if src:
                note += f"; identical to {src.relative_to(REPO)}"
            else:
                note += "; source artifact not found under outputs/experiments/"
            manifest.append({"file": out.name, "kind": "figure",
                             "section": caption[:100] or section,
                             "source": str(src.relative_to(REPO)) if src else "base64 in report",
                             "note": note})
            print(f"[figure] {out.name}  <- Fig {fignum}: {caption[:50]}")
        elif svg_m:
            svg = svg_m.group(0)
            slug = FIG_NAME_OVERRIDES.get(fignum) or auto_slug(caption) or f"fig{fignum}"
            name = f"fig{fignum}_{slug}"
            (out_dir / f"{name}.svg").write_text(svg, encoding="utf-8")
            try:
                with tempfile.TemporaryDirectory() as td:
                    res = render_html(standalone_svg_page(svg), out_dir / f"{name}.png",
                                      chrome, Path(td))
            except RuntimeError as e:
                failures.append(f"{name}.png (svg render): {e}")
                res = {"ok": False}
            if res["ok"]:
                manifest.append({"file": f"{name}.svg", "kind": "figure",
                                 "section": caption[:100] or section,
                                 "source": "inline <svg> in report",
                                 "note": "vector original"})
                manifest.append({"file": f"{name}.png", "kind": "figure",
                                 "section": caption[:100] or section,
                                 "source": f"rendered from {name}.svg",
                                 "note": f"{res['size'][0]}x{res['size'][1]}px @2x"})
                print(f"[figure] {name}.svg + {name}.png  <- Fig {fignum}: {caption[:50]}")
            else:
                failures.append(f"{name}.png (svg render): {res['why']}")
        else:
            failures.append(f"figure #{fig_seq}: no svg/img found in <figure> block")

    # ---------------------------- MANIFEST --------------------------------
    lines = [
        "# Export manifest — docs/REPORT_V2_FINAL.html",
        "",
        f"Generated by `scripts/ws6_export_report_figures.py` from `{report_path.name}` "
        f"({report_path.stat().st_size} bytes). Rerun the script after any report update.",
        "",
        f"- tables exported: {sum(1 for m in manifest if m['kind'] == 'table')}",
        f"- figure files exported: {sum(1 for m in manifest if m['kind'] == 'figure')}",
        f"- failures: {len(failures)}",
        "",
        "| file | kind | section / caption | source | note |",
        "|---|---|---|---|---|",
    ]
    for m in manifest:
        sec = m["section"].replace("|", "\\|")
        lines.append(f"| `{m['file']}` | {m['kind']} | {sec} | {m['source']} | {m['note']} |")
    if failures:
        lines += ["", "## Failures", ""] + [f"- {f}" for f in failures]
    (out_dir / "MANIFEST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\nManifest written: {out_dir/'MANIFEST.md'}")
    print(f"tables={sum(1 for m in manifest if m['kind']=='table')} "
          f"figures={sum(1 for m in manifest if m['kind']=='figure')} "
          f"failures={len(failures)}")
    for f in failures:
        print(f"  FAIL: {f}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())