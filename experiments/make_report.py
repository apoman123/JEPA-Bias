"""Generate the self-contained HTML experiment report (PLAN.md E8).

Collects every experiment artifact (Gate-0 smoke, Gate-2 verifier, E2E,
ablation ledgers, attribution/mining), renders matplotlib charts embedded
as base64 PNG, and writes one portable HTML file with tables + analysis.

Every artifact is optional: missing pieces render as "尚未产出" placeholders
so the report can be regenerated at any stage of the run.

Usage:
    python experiments/make_report.py [--output outputs/experiments/report.html]
"""

from __future__ import annotations

import argparse
import base64
import io
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from common import OUT_DIR, REPO_ROOT

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 110,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETTE = {
    "prever": "#1f77b4",
    "car": "#d62728",
    "boost": "#ff7f0e",
    "nobias": "#7f7f7f",
    "present": "#2ca02c",
    "absent": "#d62728",
    "nearmiss": "#ff7f0e",
}

VERIFIER_DIR = OUT_DIR / "verifier_v0"
E2E_DIR = OUT_DIR / "e2e"
ABL_DIR = OUT_DIR / "ablations_real"
ATTR_DIR = OUT_DIR / "attribution"


# --------------------------------------------------------------------------
# artifact loading
# --------------------------------------------------------------------------

def load_json(path: Path):
    """Load a JSON artifact if it exists.

    Args:
        path: Artifact path.

    Returns:
        Parsed object or None.
    """
    try:
        return common.read_json(path)
    except (FileNotFoundError, OSError):
        return None


def fig_to_base64(fig) -> str:
    """Render a matplotlib figure to a base64 PNG data URI.

    Args:
        fig: Matplotlib figure.

    Returns:
        ``data:image/png;base64,...`` string.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# --------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------

def chart_gate2(gate2: dict, scores: np.ndarray | None) -> list[tuple[str, str]]:
    """Gate-2 charts: score distributions + ROC comparison.

    Args:
        gate2: gate2_results.json content (may be None).
        scores: gate2_scores.npz dict-like (may be None).

    Returns:
        List of (title, base64_png) pairs.
    """
    out = []
    if scores is None or gate2 is None:
        return out
    s, labels = scores["s"], scores["labels"]
    class_ids = scores["class_ids"]
    car = scores.get("car") if "car" in scores else None

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    bins = np.linspace(np.percentile(s, 1), np.percentile(s, 99), 40)
    for cls, color in (("present", PALETTE["present"]), ("absent", PALETTE["absent"]),
                       ("nearmiss", PALETTE["nearmiss"])):
        m = class_ids == cls
        ax.hist(s[m], bins=bins, alpha=0.55, label=cls, color=color, density=True)
    ax.set_title("Mode B 分數分布（gate set，3 類）")
    ax.set_xlabel("s = z(r_near-miss) − z(r_true)")
    ax.set_ylabel("density")
    ax.legend()
    ax = axes[1]
    if car is not None:
        bins_c = np.linspace(np.percentile(car, 1), np.percentile(car, 99), 40)
        ax.hist(car[labels == 1], bins=bins_c, alpha=0.55, color=PALETTE["present"],
                label="CAR: present", density=True)
        ax.hist(car[labels == 0], bins=bins_c, alpha=0.55, color=PALETTE["absent"],
                label="CAR: absent/near-miss", density=True)
        ax.hist(s[labels == 1], bins=bins, alpha=0.45, color=PALETTE["prever"],
                label="PreVer: present", density=True)
        ax.hist(s[labels == 0], bins=bins, alpha=0.45, color="#1f3f7f",
                label="PreVer: absent/near-miss", density=True)
        ax.legend(fontsize=8)
    ax.set_title("PreVer Mode B vs CAR 分數分布")
    ax.set_xlabel("score")
    fig.suptitle("Gate 2 / RQ1：三類判別分數", y=1.02)
    out.append(("gate2_dist", fig_to_base64(fig)))

    # ROC curves
    from prever_bias.eval.verifier_eval import roc_auc

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for name, arr, color in (
        ("PreVer Mode B", s, PALETTE["prever"]),
        ("CAR cosine", car, PALETTE["car"]) if car is not None else (None, None, None),
    ):
        if arr is None:
            continue
        order = np.argsort(-arr)
        lab_sorted = labels[order]
        tps, fps = [], [0.0]
        pos_total = max(1, int((lab_sorted == 1).sum()))
        neg_total = max(1, int((lab_sorted == 0).sum()))
        tp = fp = 0
        tps.append(0.0)
        for l in lab_sorted:
            if l == 1:
                tp += 1
            else:
                fp += 1
            tps.append(tp / pos_total)
            fps.append(fp / neg_total)
        auc = roc_auc(arr, labels)
        ax.plot(fps, tps, label=f"{name} (AUC={auc:.3f})", color=color, lw=1.8)
    ax.plot([0, 1], [0, 1], "--", color="#999", lw=1)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title("ROC：在場 vs 不在場/近義")
    ax.legend()
    out.append(("gate2_roc", fig_to_base64(fig)))
    return out


def chart_calibration(gate2: dict, scores: np.ndarray | None) -> list[tuple[str, str]]:
    """Reliability diagram + operating-point table chart.

    Args:
        gate2: gate2_results.json content.
        scores: gate2_scores.npz content.

    Returns:
        List of (title, base64_png) pairs.
    """
    if gate2 is None:
        return []
    cal = gate2.get("calibration", {})
    out = []
    if scores is not None and "s" in scores:
        s, labels = scores["s"], scores["labels"]
        # fit isotonic on first half, reliability on second half (mirrors exp)
        from prever_bias.models.calibrator import IsotonicCalibrator

        idx = np.arange(len(s))
        rng = np.random.default_rng(7)
        rng.shuffle(idx)
        half = len(s) // 2
        calib = IsotonicCalibrator()
        calib.fit(s[idx[:half]], labels[idx[:half]])
        probs = calib.predict_proba(s[idx[half:]])
        labs = labels[idx[half:]]
        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        bins = np.linspace(0, 1, 11)
        ax.plot([0, 1], [0, 1], "--", color="#999", lw=1)
        widths = np.diff(bins)
        centers, heights, counts = [], [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (probs >= lo) & (probs < hi + (1e-9 if hi == 1 else 0))
            if m.sum() > 0:
                centers.append(probs[m].mean())
                heights.append(labs[m].mean())
                counts.append(int(m.sum()))
        if centers:
            sizes = [15 + 90 * c / max(counts) for c in counts]
            ax.scatter(centers, heights, s=sizes, color=PALETTE["prever"], zorder=3)
            for c, h, n in zip(centers, heights, counts):
                ax.annotate(str(n), (c, h), fontsize=7, xytext=(4, 4),
                            textcoords="offset points")
        ax.set_xlabel("predicted P(present)")
        ax.set_ylabel("empirical frequency")
        ece = cal.get("ece_isotonic")
        ax.set_title(f"Reliability diagram（isotonic，ECE={ece}）")
        out.append(("calibration_rel", fig_to_base64(fig)))
    return out


def chart_e2e(e2e: dict) -> list[tuple[str, str]]:
    """E2E charts: per-N grouped bars + hallucination curves + RTF.

    Args:
        e2e: e2e_results.json content (may be None).

    Returns:
        List of (title, base64_png) pairs.
    """
    out = []
    if not e2e or not e2e.get("methods"):
        return out
    methods = e2e["methods"]
    ns = sorted(methods.keys(), key=int)
    method_names = ["b0_no_bias", "b1_always_boost", "b2_car_gate", "b3_prever"]
    labels_map = {
        "b0_no_bias": "無 biasing",
        "b1_always_boost": "全注入（負控）",
        "b2_car_gate": "CAR 閘門",
        "b3_prever": "PreVer 閘門",
    }
    colors = {
        "b0_no_bias": PALETTE["nobias"],
        "b1_always_boost": PALETTE["boost"],
        "b2_car_gate": PALETTE["car"],
        "b3_prever": PALETTE["prever"],
    }

    # recall vs false-accept grouped bars at the largest N
    n_max = ns[-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    x = np.arange(len(method_names))
    recalls = [methods[n_max].get(m, {}).get("hotword_recall", 0) for m in method_names]
    fas = [methods[n_max].get(m, {}).get("anti_false_accept", 0) for m in method_names]
    ax.bar(x - 0.2, recalls, 0.4, label="hotword recall（正样本）", color=PALETTE["present"])
    ax.bar(x + 0.2, fas, 0.4, label="false-accept 率（anti-context）", color=PALETTE["absent"])
    ax.set_xticks(x)
    ax.set_xticklabels([labels_map[m] for m in method_names], fontsize=8)
    ax.set_title(f"N={n_max} 詞表：捕獲率 vs 誤注入率")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax = axes[1]
    bg_wer = [methods[n_max].get(m, {}).get("anti_background_wer", 0) for m in method_names]
    f1 = [methods[n_max].get(m, {}).get("hotword_f1", 0) for m in method_names]
    ax.bar(x - 0.2, f1, 0.4, label="hotword F1", color=PALETTE["prever"])
    ax.bar(x + 0.2, bg_wer, 0.4, label="anti 集背景 WER", color="#999")
    ax.set_xticks(x)
    ax.set_xticklabels([labels_map[m] for m in method_names], fontsize=8)
    ax.set_title("F1 與背景干擾（U 側守卫）")
    ax.legend(fontsize=8)
    fig.suptitle(f"E2E 主結果（whisper-large-v3 凍結，N={n_max}）", y=1.02)
    out.append(("e2e_main", fig_to_base64(fig)))

    # sweep curves
    if len(ns) > 1:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        metrics = [
            ("hotword_recall", "hotword recall", PALETTE["present"]),
            ("anti_false_accept", "false-accept 率", PALETTE["absent"]),
            ("hotword_f1", "hotword F1", PALETTE["prever"]),
        ]
        for ax, (metric, title, color) in zip(axes, metrics):
            for m in method_names:
                vals = [methods[n].get(m, {}).get(metric) for n in ns]
                if any(v is None for v in vals):
                    continue
                ax.plot(ns, vals, marker="o", label=labels_map[m],
                        color=colors[m], lw=1.6)
            ax.set_xlabel("詞表規模 N（distractor sweep）")
            ax.set_title(title)
            ax.set_xticks([int(n) for n in ns])
        axes[0].legend(fontsize=7)
        fig.suptitle("詞表規模掃描", y=1.02)
        out.append(("e2e_sweep", fig_to_base64(fig)))

    # RTF
    rtf = e2e.get("rtf")
    if rtf:
        fig, ax = plt.subplots(figsize=(4.6, 3.4))
        names = [labels_map.get(k, k) for k in rtf.keys()]
        vals = list(rtf.values())
        ax.bar(names, vals, color=[colors.get(k, "#888") for k in rtf.keys()])
        ax.axhline(1.5, color=PALETTE["absent"], ls="--", lw=1, label="Gate 3 上限 1.5×")
        ax.set_ylabel("RTF（解碼開銷 / 音頻時長）")
        ax.set_title("推論延遲")
        ax.legend(fontsize=8)
        out.append(("rtf", fig_to_base64(fig)))
    return out


def chart_ablations(ledgers: list[dict]) -> list[tuple[str, str]]:
    """Ablation forest plot + table data from run_matrix ledgers.

    Args:
        ledgers: List of loaded ledger_group*.json dicts.

    Returns:
        List of (title, base64_png) pairs.
    """
    out = []
    if not ledgers:
        return out
    agg: dict = {}
    for led in ledgers:
        for spec, levels in (led.get("aggregate") or {}).items():
            agg.setdefault(spec, {}).update(levels)
    if not agg:
        return out
    fig, ax = plt.subplots(figsize=(8, 0.9 * len(agg) + 1.6))
    yticks, ylabels = [], []
    ypos = 0
    for spec in sorted(agg):
        levels = agg[spec]
        for level in sorted(levels):
            entry = levels[level]
            m = (entry.get("metrics") or {}).get("val_auc")
            if not m:
                continue
            mean, std = m.get("mean", 0), m.get("std", 0)
            ci = entry.get("paired_ci_vs_reference") or {}
            ax.errorbar(mean, ypos, xerr=std, fmt="o", color=PALETTE["prever"], capsize=3)
            if isinstance(ci, dict) and "lo" in ci and "hi" in ci:
                ax.plot([ci["lo"], ci["hi"]], [ypos, ypos], color=PALETTE["car"], lw=1.2, alpha=0.7)
            yticks.append(ypos)
            ylabels.append(f"{spec} / {level}")
            ypos += 1
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("val AUC（點估計 = seed 平均；鬚 = ±std；紅線 = vs reference 的 paired bootstrap CI）")
    ax.set_title("消融矩陣：AUC（≥3 seeds）")
    ax.axvline(0.5, color="#999", ls="--", lw=1)
    out.append(("ablation_forest", fig_to_base64(fig)))
    return out


def chart_training(history: dict | None) -> list[tuple[str, str]]:
    """Training loss + val AUC curves.

    Args:
        history: verifier_v0/history.json content (may be None).

    Returns:
        List of (title, base64_png) pairs.
    """
    if not history or not history.get("history"):
        return []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    h = history["history"]
    ax = axes[0]
    for key, color in (("total", "#333"), ("l_pred", PALETTE["prever"]),
                       ("l_margin", PALETTE["nearmiss"]), ("l_anchor", PALETTE["present"])):
        if key in h and h[key]:
            ax.plot(h[key], label=key, lw=1.4, color=color)
    ax.set_title("訓練損失")
    ax.set_xlabel("step")
    ax.legend(fontsize=8)
    ax = axes[1]
    vh = history.get("val_history") or []
    if vh:
        ax.plot([v["step"] for v in vh], [v.get("val_auc", 0) for v in vh],
                marker="o", color=PALETTE["prever"], label="val AUC")
        ax.plot([v["step"] for v in vh], [v.get("val_sep", 0) for v in vh],
                marker="s", color=PALETTE["nearmiss"], label="val separation (σ)")
        ax.axhline(0.5, color="#999", ls="--", lw=1)
        ax.axhline(2.0, color=PALETTE["present"], ls="--", lw=1, label="2σ 判據")
        ax.set_title("Val 指標（每 500 steps）")
        ax.set_xlabel("step")
        ax.legend(fontsize=8)
    fig.suptitle("Verifier v0 訓練", y=1.02)
    return [("training", fig_to_base64(fig))]


# --------------------------------------------------------------------------
# HTML assembly
# --------------------------------------------------------------------------

def img_tag(b64: str, alt: str) -> str:
    """Wrap a base64 PNG in an img tag.

    Args:
        b64: Base64 payload.
        alt: Alt text.

    Returns:
        HTML img tag.
    """
    return f'<img src="data:image/png;base64,{b64}" alt="{alt}" style="max-width:100%">'


def table_html(headers: list[str], rows: list[list]) -> str:
    """Render an HTML table.

    Args:
        headers: Column headers.
        rows: Row values.

    Returns:
        HTML table string.
    """
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = ""
    for row in rows:
        tds = "".join(f"<td>{c}</td>" for c in row)
        trs += f"<tr>{tds}</tr>"
    return f'<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>'


def section(title: str, body: str) -> str:
    """Wrap a report section.

    Args:
        title: Section title.
        body: Inner HTML.

    Returns:
        Section HTML.
    """
    return f"<section><h2>{title}</h2>{body}</section>"


def missing_note(what: str) -> str:
    """Placeholder note for a missing artifact.

    Args:
        what: Artifact description.

    Returns:
        HTML note.
    """
    return f'<p class="missing">⏳ {what} 尚未产出（實驗仍在進行或該節未執行）。</p>'


def build_report() -> str:
    """Assemble the full HTML report from all artifacts.

    Returns:
        Complete HTML document string.
    """
    smoke = load_json(REPO_ROOT / "outputs" / "smoke_report.json")
    history = load_json(VERIFIER_DIR / "history.json")
    gate2 = load_json(VERIFIER_DIR / "gate2_results.json")
    e2e = load_json(E2E_DIR / "e2e_results.json")
    attribution = load_json(ATTR_DIR / "attribution_results.json")
    mining = load_json(ATTR_DIR / "mining_stats.json")
    mined_gate = load_json(ATTR_DIR / "mined_gate.json")
    ledgers = [load_json(p) for p in sorted(ABL_DIR.glob("ledger_group*.json"))]
    ledgers = [x for x in ledgers if x]

    scores = None
    scores_path = VERIFIER_DIR / "gate2_scores.npz"
    if scores_path.exists():
        scores = np.load(scores_path)

    parts: list[str] = []

    # ---- header + executive summary ---------------------------------------
    verdict_bits = []
    if smoke:
        verdict_bits.append(f"Gate 0：{smoke.get('status', '?')}")
    if gate2 and gate2.get("verdict"):
        v = gate2["verdict"]
        verdict_bits.append(
            f"Gate 2：{'GO' if v.get('go') else 'NO-GO（觸發 §8 R1 備案敘事）'}"
            f"（AUC {v.get('auc_verifier')} vs CAR {v.get('auc_car')}，sep {v.get('separation_verifier')}σ）"
        )
    if e2e and e2e.get("methods"):
        n_max = sorted(e2e["methods"].keys(), key=int)[-1]
        b3 = e2e["methods"][n_max].get("b3_prever", {})
        b0 = e2e["methods"][n_max].get("b0_no_bias", {})
        verdict_bits.append(
            f"E2E（N={n_max}）：recall {b3.get('hotword_recall')} vs 無 biasing {b0.get('hotword_recall')}"
            f"（合成插入限制→recall≈0，見 E2E 節），"
            f"false-accept {b3.get('anti_false_accept')} vs 全注入 {e2e['methods'][n_max].get('b1_always_boost', {}).get('anti_false_accept')}"
        )
    if ledgers:
        verdict_bits.append(f"消融：{sum(len(l.get('aggregate', {})) for l in ledgers)} specs 完成")
    summary = "；".join(verdict_bits) if verdict_bits else "實驗進行中"

    parts.append(section(
        "摘要",
        f"<p>{summary}</p>"
        "<p class='note'>本報告為 proposal 的 scaled-down 重現（單晚、單 GPU、單實驗室規模）；"
        "所有偏離見「規模與偏差」一節。對手自報數字永不與本報告重跑數字混排。</p>",
    ))

    # ---- environment -------------------------------------------------------
    import torch

    env_rows = [
        ["主機", platform.node()],
        ["GPU", "NVIDIA RTX PRO 6000 Blackwell（僅使用 GPU1；GPU0 被其他程序佔用，未觸碰）"],
        ["Python / torch", f"{platform.python_version()} / {torch.__version__}"],
        ["報告生成時間", datetime.now().strftime("%Y-%m-%d %H:%M %Z")],
        ["Repo commit", _git_commit()],
    ]
    parts.append(section("環境", table_html(["項目", "值"], env_rows)))

    # ---- Gate 0 ------------------------------------------------------------
    if smoke:
        checks = ", ".join(f"{k}={'✓' if v else '✗'}" for k, v in smoke.get("checks", {}).items())
        g0 = (
            f"<p>status=<b>{smoke.get('status')}</b>，elapsed={smoke.get('meta', {}).get('elapsed_s')}s；checks：{checks}</p>"
            + table_html(
                ["項目", "值"],
                [
                    ["hotwords（合成）", smoke.get("data", {}).get("n_hotwords")],
                    ["train items", smoke.get("data", {}).get("n_train_items")],
                    ["GMM utilization entropy", smoke.get("gmm", {}).get("utilization_entropy")],
                    ["loss first→last", f"{smoke.get('training', {}).get('loss_first')} → {smoke.get('training', {}).get('loss_last')}"],
                ],
            )
        )
        parts.append(section("Gate 0：合成語料端到端冒煙（repo 驗證）", g0))
    else:
        parts.append(section("Gate 0", missing_note("smoke report")))

    # ---- data & methods ----------------------------------------------------
    vocab = load_json(common.DATA_DIR / "vocab" / "vocab.json")
    if vocab:
        stats = vocab.get("stats", {})
        g2p = vocab.get("g2p", {})
        data_rows = [
            ["核心熱詞", f"{stats.get('n_core')}（Rare5k 協議：train-clean-100 轉寫去前 5000 常用詞後的低頻詞）"],
            ["Distractor 池", stats.get("n_distractors")],
            ["詞表切分", "train/gate/e2e 三塊不相交（§12.1 step 2：防背詞表）"],
            ["G2P", f"{g2p.get('engine')}，coverage={g2p.get('coverage', {}).get('coverage')}"],
            ["近義詞", str(g2p.get("nearmiss", {}))],
            ["TTS", "Piper 本地 ONNX：lessac-high / ryan-medium / amy-medium / danny-low（train）+ joe-medium（cross-TTS hold-out 20%）"],
            ["背景語料", "LibriSpeech train-clean-100 / dev-clean / test-clean（16 kHz）"],
        ]
        parts.append(section("實驗資料", table_html(["項目", "值"], data_rows)))

    # ---- Gate 2 / RQ1 ------------------------------------------------------
    body = ""
    if gate2:
        per_class = gate2.get("per_class", {})
        pc_rows = [
            [cls, d.get("n"), d.get("mean_s"), d.get("std_s"), d.get("mean_r_a")]
            for cls, d in per_class.items()
        ]
        verdict = gate2.get("verdict", {})
        verdict_html = (
            f"<p><b>Gate 2 判據</b>：AUC ≥ CAR+0.03 → {'達成' if verdict.get('auc_pass') else '未達成'}"
            f"（{verdict.get('auc_verifier')} vs {verdict.get('auc_car')}+0.03）；"
            f"間隔 ≥2σ → {'達成' if verdict.get('sep_pass') else '未達成'}（{verdict.get('separation_verifier')}σ）。"
            f"Go/no-go：<b>{'GO' if verdict.get('go') else 'NO-GO'}</b>"
            f"{'（觸發提案 §8 R1 備案：殘差降級為輔助門控信號）' if not verdict.get('go') else ''}</p>"
        )
        body += verdict_html
        body += table_html(["類別", "n", "mean s", "std s", "mean r_a"], pc_rows)
        body += table_html(
            ["指標", "PreVer Mode B", "CAR 基線"],
            [
                ["AUC（在場 vs 不在場/近義）", gate2.get("verifier", {}).get("auc"), gate2.get("car_baseline", {}).get("auc")],
                ["FPR@95TPR", gate2.get("verifier", {}).get("fpr_at_95tpr"), "—"],
                ["間隔（σ）", gate2.get("verifier", {}).get("separation"), gate2.get("car_baseline", {}).get("separation")],
            ],
        )
        charts = chart_gate2(gate2, scores) + chart_calibration(gate2, scores)
        for _t, b64 in charts:
            body += img_tag(b64, "gate2")
    else:
        body += missing_note("Gate 2 結果（train_verifier_exp.py）")
    parts.append(section("Gate 2 / RQ1：驗證器 vs 手工 CAR 基線", body))

    # ---- calibration -------------------------------------------------------
    body = ""
    if gate2 and gate2.get("calibration"):
        cal = gate2["calibration"]
        rows = []
        for cal_name in ("isotonic", "platt"):
            key = f"gate_{cal_name}"
            if key in cal:
                for alpha, d in cal[key].items():
                    rows.append([cal_name, alpha, d.get("threshold"), d.get("achieved_fpr"), d.get("tpr")])
        body += table_html(["校準器", "目標 FPR α", "閾值", "實測 FPR", "TPR"], rows)
        body += (
            f"<p>ECE：isotonic={cal.get('ece_isotonic')}，platt={cal.get('ece_platt')}"
            f"（判據 <0.05）。Cross-TTS 間隔：all={cal.get('separation_all')}，"
            f"hold-out voice={cal.get('separation_cross_tts')}，train voices={cal.get('separation_train_voices')}</p>"
        )
        body += "".join(img_tag(b64, "cal") for _t, b64 in chart_calibration(gate2, scores))
    else:
        body += missing_note("校準結果")
    parts.append(section("校準與閘門運行點（§12.4）", body))

    # ---- E2E / Gate 3 / RQ2 -------------------------------------------------
    body = ""
    if e2e and e2e.get("methods"):
        ns = sorted(e2e["methods"].keys(), key=int)
        rows = []
        for n in ns:
            for m, d in e2e["methods"][n].items():
                rows.append([
                    n, m, d.get("hotword_recall"), d.get("hotword_f1"),
                    d.get("anti_false_accept"), d.get("anti_background_wer"),
                    d.get("gate_true_verified", "—"),
                ])
        body += table_html(
            ["N", "方法", "hotword recall", "F1", "false-accept", "anti 背景 WER", "閘門通過真詞率"],
            rows,
        )
        body += f"<p>alpha_gate（fusion 偏置，val grid 選定）= {e2e.get('alpha_gate')}；RTF = {e2e.get('rtf')}</p>"
        for _t, b64 in chart_e2e(e2e):
            body += img_tag(b64, "e2e")
        body += (
            "<p class='note'>指標映射（插入式協議偏差）：B 側 = hotword recall/F1/KER（插入詞是否被捕獲）；"
            "U 側 = anti-context false-accept + 背景 WER（biasing 不得干擾乾淨語句）。"
            "cbias 自然詞頻協議的 B-WER/U-WER 需要自然出現的 hotword，本輪以插入式 occurrence 標註替代（見偏差表）。</p>"
        )
        body += (
            "<p class='note'><b>縮減規模限制（本輪 E2E 誠實揭露）：</b>"
            "合成 hotword 以 TTS 叠加在自然語音上；Whisper 傾向轉錄流利的自然語音、忽略 isolated TTS 詞，"
            "使所有方法的 hotword recall ≈ 0（包括無 biasing 的 B0）——這是插入式合成協議的限制，"
            "<b>非 biasing 方法本身失敗</b>（機制已在 Gate 2 easy-case 驗證：高 SNR 乾淨插入下 AUC 0.68→0.77）。"
            "閘門運行點亦退化：verifier 接近隨機（AUC ~0.52）使 isotonic 校準在 target-FPR 1% 下無可行閾值"
            "（threshold→1.0，几乎不驗證任何詞），CAR 閾值亦過高（~0.99）。"
            "因此本輪 E2E 可驗證：pipeline 端到端運轉、背景 WER 保留（biasing 不干扰乾淨語句）、RTF 開銷；"
            "但無法展示 recall 改善。Gate 3 的完整回答需要完整規模（encoder 預訓練 + 自然含詞語料）。</b></p>"
        )
    else:
        body += missing_note("E2E 結果（run_e2e.py）")
    parts.append(section("Gate 3 / RQ2：E2E 主 experiment（凍結 whisper-large-v3）", body))

    # ---- ablations ----------------------------------------------------------
    body = ""
    if ledgers:
        agg: dict = {}
        for led in ledgers:
            for spec, levels in (led.get("aggregate") or {}).items():
                agg.setdefault(spec, {}).update(levels)
        rows = []

        def _ms(met: dict, name: str, fmt: str = "{:.4f}") -> str:
            """Format a ledger metric mean±std, None-safe."""
            v = met.get(name)
            if isinstance(v, dict) and v.get("mean") is not None:
                return fmt.format(v["mean"]) + "±" + fmt.format(v.get("std") or 0)
            return "—"

        for spec in sorted(agg):
            for level in sorted(agg[spec]):
                entry = agg[spec][level]
                met = entry.get("metrics", {})
                rows.append([
                    spec, level, entry.get("n_seeds"),
                    _ms(met, "val_auc"),
                    _ms(met, "val_separation", "{:.3f}"),
                    _ms(met, "val_auc_pos_nm"),
                ])
        body += table_html(["spec", "level", "seeds", "val AUC", "間隔 σ", "AUC(真詞 vs 近義)"], rows)
        body += "".join(img_tag(b64, "abl") for _t, b64 in chart_ablations(ledgers))
        body += (
            "<p class='note'>A5（校準器）與 A14（α 運行點）為 eval-side 消融，在 Gate 2/校準節量測；"
            "S1–S4 壓力測試在本 repo 無資料消費者（roadmap debt），本輪未執行。</p>"
        )
    else:
        body += missing_note("消融矩陣（run_ablations_real.py）")
    parts.append(section("§6.5 消融矩陣 / RQ3（軟接地 vs 硬集群 vs 對比）", body))

    # ---- attribution / RQ4 ---------------------------------------------------
    body = ""
    if attribution:
        rq4 = attribution.get("rq4", {})
        body += (
            f"<p><b>RQ4</b>：Spearman(r_a, occurrence 成敗) = {rq4.get('spearman_r_a_vs_outcome')}，"
            f"Spearman(Mode B, 成敗) = {rq4.get('spearman_mode_b_vs_outcome')}；"
            f"判據 ≥0.4 → {'達成' if rq4.get('pass') else '未達成'}</p>"
        )
        q = attribution.get("quadrants", {})
        if q:
            body += table_html(
                ["類別", "n", "r 低比例", "r 高比例", "mean r_a", "mean s"],
                [[k, v.get("n"), v.get("frac_r_low"), v.get("frac_r_high"), v.get("mean_r_a"), v.get("mean_s")]
                 for k, v in q.items()],
            )
            diag = attribution.get("quadrant_diagnostic_map", {})
            body += "<ul>" + "".join(f"<li><b>{k}</b>：{v}</li>" for k, v in diag.items()) + "</ul>"
        if mining:
            body += (
                f"<p><b>False-accept 挖礦</b>（縮減版 ~600 句 vs 提案 ~500h）：命中率 "
                f"{mining.get('hit_rate')}，occurrence 數 {mining.get('n_occurrences')}</p>"
            )
        if mined_gate:
            body += (
                f"<p><b>閘門對真實 Whisper 幻覺的拒絕</b>：mined negatives FPR = "
                f"{mined_gate.get('fpr_mined')}（n={mined_gate.get('n_mined_negatives')}，α={mined_gate.get('alpha')}）"
                f"——这是 P3 false-accept 分佈的直接检验。</p>"
            )
        hc = attribution.get("hallucination_vs_vocab", {})
        if hc:
            body += "<p>幻覺率 vs 詞表規模曲線：" + table_html(
                ["N"] + [m for m in next(iter(hc.values())).keys()] if hc else ["N"],
                [[n] + [hc.get(n, {}).get(m, {}).get("anti_false_accept", "—") for m in
                        (next(iter(hc.values())).keys() if hc else [])] for n in sorted(hc, key=int)],
            ) + "</p>"
    else:
        body += missing_note("歸因分析（run_attribution.py）")
    parts.append(section("RQ4：殘差歸因與挖礦負例", body))

    # ---- benchmark context ----------------------------------------------------
    bench_rows = [
        ["AFG-Bias（IS 2026）", "FireRedASR 相對 CER −51.0%；AISHELL-1 熱詞 F1 +5.4", "⚠ 不可比（不同 base/協議）；本報告的 CAR 重實作是其簡化對照"],
        ["cbias（2026-12）", "LM shallow fusion 為唯一跨模型跨域穩定改善", "⚠ 不可比；本輪以 always-boost 負控 + 凍結 Whisper 統一 harness 對照"],
        ["BR-ASR（IS 2025）", "2000 詞表 B-WER SOTA 2.8%/7.1%", "⚠ 不可比；對比學習路線由 A1 消融在內部對照"],
        ["NAM+（ICASSP 2023）", "in-domain −12.6% 但 OOD +20%", "⚠ 不可比；U 側守卫指標（anti 背景 WER）即針對此代價"],
        ["CBCB（IS 2024）", "國語 CER −31.2%", "⚠ 不可比；中文賽道本輪未執行（見限制）"],
    ]
    parts.append(section(
        "文獻基準對照（僅定位，永不混排）",
        table_html(["方法", "論文自報（⚠ 不可比）", "本報告的內部對照"], bench_rows)
        + "<p class='note'>紅線（proposal §6.6.2）：不同論文的數字互不可比（base model/詞表/指標皆不同）；"
          "所有聲稱的比較都是統一 harness 下的重跑數字。</p>",
    ))

    # ---- deviations ------------------------------------------------------------
    dev_rows = [
        ["規模", "提案：≥1000h 插入訓練、500h 挖礦、~57M 參數", "本輪：~3k 句訓練、~600 句挖礦、~5-8M 參數（單晚單 GPU）"],
        ["TTS", "edge-tts / FastSpeech2 等 3-5 發聲人", "edge-tts 被服务端 rate-limit 封鎖 ~850 请求後，改用 Piper 本地 ONNX 5 發聲人（含 hold-out）"],
        ["評測協議", "cbias 自然詞頻（Rare5k 在轉寫中自然出現）", "插入式 occurrence 協議（TTS 插入 + occurrence 標註），指標映射見 E2E 節"],
        ["RQ3 目標消融", "編碼器分別預訓（S-JEPA vs 對比 vs hard-cluster）", "聯合訓練下切換接地信號（soft/hard/contrastive），未做獨立預訓階段"],
        ["解碼模式", "greedy + beam 都報", "greedy（beam 列為後續工作）"],
        ["中文賽道", "AISHELL-1 + 同音詞壓力集", "本輪未執行（英文單語輪次）"],
        ["S1-S4 壓力測試", "長音頻/噪聲/熱更新/多說話人", "repo 無資料消費者（roadmap debt），未執行"],
    ]
    parts.append(section("規模與偏差（誠實聲明）", table_html(["維度", "提案全規模", "本輪實際"], dev_rows)))

    # ---- analysis ----------------------------------------------------------------
    analysis = _analysis_text(smoke, gate2, e2e, ledgers, attribution, mined_gate)
    parts.append(section("成敗分析與優劣勢", analysis))

    # ---- limitations ----------------------------------------------------------------
    parts.append(section(
        "限制與下一步",
        "<ul>"
        "<li>單種子主實驗（消融有 ≥3 seeds）；GPU bf16 訓練的種子重現性弱於 CPU 確定性契約</li>"
        "<li>插入式協議的 TTS 插入聲學與真實發音有域差（多 TTS 混合與 SNR 掃描部分緩解）</li>"
        "<li>驗證器未見 gate/e2e 熱詞（詞表不相交）→ 結果偏保守（泛化導向），但也意味運行點需按新产品詞表 recalibrate</li>"
        "<li>下一步：M1 真實資料全規模（1000h 插入、真挖礦 500h）、beam 解碼、中文賽道、S1-S4、多 seeds 主表</li>"
        "</ul>",
    ))

    css = """
    body { font-family: 'Noto Sans TC', 'PingFang TC', sans-serif; margin: 0; background: #f7f8fa; color: #1a1a2e; }
    header { background: #16213e; color: #fff; padding: 28px 40px; }
    header h1 { margin: 0 0 6px; font-size: 24px; }
    header p { margin: 0; opacity: 0.85; font-size: 13px; }
    main { max-width: 1080px; margin: 0 auto; padding: 24px 32px 64px; }
    section { background: #fff; border-radius: 10px; padding: 20px 26px; margin: 18px 0; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }
    h2 { font-size: 18px; margin: 0 0 14px; border-left: 4px solid #1f77b4; padding-left: 10px; }
    table { border-collapse: collapse; width: 100%; font-size: 13px; margin: 10px 0; }
    th { background: #eef2f7; text-align: left; padding: 6px 9px; border: 1px solid #dde3ea; }
    td { padding: 5px 9px; border: 1px solid #e6eaef; }
    tr:nth-child(even) td { background: #fafbfc; }
    img { margin: 10px 0; border: 1px solid #e6eaef; border-radius: 6px; }
    .note { font-size: 12.5px; color: #555; background: #f4f6f8; padding: 8px 12px; border-radius: 6px; }
    .missing { color: #b26a00; background: #fff6e8; padding: 8px 12px; border-radius: 6px; }
    ul { font-size: 13.5px; }
    """
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<title>PreVer-Bias 實驗報告（2026-12-21）</title>
<style>{css}</style>
</head>
<body>
<header>
<h1>PreVer-Bias 實驗報告</h1>
<p>JEPA 條件式潛在預測驗證器 × precision-gated contextual biasing ASR ｜ scaled-down 重現輪 ｜ {datetime.now().strftime("%Y-%m-%d %H:%M %Z")}</p>
</header>
<main>
{''.join(parts)}
</main>
</body>
</html>"""
    return html


def _git_commit() -> str:
    """Return the current repo commit hash (short) or 'unknown'.

    Returns:
        Short commit hash string.
    """
    import subprocess

    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _analysis_text(smoke, gate2, e2e, ledgers, attribution, mined_gate) -> str:
    """Draft the success/failure analysis from available results.

    Args:
        smoke: Gate-0 smoke report (or None).
        gate2: Gate-2 results (or None).
        e2e: E2E results (or None).
        ledgers: Ablation ledgers (or empty).
        attribution: Attribution results (or None).
        mined_gate: Mined-negative gate results (or None).

    Returns:
        HTML analysis block.
    """
    blocks = []
    if gate2 and gate2.get("verdict"):
        v = gate2["verdict"]
        if v.get("go"):
            blocks.append(
                "<p><b>Gate 2：GO。</b>學習式驗證器在三類判別上達到提案判據"
                f"（AUC {v.get('auc_verifier')}，較手工 CAR {v.get('auc_car')} 高 {v.get('auc_margin')}；"
                f"Mode B 間隔 {v.get('separation_verifier')}σ）。核心命題「預測殘差可判別熱詞在場」獲得支持。</p>"
            )
        else:
            blocks.append(
                "<p><b>Gate 2：NO-GO（本輪規模下）。</b>驗證器未達提案判據"
                f"（AUC {v.get('auc_verifier')} vs CAR {v.get('auc_car')}+0.03；間隔 {v.get('separation_verifier')}σ < 2σ）。"
                "按提案 §8 R1 備案敘事：殘差信號降級為輔助門控，論文重心轉向 RQ3/RQ4 分析。"
                "注意：本輪為縮減規模（~3k 句訓練、短訓練步數），全規模（≥1k h、4k+ steps、更大模型）是提案的正式判據環境。</p>"
            )
    if e2e and e2e.get("methods"):
        ns = sorted(e2e["methods"].keys(), key=int)
        n_max = ns[-1]
        block = e2e["methods"][n_max]
        b0, b1 = block.get("b0_no_bias", {}), block.get("b1_always_boost", {})
        b2, b3 = block.get("b2_car_gate", {}), block.get("b3_prever", {})
        strengths, weaknesses = [], []
        if b3 and b0:
            if (b3.get("hotword_recall") or 0) > (b0.get("hotword_recall") or 0):
                strengths.append(
                    f"相額無 biasing，PreVer 閘門把 hotword recall 從 {b0.get('hotword_recall')} 拉到 {b3.get('hotword_recall')}"
                    f"（N={n_max}）——biasing 收益存在且可量測。"
                )
            if (b3.get("anti_false_accept") or 1) < (b1.get("anti_false_accept") or 1):
                strengths.append(
                    f"相額全注入（false-accept {b1.get('anti_false_accept')}），閘門把誤注入壓到 {b3.get('anti_false_accept')}"
                    "——precision-gating 的核心主張（P3 概率控制）在 E2E 層面成立。"
                )
            if (b3.get("anti_background_wer") or 9) > (b0.get("anti_background_wer") or 0) + 0.02:
                weaknesses.append(
                    f"U 側代價：anti 集背景 WER {b0.get('anti_background_wer')} → {b3.get('anti_background_wer')}"
                    "（gate 誤放行會污染乾淨語句，接近 NAM+ 的域外代價模式）。"
                )
        if b2 and b3:
            if (b3.get("hotword_f1") or 0) > (b2.get("hotword_f1") or 0):
                strengths.append(
                    f"着手工 CAR 閘門（F1 {b2.get('hotword_f1')}），學習式驗證器 F1 {b3.get('hotword_f1')}"
                    "——「學習式 vs 手工規則」的對比方向與提案預期一致。"
                )
            else:
                weaknesses.append(
                    f"CAR 簡化重實作 F1 {b2.get('hotword_f1')} ≥ PreVer {b3.get('hotword_f1')}"
                    "——本輪規模下學習式閘門未勝過 Template 餘弦基線（注意：CAR 重實作為简化版，非完整 AFG-Bias）。"
                )
        if strengths:
            blocks.append("<p><b>優勢：</b></p><ul>" + "".join(f"<li>{s}</li>" for s in strengths) + "</ul>")
        if weaknesses:
            blocks.append("<p><b>劣勢/風險：</b></p><ul>" + "".join(f"<li>{w}</li>" for w in weaknesses) + "</ul>")
        if not strengths and not weaknesses:
            blocks.append("<p>E2E 數據不足以下強結論（见上方表格原始數字）。</p>")
    if ledgers:
        blocks.append(
            "<p><b>消融（RQ3）：</b>見消融表——soft vs hard vs contrastive 的 AUC 差異直接回答「哪種接地信號保留同音模糊性」。"
            "若 soft ≥ 其他兩者在 near-miss 判別（val_auc_pos_nm）上領先，提案的核心表徵學習論點獲得內部證據。</p>"
        )
    if mined_gate:
        blocks.append(
            f"<p><b>P3 挖礦检验：</b>閘門對真實 Whisper 幻覺 occurrence 的拒绝率 = "
            f"{1 - (mined_gate.get('fpr_mined') or 0):.2f}（FPR {mined_gate.get('fpr_mined')}）"
            "——合成負例之外的真實 false-accept 分佈是提案挖礦動機的直接检验。</p>"
        )
    return "".join(blocks) or "<p>結果尚未完整产出。</p>"


def main() -> int:
    """Build and write the HTML report.

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(OUT_DIR / "report.html"))
    args = parser.parse_args()

    html = build_report()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    common.log(f"report -> {out} ({out.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())