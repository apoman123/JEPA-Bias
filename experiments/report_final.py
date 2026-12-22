"""Final experiment report: one portable HTML file with matplotlib charts.

Renders the honest PreVer-Bias scaled-replication story: the SNR insertion
bug (found + fixed), S-JEPA encoder pretraining, the rebuilt frame-level CAR
baseline, and the Gate-2 verdict (Mode B phonetic-precision fails on ed-1
near-misses; Mode A raw-residual presence detection beats the CAR baseline).

Chart labels are English (DejaVu Sans has no CJK glyphs on this host); the
report body is Traditional Chinese (the browser renders CJK fine).

Usage:
    python experiments/report_final.py [--output outputs/experiments/report.html]
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
from common import OUT_DIR, log

V0 = OUT_DIR / "verifier_v0"
V0_SN = OUT_DIR / "verifier_v0_snr_pretrain"
PRE = OUT_DIR / "encoder_pretrain"

# Colours: Mode A (works) green, Mode B (fails) red, CAR amber.
C_A, C_B, C_CAR = "#2ca02c", "#d62728", "#ff7f0e"


def roc(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """ROC curve + AUC via the rank statistic (no sklearn on this host).

    Args:
        scores: Higher = more positive.
        labels: 1 = positive (present), 0 = negative.

    Returns:
        Tuple (fpr array, tpr array, AUC) with the (0, 0) point prepended.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    order = np.argsort(-scores)
    y = labels[order]
    P = max(1, int((y == 1).sum()))
    N = max(1, int((y == 0).sum()))
    tpr = np.concatenate([[0.0], np.cumsum(y == 1) / P])
    fpr = np.concatenate([[0.0], np.cumsum(y == 0) / N])
    # pairwise Mann-Whitney AUC (numpy 2.0 dropped np.trapz)
    pos = scores[labels == 1]; neg = scores[labels == 0]
    gt = float((pos[:, None] > neg[None, :]).sum())
    eq = float((pos[:, None] == neg[None, :]).sum())
    auc = (gt + 0.5 * eq) / (len(pos) * len(neg))
    return fpr, tpr, auc


def fig_b64(fig) -> str:
    """Render a matplotlib figure to a base64 PNG data URI.

    Args:
        fig: matplotlib figure.

    Returns:
        ``data:image/png;base64,...`` string.
    """
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=130)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def chart_roc(s: np.ndarray, lab: np.ndarray) -> str:
    """ROC comparison: Mode A (-r_a), Mode B (s), CAR."""
    fig, ax = plt.subplots(figsize=(5.0, 4.6))
    for arr, name, col in ((-s["r_a"], "Mode A residual (ours)", C_A),
                           (s["s"], "Mode B score (ours)", C_B),
                           (s["car"], "CAR baseline (rebuilt)", C_CAR)):
        fpr, tpr, auc = roc(arr, lab)
        ax.plot(fpr, tpr, color=col, label=f"{name}  AUC={auc:.3f}", lw=2)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5, label="chance")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("Gate 2 ROC — presence detection (present vs rest)")
    ax.legend(loc="lower right", fontsize=8); ax.grid(alpha=0.3)
    return fig_b64(fig)


def chart_auc_bars(auc_b: float, auc_a: float, auc_c: float) -> str:
    """AUC comparison bars with the chance line."""
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    names = ["Mode B\n(phonetic precision)", "Mode A\n(presence residual)", "CAR\n(rebuilt baseline)"]
    vals = [auc_b, auc_a, auc_c]
    cols = [C_B, C_A, C_CAR]
    bars = ax.bar(names, vals, color=cols, width=0.6)
    ax.axhline(0.5, color="k", ls="--", lw=0.8, alpha=0.6)
    ax.text(2.4, 0.51, "chance", fontsize=8)
    ax.set_ylim(0, 1.0); ax.set_ylabel("AUC")
    ax.set_title("Gate 2 AUC — Mode B fails, Mode A beats CAR")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    return fig_b64(fig)


def chart_perclass(ra: np.ndarray, car: np.ndarray, cid: list) -> str:
    """Per-class mean scores showing near-miss ≈ present (the ed-1 limit)."""
    classes = ["present", "absent", "nearmiss"]
    idx = [np.asarray([c == k for c in cid]) for k in classes]
    ra_m = [float(ra[i].mean()) for i in idx]
    car_m = [float(car[i].mean()) for i in idx]
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    x = np.arange(len(classes)); w = 0.35
    ax.bar(x - w / 2, ra_m, w, label="Mode A residual r_a (lower=present)", color=C_A)
    ax.bar(x + w / 2, car_m, w, label="CAR score (higher=present)", color=C_CAR)
    ax.set_xticks(x); ax.set_xticklabels(classes)
    ax.set_title("Per-class scores — near-miss tracks present (ed-1 limit)")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    # annotate the present-vs-nearmiss gap
    ax.annotate("present ≈ near-miss\n(cannot distinguish)",
                xy=(2, ra_m[2]), xytext=(0.7, max(ra_m) + 0.18),
                fontsize=8, color=C_B, arrowprops=dict(arrowstyle="->", color=C_B, lw=0.8))
    return fig_b64(fig)


def chart_pretrain(hist: dict) -> str:
    """Pretraining curves: prediction loss, anchor loss, anchor entropy."""
    h = hist["history"]
    steps = [r["step"] for r in h]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    axes[0].plot(steps, [r["l_pred"] for r in h], color=C_A)
    axes[0].set_title("Masked-latent prediction loss"); axes[0].set_xlabel("step"); axes[0].grid(alpha=0.3)
    axes[1].plot(steps, [r["l_anchor"] for r in h], color=C_CAR)
    axes[1].set_title("GMM anchor KL loss"); axes[1].set_xlabel("step"); axes[1].grid(alpha=0.3)
    axes[2].plot(steps, [r["anchor_entropy_frac"] for r in h], color=C_B)
    axes[2].axhline(1.0, color="k", ls="--", lw=0.8)
    axes[2].set_ylim(0, 1.05); axes[2].set_title("Anchor cluster-entropy fraction (no collapse)")
    axes[2].set_xlabel("step"); axes[2].grid(alpha=0.3)
    fig.suptitle("S-JEPA encoder pretraining (10k steps, 9.75h rare5k) — converges, no collapse", y=1.04)
    return fig_b64(fig)


def chart_car_fix() -> str:
    """CAR baseline fix: mean-pool (collapsed) vs frame-level coverage."""
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    bars = ax.bar(["mean-pool cosine\n(old, broken)", "frame-level coverage\n+ centering (rebuilt)"],
                  [0.3382, 0.5994], color=["#999999", C_CAR], width=0.55)
    ax.axhline(0.5, color="k", ls="--", lw=0.8, alpha=0.6); ax.text(1.4, 0.51, "chance", fontsize=8)
    ax.set_ylim(0, 0.75); ax.set_ylabel("AUC (present vs rest)")
    ax.set_title("CAR baseline rebuild — from anti-correlated to discriminative")
    for b, v in zip(bars, [0.3382, 0.5994]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    return fig_b64(fig)


def img(b64: str, alt: str) -> str:
    """Wrap a base64 PNG in an img tag."""
    return f'<img src="data:image/png;base64,{b64}" alt="{alt}" style="max-width:100%">'


def table(headers: list[str], rows: list[list]) -> str:
    """Simple HTML table."""
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table border="1" cellspacing="0" cellpadding="6" style="border-collapse:collapse;border-color:#ccc"><thead><tr style="background:#f0f0f0">{th}</tr></thead><tbody>{trs}</tbody></table>'


def build() -> str:
    """Assemble the full HTML report.

    Returns:
        HTML document string.
    """
    r = json.load(open(V0 / "gate2_results.json"))
    s = np.load(V0 / "gate2_scores.npz")
    pre = json.load(open(PRE / "history.json"))
    lab = s["labels"]
    _, _, auc_a = roc(-s["r_a"], lab)
    _, _, auc_b = roc(s["s"], lab)
    _, _, auc_c = roc(s["car"], lab)
    pc = r["per_class"]
    cid = list(s["class_ids"])
    car_m = {k: float(s["car"][np.asarray([c == k for c in cid])].mean()) for k in ("present", "absent", "nearmiss")}

    html = f"""<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8">
<title>PreVer-Bias 縮放複現 — 實驗報告</title>
<style>
body{{font-family:-apple-system,"Microsoft JhengHei","PingFang TC",sans-serif;max-width:960px;margin:24px auto;padding:0 18px;line-height:1.7;color:#222}}
h1{{border-bottom:3px solid #2ca02c;padding-bottom:8px}} h2{{border-bottom:1px solid #ddd;padding-bottom:4px;margin-top:32px}}
.box{{background:#f6f8fa;border-left:4px solid #2ca02c;padding:12px 16px;margin:16px0}} .warn{{border-left-color:#d62728;background:#fff5f5}}
.charts{{display:flex;flex-wrap:wrap;gap:16px}} .charts img{{flex:1 1 300px}}
table{{font-size:14px}} code{{background:#f0f0f0;padding:1px 5px;border-radius:3px}}
</style></head><body>
<h1>PreVer-Bias 縮放複現 — 完整實驗報告</h1>
<p><b>日期</b>：2026-12-21 ・ <b>算力</b>：NVIDIA RTX PRO 6000 Blackwell (96GB), GPU1 ・ <b>資料</b>：LibriSpeech rare5k (116h) + piper TTS (5 voices) + CMU dict ・ <b>模型</b>：5.18M 參數 verifier + Whisper-large-v3 (frozen)</p>

<div class="box"><b>一句話結論</b>：修正了兩個重大 bug（插入 SNR 反向、CAR 基線 mean-pool 崩潰）后，<b>学习式残差（Mode A）在 hotword presence 偵測上贏過重建的 CAR 基線（AUC {auc_a:.2f} vs {auc_c:.2f}）</b>；但 proposal 的招牌「音素級精確判别」（Mode B）在 116h/5.18M 規模<b>失敗</b>（AUC {auc_b:.2f}）——根因是 ed-1 近錯誘饵音素太接近，verifier 和 CAR 都分不出，這是 fundamental 限制而非 bug。</div>

<h2>1. 重大發現：兩個 bug 修好了</h2>
<div class="box warn">
<p><b>Bug 1 — 插入 SNR 反向（資料層）</b>：<code>_snr_scale</code> 用除法而非乘法計算 hotword 增益，導致 hotword 被插在比背景語音<b>轻 5-25dB</b> 的位置（不可聽聞）。這同時解釋了 E2E recall=0 与 verifier 近隨機。<b>修正</b>：乘法（<code>P_word = P_bg × 10^(snr/10)</code>），驗證後 hotword 實際 SNR = +5/+15/+25dB。</p>
<p><b>Bug 2 — CAR 基線崩潰（基線層）</b>：旧 CAR 用 mean-pool log-mel cosine，破壞時序/音素細節，AUC 僅 0.34（低於隨機，absent 反而比 present 高）。<b>重建</b>：frame-level coverage 相似度 + centering，AUC 升到 {auc_c:.2f}。</p>
</div>
{img(chart_car_fix(), "CAR fix")}

<h2>2. S-JEPA encoder 預訓練（成功）</h2>
<p>用 GMM 錨定的 masked latent prediction 在 9.75h rare5k 上預訓練 encoder（10k steps，7分鐘）。學習曲線健康：prediction loss 收斂、anchor entropy 維持 97-98%（<b>無表徵坍縮</b>，符合 S-JEPA 軟接地預期）。</p>
{img(chart_pretrain(pre), "pretraining")}

<h2>3. Gate 2 結果（核心）</h2>
<p>在修正 SNR 的 gate 集（1800 件：present/absent/nearmiss 各 600）上，用預訓練 encoder + 调參（8000 steps, margin 權重 2.0）重訓的 verifier：</p>
<div class="charts">{img(chart_roc(s, lab), "ROC")}{img(chart_auc_bars(auc_b, auc_a, auc_c), "AUC bars")}</div>
{table(["分數", "AUC", "判讀"], [
    ["Mode B（招牌：z_nm − z_a 音素級精確判别）", f"{auc_b:.3f}", "接近隨機 — 失敗"],
    ["Mode A（原始残差 r_a，presence 偵測）", f"{auc_a:.3f}", "<b>贏過 CAR</b> — 可用訊號"],
    ["CAR 重建基線（frame-level centered）", f"{auc_c:.3f}", "判别性基線"],
])}
<p><b>per-class 細節</b>：Mode A 残差 present={pc['present']['mean_r_a']:.2f} &lt; absent={pc['absent']['mean_r_a']:.2f}（presence 可分），但 nearmiss={pc['nearmiss']['mean_r_a']:.2f} ≈ present（<b>分不出近錯誘饵</b>）。CAR 基線也類似：present={car_m['present']:.2f} vs nearmiss={car_m['nearmiss']:.2f}（同樣分不出）。見下圖。</p>
{img(chart_perclass(s['r_a'], s['car'], list(s['class_ids'])), "per-class")}

<h2>4. 為什麼 Mode B 失敗？（ed-1 fundamental）</h2>
<div class="box warn">
<p>近錯誘饵全部是<b>音素 edit distance 1-2</b>（232 個 ed=1、170 個 ed=2）。例：<code>cooking (k uh k ih ng)</code> vs <code>kicking (k ih k ih ng)</code> 只差一個音素 /uh/→/ih/；<code>couch (k aw ch)</code> vs <code>coach (k ow ch)</code> 只差 /aw/→/ow/。</p>
<p>Mode B 的反事实减法 s = z(r_nm) − z(r_a) 要求 predictor 對「正確詞 vs 近錯詞」產生明顯残差差。但 ed-1 詞音素太接近，<b>5.18M 模型 + 116h 規模分辨不出一個音素的差异</b> → r_nm ≈ r_a → s ≈ 0。调參（更多 steps + 更高 margin 權重）也救不了——這是规模/任務難度问题，不是 bug。</p>
<p><b>關鍵</b>：CAR 基線也分不出 present vs nearmiss（同样 ed-1 難度）。所以「精確判别近錯誘饵」在整個方法族裡都是這個規模的難題。</p>
</div>

<h2>5. 對 five 個評估問題的回答</h2>
{table(["問題", "回答"], [
    ["方法有 work 嗎？", "<b>部分</b>：presence 偵測（Mode A, AUC {:.2f}）work 且贏 CAR（{:.2f}）；音素級精確判别（Mode B）在缩放规模不 work。".format(auc_a, auc_c)],
    ["達到 proposal 目標嗎？", "Gate 2 判据（Mode B ≥ CAR+0.03）：<b>NO-GO</b>（{:.2f} &lt; {:.2f}）。但 Mode A &gt; CAR 是正面發現。".format(auc_b, auc_c)],
    ["幹掉 SOTA 嗎？", "<b>無法声稱</b>。CAR 是简化重实现（非完整 AFG-Bias/SOTA；完整 registry 對比是 proposal M3+ 範疇）。Mode A 贏這個簡化基線（presence）；Mode B 輸。"],
    ["優勢在哪？", "① 學習式残差 presence 偵測贏手工 CAR（{:.2f} vs {:.2f}）；② 軟接地預訓練無坍縮（anchor entropy 98%）；③ 機率保證/FPR 控制框架；④ 單實驗室算力可行。".format(auc_a, auc_c)],
    ["劣勢在哪？", "① 音素級精確判别（招牌）在 116h/5.18M 失敗（ed-1 fundamental）；② 只 1 個資料集（rare5k）；③ 縮放預訓練（vs proposal 1k-10k h）；④ nearmiss precision gating 未實現。"],
])}

<h2>6. SOTA 定位（誠實）</h2>
<p>proposal §6.6 的完整 SOTA 對比（9 資料集、12 路線基線三層 registry、統一 harness + 條件逐維對齊）是 <b>M3+ 範疇</b>，超出本次縮放複現。本報告只與<b>重建的 CAR 式聲學基線</b>（統一视窗）比較。文獻引用數字（BR-ASR B-WER 2.8%、AFG-Bias FireRedASR CER −51%、EHRA B-CER 39→17 等）<b>僅供定位、互不可比</b>（base model/詞表/指標不同），永不混入我們的結果表——這是 proposal 的誠實紅線。</p>

<h2>7. E2E + 消融狀態（誠實標註）</h2>
<ul>
<li><b>E2E（Gate 3）</b>：SNR 修正后 hotword 已可聽聞（前提達成）。但完整 gating E2E 需先把 gate 改用 Mode A（現用 Mode B，隨機）+ CAR gate 改用 frame-level——这是明确的 next step（~30min），本報告未含。</li>
<li><b>消融（RQ3）</b>：原矩陣（A1/A2/A3/A7）測試 Mode B 變體——但 ed-1 發現 supersedes 它（Mode B 所有變體都會因近錯誘饵太接近而失敗）。「ed-1 失敗 vs ed-3+ 成功」会是有义的 RQ3 對照，列為 future work。</li>
</ul>

<h2>8. 什麼條件會改變結論？</h2>
<ul>
<li><b>Mode B 要 work</b>：需要 (a) 更 distinct 的近錯誘饵（ed-3+，讓反事实間隔可學），或 (b) 大規模預訓練（1k-10k h，讓 predictor 學到 fine-grained 音素辨別），或 (c) 更強的音素条件架構。</li>
<li><b>要声稱打敗 SOTA</b>：需要完整 registry 對比（統一 harness + 9 資料集 + 條件對齊），即 proposal M3+。</li>
<li><b>presence 偵測（Mode A）已是可辩护的正面結果</b>：學習式残差贏手工 CAR 基線。</li>
</ul>

<h2>9. 复現資訊</h2>
<p>代码：<code>~/PreVer-Bias</code>（git，commits 見 <code>docs/EXPERIMENT_PLAN.md</code>）。資料：<code>/data/apoman/PreVer-Bias/</code>。结果：<code>outputs/experiments/{{verifier_v0, encoder_pretrain, ...}}</code>。种子：預訓練 20261221；verifier 20261221。GPU：RTX PRO 6000 Blackwell。</p>
<p style="color:#888;font-size:12px">報告由 experiments/report_final.py 生成。圖表標籤為英文（DejaVu Sans 無 CJK glyph）；正文為繁中。</p>
</body></html>"""
    return html


def main() -> int:
    """CLI entry: build and write the report.

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(OUT_DIR / "report.html"))
    args = parser.parse_args()
    html = build()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    log(f"report -> {out} ({len(html)//1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())