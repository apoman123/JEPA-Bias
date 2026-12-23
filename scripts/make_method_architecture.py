#!/usr/bin/env python3
"""JEPA-Bias method architecture figure (paper-quality schematic).

Precise text labels via matplotlib (no AI image generation).
Outputs: docs/figures/method_architecture.{svg,pdf,png}

Run:
  uv run --isolated --no-project --python 3.13 --with "matplotlib==3.11.2" \
      python scripts/make_method_architecture.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito color-blind-safe palette
BLUE = "#0072B2"      # existing skeleton (AFG-Bias-style CAR)
ORANGE = "#E69F00"    # our contribution (calibrated predictive gate)
GRAY_E = "#555555"
GRAY_F = "#F4F4F4"
ARROW = "#333333"
BLUE_F = "#EAF3FB"
ORANGE_F = "#FCEFD9"
NOTE_E = "#777777"

fig, ax = plt.subplots(figsize=(7.2, 11.9))
ax.set_xlim(0, 100)
ax.set_ylim(-12, 153)
ax.axis("off")
fig.patch.set_facecolor("white")


def rbox(x0, y0, x1, y1, fc, ec, lw=1.2, ls="solid", zorder=3, alpha=1.0, rounding=1.4):
    p = FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0,
        boxstyle=f"round,pad=0,rounding_size={rounding}",
        fc=fc, ec=ec, lw=lw, ls=ls, zorder=zorder, alpha=alpha,
    )
    ax.add_patch(p)
    return p


def group(x0, y0, x1, y1, ec):
    """Dashed translucent group background (zorder 0)."""
    rbox(x0, y0, x1, y1, fc=ec, ec=ec, lw=1.0, ls=(0, (4, 2)),
         zorder=0, alpha=0.07, rounding=1.8)


def ribbon(x0, y0, x1, y1, fc, tc, text, fs=7.5):
    rbox(x0, y0, x1, y1, fc=fc, ec=fc, lw=0, zorder=3, rounding=1.0)
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold", color=tc, zorder=4)


def arrow(y_from, y_to, x=47, label=None, lxy=None, fs=7.5, color=ARROW):
    a = FancyArrowPatch((x, y_from), (x, y_to), arrowstyle="-|>",
                        mutation_scale=13, color=color, lw=1.3,
                        shrinkA=0, shrinkB=0, zorder=2)
    ax.add_patch(a)
    if label:
        lx, ly = lxy
        ax.text(lx, ly, label, ha="left", va="center", fontsize=fs, color="#222222", zorder=4)


def T(x, y, s, **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    kw.setdefault("zorder", 4)
    ax.text(x, y, s, **kw)


CX = 47          # main column center
BX0, BX1 = 24, 70  # main box x-extent
GX0, GX1 = 17, 73  # group background x-extent

# ---------------- Title ----------------
T(50, 149.8, "JEPA-Bias: Precision-Gated Contextual Biasing",
  fontsize=12.5, fontweight="bold", color="#111111")
T(50, 145.9, "via Calibrated Predictive Verification",
  fontsize=12.5, fontweight="bold", color="#111111")

# ---------------- B1: Inputs ----------------
rbox(BX0, 126, BX1, 139, GRAY_F, GRAY_E)
T(CX, 136.2, "Inputs", fontsize=9.5, fontweight="bold")
T(CX, 133.2, "audio utterance (target hotword inserted)", fontsize=8)
T(CX, 130.4, "bias list (target hotword + distractors)", fontsize=8)
T(CX, 127.8, "CAR templates", fontsize=8)
arrow(125.5, 121.3)

# ---------------- Existing group: CAR retrieval ----------------
group(GX0, 100.5, GX1, 120.8, BLUE)
ribbon(GX0 + 1.5, 116.8, GX1 - 1.5, 120.3, BLUE, "white",
       "EXISTING · AFG-Bias-style CAR skeleton")
rbox(BX0, 102.5, BX1, 115.3, BLUE_F, BLUE, lw=1.3)
T(CX, 112.6, "CAR retrieval", fontsize=9.5, fontweight="bold", color="#0B4F80")
T(CX, 109.3, "acoustic-evidence retrieval proposes candidate", fontsize=7.5)
T(CX, 106.3, "hotwords (sliding-window cosine alignment)", fontsize=7.5)
arrow(102.0, 97.8)

# ---------------- B3: JEPA encoder ----------------
rbox(BX0, 85.5, BX1, 97.3, GRAY_F, GRAY_E)
T(CX, 94.6, "JEPA encoder", fontsize=9.5, fontweight="bold")
T(CX, 91.6, "encode audio context + candidate hotword", fontsize=8)
T(CX, 88.4, r"→ latent representations $z_{\mathrm{ctx}}$, $z_{\mathrm{hw}}$", fontsize=8)
arrow(85.0, 80.8)

# ---------------- Our group: calibrated predictive verification ----------------
group(GX0, 28.3, GX1, 79.8, ORANGE)
ribbon(GX0 + 0.8, 75.6, GX1 - 0.8, 79.5, ORANGE, "black",
       "OUR CONTRIBUTION · calibrated predictive gate", fs=7.5)
# side note: what it replaces
ax.plot([GX1, 75.0], [77.5, 77.5], ls=(0, (2, 2)), color=ORANGE, lw=1.0, zorder=2)
for yy, s in [(78.6, "replaces hand-crafted"),
              (76.4, "cosine-threshold gate;"),
              (74.2, "(prior gating: heuristic"),
              (72.0, "or uncalibrated).")]:
    T(75.2, yy, s, ha="left", fontsize=7, style="italic", color="#444444")

# B4: conditional latent prediction (core novelty)
rbox(BX0, 59.5, BX1, 73.8, ORANGE_F, ORANGE, lw=1.5)
T(CX, 71.6, "Conditional latent prediction (disc-head)",
  fontsize=8, fontweight="bold", color="#7A5200")
T(CX, 68.8, "\u201cif this hotword were really in this audio,", fontsize=7.5)
T(CX, 66.4, "could the model predict its latent rep", fontsize=7.5)
T(CX, 63.6, "from context?\u201d → predictive residual $r$", fontsize=8)

# side note: residual semantics (dashed callout)
rbox(74.6, 57.5, 99.8, 70.0, "#FAFAFA", NOTE_E, lw=0.9, ls=(0, (3, 2)), rounding=1.0)
T(75.3, 67.8, "Residual semantics", ha="left", fontsize=7.5, fontweight="bold")
T(75.3, 65.0, "small r → acoustic evidence", ha="left", fontsize=6.5)
T(75.3, 62.6, "explains bias prior → keep;", ha="left", fontsize=6.5)
T(75.3, 60.2, "large r → suppress.", ha="left", fontsize=6.5)
a = FancyArrowPatch((BX1 + 0.3, 64.5), (74.2, 64.5), arrowstyle="-|>",
                    mutation_scale=9, color=NOTE_E, lw=0.9,
                    ls=(0, (3, 2)), shrinkA=0, shrinkB=0, zorder=2)
ax.add_patch(a)

arrow(59.0, 54.8, label="residual $r$", lxy=(48.3, 56.9))

# B5: calibration
rbox(BX0, 44.3, BX1, 54.3, ORANGE_F, ORANGE, lw=1.5)
T(CX, 51.9, "Calibration (isotonic, 5-fold CV)", fontsize=9.5,
  fontweight="bold", color="#7A5200")
T(CX, 49.2, r"residual $r$ → calibrated", fontsize=7.5)
T(CX, 46.6, r"$P(\mathrm{present}\ |\ \mathrm{audio},\ \mathrm{context})$", fontsize=7.5)
arrow(43.8, 39.6, label=r"calibrated $P(\mathrm{present})$", lxy=(48.3, 41.7))

# B6: calibrated gate
rbox(BX0, 29.3, BX1, 39.8, ORANGE_F, ORANGE, lw=1.5)
T(CX, 37.4, "Calibrated gate @ target FPR", fontsize=9.5,
  fontweight="bold", color="#7A5200")
T(CX, 35.0, "gate at target false-accept rate", fontsize=7.5)
T(CX, 32.8, "(deploy FPR = 1%) → probabilistic", fontsize=7.5)
T(CX, 30.6, "false-accept control", fontsize=7.5)
arrow(28.9, 25.1)

# ---------------- B7: logits fusion ----------------
rbox(BX0, 14.6, BX1, 24.6, GRAY_F, GRAY_E)
T(CX, 21.9, "Logits fusion (plug-in, sparse mask)", fontsize=8.5, fontweight="bold")
T(CX, 19.0, "gated-in hotwords boost decoder logits of", fontsize=8)
T(CX, 16.2, "frozen Whisper-large-v3 (base model frozen)", fontsize=8)
arrow(14.1, 9.9)

# ---------------- B8: output ----------------
rbox(BX0, 2.4, BX1, 9.4, GRAY_F, GRAY_E, lw=1.6)
T(CX, 7.5, "Output: transcript with", fontsize=8.5, fontweight="bold")
T(CX, 4.7, "precision-gated biasing", fontsize=8.5, fontweight="bold")

# ---------------- Footnote ----------------
T(50, -4.0, "JEPA ambiguity preservation attacks homophone / near-miss confusion",
  fontsize=8, style="italic", color="#444444")
T(50, -7.6, "bilingual evaluation: EN (LibriSpeech rare-5k) + zh (AISHELL-1)",
  fontsize=8, style="italic", color="#444444")

# ---------------- Save ----------------
for ext, kw in [("svg", {}), ("pdf", {}),
                ("png", {"dpi": 300})]:
    fig.savefig(OUT / f"method_architecture.{ext}",
                bbox_inches="tight", pad_inches=0.15,
                facecolor="white", **kw)
    print("wrote", OUT / f"method_architecture.{ext}")