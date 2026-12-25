#!/usr/bin/env python3
"""JEPA-Bias method architecture figure (paper-quality schematic).

Precise text labels via matplotlib (no AI image generation).
Outputs: docs/figures/method_architecture.{svg,pdf,png}          (vertical, for paper)
         docs/figures/method_architecture_landscape.{svg,pdf,png} (landscape, for PPT)

Landscape layout (PPT-friendly, ~16:9): the proposed method is the centerpiece —
a dominant orange group (JEPA encoder -> conditional latent prediction with the
explicit residual computation -> calibration -> calibrated gate -> logits fusion
-> output) with a prominent KEY-NOVELTY banner; the existing CAR-style (AFG-Bias-inspired) CAR
skeleton is kept concise in a left column clearly marked "EXISTING". Every text
artist is measured programmatically (canvas / data-range / owner-box extent
checks) before the landscape files are saved.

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
BLUE = "#0072B2"      # existing skeleton (CAR-style, AFG-Bias-inspired)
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
       "EXISTING · CAR-style (AFG-Bias-inspired) skeleton")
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


# =====================================================================
# LANDSCAPE (PPT-friendly) VERSION -> method_architecture_landscape.*
#
# The proposed method is the centerpiece. Layout (canvas 147 x 81 units,
# 10 units/inch -> figsize 14.7 x 8.1, ~16:9):
#   - left column  : EXISTING CAR-style (AFG-Bias-inspired) skeleton, kept concise
#                    (Inputs -> CAR retrieval), clearly marked baseline;
#                    elbow arrow feeds candidate hotwords into the method.
#   - orange group : OUR PROPOSED METHOD (dominant, full width) as a
#                    2-row flow -- row 1 left-to-right: JEPA encoder ->
#                    conditional latent prediction (disc-head, explicit
#                    residual computation) -> calibration (isotonic, CV5,
#                    held-out calibration split); row 2 right-to-left:
#                    calibrated gate @ target FPR -> logits fusion ->
#                    output transcript. Prominent KEY-NOVELTY banner at
#                    the group bottom.
#   - right margin : dashed "Residual semantics" callout attached to the
#                    gate; bottom-left notation key; footnote at bottom.
# Every text artist is extent-checked (canvas / data-range / owner box)
# before the landscape files are saved.
# =====================================================================

fig2, ax2 = plt.subplots(figsize=(15.2, 8.1))
ax2.set_xlim(0, 152)
ax2.set_ylim(0, 81)
ax2.axis("off")
fig2.patch.set_facecolor("white")

_ltexts = []  # (text_artist, owner_patch_or_None)


def Lrbox(x0, y0, x1, y1, fc, ec, lw=1.2, ls="solid", zorder=3,
          alpha=1.0, rounding=1.4):
    p = FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0,
        boxstyle=f"round,pad=0,rounding_size={rounding}",
        fc=fc, ec=ec, lw=lw, ls=ls, zorder=zorder, alpha=alpha,
    )
    ax2.add_patch(p)
    return p


def LT(x, y, s, owner=None, **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    kw.setdefault("zorder", 4)
    t = ax2.text(x, y, s, **kw)
    _ltexts.append((t, owner))
    return t


def Lstack(cx, ytop, ybot, lines, owner=None, step=2.5):
    """Vertically center (text, fontsize, fontweight, color|None) lines."""
    n = len(lines)
    y = (ytop + ybot) / 2 + (n - 1) * step / 2
    for s, fs, wt, col in lines:
        kw = {"fontsize": fs}
        if wt == "italic":
            kw["style"] = "italic"
        else:
            kw["fontweight"] = wt
        if col:
            kw["color"] = col
        LT(cx, y, s, owner=owner, **kw)
        y -= step


def Larrow(x0, y0, x1, y1, label=None, lxy=None, lha="left", fs=7.5,
           color=None, ls="solid", ms=11, lw=1.3):
    ax2.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms,
        color=color or ARROW, lw=lw, linestyle=ls,
        shrinkA=0, shrinkB=0, zorder=2))
    if label:
        LT(lxy[0], lxy[1], label, ha=lha, va="center", fontsize=fs,
           color="#222222")


# ---------------- Title ----------------
LT(76.0, 77.5,
   "JEPA-Bias: Precision-Gated Contextual Biasing "
   "via Calibrated Predictive Verification",
   fontsize=13, fontweight="bold", color="#111111")
LT(76.0, 73.9,
   "method pipeline \u00b7 landscape (PPT) version \u00b7 focus: our proposed "
   "calibrated predictive verification",
   fontsize=8, style="italic", color="#666666")

# ---------------- Left column: EXISTING skeleton (concise) -------------
Lrbox(3.0, 30.5, 28.0, 68.0, fc=BLUE, ec=BLUE, lw=1.0, ls=(0, (4, 2)),
      zorder=0, alpha=0.07, rounding=1.8)
_rb = Lrbox(4.0, 64.6, 27.0, 67.6, BLUE, BLUE, lw=0, rounding=1.0)
LT(15.5, 66.1, "EXISTING \u00b7 CAR-style (AFG-Bias-inspired) baseline", owner=_rb,
   fontsize=6.0, fontweight="bold", color="white")

_p = Lrbox(4.3, 50.5, 26.7, 63.0, GRAY_F, GRAY_E)
Lstack(15.5, 63.0, 50.5, [
    ("Inputs", 8.5, "bold", None),
    ("audio + target hotword inserted", 6.3, "normal", None),
    ("bias list: target + distractors", 6.3, "normal", None),
    ("CAR templates", 6.3, "normal", None)], owner=_p, step=2.7)

Larrow(15.5, 50.2, 15.5, 46.8, ms=10)

_p = Lrbox(4.3, 34.0, 26.7, 46.5, BLUE_F, BLUE, lw=1.3)
Lstack(15.5, 46.5, 34.0, [
    ("CAR retrieval", 8.5, "bold", "#0B4F80"),
    ("sliding-window cosine alignment", 6.5, "normal", None),
    ("proposes candidate hotwords", 6.5, "normal", None)], owner=_p, step=3.0)

# elbow arrow: CAR retrieval -> JEPA encoder (row-1 col A)
ax2.plot([26.9, 29.4, 29.4], [43.0, 43.0, 55.25], color=ARROW, lw=1.3,
         zorder=2, solid_capstyle="projecting")
Larrow(29.4, 55.25, 33.3, 55.25)

# ---------------- Orange group: OUR PROPOSED METHOD ---------------------
Lrbox(31.5, 12.0, 126.5, 68.0, fc=ORANGE, ec=ORANGE, lw=1.0,
      ls=(0, (4, 2)), zorder=0, alpha=0.07, rounding=1.8)
_ob = Lrbox(33.5, 64.6, 124.5, 67.6, ORANGE, ORANGE, lw=0, rounding=1.0)
LT(79.0, 66.1,
   "\u2605 OUR PROPOSED METHOD \u00b7 calibrated predictive verification",
   owner=_ob, fontsize=8.5, fontweight="bold", color="black")

# Row-1 column geometry (A: 33.5-56, B: 60-91, C: 96-122.5)
R1T, R1B = 63.0, 47.5      # row-1 box y-extent (h = 15.5)
R2T, R2B = 42.0, 26.5      # row-2 box y-extent (h = 15.5)
_MID1 = (R1T + R1B) / 2    # 55.25
_MID2 = (R2T + R2B) / 2    # 34.25

# --- E1: JEPA encoder (row 1, col A) ---
_p = Lrbox(33.5, R1B, 55.0, R1T, GRAY_F, GRAY_E)
Lstack(44.25, R1T, R1B, [
    ("JEPA encoder", 9, "bold", None),
    ("encode audio context +", 7, "normal", None),
    ("candidate hotword", 7, "normal", None),
    ("\u2192 latent representations", 7, "normal", None),
    (r"$z_{\mathrm{ctx}}$, $z_{\mathrm{hw}}$", 8, "normal", None)],
    owner=_p, step=2.6)

# --- E2: conditional latent prediction (disc-head) -- explicit computation
_p = Lrbox(59.0, R1B, 90.0, R1T, ORANGE_F, ORANGE, lw=1.5)
Lstack(74.5, R1T, R1B, [
    ("Conditional latent prediction", 8.5, "bold", "#7A5200"),
    ("(disc-head)", 8.5, "bold", "#7A5200"),
    ("\u201cif this hotword were really in this audio, could", 7, "normal", None),
    ("the model predict its latent rep from context?\u201d", 7, "normal", None),
    (r"context-only prediction $\hat{z}_{\mathrm{hw}}$ of the window:",
     7, "normal", None),
    (r"$r\,=\,\mathrm{mean}\,[\,1-\cos(\hat{z}_{\mathrm{hw}},\, z_{\mathrm{hw}})\,]$",
     8.3, "normal", "#7A5200"),
    ("(verification residual for each candidate)", 6.4, "italic", "#555555")],
    owner=_p, step=2.25)

# --- E3: calibration (row 1, col C) ---
_p = Lrbox(96.5, R1B, 123.0, R1T, ORANGE_F, ORANGE, lw=1.5)
Lstack(109.75, R1T, R1B, [
    ("Calibration (isotonic, 5-fold CV)", 8, "bold", "#7A5200"),
    ("held-out calibration split;", 7, "normal", None),
    ("isotonic map (CV5 ECE);", 7, "normal", None),
    ("residual $r$ \u2192 calibrated", 7, "normal", None),
    (r"$P(\mathrm{present}\ |\ \mathrm{audio},\ \mathrm{context})$",
     7.2, "normal", None)], owner=_p, step=2.6)

# --- Row-1 flow arrows ---
Larrow(55.0, _MID1, 59.0, _MID1)                                   # E1 -> E2
Larrow(90.0, _MID1, 96.5, _MID1)                                   # E2 -> E3
LT(93.25, 58.1, "residual", fontsize=6.2, color="#222222")
LT(93.25, 56.4, r"$r$", fontsize=6.2, color="#222222")
Larrow(109.75, R1B, 109.75, R2T,                                   # E3 -> E4
       label="calibrated\nP(present)", lxy=(111.3, 44.7),
       lha="left", fs=6.8, ms=10)

# --- E4: calibrated gate (row 2, col C) ---
_p = Lrbox(96.5, R2B, 123.0, R2T, ORANGE_F, ORANGE, lw=1.5)
Lstack(109.75, R2T, R2B, [
    ("Calibrated gate @ target FPR", 8.5, "bold", "#7A5200"),
    ("\u03c4 = threshold at target FPR", 7, "normal", None),
    ("(deploy FPR = 1%)", 7, "normal", None),
    ("P(present) \u2265 \u03c4 \u2192 inject bias;", 7, "normal", None),
    ("P(present) < \u03c4 \u2192 suppress;", 7, "normal", None),
    ("probabilistic false-accept control", 7, "normal", None)],
    owner=_p, step=2.45)

# --- E5: logits fusion (row 2, col B) ---
_p = Lrbox(59.0, R2B, 90.0, R2T, GRAY_F, GRAY_E)
Lstack(74.5, R2T, R2B, [
    ("Logits fusion (plug-in, sparse mask)", 8.5, "bold", None),
    ("+\u03b1 uniform bias on gated-in hotwords'", 7, "normal", None),
    ("subword-token logits (\u03b1 = boost strength;", 7, "normal", None),
    ("sparse mask: non-verified tokens untouched)", 7, "normal", None),
    ("frozen Whisper-large-v3 decoder", 7, "normal", None),
    ("(base model frozen)", 7, "normal", None)], owner=_p, step=2.45)

# --- E6: output (row 2, col A) ---
_p = Lrbox(33.5, R2B, 55.0, R2T, GRAY_F, GRAY_E, lw=1.6)
Lstack(44.25, R2T, R2B, [
    ("Output: transcript with", 8.5, "bold", None),
    ("precision-gated biasing", 8.5, "bold", None),
    ("bias injected only where", 7, "normal", None),
    ("P(present) \u2265 \u03c4 (gated-in hotwords)", 7, "normal", None)],
    owner=_p, step=2.7)

# --- Row-2 flow arrows (right -> left) ---
Larrow(96.5, _MID2, 90.0, _MID2, ms=10)                            # E4 -> E5
Larrow(59.0, _MID2, 55.0, _MID2, ms=10)                            # E5 -> E6

# --- Prominent KEY-NOVELTY banner (group bottom) ---
_bn = Lrbox(33.5, 14.0, 124.5, 24.5, ORANGE, ORANGE, lw=0, rounding=1.2)
LT(79.0, 21.9,
   "\u2605 KEY NOVELTY \u2014 replaces the hand-crafted cosine-threshold gate",
   owner=_bn, fontsize=8.5, fontweight="bold", color="black")
LT(79.0, 19.1,
   "with learned CALIBRATED predictive verification \u2192 calibrated",
   owner=_bn, fontsize=8, fontweight="bold", color="black")
LT(79.0, 16.5,
   "false-accept probability control (\u03c4 @ target FPR; deploy FPR = 1%)",
   owner=_bn, fontsize=8, fontweight="bold", color="black")

# ---------------- Right margin: Residual-semantics callout ---------------
_cb = Lrbox(129.5, 29.5, 150.5, 43.0, "#FAFAFA", NOTE_E, lw=0.9,
            ls=(0, (3, 2)), rounding=1.0)
LT(130.4, 40.8, "Residual semantics", owner=_cb, ha="left",
   fontsize=7.2, fontweight="bold")
for _i, _s in enumerate(["small r \u2192 acoustic evidence",
                         "explains bias prior \u2192 keep",
                         "(inject); large r \u2192 suppress",
                         "(homophone / near-miss)."]):
    LT(130.4, 38.0 - _i * 2.2, _s, owner=_cb, ha="left", fontsize=6.3)
Larrow(123.3, _MID2, 129.2, _MID2, color=NOTE_E, ls=(0, (3, 2)),
       ms=9, lw=0.9)

# ---------------- Bottom-left: notation key -------------------------------
_nt = Lrbox(4.8, 13.0, 26.2, 26.5, "#FAFAFA", NOTE_E, lw=0.9,
            rounding=1.0)
LT(5.7, 24.5, "Notation", owner=_nt, ha="left", fontsize=7.2,
   fontweight="bold")
for _i, _s in enumerate([r"$z_{\mathrm{ctx}},\ z_{\mathrm{hw}}$ — JEPA latents",
                         "r — predictive residual",
                         "\u03c4 — threshold @ target FPR",
                         "\u03b1 — fusion boost strength"]):
    LT(5.7, 22.1 - _i * 2.35, _s, owner=_nt, ha="left", fontsize=6.2)

# ---------------- Footnote --------------------------------------------------
LT(76.0, 8.6,
   "JEPA ambiguity preservation attacks homophone / near-miss confusion",
   fontsize=8, style="italic", color="#444444")
LT(76.0, 5.2,
   "bilingual evaluation: EN (LibriSpeech rare-5k) + zh (AISHELL-1)",
   fontsize=8, style="italic", color="#444444")


# ---------------- Programmatic overflow verification -----------------------
def _verify_landscape(fig, ax, items):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fw, fh = fig.get_size_inches() * fig.dpi
    inv = ax.transData.inverted()
    X0, X1, Y0, Y1 = 0.5, 151.5, 3.8, 79.5
    fails = []
    for t, owner in items:
        s = t.get_text()
        bb = t.get_window_extent(renderer=rend)
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fw + 1 or bb.y1 > fh + 1:
            fails.append(f"canvas overflow: {s!r}")
        (dx0, dy0), (dx1, dy1) = inv.transform(
            [(bb.x0, bb.y0), (bb.x1, bb.y1)])
        if dx0 < X0 or dx1 > X1 or dy0 < Y0 or dy1 > Y1:
            fails.append(f"data-range overflow: {s!r} -> "
                         f"x[{dx0:.1f},{dx1:.1f}] y[{dy0:.1f},{dy1:.1f}]")
        if owner is not None:
            ob = owner.get_window_extent(renderer=rend)
            tol = 4.0
            if (bb.x0 < ob.x0 - tol or bb.x1 > ob.x1 + tol
                    or bb.y0 < ob.y0 - tol or bb.y1 > ob.y1 + tol):
                fails.append(f"box overflow: {s!r}")
    return fails


_lfails = _verify_landscape(fig2, ax2, _ltexts)
if _lfails:
    for _f in _lfails:
        print("OVERFLOW:", _f)
    raise SystemExit(f"landscape figure: {len(_lfails)} text-extent "
                     "failure(s); nothing saved")
print(f"landscape overflow check: PASS ({len(_ltexts)} text artists)")

for ext, kw in [("svg", {}), ("pdf", {}), ("png", {"dpi": 300})]:
    fig2.savefig(OUT / f"method_architecture_landscape.{ext}",
                 bbox_inches="tight", pad_inches=0.15,
                 facecolor="white", **kw)
    print("wrote", OUT / f"method_architecture_landscape.{ext}")