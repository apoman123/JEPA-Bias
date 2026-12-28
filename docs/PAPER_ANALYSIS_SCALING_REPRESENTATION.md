# Paper analysis material — WS-D scaling ladder + representation analysis

Purpose: prose for the paper's analysis/discussion section (plan §5b D4.3;
排程 Phase 0, 2026-12-28). Every number traces to a server artifact or a
cited notes section — no hand-typed or invented values. The report-side
counterparts are §H (`wsd_scaling_html`) and §I (`wsd_representation_html`)
in `scripts/ws6_build_final_report.py`, which parse the same artifacts and
compute the same verdicts in code.

Sources: `docs/WSB_SCALING_NOTES.md` (Agent A, WS-D D1/D2),
`docs/WSB_REPRESENTATION_NOTES.md` (Agent B, WS-D D3),
`docs/archive/MODEB_DIAGNOSIS_AND_IMPROVEMENTS.md` (ModeB boundary),
artifacts under `outputs/experiments/` (`wsd_scaling_curves.json`,
`wsd_param_table.json`, `diagnose_modeb_wsd_en_*`,
`v2_ws3_bilingual/gate_metrics__{v2zh,wsdS1,wsdL1}.json`,
`d3_representation/d3_probe_battery_*.json`,
`d3_representation/d3_attribution_*.json`,
`d3_representation/d3_anchor_analysis.json`).

---

## 1. Scaling: the verdict is PLATEAU — 21× total params buy no measurable gain

**Protocol.** The verifier encoder ladder S (192/4/6) → M (384/6/6) → L
(768/12/12) holds the predictor pinned at 4 layers (plus a masked
predictor pinned at 4, unused in verifier training) so the L total stays
inside the ~50–100M proposal budget: active params (trainable in verifier
training, ZH vocab) run 3.62M → 15.30M → 87.29M = **24.1× active / 21.1×
total / 44.8× encoder** (`wsd_param_table.json`; notes §1). Data, exposure
(32k items), update count, schedule shape and lr are identical at every
level — only model size varies (Track A: the production protocol, batch 8
× 4000 steps, at every level; seeds 20261221-22-23).

**Dual-regime rationale (user directive).** Two standing directives
conflict at this parameter scale: fix the production update budget
(comparability) vs. saturate VRAM (efficiency). A VRAM-saturating batch at
M/L under a fixed 32k-sample budget leaves ~16–21 gradient steps per run —
size effects dominated by under-optimization. The pre-registered resolution
(notes §3) reports BOTH regimes: Track A (verdict track, comparability)
and Track B (L only, VRAM-saturating, robustness). Track B lands inside
the Track-A band: L at b512×62 (31,744 samples, 77,376MB = 79% VRAM)
scores disc p-v-r 0.7663 vs Track-A L 0.7645±0.0030, 2.5× faster wall
time; M b1024×31 hits the window-masking guard (documented boundary), the
b512×62 retry gives 0.7664 (notes §6.3). **The verdict does not depend on
the batch/steps regime.**

**Result (Track A, 3 seeds mean±std; `wsd_scaling_curves.json`).** ZH disc
p-vs-rest: S 0.7644±0.0013 → M 0.7646±0.0007 → L 0.7645±0.0030;
**Δ(L−S) = +0.0001** against a pre-registered ≥ +0.01 criterion (notes
§5) — not met, and |Δ| is well inside the 3-seed bands. EN replication
agrees: 0.7425±0.0029 → 0.7430±0.0035, Δ +0.0005. The D1 linear-probe
criterion (ed-2 present-vs-nearmiss, EN lineage, `diagnose_modeb_wsd_*`):
0.5467 → 0.5490, **Δ +0.0023** vs a ≥ +0.03 criterion — not met;
representation-level near-miss separability does not scale with encoder
size. Calibration and regression gates pass: ECE iso(L) 0.0422±0.0066
< 0.05; ModeA r_a Δ(L−S) −0.0068 ≥ −0.01 (no regression; ModeA is noisy
±0.02–0.06 at all sizes). The harness criterion (≥ +0.005) was not
evaluated at L within the original session (cost-gate breach, notes
§6.6/§7.5 — the L score stage projected ~70 min/ckpt vs the ≤45-min
gate); the harness L-cell is re-running under the parent's cost-gate
override (notes §9) and is **pending — in flight**. The evaluable S cell
(`gate_metrics__wsdS1.json`) lands 0.9709 vs the 0.9749-family baseline
(`gate_metrics__v2zh.json`) — no +0.005 headroom exists at S either
(ceiling effect), so the verdict is unaffected.

**Computed verdict: PLATEAU** — both evaluable registered criteria unmet,
gates pass, no degradation. No forced positivity: 21× total params (24×
active) at fixed data/updates buy nothing measurable on this task family.

**Init axis (secondary).** 960h-pretrained vs random init at S: ZH
+0.0034 (0.7644±0.0013 → 0.7678±0.0035; inside combined bands → not
significant at n=3), EN +0.0049 (0.7425±0.0029 → 0.7474±0.0018 ws4-reuse;
marginally exceeds summed bands). Direction consistent across lineages,
magnitude below the +0.01 bar; residual (s) and near-miss metrics do not
improve with pretrain init (notes §6.3/§6.5). The ZH init uses the
EN-data-pretrained encoder (cross-lingual — the only asset that exists;
notes §7.3). M/L size-matched 960h pretrains (compute-matched budget
rule, notes §9) are **pending — in flight** (overnight stages 2–5).

**Resolution axis (D2.5, n=1).** patch_frames 3→1 changes no signal
within bands at either S (0.7660 vs 0.7644±0.0013) or L (0.7615 vs
0.7645±0.0030) and DROPS wall time (S 170.8s vs 186.6s; L 195.4s vs
260.2s) — 3× tokens/step improves GPU utilization at batch 8 (the GPU was
latency/overhead-bound, not compute-bound; `wsd_scaling_curves.json`
patch1 groups).

**Cost (Track A, ZH; notes §6.2 + curves JSON).** S 186.6±13.3 s / 280MB;
M 199.8±17.4 s / 775MB; L 260.2±54.0 s / 2,992MB per 4000-step run; S
pre960h 168.7±3.1 s / 280MB. S→M wall time is flat (GPU under-saturated
at both sizes); S→L is +39% wall for 21× params. At batch 8 no level
saturates the 96GB GPU — the physical consequence of the 5.5→117M scale
range, quantified by Track B (above).

## 2. Representation: captured ≈ leaked — the encoder keeps everything

**Feature definition (user directive, 2026-12-28).** KEEP = the context
and textual content the speech represents; REMOVE = acoustic nuisance
(speaker/TTS timbre, channel, SNR). The D3 probe battery (linear probes
with permutation nulls + bootstrap CIs on frozen representations; notes
§1) measures both sides per target on the production checkpoints
(en_p1/zh_p1/en_116h) and the 9-cell ZH scale ladder.

**Captured (content).** Word identity macro-OvR 0.8206 (EN, 84 classes)
/ 0.8532 (en_116h); ZH 0.6079 over 297 classes (accuracy uninformative at
~2 items/class — macro only). Phoneme identity mean AUC 0.7067–0.7466.
Background-word context decode 0.67–0.73 from OUT-of-window pools (utt/
ctx) vs 0.59–0.64 in-window — the two content axes are spatially
separated, as expected. Presence p-vs-rest 0.7291–0.7701 (win_L4),
present from the patch embedding and roughly flat in depth at S
(embed 0.7301–0.7429 → L4).

**Leaked (nuisance — not suppressed).** TTS-backend binary up to 0.9148
(ZH, win_L4; EN n/a — all-piper gate); speaker 5-class macro-OvR
0.7963–0.8417 (prod) rising to 0.858–0.863 at ladder L; speaker-holdout
(cross-TTS) binary 0.5976–0.6549 (prod utt) — and on the ladder it GROWS
with size (§3); noise-floor/SNR proxy Spearman ρ 0.8721–0.9546; segment
identity macro-OvR 0.9541–0.9796. Captured ≈ leaked at the representation
level: the soft-grounded JEPA encoder keeps both content and nuisance.

**Where suppression actually happens: the head.** Disc-head attribution
(exact autograd on the production decision function, logit-rebuild sanity
≤6e-6; notes §3): occluding z_W collapses p-vs-rest to exactly chance in
both languages (EN 0.745→0.500, drop 0.245; ZH 0.7613→0.500, drop
0.2613), while occluding ANY hotword-embedding interaction block moves
AUC by ≤0.001; saliency mass z_W 0.8787 (EN) / 0.8211 (ZH) vs the three
e_h blocks combined 0.1213 / 0.1789. The head is a **z_W-only acoustic
presence detector** (Mode A domain): it explains the chance-level
p-vs-nearmiss (EN 0.500 / ZH 0.5236 baselines) and the high
presence-style precision (C3.3/P4.2 0.981–0.992, cited notes §3.4) —
the word-identity terms are present in the input but carry ~0 saliency
because BCE on present-vs-absent never forces them to be used.
Consequence: content-conditioned precision (near-miss rejection) needs a
TRAINING change (hard near-miss negatives through the head), not
representation surgery (notes §7 priority order).

**Anchor capacity is inert for gate metrics.** A15 ladder (k16/k128/
anchor-off, single seed each, p1 recipe): disc p-v-r spans 0.7436–0.7443
(spread 0.0007; k64 production 0.745, cited notes §4.2); s-based metrics
noise-level (|sep| ≤ 0.15σ). What grounding shapes is the head's
UTILIZATION structure: grounded heads spread over ~12–75 effective
clusters (normalized utilization 0.89–0.90 EN); anchor-off concentrates
(10.8 effective clusters, utilization 0.57). No GMM collapse at any K
(normalized utilization ≥0.93–0.94 GMM-side). The anchor is a
representation-structure regularizer, not a discriminability lever, at
this size/budget (notes §4.3).

## 3. HEADLINE: scale buys leakage, not content

The two workstreams converge on one statement (computed from the 9
ladder batteries, `d3_probe_battery_scale_*_zh_random*.json`; notes §5;
corroborated from the verifier side by the cross-TTS guard, notes §6.3c
+ `wsd_scaling_curves.json` `sep_cross_tts`/`sep_train_voices` columns):

- **Content capture is FLAT across S→M→L**: word-id macro-OvR per-level
  means 0.607 / 0.609 / 0.604 (spread 0.005); presence win_L4 ranges
  overlap (S 0.725–0.739, M 0.713–0.731, L 0.693–0.731); phoneme/bg-word
  flat where measured.
- **Nuisance leakage GROWS**: speaker-holdout utt AUC 0.65–0.73 (S) →
  0.73–0.79 (M) → 0.79–0.81 (L); speaker 5-class 0.834–0.844 →
  0.853–0.861 → 0.858–0.863; backend ~0.84–0.89 with L at the top; SNR
  ρ 0.85–0.90 at every level. Verifier-side mirror: cross-TTS-slice score
  separation grows with size in both lineages (ZH 0.0657→0.1188→0.1960;
  EN 0.1224→0.2106) while train-voice separation is flat-to-shrinking
  (ZH 0.1111→0.0919→0.0263) — larger encoders increasingly exploit
  TTS/speaker-identity mismatch as a presence proxy. Honest caveat: the
  absolute separations are small (≤0.21σ, far below the 2σ criterion) and
  per-seed noise is large; the signal is the consistent direction across
  lineages and slices.
- **Presence DECAYS with depth at M/L**: best presence sits in mid layers
  (M: 0.721–0.731; L: 0.722–0.732) while the LAST layer — which the disc
  head reads — is worse (M L6 0.709–0.726; L L12 0.693–0.702; Δ −0.02…
  −0.04). Deeper ≠ better readout; a mid-layer-readout probe is in
  flight (Agent C, plan 排程 Phase 0).

**The lever is representation engineering, not scale.** Bigger encoders
keep MORE nuisance and buy NO content — the plateau is a
leakage-accumulating plateau, which is why the registered criteria are
content-capture criteria (disc/probe) and why scale is not a free lever.
For deployment this also means: a gate that improves while nuisance
leakage grows may be riding speaker/channel cues that will not transfer
to real multi-speaker deployment — the cross-TTS slice is the guard
metric (notes §5 recommendation 5).

## 4. Honest boundaries (report as-is; none is fixable by scale)

1. **ModeB ed-1 / homophone acoustic identity is information-theoretic.**
   Reproduced at representation level: pooled z_W present-vs-nearmiss
   probes sit at chance in every ED stratum, every layer, every
   checkpoint (en_p1 ed1 0.5129 CI [0.4521, 0.5739] train 0.8865 n=748;
   ed2 0.4682 CI [0.3901, 0.5376] train 0.9886 n=452; zh_p1 ed0-homophone
   0.5095 n=1040; ed1 0.4495 train 1.000 n=160; en_116h ed1 0.4978 / ed2
   0.5386 — all CIs contain 0.5). At M/L the ed-1 probe falls BELOW
   chance (0.361–0.416) with train AUC 1.0 — a memorization signature:
   the bigger models memorize the present-vs-nearmiss split instead of
   generalizing an acoustic-detail direction. The root-cause analysis
   (`docs/archive/MODEB_DIAGNOSIS_AND_IMPROVEMENTS.md`: acoustic
   equivalence + encoder resolution; the coarse residual mechanism
   dilutes phoneme-level differences) plus this representation-level
   re-verification bound what scale could fix: truly acoustically
   identical ed-1 homophones are inseparable by ANY acoustic verifier —
   the road is linguistic-context disambiguation (the v1.5 pivot), not a
   bigger encoder. No layer, no extra steps (8k), no bigger anchor, no
   bigger model moves it.
2. **Ceiling effect** on the harness criterion: the baseline family sits
   at 0.9749 (jepa_utt_n100 AUC) — a +0.005 L-vs-S jump is not credible
   on this evidence (notes §6.6).
3. **Calibration risk on the residual score s**: the disc head's presence
   decision is voice-invariant (EN disc AUC train-voices 0.7453 vs
   cross-TTS 0.7445, Δ −0.0008; ZH 0.7535 vs 0.7947) even though the
   representation encodes voice/backend heavily — but mean s varies by
   voice (EN −0.112…+0.005; ZH −0.074…+0.045; notes §2.4: ±0.06–0.11) →
   per-voice calibration/offset handling for any s-based gating is in
   flight (Agent C, plan 排程 Phase 0). Nuisance suppression happens at
   the HEAD, not in z — so the priority fixes are (a) per-voice s
   calibration and (b) hard near-miss negatives through the head;
   nuisance-subspace projection / GRL only if still pursued, with the
   registered criterion (content drop ≤0.02 while nuisance drops ≥0.15;
   notes §7).
4. **Probe-methodology caveats** (notes §6): probe jitter ±0.01
   (unseeded torch init); ZH word-id accuracy uninformative (297
   classes); the ED-pair same-vs-diff probe is confounded (shared TTS
   renders + 67% same-voice pairs) and excluded from conclusions — the
   gate-ED-strata probe is the honest acoustic-detail measure; SNR is a
   noise-floor PROXY (insertion SNR not recorded per item); ctx
   presence-leak (0.71–0.73) flags an insertion-artifact shortcut that
   the gate protocol does not exploit; A15 ladder + D1 probes are single
   seed; ZH backend/voice partially confounded (EN all-piper → backend
   probe n/a); en_116h has no disc head (attribution/disc-leakage n/a).
5. **Pending — in flight** (fold-in design: `wsd_scaling_followup.json`
   + regenerated `wsd_scaling_curves.json`; report §H/§I cells fill
   without builder changes): harness L-cell metrics at L (overnight
   stage 1, `gate_metrics__wsdL1.json`), M/L 960h size-matched init axis
   (stages 2–5), mid-layer readout probe, per-voice s calibration, hard
   near-miss negatives (Phase 1).

## 5. One-paragraph summary (paper-ready)

Scaling the verifier encoder 21× in total parameters (24× active;
3.62M→87.29M) at fixed data and updates yields a PLATEAU: disc
present-vs-rest Δ(L−S) = +0.0001 (criterion ≥ +0.01), EN replication
+0.0005, linear-probe ed-2 Δ +0.0023 (criterion ≥ +0.03), with
calibration (ECE iso 0.0422 < 0.05) and no ModeA regression; the verdict
is robust to the batch/steps regime (VRAM-saturating Track B lands inside
the Track-A band) and the 960h init axis adds a direction-consistent but
sub-criterion +0.003–0.005 at S. The representation analysis explains
why scale is not the lever: the encoder captures content strongly
(word-identity macro-OvR 0.82–0.85 EN; phoneme 0.71–0.75; background-word
context 0.67–0.73) AND keeps acoustic nuisance strongly (TTS backend up
to 0.91; speaker 5-class 0.78–0.86; SNR proxy ρ 0.87–0.95) — captured ≈
leaked — while across the ladder content capture stays flat and nuisance
leakage GROWS (speaker-holdout 0.65–0.73 → 0.79–0.81; cross-TTS score
separation 0.066→0.196 ZH). The disc head is a z_W-only acoustic presence
detector (occlusion collapses it to chance; e_h interaction blocks carry
~0 saliency), anchor capacity is inert for gate metrics, and the ModeB
ed-1 acoustic-identity boundary is information-theoretic — reproduced at
representation level, with a memorization signature (test below chance,
train 1.0) at M/L. The lever is representation engineering (per-voice
calibration of the residual score, hard near-miss negatives through the
head, mid-layer readout) and linguistic-context disambiguation — not
scale.