# Paper analysis material — WS-D scaling ladder + representation analysis

Purpose: prose for the paper's analysis/discussion section (plan §5b D4.3;
排程 Phase 0, 2026-12-28; final update round after all experiments
landed, a083638). Every number traces to a server artifact or a cited
notes section — no hand-typed or invented values. The report-side
counterparts are §H (`wsd_scaling_html`), §I
(`wsd_representation_html`) and §J (`d_wave_html`) in
`scripts/ws6_build_final_report.py`, which parse the same artifacts
and compute the same verdicts in code.

Sources: `docs/WSB_SCALING_NOTES.md` (Agent A, WS-D D1/D2),
`docs/WSB_REPRESENTATION_NOTES.md` (Agent B, WS-D D3),
`docs/WSB_FOLLOWUP_NOTES.md` (Agent C follow-up wave),
`docs/WSB_PLAN_REMAINING_NOTES.md` (Agent D plan-remaining wave),
`docs/archive/MODEB_DIAGNOSIS_AND_IMPROVEMENTS.md` (ModeB boundary),
artifacts under `outputs/experiments/` (`wsd_scaling_curves.json`,
`wsd_param_table.json`, `diagnose_modeb_wsd_en_*`,
`v2_ws3_bilingual/gate_metrics__{v2zh,wsdS1,wsdL1}.json`,
`encoder_pretrain_960h_{m,l}/history.json`,
`d3_representation/d3_probe_battery_*.json`,
`d3_representation/d3_attribution_*.json`,
`d3_representation/d3_anchor_analysis.json`,
`wsb_followup/*.json`, `conformal_threshold/`, `ws2/{zh_ctc,zh_lm,
lm_beta_en,trie_boost,ctc_firstpass}/`, `wsb_aed/`).

---

## 1. Scaling: item-level gate2 is flat; the harness OR-branch flips the verdict to HOLDS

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

**Item-level evidence (Track A, 3 seeds mean±std; `wsd_scaling_curves.json`).**
ZH disc p-vs-rest: S 0.7644±0.0013 → M 0.7646±0.0007 → L 0.7645±0.0030;
**Δ(L−S) = +0.0001** against a pre-registered ≥ +0.01 criterion (notes
§5) — not met, and |Δ| is well inside the 3-seed bands. EN replication
agrees: 0.7425±0.0029 → 0.7430±0.0035, Δ +0.0005. The D1 linear-probe
criterion (ed-2 present-vs-nearmiss, EN lineage, `diagnose_modeb_wsd_*`):
0.5467 → 0.5490, **Δ +0.0023** vs a ≥ +0.03 criterion — not met;
representation-level near-miss separability does not scale with encoder
size. Calibration and regression gates pass: ECE iso(L) 0.0422±0.0066
< 0.05; ModeA r_a Δ(L−S) −0.0068 ≥ −0.01 (no regression; ModeA is noisy
±0.02–0.06 at all sizes).

**Harness evidence (utterance-aggregated, ZH seed 20261221, fresh tags).**
The registered harness OR-branch (jepa_utt_n100 AUC Δ L−S ≥ +0.005) IS
met: L-cell 0.9935 vs S-cell 0.9709, **Δ = +0.0226**; FPR@95T 0.0350 vs
0.1050; ECE iso 0.0272 vs 0.0531 (both gates pass < 0.05). The strict
1% FPR rule is FEASIBLE at L (tie mass below target) while infeasible
at S (tie mass 0.035 → cf4e191 rank fallback, overshoot +0.025, as-is);
ECE platt regresses at L (0.0999 vs 0.0735 — reported as-is).
`gate_metrics__wsdL1.json` (overnight chain, 4h17m: score 116min +
calscore 139min, notes §6.6).

**Computed verdict: HOLDS via the registered harness OR-branch** — with
two evidence-quality caveats (notes §6.5): (a) the harness cells are
single checkpoint/seed each (same-seed protocol noise ±0.004 vs
Δ +0.0226 — ~5× noise but formally unreplicated; 3-seed harness
replication is recommended before productizing); (b) the 3-seed
item-level gate2 evidence is flat, so the gain is
utterance-aggregated gating/calibration, NOT item-level
discrimination. The n0/word/car gates come out numerically identical
across all three checkpoints (flagged; mechanism not investigated,
notes §6.6).

**Init axis (secondary).** 960h-pretrained vs random init at S: ZH
+0.0034 (0.7644±0.0013 → 0.7678±0.0035; inside combined bands → not
significant at n=3), EN +0.0049 (0.7425±0.0029 → 0.7474±0.0018 ws4-reuse;
marginally exceeds summed bands). Direction consistent across lineages,
magnitude below the +0.01 bar; residual (s) and near-miss metrics do not
improve with pretrain init (notes §6.3/§6.5). The ZH init uses the
EN-data-pretrained encoder (cross-lingual — the only asset that exists;
notes §7.3). **Size×init interaction (size-matched 960h pretrains,
compute-matched; overnight)**: S +0.0034 → M +0.0015 (0.7661±0.0027) →
L −0.0037 (0.7608±0.0037) — a **monotone decline**: the 960h data does
NOT help more at larger sizes (opposite of the directive's hypothesis;
all 3-seed bands overlap — suggestive, not conclusive at n=3). The
pretrains themselves: M b2048, 3036 steps, 79.4 min, 77.9GB = 79.5%
VRAM, stability PASS (anchor frac 0.969); L b512, 2068 steps, 51.8 min,
67.5GB = 69%, stability PASS (0.984); L b1024 projected >120GB → OOM
(untested; b512 is the max candidate; `encoder_pretrain_960h_{m,l}/
history.json`, notes §9). Side effects as-is: L-pre960h improves ECE iso
(0.0292 vs 0.0422) and lowers sep_cross_tts (0.126 vs 0.196, noisy);
pre960h verifier runs train slower (M 308.4 vs 199.8 s, recorded, not
investigated).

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
  −0.04). Deeper ≠ better readout. The follow-up mid-layer readout probe
  reproduced the probe-level mid win at L (0.7321 vs 0.6921 final,
  +0.0400; `wsb_midlayer_probe-swap.json`) but the retrained production
  disc head is layer-robust (mid − final ≤ +0.0027 across all five
  checkpoints, `wsb_midlayer_heads.json`) — the head MLP absorbs the
  depth decay. **NOT adopted** (Agent C, follow-up notes §2).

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
2. **The harness gain is utterance-aggregated gating/calibration, not
   item-level discrimination.** The 3-seed gate2 evidence is flat
   (disc Δ +0.0001; probe ed-2 Δ +0.0023 — both registered criteria
   unmet), and the harness cells are single checkpoint/seed (same-seed
   protocol noise ±0.004 vs Δ +0.0226 — ~5× noise but formally
   unreplicated; notes §6.5). 3-seed harness replication at L (4h17m per
   cell) is recommended before productizing the HOLDS claim.
3. **Calibration risk on the residual score s (landed, marginal).** The
   disc head's presence decision is voice-invariant (EN disc AUC
   train-voices 0.7453 vs cross-TTS 0.7445, Δ −0.0008; ZH 0.7535 vs
   0.7947) even though the representation encodes voice/backend heavily
   — but mean s varies by voice (EN −0.112…+0.005; ZH −0.074…+0.045)
   and **31.8% (EN) / 34.9% (ZH) of gate s are exactly 0** (a
   `z_clip=3.0` saturation artifact in residual_normalize, not a true
   score mass). Per-voice label-free mean-centering (E1) passes all
   registered criteria on both languages (sep_all +0.0023/+0.0018, ECE
   −0.0002/−0.0036; `wsb_voicecal.json`) but sep_cross_tts is
   structurally invariant and within-voice separation varies 4–30× by
   voice (distribution *shape*, not location) — valid-but-marginal,
   not a gate lever while the disc head carries the gate
   voice-invariantly (follow-up notes §3). Nuisance suppression
   happens at the HEAD, not in z — and the follow-up wave confirmed
   that no post-hoc/adversarial lever removes the nuisance code
   (§6 below).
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
5. **All Phase-0/2 items landed (a083638).** Remaining (parent decisions,
   not experiments): 3-seed harness replication at L (recommended;
   4h17m per cell) and optional harness-level logits wiring so the
   conformal backing (§6) can be de-saturated retroactively (stored
   float32 prob artifacts are censored).

## 5. One-paragraph summary (paper-ready)

Scaling the verifier encoder 21× in total parameters (24× active;
3.62M→87.29M) at fixed data and updates leaves item-level
discrimination **flat**: disc present-vs-rest Δ(L−S) = +0.0001
(criterion ≥ +0.01), EN replication +0.0005, linear-probe ed-2 Δ +0.0023
(criterion ≥ +0.03), with calibration (ECE iso 0.0422 < 0.05) and no
ModeA regression. The registered verdict nevertheless flips to **HOLDS**
via the harness OR-branch: the utterance-aggregated jepa_utt_n100 gate
jumps +0.0226 at L (0.9935 vs 0.9709; FPR@95T 0.0350; strict 1% FPR
feasible at L) — a gating/calibration gain, not an item-level one, and
single-seed (3-seed replication recommended). The representation
analysis explains why scale is not the lever: the encoder captures
content strongly (word-identity macro-OvR 0.82–0.85 EN; phoneme
0.71–0.75; background-word context 0.67–0.73) AND keeps acoustic
nuisance strongly (TTS backend up to 0.91; speaker 5-class 0.78–0.86;
SNR proxy ρ 0.87–0.95) — captured ≈ leaked — while across the ladder
content capture stays flat and nuisance leakage GROWS
(speaker-holdout 0.65–0.73 → 0.79–0.81; cross-TTS score separation
0.066→0.196 ZH). The disc head is a z_W-only acoustic presence
detector (occlusion collapses it to chance; e_h interaction blocks
carry ~0 saliency), anchor capacity is inert for gate metrics, and
the ModeB ed-1 acoustic-identity boundary is information-theoretic —
reproduced at representation level, with a memorization signature
(test below chance, train 1.0) at M/L, and confirmed training-side
(hard near-miss negatives leave disc p-vs-nearmiss at chance).
The lever is representation engineering and linguistic-context
disambiguation — not scale.

## 6. Follow-up waves: nuisance removal fails; conformal backing; injection versatility (Agent C + D)

**Nuisance removal fails — the nuisance code is diffuse (Agent C,
`wsb_followup/` artifacts; follow-up notes §3–§7).** Nuisance-subspace
projection keeps content (max drop 0.0133 ≤ 0.02 bar) but moves nuisance
by at most 0.019 (speaker) / 0.029 (rank sweep) vs the ≥ 0.15 bar —
no low-rank subspace to remove. GRL is directionally real at ZH
(holdout −0.100, backend −0.131 vs production batteries) but short of
the bar, and ≈ no effect at EN. Contrast stage-1 pair-pulling is too
weak (cos_same +0.025 EN / −0.024 ZH vs a 0.8 target) and stage-2 disc
returns to baseline (presence Δ −0.0007/+0.0019). Cross-cutting
diagnosis: nuisance code is high-dimensional/diffuse — no post-hoc or
adversarial lever tested here removes it; the head is already
voice-invariant, so adopting nothing loses nothing. Hard near-miss
negatives through the head leave disc p-vs-nearmiss at chance
(0.4928 EN / 0.5021 ZH vs baselines 0.4967 / 0.5288) — the ModeB
boundary confirmed training-side.

**Conformal backing (Agent D, C3.4).** The tie-mass overshoot is
replicated exactly from cached calibration blobs (+0.0125 v2zh /
+0.025 wsdS1 at jepa_utt_n100). In prob space, saturation (sigmoid
float32 tie mass 22–25%) makes the rank rule overshoot catastrophically
(eval FPR 0.208–0.243 at target 0.01) while conformal/LTT abstain;
in atomless logit space conformal restores exact control (crossfit5
FPR 0.0083 ≤ 0.01, both languages) and LTT is more conservative
(0.0042). The guarantee is conditional on exchangeability: cross-TTS
stress shows 5× drift on EN p1 (0.0294 voice-shifted vs 0.0058
same-voice). Citations corrected (LTT arXiv:2110.01052; CRC
arXiv:2208.02814). Stored prob artifacts are censored — de-saturation
needs harness-level logits wiring (deferred).

**Injection versatility (Agent D).** zh CTC is unblocked
(wav2vec2-large-xlsr-53-chinese, char-level CJK 3,439/3,503):
ctc_score 0.4475 / dvpa_conf 0.43 at N=100, anti-FA 0.0 — ≈
always_boost's 0.47 at half the anti-FA (spotter strength, not
language, drives the ceiling). AED-L injection is verified via a
tgt_word_prj forward hook with no third-party edits: jepa_word_gated
0.315/FA 0.0 vs always_boost 0.3725/0.0033 vs no_gate 0.265/0.0
(N=100, zh). LM β=4 is selected interior (EN and zh, anti-inclusive
criterion) and magnitude-match resolves the 2× artifact (N=0 recall
0.3375 = always_boost exactly); the zh LM prior down-weights rare
hotwords (~zero over no_gate at N=100). Prefix-trie boosting is a
measured null (β=12: 0.42/0.1033 vs unconstrained 0.405/0.0867 —
high-β FA is ENTRY-driven, not continuation-gating-fixable), and the
CTC faithful gate is not justified for promotion (recall halved,
decode-FA already 0). Registry hygiene: X-LANCE demoted Tier-1→Tier-3,
Le-2021 note fixed, DVPA attribution re-verified.