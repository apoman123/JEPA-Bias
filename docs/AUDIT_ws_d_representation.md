# AUDIT — WS-D Representation Wave (Agent B, D3.1–D3.3 + ModeB diagnostics)

**Date**: 2026-12-28. **Mode**: read-only. No source edits, no commit/push, no
writes to the server repo, no GPU use (all recomputation from saved JSON/npz
metadata on CPU). Only file written: this document.

**Pinned HEADs**: local mirror `/home/apoman123/JEPA-Bias` =
`0978972d1734e6f57c5254b8b1444dafec638703`; server
`apoman@192.168.39.171:~/JEPA-Bias` = `a083638b0f0ce5e19d6f15d7e038f7c6ac8e5b95`
(HEADs differ by later unrelated commits). All 8 audited files are
**byte-identical** on both (md5-verified: `d3_extract.py`,
`d3_probe_battery.py`, `d3_attribution.py`, `d3_anchor_ablation.py`,
`d3_anchor_analysis.py`, `diagnose_modeb.py`, `diagnose_modeb_edsweep.py`,
`docs/WSB_REPRESENTATION_NOTES.md`). Artifact dir on server: 50 files,
`outputs/experiments/d3_representation/` (gitignored). Recomputation below is
from the 21 `d3_probe_battery_*.json`, 2 `d3_attribution_*.json`,
`d3_anchor_analysis.json`, 3 `d3_anchor_*/d3_anchor_metrics.json`,
`diagnose_modeb/diagnose_modeb_results.json` + `*_edsweep.json`, and the
`*_meta.json` files — values quoted are re-read from those artifacts, not
taken from the notes.

**Severity**: BLOCKER = headline conclusion invalid; MAJOR = number wrong /
protocol violated but conclusion survives; MINOR = cosmetic/doc mismatch.
**No BLOCKERs found.** The captured-vs-leaked taxonomy, z_W attribution, and
the ED-1 boundary all survive; several numbers/wordings are overstated and
two protocol labels ("voice-generalization delta", "disc-head layer") are
wrong as written.

---

## 1. Claims table

| # | Claim | Source | Artifact | Recomputed | Verdict | Sev. |
|---|---|---|---|---|---|---|
| 1a | Word identity macro-OvR 0.82–0.85, EN 84 cls | notes §0.1, §2.1 | `d3_probe_battery_en_p1 / en_116h / anchor_*` | en_p1 0.821, en_116h 0.853, anchor k16/k128/none 0.807–0.821; ZH 0.599–0.613 (297 cls, acc ≈ chance) | **Verified (EN only)**; ZH is a different, much weaker regime | — |
| 1b | Phoneme identity 0.71–0.75 | §0.1, §2.1 | en_p1/zh_p1/scale L | EN 0.707 (34 sym), ZH 0.747 (12 sym), L 0.728–0.747 | **Verified numerically**; ZH "phoneme" = 12 syllable symbols (count≥30 filter), EN 34 | MINOR |
| 1c | Background-word context 0.67–0.73 | §0.1, §2.1 | en_p1/zh_p1/L | ctx_L4 0.675 / 0.725 / 0.718–0.732; win_L4 only 0.59–0.64 | **Verified** (ctx/utt pools only) | — |
| 1d | Presence 0.73–0.77 | §0.1, §2.1 | all batteries | win_L4 0.713–0.770 (max en_116h); win_embed 0.717–0.743 | **Verified** | — |
| 2a | TTS backend ≤0.91 (ZH) | §0.1, §2.1 | zh_p1, scale, hardnm | win_L4 0.915 (zh_p1), 0.908–0.921 scale; utt 0.84–0.89 | **Verified** (win_L4) | — |
| 2b | Speaker 5-class 0.78–0.86 macro-OvR | §0.1, §2.1 | all batteries | win_L4 0.776–0.849; last-layer (L12) 0.858–0.865 | **Verified**; random split, same voices in train/test (identity decode by design) | MINOR |
| 2c | SNR proxy ρ 0.87–0.95 | §0.1, §2.1 | all batteries | utt ρ 0.849–0.955; win_L4 ρ only 0.65–0.88 | **Verified (utt)**; target is a mel-derived noise-floor proxy, not insertion SNR — see F9 | MAJOR (wording) |
| 2d | Segment identity 0.95+ | §0.1, §2.1 | full batteries | macro-OvR 0.954–0.980, acc 0.60–0.74, top-40 segs only | **Verified**; top-40 subset + same-seg train/test duplicates (≤8×) inflate vs unseen-seg | MINOR |
| 3a | Mid-layer > final at M/L (0.72–0.73 vs 0.69–0.73) | §0.6, §5.3 | scale M/L batteries | L: best L3 0.722–0.732 vs L12 0.693–0.702; M: best 0.721–0.731 vs L6 0.709–0.726 | **Verified** | — |
| 3b | Presence from patch-embed; flat at S | §2.2 | en_p1/zh_p1/S | embed 0.730–0.743 vs L4 0.725–0.739 (S), Δ ≤0.01 | **Verified** | — |
| 3c | `win_L4` ≡ disc-head z_W source; `utt_L4/ctx_L4` = final layer | §1.2 | `d3_extract.py` | False for M/L (L4 ≠ final L6/L12) and even at S (see F1) | **False as written** | MAJOR |
| 4a | z_W occlusion → chance (EN 0.745→0.500, ZH 0.761→0.500) | §0.3, §3.2 | `d3_attribution_*.json` | zeros & mean: 0.5000 both langs, both occlusion modes | **Verified** | — |
| 4b | e_h interaction mass 0.03–0.12 vs z_W 0.82–0.88 | §0.3 | attribution JSON | per-block e_h 0.032–0.086; **combined e_h = 0.121 EN, 0.179 ZH**; z_W 0.879/0.821 | **Per-block verified; "combined ≤0.12" wrong for ZH** | MAJOR |
| 4c | Logit reconstruction ≤6e-6 | §1.2, §3 | attribution JSON | EN 6e-6, ZH 4e-6 | **Verified** | — |
| 4d | e_h blocks inert (≤0.001 AUC move) ⇒ head is z_W-only | §3.4 | attribution JSON | Single-block occlusions ≤0.001 ✓; **joint e_h occlusion never tested** | **Partially verified** — necessity of z_W proven, joint e_h sufficiency untested | MAJOR |
| 5a | Anchor inert: disc 0.744±0.001 across k16/k128/none | §0.5, §4.2 | `d3_anchor_metrics.json` | k16 0.7443, k128 0.7436, none 0.7438, prod k64 0.745 | **Verified numerically**; single seed/variant, no k64 retrain control — ±0.001 is a 3-run range, not an uncertainty | MAJOR (precision overclaim) |
| 5b | 'none' = anchor-loss-off (DiagonalGMM K=0 impossible) | §1.5, §4 | `d3_anchor_ablation.py:84-86,114-123`, `train_verifier.py:523-538` | `use_anchor=False` → no `gmm_fn`, batches lack posteriors → `lam_k=0`, anchor_logits not passed | **Verified**; anchor_head (K=64, config) stays randomly initialized — disclosed | — |
| 6a | ModeB ed-1 below chance at M/L (0.36–0.42, train 1.0) | §0.4, §5.4 | scale M/L batteries | win_L4 ed1: M22 0.361, M23 0.386, L 0.405–0.416, train 1.0 ✓ — **but S seeds also 0.366–0.460, train 1.0** | **Verified for win_L4 only**; M/L-specific framing wrong; this is a probe, not ModeB `s` | MAJOR |
| 6b | ED-strata probes at chance everywhere | §0.4, §2.3 | en_p1/zh_p1/en_116h | ed1/ed2/ed0 test 0.45–0.54, CIs contain 0.5 (ZH ed1 n=160, CI [0.31, 0.59]) | **Verified** (win_L4/utt/ctx only — not "every layer", see F5) | MINOR |
| 6c | ModeB `s` at chance (116h) | `diagnose_modeb.py` D3/D2 | `diagnose_modeb_results.json` | ed1 p-vs-nm 0.498, ed2 0.545, overall p-vs-nm 0.517 | **Verified** | — |
| 6d | ED-sweep: res_gap flat ⇒ predictor ignores e_h (H-ign) | `diagnose_modeb_edsweep.py` | `*_edsweep.json` | res_gap mean flat (−0.03→+0.04) but \|s\| 0.47→1.21 and pred_sim 0.79→0.56 across ED 1→5 | **Overstated**: signed-mean-flat ≠ no ED response; 1.5× threshold arbitrary | MAJOR |
| 7a | Content flat S→M→L | §0.6, §5.1 | scale batteries | presence 0.713–0.739 all levels; word-id 0.599–0.613; phoneme/bg flat (L full only) | **Verified** | — |
| 7b | Leakage grows: speaker-holdout 0.65–0.73 → 0.73–0.79 → 0.79–0.81 | §0.6, §5.2 | scale batteries | utt holdout-binary: S 0.649–0.733, M 0.733–0.790, L 0.792–0.809 ✓ | **Verified numerically**; "holdout" is a label on a random split (holdout voice is in probe train half) — decodability, not generalization | MAJOR (wording) |
| 8a | Presence holdout-voice degradation −0.03…−0.06 | §2.4 | batteries `voice_gen_delta` | en_p1 win_L4 −0.040, zh_p1 −0.029, en_116h −0.061 (matches) | **Numbers verified, protocol mislabeled**: slices are two separately-fitted probes, not train-on-train-voices → test-on-holdout (F4) | MAJOR |
| 8b | Disc voice-invariant EN Δ≈0.001 | §0.3, §2.4 | en_p1 gate_score | train-voices 0.7453 vs cross-TTS 0.7445 ✓ (fixed head, honest); ZH Δ+0.041 | **Verified (EN)**; ZH is +0.041 (disclosed in notes) | — |
| 8c | `s` voice-dependent offsets ±0.06–0.11 | §2.4 | gate_score `mean_s_by_voice` | en_p1 range −0.112…+0.005; zh_p1 −0.074…+0.045 | **Verified** | — |

---

## 2. Code findings

### F1 — `win_L4` / `utt_L4` / `ctx_L4` are hardcoded names, not "final layer" [MAJOR]
`experiments/d3_extract.py:166-175` stores `win_L{k}` for every layer but
`utt_L4`/`ctx_L4` are computed from `final = layer_outs[-1]` regardless of
depth (M: 6 layers, L: 12). `d3_probe_battery.py:430,527,553,587,596,599-613`
hardcodes `"win_L4"` / `"utt_L4"` / `"ctx_L4"` for gate-ED, phoneme, bg-word,
word-id, speaker, holdout, backend, SNR probes. Consequences:
(a) notes §1.2 "`win_L4` ≡ the z_W source" is false for M/L (disc head reads
the *final* layer, `train_verifier.py:390`); §5 row "presence win_L4
(disc-head layer)" mislabels layer 4 of 6/12;
(b) all M/L gate-ED/phoneme/word-id numbers are layer-4 readouts, not final-layer
readouts — the §5 layer-map conclusion (mid > final) is still supported by
the per-layer presence sweep, but ED/word/phoneme scaling claims are
layer-4-specific.
**Remedy**: parameterize final-layer key from `n_layers`; report both
`win_L{n_layers}` and `win_L4` for M/L.

### F2 — Window pools and disc `z_W` use different spans; `z_W` is batch-dependent [MAJOR]
`d3_extract.py:168-169` pools over the full collate span `s:e`; but
`VerifierModel.score` (`train_verifier.py:289-299,390`) truncates every
window to `win_len = min(all spans in batch)` and `d3_extract.py:177` takes
`out["target"][j].mean` — so `disc_zw` (and saved `disc_logit`) depends on
batchmates. Attribution remains internally valid (rebuild from the same
cached blocks, err ≤6e-6), but extraction is not a per-item deterministic
function of the checkpoint, and `win_L4 ≠ disc_zw` even at S. Notes §1.2
implies otherwise.
**Remedy**: extract `z_W` with a fixed per-item window (or record `win_len`
per item); state the distinction in the notes.

### F3 — `voice_gen_delta` is not a voice-generalization test [MAJOR]
`d3_probe_battery.py:408-415`: `slice_train_voices` and `slice_cross_tts` are
independent `probe_binary` fits on disjoint subsets; `voice_gen_delta` is
their test-AUC difference. No probe is ever trained on train voices and
tested on the holdout voice. The honest generalization evidence is only the
fixed-head `disc_auc_train_voices` vs `disc_auc_cross_tts`
(`d3_probe_battery.py:652-655`). Notes §2.4 "Presence generalizes across
unseen voices" overclaims; also the holdout set is a **single voice**
(327/1800 items), not "voices".
**Remedy**: add a true transfer probe (fit on `~cross`, test on `cross`,
and vice versa) before using "generalization" language.

### F4 — "Speaker-holdout" probe is a random-split label probe [MAJOR]
`d3_probe_battery.py:599-601` fits `probe_binary` on all items with label
`cross_tts`; the holdout voice appears in the train half. The scaling trend
in §5.2 is real *decodability* growth, but it is not a holdout
generalization measurement. Same caveat applies to speaker 5-class (by
design: closed-set identity decode).
**Remedy**: rename to "holdout-voice label decodability" or add leave-one-voice-out probes.

### F5 — Near-miss probes are not "at every layer" [MINOR]
`d3_probe_battery.py:430` probes gate-ED strata on `win_L4`, `utt_L4`,
`ctx_L4` only (plus final via utt/ctx). Notes §2.2 "absent at EVERY layer"
and §0.4 overstate the sweep; only presence and speaker were swept per layer.
**Remedy**: soften wording or sweep ED strata over `win_*`.

### F6 — Attribution: joint e_h occlusion untested; ZH combined mass misquoted [MAJOR]
`d3_attribution.py:149-168` occludes one block at a time. `diff` is a
deterministic function of `e_h_pos`/`e_h_nm`, so single-block occlusion
leaves redundant copies of the interaction in the input; "e_h blocks carry
~0" is proven only block-wise. The TL;DR §0.3 "e_h blocks 0.03–0.12
combined" is wrong for ZH (0.059+0.086+0.034 = 0.179). z_W necessity
(→0.500 under both zero and mean occlusion) is solid.
**Remedy**: add joint occlusion of all three e_h blocks; fix the TL;DR to
per-block ranges or combined 0.12 (EN) / 0.18 (ZH).

### F7 — Anchor ladder: single seed, no k64 retrain control [MAJOR]
`d3_anchor_ablation.py` runs one seed (20261221) per variant; the k64
baseline is the pre-existing production checkpoint from a different
session. "0.744±0.001" is the spread of 3 single runs, not a confidence
interval; the notes themselves admit probe jitter ±0.01 (§1.3) and gate
jitter ±0.001 (§4.2). The inertness *conclusion* (no effect ≥~0.01) survives;
the ±0.001 precision does not. `n_params` also differ (anchor_head width:
5.47M k16 vs 5.49M k128), and `anchor_none` still builds a K=64 anchor head
in the model (untrained — disclosed, §4.1).
**Remedy**: ≥3 seeds per variant including a same-session k64 control
before claiming sub-0.01 inertness.

### F8 — ED-sweep verdict conflates signed-mean flatness with no response [MAJOR]
`diagnose_modeb_edsweep.py:216-222` declares FLAT/H-ign when
`|res_gap_mean(ed5)| < 1.5×|res_gap_mean(ed1)|`. Recomputed: res_gap mean
−0.0315→+0.0378 (flat) but res_gap std 0.20→0.27, `|s|` mean
0.4675→1.2073, pred_sim 0.786→0.561. The predictor clearly responds to ED
in magnitude; only the *signed mean gap* is flat. H-ign is not established
by this test. Also `diagnose_modeb_edsweep.py:129` hardcodes `EXP_CONFIG`
(S only) — the sweep cannot run on M/L checkpoints (unlike
`diagnose_modeb.py:160-169`, which reads `history.json`).
**Remedy**: report |s| / AUC-vs-ED, drop the binary verdict, read config from `history.json`.

### F9 — SNR probe measures a mel statistic, not insertion SNR [MAJOR, wording]
`d3_extract.py:158-160,197` defines `noise_p10` = p10 of per-frame mean
log-mel of the same waveform the encoder consumes. A high ρ (0.87–0.95,
utt) shows the encoder retains low-level mel statistics; it does not
quantify SNR leakage in the gate sense. Notes §6.2 discloses this, but
§0.1/§2.1 headline it as "SNR". `probe_regression`
(`d3_probe_battery.py:210`) also uses the full-data median for the
median-split (threshold leakage only).
**Remedy**: keep as "noise-floor proxy decodability"; use train-half median.

### F10 — Random 50/50 splits share segments, texts, and voices across train/test [MAJOR, unquantified]
All probes use one random split (seed 0, `d3_probe_battery.py:88-104`).
Metadata shows seg_id repeats up to 8×, text up to 9×, and EN words up to
24× per item set; closed-set word/phoneme identity by design shares classes
across halves, but presence/seg/bg-word probes can ride on same-segment
channel cues. Permutation nulls (correctly paired splits,
`d3_probe_battery.py:142-148`) control for chance, not for this grouping.
No grouped (seg/word/voice) split was run. Presence 0.73–0.75 is unlikely
to collapse under grouping (present from patch-embed, perm ≈0.50), but the
inflation magnitude is unknown.
**Remedy**: add seg-grouped split for presence/seg/bg-word as a sensitivity check.

### F11 — Minor issues
- `probe_multiclass` permutation (`d3_probe_battery.py:255-274`) reuses
  standardization from the original split, not the permuted split; perm
  stats are accuracy-only. Minor.
- `probe_multilabel` uses only 5 permutations/label (`:310`) and the same
  split for all labels. Minor.
- ZH phoneme set is 12 syllable symbols (`count≥30`), EN 34 phonemes —
  cross-language phoneme numbers are not like-for-like (§1.3 is honest).
- `ctx_presence_leak` docstring (`d3_probe_battery.py:20`) says "~0.5";
  actual 0.69–0.74 — notes §2.2/§6.5 correctly report the failed control.
- `probe_binary` torch init is unseeded (jitter ±0.01, admitted §1.3/§6.6).
- §5 table omits M s21 ed0/ed1 values that exist in
  `d3_probe_battery_scale_m_zh_random_m21.json` (ed1 0.404, ed0 0.493);
  S s21 ed1 0.460 omitted from the "M/L only" framing — see claim 6a.
- `d3_anchor_analysis.py:34-45` CKPTS omits L-scale runs and the
  (never-run) k64 retrain; `a15_ladder.k64` entry is a placeholder.

---

## 3. Headline verdicts

1. **Captured/leaked taxonomy: VALID.** Content (word 0.82–0.85 EN,
   phoneme 0.71–0.75, bg-word 0.67–0.73, presence 0.73–0.77) and nuisance
   (speaker 0.78–0.86, backend ≤0.91, seg 0.95–0.98, noise-proxy ρ
   0.87–0.95) recompute from artifacts. Caveats: SNR is a proxy (F9),
   "holdout" is a label (F4), segment numbers are top-40/random-split.
2. **Attribution: VALID in its core claim, overstated at the margin.**
   Rebuild err ≤6e-6, z_W occlusion → 0.500 in both languages/modes.
   Joint e_h occlusion untested and ZH combined e_h saliency mass is 0.18,
   not ≤0.12 (F6). "z_W-only head" should read "z_W-necessary; e_h
   individually inert".
3. **Scaling×taxonomy: VALID directionally.** Content flat, nuisance
   decodability grows S→M→L across 3 seeds/level; presence decays with
   depth at M/L (mid 0.72–0.73 > L12 0.69–0.70). The growth is decodability
   under random splits (F4), not transfer. M/L ED numbers are layer-4
   readouts (F1).
4. **ModeB boundary: VALID at S; M/L version is a probe result, not a
   ModeB result.** `diagnose_modeb.py` (116h): `s` AUC ed1 0.498 / ed2
   0.545, encoder probe ed1 0.539 / ed2 0.578 — boundary reproduced.
   "Below chance at M/L, train 1.0" is a win_L4 probe artifact that also
   occurs at S (F11), with ZH ed1 n=160. The ED-sweep H-ign verdict is
   flawed (F8). The safe statement: no generalizable ED-1/2 detail is
   decoded at any tested scale/layer-4; ModeB `s` itself is at chance.

---

## 4. Fix list (priority order)

1. **F3/F4**: true voice-transfer probes (train `~cross` → test `cross`)
   for presence; rename or replace `speaker_holdout_binary` with
   leave-one-voice-out. Re-issue §2.4/§5.2 wording.
2. **F1/F2**: final-layer parameterization; fix `win_L4`/`utt_L4` naming
   and the "disc-head layer" / "`win_L4` ≡ z_W" claims; record per-item
   `win_len` or use fixed windows for `disc_zw`.
3. **F6**: joint e_h-block occlusion; correct ZH combined saliency mass.
4. **F8**: drop the H-ign binary verdict; report |s|/AUC vs ED; read
   checkpoint config from `history.json` in the ED sweep.
5. **F7**: replicate anchor ladder (≥3 seeds + same-session k64 control)
   before any sub-0.01 inertness claim.
6. **F10**: seg-grouped split sensitivity for presence / seg / bg-word.
7. **F5/F9/F11**: soften "every layer", "SNR", "M/L-only ed-1" wordings;
   train-half median in `probe_regression`; seed torch probe init; fill
   §5 table gaps.

*Audit method note*: probe code was not re-run (400-epoch × 20-permutation
batteries are GPU/CPU-expensive and unseeded torch init makes bit-exact
reproduction impossible); all numbers above are recomputed directly from
the saved JSON artifacts by re-reading/aggregating them, plus source-level
tracing of extraction, scoring, GMM, and training-loss paths. Where a
claim could not be recomputed without a model re-run (e.g. grouped-split
inflation), that is stated as unquantified rather than assumed.
