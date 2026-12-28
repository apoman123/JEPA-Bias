# FIX Wave 2 — probe/battery re-runs (post Wave-1 fixes)

Re-runs on the Wave-1 fixed code (rsynced to server, md5-verified).
Server artifacts are under `outputs/` (gitignored): `d3_extract_fix2_*`,
`d3_probe_battery_fix2_*`, `d3_attribution_fix2_*`, `wsb_followup_fix2/`,
`fix2_anchor*/`, `ws2/lm_beta_en/select_replication.json`; logs
`logs/fix2_*.log`. One Wave-1 defect found and fixed in this wave:
`d3_probe_battery.py` crashed on the new `win_len` extract key
(`_layer_order` parsed it as a layer index) — fixed to accept only
`win_embed` / `win_L<digits>` (committed with this doc).

Wave-2 jobs were parallelized per user steering (S/M/L batteries
concurrent, thread-capped; anchor variants concurrent; projection/
voicecal/beta independent). Peak GPU1: 77% util with 3 concurrent
anchor runs (~38 GB); load averaged ~30–45 with one SIGSTOP pause of
the projection job to relieve a load-86 spike. Wall-clock for the
full wave ≈ 1.5 h vs ≈ 3 h sequential estimate.

## 1. Final-layer batteries (S/M/L, zh_random s20261221)

Re-extracted with fixed `d3_extract.py` (utt_L{n}/ctx_L{n}) and
re-ran `d3_probe_battery.py --grouped`. Presence (present vs rest,
test AUC):

| size | final win | final-layer presence | win_L4 presence (pre-fix, same checkpoint) | Δ final − L4 |
|---|---|---|---|---|
| S | win_L4 (= final) | 0.7320 | 0.7293 | +0.003 |
| M | win_L6 | 0.7261 | 0.7308 | −0.005 |
| L | win_L12 | 0.6926 | 0.7321 | −0.040 |

Final-layer utt/ctx presence: S utt_L4 0.7120 / ctx_L4 0.7146;
M utt_L6 0.7264 / ctx_L6 0.7296; L utt_L12 0.7232 / ctx_L12 0.7164.
Layer-wise, presence peaks at mid layers (L3–L5 ≈ 0.731–0.732 at L)
and *declines* at the final layer — the old "win_L4" headline was a
mid-layer number, not the final layer. Permutation means ≈ 0.49–0.50
throughout.

Gate ED strata (present vs nearmiss, final layer):
S win_L4 ed0 0.513 / ed1 0.458; M win_L6 ed0 0.489 / ed1 0.406;
L win_L12 ed0 0.481 / ed1 0.477 (pre-fix L4 ed1: S 0.460, M 0.404,
L 0.416). All at chance (perm ≈ 0.50–0.52) — ED-strata verdict
unchanged; the L ed1 value moves toward chance at the final layer.
No ed2/ed3plus strata exist in this ZH gate set (n < 40).

Final-layer phoneme/syllable identity mean AUC: S 0.7372, M 0.7314,
L 0.7035 (pre-fix L4: 0.7279 at L). Background-word identity:
utt final 0.734–0.734, ctx final 0.721–0.726, win final 0.642–0.656.
Word identity (final win): acc 0.003–0.010, macro-OvR 0.595–0.609.
Speaker 5-class acc (final win): 0.577 / 0.591 / 0.590 (chance 0.20);
backend (final win): 0.911 / 0.911 / 0.898.

**Verdict:** final-layer presence is S/M-equivalent to L4 but
−0.040 at L; mid-layers carry the presence signal. ED-strata and
phoneme verdicts unchanged.

## 2. True voice-transfer probes

Fit on one voice partition, test on the other (final-layer win pool):

| size | train→cross_tts | cross_tts→train | slice delta (separately fitted, pre-fix framing) |
|---|---|---|---|
| S (win_L4) | 0.7611 | 0.6980 | −0.023 |
| M (win_L6) | 0.7383 | 0.6876 | −0.014 |
| L (win_L12) | 0.7598 | 0.6395 | −0.001 |

Leave-one-voice-out presence: 0.716–0.761 across all five voices
(S/M/L). Transfer is real but asymmetric: cross→train is weaker
than train→cross (fit on only 327 holdout items). The old
−0.03…−0.06 "holdout delta" framing is corrected: those were
separately-fitted slice deltas, not transfer.

## 3. Seg-grouped split sensitivity (F10)

| size | presence random → seg-grouped (final win) | bg-word random → seg-grouped (final ctx) |
|---|---|---|
| S | 0.7320 → 0.7323 | 0.7224 → 0.5586 |
| M | 0.7261 → 0.7209 | 0.7214 → 0.5566 |
| L | 0.6926 → 0.7271 | 0.7256 → 0.5458 |

Presence is **not** inflated by seg-sharing. Background-word
identity **is** inflated by ≈ +0.17–0.18 under random splits —
it was largely segment-memorization. Seg-identity under
seg-grouped splits is 0.49–0.51 (unseen segments, as expected).

## 4. Joint e_h occlusion (F6)

| | baseline p-vs-rest | single e_h (max drop) | joint e_h (zeros) | joint e_h (mean) | z_w (zeros) |
|---|---|---|---|---|---|
| EN p1 | 0.7450 | ≤0.0005 | 0.7454 (−0.0004) | 0.7454 | 0.500 |
| ZH p1 | 0.7613 | ≤0.0003 | 0.7611 (+0.0002) | 0.7611 | 0.500 |

Joint occlusion of all three e_h blocks (e_h_pos + e_h_nm + diff)
moves AUC by ≤0.0004 — no interaction effect. The disc head is
z_w-only in effect; the ZH combined saliency mass (0.179) is
gradient mass, not functional dependence. z_w occlusion → chance
reproduced.

## 5. Anchor replication (F7)

3 seeds × {k16, k64, k128, none}, 4000 steps, same-session k64
control (seeds 20261221–23). Disc AUC present-vs-rest:

| variant | disc AUC mean ± std | range | s AUC mean ± std |
|---|---|---|---|
| k16 | 0.7458 ± 0.0026 | 0.7422–0.7484 | 0.5245 ± 0.0111 |
| k64 (control) | 0.7460 ± 0.0025 | 0.7425–0.7484 | 0.5218 ± 0.0066 |
| k128 | 0.7469 ± 0.0020 | 0.7443–0.7493 | 0.5070 ± 0.0018 |
| none | 0.7442 ± 0.0010 | 0.7428–0.7451 | 0.5306 ± 0.0098 |

No anchor-capacity effect on disc AUC (all within ±0.003 of the
k64 control; the pre-fix "±0.001" was a 3-run range, now replaced
by seed std ≈ 0.002–0.003). Anchor capacity moves only the
Mode-B `s` score (k128 lowest). Disc-vs-nearmiss ≈ 0.50 for all.

## 6. Projection head-arm refit (train-fit directions)

Directions fit on `tr_*` pools instead of gate data. Projected
(P_full) head p-vs-rest AUC, pre → post: EN 0.7454 → 0.7450;
ZH 0.7633 → 0.7631; M 0.7616 → 0.7614; L 0.7581 → 0.7579
(|Δ| ≤ 0.0004; unprojected heads identical by construction).
Train-fit rank drops 7–8 → 4–5. Reprobe criteria unchanged:
content pass everywhere, nuisance drop ≤ 0.018 (pre-fix ≤ 0.017)
— projection still does not remove speaker information.

## 7. Voicecal E1 train-fit

Offsets fit on inserted-train only, evaluated on gate. E1
V-STRICT (mean statistic) sep_all: EN 0.2008 → 0.2017,
ZH 0.1692 → 0.1682 (raw: 0.1985 / 0.1674); verdicts unchanged
(helps: true both languages). E1 V-TRANS flips to helps: false
in both languages under train-fit (pre-fix gate-fit said true) —
the transductive variant's benefit was gate-fit leakage.
ZH cross_tts separation stays 0.0407 (unchanged by construction).

## 8. Beta selection replication (ws-c)

`--stage select --select-seeds 20261221,20261222` (anti-inclusive
subset, n_bias=50, criterion F1 − anti_FA). Both seeds select
**beta = 8.0** (consensus 8.0, not at grid boundary). Margin over
the runner-up (beta=4): seed 20261221 criterion 0.2698 vs 0.2336
(+0.036); seed 20261222 0.2862 vs 0.2500 (+0.036). Beta=8 is
replicated, not a single-seed artifact.

## Boundaries

- Batteries are ZH zh_random s20261221 only (the S/M/L
  checkpoints with matching extracts); EN p1 / ZH p1 batteries
  were re-run only via attribution/projection/voicecal arms.
- Voice-transfer / grouped / ED numbers are probe AUCs on gate
  items, not gate-score metrics.
- Anchor replication is S-size, EN p1 recipe, 4000 steps.
- Beta replication covers `--stage select` only (full-protocol
  N-sweep at beta=4 not re-run).
