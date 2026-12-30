# Qwen3-ASR AuT Encoder Fine-Tuning Plan

**Objective:** Fine-tune the Qwen3-ASR-1.7B AuT encoder (300M params, 1024 hidden,
12.5Hz) for candidate-word selection, without forgetting ASR capability.
Teacher: `Qwen/Qwen3-ASR-1.7B` (already downloaded, AuT encoder via
`transformers.models.qwen3_asr.Qwen3ASREncoder`).

**Decision inputs (measured, all-windows protocol, held-out seed 20261223):**
- Whisper EN: best top-1 0.1600, best AUC 0.7816
- Qwen3-ASR EN (frozen): best top-1 0.3225, best AUC 0.7373
- Qwen3-ASR ZH (frozen): best top-1 0.2550, best AUC 0.7354
- Granite EN (frozen): best top-1 0.1675, best AUC 0.7793
- XLSR ZH (frozen): in progress (expected top-1 <= 0.11, AUC <= 0.76)
- Gate for selection: top-1 >= 0.65 OR in-list AUC >= 0.80.
- **No frozen teacher passes the gate.** Fine-tuning is required.

**Scope decisions (user-approved):**
- Full (direct) fine-tuning of the AuT encoder only. NO LoRA / adapters.
- Freeze the Qwen3-1.7B LLM and multi-modal projector throughout.
- Task-specialized objectives: listwise candidate ranking + near-miss
  hard-negative contrastive + window-level alignment.
- Anti-forgetting: ASR retention loss on a replay buffer + frozen-teacher
  feature distillation regularizer. Forgetting is measured, not assumed.
- Languages: EN first (primary), ZH second (same encoder, separate run).

**Server / environment (fixed):**
- `ssh -o BatchMode=yes apoman@192.168.39.171`, repo `~/JEPA-Bias`
- Python: absolute path `~/JEPA-Bias/.venv-gpu/bin/python` (NEVER pip-install
  into the shared `.venv-gpu`).
- GPU1 only for training (96GB). GPU0 is the basalt LLM serve — never touch.
- Heredoc-to-python is blocked: probe scripts are written as files.
- Subagents commit locally, NO push; parent verifies then pushes.

---

## Phase 0 — Baseline freeze and measurement harness

- [ ] 0.1 Record frozen-teacher baselines in `docs/QWEN3ASR_FINETUNE_BASELINE.md`:
      selection (top-1/top-3/in-list AUC, all 8 configs) and ASR retention
      (LibriSpeech clean/other WER, WenetSpeech net/meeting CER) for the
      frozen Qwen3-ASR-1.7B, EN and ZH.
- [ ] 0.2 Verify extraction protocol: stride 0.5, topk 48, all windows,
      head max-pool at train time; mu/sd on valid windows only (starts >= 0);
      raw feature clip [-30, 30] then normalized clamp [-6, 6].
- [ ] 0.3 Confirm held-out protocol: seed 20261223 pos (400 items) never
      trained on; train = seeds 20261221/22 pos (400 each) + anti (100 each).
- [ ] 0.4 Confirm expanded data inventory: EN +30,000 pos / +20,000 anti,
      ZH +20,000 pos / +10,000 anti (TTS-inserted, multi-voice). Record
      voice coverage per hotword (fraction with >= 2 distinct voices).

**Acceptance:** baseline table committed; no training until 0.1-0.4 done.

## Phase 1 — Smoke test (EN, small subset)

- [ ] 1.1 Implement `experiments/finetune_aut_encoder.py`:
      - Load full Qwen3-ASR-1.7B; detach `model.audio_tower` (AuT encoder);
        freeze LLM + projector; train ONLY the encoder.
      - Forward: input_features + input_features_mask (pad to multiple of
        `n_window * 2`); return last-hidden-state + last-4 layer hooks.
      - Window mapping: mel frame (10ms) -> AuT frame (80ms) = mel / 8.
- [ ] 1.2 Losses (all on the fine-tuned encoder's window features):
      - L_rank: listwise cross-entropy over the 100-candidate bias list
        (target = true hotword index), head = small MLP on window-pooled
        encoder features.
      - L_nm: near-miss hard-negative margin loss on a word head
        (cos(true e_h) - cos(near-miss e_h) >= 0.2), same window.
      - L_win: window-level CE — aligned window score > other windows of
        the same candidate > distractor windows.
      - L_retain: ASR retention on replay buffer (CTC or AED loss on
        LibriSpeech train-clean subset, ~10k utterances).
      - L_distill: feature matching (MSE) to the FROZEN original encoder
        on unlabeled replay audio (anti-forgetting anchor).
- [ ] 1.3 Optimizer: AdamW, layer-wise LR decay (bottom layers 1e-6,
      top 4 layers 1e-5), warmup 200 steps, cosine decay, grad clip 1.0,
      bf16 autocast, batch 8 utterances (x 100 candidates windows).
- [ ] 1.4 Smoke test on 200 train items, 2 epochs: verify no NaN,
      held_loss decreases, WER retention drift < 0.5% absolute on a
      200-utterance LibriSpeech clean probe.
- [ ] 1.5 If smoke test fails (loss explodes / WER drift > 1%): debug
      before scaling. Do NOT scale a broken recipe.

**Acceptance:** smoke test passes 1.4; loss curves logged to
`logs/ft_aut_smoke.log`.

## Phase 2 — EN full fine-tune

- [ ] 2.1 Train on expanded EN pool (30,000 pos + 20,000 anti), 3 seeds
      (20261221/22/23 split: train on 21/22, held-out 23).
- [ ] 2.2 Loss weights (initial): L_rank 1.0, L_nm 1.0, L_win 0.5,
      L_retain 0.3, L_distill 0.3. Ablate L_retain / L_distill weight in
      {0, 0.3} only after the full run.
- [ ] 2.3 Early stopping on held-out seed 20261223 top-1 (patience 3
      epochs, max 12 epochs). Save best checkpoint by held-out top-1
      (tie-break: in-list AUC).
- [ ] 2.4 Evaluate: selection (top-1/top-3/AUC, all windows) AND
      retention (LibriSpeech clean/other WER vs frozen baseline,
      WenetSpeech net/meeting CER).
- [ ] 2.5 Gate: top-1 >= 0.65 OR AUC >= 0.80 AND retention drift
      <= 0.3% WER absolute. If top-1 passes but retention fails, reduce
      LR / increase L_distill and re-run once.

**Acceptance:** `outputs/experiments/qwen3asr_ft_en/results.json` +
`docs/QWEN3ASR_FINETUNE_EN_NOTES.md` with selection + retention tables.

## Phase 3 — ZH full fine-tune

- [ ] 3.1 Same recipe on expanded ZH pool (20,000 pos + 10,000 anti),
      Qwen3-ASR-1.7B AuT encoder (multilingual, no separate model).
- [ ] 3.2 Evaluate: selection (top-1/top-3/AUC) + retention
      (AISHELL-2 CER, WenetSpeech net/meeting CER vs frozen).
- [ ] 3.3 Gate: same as Phase 2 (top-1 >= 0.65 OR AUC >= 0.80,
      retention drift <= 0.3% CER absolute).

**Acceptance:** `outputs/experiments/qwen3asr_ft_zh/results.json` +
`docs/QWEN3ASR_FINETUNE_ZH_NOTES.md`.

## Phase 4 — Downstream: student distillation (only if gate passes)

- [ ] 4.1 Re-extract dual-predictor features with the FINE-TUNED AuT
      encoder as audio teacher (P_audio target = fine-tuned window
      embeddings; P_text target = Qwen3-Embedding-8B transcript).
- [ ] 4.2 Train FULL dual-predictor (frozen JEPA encoder) first; ablations
      only if FULL passes the selection gate.
- [ ] 4.3 Decode top-1/top-3 injection (alpha {2.25, 3.0, 4.0}, 3 seeds,
      original utt gate) and report recall/F1/precision/FA/WER vs
      alpha=2.25 (0.2058 / 0.1397) and DVPA sweep criteria.

**Acceptance:** dual-predictor results + decode verdict; update final
report only after Phase 4 completes.

## Risks and mitigations

- **Catastrophic forgetting:** L_retain + L_distill + layer-wise LR +
  retention gate (Phase 2.5 / 3.3). Rollback: keep frozen checkpoint,
  discard fine-tuned encoder, fall back to frozen-teacher distillation.
- **TTS shortcut learning:** multi-voice training data + voice-invariance
  check (same hotword across piper voices should score similarly).
- **Window-pooling dilution:** L_win + attention-weighted pooling
  (head max-pool over windows is the current protocol; if top-1 stays
  < 0.4, switch to learned attention pooling before more epochs).
- **Data leakage:** held-out seed 20261223 never in training; hash-verify
  waveform overlap between expanded data and held-out items.
- **Cost:** EN full run ~6-10h GPU1 (30k items, batch 8). ZH ~4-6h.
  Smoke test first (Phase 1) to catch recipe bugs cheaply.
