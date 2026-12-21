# PreVer-Bias 完整實驗計畫（Experiment Plan）

> **Status**: 🔄 進行中（會隨执行進度更新 checkbox）
> **Last updated**: 2026-12-21
> **算力**: RTX PRO 6000 Blackwell Workstation Edition（97887 MiB），**只用 GPU1**（`CUDA_VISIBLE_DEVICES=1`）；GPU0 被其他程序占用，勿動
> **工作流**: 本地 develop → `git push` → server（551a-t, apoman@192.168.39.233）`git pull` → 跑實驗
> **資料位置**: `/data/apoman/PreVer-Bias/`（symlink 回 `~/PreVer-Bias/{data, experiments/data, models}`，代码路徑不變）
> **圖表**: 一律用 Python matplotlib（base64 embed 進 HTML report）

---

## 0. 目標與研究問題（對應 proposal / 投稿主線 ASRU 2027）

用**學習式 predictive verifier**（S-JEPA 式 soft-grounded encoder + 條件式殘差預測）取代手工 acoustic-evidence gate（CAR），做 precision-gated contextual biasing ASR；殘差校準成機率、在目標 FPR 運算點決策。

| RQ | 問題 | 對應 Gate / 實驗 |
|----|------|------------------|
| **RQ1** | 學習式 verifier 能否在相同視窗上優於 CAR 手工基線（三類 discriminations）？ | Gate 2 |
| **RQ2** | verifier gating 是否改善 E2E Whisper biasing（recall vs false-accept vs WER）？ | Gate 3 / E2E grid |
| **RQ3** | 哪些設計 COMPONENT 重要（objective / Mode A-B / anchor schedule / window 結構）？ | 消融 A1/A2/A3/A7 |
| **RQ4** | 失敗長什麼樣——false-accept mining + 殘差歸因？ | mining / attribution |

**Gate 判據（proposal §12.3）**：
- **Gate 2（verifier vs CAR）GO**：三類 AUC ≥ CAR + 0.03 **或** Mode B 間隔 ≥ 2σ。
- **Gate 3（E2E）GO**：verifier gating 在固定 FPR 下提升 recall（vs CAR gating）。

---

## 1. 目前狀態（已完成，已驗證）

- [x] **資料迁移到 `/data/apoman/PreVer-Bias/`**（data 20G + experiments/data 3.4G + models 2.9G；symlink 回原位置；代码讀取驗證通過）
- [x] **修復 mining/report 的 `predict_proba` bug**（`IsotonicCalibrator` 只有 `predict()`；commit 89ffcd8）——解鎖 RQ4 gate-on-mined + 校準圖
- [x] **修復 `estimate_window_frames` 核心 bug**（`ms_per_phoneme` 未乘 `phoneme_count` → 所有詞固定 ~60-80ms 窗口 → 所有消融近隨機；commit ab7f927）
- [x] **修復 `residual_normalize` z-score 爆炸**（加 `z_clip=3.0`；commit 90e13fb）
- [x] **system test 修正**（max_win 128→512、背景音 2s→8s；210 passed）
- [x] **機制驗證 diag_easy**（高 SNR 簡單案例）：AUC 0.679→0.768、sep→0.984 —— **Mode B 機制健全**，真實資料瓶頸在表徵學習而非設計
- [x] **縮放規模基線結果**：verifier Gate 2 **NO-GO**（AUC 0.5253 vs CAR 0.5861）；消融 30/33 npz；E2E recall≈0（TTS 被自然語音掩蔽）
- [x] **確認預訓練 building blocks 齊全**：`JEPAEncoder` + `MaskedLatentPredictor`（模型已內建 `masked_predictor`）+ `DiagonalGMM.soft_posteriors` + `prediction_loss`/`anchor_kl_loss`

---

## 2. 核心診斷（誠實）

縮放規模下 verifier 接近隨機（AUC 0.52 vs CAR 0.586，Gate 2 NO-GO）的**根本原因是缺少 encoder 預訓練**——proposal 的核心配方（S-JEPA：GMM 軟後驗錨定的 masked latent prediction）。機制本身沒問題（easy-case AUC 0.77 已驗證）。

- proposal 完整規模是 **1k–10k 小時**；我們只有 **116h（rare5k）**——這是 scaled 版。
- **Glas-JEPA**（arXiv 2609.37798）證明 **960h LibriSpeech / 57M 參數 / 單一實驗室算力**即可達 frozen-encoder SUPERB ASR 6.89% WER——把算力門檻壓到單實驗室可承受。
- **S-JEPA**（arXiv 2606.19398，本提案理論支柱）：GMM 軟後驗作 KL 目標，實測軟目標保留聲學模糊性、硬目標會坍縮。

**結論：要让實驗「完整」且有說服力，必須把 verifier 做 working**（否則消融/E2E 都無信息量）。这是本計晝的最高優先。

---

## 3. 執行階段（按價值排序，全部 checkpoint 化、可中斷重啟）

### Phase 1 — Encoder 預訓練（核心，~1.5–3h，可中斷）
寫 `experiments/pretrain_encoder.py`，實作 S-JEPA 配方（重用現有 building blocks）：
- [ ] **S1.1** 資料加載：rare5k 語音 → 4s crop → log-mel（重用 `scoring.make_frontend()`）
- [ ] **S1.2** GMM 拟合：重用 `fit_gmm` / `make_gmm_posterior_fn` 模式（mel frames → 軟後驗錨定目標）
- [ ] **S1.3** Masking：random span masking（重用 `apply_window_mask` / `window_key_mask` / `window_offsets`）
- [ ] **S1.4** 前向：masked mel → `JEPAEncoder` → `ctx_states` + `anchor_logits`
- [ ] **S1.5** Masked latent prediction：`MaskedLatentPredictor` 從可見上下文預測 masked 位置的 latents
- [ ] **S1.6** Target encoder：EMA（或 stop-gradient）提供預測目標 latents
- [ ] **S1.7** Loss：`prediction_loss(pred, target)` + `anchor_kl_loss(anchor_logits, gmm_posteriors)`（防坍縮）+ `anchor_weight_schedule`
- [ ] **S1.8** Optimizer / scheduler / grad clip / bf16（重用 `build_param_groups` / `lr_lambda` 模式）
- [ ] **S1.9** Checkpoint：每 N steps 存 encoder 權重（時間不夠也有部分成果）
- [ ] **S1.10** 監控指標：prediction loss ↓、anchor 集群 utilization entropy（防坍膠；GMM entropy 應維持 high，參考 S-JEPA 98%）
- [ ] **S1.11** Smoke test（50 steps，抓 shape/device bug——之前吃過 CPU/GPU tensor 的亏）
- [ ] **S1.12** 正式預訓練（116h rare5k），背景執行 + 週期性監控

### Phase 2 — Verifier 重訓 + Gate 2（~30min，接 Phase 1）
- [ ] **S2.1** 用預訓練 encoder checkpoint 初始化 verifier encoder
- [ ] **S2.2** 重訓 verifier（`train_verifier_exp.py`，插入資料 train=3000）
- [ ] **S2.3** 重跑 Gate 2：三類 AUC + separation + 校準（isotonic/platt ECE）+ target-FPR 運算點 + cross-TTS slice
- [ ] **S2.4** 決策：
  - **GO**（verifier 勝 CAR）→ 全速跑 Phase 3/4 完整 suite
  - **NO-GO** → 誠實分析（為何、什麼條件會改變結論），仍有 reviewer 價值

### Phase 3 — E2E 合成修復（與 Phase 1 并行）
目前 TTS hotword 被自然語音掩蔽（e2e_pos recall≈0，gate 操作點退化）。
- [ ] **S3.1** 診斷掩蔽根因（hotword SNR vs 背景語音能量；插入位置與語音重疊）
- [ ] **S3.2** 修復插入策略：hotword 插入到**停頓/低能量位置**或**提高插入 SNR**（避免與自然語音重疊）
- [ ] **S3.3** 重建 e2e_pos / e2e_anti 集
- [ ] **S3.4** 驗證 Whisper B0 baseline recall > 0（確保 hotword 可被聽到/轉錄）
- [ ] **S3.5** （若仍失敗）誠實記錄 E2E 合成限制，改用 gates/消融為主軸

### Phase 4 — 消融 + E2E 重跑（并行，榨乾 GPU）
- [ ] **S4.1** 用改善的 verifier 重跑消融 A1_objective / A2_mode / A3_anchor / A7_windows（多進程并行，seeds 0/1/2）
- [ ] **S4.2** 補完 A2_mode group1（先前 `numpy.ndarray has no attribute dim` bug——確認已修或修复）
- [ ] **S4.3** E2E N-scaling：N=10/25/50 hotwords per utterance（改善 verifier + 合成）
- [ ] **S4.4** 多 seeds + confidence intervals（reviewer 統計嚴謹度）

### Phase 5 — 分析 + 報告（使用者交付物）
- [ ] **S5.1** Mining / attribution（RQ4）：false-accept mining + 殘差歸因（gate-on-mined FPR 段）
- [ ] **S5.2** matplotlib 圖表：Gate 2 ROC / 校準曲線 / 消融 bar / E2E trade-off / N-scaling（**修 CJK 字体或改英文標籤**，避免 DejaVu Sans glyph 缺失）
- [ ] **S5.3** HTML report：所有 gates + RQ + 圖表 + 表格（`make_report.py`）
- [ ] **S5.4** **給使用者的完整分析**：各 Gate/RQ 成敗、優勢劣勢、與 CAR/benchmark 比較、reviewer 視角優缺點、什麼條件會改變結論

---

## 4. 實驗矩陣

### 消融（RQ3）——重訓練類
| ID | 變體 | Seeds | 縮放規模狀態 | 完整計畫狀態 |
|----|------|-------|--------------|--------------|
| A1_objective | 訓練目標變體 | 0,1,2 | 9/9 npz（近隨機，因 window bug） | [ ] 用改善 verifier 重跑 |
| A2_mode | Mode A/B | 0,1,2 | 3/9 npz（group1 bug） | [ ] 修复 + 重跑 |
| A3_anchor | anchor schedule | 0,1,2 | 9/9 npz（近隨機） | [ ] 用改善 verifier 重跑 |
| A7_windows | window 結構 | 0,1,2 | 9/9 npz（近隨機） | [ ] 用改善 verifier 重跑 |

### Gates
- [ ] **Gate 2**：verifier vs CAR（三類 AUC、separation、校準 ECE、target-FPR 運算點、cross-TTS）
- [ ] **Gate 3**：E2E Whisper biasing（recall@fixed-FPR、anti false-accept、pos/anti WER）

### N-scaling
- [ ] E2E @ N=10 / 25 / 50 hotwords per utterance

---

## 5. Reviewer 關注點映射（投稿視角）

| Reviewer 可能質疑 | 本計畫如何回應 |
|-------------------|----------------|
| 方法真的 work 嗎？ | Phase 1–2：預訓練 → verifier 是否勝 CAR（GO/NO-GO 都誠實報告） |
| 基線公平嗎？ | CAR 在**相同視窗**重實作；多 seeds + CI |
| 消融有信息量嗎？ | Phase 4：用 working verifier 重跑（縮放規模近隨機結果會過時） |
| E2E 真改善 ASR 嗎？ | Phase 3–4：修復合成 + N-scaling + recall@FPR |
| 機率保證 / FPR 控制？ | Gate 2 校準（ECE、isotonic/platt、target-FPR 運算點）——proposal 卖點 |
| 可復現性？ | seeds、代码、資料版本、configs、checkpoint 全部落地 |
| 機制 vs 規模混淆？ | diag_easy（機制健全，AUC 0.77）+ 預訓練（規模）分離證據 |
| 縮放規模是否代表性？ | 誠實記錄：116h scaled 預訓練 vs proposal 1k–10k h；Glas-JEPA 單實驗室可行性佐證 |
| 為何不用對比學習？ | proposal §5：JEPA 軟目標保留聲學模糊性（biasing 驗證需要 fine-grained 辨別） |

---

## 6. 成功判據

- **Gate 2 GO**：pretrained verifier AUC ≥ CAR + 0.03 **或** Mode B sep ≥ 2σ。
- **Gate 3 GO**：verifier gating 在固定 FPR 下 recall 優於 CAR gating。
- **若 NO-GO**：誠實分析（根因、規模 vs 機制、什麼條件會改變結論）——對 reviewer 仍有價值（proposal §8 R1 已預留 fallback：殘差降級為輔助 gate 信號）。

---

## 7. 交付物

- [ ] `outputs/experiments/report.html`——完整報告（matplotlib 圖表 base64 embed）
- [ ] 給使用者的口語化完整分析（成敗、優劣勢、benchmark 比較、reviewer 視角）
- [ ] 所有結果 JSON + npz + 圖表（`outputs/experiments/{verifier_v0, ablations_real, e2e, attribution}/`）

---

## 8. 時間預算 + 優先級（使用者時間有限）

若時間壓縮，按此順序取捨（全部 checkpoint 化，部分結果可用）：
1. **最高**：Phase 1–2（verifier viability）——核心科學問題、最高 impact
2. **高**：Phase 3（E2E 合成）——RQ2 需要
3. **中**：Phase 4（消融 rigor）——reviewer 嚴謹度
4. **必做**：Phase 5（分析 + 報告）——使用者交付物，无论如何要完成

> **⚠️ 待使用者確認**：剩餘時間預算（決定預訓練跑多久、消融/E2E 做幾個點）。

---

## 9. 風險與緩解

| 風險 | 緩解 |
|------|------|
| 預訓練無法閉合 gap（116h << 1k–10k h） | scaled 預訓練 + 誠實分析；機制已用 diag_easy Separately 驗證 |
| E2E 合成仍掩蔽 hotword | 試停頓插入/高 SNR；若仍失敗誠實記錄，改以 gates/消融為主軸 |
| 時間不夠 | checkpoint 化階段 + 優先級排序；部分結果可用 |
| GPU  contention（GPU0 忙碌） | 釘死 GPU1；多進程共享 GPU1（96GB 足夠） |
| 消融 group1 numpy/torch bug | S4.2 確認修复（`score_gate_set` 回傳 numpy r_controls vs `residual_normalize` 要 torch） |

---

## 10. 環境備忘

- **Server**: 551a-t（apoman@192.168.39.233），40 核 / 499GB RAM，磁碟 7T（/data 6.6T free）
- **GPU1**: RTX PRO 6000 Blackwell（97887 MiB）；GPU0 他人使用，勿動
- **venv**: `.venv-gpu`（Python 3.12, torch 2.11.0+cu128）；`uv` PATH=`$HOME/.local/bin`
- **資料**: LibriSpeech rare5k（116.72h, 36801 rows）+ piper TTS（5 voices：lessac-high/ryan-medium/amy-medium/danny-low/joe-medium）+ CMU dict G2P
- **插入集**: train=3000 / gate=1800 / e2e_pos=400 / e2e_anti=300
- **vocab**: core=500 / distractors=1000 / phoneme=66
- **CAR 模板快取**: `experiments/data/car_templates_e2e.npz`（1500 詞 × 4 voices，可重用）
- **关键 commits**: 89ffcd8（predict_proba）、f0d9e55（E2E limitation）、90e13fb（z-clip）、ab7f927（window bug）、3bc673c（diag_train）