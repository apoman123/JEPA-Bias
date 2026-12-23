# PreVer-Bias 架構文件（Architecture）

> **方法架構圖（論文圖）：**[`docs/figures/method_architecture.svg`](figures/method_architecture.svg)
> （點陣圖 [`method_architecture.png`](figures/method_architecture.png) 300 DPI、向量 [`method_architecture.pdf`](figures/method_architecture.pdf)；
> 生成腳本 [`scripts/make_method_architecture.py`](../scripts/make_method_architecture.py)，以 matplotlib 精確標籤繪製，非 AI 點陣生成。
> 圖中藍色 = 既有 AFG-Bias 式 CAR skeleton；橘色 = 本文貢獻：calibrated predictive verification gate。）

本文件描述程式碼結構、資料流、以及「哪些是真實實作、哪些是 offline 樁腳（stub）」。
對應論文提案 §4（方法設計）與 §12（實作規劃）。

## 1. 模組地圖

```
src/prever_bias/
├── audio/
│   ├── frontend.py      # LogMelFrontend：waveform -> log-mel (torch.stft + mel filterbank)
│   ├── resample.py      # 線性插值重取樣 / speed perturbation（§12.1 步驟 3）
│   └── vad.py           # 能量型 VAD 分段（§12.1 步驟 1，插入位置偏好 VAD 邊界）
├── data/
│   ├── gmm.py           # DiagonalGMM + EM：S-JEPA 軟接地錨定的 GMM 軟後驗（§4.1）
│   ├── synthetic.py     # 確定性合成語料（noise+tone 背景、VAD 測試用爆音）
│   ├── hotwords.py      # 詞表切分（頻率分層 70/10/20）、Levenshtein、近義詞生成、
│   │                    #   distractor 取樣（§12.1 步驟 2、§6.4 distractor 掃描）
│   ├── insertion.py     # TTS 插入管線：SyntheticTTSBackend（樁腳）、InsertionPipeline
│   │                    #   （SNR 混合/速度擾動/RIR/位置選擇）、batch collation（§12.1 步驟 3-5）
│   └── mining.py        # false-accept 挖礦：凍結 base ASR 幻覺收集 + 審計抽樣（§12.1 步驟 6）
├── models/
│   ├── encoder.py       # JEPAEncoder（frame-rate Transformer + GMM anchor head）、
│   │                    #   MaskedLatentPredictor（M2 編碼器預訓用）
│   ├── predictor.py     # ConditionalPredictor：cross-attention，query=窗口位置+e_h 前綴 token
│   ├── text_tower.py    # PhonemeSubwordTower：phoneme/字元雙流 mean-pool -> 投影 -> L2 正規化
│   │                    #   + stub_g2p（離線樁腳，可換 espeak/ngs/pypinyin）
│   └── calibrator.py    # IsotonicCalibrator（PAVA）、PlattCalibrator（Newton）、
│                        #   CalibratedGate（目標 FPR 閾值選擇，§4.3/§12.4）
├── training/
│   ├── losses.py        # L_pred (MSE)、L_margin (hinge on s=r_nm-r_a)、L_anchor (KL)、
│   │                    #   anchor 權重衰減排程、verifier_loss 組合（§4.2）
│   ├── masking.py       # 窗口時長估計（phoneme 數 × ms）、控制窗口取樣、窗口遮罩、
│   │                    #   殘差正規化（每語句 K 控制窗口 z-score，§12.3）
│   └── train_verifier.py# VerifierConfig/VerifierModel 組裝、AdamW 分組 lr、
│                        #   warmup+cosine、梯度裁剪、bf16 autocast、checkpoint、訓練迴圈
├── eval/
│   ├── e2e_eval.py      # WER/B-WER/U-WER（對齊歸因）、anti-context、occurrence KER、
│   │                    #   hotword recall/F1（§6.4）
│   ├── verifier_eval.py # ROC-AUC、FPR@TPR、ECE、校準曲線、分數間隔（Gate 2 判據）
│   ├── attribution.py   # Spearman、殘差×occurrence 歸因表（§4.5 四象限診斷）、幻覺曲線
│   └── cbias_harness.py # cbias 統一評測協議骨架（protocol-shaped scaffold，見 §4 限制）
└── integration/
    ├── logits_fusion.py # AFG-Bias 式稀疏掩陣 logits 注入 + MockLLMAsr（凍結模型測試樁）
    └── dyn_vocab.py     # CTC greedy 解碼 + span 靶向 boosting（§4.3 路徑 b）
```

## 2. 資料流（訓練 → 評分 → 門控 → 注入）

```
背景語音 ──▶ InsertionPipeline（TTS 插入熱詞 + 近義誘餌，occurrence 標註）
   │
   ▼
LogMelFrontend ──▶ mel (B, n_mels, T)
   │
   ▼ collate_scoring_batch / build_training_batch
candidate_spans（秒 → 帧，phoneme 數時長估計）+ K 個控制窗口 + phoneme/char ids
   │
   ▼ VerifierModel.score()
   ├─ 遮罩候選+控制窗口 -> JEPAEncoder -> states, anchor_logits
   ├─ 乾淨 encoder forward (no_grad) -> 窗口目標表徵 target
   ├─ ConditionalPredictor(states, key_mask, offsets, e_h_pos/e_h_nm)
   ├─ Mode A 殘差 r_a、近義殘差 r_nm、控制殘差 r_controls (B, K)
   └─ 殘差正規化 z(·) -> Mode B 分數 s = z(r_nm) − z(r_a)
   │
   ▼ 訓練：L = L_pred + λm·L_margin(s) + λk(t)·L_anchor(KL to GMM posteriors)
   ▼ 評分：s -> CalibratedGate（Platt/isotonic 校準 -> 目標 FPR 閾值）
   ▼ 注入（两條路，§4.3）：
   ├─ logits_fusion：已驗證詞 token + α_gate、稀疏掩陣凍結 base LLM-ASR
   └─ dyn_vocab：CTC span 靶向 boosting
   ▼ 評測：e2e_eval（WER/B-WER/U-WER/anti-context/KER）+ verifier_eval + attribution
```

## 3. 關鍵設計決定

### 3.1 為什麼編碼器是 frame-rate（stride 1）
錨定頭要與「逐幀 GMM 軟後驗」對齊（S-JEPA 配方），所以 patchify 用奇數 kernel +
stride 1 + same padding，保持幀率。窗口級目標則由乾淨 forward 在 span 處取出。

### 3.2 Mode B 反事實差與殘差正規化
- `s(w) = z(r(w')) − z(r(w))`：近義誘餌共用同一組控制窗口統計量，消除語句級尺度漂移
  （§12.9 第一個坑）。z-score 用 numpy 式中位數（偶數 K 取中間兩值平均）——
  torch.median 的「下中位數」行為在 K=8 時有偏，已修。
- 控制窗口與候選窗口一起遮罩、一次 encoder forward 評分全部窗口組（省算力且一致）。

### 3.3 校準閾值在「機率空間」選擇
`CalibratedGate.fit` 先擬合校準器，再在預測機率上選「滿足目標 FPR 的最小閾值」
（同時最大化 TPR）。在原始分數 space 選閾值會與 `verify()` 的機率比較不一致——這是
寫入 unit test 的教訓（test_gate_threshold_in_probability_space）。

### 3.4 稀疏掩陣防幻覺擴散
`verified_token_bias` 只在已驗證詞的 token 上加 α_gate，其餘 token 偏置為 0，
非驗證詞的相對順序嚴格保持（integration test 驗證）。

## 4. 樁腳（stub）與真實元件對照

| 元件 | 目前（offline/CI） | 真實部署（M1+） |
|---|---|---|
| TTS | `SyntheticTTSBackend`（確定性音 bursts） | edge-tts / FastSpeech2 / GPT-SoVITS，實作同 `synthesize(word)` 介面；發聲人 voice_id 保留切分 |
| G2P | `stub_g2p`（char code → 偽 phoneme） | espeak/ngs（英）、pypinyin（中，拼音當 phoneme 流） |
| 近義詞生成 | stub 字元反推 + phoneme 替換 | 真 G2P phoneme 編輯距離；中文用同音地圖 |
| base ASR | `MockLLMAsr`（固定 logits） | 凍結 Whisper-large-v3 / Parakeet / SpeechLLM；接其 tokenizer 做 subword 映射 |
| cbias harness | protocol-shaped scaffold | vendored cbias toolkit（arXiv:2612.12661）替換 `run_protocol` 內部 |
| 語料 | `data/synthetic.py` 合成背景 | LibriSpeech / AISHELL-1 / ST-CMDS / Earnings-22（§12.1 步驟 1） |
| 編碼器預訓 | 隨機初始化 + 錨定損失可訓練 | S-JEPA checkpoint 微調或 1k–10k 小時預訓（M2） |

## 5. 確定性備註

- 所有管線入口接受 seeded `np.random.Generator` / `set_global_seed`。
- batch 內語句等長（corpus prep 責任）；變長支援（padding mask）列為 M1 工作。
- CPU torch 運算在此模型規模下確定性良好；training-determinism integration test
  以同種子兩次訓練比對損失曲線。