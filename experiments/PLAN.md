# PreVer-Bias 實驗執行 Plan（2026-12-21）

## 目標

在单台 server（gpu1）上跑通 proposal 定義的實驗體系（Gate 0-4 對應的
RQ1-RQ4 + 消融矩陣 + 校準門控 + E2E 對比），驗證方法是否達到提案的
成功標準，產出含圖表的 HTML 分析報告。

## 硬約束

1. **只用 GPU 1**（NVIDIA RTX PRO 6000 Blackwell, 96GB）。GPU 0 被
   basalt 程序佔用（99% util），所有訓練/推論一律 `CUDA_VISIBLE_DEVICES=1`。
2. **Scale-down 原則**：proposal 全規模是 M1-M6 數月工作（1000h 插入資料、
   500h 挖礦、~57M 參數）。本輪是「機制完整、規模縮小」的重現：每個
   實驗組件都真实跑，但資料量/模型規模/訓練步數縮到單晚可完成，
   所有偏離在報告中如實標註。
3. **誠實原則**（沿用 proposal §6.6.2 紅線）：
   - 對手自報數字永不與我们的重跑數字混排；報告中引用時明確標註「不可比」
   - 每個 Gate 判據的達成與否如實記錄，未達就寫未達
   - 所有結果綁 seed + config（json ledger）

## E0 環境與 Gate-0 驗證 — ✅ 已完成（2026-12-21）

- uv 0.14.0 安裝；`uv sync`（repo 本體 CPU 環境）
- 測試全綠：unit 163 passed / integration 45 passed / system 2 passed
- `scripts/run_smoke.py` → status=PASS（Gate 0 契約成立）
- GPU 環境：`.venv-gpu`（Python 3.12 + torch 2.11.0+cu128），
  `CUDA_VISIBLE_DEVICES=1` 下 cuda available、matmul 正常
- edge-tts 连通性实测：en-US / zh-CN 合成成功
- espeak-ng 不可用（無 sudo）→ 英文 G2P 改用 CMU dict 下載方案

## E1 資料基建（Gate 1 縮減版）

| 項目 | 提案全規模 | 本輪規模 | 備註 |
|---|---|---|---|
| 語料 | LibriSpeech 全 + AISHELL-1 + ST-CMDS | LibriSpeech train-clean-100 / dev-clean / test-clean（+test-other 若時間允許） | `download_datasets.py` 子集策略 ~8GB，背景執行 |
| 熱詞詞表 | Rare5k（cbias 協議） | Rare5k 低頻詞取 1000 詞池：500 核心 hotwords + 500 distractors | `--make-vocabs` 構造後取子集 |
| TTS | 3-5 真實發聲人 | edge-tts 5 個 en-US voice；**保留 1 個做 cross-TTS hold-out** | mp3→wav 用 imageio-ffmpeg 或 soundfile |
| G2P | espeak-ng / pypinyin | 英文：CMU dict（下載）+ 字元 fallback；中文：pypinyin（已裝） | 近義詞 phoneme ED≤2 |
| 插入資料 | ≥1000h | ~3k 訓練句 + ~1k val + ~1k test（4s 等長分段，SNR 5-25dB，速度 0.9-1.1，RIR 30%） | 4s 等長約束（repo 限制，變長支援是 M1 debt） |
| 挖礦 | ~500h、≥50k occurrences | dev-clean/test-clean slice 跑凍結 Whisper 收集 false-accept（規模縮小，目標 ≥2k） | 依赖 E4 Whisper 整合 |
| 自建資產 | 同音壓力集等 | `--generate-selfbuilt`（anti-context、噪聲/RIR）；中文同音集列優先級外 | fallback 表可用 |

## E2 驗證器 v0 訓練 + Gate 2（RQ1 前半）

- 模型（縮減）：encoder d_model=192 / 4 層（~8M），predictor 4 層
  cross-attention，text tower phoneme 48 維 → d'=256
- 訓練：L_pred + λm·L_margin + λk(t)·L_anchor（GMM K=64 軟錨定），
  AdamW 分組 lr，~4k steps，batch 8，bf16 on GPU1
- 閘門判據（Gate 2，proposal §12.3）：
  - 三類判別（在場/不在場/近義誘餌）Mode B AUC
  - **判據：AUC ≥ CAR 基線 + 0.03，或 Mode B 分數間隔 ≥ 2σ**
  - CAR 基線＝E4 的 AFG-Bias 式重實作（同一份資料、同一前端）
- Go/no-go：未達 → 如實記錄，觸發 §8 R1 備案敘事（殘差降級輔助信號）

## E3 校準與門控（Gate 3 前半）

- isotonic（資料不足退 Platt）on val anti-context；ECE < 0.05 判據
- α ∈ {0.5%, 1%, 2%} 三個運行點；實測 FPR vs 目標
- 報告：reliability diagram、FPR 控制曲線

## E4 E2E 主experiment（Gate 3，RQ2）— 凍結 Whisper

- Base model：whisper-large-v3（~3GB；若下載/速度不允許降 medium，
  如實標註偏差）
- 整合：custom LogitsProcessor 做 sparse-mask logits fusion
  （已驗證詞的 subword token 加 α_gate，其餘 token 不動）；
  `words_to_token_ids` 真實版（Whisper tokenizer 編碼）
- 方法對比（同一 harness、同一詞表、同一資料、同一 α 校準協議）：
  - B0 no-biasing（凍結 Whisper 裸跑）
  - B1 always-boost（所有候選詞全注入——over-biasing 負控，
    对应「裸 prompt 幻覺」對照）
  - B2 CAR-gate（AFG-Bias 式滑動窗餘弦比對重實作，Tier 2 路線，
    簡化版：同前端/同文本塔、token-level max 餘弦 + max-mean 聚合、
    同目標 FPR 校準）
  - B3 PreVer-Bias（Mode B + 校準閘門 + fusion）
- 協議：distractor sweep N ∈ {0, 500, 1000, 2000}；
  指標：WER / B-WER / U-WER / hotword recall+F1 / occurrence KER /
  anti-context（false-accept 率）/ RTF
- 對照文獻數字（僅定位、明確標不可比）：AFG-Bias、cbias、BR-ASR 自報值

## E5 消融矩陣（§6.5 縮減版，每項 ≥3 seeds）

| Spec | levels | 評測 |
|---|---|---|
| A1 訓練目標（RQ3 核心） | JEPA 軟接地 / hard-cluster（k-means 目標）/ 對比（InfoNCE e_h↔window） | verifier AUC + 間隔 + 關鍵 level 跑 e2e 子集 |
| A2 計分模式 | Mode A / Mode B | 同上 |
| A3 錨定排程 | on / off / 常數 | verifier AUC |
| A5 校準器 | none / Platt / isotonic | ECE + FPR 控制 |
| A7 控制窗口 K | {2, 4, 8} | verifier AUC + 分數穩定性 |
| A14 閘門運行點 | α {0.5%, 1%, 2%} | B-WER/U-WER trade-off（e2e 子集） |

- 走 repo 的 `ablations/run_matrix`（config-hash ledger、paired bootstrap、
  McNemar、Holm-Bonferroni），pipeline_fn 接真實實驗管線
- S1-S4 壓力測試：repo 中 `data.*` keys 無消費者（文件明示 M4+），
  本輪不跑、如實標註
- GPU1 上平行執行（小模型，多 process 共享 GPU）压缩墙钟时间

## E6 歸因分析（RQ4）

- 残差 r_a / Mode B s vs occurrence 成敗的 Spearman（判據 ≥0.4）
- 幻覺率 vs 詞表規模曲線（加/不加驗證器，用 E4 數據）
- 四象限歸因表（proposal §4.5）

## E7 Rigor 檢查

- 條件對齊 CI：`tests/unit/test_conditions.py` + registry validate
- dataset manifest 交叉檢查
- 訓練確定性抽查（同種子兩次）

## E8 報告

- HTML（自含、base64 圖表）：環境、plan 達成度、Gate/RQ 判據對照表、
  主表（方法×指標）、消融表、校準圖、殘差分數分布圖、幻覺曲線、
  文獻對比（標不可比）、成敗分析、優劣勢、限制與下一步
- 產出路徑：`outputs/experiment_report.html` + 各實驗 json ledger

## 時序

1. E1 下載背景執行（~8GB）＋ TTS 合成背景執行（詞表語音）
2. 同時實作：EdgeTTSBackend、CMU G2P、Whisper 適配器、CAR 基線、
   A1 目標變體、實驗 driver
3. 訓練 → Gate 2 → 校準 → E2E → 消融 → 歸因 → 報告