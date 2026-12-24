# V2.2 Pivot 實驗計畫：AFG-Bias 忠實複現（原骨幹＋web-scale 訓練）× JEPA-Bias 多骨幹通用性

> **Status**: 🆕 新計畫（2026-12-24 pivot）——隨執行進度更新 checkbox（做完打勾）
> **Last updated**: 2026-12-24
> **對應**: proposal v2.2 ＋ `docs/AFG_BIAS_WHISPER_ADAPTATION.md`（被取代的 Whisper 適配，保留為 deviation/ablation）＋ `docs/NOVELTY_VERIFICATION.md`（commit 63099a4）＋ `docs/BASELINE_FAITHFULNESS_AUDIT.md`（commit 25a5cd0）
> **算力**: GPU1 主力（RTX PRO 6000, 95GB）；GPU0 他人 Qwen4 serve（33–59GB 浮動）——**仅在 serve guard 監控下、VRAM 餘裕足夠時使用**（`experiments/ws3_gpu0_serve_guard.py`，commit 1020c3b/e18e61a）
> **git 紀律**: 本 pivot 文件任務只碰 `docs/`；另一 subagent 同時在 `experiments/` 工作——push 前一律 `git pull --rebase`

---

## 0. Pivot 背景與使用者指示（2026-12-24，verbatim intent）

使用者說「**我犯了個錯**」——先前把 AFG-Bias 適配到 Whisper 的決定是錯的。新方向：

- **(a) 完全照原論文執行複現 AFG-Bias**（faithful reproduction per the ORIGINAL paper）：
  原始骨幹 **FireRedASR / OSUM / Kimi-Audio** ＋ web-scale 訓練資料 **AISHELL-1 + KeSpeech（≈1720h）**，
  但**在我們的資料集上跑**（評估协议用我們的 held-out 設定）。
- **(b) 我們的方法（JEPA-Bias）也要能 fit FireRedASR / OSUM / Kimi / Whisper**——
  **backbone 通用性/多變性（versatility）成為新的貢獻**。
- **(c) 實驗要補做這些**（本計畫 WS-A / WS-B / WS-C）。
- **(d) revise plan + start implementing**（本檔案＝修訂後計畫）。
- **(e) update the proposal**（proposal v2.1 → v2.2，changelog 见 proposal 頁首）。

### 0.1 為什麼 Whisper 適配是錯的（root cause，照實記錄）

`docs/AFG_BIAS_WHISPER_ADAPTATION.md` §8 已診斷：原論文的 CAR/gate 建立在 **web-scale 預訓練
adapter＋embedding 幾何**之上；Whisper 沒有 adapter 共享空間，我們只能用 ~1.3–2.8k 詞的 TTS/插入資料
對比訓練 projector 補一個共享空間 → **資料規模限制**（deviation #1 具現化）：

- unseen e2e 詞的 retrieval recall@5 只有 **0.35（EN）/ 0.77（zh）**；
- EN：learned bias direction 不轉移到未見 BPE 詞 → **recall-inert**（0.117–0.140 ≈ no_gate，
  perfect retrieval 下 conversion ≈ 0.003）；
- zh：retrieval 強處 mechanism 會convert（retr@5 0.77 → recall 0.413 @N=100）。

**在原骨幹上忠实複現 eliminates deviation #1**：FireRedASR-LLM / OSUM / Kimi-Audio  themselves
自带 web-scale 預訓練的跨模態幾何（FireRedASR-LLM 的 Encoder-**Adapter**-LLM 架構中的 adapter
即論文 CAR 所用的 E_s/E_h 來源），AFG-Bias module 只需在 paper-scale 訓練資料上訓 gate/fusion，
不必從頭造共享空間。

### 0.2 什麼保留、什麼被取代

| 資產 | 狀態 |
|---|---|
| `experiments/afgbias_whisper.py`、`run_afgbias_baseline.py`、`docs/AFG_BIAS_WHISPER_ADAPTATION.md`（commits 8f81cdb..bf802d4） | **SUPERSEDED as headline baseline**——保留為 **documented deviation/ablation**：「learned-space 資料規模限制」的證據，正好 motivate WS-A 的忠实複現。其 module 實作（CAR Eq1-2、HotwordBiasModule、fusion、unit tests 9b96ebf）在骨幹 adapter 可 reused 時直接复用 |
| JEPA-Bias 自己的實驗（WS1 core、WS3 bilingual、WS4 scaling；`run_v2_core.py`/`run_v2_zh.py`） | **全部有效，不用重跑**——disc-head gate 獨立於 strawman CAR baseline（audit 結論） |
| `car_baseline.py`（hand-crafted CAR proxy） | audit 判定 **strawman as AFG-Bias representative**——relabel（WS-C P0），忠实複現由 WS-A 補上 |
| Whisper-adapted AFG 的 EN/zh 3-seed 結果（bf802d4） | 入論文當 deviation/ablation 證據，**不当 headline baseline** |

---

## 1. 設計假設（明確標註——待使用者確認，先照此執行）

1. **忠实 AFG-Bias 複現在中文（AISHELL-1）上跑**：AFG-Bias 是 Mandarin 方法（論文用
   AISHELL-1+KeSpeech 訓練、AISHELL-1/SeACo/內部域評估）。**英文（LibriSpeech rare5k）對 AFG-Bias
   是 out-of-domain** → EN 側由 JEPA-Bias（bilingual）覆蓋；AFG-Bias 的 EN 結果若跑，一律標
   caveat（OOD），不與 zh 結果混講。
2. **Train/test  separation**：AFG-Bias module 在 **AISHELL-1 TRAIN split + KeSpeech** 上訓練；
   評估在 **held-out test**（我們的 AISHELL-1 test set，與訓練 disjoint——避免 AISHELL-1 leakage）。
   附加檢查：(i) KeSpeech 27,237 speakers 與 AISHELL-1 400 speakers 的 overlap 掃描（預期極低但
   要實測記錄）；(ii) 沿用 WS3 熱詞詞表紀律（1500 詞，train 900/val 300/test 300 disjoint blocks、
   distractors 1000、0-overlap 斷言）。
3. **FireRedASR 優先**（論文主要骨幹——AFG-Bias 自報 FireRedASR 相對 CER −51.0%），OSUM/Kimi 跟進。

---

## 2. 資產清單與可行性驗證（2026-12-24 已驗證，全部 open）✅

| 資產 | 來源 | 授權/規模 | 備註 | 狀態 |
|---|---|---|---|---|
| **FireRedASR** | HF `FireRedTeam/FireRedASR-LLM-L` ＋ `FireRedTeam/FireRedASR-AED-L`；GitHub `FireRedTeam/FireRedASR`；ModelScope | Apache-2.0；tech report arXiv:2501.14350 | AED-L 1.1B 參數；LLM-L 總計 8.3B（encoder 710M + adapter 22M + **Qwen2-7B-Instruct 依賴**）；Mandarin＋方言＋EN | ✅ 驗證 |
| **OSUM** | GitHub `ASLP-lab/OSUM`；HF `ASLP-lab/OSUM` | Apache-2.0（per repo）；arXiv:2501.13306 | Whisper-encoder + Qwen2-LLM；論文自報 50.5K hr 訓練 | ✅ 驗證 |
| **Kimi-Audio** | GitHub `MoonshotAI/Kimi-Audio`；HF `moonshotai/Kimi-Audio-7B(-Instruct)` | weights released；arXiv:2504.18425 | 12.5Hz audio tokenizer + LLM（7B） | ✅ 驗證 |
| **KeSpeech** | GitHub `tzyll/KeSpeech` | NeurIPS 2021 Datasets & Benchmarks | **1542h、27,237 speakers、34 cities**；國語＋8 子方言；⚠ **需接受 usage agreement**（可能需要使用者親自同意——flag） | ✅ 驗證 |
| **AISHELL-1** | 已在手（OpenSLR-33） | ~178h（141,600 rows / 178.97h，`data/hf/aishell1/`） | WS3 已下載＋前處理＋1500 詞熱詞表（`docs/WS3_BILINGUAL_DATA_PREP.md`） | ✅ 完成 |
| **訓練規模** | AISHELL-1 + KeSpeech | **≈1720h = 論文訓練規模** | 178.97 + 1542 ≈ 1721h | ✅ 帳面吻合 |

**已完成項目（check off）**：
- [x] 可行性驗證（FireRedASR/OSUM/Kimi/KeSpeech 全部 open，2026-12-24）
- [x] AISHELL-1 下載＋前處理＋中文熱詞表（WS3 S3.2/S3.3）
- [x] AFG-Bias→Whisper 適配（完成後被 pivot 取代——保留為 deviation/ablation）
- [x] Novelty verification（`docs/NOVELTY_VERIFICATION.md`，63099a4）
- [x] Baseline faithfulness audit（`docs/BASELINE_FAITHFULNESS_AUDIT.md`，25a5cd0）
- [x] JEPA-Bias 核心實驗（WS1/WS3/WS4——有效，不需重跑）

---

## 3. Workstream A — 忠实 AFG-Bias 複現（WS-A）【headline baseline，取代 Whisper 適配】

### A0. 可行性驗證 ✅（2026-12-24，見 §2）

### A1. 環境＋權重下载（依優先序）
- [ ] **A1.1** FireRedASR-AED-L（1.1B，最先——VRAM 需求最低）：HF 下載＋推理 smoke（AISHELL-1 dev 幾句，CER sanity）
- [ ] **A1.2** FireRedASR-LLM-L（8.3B；需另抓 Qwen2-7B-Instruct ~15–16GB fp16，估算、runtime 驗證）
- [ ] **A1.3** OSUM（Whisper-encoder + Qwen2-LLM）
- [ ] **A1.4** Kimi-Audio-7B（12.5Hz tokenizer）
- 每个骨幹：凍結、frozen-base 紀律（AFG-Bias module 是唯一可訓練組件——與原論文一致）

### A2. KeSpeech 取得＋訓練語料整合
- [ ] **A2.1** 接受 usage agreement（⚠ 若需真人同意→ask user；這是唯一可能的外部阻塞）
- [ ] **A2.2** 下載＋前處理（16kHz 單聲道統一；speaker/subdialect metadata 記錄——8 子方言是
      paper 訓練分佈的一部分，忠实複現不.filter，但评估时记录分布）
- [ ] **A2.3** AISHELL-1 TRAIN + KeSpeech 合并训练池（≈1720h）；**speaker-overlap 掃描**
      （AISHELL-1 test/dev speakers ∉ KeSpeech 訓練池——實測記錄，預期乾淨）
- [ ] **A2.4** 词表隔离复验：训练池熱詞取样 vs 我們 test blocks（900/300/300）disjoint 斷言

### A3. 忠实 AFG-Bias module 訓練（per 原論文 spec）
原論文組件（ISCA wu26i；spec 細節以論文原文為準，实作前逐條對照）：
- **CAR（Cross-Modal Acoustic Retrieval）**：backbone adapter 的共享跨模態空間（E_s：adapter
  acoustic features；E_h：hotword subword embeddings）——**與 Whisper 適配的关键差异：空間是
  backbone 自带的 web-scale 幾何，不是我們訓練的 projector**；sliding-window token-level max
  cosine（Eq.1-2）＋ max-mean 聚合——Eq.1-2 实作已在 `afgbias_whisper.py`（unit-tested），可复用
- **HotwordModule**：per-hotword unidirectional LSTM → C=LayerNorm(H+HotWordAttn(H,A))；
  g_t=AcousticAttn(h_LLM_t, A)；p_t=σ(GateMLP(h⊕g))——BCE 訓練（λg=0.2）
- **Fusion**：Z_asr + α·b，b=M⊙ReLU(W_vocab(p_t·C)+b_vocab)，sparse mask M；L_hw=CE at
  hotword positions
- **論文超參**：α=0.4、K=5、τ=3、λg=0.2、inner dim 256、backbone frozen——忠实起點；
  ⚠ τ 是 adapter frame 單位，**逐骨幹可能需 recalibration**（記錄為 deviation 若 recal）；
  α/K 若我們协议需 grid → val 上選、記錄
- **訓練資料取样**：論文用 natural transcripts 的 dynamic char-span sampling（Whisper 適配用的
  是插入集——deviation #8）→ 忠实版改跟論文：AISHELL-1 train + KeSpeech natural transcripts
- [ ] **A3.1** FireRedASR（AED-L 先、LLM-L 後）：CAR 空間接 adapter 输出、module 訓練跑通
      （train split = AISHELL-1 TRAIN + KeSpeech；held-out val 詞 for τ/α 校準）
- [ ] **A3.2** mechanism sanity（沿 Whisper 適配的診斷鏈）：gate 判別力、FA suppression、
      retrieval recall@5/@50 on unseen e2e words、in-distribution conversion
- [ ] **A3.3** OSUM 重复（論文自報 OSUM −74.1% 相對 CER——方向性對照，非数字 parity）
- [ ] **A3.4** Kimi-Audio 重复（第三骨幹；tokenizer 差异记录）

### A4. 評估（我們的資料集＋held-out 协议）
- **zh 主場**：AISHELL-1 held-out test（與訓練 disjoint）；沿用 WS3 資產（1500 詞熱詞表、
  插入 e2e sets、背景池）＋可選自然語音熱詞評估（對齊 AFG-Bias AISHELL-1 設定）
- [ ] **A4.1** 协议：同 bias lists / seeds（20261221-22-23）/ subsets / 指標 blocks；
      arms = no_gate / always_boost / **faithful AFG（per backbone）** / JEPA gate（WS-B）
- [ ] **A4.2** 指標：CER 族（overall / bias-region / non-bias）、hotword recall・F1、
      false-accept、retrieval recall@5/@50、gate AUC/FPR@95%TPR/ECE；3 seeds
- [ ] **A4.3** 结果如實呈現：**不期待與論文表格数字 parity**（協議不同：我們的 insertion-based
      e2e vs 他們的 domain sets）——success = 方向性複現（見 §7）＋ mechanism 診斷

### 诚实预期（pre-registered）
- web-scale adapter 幾何应大幅改善 unseen-word retrieval（vs Whisper 適配的 0.35/0.77 retr@5）；
  **若沒有改善，如實記錄**——那會是比「資料規模限制」更深的發現（骨幹幾何本身不transfer 到
  我們的詞表域）。
- FA suppression（gate+sparse mask）在 Whisper 適配已雙語完美（0.000–0.013）——原骨幹上預期
  复现，但必须实測。

---

## 4. Workstream B — JEPA-Bias 多骨幹通用性（WS-B）【NEW CONTRIBUTION】

### B0. 貢獻定位
**「One calibrated gate, N frozen backbones」**：JEPA-Bias 的闸（JEPA 表徵判別頭 → isotonic/Platt
校準 → target-FPR 運行點）是 **backbone-agnostic** 的——它計分的是「音訊×熱詞」對，不是骨幹內部
信號；骨幹只影響 (i) 候选生成（retrieval/bias list）與 (ii) 注入路徑。versatility claim 的證據
表＝**同一闸協議在 ≥2 個新骨幹上維持 precision/false-accept 優勢**（跨骨幹一致性）。

### B1. 注入層設計（per backbone family）
- [ ] **B1.1** LLM-ASR family（FireRedASR-LLM、OSUM、Kimi-Audio）：logits-domain fusion /
      prompt-side 注入到凍結 LLM；per-backbone tokenizer 適配（Qwen2 系 vs Kimi 自有 tokenizer）
- [ ] **B1.2** AED family（FireRedASR-AED）：動態詞表 / span boosting——复用
      `src/jepa_bias/integration/dyn_vocab.py` 路徑
- [ ] **B1.3** Whisper：既有 logits fusion（已完成——WS1/WS3 结果即錨點）
- 闸本体（JEPA encoder ~57M + disc head + calibrator）跨骨幹共享；**校準 split 紀律逐骨幹維持**
  （校準集凍結版本化；骨幹-specific recal 若需→記錄為 deviation＋ablation「transfer vs recal」）

### B2. 實驗
- [ ] **B2.1** JEPA gate × FireRedASR（AED-L + LLM-L）：與 WS-A 完全相同的 zh 协议
      （同 held-out test、同 seeds、同 arms）——head-to-head：faithful AFG vs JEPA gate vs controls
- [ ] **B2.2** JEPA gate × OSUM、× Kimi-Audio（同协议）
- [ ] **B2.3** EN 側：Whisper（既有结果）＋可選 FireRedASR-EN（FireRedASR 支援英文）——
      JEPA-Bias bilingual×multibackbone 矩陣
- [ ] **B2.4** Versatility 證據表：cross-backbone × {FPR@95%TPR、AUC、ECE、anti-FA、recall}
      ——判據沿用 v2 core（FPR@95%TPR −30% 或 AUC +0.05 vs CAR-style、ECE<0.05）

### B3. 诚实 scope
- 候選生成 per backbone 不同（retrieval 骨架 vs bias list）——JEPA gate 計分对象随之不同，
  文內必須說清每个骨幹的 candidate 來源；
- gate transfer 失敗的骨幹 → 列為 boundary result（如實），不硬救。

---

## 5. Workstream C — 補充實驗（WS-C）【audit + novelty 落地】

### C1. P0 relabel（baseline audit §5，no GPU，先做）
- [ ] **C1.1** `car_word/car_utt_gate` → 「CAR-style heuristic gate (AFG-Bias-inspired)」；
      所有「vs AFG-Bias」claim 移除（忠实複現 WS-A 完成後才恢复 AFG-Bias 對比资格）
- [ ] **C1.2** `ctc_ws_gate` → 「off-the-shelf CTC spotter-score gate (CTC-WS-inspired)」；
      弱點 claim scope 照 audit §3.1（genuine weakness，非 misimplementation）
- [ ] **C1.3** `lm_shallow_fusion` → 「LM-weighted static hotword boosting (ungated)」；
       disclose β boundary-selection + 2× magnitude mismatch
- [ ] **C1.4** 「multi-SOTA」表述 rescopes：統一 harness 下 = {boosting proxy, CTC-score gate,
      CAR-style gate, controls}（EN）＋ WS-A/WS-B 補上忠实骨幹對比後才升级措辭

### C2. P1 強化（moderate GPU/engineering，排序依资源）
- [ ] **C2.1** LM arm：β grid 延伸＋anti-inclusive selection＋magnitude-match 或改報
      recall-vs-FA tradeoff curves
- [ ] **C2.2** prefix-trie-constrained boosting variant（同時充当 Le-2021 trie analog）
- [ ] **C2.3** CTC faithful-gate variant：first-pass comparison（复用 `_first_pass` cache）
- [ ] **C2.4** WS2 arms zh parity（zh LM trivial；zh CTC 需選模型或明確 EN-only scope）
- [ ] **C2.5** Registry hygiene：X-LANCE demote/implement、Dyn Vocab attribution 驗證、
      Le-2021 code note 修正（fbai-speech `is21_deep_bias` 存在）

### C3. Novelty caveats 落地（paper framing，`docs/NOVELTY_VERIFICATION.md` §6）
- [ ] **C3.1** 必引＋必 differentiate 四條：Kwok 2025（kwok25b，P_igen fixed-0.5，FAR/TAR 是
      diagnostic 非 operating-point contract）、Alexandridis 2023（gated contextual adapters，
      frame-level 未校準「probability of biasing necessary」）、One Gate Two Channels
      （arXiv:2612.26099，operating-point discipline 但 explicitly no calibration）、
      KWS FA-operating-point line（Kumar 2020、MACR IS 2026、MALEFA、LLM-Synth4KWS）
- [ ] **C3.2** 「probabilistic guarantee」措辭 → 「**calibrated empirical false-accept control**」
      （除非走 C3.4 LTT/CRC）；report 阈值 rank-rule overshoot limitation（WS7：N=1000 分數饱和
      tie mass 1.33% > 1% target）
- [ ] **C3.3** P-c framing：說「calibrated verification gate on JEPA representations」——
      **残差是 design motivation + ablated component，不是 empirically active signal**
      （我們自己的 P4.2：残差 AUC 0.24–0.32 符號反轉、disc-head 0.981–0.992  carries precision）
      ——不過度 claim JEPA residual
- [ ] **C3.4**（stretch）LTT/CRC conformal threshold selection：给「guarantee」措辭真正的
      distribution-free backing（exchangeability 假設下；ICLR 2026 LTT-GER 先例——reviewer 會問）

### C4. Whisper 適配結果的論文角色
- [ ] **C4.1** 入 deviation/ablation 節：learned-space（~1.3–2.8k 詞）vs web-scale adapter 幾何
      的对照——EN inert / zh converts 的 root-cause 證據，directly motivate WS-A

---

## 6. GPU 并行化計畫（GPU0 + GPU1）

| 資源 | 用途 | 紀律 |
|---|---|---|
| **GPU1**（RTX PRO 6000, 95GB） | 主力：WS-A 訓練/评估、WS-B 骨幹實驗 | 現行纪律不变（`CUDA_VISIBLE_DEVICES=1`） |
| **GPU0**（他人 Qwen4 serve，33–59GB 浮動） | **谨慎**：仅 serve guard 监控下、free VRAM 餘裕足夠時跑輕量 eval/inference | 复用 `experiments/ws3_gpu0_serve_guard.py`（pause/resume 机制已验证：WS3 期间 serve 全程未受扰）；launch 前 nvidia-smi 检查；**绝不动 serve** |

**VRAM 预算（估算，runtime 以 nvidia-smi 实测为准——不写死数字进论文）**：
- FireRedASR-AED-L（1.1B fp16）：~3–4GB ＋ features
- FireRedASR-LLM-L（Qwen2-7B fp16 ~15–16GB ＋ encoder 710M ~2GB ＋ KV cache）：~20GB 級
- OSUM（Whisper-large encoder + Qwen2-LLM）：~18–22GB 級（估算）
- Kimi-Audio-7B：~16–18GB 級（估算）
- JEPA encoder（~57M）＋ disc head：可忽略；Whisper-large-v3：~4–6GB
- AFG/JEPA module 訓練（frozen backbone + 小 module）：backbone 推理显存 + module 訓練開銷

**并行策略**：WS-A（FireRedASR 训练/评估）住 GPU1；WS-C relabel（C1/C3/C4）纯 CPU 立即做；
WS-B 整合开发 CPU-first、实验错峰上 GPU；GPU0 只跑 guard 下的 eval 類工作负载。

---

## 7. 成功標準（開跑前寫死、可證偽）

**WS-A（忠实複現）**：
1. faithful pipeline 在 FireRedASR 上 end-to-end 跑通（paper-scale 訓練資料、held-out 评估、
   train/test 分离断言通過）；
2. **方向性複現**：held-out（disjoint）詞上 hotword recall 相对 no_gate 有增益 ＋ FA suppression
   （anti-FA ≈ 0，gate+mask as designed）；
3. web-scale adapter 幾何的 retrieval recall@5（unseen e2e words）**显著优于** Whisper 適配的
   learned-space 基线（0.35 EN / 0.77 zh）——若不然，如實記錄為更深發現；
4. **不要求**與論文表格数字 parity（協議不同）——方向＋机制 diagnostic 即達標。

**WS-B（多骨幹通用性）**：
5. JEPA-Bias 闸在 **≥2 個新骨幹**（FireRedASR ＋ OSUM/Kimi 其一）上維持 precision 优势
   （FPR@95%TPR −30% 或 AUC +0.05 vs CAR-style、ECE<0.05——沿用 v2 core 判據）
   → versatility claim 成立；
6. 某骨幹 transfer 失敗 → boundary result 如實入論文（不算 fail，算 scope）。

**WS-C（补充）**：
7. P0 relabel 在 paper draft 前全部完成；所有 claim scope 与 audit verdict 一致；
8. novelty 四條必引全部進 related work，「guarantee」措辭按 C3.2 处理。

---

## 8. 時程與里程碑（压缩，使用者時間有限）

| 里程碑 | 內容 | 依赖 |
|---|---|---|
| **M-A0** ✅ | 可行性驗證＋資產清單（本計畫 §2） | — |
| **M-A1/A2**（先行） | 骨幹權重下载＋smoke；KeSpeech agreement＋整合；speaker-overlap 掃描 | A2.1 可能需 user |
| **M-A3/A4** | FireRedASR 忠实訓練＋held-out 评估（AED-L→LLM-L）；3 seeds；诊断链 | M-A1/A2 |
| **M-A5** | OSUM＋Kimi-Audio 重复 | M-A3/A4 跑通 |
| **M-B1–B4** | 注入層適配→JEPA gate × 各骨幹→versatility 證據表 | M-A4 协议就緒 |
| **M-C1**（立即，CPU） | P0 relabel＋novelty 措辭落地＋Whisper 適配 reframe | — |
| **M-C2**（资源允许时） | P1 強化＋LTT/CRC stretch | — |

---

## 9. 風險與備案

| # | 風險 | 備案 |
|---|---|---|
| R1 | **KeSpeech usage agreement 阻塞**（需真人同意？） | ask user；過渡方案：AISHELL-1 only（178h，遠低於 paper scale——記錄為 deviation，WS-A 结论降级为 preliminary） |
| R2 | GPU0 serve 冲突 | serve guard（已验证机制）＋ GPU1-only fallback；本任务本身 CPU-only |
| R3 | FireRedASR-LLM 显存/依赖（Qwen2-7B） | AED-L 先行（1.1B）；LLM-L 排后 |
| R4 | OSUM/Kimi 整合工作量（tokenizer/注入路径差异） | minimum viable versatility = FireRedASR + Whisper（2 骨幹）；OSUM/Kimi 为 stretch，如实标注覆盖度 |
| R5 | τ/adapter frame 單位逐骨幹不可直接搬 | per-backbone recalibration＋記錄 deviation（Whisper 適配已有先例：τ=3→10/12） |
| R6 | 論文超參（α=0.4、K=5）在我們协议下需調 | val 上 grid、記錄 selection 協議；忠实起点照報 |
| R7 | web-scale 幾何對我們詞表域不 transfer（retr@5 仍差） | 如實記錄＝比資料規模限制更深發現；WS-B 不受影响（JEPA gate 不依赖骨幹幾何） |

---

## 10. 诚实账本（completed vs planned，2026-12-24）

**已完成**：可行性驗證（§2 全表）；AISHELL-1 资产＋zh 熱詞表；AFG-Bias→Whisper 適配
（完成→被取代→保留為 deviation/ablation）；novelty verification（63099a4）；baseline audit
（25a5cd0）；JEPA-Bias 核心实验（WS1/WS3/WS4——有效）；本计划＋proposal v2.2。

**计划中（未做，checkbox 见上）**：WS-A 全部实跑；WS-B 全部；WS-C P0/P1；KeSpeech 下载。

**红线**：不 fabricate 数字/引用；論文自報数字（AFG-Bias −51.0%/−74.1%、OSUM 50.5K hr 等）永不进
我们的结果表（Tier-3 discipline）；对手协议数字与本计划结果分表呈现。

---

*V2.2 Pivot Experiment Plan｜2026-12-24｜docs-only 任務（CPU）；experiments/ 由并发 subagent 管理*