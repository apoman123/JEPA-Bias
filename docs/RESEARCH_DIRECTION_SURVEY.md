# Contextual Biasing ASR × JEPA：深度文献Survey 與研究方向報告

> **日期**: 2026-12-22 ・ **目的**: 回應使用者——停止「一昧結合 LLM」，深度 survey contextual biasing ASR 領域、比較所有 works（含 SOTA）優缺點、找出領域真正待解問題、據此提出結合 JEPA 的解決方案、指明研究方向。
> **證據基礎**: 文獻（arXiv/ISCA/ACL，2019–2026）+ 本專案實測（Mode A/B、expB、RC1 診斷、context 實驗）交叉驗證。所有文獻出處经检索确认；无法确认的明确标注。

---

## 0. Executive Summary（TL;DR）

1. **領域瓶頸已從 recall 轉移到 precision**，但**當今所有 gating/驗證機制全是 heuristics**（entropy 閾值、BCE gate、spotter score、cosine 比對）——**沒有一個是校準的、給出 false-accept 概率控制的**。這是最大、最一致的 gap。
2. **「一昧結合 LLM/SpeechLLM」是當前熱潮但有結構性問題**：prompt 幻覺、scale collapse、計算成本、世界知識與聲學證據脫節。ContextASR-Bench 顯示 LALM 強但 hallucinate；AFG-Bias/JELAR 都在用「聲學接地」抑制幻覺。
3. **JEPA 的誠實定位**：
   - ✅ **真正優勢**＝①校準式預測驗證（presence gating，本專案實測 Mode A 0.74–0.98 有效）②幻覺抑制（JELAR：JEPA 聲學表征抑制 LLM 幻覺）③模糊性保留（S-JEPA 軟目標不坍縮同音模糊）④數據效率。
   - ❌ **根本限制**＝fine-grained 語音判别弱（Audio-JEPA 自认 weakest on keyword spotting/speaker verification）→ **near-miss/homophone 聲學消歧 JEPA 做不到**（本專案 RC1 實測確認）；scale 應用 retrieval（非 JEPA 擅場）。
4. **方向建議**：把研究從「結合 LLM」**重新定位為「JEPA 校準式預測驗證器做 precision-gated contextual biasing」**——JEPA 當主角（給領域缺的概率原理 + false-accept 控制 + 聲學接地抑幻覺），而非 blind LLM 結合。near-miss（RC1）+ scale 誠實劃為邊界/負面結果（analysis 貢獻）。

---

## 1. 領域全景：五條路線分類

### 路線 A — Decoding-time / shallow fusion / trie（inference-based，不重訓）
| 工作 | 出處 | 機制 | 優點 | 缺點 |
|------|------|------|------|------|
| Shallow Fusion | Zhao 2019 (Interspeech) | 解碼時對含 bias 詞的 hypothesis 加分 | 簡單、模組化、任何 ASR 可用 | 無法區分短語概率；over-biasing  degrade 普通詞；anti-context 差 |
| Trie-based CB + selective | Harding 2023 (Interspeech) | trie + 歸一化 + adapter + selective biasing |  practically eliminate over-biasing；大 catalogue 穩健 | 需訓練 adapter；trie 構建成本 |
| TurboBias / GPU-PB | arXiv 2508.07014 (NeMo) | GPU 加速 phrase-boosting tree | 通用（CTC/Transducer/AED）；20K 詞僅 2-5%  slowdown | 大列表 false-accept 上升（F-score 81→78 @20K） |
| UGPCB | Interspeech 2026 | entropy-driven gating + Grapheme-Phoneme Contrastive Penalty | training-free；F1 90.81%；抗 1000 distractors | gating 是 entropy heuristic（非校準）；phonetic 匹配引入 homophone 風險 |
| Zero-shot Trie Multi-Pronunciation | APSIPA 2025 | TTS 合成多發音 variants + prefix-trie shallow fusion | zero-shot；B-WER −43/44% | 需 TTS；發音 variants 品質依赖 |
| K-step prediction Trie | arXiv 2509.09196 | reward revocation + K-step 預測 | 减少 overbiasing | beam search 成本 |

### 路線 B — Model-based / deep biasing（重訓/架構內建）
| 工作 | 出處 | 機制 | 優點 | 缺點 |
|------|------|------|------|------|
| CLAS + 變體 | (CLAS 系列) | contextual embedding 注入架构 | joint optimization | 需額外 encoder；attention 難 scale 到大列表 |
| Adaptive CATT (P-ED) | Xu 2023 (Interspeech) | predictor-based entity detector 動態开关 bias list | streaming；mitigates over-biasing 96.7% | detector 是 2-class 分類（非校準概率） |
| Context Bias Adaptive Model | Nat. Sci. Reports 2025 | 動態評估 bias 詞 presence、只在下才启动 bias layer | 减少 adverse effects + 計算成本 | presence 評估非校準 |
| LLM-HB | Interspeech 2026 | language-aware LLM-guided hotword biasing (code-switching) | LoRA + 輔助語言 head | LLM 结合（幻覺風險） |
| Keyword-Aware Cost | Kwok 2025 (Interspeech) | 合成數據 + keyword-aware cost；FAR/TAR 分析 | 显式 FAR/TAR 分析 | 需重訓 |
| Neural biasing score | arXiv 2510.23849 | attention biasing decoder 给候选打分 → filter + shallow fusion bonus | 模組化、可與其他方法疊加 | per-token discriminative（非校準） |

### 路線 C — Retrieval-based（冲規模，當前 SOTA 方向）
| 工作 | 出處 | 機制 | 優點 | 缺點 |
|------|------|------|------|------|
| **BR-ASR** | Interspeech 2025 | speech-and-bias contrastive retrieval + curriculum (homophone) | **SOTA B-WER 2.8/7.1% @2000 詞**；200k 規模；45% rel. 改善 | retrieval 需訓練；homophone 靠 curriculum（非根治） |
| RECAST | EMNLP 2025 Findings | decoder-state keyword spotting retrieval | 4000 詞；entity WER −54.3%；language-agnostic | 需 retriever 訓練 |
| GLCLAP+GRPO | arXiv 2512.21828 (Alibaba) | GLCLAP contrastive retrieval + LLM-ASR GRPO (RL) | 大詞表；KER 降 + 句級保持 | top-k 大→distractor 干擾（top-2 最佳）；LLM 結合 |
| **AFG-Bias (CAR)** | Interspeech 2026 | Cross-Modal Acoustic Retrieval（滑窗 cosine）+ Acoustic-Fusion Gating（BCE gate + sparse mask） | plug-and-play、LLM 凍結；CER −74.1%；**聲學接地抑幻覺** | **gating 是 BCE heuristic（非校準概率）**；CAR 是 cosine 比對（本專案已重現為基線） |
| CTC-WS | Andrusenko 2024 (Interspeech) | CTC-based word spotter（快速候選）| 快速；false-accept 处理（cloud→cuda） | spotter score 非校準 |
| WCTC-Biasing | arXiv 2506.01263 | retraining-free wildcard CTC KWS + inter-layer biasing | retraining-free | — |

### 路線 D — SpeechLLM / LLM 結合（當前熱潮，使用者要求警惕）
| 工作 | 出處 | 機制 | 優點 | 缺點（結構性） |
|------|------|------|------|------|
| GLCLAP+GRPO / BR-ASR / LLM-HB | 見上 | LLM-ASR + biasing | 世界知識強（ContextASR-Bench: LALM >> 傳統 ASR） | **prompt 幻覺、scale collapse、計算成本、聲學證據脫節** |
| Think Before You Transcribe | arXiv 2610.26986 | context-steered reasoning for hotword ASR | reasoning 導向 | reasoning 幻覺風險 |
| Multilevel contextual prompting | SpeechScience 2026 | discourse history + hotword 統一 prompt | 對話級 context | prompt 幻覺 |
| PRIME | ASRU 2025 | prompting strategies for biasing | — | prompt 依赖 |
| **ContextASR-Bench** | arXiv 2507.05727 | 40k entries/300k NE/10 domains benchmark | 顯示 LALM 強 | **LALM hallucinate；NE-FNR 仍 >40%（SOTA ASR）** |

### 路線 E — 評測 / benchmark
| 工作 | 出處 | 貢獻 |
|------|------|------|
| cbias | arXiv 2612.12661 | 統一 toolkit（shallow fusion/deep biasing/post-correction），可復現比較 |
| ContextASR-Bench | arXiv 2507.05727 | NE-WER/NE-FNR；contextless/coarse/fine 三模式 |
| HearInContext | arXiv 2609.18680 (OPPO) | **implicit context benchmark（homophone 為核心）**；「給詞 vs 從上下文推斷是兩個不同挑戰」；fine-tune Qwen3-ASR implicit recall +11.4pp |

### JEPA 語音/音頻表征（對照組）
| 工作 | 出處 | 機制 | 優點 | **限制（對 biasing 關鍵）** |
|------|------|------|------|------|
| Audio-JEPA | arXiv 2507.02915 (ICME 2025) | mel-patch JEPA、預測 masked latent | 數據效率（1/5 數據追平 wav2vec2） | **weakest on fine-grained speech（keyword spotting、speaker verification）；embedding 非線性可分** |
| **S-JEPA** | arXiv 2606.19398 | 軟聚類錨點（GMM posteriors via KL） | **保留聲學模糊（雙峰 entropy 实证）**；sub-90M Pareto；最低 WER(sub-90M) | 模糊性保留≠能消歧（RC1） |
| WavJEPA | arXiv 2509.23238 | waveform JEPA、語意學習 | 抗噪/ reverberation；勝時域 foundation models | — |
| JEPA as Neural Tokenizer | arXiv 2512.07168 (NeurIPS 2025 UniReps) | JEPA+DAAM tokenization（2.5Hz） | 壓縮、LM-friendly | — |
| **JELAR** | arXiv 2609.34407 | JEPA 表征監督 LALM 潛在推理 | **「文字 CoT 缺乏聲學證據、引入幻覺」→ JEPA 聲學表征抑制幻覺** | 訓練期監督（非解碼時驗證） |

---

## 2. 領域真正待解決的問題（Gaps）

按重要性 + 一致性排序（多條路線都承認但未根治）：

**G1. Precision / false-accept / over-biasing（公認瓶頸，最大 gap）**
- 領域瓶頸已從 recall 轉到 precision（AFG-Bias、UGPCB、HearInContext、cbias 都强调）。
- **現狀全部是 heuristic gating**：UGPCB=entropy 閾值、AFG-Bias=BCE gate、Adaptive CATT=2-class detector、CTC-WS=spotter score、Harding=selective 規則。
- **沒有一個是校準的（calibrated）、給出 false-accept 概率控制的**。Kwok 2025 显式做 FAR/TAR 但仍是分類邊界（0.5），非概率校準。
- → **這是 JEPA 最該切入的 gap**（見 §4）。

**G2. Homophone / near-miss 消歧（聲學等價詞）**
- UGPCB（homophone misclassification→pinyin matching）、BR-ASR（homophone curriculum）、CTC-WS（cloud→cuda false accept）、HearInContext（homophone benchmark）。
- **本專案 RC1 實測確認**：聲學等價的 ed-1/ed-2 near-miss，S-JEPA 表征分不开（expB：pv-nearmiss 0.525、l_disc 平台）。Audio-JEPA 也自认 fine-grained speech 弱。
- HearInContext 關鍵洞察：**「給詞（explicit biasing）vs 從上下文推斷（implicit context）是兩個不同挑戰」**——implicit context（語意）能帮 homophone（+11.4pp），但需 informative context。
- → **聲學無法根治（RC1）；需語言/語意 context，且 context 必須 informative**（本專案 random-background insertion 不携带 hotword 語意→cloze LM chance，实測确认）。

**G3. SpeechLLM 幻覺 vs 聲學接地**
- ContextASR-Bench：LALM 世界知識強但 hallucinate；NE-FNR 仍 >40%。
- AFG-Bias「grounding in acoustic evidence」、JELAR「JEPA 聲學表征抑制幻覺」都在 address。
- → **聲學接地（acoustic grounding）是抑幻覺的關鍵——JEPA 可作為接地/驗證組件**。

**G4. Scale（大 bias 列表）**
- BR-ASR（200k）、RECAST（4000）、TurboBias（20K）、AFG-Bias（CAR retrieval）。**retrieval 是規模化方向**。
- → 非 JEPA 擅場（JEPA 不解決 retrieval/scale）。

**G5. 評測 / 可復現性**
- cbias、ContextASR-Bench、HearInContext。領域缺標準化評測（本專案 condition-aligned 協議对应）。

---

## 3. JEPA 適配性分析：哪里能用、哪里不能用（誠實）

### ✅ JEPA 真正能幫的（對應 gap）
| JEPA 能力 | 對應 gap | 證據 |
|-----------|---------|------|
| **校準式預測驗證**（prediction residual → 校準 presence 概率） | **G1 precision/false-accept** | 本專案 Mode A 實測 0.74–0.98 有效；JEPA residual 天然可校準成概率（isotonic/Platt）→ false-accept 率控制 |
| **聲學接地抑幻覺** | **G3 SpeechLLM 幻覺** | JELAR（JEPA 表征抑制 LLM 幻覺）；AFG-Bias 聲學接地 |
| **模糊性保留**（軟目標不坍縮同音） | G2 相关（保留而非强行拉開） | S-JEPA 雙峰 entropy 实证 |
| **數據效率** | 低資源 biasing | Audio-JEPA 1/5 數據 |

### ❌ JEPA 做不到的（誠實邊界）
| 限制 | 對應 gap | 證據 |
|------|---------|------|
| **fine-grained 語音判别弱** → near-miss/homophone 聲學消歧不行 | **G2** | Audio-JEPA 自认 weakest on keyword spotting；本專案 RC1（expB pv-nearmiss 0.525、l_disc 平台 0.56） |
| **不解決 scale/retrieval** | G4 | retrieval（BR-ASR 等）是規模化方向，JEPA 非擅場 |
| 模糊性保留 ≠ 能消歧 | G2 | S-JEPA 保留模糊，但消歧需非聲學資訊 |

---

## 4. 結合 JEPA 的解決方案（根據 problem 提出）

### 方案 1（主軸）：校準式預測驗證閘 — 解 G1（precision/false-accept）
- **問題**：領域 gating 全 heuristic、無校準、無 false-accept 概率保證。
- **JEPA 解法**：JEPA 條件式預測殘差（「假設候選詞在場，給定上下文，其 latent 應該長什麼樣」）→ **校準成 P(在場) 概率** → precision-gated biasing（目標 false-accept 率下運行）。
- **novelty**：領域首次「校準式預測驗證」gate（vs AFG-Bias BCE gate / UGPCB entropy gate / CATT detector 的 heuristic）。給 biasing 門控缺的**概率原理 + false-accept 控制**。
- **實測支撐**：Mode A presence 0.74–0.98（utt-gate AUC 0.9877）；校準基建（isotonic/Platt）已有。
- **定位**：precision 軸（領域公認瓶頸），與 retrieval/scale 軸互补。

### 方案 2（結合點，非 blind LLM）：JEPA 聲學接地抑幻覺 — 解 G3
- **問題**：SpeechLLM biasing 強但幻覺（prompt injection、scale collapse）。
- **JEPA 解法**：JEPA 預測驗證作為**聲學證據接地組件**——biasing 注入前經 JEPA 聲學驗證（「 acoustic evidence 解釋了這個 hotword 嗎」），抑制 LLM 幻覺 hotword。
- **關鍵區別**：**JEPA 是主角（接地/驗證器），LLM 是被接地的對象**——不是「一昧結合 LLM」，而是「用 JEPA 聲學接地讓 LLM biasing 可靠」。呼應 JELAR（JEPA 抑制幻覺）+ AFG-Bias（聲學接地）。
- ⚠️ 這條涉及 LLM——若使用者坚持完全不碰 LLM，可只做方案 1 + 方案 3。

### 方案 3（誠實邊界/負面結果）：near-miss 聲學消歧 — G2 划為邊界
- **問題**：homophone/near-miss 聲學等價詞消歧。
- **誠實結論**：**聲學无法根治（RC1，JEPA fine-grained 弱）**。需 informative 語言 context（HearInContext：implicit context +11.4pp），但：
  - 本專案 random-background insertion **不携带 hotword 語意** → cloze LM chance（实測）、phonesim 是唯一 usable utterance-internal signal。
  - counterfactual 結構（b12）在語言域 work（near-miss 消歧 0.454 vs 獨立 ≤0.129），但 injection-level 0.454<0.5（S2 FAIL）。
- **作為貢獻**：rigorous 負面結果 + 完整診斷鏈（RC1 五重證據）+ 「聲學模糊、語言消歧」的**严谨邊界 delineation**（context-informative 時成立、random-bg insertion 時信息論為空）。這是 ACL analysis 貢獻，不是失敗。
- **潜在延伸（若要走 context 路）**：設計 **informative-context** 協議（sentence where homophone is disambiguated by meaning，呼應 HearInContext）——但這是 protocol 改進 + 偏 LLM/context，JEPA 角色仍有限（聲學 presence，非消歧）。

### 不建議做的（誠實）
- ❌ **blind LLM/SpeechLLM 結合**（路線 D 的幻覺/scale collapse/成本問題；且非 JEPA 核心優勢）。
- ❌ **near-miss 聲學消歧**（RC1 封死，JEPA fine-grained 弱）。
- ❌ **scale/retrieval 为主軸**（BR-ASR 等已 SOTA，JEPA 非擅場，紅海）。

---

## 5. 方向建議（往哪個方向做）

### 主軸推薦：「JEPA 校準式預測驗證器做 precision-gated contextual biasing」
- **核心敘事**：domain 瓶頸是 precision/false-accept，但所有 gating 是 heuristic、無概率原理。PreVer-Bias 用 **JEPA 條件式預測殘差 → 校準 presence 概率 → precision-gated biasing**，給領域缺的**校準 + false-accept 控制 + 聲學接地**。
- **JEPA 是主角**（校準驗證器/聲學接地），**不是 blind LLM 結合**。
- **實測支撐**：Mode A 0.74–0.98、utt-gate AUC 0.9877、校準基建已有。
- **analysis 貢獻**：Mode B 負面結果（near-miss 聲學不可消歧，RC1 五重證據）+「聲學模糊、語言消歧」严谨邊界。

### 可選延伸（依使用者偏好）
- **若接受有限 LLM 結合**：方案 2（JEPA 聲學接地抑 SpeechLLM 幻覺）——JEPA 當接地組件、LLM 是被接地對象（呼應 JELAR/AFG-Bias）。
- **若坚持純 JEPA**：只做方案 1 + 方案 3（boundary）。

### 誠實定位（報告必须白紙黑字）
- precision 軸（vs retrieval/scale 軸）——與 BR-ASR 等 SOTA 互补而非正面竞争。
- near-miss（RC1）+ scale 是邊界，不是失敗——rigorous delineation 入論文。
- 文獻數字（BR-ASR B-WER 2.8% 等）與本專案協議不可直接比——comparability caveats。

---

## 6. 與本專案已有工作的銜接（不浪費）

| 已有 | 在新方向的角色 |
|------|---------------|
| Mode A presence 闸（0.74–0.98、校準） | **主軸核心**（校準式預測驗證）——直接可用 |
| Mode B 負面結果 + RC1 五重診斷 | **analysis 貢獻**（near-miss 邊界）——rigorous 入論文 |
| expB / context 實驗（cloze chance、counterfactual b12） | **邊界證據**（語言消歧的严谨 delineation） |
| CAR 基線（AFG-Bias 重現） | **對比基線**（precision 軸 vs CAR cosine） |
| E2E 協議修復（b_tokens>0）、校準基建 | **實驗基建**——直接复用 |
| ~~一昧 LLM 結合、context features 堆叠~~ | **降級/停**（非主軸） |

---

## 7. 給使用者的決策點

1. **主軸確認**：是否同意「JEPA 校準式預測驗證器做 precision-gated biasing」為主軸（JEPA 當主角、非 blind LLM）？
2. **LLM 结合度**：方案 2（JEPA 聲學接地抑 SpeechLLM 幻覺）要不要做？還是坚持純 JEPA（方案 1+3）？
3. **near-miss 邊界**：是否同意把 RC1 + context 實驗作為 rigorous 負面/邊界結果入論文（而非继续追求 acoustic 消歧）？
4. **評測協議**：是否用 cbias / ContextASR-Bench / HearInContext 對齊評測（增强可復現性 + reviewer 接受度）？

---

## 附：文獻出處（检索确认，2026-12-22）
- UGPCB: Interspeech 2026 (isca-archive.org/interspeech_2026, hou26) ・ BR-ASR: Interspeech 2025 (gong25) ・ AFG-Bias: Interspeech 2026 (wu26i, 10.21437/Interspeech.2026-2029) ・ RECAST: EMNLP 2025 Findings (2025.findings-emnlp.203) ・ GLCLAP+GRPO: arXiv 2512.21828 ・ TurboBias: arXiv 2508.07014 ・ CTC-WS: Interspeech 2024 (andrusenko24) ・ WCTC-Biasing: arXiv 2506.01263 ・ Harding trie: Interspeech 2023 (harding23) ・ Adaptive CATT: Interspeech 2023 (xu23d) ・ Context Bias Adaptive: Nat. Sci. Reports s41598-025-12121-4 ・ LLM-HB: Interspeech 2026 (he26c) ・ Keyword-Aware Cost: Interspeech 2025 (kwok25b) ・ Neural biasing score: arXiv 2510.23849 ・ Lightweight Prompt Biasing: arXiv 2506.06252 ・ Zero-shot Trie Multi-Pron: APSIPA 2025 P514 ・ K-step Trie: arXiv 2509.09196 ・ Shallow Fusion: Interspeech 2019 (zhao19d) ・ Fast Unsupervised CB: arXiv 2005.01677
- HearInContext: arXiv 2609.18680 ・ ContextASR-Bench: arXiv 2507.05727 ・ cbias: arXiv 2612.12661 ・ Think Before You Transcribe: arXiv 2610.26986 ・ PRIME: ASRU 2025 (10.1109/asru65441.2025.11434592) ・ Multilevel contextual prompting: SpeechScience S0167639326001068
- Audio-JEPA: arXiv 2507.02915 (ICME 2025) ・ S-JEPA: arXiv 2606.19398 ・ WavJEPA: arXiv 2509.23238 ・ JEPA Neural Tokenizer: arXiv 2512.07168 (NeurIPS 2025 UniReps) ・ JELAR: arXiv 2609.34407
- ⚠️ 部分 2026 出處（Interspeech 2026、arXiv 26xx.xxxxx）為检索所得；投稿前需逐篇 arXiv/ISCA 二次确认（尤其 arXiv ID 格式 26xx 為 2026-12 =new）。