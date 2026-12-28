# 論文提案：JEPA-Bias
## JEPA 條件式潛在預測驗證器，用於精確門控（precision-gated）的 Contextual Biasing ASR

| | |
|---|---|
| **提案日期** | 2026-12-20 |
| **版本** | v2.3（**Bilingual scope 修正 2026-12-24**：使用者在 v2.2 pivot（bda740b）後兩度修正實驗設計——① 「**我們的datasets也要一起比較**」：比較必須涵蓋我們的資料集一起（英文 LibriSpeech rare5k＋中文 AISHELL-1，bilingual），不是只有中文；② 「**AFG-Bias's method should be transferable to English——the same setup trained in English is feasible**」：AFG-Bias 的方法（CAR＋gating＋sparse-mask logits fusion）是 **language-agnostic** 的，同一套 recipe 用英文資料訓練就是可行的 EN 複現。**前版 v2.2 的「忠实複現在中文 AISHELL-1 only；AFG-Bias 是 Mandarin 方法；EN=OOD caveat、EN 側由 JEPA-Bias 覆蓋」假設 WRONG、SUPERSEDED**。修正後設計＝**雙語對稱複现（symmetric bilingual reproduction）**：zh track（AISHELL-1＋KeSpeech per paper 訓練→我們的 AISHELL-1 held-out 評估）＋ en track（**同一 recipe** 在英文資料訓練——LibriSpeech 或更大英文語料＋英文熱詞、English-capable backbone→我們的 LibriSpeech rare5k held-out 評估）；JEPA-Bias（bilingual＋multi-backbone FireRedASR/OSUM/Kimi/Whisper）＋baselines 在**兩個資料集上一起比較**（同一張 headline 比較表）。**複現 code resume point（commit 761c243，stalled subagents 的產物 preserved）**：zh——`afgbias_firered.py`＋`run_afgbias_firered.py`（20 unit tests 通過；carprobe 早期訊號：native FireRedASR adapter 空間、frozen backbone、NO training，retrieval@5=**0.950**、pairwise AUC=**0.971**（frozen-backbone retrieval 探針數字、非端到端結果），τ=3，SeACo Dev）；en——`afgbias_en.py`＋`run_afgbias_en.py`＋`afgbias_en_verify.py`（rare-domain ~4.7k 詞訓練池 builder＋cache/trainproj/taucal/trainmod/alpha stages；EN-scale smoke feature cache 8/80 中斷點）。KeSpeech 取得性实查（resume subagent）：本 server 無法拉取（Baidu Pan behind agreement；HF mirrors 僅 test-split）→ zh fallback AISHELL-1 TRAIN only（~150h ≈ paper 9%）＝deviation #1 如實標記。執行細節見 `docs/V2_2_PIVOT_EXPERIMENT_PLAN.md` §0.3/§3（A4.4 bilingual 比較表、A5 en track）。前版 v2.2（**Pivot 2026-12-24**：使用者指示「我犯了個錯」——把 AFG-Bias 適配到 Whisper 的決定是錯的。① **忠实 AFG-Bias 複現**（headline baseline 换人）：原骨幹 FireRedASR/OSUM/Kimi-Audio＋web-scale 訓練 AISHELL-1+KeSpeech（≈1720h＝論文訓練規模），在我們的 zh 資料集上跑（AISHELL-1 held-out test、train/test 分离＋speaker-overlap 掃描）——取代 Whisper 適配作忠实基线；Whisper 適配（commits 8f81cdb..bf802d4）**保留為 documented deviation/ablation**（learned cross-modal space 的資料規模限制證據：EN retrieval retr@5 0.35 / zh 0.77 → EN recall-inert，root cause 见 `docs/AFG_BIAS_WHISPER_ADAPTATION.md` §8）；② **新貢獻：JEPA-Bias 多骨幹通用性**——「One calibrated gate, N frozen backbones」（FireRedASR/OSUM/Kimi/Whisper），闸本体 backbone-agnostic，跨骨幹 precision/false-accept 一致性＝versatility 證據表；③ **baseline audit claim rescopes**（`docs/BASELINE_FAITHFULNESS_AUDIT.md`，25a5cd0）：CAR arm＝strawman as AFG-Bias representative → relabel「CAR-style heuristic gate (AFG-Bias-inspired)」、恢复「vs AFG-Bias」措辭前必须先完成忠实複現；ctc_ws_gate/lm_shallow_fusion＝mechanism sound but mislabeled（照 audit 改名＋scope）；JEPA-Bias 自身實驗全部有效（disc-head gate 獨立於 strawman）；④ **novelty 驗證落地**（`docs/NOVELTY_VERIFICATION.md`，63099a4）：verdict NOVEL-as-combination＋四條必引 differentiate（Kwok 2025、Alexandridis 2023、One Gate Two Channels、KWS FA-operating-point line）；「probabilistic guarantee」措辭→「calibrated empirical false-accept control」（除非加 LTT/CRC backing）；P-c framing＝calibrated gate on JEPA representations——残差是 design motivation 非 active signal（我們自己的 P4.2：disc-head 0.98+ carries precision、残差 0.24–0.32 符號反轉）；⑤ 實驗計畫修訂：`docs/V2_2_PIVOT_EXPERIMENT_PLAN.md`（WS-A 忠实複現／WS-B 多骨幹通用性／WS-C 补充實驗；GPU0 serve-guard 下谨慎并行＋GPU1 主力）。前版 v2.1（完整實驗計畫整合 2026-12-22：應使用者要求，實驗設計扩展為完整計畫——`docs/V2_FULL_EXPERIMENT_PROGRAM.md`（WS1–WS6）：① 多 SOTA 同基準比較（3 層可比性：Tier1 統一 harness 重跑／Tier2 AFG-Bias CAR 條件對齊／Tier3 文獻单独表+caveats）；② bilingual 英文（LibriSpeech rare5k）+ 簡體中文（AISHELL-1，AFG-Bias 同款設定）；③ scaling laws **規模從小做大（9.75h→116h→960h）、最終最大點 = 1k hr data**（§6.7 重構為 v2.0 校準闸 scaling law，Mode B 保留為 RC1 邊界）；④ 完整評測 suite（WER/B-WER/U-WER/anti-context/recall/F1/KER + precision false-accept/FPR@95%TPR/ECE）；⑤ tables/figures + 報告。前版 v2.0（方向重新錨定＋實測整合 2026-12-22：經深度 survey（`docs/RESEARCH_DIRECTION_SURVEY.md`）+ 使用者決策，**重新錨定回 proposal 核心主軸**——「JEPA 校準式預測驗證器做 precision-gated contextual biasing，**加在 SOTA biasing（AFG-Bias 式 CAR retrieval + plug-in 整合）之上**、專攻全場用 heuristic 處理的 **precision/false-accept 瓶頸**（給領域缺的概率原理 + false-accept 率控制）；不重造 recall/retrieval 紅海（BR-ASR/RECAST 已 SOTA）」。v1.5–v1.8 的 Mode B/LM 消歧插曲列為 rigorous 負面/邊界結果（RC1：聲學近錯詞消歧不可行，expB 決定性：pv-nearmiss 0.525、l_disc 平台 0.56）。**實測整合**：Mode A presence 闸有效（disc head present-vs-absent 0.744、utt-gate AUC 0.9877、TPR 0.815–0.90 @ 1% FPR）、CAR 基線已重現（AFG-Bias-style）、E2E 協議修復（b_tokens>0）、校準基建（isotonic/Platt + target-FPR）就緒。前版 v1.8（上下文特徵升级 2026-12-22：查實 pivot「LM/上下文消歧」實作是 phoneme 編輯距離 heuristic（`pivot_protocol.py` `phonesim`/`first_pass_confirmation`）——phonetic 相似分不开 phonetically 等價的近錯詞（掉進 RC1 同坑），hybrid recall 因此掉到 0.12–0.13（gate-only b3u_modea_utt 0.23–0.31）；升级為**真語言/語意上下文特徵**：① linguistic context window（first-pass transcript 插入點週邊 ±K 詞）、② 真 LM 語境適當性分數（pretrained LM，取代 phonesim）、③ 聲學闸×LM 語境融合；新增 near-miss 消歧评测任务；完整实验（E2E＋near-miss＋ablations＋3 seeds＋SOTA）。前版 v1.7（pivot 定案＋expB 決定性診斷 2026-12-22：expB（真 w′-inserted 音訊訓練判別頭、1000 near-miss 負例、零 gate leakage）確認 RC1 根本限制——proper 数据下 pv-nearmiss 仅 0.525、l_disc 平台 0.56（chance 0.693）、表征無分離 w/w′ 的聲學信號，Mode B 声学近错词判别确定走死（五重证据）；pivot 定案为主轴（option A）：Mode A presence 闸（校準、0.74 阳性）＋LM/上下文消歧＋hybrid biasing；E2E Whisper biasing vs SOTA-style baselines（同协议、修 b_tokens=0 bug）、tables+figures 呈现。前版 v1.6（Mode B 根因診斷＋Phase 1 系統性改进 2026-12-22：① 五組診斷（D1–D4 + ED-sweep）定論根因——RC1 聲學等價＋encoder 解析度不足（z_W linear probe 僅 0.54–0.58）、RC2 殘差整窗稀釋（残差差 ~0.03、噪声 std 0.27、ed-1 反向）、RC3 噪声淹没（separation 0.058σ）、CED 与计分脱钩、训练丢弃 578 负例；② Phase 1 四改进已 implement（config-gated、commit 66e7293）——负例纳入＋label-aware margin、判别式验证头（BCE）、音素对齐残差（分段 max pooling）、CED-to-score（s_contrast）；③ 根因诊断见 `docs/MODEB_DIAGNOSIS_AND_IMPROVEMENTS.md`、详细实验协议见 `docs/PHASE1_MODEB_EXPERIMENT_PLAN.md`；④ 验证 run 进行中（baseline／improved／improved+CED 并发）。前版 v1.5（實驗後更新 2026-12-22：① Gate 2 go/no-go 已執行——Mode B 未達 CAR+0.03（AUC 9.75h 0.527／116h 0.515、3-seed、§6.7 學習曲線證明 10.7× 規模無改善），觸發 §8 R1 備案；② 論文定位改為 Mode A presence 殘差偵測＋RQ3/RQ4 分析＋hybrid，Mode B 反事實差列為 rigorous 負面結果；③ 新增 §6.7 資料規模學習曲線；④ 投稿主線改 ACL（§10）。前版 v1.4：§4 方法細節＋圖 1–4） |
| **基礎** | Contextual Biasing ASR Survey v3（2026-12-14）§7 開放問題 P2/P3/P6/P9/P11 ＋ 2025–2026 JEPA 語音表徵學習進展 |
| **引用查證** | 所有文獻出處皆經 arXiv API / ISCA Archive / ACL Anthology 查證（2026-12-20）；v2.2 新增骨幹/資料集/novelty 必引出處经 GitHub/HF/arXiv/NeurIPS 查证（2026-12-24，見 `docs/NOVELTY_VERIFICATION.md` §10 與 §13 v2.2 新增節） |
| **狀態** | 提案待審；投稿前需確認各 venue CFP 截稿日 |

---

## 摘要（TL;DR）

把 contextual biasing 裡手工設計的「聲學證據門控」（AFG-Bias 的滑動窗餘弦比對、EHRA 的多閾值過濾、VISH 的 Viterbi 預篩）換成一個**學習式驗證器**：用 JEPA（Joint-Embedding Predictive Architecture）架構讓模型做**條件式潛在預測**——「假設某候選熱詞真的出現在這段音訊裡，給定上下文，它的潛在表徵應該長什麼樣」。

> **【C3.3 P-c framing 修正（2026-12-25，`docs/NOVELTY_VERIFICATION.md` §7.3）】** 論文措辭說「**calibrated verification gate on JEPA representations**」：JEPA 預測**殘差是 design motivation＋ablated component，不是 empirically active signal**——我們自己的 P4.2 消融顯示殘差分數弱且符號反轉（AUC 0.24–0.32）， carrying discrimination 的是 JEPA 表徵上的**判別頭（disc-head，AUC 0.981–0.992）**。殘差→校準成 P(在場) 的敘事保留為設計動機，但不得暗示殘差在做 work（否則被自己的消融推翻）。

- **為什麼是現在**：biasing 領域瓶頸已從 recall 轉移到 precision，但 2026 年所有前沿門控全是 heuristics、沒有概率原理；與此同時 JEPA 語音表徵學習在 2026 年成熟（軟接地防坍縮＋模糊性保留＋低算力配方，程式碼與 checkpoint 已公開）；而 **JEPA × contextual biasing 經檢索確認是完全空白的組合**（2026-12-20）。
- **核心 novelty**：首次把「預測式驗證（predictive verification）」引入 biasing——「何時該推、推多大力」從調 hyperparameter 變成可學習、可校準、可給出 false-accept 概率控制的決策問題；同時用 JEPA 的模糊性保留特性直接 attack 同音詞/相似短語混淆。
- **可行性**：base model 完全凍結（AFG-Bias 式 plug-and-play 整合路徑已被文獻驗證）；驗證器僅 ~50–100M 參數；訓練資料用成熟的 TTS 插入配方＋真實 false-accept 挖礦；單一實驗室運算量級可完成。
- **投稿主線**：ASRU 2027 → TASLP 期刊擴展；壓縮版可擲 ICASSP 2028；stretch 目標 NeurIPS 2027／ICLR 2028（survey 發現 NeurIPS/ICML/ICLR 主會至今零篇 biasing 論文，JEPA 敘事是切入 general AI 會的現成橋樑）。
- **v1.2 新增**：§6.5 robustness-first 消融矩陣（核心 A1–A6/A15–A17＋魯棒性 A7–A14/A18＋壓力測試 S1–S4＋統計協議：paired bootstrap/McNemar/Holm-Bonferroni）；§6.6 SOTA benchmark 對比（9 資料集統一協議、12 路線基線三層 registry：Tier 1 重跑/Tier 2 重實作/Tier 3 僅引用、pre-registration 可證偽預測）。對應程式碼：`jepa_bias.ablations`、`jepa_bias.benchmarks`、`configs/ablations.yaml`。
- **v1.3 新增**：§6.6.5 條件對齊硬條款——所有比較 run 必須與對手 benchmark 條件逐維一致（dataset/split、base model、詞表協議、解碼模式、distractor 掃描、seeds、anti-context），由 `configs/experiment_conditions.yaml` ＋ `jepa_bias.eval.conditions` 機械化檢查（CI 檔住）；偏差僅限宣告的延伸並進 ledger。同時完成資料集來源驗證（HF API/OpenSLR/GitHub，2026-12-21）與正名，新增 `scripts/download_datasets.py`（HF arrow 格式下載＋轉換，別台機器可跑）。
- **v1.5 更新（實驗後 2026-12-22）**：Gate 2 go/no-go 已執行——Mode B（反事實差）未達 CAR+0.03（AUC ~0.52、present≈nearmiss），且 9.75h→116h 資料規模學習曲線（10.7×、config-matched、3 seeds）證明規模救不了 Mode B（新增 §6.7）。觸發 §8 R1 備案並執行：論文定位改為 **Mode A presence 殘差偵測（正面：absent 可分、贏 CAR）＋ RQ3/RQ4 分析＋hybrid**，Mode B 列為 rigorous 負面結果（本身可發）。投稿主線改 **ACL**（§10）。
- **v1.7 更新（pivot 定案 2026-12-22）**：expB 決定性測試（真 w′-inserted 音訊訓練判別頭、1000 near-miss 負例、零 gate leakage）確認 **RC1 根本限制**——即使有 proper 数据，聲學驗證分不开聲學等價的 ed-1/ed-2 近錯詞（pv-nearmiss 0.525、l_disc 平台 0.56/chance 0.693、表征無分離 w/w′ 的聲學信號），Mode B 聲學近錯詞判别確定走死（五重獨立證據：學習曲線／ED-sweep／D1 probe／Phase 1a 三機制／expB）。**pivot 定案為主軸（option A）**：Mode A presence 闸（校準 isotonic/Platt、陽性 0.74 present-vs-absent）決定注入哪些 bias 詞＋**LM/上下文消歧**（語言決定聲學等價候選——「聲學模糊、語言消歧」）＋hybrid biasing；E2E Whisper biasing 評測 vs SOTA-style baselines（no-biasing／CAR／always-boost、同协议、修 b_tokens=0 bug），rigorous 負面結果＋完整診斷鏈入論文（ACL analysis 貢獻），results 以 tables+figures 呈現。
- **v1.8 更新（上下文特徵升级 2026-12-22）**：查實 pivot「LM/上下文消歧」實作是 **phoneme 編輯距離 heuristic**（`pivot_protocol.py` 的 `phonesim`/`first_pass_confirmation`——拿候选词与 first-pass hypothesis tokens 算 phoneme edit distance，**非真 LM**）。phonetic 相似分不开 phonetically 等價的近錯詞（w vs w′ 正因語音相似才是 near-miss）——掉進 RC1 同坑，這解釋 hybrid recall 掉到 0.12–0.13（gate-only b3u_modea_utt 0.23–0.31）。升级為**真語言/語意上下文特徵**：① **linguistic context window**（first-pass transcript 插入點週邊 ±K 詞，捕捉上下文關係）、② **真 LM 語境適當性分數**（pretrained LM scoring P(w|context)，取代 phonesim，捕捉語意）、③ **聲學闸（Mode A，AUC 0.9877）×LM 語境融合**；新增 **near-miss 消歧评测任务**（context 能否_resolve w vs w′）。完整实验：E2E biasing＋near-miss＋ablations（context on/off、LM type、fusion、window K）＋3 seeds＋SOTA 对比。**这补上「聲學模糊、語言消歧」claim 与实作的落差——语言消歧从此名实相符，并直接 attack RC1（声学等价词靠语言而非声学决定）。**
- **v2.0 更新（方向重新錨定 2026-12-22）**：經深度 survey + 使用者決策，**重新錨定回核心主軸**——不重造 recall/retrieval 紅海（BR-ASR/RECAST 已 SOTA），而是**把 JEPA 校準式預測驗證加在 SOTA biasing（AFG-Bias 式 CAR retrieval + plug-in 整合）之上，專攻領域公認瓶頸 precision/false-accept**：當今所有 gating 全是 heuristic（AFG-Bias BCE gate、UGPCB entropy gate、Adaptive CATT detector、CTC-WS spotter score）——無一把校准、無 false-accept 概率保證。JEPA-Bias 給這個 gate 缺的**概率原理**：JEPA 條件式預測殘差 → 校準成 P(在場) → 目標 false-accept 率下運行（詳見 §1.2/§3/§4.3）。**實測支撐**：Mode A presence 闸有效（disc head 0.744、utt-gate AUC 0.9877、TPR 0.815–0.90 @ 1% FPR）、CAR 基線已重現、E2E 協議修復（b_tokens>0）、校準基建就緒。**誠實邊界**：near-miss 聲學消歧（RC1，expB 決定性：真 w′-inserted 訓練下 pv-nearmiss 0.525、l_disc 平台 0.56）列為 rigorous 負面/邊界結果入論文——「聲學模糊、語言消歧」在 context informative 時成立、random-background insertion 時信息論為空。
- **v2.2 更新（pivot 2026-12-24）**：使用者指出「把 AFG-Bias 適配到 Whisper」是錯的——原論文的 CAR/gate riding on **web-scale 預訓練 adapter 幾何**，Whisper 沒有共享跨模態空間，只能用 ~1.3–2.8k 詞contrastive 訓練補空間 → 資料規模限制具現化（EN retrieval retr@5 0.35 → recall-inert；`docs/AFG_BIAS_WHISPER_ADAPTATION.md` §8）。**两個修正**：① **忠实 AFG-Bias 複現改在原骨幹上執行**（FireRedASR 優先 → OSUM → Kimi-Audio；訓練 AISHELL-1+KeSpeech ≈1720h＝論文規模；評估在我們的 AISHELL-1 held-out test，train/test 分离＋speaker-overlap 掃描）——Whisper 適配結果保留為 documented deviation/ablation（learned-vs-inherited space 對照，directly motivate 忠实複現），**不当 headline baseline**；~~EN 側由 JEPA-Bias（bilingual）覆蓋、AFG-Bias EN 標 OOD caveat（它是 Mandarin 方法）~~**【v2.3 修正：此句作廢——AFG-Bias 方法 language-agnostic，EN 用同一 recipe 重訓，见下条】**。② **新貢獻：JEPA-Bias 多骨幹通用性**——「One calibrated gate, N frozen backbones」：闸本体（JEPA 表徵判別頭→校準→target-FPR）backbone-agnostic，適配 FireRedASR/OSUM/Kimi/Whisper 只需換注入路徑（logits fusion／動態詞表／span boosting），跨骨幹 precision/false-accept 一致性＝versatility 證據表。**誠實邊界同步落地**（§3.2/§6.3/§6.8）：novelty verdict＝NOVEL-as-combination 但四條必引 differentiate（Kwok 2025 fixed-0.5 P_igen、Alexandridis 2023 uncalibrated frame-gate、One Gate Two Channels「no calibration」、KWS FA-operating-point line——target-FA 在 wake-word 檢測是成熟技術，我們的新颖性 scope 在 biasing injection gating＋校準概率）；「probabilistic guarantee」→「**calibrated empirical false-accept control**」（除非加 LTT/CRC distribution-free backing）；P-c 不过度 claim——残差是 design motivation、disc-head 才是 active signal（我們自己的 P4.2）；baseline audit rescopes——CAR arm relabel「CAR-style heuristic gate (AFG-Bias-inspired)」、**忠实複現完成前禁用「vs AFG-Bias」措辭**。詳見 `docs/V2_2_PIVOT_EXPERIMENT_PLAN.md`。
- **v2.3 更新（bilingual scope 修正 2026-12-24）**：使用者在 v2.2 pivot 後兩度修正實驗設計——① 「**我們的datasets也要一起比較**」：比較涵蓋我們的資料集**一起**（英文 LibriSpeech rare5k＋中文 AISHELL-1），不是只有中文；② 「**AFG-Bias's method should be transferable to English——the same setup trained in English is feasible**」：AFG-Bias 的方法（CAR＋gating＋sparse-mask logits fusion）是 **language-agnostic** 的。**前版「zh-only 忠实複現／AFG-Bias 是 Mandarin 方法／EN=OOD caveat」假設作廢**。修正後＝**雙語對稱複現**：**zh track**（AISHELL-1＋KeSpeech per paper 訓練→我們的 AISHELL-1 held-out）＋ **en track**（同一 recipe 在英文資料訓練——LibriSpeech 或更大英文語料＋英文熱詞、English-capable backbone→我們的 LibriSpeech rare5k held-out）；JEPA-Bias（bilingual＋multi-backbone）＋baselines 在**兩個資料集上一起比較**（同一張 headline 比較表：plan §3 A4.4／§4 B2.4）。**複現 code resume point（commit 761c243）**：zh `afgbias_firered`＋`run_afgbias_firered`（20 unit tests；carprobe——native FireRedASR adapter 空間、frozen backbone、NO training：retrieval@5=0.950、pairwise AUC=0.971（frozen-backbone retrieval 探針數字、非端到端結果）、τ=3）；en `afgbias_en`＋`run_afgbias_en`＋`afgbias_en_verify`（rare-domain ~4.7k 詞訓練池＋insertion builder、cache/trainproj/taucal/trainmod/alpha stages；smoke 中斷點 feature cache 8/80）。KeSpeech 实查受阻（本 server 無法拉取）→ zh fallback AISHELL-1 TRAIN only（~150h ≈ paper 9%）＝deviation #1 如實標記。其余 v2.2 內容（novelty caveats＋四條必引、baseline-audit rescopes、GPU0 serve-guard＋GPU1、train/test separation＋speaker-overlap scan、pre-registered 成功標準、诚实账本、里程碑）全部保留。詳見 `docs/V2_2_PIVOT_EXPERIMENT_PLAN.md` §0.3。

---

## 目錄

1. [背景與動機：三條曲線交會的地方就是論文](#1-背景與動機)
2. [研究問題定義](#2-研究問題定義)
3. [核心想法：從「相似度比對」到「預測式驗證」](#3-核心想法)
4. [方法設計：JEPA-Bias 三組件](#4-方法設計)
5. [為什麼是 JEPA 而不是對比學習：證據對照](#5-為什麼是-jepa)
6. [實驗設計](#6-實驗設計)
7. [成功標準（可證偽）](#7-成功標準)
8. [風險與備案](#8-風險與備案)
9. [時間表與里程碑](#9-時間表與里程碑)
10. [投稿策略](#10-投稿策略)
11. [與既有提案 A–F 的關係](#11-與既有提案-a–f-的關係)
12. [實作細節規劃與驗收標準](#12-實作細節規劃與驗收標準)
13. [參考文獻](#13-參考文獻)
- [附錄 A：訓練與推論偽碼](#附錄-a訓練與推論偽碼)
- [附錄 B：中文同音詞壓力集構造](#附錄-b中文同音詞壓力集構造)
- [附錄 C：論文 Reporting Checklist](#附錄-c論文-reporting-checklist)
- [附錄 D：超參數速查表](#附錄-d超參數速查表初始值待-val-校準)

---

## 1. 背景與動機

### 1.1 Biasing 領域的瓶頸已經搬家：從 recall 到 precision

Survey v3 的跨研究實證給出三個獨立來源交叉驗證的結論：

**（a）「檢索越多越好」是錯的。** 阿里通義 GLCLAP 實驗（[arXiv:2512.21828](https://arxiv.org/abs/2512.21828)）：top-k 從 1→10，檢索 recall 單調上升，但端到端 KER **非單調**——top-2 最優，top-10 時 distractor 干擾使 Media 場景 KER 從 11.99 回升到 15.21；GRPO 再降到 8.29、句準 72.99→85.78。

**（b）裸 prompt 會幻覺。** EHRA（LREC-COLING 2026）：把 400 詞全詞表塞進 SpeechLLM prompt 會產生幻覺且無增益；只有「精度導向的多閾值門控＋寧可不給」才同時降 B-CER（39.16→16.96）與 O-CER（2.09→1.88）、F1 0.902。

**（c）整個社區用腳投票。** 2025–2026 的新工作（AFG-Bias、VISH、EHRA、CTC-Assisted LLM、IBM common-word cues）全部選擇「先驗證/過濾，再注入」——**前置驗證層已是標配，但沒有一個驗證器是學出來的，全部是手工規則。**

### 1.2 現有的「聲學證據驗證」全是 heuristics，沒有原理

以 2026 年最新、也是本提案最直接對手的 **AFG-Bias**（Interspeech 2026，[ISCA Archive](https://www.isca-archive.org/interspeech_2026/wu26i_interspeech.pdf)）為例：其 Cross-Modal Acoustic Retrieval 用「滑動窗＋token 級 maximum 餘弦＋max-mean 聚合」判斷熱詞是否出現。論文自報工程上有效（**⚠ 論文自報數字、僅供定位、與我們的結果表互不可比、永不進我们的结果表**：FireRedASR 相對 CER 降 51.0%：6.04→2.96；OSUM 降 74.1%：10.93→2.83；AISHELL-1 熱詞 F1 +5.4 絕對點），但本質是**一個手調的相似度量＋手調的閾值**。Survey §7 P3 指出的缺口原封不動：

- 沒有「bias 強度應如何隨詞表規模/聲學置信度自適應」的理論——何時該推、推多大力靠調 bonus weight / tolerance；
- false accept（把「cloud」聽成詞表裡的「cuda」）沒有概率保證；
- GA loss（ICASSP 2024）量化了結構性弱點：無輔助損失時 distractor 0→2000 使 B-WER 相對改善從 48.2% 掉到 20.0%，且作者觀察「adapter 的瓶頸可能在**區分相似 bias 短語**，而非對齊」。

**這不是個案——survey 確認是系統性的**（`docs/RESEARCH_DIRECTION_SURVEY.md` §2 G1）：UGPCB（IS 2026）用 entropy 閾值 gating、Adaptive CATT（IS 2023）用 2-class entity detector、CTC-WS 用 spotter score、AFG-Bias 用 BCE gate——**2025–2026 所有前沿 gating 全是個別手調的 heuristic，沒有一個給出校準概率或 false-accept 率保證**。這正是本提案切入的 gap：把 gating 從「手調相似度 + 閾值」升級為「**校準式預測驗證**」（概率原理 + 可在目標 false-accept 率下運行），且以 **plug-in 方式加在 SOTA biasing 骨架上**（不重造 retrieval/recall）。

### 1.3 JEPA 語音表徵學習在 2026 年成熟了，而且恰好帶著 biasing 需要的兩個性質

2025–2026 年 JEPA 在語音音訊快速落地，本提案直接站在這些結果上：

| 工作 | 時間/venue | 對本提案的意義 |
|---|---|---|
| **Audio-JEPA**（[2507.02915](https://arxiv.org/abs/2507.02915)） | 2025-06 / ICME 2025 | ViT backbone 在 mel-patch 潛在空間預測，1/5 訓練資料達到 wav2vec 2.0 / data2vec comparable 水準。**同時誠實報告弱點：fine-grained speech discrimination（KSV、speaker verification）最差**——這正是 biasing 驗證需要的能力，是本提案必須解決的技術風險（§8 R1）。 |
| **WavJEPA**（[2509.23238](https://arxiv.org/abs/2509.23238)） | 2025-09 | 波形級 JEPA，語義層表徵；WavJEPA-Nat 多通道擴展對噪聲/混響高度 robust——驗證器在真實聲學環境的可行性證據。 |
| **GMM-Anchored JEPA**（[2602.09040](https://arxiv.org/abs/2602.09040)，LeCun/Shwartz-Ziv 等合著） | 2026-01 | ~50k 小時語音：GMM 軟後驗錨定防止表徵坍縮，ASR WER 28.68 vs 33.22（matched-compute 基線）；集群 entropy 98% vs 31%。**給出「JEPA 不加接地會坍縮」的防坍縮配方。** |
| **S-JEPA**（[2606.19398](https://arxiv.org/abs/2606.19398)） | 2026-06 | **本提案的理論支柱。** GMM 軟後驗作 KL 目標，實測 predictor 每幀 entropy 呈雙峰分布、大量幀接近「兩集群平手」的 entropy——**直接實驗證據：軟目標保留聲學模糊性，而硬目標（HuBERT 式 hard cluster）會坍縮它**。SUPERB 下 90M 參數以下最低 WER，半於 HuBERT-Base 的參數達 compare ER。程式碼公開（[github.com/gioannides/s-jepa](https://github.com/gioannides/s-jepa)）。 |
| **GLaS-JEPA**（[2609.37798](https://arxiv.org/abs/2609.37798)） | 2026-09 | 無需工程化預測目標（無對比、無離散目標、無 EMA target encoder），SIGReg 防坍縮；**960 小時 LibriSpeech、57M 參數**即達 frozen-encoder SUPERB ASR 6.89% WER、slot filling CER 25.87%，優於最佳 non-distilled sub-90M 基線 43.1%/22.0%——把算力門檻壓到單一實驗室可承受。 |
| **JELAR**（[2609.34407](https://arxiv.org/abs/2609.34407)） | 2026-09 | 凍結 WavJEPA 表徵監督 LALM 的潛在推理，動機明確是「文字 CoT 缺乏聲學證據、引入幻覺」，MMAU-mini +2.70 / MMAR +9.10。**先例：JEPA 聲學表徵可以用來抑制幻覺**——本提案把這個思想從「推理監督」轉移到「biasing 決策驗證」。 |
| JEPA 生態系 | 2026 | [jepa.wiki](https://jepa.wiki/) 收錄 3000+ 篇論文/實作；V-JEPA 2（[2506.09985](https://arxiv.org/abs/2506.09985)）把 JEPA 推向影片世界模型；Pinch 的 JEPA-v0（2026-02，[博客](https://www.cbentes.com/blog/2026/jepa-for-audio/)）用 JEPA 編碼器做即時語音翻譯。JEPA 已是主流敘事，但**音訊＋biasing 交叉點為零**。 |

> **交會點：** biasing 需要「聲學證據 vs 語言先驗」的定量權衡（P3/P11），而 JEPA 的預測殘差天然就是這個權衡的度量；biasing 被同音詞/相似短語卡住（P6），而 S-JEPA 證明 JEPA 軟目標**保留**同音模糊性直到上下文來消歧——其他表徵目標要麼強行拉開（對比學習）、要麼坍縮成硬類別（hard-cluster SSL）。**兩邊的問題與解法精確互補，且交叉點無人佔領。**

---

## 2. 研究問題定義

### 2.1 問題陳述

給定：

- 一個**凍結的 base ASR 模型** $M$（Whisper / Parakeet / SpeechLLM，不重訓）；
- 一個**候選熱詞詞表** $V_H = \{w_1, \dots, w_N\}$（$N$ 可達 $10^3$–$10^5$）；
- 一段輸入語音 $x$。

目標：決定哪些 $w_i$ 應該被「驗證為在場」並注入解碼，使得：

$$\max \; \text{B-WER 改善} \quad \text{s.t.} \quad \text{U-WER 退化} \le \epsilon, \;\; \text{false-accept 率} \le \alpha$$

現狀：$\alpha$ 無法被控制（沒有概率保證），注入強度靠手調。本提案把 $(\alpha, \epsilon)$ 變成**可學習、可校準、可聲明**的量。

### 2.2 對接 Survey §7 開放問題

| Survey 編號 | 問題 | JEPA-Bias 如何 attack |
|---|---|---|
| **P3**（★主戰場） | Over-biasing / false accept / anti-context 只有 heuristics，沒有原理；false accept 無概率保證；幻覺率-vs-詞表規模曲線沒人量化 | 預測殘差 → 校準 → 「在目標 false-accept 率下運行」的門控；順帶產出首條「驗證器分數 vs 詞表規模」的定量曲線 |
| **P6** | 同音詞、多發音、發音-拼寫脫節；GA loss 觀察到 adapter 分不清相似 bias 短語 | JEPA 軟目標保留聲學模糊性（S-JEPA 證據）＋ Mode B 反事實殘差差專門拉開「語音相同但詞不同」的決策邊界，而非在 embedding 空間強行分離 |
| **P11** | 理論真空：為什麼 biasing 會失敗？增益/傷害條件沒人回答 | 殘差分解給出 occurrence 級歸因框架（§4.6）——第一種可測量的「biasing 成敗分解」 |
| **P2**（部分） | 檢索錯誤封頂端到端效果；recall@k 與 B-WER 關係沒人刻畫 | 驗證器分數可作為檢索 top-k 的可學習門（接提案 C）；本論文先做 offline 驗證器，檢索整合列為擴展 |
| **P9**（部分） | B-WER 可被操縱，缺 occurrence 級指標 | 殘差天然是 occurrence 級分數，直接對接 KeyASRBench 的 occurrence-based KER 評測協議 |

### 2.3 研究假設

- **H1**：條件式預測殘差比對稱相似度量（餘弦/attention/對比分數）更適合做熱詞在場判別，因為它對「先驗 vs 證據」的一致性有方向性。
- **H2**：軟接地（soft grounding）訓練的編碼器在同音/近義短語場景優於對比學習或硬集群目標訓練的編碼器，因為它保留聲學模糊性到決策層。
- **H3**：殘差經校準後可給出概率保證的門控，使 false-accept 率可控，且不犧牲 U-WER（修復 NAM+ 的域外代價）。**【v2.2 措辭修正（2026-12-24，`docs/NOVELTY_VERIFICATION.md` §7.2）】**「概率保證」一詞收回：isotonic/Platt 校準＋target-FPR 閾值給的是 **calibrated empirical false-accept control**（實測校準＋操作點實測控制），不是 distribution-free guarantee——後者需要 LTT/CRC 式閾值選定（exchangeability 假設下；stretch 見 pivot plan C3.4）。且需 honest 標註：大 N 下分數飽和的 tie mass 可能超過目標 FPR（WS7：N=1000 tie mass 1.33% > 1% target → rank-rule overshoot 如實報告）。

---

## 3. 核心想法

### 3.1 從「相似度比對」到「預測式驗證」

> **「Biasing 該不該推某個詞」＝「聲學證據能否解釋這個 bias 先驗」**

現有方法問的是「這段音訊和這個詞的 embedding 像不像」（餘弦/attention/對比學習）——這是**對稱的相似度**，分不清「聽起來像」與「真的是」。

JEPA 問的是另一個問題：**「假設這個詞真的在裡，給定上下文，模型能不能預測出它的潛在表徵？」**

- 預測得準（殘差小）＝ 語言先驗被聲學證據解釋 ＝ **在場**；
- 預測不準 ＝ 先驗與上下文衝突 ＝ **不該推**。

這是非對稱的、有方向的驗證，而且殘差大小天然可校準成機率。這也正是 P11 缺的理論直覺的形式化：biasing 的增益來自「先驗 × 證據」的一致程度；不一致時強推就是 over-biasing。殘差把這個交互作用變成一個可測量的標量。

### 3.2 與最相近工作的差異（novelty 防守）

| 相近工作 | 它們做什麼 | JEPA-Bias 的不同 |
|---|---|---|
| AFG-Bias（IS 2026） | 手工餘弦比對＋LSTM＋閘門＋sparse mask，注入凍結 LLM-ASR | 把「比對」換成「條件預測殘差」；門控分數經校準、有 false-accept 概率控制；保留其 plug-and-play 整合骨架（工程上已被驗證的路） |
| BR-ASR（IS 2025） | speech-bias **對比學習**檢索＋curriculum | 對比學習把相似候選強行拉開——同音詞場景下這正是錯誤來源；JEPA-Bias 不用對比目標，模糊性保留到決策層（§5 有受控比較設計） |
| JELAR（2026-09） | JEPA 表徵監督 LALM 的**訓練期**潛在推理目標 | JEPA-Bias 把預測殘差用作**解碼時**的驗證信號，決定 biasing 注入與否——應用場景與信號用法皆不同 |
| SpeechJEPA / Audio-JEPA 等 SSL 工作 | 學通用表徵，下游評 SUPERB/X-ARES | 它們不碰 biasing；JEPA-Bias 是第一個把 JEPA 預測機制用作「詞在不在場」判別器的設計，且正面處理 Audio-JEPA 自報的 fine-grained 弱點 |

**Novelty 檢索確認（2026-12-20）**：arXiv/網頁檢索「JEPA × contextual biasing / hotword verification」無任何先例；biasing 文獻中亦無 predictive-coding 式驗證器。投稿前建議再跑一次 arXiv alert 與 jepa.wiki 確認（§8 R4）。

**【v2.2 獨立 novelty 驗證（2026-12-24，`docs/NOVELTY_VERIFICATION.md`，commit 63099a4）】** 對三根柱子逐一分解查證（~14 篇全文＋~20 篇 metadata＋arXiv API Q1–Q9），verdict：**NOVEL as a combination / as an application to contextual biasing——但每個單一 ingredient 都有 adjacent prior art，论文措辭受以下框架約束**：
1. **P-a 校準 P(在場)**：novel—— surveyed 的 20+ biasing 方法無一做校準（無 ECE/reliability）；最接近的 **Kwok 2025**（kwok25b：P_igen 是 presence-ish 概率、**有計算 FAR/TAR 並 sweep α**，但 decision boundary **fixed at 0.5**、無校準——FAR/TAR 是 **diagnostic sweep，不是 operating-point contract**，無 deployment-at-target-FAR）與 **Alexandridis 2023**（gated contextual adapters：frame-level「probability of biasing necessary」，**explicitly uncalibrated**、非 per-hotword presence、無 FPR control）→ **兩篇必引必 differentiate**。
2. **P-b target-FPR 控制**：**novel for biasing，但 ingredient 對語音檢測不 novel**——KWS/wake-word 文獻的 FA operating point 是成熟技術（**Kumar 2020** two-stage verification、**MACR IS 2026** ≤0.5 FA/hour 預算、**MALEFA** FAR-suppression loss、**LLM-Synth4KWS** c-AUC/FAR<1% honest reporting； DET curves＋false-alarms-per-hour budgets 是此線的标准 reporting）→ 必引、作為 **FPR control 的 prior art** 引用，且 claim scope 限於「biasing injection gating＋校準概率」，不得聲稱「語音檢測首創 target-FA 操作點」。**One Gate Two Channels**（arXiv:2612.26099，2026-12）有 operating-point discipline（dev-matched pass rates、Benefit/Harm budgets、frozen cutoffs）但 explicitly「**no calibration**」（"the band endpoints need no calibration"）——最強對比，必引；error-budget ≠ calibrated probability ≠ FPR control。
3. **P-c JEPA predictive verification**：機制應用 novel（無 decoding-time JEPA presence gate 先例；JELAR 是 training-time 表徵監督、殘差 anomaly scoring 在視覺/時序已存在）——**但 framing 必須配合我們自己的 P4.2 ablation**：残差信号弱且符號反轉（AUC 0.24–0.32），**disc-head on JEPA representations 才是 carrying discrimination 的机制（AUC 0.98+）**→ 论文說「calibrated verification gate on JEPA representations」，残差列為 design motivation＋ablated component，**不得暗示殘差在做 work**（否則被自己的消融推翻）。
4. **「guarantee」措辭**：見 §2.3 H3 修正——改「calibrated empirical false-accept control」或加 LTT/CRC backing。
5. 檢索limitations照實：非公開工業實踐不可見（大廠內部可能有 calibration/FA budget 而不發表）；「not found」≠「不存在」；**camera-ready 前重跑檢索**（領域速度快：One Gate Two Channels 2026-12 才出現）。

---

## 4. 方法設計

### 4.0 整體架構

一句話：**驗證器是唯一的可訓練組件；base ASR 全程凍結**。音訊與候選熱詞各自進塔，條件預測器在窗口遮罩下產生殘差，殘差經正規化→校準→FPR 閘門，只有「已驗證」的熱詞被允許進入解碼整合層。

**圖 1：整體架構**

```
  語音 x (16 kHz)                候選熱詞表 B ＋近義詞 w′
      │ log-mel 128 維                │ G2P／字元-子詞
      ▼                               ▼
  ┌───────────────────────┐    ┌───────────────────────┐
  │ 聲學編碼器 E (~57M)    │    │ 文本塔 T_text          │
  │ S-JEPA 軟接地         │    │ phoneme＋子詞 → e_h    │
  │ ＋GMM 軟錨定          │    │ (L2 正規化)            │
  └───────────┬───────────┘    └───────────┬───────────┘
              │ z (T×d)                    │ e_h
              ▼                            │
  ┌───────────────────────┐                │
  │ 窗口遮罩               │                │
  │ 目標 W ＋ K=8 控制窗口  │                │
  └───────────┬───────────┘                │
              ▼                            ▼
       ┌─────────────────────────────────────┐
       │ 條件預測器 P (cross-attention)       │
       │ ẑ_W = P(z∖W, m_W, e_h)               │
       └──────────────────┬──────────────────┘
                          ▼
       r_A = d(ẑ_W, z_W) / norm       ← Mode A（presence）
                          ▼
       s(w) = r_A(w′) − r_A(w)        ← Mode B（反事實差，防作弊）
                          ▲
                          │ w′ 先驗（來自候選清單）
       ┌─────────────────────────────────────┐
       │ 殘差正規化 → 校準                     │
       │ K 控制窗口 z-score → p = P(在場|w, x) │
       └──────────────────┬──────────────────┘
                          ▼
       FPR 閘門：p ≥ τ_α 才接受（τ_α 由目標 false-accept 率 α 反推）
                          ▼ 已驗證熱詞
       ┌─────────────────────────────────────┐
       │ 整合（base ASR 凍結、零重訓）          │
       │ (a) logits fusion：sparse mask 只給   │
       │     已驗證 token ＋α·b                │
       │ (b) CTC/AED：動態詞表／span boosting  │
       └──────────────────┬──────────────────┘
                          ▼
       凍結 base ASR → 輸出轉寫（U-WER guard：未驗證的詞永不動）
```

**符號表**

| 符號 | 含義 | 初始值／範圍 |
|---|---|---|
| $x$ | 語音波形 | 16 kHz |
| $z = E(x) \in \mathbb{R}^{T\times d}$ | 聲學潛在表徵 | $d=768$；$T$＝幀數（25 ms 窗／10 ms hop） |
| $W$ | 候選熱詞窗口 | 長度＝phoneme 時長估計，jitter ±30% |
| $e_h = T_{\text{text}}(w)$ | 熱詞文本塔嵌入 | phoneme＋子詞，L2 正規化 |
| $r_A$ | Mode A 在場殘差 | 正規化後（每語句 z-score） |
| $w'$、$e_{h'}$ | 近義候選 | phoneme ED ≤ 2 |
| $s(w)$ | Mode B 反事實差 | $r_A(w') - r_A(w)$ |
| $K$ | 控制窗口數 | 8（A7 掃描 {2, 4, 8, 16}） |
| $p$ | 校準後在場機率 | isotonic（≥5k occurrences）／Platt fallback |
| $\tau_\alpha$ | 閘門閾值 | 由目標 FPR $\alpha \in \{0.1\%, \dots, 5\%\}$ 反推 |
| $B$ | 推論熱詞表 | 500–2000 詞（資料集協議，§6.6.1） |

**閱讀地圖**：4.1 編碼器（表徵層）→ 4.2 驗證器（決策層；4.2.1 訓練管線／圖 2、4.2.2 判別機制／圖 3）→ 4.3 校準閘門與整合（4.3.1 推論閘門演算法／圖 4）→ 4.4 訓練資料 → 4.5 殘差歸因理論 → 4.6 算力。附錄 A 有訓練／推論偽碼。

### 4.1 組件一：軟接地聲學編碼器（S-JEPA 式）

- **架構**：音訊編碼器 $E$（Transformer，~50–100M），訓練目標為「預測遮罩位置的潛在表徵」＋ GMM 軟後驗錨定（KL 散度）防坍縮——直接復現 S-JEPA / GMM-Anchored JEPA 配方：

$$\mathcal{L}_{\text{JEPA}} = \big\| P(z_{\text{ctx}}, m_W) - \text{sg}[z_W] \big\|^2, \qquad \mathcal{L}_{\text{anchor}} = \mathrm{KL}\big(q_{\text{GMM}} \,\|\, \hat{p}_\theta\big)$$

  其中 $q_{\text{GMM}}$ 是凍結 GMM 在 log-mel 上的軟後驗，$\text{sg}[\cdot]$ 為 stop-gradient，$\mathcal{L}_{\text{anchor}}$ 的權重採 GMM-Anchored JEPA 的衰減排程（前期主導、後期讓位給 JEPA 目標）。

- **捷徑**：優先微調已公開 checkpoint（S-JEPA：[github.com/gioannides/s-jepa](https://github.com/gioannides/s-jepa)；GLaS-JEPA 同作者線）；從頭預訓也只需 ~1k–10k 小時無標記音訊（GLaS-JEPA 960h 先例）。

- **為什麼軟接地對 biasing 是關鍵而非點綴**：同音詞（中文「期權/權期」、英文 near-miss「cloud/cuda」）在聲學上本就模糊；hard-cluster SSL 把這種模糊坍縮掉，對比學習把相似候選強行拉開——兩者都讓「相似短語區分」在 embedding 層失敗（GA loss 的觀察）。軟接地保留模糊性，把消歧工作留給「殘差＋上下文」在決策層完成。

### 4.2 組件二：條件式預測驗證器（論文的核心 novelty）

**符號**：語音 $x$ 經編碼器得 $z = E(x) \in \mathbb{R}^{T \times d}$；候選窗口 $W$（起點 $p$、長度對應熱詞音頻跨度）；熱詞文本塔 $e_h = T_{\text{text}}(w) \in \mathbb{R}^{d'}$（ phoneme/子詞嵌入，L2 正規化，多語言；支援無 G2P 路徑——用字元/子詞，cf. IBM common-word cues、boundary-free 工作）。

**Mode A（presence）**：對窗口 $W$ 遮罩，預測器以（可見上下文 $z_{\setminus W}$，$e_h$）為條件預測 $z_W$：

$$\hat{z}_W = P\big(z_{\setminus W},\, m_W,\, e_h\big), \qquad r_A = \frac{d(\hat{z}_W,\, z_W)}{\text{norm}}$$

直覺：若 $w$ 真在 $W$ 裡，發音塔提供的先驗能幫預測器「補」出正確表徵；若不在，先驗與上下文衝突，殘差大。

**Mode B（counterfactual difference，防作弊設計）**：Mode A 有作弊風險——預測器可能只靠 $e_h$ 自身就預測出表徵、與音訊無關。對策：同時用一個**近義候選** $e_{h'}$（同發音異詞、或音訊中實際存在的另一個詞）跑同一窗口，取殘差差作為 presence 分數：

$$s(w) = r_A(w') - r_A(w)$$

真正的在場檢測必須讓「正確先驗」顯著優於「錯誤但相似的先驗」，這正好也是 P6 相似短語區分的直接訓練信號。

**訓練損失**（不含 embedding 對比項——模糊性保留是設計決定，且要在消融裡驗證這個決定，§6.5 A1）：

$$\mathcal{L} = \mathcal{L}_{\text{pred}} + \lambda_m \, \mathcal{L}_{\text{margin}} + \lambda_k(t)\, \mathcal{L}_{\text{anchor}}, \qquad \mathcal{L}_{\text{margin}} = \max\big(0,\; m - s(w)\big)$$

#### 4.2.1 訓練管線與窗口遮罩（圖 2）

```
  語句時間軸（例 3 s，熱詞 span [t0, t1]）：
  0s          t0          t1           3s
  ├────────────████████████────────────┤   █ = 目標窗口 W（遮罩、預測目標）
                                       K=8 控制窗口（隨機位置、同長度）
                                       [▒][▒][▒]    [▒][▒][▒][▒][▒]
                                       → 每語句 z-score 殘差正規化
  窗口長度 = phoneme 數 × 60–80 ms（中文：音節 × 150–250 ms），jitter ±30%

  一次訓練步：
  [batch] → [編碼器 E forward → z] → [窗口遮罩 m_W] → [預測器 P（條件 e_h）]
                                                        │
                  ┌─────────────────────────────────────┼─────────────────────┐
                  ▼                                     ▼                     ▼
   L_pred = ‖ẑ_W − sg[z_W]‖²          L_margin = max(0, m − s(w))    L_anchor = KL(q_GMM ‖ p̂_θ)·λ_k(t)
   預測殘差（遮罩區）                   真詞先驗勝過近義詞               軟接地錨定（GMM 軟後驗）
                  └─────────────────────────────────────┼─────────────────────┘
                                                        ▼
                     L = L_pred ＋ λ_m·L_margin ＋ λ_k(t)·L_anchor
                     λ_k(t)：1.0 → 0.1（前 30% 訓練線性衰減；S-JEPA／GMM-Anchored 配方）

  硬約束（CI／測試檔住）：
  • base ASR 凍結；只訓 E／P／T_text／校準層（E 可從公開 ckpt 微調）
  • train/val/test 熱詞詞表不相交（防背詞表）
  • 負例 = 合成近義 50% ＋真實 false-accept 挖礦 50%（對準 P3）
  • ≥3 seeds/config；同種子兩次訓練 loss 曲線完全一致（determinism 測試）
```

訓練 batch ＝（插入熱詞的語音、熱詞 $w$、近義詞 $w'$、窗口 span）。編碼器輸出 $z$；預測器以可見上下文 $z_{\setminus W}$、遮罩 $m_W$、$e_h$ 為條件預測 $\hat{z}_W$。三項損失各司其職：$\mathcal{L}_{\text{pred}}$ 確保「表徵可預測」（JEPA 主體）、$\mathcal{L}_{\text{margin}}$ 確保「真詞先驗勝過近義詞」（Mode B 的決策信號）、$\mathcal{L}_{\text{anchor}}$ 確保「表徵不坍縮」（GMM 軟接地）。殘差正規化用同句的 $K=8$ 個控制窗口（隨機位置、同長度、不含熱詞）做 z-score——這是對「殘差尺度漂移」（§12.9 坑 1）的對策。

優化細節：AdamW 分組 lr（文本塔／編碼器／預測器各一組）、warmup＋cosine、bf16（僅 CUDA；CPU 自動退 fp32）、梯度裁剪。確定性：同種子兩次訓練 loss 曲線完全一致（CI 測試檔住，§12.7 Gate 0）。

#### 4.2.2 Mode A/B 判別機制與數值示意（圖 3）

```
  Mode A（僅 presence）：                Mode B（反事實差——本文核心）：

  [窗口 W ＋ e_h（真詞 w）]             [e_h（真詞 w）]    [e_h′（近義 w′，ED≤2）]
         │                                   │                    │
         ▼                                   ▼                    ▼
  [P 預測 ẑ_W]                       [r_A(w)]            [r_A(w′)]
         │                                   └────────┬─────────────┘
         ▼                                            ▼
  [r_A(w) = d(ẑ_W, z_W)/norm]                 s = r_A(w′) − r_A(w)
         │                                            │
         ▼                                            ▼
  小 r ⇒「在場」？                        margin loss：max(0, m − s)
                                                  │
  風險：預測器可能只靠 e_h 就重                  s 大 ⇒ 正確先驗顯著勝過
  構出 ẑ——與音訊無關 → false accept             相似錯誤先驗 ⇒ 真在場
                                               （不是背詞表）

  數值示意（非實測，僅直覺）：
    w="cuda" 在場：      r_A(w)=0.8，r_A(w′="cloud")=2.6 ⇒ s=+1.8 → 接受
    w="cuda" 不在場（幻覺）：r_A(w)=2.5，r_A(w′)=2.6    ⇒ s=+0.1 → 閘門擋下
```

為什麼 Mode B 是必要的：Mode A 的 $r_A$ 可以被「作弊」——預測器可能只靠 $e_h$ 就重構出 $\hat{z}_W$（背詞表），與音訊裡有沒有那個詞無關。Mode B 強制在同一窗口做對比：真詞先驗 $e_h$ 與近義先驗 $e_{h'}$ 各跑一次，只有差值 $s = r_A(w') - r_A(w)$ 作為 presence 分數。真正在場 ⇒ 聲學證據對真詞表徵的解釋顯著優於近義詞 ⇒ $s$ 大；幻覺／false-accept ⇒ 兩個先驗都同樣解釋不了 ⇒ $s \approx 0$。這同時是 P6（相似短語區分）的直接訓練信號——near-miss 不是额外的負例技巧，而是判別機制的核心。

**【v1.5 實驗結果.note（2026-12-22）】** Mode B（反事實差 s=r_A(w′)−r_A(w)）在 Gate 2 未達標：三類判別 AUC ~0.52（present≈nearmiss、無 ≥2σ 間隔）、且 9.75h→116h 學習曲線（10.7×、config-matched、3 seeds）顯示規模無改善（§6.7）。即「真詞先驗勝過近義詞」的 margin 信號在 ed-1 近錯詞上學不出可判別的間隔——這印證了 Audio-JEPA 自報的 fine-grained 弱點（§8 R1）＋ GA loss 觀察到的「區分相似 bias 短語」瓶頸。Mode A（presence 殘差 r_A）則有效：absent 可分（mean_r_a ~0.74 vs present ~0.51）、贏 CAR。論文定位據此調整（§8 R1 已執行）：Mode A＋分析＋hybrid 主軸，Mode B 負面結果 rigorous 入論文。方法設計本身（Mode A/B）保留如上——它是被測試的假設，負面結果是發現而非設計錯誤。

**【v1.6 根因診斷＋Phase 1 改进.note（2026-12-22）】** 針對 Mode B 失敗，五組診斷（D1 encoder probe／D2 分數分布／D3 ED 分層／D4 信号定位／ED-sweep）已定論根因（全文見 `docs/archive/MODEB_DIAGNOSIS_AND_IMPROVEMENTS.md`）：**RC1** 聲學等價＋encoder 解析度不足——gate 近錯詞全為 phoneme ed-1/ed-2，z_W 表徵只帶微弱判别信号（linear probe test AUC 0.54–0.58、過擬合，ed-2 略優於 ed-1）；**RC2** 殘差機制太粗、稀釋信号——`window_residual` 對整窗 ~40 幀平均，ED-sweep 顯示 predictor 確实在用 e_h（pred_sim 隨近錯詞 ED 從 0.79 降到 0.56），但殘差差 r_nm−r_a 始终 ~0.03（噪声 std 0.27）、ed-1 甚至反向——音素級差異被窗口稀釋＋未對齊到 z_W；**RC3** 信号埋在噪声（present-vs-nearmiss AUC 0.517 落在 permutation null p95=0.527 内、separation 0.058σ）；**CED 脱钩**——contrastive_entity_loss 训练 ced_proj(pred_pos) 靠近/推開 e_h，但计分 s 不用 ced_proj（故 verifier_ced 0.5165 没救回）；**训练丢弃负例**——build_training_batches 只用 inserted=True（2422 阳性）、丢弃 578 未插入负例，Mode B 训练从头缺 explicit 负例监督。据此 **Phase 1 已 implement 四改进**（config-gated、默认 off、baseline 保留、233 tests 通过、commit 66e7293）：① 负例纳入＋label-aware margin（负例推 s≤−margin）治「丢负例」；② 判别式验证头 h(z_W, e_h_pos, e_h_nm)→BCE 治 RC2（学习决策边界取代粗残差差；20-step smoke present-vs-rest 已 0.746）；③ 音素对齐残差（按音素数分段＋max pooling）治 RC2 稀释；④ CED-to-score（s_contrast=cos(ced_proj,e_h_pos)−cos(ced_proj,e_h_nm)）治脱钩。验证／ablation／多 seed／成功准则（present-vs-nearmiss AUC ≥0.65 强、≥0.60 中、<0.55 负）／决策树见 `docs/PHASE1_MODEB_EXPERIMENT_PLAN.md`。**诚实边界**：RC1 是根本限制——真正声学全等的 ed-1 同音词任何声学验证器都分不开，须靠语言上下文（Mode A＋LM 消歧）；改进能榨出存在的声学信号但无法 resolve 全等。

### 4.3 組件三：校準門控與解碼整合

- **校準**：在保留的 anti-context 驗證集上做 isotonic/Platt 校準，把殘差映射到 $P(\text{在場})$：

$$p_i = g(r_i), \qquad \text{閾值 } \tau \text{ 由目標 false-accept 率 } \alpha \text{ 反推}$$

  報告 ECE 與 ROC。運行點由產品目標決定：「目標 false-accept 率 ≤ x%」→ 自動選閾值——這是 P3 要的 false-accept 率控制的**操作化**。**【C3.2 措辭修正（2026-12-25）】** 這給出的是「**calibrated empirical false-accept control**」（實測校準＋校準-split 操作點實測控制），**不是** distribution-free 的 probabilistic guarantee——後者需要 LTT/CRC 式 conformal 閾值選定（exchangeability 假設下；stretch/future work，pivot plan C3.4，本文不實作）。且需 honest 標註 rank-rule overshoot limitation：大 N 下分數飽和的 ceiling tie mass 可能超過目標 FPR（WS7 實測：N=1000 tie mass 1.33% > 1% target → rank 規則恢復時 achieved FPR 1.33%，如實報告；見 `jepa_bias.eval.recalibration`）。

- **整合（兩條路，皆已被文獻驗證可行）**：
  - (a) **SpeechLLM/LLM-ASR**：AFG-Bias 式 logits-domain fusion＋targeted sparse mask（凍結 base model，零重訓）：
    $$Z^{(i)}_m = Z^{(i)}_{\text{ASR}} + \alpha \cdot b^{(i)}_{\text{hotword}}, \quad b_{\text{hotword}} = M \odot \mathrm{ReLU}\big(W_{\text{vocab}}(p_{\text{gate}} \cdot C) + b_{\text{vocab}}\big)$$
    其中 $M$ 是只保留已驗證熱詞 token 的 0/1 稀疏掩陣——結構上防止幻覺擴散到非候選 token。
  - (b) **CTC/AED**：驗證通過的詞激活動態詞表 / CTC-WS 式分數 boosting。

- **串流備註**：窗口式殘差可沿 chunk 滑動（接 survey P5），但本論文聚焦 offline 驗證，串流列為 future work 以控 scope。

#### 4.3.1 推論時閘門演算法（圖 4）

```
  [凍結 base ASR 第一遍（無 bias）]
         │ 假設 ＋ token logits
         ▼
  [候選生成：B ∩ 解碼 n-gram／檢索 top-K]
         │ 每個候選 w_i 配近義 w_i′（phoneme ED≤2）
         ▼
  [驗證器 batch 評分：每候選窗口一次 forward（Mode A＋B）]
         │ r_A(w_i)、s(w_i)
         ▼
  [殘差正規化（本句 K 控制窗口 z-score）→ 校準 p_i]
         ▼
  [FPR 閘門：verify_i = 1[p_i ≥ τ_α]]
         │  τ_α 由產品目標 α 在 val 集反推（凍結並版本化）
         │
         ├─ 驗證集合為空 ──▶ 輸出 = 第一遍結果（零傷害路徑：biasing 永不 hurting）
         ▼ 驗證集合非空
  [注入]
    (a) SpeechLLM：sparse-mask logits fusion（只給已驗證 token ＋α·b）
    (b) CTC/AED：動態詞表激活／span 靶向 boosting
         │
         ▼
  [最終解碼 → 轉寫]
         ▼
  [審計：anti-context 集 FPR 監控（實測 ≤ α）；occurrence 級 KER＋殘差歸因入 ledger]

  延遲預算：每句一次 batched 驗證器 forward（~50–100M 參數）、top-K 先篩後融合
  → RTF ≤ 1.5×（Gate 3 判據）；AFG-Bias 已驗證此整合路徑的 RTF 可接受
```

演算法步驟（每句）：

1. **第一遍**：凍結 base ASR 無 bias 跑一遍，得假設與 token logits。
2. **候選生成**：熱詞表 $B$ 與解碼 n-gram 的交集，或檢索 top-K（BR-ASR 式）；每個候選 $w_i$ 配近義 $w_i'$（phoneme ED≤2）。
3. **批次評分**：驗證器對所有候選窗口一次 batched forward（Mode A＋B），得 $r_A$ 與 $s$。
4. **正規化＋校準**：用本句 $K$ 個控制窗口 z-score；校準層映射到 $p_i$。
5. **閘門**：$\text{verify}_i = \mathbb{1}[p_i \ge \tau_\alpha]$；$\tau_\alpha$ 在驗證集上由目標 FPR $\alpha$ 反推（凍結並版本化——校準資料外洩＝實驗作廢，§12.9）。
6. **注入**：驗證集合為空 → 輸出＝第一遍結果（**零傷害路徑**：biasing 永不 hurting）；非空 → (a) sparse-mask logits fusion 或 (b) 動態詞表／span boosting，再最終解碼。
7. **審計**：anti-context 集 FPR 監控（實測 ≤ $\alpha$）；occurrence 級 KER 與殘差歸因入 ledger（§4.5、KeyASRBench 協議）。

延遲預算：每句一次 batched 驗證器 forward（~50–100M 參數）、top-K 先篩後融合 → RTF ≤ 1.5×（Gate 3 判據）；AFG-Bias 已驗證此整合路徑的 RTF 可接受（§4.6）。

### 4.4 訓練資料配方（成熟路線＋一個新成分）

1. **TTS 合成插入**：把詞表熱詞用多 TTS（3–5 種發聲人）合成，插入朗讀語音背景的隨機位置/隨機 SNR——TCPGen 系配方（survey F4/P10 已系統化了偽影問題 → 對策：多 TTS 混合＋真實語音負例）。
2. **近義三元組** $(w, w', \text{音訊})$：$w'$ 從 G2P/音訊近鄰自動挖（同發音異詞、音近異詞）。
3. **真實 false-accept 挖礦（新成分）**：用 base ASR 在無 bias 條件下跑大規模語料，收集「ASR 自己幻覺出詞表詞」的 occurrence 作為硬負例——直接對準 P3 的 false-accept 分佈，這是合成負例覆蓋不到的。
4. **詞表切分**：train/val/test 的熱詞集合**不相交**，防止驗證器背詞表。

### 4.5 理論鉤子：殘差歸因框架（P11）

殘差分解給出 per-occurrence 的 biasing 成敗歸因——第一次把「biasing 何時有效何時有害」變成可測量的分解：

| 觀測 | 診斷 | 含義 |
|---|---|---|
| 在場 but $r$ 高 | 編碼器問題 | 聲學證據沒被表徵captured（fine-grained 弱點） |
| 不在場 but $r$ 低 | 門控失準 | 校準層需要更多 anti-context 負例 |
| $r$ 中等＋LM 先驗高 | 先驗壓倒 | 典型 false-accept（「cloud」→「cuda」）；應由門控擋下 |
| $r$ 低＋LM 先驗低 | 理想在場 | biasing 應穩定改善 |

這個框架接提案 D（biasing 強度校準理論：後驗 odds 修正）——殘差→後驗 odds 正是「何時推、推多大力」的形式化載體；本論文是 D 的第一個具體實例。也接 P9 的 occurrence 級指標（KeyASRBench KER）。

### 4.6 算力與複雜度分析（估算）

| 項目 | 估算 | 依據 |
|---|---|---|
| 驗證器參數 | ~50–100M | GLaS-JEPA 57M 先例 |
| 編碼器預訓/微調 | 960h–10k 小時無標記音訊，或微調公開 checkpoint | GLaS-JEPA 960h / Audio-JEPA 1/5 data |
| 插入訓練資料 | ~500–2000 小時合成＋真實挖礦 | TCPGen 系配方規模 |
| GPU 總量 | 單節點 8×A100 級，數週 | 上述皆為 sub-100M 模型 |
| 推論開銷 | 每候選詞一次窗口預測（可 batch）；top-K 後才進解碼融合 | AFG-Bias 已驗證此路徑的 RTF 可接受 |

---

## 5. 為什麼是 JEPA

這節是審稿人會問的第一個問題，先把子彈備齊：

| 性質 | 對比學習（BR-ASR 式） | Hard-cluster SSL（HuBERT 式） | JEPA 軟接地（本提案） |
|---|---|---|---|
| 相似候選（同音/near-miss）在 embedding 空間的關係 | 被負例項強行推開——但同音詞在聲學上就是相似的，推開＝學不到真實結構 | 坍縮成同一硬類別，區分資訊丟失 | **保留模糊性**：S-JEPA 實測 predictor entropy 雙峰、大量幀接近兩集群平手（[2606.19398](https://arxiv.org/abs/2606.19398)）；GMM-Anchored JEPA 集群 entropy 98% vs WavLM 式 31%（[2602.09040](https://arxiv.org/abs/2602.09040)） |
| 消歧發生在哪一層 | embedding 層（錯誤的層） | 無法消歧 | **決策層**：殘差＋上下文，符合「聲學模糊、語言消歧」的任務本質 |
| 輸出信號可否校準成機率 | 相似度分數，無校準理論 | 不適用 | 殘差→isotonic 校準→P(在場)，可給 false-accept 控制 |
| fine-grained 判別能力 | 強項 | 中項 | **已知弱點**（Audio-JEPA 自報 KSV/SV 最差）→ 用軟接地＋插入資料微調＋Mode B 設計對治，且設為 R1 風險與 go/no-go 實驗 |

> **誠實聲明：** JEPA 在 fine-grained 判別上的弱點是文獻承認的事實，本提案不是假裝它不存在，而是（1）用 S-JEPA 的軟接地證據論「模糊性保留對 biasing 有利」，（2）把「JEPA 目標 vs 對比目標」做成受控消融（RQ3）——**如果消融結果顯示對比目標在端到端反而更好，論文就改寫成「驗證器/校準」導向的 analysis paper**（殘差信號的價值不依賴encoder 是哪個目標訓出來的）。兩種結果都有可發的結論，這是這個實驗設計的防呆之處。

---

## 6. 實驗設計

> **v2.1 完整實驗計畫**：本節實驗設計依 `docs/V2_FULL_EXPERIMENT_PROGRAM.md` 組織為 6 個工作流（WS1–WS6）：WS1 核心實驗（校準闸 vs heuristic 闸，precision/false-accept）、WS2 多 SOTA 同基準比較（3 層可比性）、WS3 bilingual（英文 rare5k + 簡體中文 AISHELL-1）、WS4 scaling laws（規模從小做大、1k hr 最終最大點）、WS5 完整評測 suite、WS6 tables/figures + 報告。checkbox 隨執行進度更新（核心 Phase 0–6 見 `docs/V2_PRECISION_PLAN.md`）。
>
> **v2.2 pivot（2026-12-24）**：新增 §6.8＝忠实 AFG-Bias 複現（原骨幹＋web-scale 訓練）＋ JEPA-Bias 多骨幹通用性＋補充實驗，執行細節見 `docs/V2_2_PIVOT_EXPERIMENT_PLAN.md`；WS1–WS6 既有結果全部有效（JEPA-Bias disc-head gate 獨立於 strawman CAR baseline，audit 確認）。
>
> **v2.3 修正（2026-12-24，bilingual scope）**：§6.8 的 AFG-Bias 複現升為**雙語對稱**——zh track（AISHELL-1＋KeSpeech→我们的 AISHELL-1）＋ en track（同一 recipe 在英文資料重訓、English-capable backbone→我们的 LibriSpeech rare5k）；比較涵蓋我們的 EN＋ZH 資料集**一起**。原「zh-only／AFG EN=OOD caveat」假設作廢（使用者兩度修正，verbatim 見 plan §0.3）。

### 6.1 研究問題

| RQ | 問題 | 對應缺口 |
|---|---|---|
| **RQ1** | 預測殘差驗證器能否在「在場/不在場/近義詞」三類判別上顯著優於手工驗證器（CAR-style heuristic gate（AFG-Bias-inspired proxy）、VISH、BR-ASR 檢索分數），尤其是在 distractor 掃描（N=0→5000）與 anti-context 集下？ | P3 |
| **RQ2** | 端到端：能否在跨模型（Whisper / Parakeet / 凍結 SpeechLLM）與跨域（LibriSpeech → 真實財報電話）條件下穩定改善 B-WER，同時 U-WER 退化 ≤ 0.2 絕對點（修復 NAM+ 的域外代價）？ | P3＋cbias 復現性危機 |
| **RQ3** | 受控比較：同一架構/資料下，JEPA 軟接地目標 vs 對比目標 vs hard-cluster 目標，哪個對同音詞/相似短語場景（中文＋英文 near-miss）最有利？ | P6＋P11 |
| **RQ4** | 歸因：殘差能否預測 occurrence 級別的 biasing 成敗（對接 KeyASRBench 協議）？「幻覺率-vs-詞表規模」曲線在加驗證器後是否被壓平？ | P9＋P3 |

### 6.2 Base models 與資料集

| 維度 | 設定 |
|---|---|
| **Base models** | Whisper-large-v3、Parakeet-CTC-0.6B（cbias 統一評測協議的兩個骨幹，保證與 cbias 結論可比）＋一個凍結 SpeechLLM（FireRedASR 或 Qwen3-ASR 級）做整合演示 |
| **英文資料** | LibriSpeech＋Rare5k（bias 詞表，cbias 協議）、Contextual Earnings-22（真實域遷移測試——cbias 證明排名在此不遷移，是試金石） |
| **中文資料** | AISHELL-1（AFG-Bias 同款熱詞設定）、ST-CMDS＋自建**中文同音詞壓力集**（附錄 B） |
| **英文 near-miss 集** | 從詞表自動生成音近異詞對（G2P 編輯距離＋音訊近鄰） |

### 6.3 基線

LM shallow fusion（cbias 下唯一跨模型跨域穩定者，必須打）、CTC-WS、AFG-Bias（復現）、BR-ASR（復現）、VISH、CLAS/NAM+（神經 biasing 代表）、裸 prompt（負控，預期復現幻覺退化）、＋無 biasing base。

**【v2.2 baseline audit rescopes（2026-12-24，`docs/BASELINE_FAITHFULNESS_AUDIT.md`，commit 25a5cd0）】** 已跑 arms 的 claim scope 依 audit 逐條修正（P0，no GPU）：
- `car_word/car_utt_gate`＝hand-crafted mel-coverage CAR proxy（`car_baseline.py` docstring 自認）——**STRAWMAN as an AFG-Bias representative**。可聲稱「beats a hand-crafted CAR-style heuristic gate」；**不可聲稱「beats AFG-Bias」**。Relabel「CAR-style heuristic gate (AFG-Bias-inspired)」；忠实 AFG-Bias 對比由 §6.8 WS-A（原骨幹複現）補上後才恢复措辭资格。
- `ctc_ws_gate`＝off-the-shelf CTC alignment-score gate（mechanism 逐行驗證 sound、弱點 genuine 非 bug——pooled-vs-per-row AUC 0.495/0.816 gap＝utterance-level scale swamping），**非** Andrusenko24 的 context-graph spotter＋greedy-comparison 系统（其 precision 机制被 omit）→ relabel「off-the-shelf CTC spotter-score gate (CTC-WS-inspired)」，弱點 claim scope 照 audit §3.1。
- `lm_shallow_fusion`＝LM-weighted **static** hotword boosting（無 decoding 內 LM scoring、無 prefix constraint、β=8 grid-boundary、2× magnitude mismatch）→ relabel「LM-weighted static hotword boosting (ungated)」；claim scope＝ungated-boosting foil，非 Zhao19/TurboBias/Harding23 受约束版本（P1 修：β 延伸＋anti-inclusive selection＋prefix-constrained variant）。
- `ctc_ws_gate` 補丁（C1.2）：base-960h 為 **EN-only** 模型 → 此臂 **EN-only scope** 必須在文中明示（zh 無对应 CTC spotter，除非選 zh CTC 模型重跑——audit §2.2(c)）。
- **【WS-C C1 落地（2026-12-25）】** 上述 relabel 已实施於 display 層：report builder（`scripts/ws6_build_final_report.py` glossary/§7.6）、`run_v2_core.ARM_DISPLAY_NAMES` 映射、各 runner/baseline docstring。**內部 arm KEYS 全部未动**（result artifacts/JSON/configs 向後兼容）。
- Tier-2（CBCB/Trie/DynVocab/PRISM）＝catalogued only、never run——「multi-SOTA」表述 rescopes 為實際覆盖（{boosting proxy, CTC-score gate, CAR-style gate, controls}），或補做至少一個 Tier-2 才升级措辭；X-LANCE Tier-1 promise 未兑现→demote 或 implement；Dyn Vocab attribution 未驗證→cite 前必查。
- **JEPA-Bias 自身實驗不受影响**：disc-head gate 的結論獨立於 strawman CAR baseline（audit 明確認可 v2-core 內部對比在 relabeled claims 下有效）。

### 6.4 指標

- **端到端**：WER / B-WER / U-WER / anti-context score（Zhao 2019）／熱詞 recall・F1／occurrence 級 KER（KeyASRBench）／延遲 RTF。
- **驗證器**：ROC-AUC、FPR@95%TPR、ECE、校準曲線。
- **評測協議**：cbias 式固定 base model＋固定詞表構造；distractor 掃描 $N \in \{0, 500, 1000, 2000, 5000\}$；anti-context 集（Zhao 2019 式＋自建 near-miss）。

### 6.5 消融研究設計（Robustness-First）

設計原則（開跑前寫死）：

1. 每個消融都要能回答「這個設計選擇在什麼條件下會壞」，而不是只報「加了更好」。
2. 每 config ≥3 seeds（Gate 4），報 mean ± std ＋ paired bootstrap 95% CI（統計協議見 §6.5.4）。
3. Robustness 軸 ＝ 提案 §12.9「坑」× survey 的魯棒性缺口（P9：噪聲/遠場/長音頻無人評；P10：詞表漂移）。
4. 消融矩陣以宣告性 YAML 定義（`configs/ablations.yaml`），runner／統計／聚合實作在 `jepa_bias.ablations`（本 repo 已落地，見 `docs/ablations.md`）。

#### 6.5.1 核心消融（設計選擇）

| # | 消融 | 層級 | 回答什麼問題 | 關聯 |
|---|---|---|---|---|
| A1 | 訓練目標 | JEPA 軟接地 / hard-cluster（HuBERT 式 k-means）/ 對比（InfoNCE，BR-ASR 式） | H2（模糊性保留）是否成立？與提案 E 對比路線的正面對決 | RQ3、§5 |
| A2 | 計分模式 | Mode A（僅 presence）/ Mode B（＋反事實差） | 防作弊設計是否必要？近義判別貢獻多大？ | §4.2 |
| A3 | 錨定排程 | on（1.0→0.1@30%）/ off / 常數 1.0 / 常數 0.1 | GMM 接地是否必要？排程敏感度？ | §4.1、S-JEPA 配方 |
| A4 | 訓練資料混合 | 純合成 / ＋挖礦負例 50:50 / 多 TTS / 偽影魯棒訓練 | 合成偽影過擬合（P10） | §12.1、§12.9 |
| A5 | 校準器 | 無（原始分數閾值）/ Platt / isotonic | 校準層貢獻；ECE 與 FPR 控制 | §12.4 |
| A6 | 整合路徑 | logits fusion / 動態詞表激活 / CTC-WS 式 boosting | base model 依賴與延遲 | §4.3 |
| A15 | GMM 組件數 | K ∈ {16, 64, 128} / 無錨定頭 | 錨定容量 vs 坍縮（報 entropy 雙峰診斷） | §4.1 |
| A16 | 模型規模 | encoder ~10M / ~57M；predictor 層數 2 / 6 / 12 | 規模敏感度；附錄 D 初始值驗證 | 附錄 D |
| A17 | 近義取樣策略 | 隨機 / 最難（phoneme ED=1）/ ASR 混淆挖礦 | Mode B 訓練信號品質 | §4.2 |

#### 6.5.2 魯棒性消融（壓力軸）

| # | 魯棒性軸 | 掃描層級 | 測什麼失效模式 |
|---|---|---|---|
| A7 | 控制窗口數 K | {2, 4, 8, 16} | 殘差正規化穩定性（§12.9 坑 1）；K=8 為初始值 |
| A8 | 窗口時長錯配 | jitter ±{0, 15, 30, 50}%；ms/phoneme ×{0.8, 1.0, 1.25} | 快慢說話人分數崩（§12.9 坑 3） |
| A9 | SNR 魯棒性 | 訓練 SNR 固定 {5–25} dB；測試 SNR {0, 5, 10, 15, 20, 25} dB＋未見 RIR | 低 SNR 驗證退化；未見混響泛化 |
| A10 | 速度擾動錯配 | 訓練 0.9–1.1；測試 0.8–1.2 | 擾動分布偏移下的穩定性 |
| A11 | 發聲人保留 | 訓練 V1–V3 / 測試 V4（不相交）＋跨 TTS backend | 音色偽影外洩（§12.9 坑 2）；cross-TTS ≥20% 判據 |
| A12 | Distractor 規模與對抗性 | N ∈ {0, 500, 1k, 2k, 5k, 10k}；近義 phoneme ED ∈ {1, 2, 3} | 對抗性詞表下的門控精度（P3 false accept） |
| A13 | 熱詞新穎性 | 見過詞表 / zero-shot 新詞（詞表不相交，模擬用戶新聯絡人） | 背誦 vs 泛化（P10 冷啟動） |
| A14 | 閘門運行點 | α ∈ {0.1, 0.5, 1, 2, 5}% ＋校準漂移（val→test 分布移位） | B-WER/U-WER trade-off 曲線；閾值穩健性 |
| A18 | Seed 變異 | 所有 config ≥3 seeds | 防止機運結論（Gate 4） |

#### 6.5.3 壓力測試（超出消融矩陣）

| # | 測試 | 協議 | 對應缺口 |
|---|---|---|---|
| S1 | 長音頻漂移 | 5–30 分鐘模擬聽打；per-segment B-WER 漂移＋一致性指標 | P9(2)：長音頻漂移無人測 |
| S2 | 噪聲/遠場（未見） | 模擬噪聲混合（噪聲語料 mix）＋RIR 卷積；詞表鏡像主 benchmark | P9(3)：所有方法只在 clean/read speech 評 |
| S3 | 詞表熱更新 | 推論時新增熱詞（零重訓）；舊詞干擾測試 | P10(3)：詞表版本管理 |
| S4 | 多說話人預覽（extension） | 雙說話人混合，熱詞只屬說話人 2 | P7：說話人-詞表綁定（scope 註明：非本文主實驗） |

#### 6.5.4 統計協議（開跑前寫死）

- **WER 差異**：occurrence 級 paired bootstrap（1000 次重取樣、percentile 95% CI）；正文報點估計、附錄報 CI；無 CI 不做顯著性聲明。
- **occurrence 級決策**：McNemar 檢定（gate verified/not × 方法對）；小樣本精確二項、大樣本常數近似＋連續性修正。
- **驗證器指標**：AUC 報 bootstrap CI；ECE 報每 bin 計數（避免空 bin 誤讀）。
- **多重比較**：A 矩陣家族內 p 值做 Holm-Bonferroni 校正（報調整後 α）。
- **重現帳本**：每條結果綁定 config hash＋seed＋資料版本（`jepa_bias.ablations.runner` 自動生成）。

### 6.6 Benchmarks 與 SOTA 對比

#### 6.6.1 資料集（統一協議）

| 資料集 | 語言 | 角色 | 詞表構造 | 備註 |
|---|---|---|---|---|
| LibriSpeech＋Rare5k 詞表 | EN | 主benchmark | Rare5k：去掉訓練集最常見 5000 詞後的低頻詞（Pundak 2018/Han 2022 譜系，對齊 cbias） | ＋ test-clean/other 作一般 WER guard |
| Contextual Earnings-22 | EN | 真實域遷移 | Earnings 實體列表 | cbias 證明排名不遷移 → RQ2 遷移測試 |
| AISHELL-1（＋熱詞集） | ZH | 國語主benchmark | 對齊 AFG-Bias 500–2000 詞 | 搭配 ST-CMDS |
| SlideSpeech | EN（OpenSLR SLR144 描述；可能含 zh/CS 待複驗） | 長上下文簡報場景 | 對齊 SAP² | SAP²：WER 7.71%、B-WER 相對 -41.1% |
| WenetSpeech（子集） | ZH | 大詞表 | 對齊 Dyn Vocab P&A | 短語級 WER |
| KeyASRBench | EN（production） | occurrence 級 KER | production 短語集 | P9 協議；資料未公開（2026-12-21 驗證），interim 協議先在 Earnings-22＋自建集實作 |
| 自建：中文同音詞壓力集 | ZH | 同音判別 | 附錄 B 五步法 | 200–500 對人工確認 |
| 自建：anti-context 集 | EN＋ZH | false accept | Zhao 2019 ＋ ED≤2 近義 | 所有方法都必須同報 |
| 自建：噪聲/RIR 增廣 | EN＋ZH | 魯棒性（S2） | 鏡像主benchmark詞表 | 噪聲語料 mix ＋ RIR 卷積 |

協議約束（cbias 教訓）：固定 base model、固定詞表構造、固定 distractor 取樣種子、固定指標集——否則排名不可比（survey 證據 1）。

#### 6.6.2 SOTA 基線registry（12 條路線 → 對比策略）

⚠ **誠實規則**（survey 證據 1 的直接後果）：**不同論文的數字互不可比**（base model/詞表/指標皆不同）。下節「論文自報數字」僅供定位參考，永不混入我們的結果表；任何聲稱比較的方法必須在統一 harness 下重跑。分三層：

**Tier 1 — 重跑（程式碼公開）**

| 方法 | Venue/年 | 路線 | 程式碼 | 論文自報關鍵數字（⚠ 不可比） |
|---|---|---|---|---|
| CTC-WS | IS 2024（NeMo 標配） | CTC word-spotting 後處理 | NeMo 公開 | 分數比對壓制 false accept、免重訓 |
| LM shallow fusion / boosting | NGPU-LM IS 2025；KMP IS 2024；TurboBias | 解碼側 boosting | NeMo 生態 | cbias：唯一跨模型＋跨域穩定改善；NGPU-LM 消除 greedy/beam >50% 差距、overhead <7% |
| CTC-Assisted LLM | X-LANCE 2024-11 | SpeechLLM＋CTC 過濾 | SLAM-LLM 組織公開（M1 驗證確切 repo） | LibriSpeech WER/B-WER 1.27/3.67（clean）、2.72/8.02（other）；2000 詞表仍穩 |
| Base models | — | — | Whisper-large-v3、Parakeet-CTC-0.6B、FireRedASR 公開 | cbias 協議要求 ≥2 bases |

**Tier 2 — 重實作（開放論文、spec 足夠）**

| 方法 | Venue/年 | 路線 | 重實作依據 |
|---|---|---|---|
| AFG-Bias | IS 2026 | 聲學融合門控 | ISCA 開放取用；CAR＋gating＋sparse mask spec 完整；**最直接對手**（與我們的 fusion 路徑共享骨架，重實作成本可控） |
| CBCB | IS 2024 | 國語同音詞檢測 | ISCA 開放取用；confidence 變異係數檢測＋級聯 SF spec 明確 |
| Trie deep biasing ＋ SF | Le 2021（Meta） | Trie＋淺融合 | ISCA 開放取用；串流設計 |
| 動態詞表激活 | Dyn Vocab P&A 2025 | 動態詞表 | 相對 WER -28.31%（LibriSpeech）/-23.49%（WenetSpeech）、短語 WER -72.04%/-75.69%（⚠ 他們的協議） |
| PRISM | EMNLP 2023 | 推論時適應 | ACL Anthology 開放；免重訓、實體錯誤 -36% |

**Tier 3 — 僅引用（程式碼未公開/工業內部）**

NAM+（ICASSP 2023）、CALM（ICASSP 2026）、GLCLAP＋GRPO（阿里 2025-12）、RLBR（ICASSP 2026）、DARAG（ACL 2025）、SAP²（AAAI 2026）、OWSM-Biasing（IS 2025）、DYNAC、WCTC（IS 2025）、串流 CTC-WS（2026）、IBM common-word cues（ICASSP 2026）、UGPCB（IS 2026）、PronCFT（2026）、多發音 trie（APSIPA 2025）、Gong IS 2024、Retrieve-and-Copy（EMNLP 2023）、VISH（2026-10，待驗證）、BR-ASR（IS 2025，待驗證）、EHRA（LREC-COLING 2026，待驗證）、CopyNE（ACL 2024，待驗證）、LLM-HB（IS 2026，語碼切換熱詞 biasing，待驗證）。

**關鍵引用數字**（僅定位用，⚠ 不可比）：BR-ASR 2000 詞表 B-WER SOTA 2.8%/7.1%（相對改善 45%）、200K 詞表僅退化 0.3/2.9%；GLCLAP top-2 最優（top-10 反傷：Media KER 11.99→15.21）、GRPO KER 8.29、句准 72.99→85.78；AFG-Bias FireRedASR 相對 CER -51.0%、OSUM -74.1%、AISHELL-1 F1 +5.4；EHRA B-CER 39.16→16.96 且 O-CER 2.09→1.88；VISH Best-F1 +11.7；NAM+ in-domain -12.6% 但 OOD +20%（域外代價）；CBCB 國語 CER -31.2%、B-CER -52%。

**M1 任務**：逐一驗證 Tier 2/3 的程式碼可用性（arXiv 頁＋GitHub＋作者頁），據實升降層；registry 以 `jepa_bias.benchmarks.registry`（程式碼）為準，文件只是快照。

#### 6.6.3 對比協議

1. **統一 harness**：cbias 式固定 base model × 固定詞表構造 × 固定 distractor 取樣種子 × 固定指標集（`configs/eval_protocol.yaml`）。
2. **主表**：行＝方法（JEPA-Bias＋Tier 1＋Tier 2 重實作），列＝資料集 × {B-WER, U-WER, WER, anti-context, occurrence KER, hotword F1} ＋ RTF；cell＝mean ± std（3 seeds），bootstrap CI 進附錄。
3. **魯棒性圖**：gate precision（FPR@固定 recall）vs N 曲線（A12）；SNR 掃描曲線（A9）；發聲人保留長條圖（A11）。
4. **校準圖**：每個 α 運行點的 reliability diagram（A14）。
5. **消融表**：A1–A18 全矩陣 × ≥3 seeds，Holm-Bonferroni 調整後 p 值。
6. **所有表附 config hash 帳本**（重現性）。

#### 6.6.4 預期排序與可證偽預測（pre-registration）

為防止「事後圓 Story」，開跑前寫下預測（runner 會把這些預測與結果一併入帳本）：

- **P-a**：統一 harness 下，JEPA-Bias 的 B-WER 改善 ≥ AFG-Bias 重實作（Mode B 反事實差＋校準門控 vs 其手工 CAR 門控）。
- **P-b**：U-WER 退化 ≤ 0.2 絕對點（NAM+ 對照：其 OOD +20%）。
- **P-c**：中文同音壓力集上，軟接地（A1-JEPA）≥ 對比路線（與提案 E 的正面對決）。
- **P-d**：gate precision（FPR@95% recall）在 N 到 5000 前不退化（shallow fusion 對照：非單調）。

任何一條被證偽 → 如實記錄、觸發 §8 對應備案，不改預測遷就結果。

### 6.6.5 條件對齊硬條款（Rigor）

**規則**：所有要用來與對手公開數字比較的 JEPA-Bias run，必須同時滿足該對手 benchmark 條件的**所有維度**——dataset＋split、base model 家族、詞表構造協議、distractor 掃描覆蓋、指標定義、解碼模式、seed 數、anti-context 回報。這個對齊由 `jepa_bias.eval.conditions` **機械化檢查**（條件 profiles 在 `configs/experiment_conditions.yaml`，CI 檔住），不是文件層面的口頭 agreement。

條件 profile 摘要（完整表與出處見 `docs/experiment_conditions.md`）：

| Profile | Dataset＋split | Base model | 解碼 | 指標 | Seeds | Anti-context |
|---|---|---|---|---|---|---|
| cbias_unified | LibriSpeech（test-clean/other）＋Earnings-22 | Whisper-large-v3、Parakeet-CTC-0.6B（凍結） | greedy＋beam 都報 | WER/B-WER/U-WER/anti-context | ≥3 | 必須 |
| afg_bias | AISHELL-1 | FireRedASR（＋2 個 LLM-ASR backbone） | greedy＋beam | hotword F1/recall、CER | ≥3 | 必須 |
| dyn_vocab | LibriSpeech＋WenetSpeech | paper-internal（經 cbias base 對齊） | greedy＋beam | WER/phrase WER | ≥3 | 必須 |
| cbcb | AISHELL-1 | paper-internal | greedy＋beam | CER/B-CER | ≥3 | — |
| sap2 | SlideSpeech＋LibriSpeech | paper-internal | greedy＋beam | WER/B-WER | ≥3 | — |
| keyasrbench | 資料未公開（interim：Earnings-22＋自建） | — | greedy＋beam | occurrence KER | ≥3 | 必須 |
| llm_hb | AISHELL＋SlideSpeech（CS） | — | greedy＋beam | MER/B-MER/B-CER | ≥3 | — |

**解碼條件**：cbias 證據顯示 greedy/beam 差距可 >50%（NGPU-LM 的動機）→ 所有比較兩種模式都報；exact beam width 在 M1 待驗證清單（不猜）。

**偏差規則**：只允許「宣告的延伸」、不允許「替換」——

- distractor 掃描延伸到 N=10000（超出 cbias 的 5000，A12）；
- 自建壓力集（中文同音、anti-context、噪聲/RIR）**與**對手集併列回報，永不取代；
- MUSAN 噪聲＋合成 RIR（S2）是新增維度（無對手做過，P9 缺口）。

所有偏差進實驗 ledger（config hash＋seed＋dataset manifest 版本）。

**M1 待驗證清單**（驗證前受影響的比較降級為 cite-only）：各 benchmark exact beam widths、Earnings-22 split 慣例、Rare5k tie-breaking 細節、SlideSpeech 語言組成、MER normalization 慣例、cbcb 級聯強度設定。

**誠實紅線**（沿用 §6.6.2）：對手自報數字永不進我們的結果表；所有聲稱的比較都是統一 harness 下的重跑數字。

### 6.7 Scaling Laws（v2.0 重構——encoder 預訓練規模從小做大，最終最大點 = 1k hr）

> **v2.0 重構（使用者指定）**：規模**從小做到大**——像之前的學習曲線（9.75h → 116h）一样**逐級放大**，每個规模点跑同一校準闸训练/评测协议 + 記錄 precision/false-accept + B-WER，画 scaling 曲線；**最終最大點 = 1k hr data（960h build）**。详見 `docs/V2_FULL_EXPERIMENT_PROGRAM.md` WS4。
>
> **主軸（v2.0）**：**JEPA 校準式預測驗證闸**的 precision/false-accept 效能是否隨 encoder 預訓練數據規模 scale？（Mode A presence 已可分：disc head 0.744、utt-gate AUC 0.9877。）梯隊：9.75h（rare5k 子集，encoder 已有）→ 116h（rare5k 全量，encoder 已有）→ 960h（LibriSpeech full ~945h，**1k hr 最終最大點**，預訓練重跑進行中）；verifier config 完全對齊（seed 集合 {20261221,22,23}）、只變 encoder 規模、每點 ≥3 seeds；記錄校準闸 presence AUC / precision / false-accept / ECE / B-WER vs heuristic 闸（CAR）。
>
> **下方 Mode B 聲學近錯詞學習曲線保留為邊界/負面結果（RC1）**——Mode B 是死方向（v2.0 主軸是 Mode A 校準闸），該學習曲線僅為 rigorous 邊界、非主軸成敗判據。

**動機**：RQ1 的 Mode B 負面結果（§7 Gate 2）一個關鍵替代解釋是「驗證器訓練資料／encoder 預訓練規模不足」。為 rigorous 排除／確認這個解釋，設計資料規模學習曲線：encoder 預訓練資料 9.75h → 116h → 960h（LibriSpeech rare5k → full），verifier config 完全對齊（8000 steps／λ_m 2.0／seed 集合 {20261221,22,23}）、只變 encoder 規模，每點 ≥3 seeds。

| Encoder 預訓練規模 | Mode B AUC（mean±std, 3 seeds） | CAR | 備註 |
|---|---|---|---|
| 9.75h（rare5k 子集） | 0.5267 ± 0.0105 | 0.5994 | config-matched 8000/2.0 |
| 116h（rare5k 全量重切） | 0.5152 ± 0.0133 | 0.5994 | 10.7× 規模、無改善（Δ=-0.012 < 1 std） |
| 960h（LibriSpeech full, ~945h train） | （進行中） | 0.5994 | batch 1024 大規模預訓練 |

**判讀（pre-registered）**：若 960h 仍 ~0.5 →「規模救不了 Mode B」定論（ed-1 近錯詞對這個驗證器架構是根本性難題），負面結果穩固入論文；若 960h 顯著上升 → 規模在極端處有意義（學習曲線拐點），是另一種有價值的發現。兩種結果都誠實記錄（§5 誠實聲明路線）。這也直接回應 P6（相似短語區分）：Mode B 失敗本身是 P6 結構性難度的證據。

### 6.8 v2.2 Pivot（v2.3 修正：雙語對稱 scope）：忠实 AFG-Bias 複現 ＋ JEPA-Bias 多骨幹通用性（2026-12-24）

> 完整執行細節（checkbox、VRAM 預算、里程碑、風險備案、诚实账本）見 **`docs/V2_2_PIVOT_EXPERIMENT_PLAN.md`**（v2.3 revision：§0.3 修正記錄、§3 A4.4/A5 en track）。本節是 proposal 層級的定義。

**動機（使用者 pivot，verbatim intent）**：「我犯了個錯」——把 AFG-Bias 適配到 Whisper 是錯的決定。原論文 AFG-Bias 的 CAR/gate riding on **web-scale 預訓練 adapter＋embedding 幾何**；Whisper 無共享跨模態空間，適配版只能用 ~1.3–2.8k 詞 contrastive 訓練自補空間 → 資料規模限制具現化（`docs/AFG_BIAS_WHISPER_ADAPTATION.md` §8：EN retrieval retr@5 0.35 → bias direction 不轉移到未見 BPE 詞 → recall-inert；zh retr@5 0.77 → 會convert）。**修正**：(a) 忠实複現回原骨幹＋原訓練規模執行；(b) JEPA-Bias 的多骨幹通用性升格為貢獻。**v2.3 第二輪修正（2026-12-24）**：(c) 「我們的datasets也要一起比較」——EN＋ZH 一起；(d) AFG-Bias 方法 language-agnostic——EN 用同一 recipe 在英文資料上重訓（非 OOD caveat）。

#### 6.8.1 WS-A：忠实 AFG-Bias 複現（headline baseline）

- **原骨幹**（優先序）：**FireRedASR**（論文主要骨幹；LLM-L 8.3B＝Encoder-Adapter-LLM、AED-L 1.1B；GitHub FireRedTeam/FireRedASR，Apache-2.0；HF `FireRedTeam/FireRedASR-LLM-L`＋`-AED-L`；LLM-L 需 Qwen2-7B-Instruct）→ **OSUM**（GitHub ASLP-lab/OSUM；Whisper-encoder＋Qwen2-LLM；論文自報 50.5K hr 訓練）→ **Kimi-Audio**（GitHub MoonshotAI/Kimi-Audio；12.5Hz audio tokenizer＋LLM；weights released）。
- **web-scale 訓練**：**AISHELL-1（~178h，已在手）＋ KeSpeech（NeurIPS 2021 D&B：1542h、27,237 speakers、34 cities、國語＋8 子方言；GitHub tzyll/KeSpeech；⚠ 需 usage agreement）≈ 1720h＝論文訓練規模**。
- **在我們的資料集上跑（v2.3 修正：雙語對稱——原「zh-only／EN=OOD caveat」假設作廢，見 §0.3 of plan）**：
  1. **比較涵蓋我們的資料集一起（使用者指示 (1)：「我們的datasets也要一起比較」）**——英文
     （LibriSpeech rare5k）＋中文（AISHELL-1）bilingual 同一張 headline 比較表；
  2. **AFG-Bias 方法 language-agnostic（使用者指示 (2)：「the same setup trained in English is
     feasible」）**——**zh track**：AISHELL-1＋KeSpeech（per paper）訓練→我們的 AISHELL-1 held-out；
     **en track（v2.3 新增）**：**同一套 recipe**（CAR＋gating＋sparse-mask logits fusion）在英文資料
     （LibriSpeech 或更大英文語料＋英文熱詞）上重訓、English-capable backbone（resume code：frozen
     Whisper-large-v3，dev 實測 WER ~1.25%）→我們的 **LibriSpeech rare5k held-out** 評估（N-sweep
     ＋anti-FA，3 seeds 20261221-22-23）——EN 結果**不是 OOD caveat，而是對稱複現 track**；
  3. **train/test 分離**：zh track——module 在 AISHELL-1 **TRAIN split**＋KeSpeech 上訓、在 **held-out
     test**（我們的 AISHELL-1 test set，disjoint）上評；en track——訓練熱詞池（rare-domain ~4.7k 詞）
     與評估 target blocks（gate/e2e）disjoint **硬斷言**（resume code `afgbias_en.py` 已實作）；
     附 speaker-overlap 掃描（AISHELL-1 400 speakers ∉ KeSpeech 訓練池，實測記錄）＋沿用 WS3 詞表
     disjoint 紀律；
  4. **FireRedASR 優先**（zh track），OSUM/Kimi 跟進。
- **複現 code resume point（commit 761c243，stalled subagents 的產物 preserved；兩個複現 subagent
  正以雙語對稱 scope 续跑）**：zh——`afgbias_firered.py`＋`run_afgbias_firered.py`（**20 unit tests
  通過**；carprobe 早期訊號：SeACo Dev、真熱詞 vs 20 distractors、**retrieval@5=0.950、pairwise
  AUC=0.971**（**frozen-backbone retrieval 探針數字、非端到端結果——引用時必須標明**），τ=3、**native FireRedASR adapter 空間、frozen backbone、NO training**）；en——
  `afgbias_en.py`＋`run_afgbias_en.py`＋`afgbias_en_verify.py`（rare-domain ~4.7k 詞訓練池 builder＋
  cache/trainproj/taucal/trainmod/alpha stages；EN-scale smoke feature cache 8/80 中斷點）。
  **KeSpeech 取得性实查（resume subagent）**：本 server 無法拉取（官方 Baidu Pan behind usage
  agreement；HF mirrors 僅 test-split；modelscope.cn unreachable）→ zh track fallback＝AISHELL-1
  TRAIN only（~150h、120,418 utts ≈ paper 9% 數據量）＝**deviation #1** 如實標記；若使用者能親自
  取得 KeSpeech 再升級 paper-scale（≈1720h）重跑。
- **忠实度定義**：CAR Eq.1-2（sliding-window token-level max cosine＋max-mean）、HotwordModule（per-hotword LSTM、HotWordAttn/AcousticAttn、GateMLP+BCE λg=0.2）、sparse-mask logits fusion、論文超參起點（α=0.4、K=5、τ=3——τ 是 adapter frame 單位，逐骨幹可能需 recalibration，記錄為 deviation）；**關鍵差异 vs Whisper 適配**：跨模態空間是骨幹 adapter 自带的 web-scale 幾何（inherited），不是我們訓練的 projector（learned）——`afgbias_whisper.py` 的 mechanism 实作（Eq.1-2、module、fusion、unit tests）可复用，只換空間來源。
- **預 Registered 判據**：① pipeline end-to-end 跑通（paper-scale 訓練＋held-out 評估＋分离断言）；② 方向性複現＝held-out disjoint 詞上 recall 增益 vs no_gate＋FA suppression（anti-FA≈0）；③ web-scale 幾何的 unseen-word retr@5 显著優於 learned-space 基线（0.35/0.77）——**若不然如實記錄**（更深發現：骨幹幾何本身不 transfer 到我們詞表域）；④ **不要求與論文表格数字 parity**（協議不同：我們的 insertion-based e2e vs their domain sets；論文自報 −51.0%/−74.1% 永不进我们的结果表）。

#### 6.8.2 WS-B：JEPA-Bias 多骨幹通用性（NEW CONTRIBUTION）

- **貢獻命題**：「**One calibrated gate, N frozen backbones**」——闸本体（JEPA 表徵判別頭 → isotonic/Platt 校準 → target-FPR 運行點）計算的是「音訊×熱詞」對、**backbone-agnostic**；適配新骨幹只需換 (i) 候選生成来源與 (ii) 注入路徑：LLM-ASR（FireRedASR-LLM/OSUM/Kimi）→ logits fusion／prompt-side；AED（FireRedASR-AED）→ 動態詞表／span boosting（复用 `src/jepa_bias/integration/dyn_vocab.py`）；Whisper → 既有 logits fusion。
- **證據表**：cross-backbone × {FPR@95%TPR、AUC、ECE、anti-FA、recall}，同一 held-out 協議（**v2.3：bilingual——zh AISHELL-1＋en rare5k 兩欄**）＋同 seeds（20261221-22-23）——versatility claim＝**跨骨幹 precision/false-accept 一致性**（判據沿用 v2 core：FPR@95%TPR −30% 或 AUC +0.05 vs CAR-style、ECE<0.05）。
- **诚实 scope**：候選生成 per backbone 不同（文內說清每个骨幹的 candidate 來源）；某骨幹 transfer 失敗→boundary result 如實入論文；minimum viable versatility＝FireRedASR＋Whisper（2 骨幹），OSUM/Kimi 覆盖度如实标注。

#### 6.8.3 WS-C：補充實驗（audit＋novelty 落地）

P0 relabel（CAR/CTC/LM arms，§6.3 rescopes）＋ P1 強化（β 延伸、prefix-constrained boosting、CTC first-pass comparison、zh parity、registry hygiene）＋ novelty 措辭落地（§3.2 四條必引、H3「guarantee」修正、P-c framing）＋ stretch：LTT/CRC conformal threshold selection（給 distribution-free backing）。**Whisper 適配結果的論文角色（C4.1，已落地）**：**deviation/ablation 節、不当 headline baseline**——learned-space（~1.3–2.8k 詞 contrastive projector）vs web-scale adapter 幾何的對照證據：EN recall-inert（0.117–0.140 ≈ no_gate，3 seeds；N=0 clean conversion ≈ 0.003）、zh converts（retr@5 0.77 → recall 0.413 @ N=100）、unseen e2e retrieval@5 0.35 EN / 0.77 zh——root-cause 证据直接 motivate WS-A 忠实複現（見 `docs/AFG_BIAS_WHISPER_ADAPTATION.md` 状态横幅＋§8）。

#### 6.8.4 算力（GPU0＋GPU1）

GPU1（RTX PRO 6000, 95GB）主力；GPU0（他人 Qwen4 serve，33–59GB 浮動）**仅在 serve guard 監控下、VRAM 餘裕足夠時**跑輕量 eval（机制已驗證：`experiments/ws3_gpu0_serve_guard.py`，WS3 期间 serve 全程未受扰）；绝不动 serve。VRAM 估算（runtime 实测为准）：AED-L ~3–4GB、LLM-L ~20GB 級（Qwen2-7B ~15–16GB fp16）、OSUM ~18–22GB 級、Kimi-Audio-7B ~16–18GB 級。本 pivot 文件任務 CPU-only。

---

## 7. 成功標準

開跑前先寫死、可證偽：

- **RQ1**：近義 anti-context 集上，FPR@95%TPR 相對 CAR-style heuristic gate（AFG-Bias-inspired proxy；**非忠实 AFG-Bias——忠实對比待 WS-A**）**降低 ≥30%**（或 ROC-AUC +0.05 以上），且 N=2000 distractor 掃描下增益不消失；校準後 ECE < 0.05。
- **RQ2**：B-WER 改善至少平 strongest baseline（統一 harness 下預期是 LM-weighted static boosting 或 CAR-style gate；忠实 AFG-Bias 對比待 WS-A 落地後才納入判據），同時 U-WER 退化 ≤ 0.2 絕對點；在 Earnings-22 上改善方向與 LibriSpeech 一致（遷移性測試）。
- **RQ3**：中文同音壓力集上，JEPA 軟接地變體的 B-CER 改善 ≥ CBCB 級聯（中文 -31.2% CER 量級）且不需 G2P。
- **RQ4**：殘差與 occurrence 級成敗的秩相關 ≥ 0.4；加驗證器後「B-WER 改善-vs-詞表規模」曲線斜率顯著變平。
- **Go/no-go**：M2 結束時若 RQ1 驗證器 AUC 不敵手工 CAR（且 Mode B 也救不回來），觸發 §8 R1 備案（殘差作為輔助信號疊加在現有骨架上），論文定位改為 analysis＋hybrid。**【v1.5 結果 2026-12-22：已觸發——Mode B AUC 0.515–0.527 < CAR 0.599＋0.03＝0.629、present≈nearmiss 無 ≥2σ 間隔；9.75h→116h 學習曲線（10.7×、config-matched、3 seeds）無改善（0.527→0.515，noise 內）。R1 已執行：定位改 Mode A＋analysis＋hybrid。】**

**【v2.0 方向錨定 2026-12-22：經深度 survey + 使用者決策，主軸定為「JEPA 校準式預測驗證加在 SOTA biasing（AFG-Bias 式 CAR + plug-in）之上、專攻 precision/false-accept」。實測狀態：① Mode A presence 闸有效——disc head present-vs-absent 0.744、utt-gate AUC 0.9877、TPR 0.815–0.90 @ 1% FPR（precision-gating 核心能力已驗證）；② Mode B near-miss 聲學消歧確定不可行（RC1，expB 決定性：真 w′-inserted 訓練下 pv-nearmiss 0.525、l_disc 平台 0.56）→ 列為 rigorous 邊界/負面結果；③ CAR 基線（AFG-Bias-style）已重現、E2E 協議修復（b_tokens>0）、校準基建（isotonic/Platt + target-FPR）就緒。RQ1–RQ4 維持如上（precision/false-accept 對 AFG-Bias CAR 的優勢是主判據）；near-miss 相關判據（RQ3 中文同音、Mode B 間隔）降為邊界探索、非主軸成敗。】**

**【v2.3 pivot 成功標準（2026-12-24 修正：雙語對稱 scope；原文 v2.2 見 git History；詳見 `docs/V2_2_PIVOT_EXPERIMENT_PLAN.md` §7）】**
- **WS-A（忠实複現——雙語對稱 zh＋en 兩 track）**：① faithful pipeline 在 **FireRedASR（zh track）
  ＋English-capable backbone（en track，resume code：Whisper-large-v3）** 上各自 end-to-end 跑通
  （zh：AISHELL-1 TRAIN（＋KeSpeech，若取得；fallback deviation #1 如實標記）訓練、held-out test
  評估；en：英文訓練資料＋英文熱詞、rare5k held-out 評估；train/test 分離＋speaker-overlap／詞表
  disjoint 断言通過）；② 方向性複现（**雙語各一**）：held-out disjoint 詞上 hotword recall 增益
  vs no_gate＋FA suppression（anti-FA≈0）——zh 在 AISHELL-1、en 在 rare5k，**两結果入同一張比較表**；
  ③ web-scale adapter 幾何的 unseen-word retrieval retr@5 显著優於 learned-space 基线（Whisper 適配
  实测 0.35 EN/0.77 zh）——zh carprobe 早期訊號（761c243：0.950/0.971；**frozen-backbone retrieval
  探針數字、非端到端結果——引用時必須標明**）支持，端到端仍須實測；若不然如實記錄為更深發現；④ 不要求與論文表格数字 parity（協議不同）。
- **WS-B（多骨幹通用性）**：⑤ JEPA-Bias 闸在 ≥2 個新骨幹（FireRedASR＋OSUM/Kimi 其一）上維持 precision 優勢（FPR@95%TPR −30% 或 AUC +0.05 vs CAR-style、ECE<0.05，同 v2 core 判據）→ versatility claim 成立；某骨幹失敗→boundary result 如實入論文；⑥ **bilingual headline 比較表（v2.3）**：{faithful AFG zh track、faithful AFG en track、JEPA-Bias、controls} × {EN rare5k、ZH AISHELL-1} 同一 harness 兩欄併列（plan A4.4/B2.4）。
- **WS-C（补充）**：⑦ P0 relabel 在 paper draft 前全部完成；所有 claim scope 与 audit verdict 一致；⑧ novelty 四條必引（Kwok 2025、Alexandridis 2023、One Gate Two Channels、KWS FA line）進 related work，「guarantee」措辭按 §2.3 H3 修正处理。

---

## 8. 風險與備案

| # | 風險 | 備案 |
|---|---|---|
| R1 | **JEPA fine-grained 弱點**（Audio-JEPA 自報 KSV/SV 最差）拖垮驗證器 **【v1.5：已實現——Mode B 近錯詞判別 ~0.5、規模救不了】** | 三層緩衝：軟接地錨定＋插入資料微調＋Mode B 反事實設計；仍不行→殘差降級為「現有聲學骨架上的輔助門控信號」（novelty 保留：沒人做過殘差門控），論文重心移到 RQ3/RQ4 分析。**【v1.5：備案已執行——Mode A presence 偵測（absent 可分、贏 CAR）為正面主軸＋RQ3/RQ4 分析＋hybrid；Mode B 負面結果 rigorous 入論文】** |
| R2 | 合成插入資料偽影（P10：過擬合合成聲學） | 多 TTS 混合、真實挖礦負例、偽影魯棒訓練（keyword-aware loss 系）；評測一律在真實語料上 |
| R3 | 算力超預期 | GLaS-JEPA 先例（960h/57M）＋公開 checkpoint 微調路線；驗證器與 base model 解耦，最壞情況只用 ~2k 小時插入資料訓驗證器 |
| R4 | 並發novelty（別人先發表 JEPA×biasing） | 設 arXiv alert（JEPA、contextual biasing、hotword）＋定期查 jepa.wiki；2026-12-20 檢索為空白，窗口至少開到 M2；若被佔領，RQ3/RQ4 的分析貢獻仍獨立成立 |
| R5 | SpeechLLM 整合變數大 | 論文主張力放在凍結 CTC/AED（Whisper/Parakeet，cbias 協議）；SpeechLLM 作為 extension section，不押注主結論 |

---

## 9. 時間表與里程碑

2027 起算，可壓縮：

| 時間 | 里程碑 | 交付物 |
|---|---|---|
| **M1**（2027-01） | 基建 | cbias 評測 harness 復現、TTS 插入資料管線、false-accept 挖礦、基線復現（AFG-Bias/BR-ASR/shallow fusion） |
| **M2**（2027-02） | 驗證器 v0 | 編碼器＋驗證器訓練；RQ1 驗證器-only 評測 → **go/no-go 決策點** |
| **M3–M4**（2027-03~04） | 主實驗 | RQ3 目標受控消融；端到端整合 v1；RQ2 主表（跨模型×跨域） |
| **M5**（2027-05） | 分析 | RQ4 歸因分析＋校準＋anti-context 魯棒性；中文同音壓力集實驗 |
| **M6**（2027-06） | 投稿 | ASRU 2027 投稿（截稿日需查 CFP 確認，往年中段）；或壓縮時程衝 ICASSP 2028（預計 2027-09 截稿） |

---

## 10. 投稿策略

- **主線（v1.5：ACL）**：ACL（主會或 Findings）——以「rigorous 負面結果＋表徵學習敘事＋分析貢獻」定位：Mode B 反事實差的規模學習曲線負面結果（config-matched＋3-seed＋pre-registered §6.7）、Mode A presence 殘差偵測、JEPA 模糊性保留表徵。ACL/EMNLP 對 analysis paper＋新敘事接受度高；純 speech biasing 在 ACL 主會較少見，故敘事重心擺在預測式驗證與表徵學習的一般性貢獻（非純 speech engineering）。
- **語音場備選**：SLT 2027／ASRU 2027／ICASSP 2028——純 speech biasing 的自然歸宿（survey 顯示 ASRU 接收個人化/多說話人 biasing；ICASSP 審稿人熟悉 GA loss/NAM+/RLBR 賽道）。若 ACL 敘事受挫，語音版（Mode A＋端到端）投這些。
- **Stretch**：NeurIPS 2027 或 ICLR 2028，用「predictive verification 作為 SSL 的新應用＋模糊性保留表徵」的表徵學習敘事——survey 的 A 級會議調查：NeurIPS/ICML/ICLR 主會至今零篇 biasing 論文，JEPA 敘事是現成橋樑。同一個工作，語音版投 SLT/ASRU/ICASSP，表徵/分析版投 ACL/EMNLP/NeurIPS/ICLR，敘事重心不同即可。
- **截稿日聲明**：以上 venue 時程為依往年慣例的推估，投稿前以官方 CFP 為準。

---

## 11. 與既有提案 A–F 的關係

（2026-12-16 提案集，桌面 `contextual_biasing_asr_research_proposals.html`）

| 既有提案 | JEPA-Bias 的關係 |
|---|---|
| **A** 幻覺度量＋聲學門控抑制 | A 問「幻覺率曲線長什麼樣、如何用聲學證據壓」；JEPA-Bias 給出具體的 learned verifier 實現＋校準理論鉤子——**A 的度量協議可直接復用到 RQ4** |
| **C** Retrieval-aware biasing | 驗證器分數是檢索 top-k 的可學習門；C 的 recall@k→B-WER 損耗函數是 JEPA-Bias 接入檢索時的評測工具——互為補件 |
| **D** Biasing 強度校準理論 | 殘差→後驗 odds 修正正是 D 想要的「何時推、推多大力」的形式化載體；本論文是 D 的第一個具體實例 |
| **E** 發音感知對比學習 | **路線對立點：**E 用對比學習對抗 prior suppression，JEPA-Bias 論點正是「對比會破壞同音模糊性」——RQ3 受控消融就是兩條路線的正面對決，無論誰贏都是好論文 |
| **B** 統一評測基準 / **F** 串流 Pareto | 無衝突；B 的評測協議是 JEPA-Bias 的評測基建，F 是 JEPA-Bias 的串流擴展方向 |

**定位**：若把 A–F 看作六個獨立選題，JEPA-Bias 是「A 的度量＋D 的校準＋E 的反面路線」用一個 JEPA 骨架統一起來的方法論文——也是六案裡唯一有「新架構敘事」的案件，最接近能上 general AI 會的形態。

---

## 12. 實作細節規劃與驗收標準

> 本節把 §4 的方法論翻成可執行的工程規劃：每個步驟按【動作】【交付物】【驗收標準】組織，M1–M6 里程碑對應 Gate（§12.7）；超參數初始值見附錄 D。**所有數字都是 starting values（起點值），以 val 集校準為準，不是任何論文的結論。**

### 12.0 步驟 0：Repo 與環境（第 0 週）

**動作**

- Repo 骨架如下；config 驅動實驗（Hydra/OmegaConf），所有結果綁定 config hash＋seed
- 環境：PyTorch 2.x＋bf16 混精；Whisper 走 transformers；Parakeet 走 NeMo；fork cbias 工具包（[arXiv:2612.12661](https://arxiv.org/abs/2612.12661)）作為統一評測基線
- 實驗追蹤（wandb/tensorboard）；每個 RQ 一支 one-command 重現腳本（`scripts/run_rq*.sh`）

```
jepa-bias/
├── configs/             # 每個實驗一份 YAML（encoder/verifier/eval）
├── data/
│   ├── prep/            # 語料下載、重取樣、VAD 分段
│   ├── insertion/       # TTS 插入管線（§12.1）
│   └── mining/          # false-accept 挖礦（§12.1）
├── models/
│   ├── encoder.py       # S-JEPA 式聲學編碼器（微調/預訓）
│   ├── predictor.py     # 條件預測器 P
│   ├── text_tower.py    # phoneme/子詞塔 T_text
│   └── calibrator.py    # isotonic/Platt 校準
├── training/
│   ├── losses.py        # L_pred / L_margin / L_anchor
│   ├── masking.py       # 窗口遮罩與時長估計
│   └── train_verifier.py
├── eval/
│   ├── cbias_harness/   # cbias 統一評測 fork
│   ├── verifier_eval.py # ROC-AUC / FPR@TPR / ECE
│   ├── e2e_eval.py      # WER / B-WER / U-WER / anti-context
│   └── attribution.py   # RQ4 殘差 × occurrence 成敗
├── integration/
│   ├── logits_fusion.py # AFG-Bias 式 logits 注入（凍結 M）
│   └── dyn_vocab.py     # CTC/AED 動態詞表激活
└── scripts/             # run_rq1..rq4.sh、reproduce.sh
```

**交付物**：可跑的 repo 骨架＋smoke test。

**驗收標準（Gate 0）**

- [ ] smoke test：10 分鐘合成樣本端到端跑通（編碼→評分→校準→注入→解碼）無錯誤
- [ ] cbias harness 在 Whisper-large-v3＋LibriSpeech 上重現其論文基線數字（±0.3 絕對 WER 容差）
- [ ] 固定 seed＋config hash 生效：同 config 兩次執行結果一致

### 12.1 步驟 1：資料管線（M1）

**動作**

1. **語料準備**：英文＝LibriSpeech（train-clean-100/360 供編碼器預訓；test-clean/other 供評測）；中文＝AISHELL-1＋ST-CMDS。統一重取樣（16 kHz 單聲道）、VAD 分段（目標 5–30 秒）
2. **熱詞詞表構造**：英文＝Rare Words 500/5k 協議（與 cbias 對齊）＋Contextual Earnings-22 詞表；中文＝AISHELL-1 熱詞集（與 AFG-Bias 對齊）500–2000 詞；**train/val/test 詞表不相交**（按詞頻帶分層 70/10/20）
3. **TTS 插入**：3–5 種開放 TTS 發聲人（中英各 ≥3）；插入位置優先用 VAD 邊界、否則隨機；SNR 5–25 dB；速度擾動 0.9–1.1×；30% 機率加 RIR 房間脈衝卷積；目標插入率 15–30% 語句含 ≥1 occurrence
4. **近義負例**：英文＝G2P 音素編輯距離 ≤2 的替換；中文＝同拼音（無聲調＋有聲調兩套）異字；同一語句生成「插 w」與「插 w′」配對樣本
5. **偽影對治**：每 batch 混不同 TTS 發聲人；**TTS 發聲人 train/test 保留不相交**（test 用沒見過的發聲人），cross-TTS 泛獨立成指標
6. **false-accept 挖礦**：用凍結 base ASR（無 biasing）跑 ~500 小時 domain 內語音，收集「base 假設幻覺出詞表詞」的 occurrence 作硬負例池

**交付物**：插入資料 ≥1k 小時（英）＋≥300 小時（中）；硬負例池 ≥50k occurrences；挖礦審計報告。

**驗收標準（Gate 1）**

- [ ] 插入位置正確性人工抽檢（100 句）≥95%
- [ ] 挖礦池精確率人工審計（100 筆）≥90%（確認是真 false accept）
- [ ] train/test 詞表與 TTS 發聲人皆不相交（腳本驗證）
- [ ] cross-TTS 插入樣本佔 test 集 ≥20%

### 12.2 步驟 2：編碼器（M2 前半）

**動作**

- 首選路徑：微調公開 S-JEPA checkpoint（英文）；中文要嘛用多語言 checkpoint 微調、要嘛以 S-JEPA 配方從頭預訓（GMM on MFCC → online GMM on encoder features，KL anchor 權重按 §12.6 排程衰減）
- 備選路徑（消融 A1 對照）：GLaS-JEPA 式（SIGReg 正規化、無工程化目標）；hard-cluster 對照（HuBERT 式 k-means 目標）
- 輸入前端：128 維 log-mel（25 ms 窗/10 ms hop）；span masking 5–15% 幀、span 長 10–40 幀
- 規模控制：base ~50–70M 參數（對齊 GLaS-JEPA 57M），不追求更大

**交付物**：英/中編碼器各 ≥1 個（＋2 個消融對照）。

**驗收標準**

- [ ] 編碼器探測：凍結表徵＋線性探針在 SUPERB 式任務（phoneme 判別/關鍵詞代理任務）不低於公開 checkpoint 基線 −5% 相對值
- [ ] GMM 錨定 entropy 診斷：predictor 每幀 entropy 分布維持雙峰（S-JEPA 判據）、集群利用率不坍縮（目標 ≥80%，對照：hard-cluster 基線 ~31%）

### 12.3 步驟 3：驗證器訓練（M2）

**動作**

- 窗口時長估計：熱詞 phoneme 數 × 60–80 ms/phoneme（中文：拼音音節數 × 150–250 ms/音節），訓練時 jitter ±30%；評分 stride = 50% 窗長
- **殘差正規化（關鍵工程細節）**：對每個（語句, 窗口），取 K=8 個隨機控制窗口的殘差中位數與 σ 做 z-score 正規化——讓分數跨語句/詞表/說話人可比
- 文本塔：phoneme embedding（32–64 維）＋字元/子詞 fallback embedding，串接後線性投影到 d′=256，L2 正規化
- 預測器：6–12 層 cross-attention Transformer（query = 窗口位置＋e_h，key/value = z_ctx）
- 損失：L = L_pred + λ_m·L_margin + λ_k(t)·L_anchor；λ_m 初始 0.5；λ_k(t) 在訓練前 30% 從 1.0 衰減到 0.1；margin m 初始 0.5（正規化後殘差單位）
- 優化：AdamW；predictor/塔 lr 1e-4、編碼器 lr 1e-5（微調路徑）；warmup 5%＋cosine 衰減；bf16；梯度裁剪 1.0；monitor-only 指標＝val anti-context FPR@95TPR（不 early stop、不做 checkpoint 選擇；最終 checkpoint 一律保存使用，Wave-1 F-4 更正）

**交付物**：驗證器 v0（英＋中）＋Mode A/B 消融。

**驗收標準（Gate 2，go/no-go）**

- [x] val 集三類判別（在場/不在場/近義詞）：Mode B 分數 AUC ≥ CAR-style heuristic（AFG-Bias-inspired proxy）分數 AUC ＋0.03（初步門檻；最終門檻見 §7 RQ1）——**未達（2026-12-22）：Mode B AUC 9.75h 0.527±0.011／116h 0.515±0.013 < CAR 0.599＋0.03＝0.629**
- [ ] 或：Mode B 在場 vs 近義詞分數間隔 ≥2σ（分數分布）——**未達：present≈nearmiss（mean_r_a ~0.5、無間隔）**
- [x] 兩者皆未達→觸發 §8 R1 備案（殘差降級為輔助門控信號），論文定位隨之調整——**已觸發＋執行（v1.5）：定位改 Mode A＋analysis＋hybrid**

### 12.4 步驟 4：校準與門控（M3 前半）

**動作**

- isotonic 校準於 val split（≥5k  scored occurrences，正/負/近義大致均衡）；數據不足時退 Platt；test anti-context 集上報 ECE
- 運行點：目標 FPR α ∈ {0.5%, 1%, 2%} 三段，各報 B-WER/U-WER 敏感度
- 校準集凍結並版本化（校準資料外洩＝實驗作廢）

**交付物**：calibrator＋α 敏感度曲線。

**驗收標準**

- [ ] 校準後 ECE < 0.05（test anti-context）
- [ ] α=1% 運行點實測 false-accept 率 ≤1.5%（容忍校準漂移）

### 12.5 步驟 5：整合與端到端（M3–M4）

**動作**

- (a) 凍結 Whisper/Parakeet/SpeechLLM＋logits fusion：對已驗證詞 w（子詞 token t_1..t_L）在 pre-softmax logits 對應位置加偏置 α_gate；稀疏掩陣 M 把非驗證 token 全部歸零（結構上防幻覺擴散）；α_gate 在 val 上.grid search {0.1, 0.3, 0.5, 1.0}
- (b) CTC 路徑替代：CTC-WS 式分數 boosting（prefix 容錯），給 Parakeet 用
- 延遲量測：驗證器評分 RTF 開銷目標 ≤1.5× base RTF（offline）；報每千詞詞表成本
- RQ2 主表：base model × 資料集 × 詞表規模 N，全部報 WER/B-WER/U-WER/anti-context

**交付物**：RQ2 主表＋延遲報告。

**驗收標準（Gate 3）**

- [ ] B-WER 改善 ≥ strongest baseline（shallow fusion 或 AFG-Bias）
- [ ] U-WER 退化 ≤0.2 絕對點（NAM+ 對照）
- [ ] Earnings-22 改善方向與 LibriSpeech 一致（遷移測試）
- [ ] distractor 掃描 N=2000 點增益不消失（§7 RQ1 標準）

### 12.6 步驟 6：消融、歸因與寫作（M5–M6）

**動作**

- 消融矩陣 A1–A6（§6.5），每 config ≥3 seeds；A1（JEPA vs 對比 vs hard-cluster）為 RQ3 核心，同架構同資料只換訓練目標
- RQ4：殘差 × occurrence 成敗的 Spearman 相關；幻覺率–詞表規模曲線（加驗證器 vs 不加）
- 附錄 C Reporting Checklist 逐項自檢；程式碼/詞表/管線開源（除非有保密約束）

**驗收標準（Gate 4/5）**

- [ ] Gate 4：A1–A6 全部 ≥3 seeds 完成；RQ4 Spearman ≥0.4 或如實記錄負結果（負結果也走 §5 誠實聲明路線入論文）
- [ ] Gate 5：附錄 C 九項 checklist 全勾；one-command 重現腳本在乾淨機器上通過

### 12.7 里程碑–Gate 對照表

| 里程碑 | Gate | 核心判斷 | 未達備案 |
|---|---|---|---|
| 第 0 週末 | Gate 0 | smoke test＋cbias 重現 ±0.3 WER | 修環境/harness 再進 |
| M1 | Gate 1 | 資料管線審計 ≥95%、挖礦池 ≥50k | 調 TTS/插入參數重跑 |
| M2 | **Gate 2（go/no-go）** | 驗證器 AUC ≥ CAR＋0.03 或間隔 ≥2σ | §8 R1：殘差降級為輔助信號 |
| M3–M4 | Gate 3 | RQ2 主表達標（§7） | 調 α_gate/整合路徑（A6） |
| M5 | Gate 4 | 消融齊＋RQ4 相關 | 負結果如實記錄，轉 analysis 定位 |
| M6 | Gate 5 | checklist＋重現通過 | 延投 ICASSP 2028 |

### 12.8 算力預算（估算）

| 任務 | 算力 | 時長 |
|---|---|---|
| 編碼器微調（英文，1k 小時插入資料） | 8×A100 | ~3–5 天 |
| 編碼器從頭預訓（中文備案路徑） | 8×A100 | ~2 週（2k 小時） |
| 驗證器訓練（單 config） | 8×A100 | ~2–4 天 |
| 消融 A1–A6 × 3 seeds | 單節點並行 | ~3 週 |
| 端到端解碼評測（~50k 句 × configs） | 1–2 GPU | ~1 週 |
| **合計** | — | **~6–10 A100-週；單節點可行；儲存 2–5 TB** |

### 12.9 實作層面的坑與對策

| 坑 | 症狀 | 對策 |
|---|---|---|
| 殘差尺度漂移 | 分數跨語句/詞表不可比 | §12.3 每語句控制窗口正規化（必做） |
| TTS 發聲人外洩 | 驗證器學到音色偽影而非發音 | train/test 發聲人保留＋cross-TTS 泛獨立指標 |
| 窗口時長錯配 | 快慢說話人分數崩 | phoneme 計數時長估計＋訓練 jitter ±30% |
| 挖礦池偏差 | 硬負例過擬合 base ASR 自身錯誤分布 | 合成:挖礦 = 50:50 混合，消融 A4 驗證 |
| 校準資料外洩 | ECE 假性偏低 | 校準集凍結版本化；test anti-context 嚴格隔離 |
| 詞表背誦 | test 詞表出現在訓練資料 | train/val/test 詞表腳本強制不相交（Gate 1 檢查） |

---

## 13. 參考文獻

### JEPA / 語音表徵學習

- Audio-JEPA: Joint-Embedding Predictive Architecture for Audio Representation Learning. ICME 2025. [arXiv:2507.02915](https://arxiv.org/abs/2507.02915)
- WavJEPA: Semantic learning unlocks robust audio foundation models for raw waveforms. 2025-09. [arXiv:2509.23238](https://arxiv.org/abs/2509.23238)
- GMM-Anchored JEPA（Soft Clustering Anchors...JEPA）. 2026-01. [arXiv:2602.09040](https://arxiv.org/abs/2602.09040)（LeCun、Shwartz-Ziv 等；程式碼 [GitHub](https://github.com/gioannides/clustering-anchored-jepa)）
- S-JEPA: Soft Clustering Anchors for Self-Supervised Speech Representation Learning. 2026-06. [arXiv:2606.19398](https://arxiv.org/abs/2606.19398)（程式碼 [GitHub](https://github.com/gioannides/s-jepa)）
- GLaS-JEPA: Gaussian-Regularized Speech SSL without Engineered Prediction Targets. 2026-09. [arXiv:2609.37798](https://arxiv.org/abs/2609.37798)
- JELAR: Beyond Textual Chain-of-Thought — JEPA-Conditioned Latent Reasoning for LALM. 2026-09. [arXiv:2609.34407](https://arxiv.org/abs/2609.34407)
- JEPA as a Neural Tokenizer（DAAM＋FSQ）. 2025-12. [arXiv:2512.07168](https://arxiv.org/abs/2512.07168)
- A-JEPA: Joint-Embedding Predictive Architecture Can Listen. [arXiv:2311.15830](https://arxiv.org/abs/2311.15830)
- V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning. 2025-06. [arXiv:2506.09985](https://arxiv.org/abs/2506.09985)
- JEPA 生態系：[jepa.wiki](https://jepa.wiki/)（3000+ 論文/實作）；Pinch JEPA-v0 語音編碼器博客 2026-02 [cbentes.com](https://www.cbentes.com/blog/2026/jepa-for-audio/)

### Contextual Biasing（對接 survey v3）

- AFG-Bias: Acoustic-Fusion-Gated Biasing for Plug-and-Play Hotword Customization in LLM-Based ASR. Interspeech 2026. [ISCA Archive](https://www.isca-archive.org/interspeech_2026/wu26i_interspeech.pdf)
- Contextual Biasing for LLM-Based ASR with Hotword Retrieval and RL（GLCLAP＋GRPO，阿里通義）. 2025-12. [arXiv:2512.21828](https://arxiv.org/abs/2512.21828)
- BR-ASR: Efficient and Scalable Bias Retrieval Framework. Interspeech 2025. [arXiv:2505.19179](https://arxiv.org/abs/2505.19179)
- VISH-ASR: Viterbi-Guided Selection of Hotwords for Speech-LLM Contextual ASR. 2026-10. [arXiv:2610.27867](https://arxiv.org/abs/2610.27867)
- cbias：統一評測（LM shallow fusion 唯一跨模型跨域穩定；排名不遷移）. 2026-12. [arXiv:2612.12661](https://arxiv.org/abs/2612.12661)
- EHRA: An Effective Hotword Retrieval Approach for Contextual ASR. LREC-COLING 2026. [ACL Anthology](https://aclanthology.org/2026.rocling-main.20.pdf)
- CopyNE: Better Contextual ASR by Copying Named Entities. ACL 2024. [arXiv:2305.12839](https://arxiv.org/abs/2305.12839)
- GA loss（distractor 敏感性＋相似短語瓶頸觀察）. ICASSP 2024（見 survey v3 §3.5.4 證據 3）
- NAM+（域外代價 +20%）. ICASSP 2023；CBCB 中文同音詞檢測. Interspeech 2024（[ISCA](https://www.isca-archive.org/interspeech_2024/yang24j_interspeech.html)）；anti-context 評測. Zhao et al. 2019（見 survey v3 §9）
- 完整脈絡見桌面 `contextual_biasing_asr_survey_v3.html`（131 篇論文目錄、§7 開放問題 P1–P11）與 `contextual_biasing_asr_research_proposals.html`（提案 A–F）

### v2.2 新增：骨幹/訓練資料/novelty 必引（2026-12-24 查證：GitHub/HF/arXiv/NeurIPS 均確認存在）

- FireRedASR: Open-Source Industrial-Grade Mandarin Speech Recognition Models from Encoder-Decoder to LLM Integration. [arXiv:2501.14350](https://arxiv.org/abs/2501.14350)；code [github.com/FireRedTeam/FireRedASR](https://github.com/FireRedTeam/FireRedASR)（Apache-2.0）；weights HF `FireRedTeam/FireRedASR-LLM-L`＋`FireRedTeam/FireRedASR-AED-L`（LLM-L 依赖 Qwen2-7B-Instruct）
- OSUM: Advancing Open Speech Understanding Models with Limited Resources in Academia. [arXiv:2501.13306](https://arxiv.org/pdf/2501.13306)；code [github.com/ASLP-lab/OSUM](https://github.com/ASLP-lab/OSUM)（Whisper-encoder＋Qwen2-LLM）
- Kimi-Audio Technical Report. [arXiv:2504.18425](https://arxiv.org/abs/2504.18425)；code [github.com/MoonshotAI/Kimi-Audio](https://github.com/MoonshotAI/Kimi-Audio)；weights HF `moonshotai/Kimi-Audio-7B(-Instruct)`（12.5Hz audio tokenizer＋LLM）
- KeSpeech: An Open Source Speech Dataset of Mandarin and Its Eight Subdialects. NeurIPS 2021 Datasets & Benchmarks（[proceedings](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/0336dcbab05b9d5ad24f4333c7658a0e-Abstract-round2.html)）；[github.com/tzyll/KeSpeech](https://github.com/tzyll/KeSpeech)（1542h、27,237 speakers、34 cities；⚠ usage agreement）
- Novelty 必引四条（`docs/NOVELTY_VERIFICATION.md` §10 verified citation list）：Kwok et al., Improving Synthetic Data Training for Contextual Biasing Models with a Keyword-Aware Cost Function. Interspeech 2025 (kwok25b)；Alexandridis et al., Gated Contextual Adapters for Selective Contextual Biasing in Neural Transducers. ICASSP 2023；Zheng et al., One Gate, Two Channels. [arXiv:2612.26099](https://arxiv.org/abs/2612.26099)；KWS FA-operating-point line：Kumar, Building a Robust Word-Level Wakeword Verification Network. Interspeech 2020；Zhang et al. (MACR). Interspeech 2026；MALEFA. [arXiv:2604.03689](https://arxiv.org/abs/2604.03689)；LLM-Synth4KWS. Interspeech 2025
- LTT/CRC backing（若走 guarantee 措辭）：Angelopoulos et al., Learn then Test. [arXiv:2110.01052](https://arxiv.org/abs/2110.01052)；Guo et al., On Calibration of Modern Neural Networks. ICML 2017（[arXiv:1706.04599](https://arxiv.org/abs/1706.04599)）

---

## 附錄 A：訓練與推論偽碼

### A.1 訓練一步（偽碼，示意）

```python
def train_step(batch, encoder, predictor, text_tower, gmm):
    """One JEPA-Bias training step.

    Args:
        batch: dict with 'audio' (B,T), 'hotword_pos' (B,), 'hotword_nm'
            (B,) near-miss word ids, 'window_spans' (B,2) for positives.
        encoder: S-JEPA-style audio encoder E.
        predictor: conditional predictor P.
        text_tower: phoneme/subword embedding tower T_text.
        gmm: frozen GMM over log-mel (soft anchor target).

    Returns:
        Scalar total loss.
    """
    z = encoder(batch.audio)                          # (B, T, d)
    z = z.detach() if gla_style else z                # GLaS-JEPA: no EMA target

    # --- soft anchor (S-JEPA): GMM soft posterior at masked positions ---
    q = gmm.soft_posterior(log_mel(batch.audio))      # (B, T, K), frozen
    p_hat = anchor_head(z)                            # (B, T, K)
    loss_anchor = kl(q, p_hat) * anchor_weight(step)  # decaying schedule

    # --- Mode A: predict masked window latent, conditioned on hotword ---
    z_ctx, z_win, mask = mask_window(z, batch.window_spans)
    e_h = text_tower(batch.hotword_pos)               # (B, d')
    z_hat = predictor(z_ctx, mask, e_h)               # (B, |W|, d)
    loss_pred = mse(z_hat, z_win)

    # --- Mode B: counterfactual near-miss, margin on residual gap ---
    e_nm = text_tower(batch.hotword_nm)
    r_a  = residual(predictor(z_ctx, mask, e_h),  z_win)   # r_A(w)
    r_nm = residual(predictor(z_ctx, mask, e_nm), z_win)   # r_A(w')
    s = r_nm - r_a                                          # presence score
    loss_margin = relu(margin - s).mean()

    return loss_pred + lam_m * loss_margin + lam_k * loss_anchor
```

### A.2 推論/門控（偽碼）

```python
def bias_with_verification(audio, hotword_list, base_asr, verifier,
                           target_fpr=0.01):
    """Verify hotwords then inject only the verified ones (frozen base ASR).

    Args:
        audio: input waveform/features.
        hotword_list: candidate vocabulary V_H.
        base_asr: frozen ASR model M.
        verifier: trained (encoder, predictor, text_tower, calibrator).
        target_fpr: desired false-accept rate for the gate.

    Returns:
        Transcription with verified hotwords biased in.
    """
    scores = []
    for w in hotword_list:
        r_a  = verifier.residual_mode_a(audio, w)
        e_nm = nearest_near_miss(w)                  # precomputed near-miss
        r_nm = verifier.residual_mode_a(audio, e_nm)
        scores.append(r_nm - r_a)                    # s(w)

    p_present = verifier.calibrator(np.array(scores))  # isotonic -> probability
    tau = calibrated_threshold(p_present, target_fpr)
    verified = [w for w, p in zip(hotword_list, p_present) if p >= tau]

    # inject via AFG-Bias-style logits fusion with sparse mask (frozen M)
    return base_asr.transcribe(audio, bias_words=verified,
                               fusion="logits", sparse_mask=True)
```

---

## 附錄 B：中文同音詞壓力集構造

目的：給 RQ3 一個「英語 SOTA 方法普遍失效」的結構優勢賽道（survey 證據 6）。

1. **候選池**：從 AISHELL-1/ST-CMDS 詞表＋常見專有名詞（人名/藥名/公司名）取出所有詞。
2. **同音配對**：用拼音（無聲調＋有聲調兩套）做倒排索引，抓出「拼音相同/極近」但字形不同的詞對 $(w, w')$；手動抽樣 200–500 對人工確認。
3. **音訊構造**：對每對 $(w, w')$，用同一 TTS 發聲人朗讀含 $w$ 與含 $w'$ 的句子，確保聲學上高度相似；插入真實背景語音。
4. **標註**：occurrence 級標註（每個 hotword occurrence 是否真在場），供 occurrence 級 KER 與殘差歸因（§4.5）使用。
5. **切分**：詞表不相交切 train/val/test；test 集只含模型沒見過的同音對。

---

## 附錄 C：論文 Reporting Checklist

（呼應 survey P1「reproducibility crisis」與 cbias 的教訓——論文裡必須同報，不能只報 B-WER 改善）

- [ ] U-WER / 非關鍵詞 WER（防「把詞表詞硬塞進轉寫」）
- [ ] anti-context score（Zhao 2019 式）
- [ ] distractor 掃描曲線（N=0→5000），不是單點
- [ ] 跨模型（≥2 個 base model）＋跨域（≥2 個資料集，含真實域）
- [ ] occurrence 級指標（KeyASRBench 協議），不只有詞級聚合
- [ ] 驗證器校準曲線＋ECE＋運行點閾值聲明
- [ ] 詞表構造方式與合成/真實訓練資料比例（P10）
- [ ] 延遲/RTF（至少 offline 驗證器開銷）
- [ ] 程式碼＋詞表＋插入資料管線開源（除非有保密約束）

---

---

## 附錄 D：超參數速查表（初始值，待 val 校準）

| 組件 | 超參數 | 初始值 | 備註 |
|---|---|---|---|
| 編碼器 | layers / d_model | 12 / 768（base ~57M） | 對齊 GLaS-JEPA 57M 規模 |
| 編碼器 | log-mel 維 / 窗 / hop | 128 / 25 ms / 10 ms | 標準前端 |
| 編碼器 | mask 比例 / span 長 | 5–15% / 10–40 幀 | S-JEPA/Audio-JEPA 配方區間 |
| GMM 錨定 | K 集群 / 權重排程 | 64–128 / 1.0→0.1（前 30% 訓練衰減） | S-JEPA/GMM-Anchored 配方 |
| 窗口 | 時長估計 | phoneme 數 × 60–80 ms（中文：音節數 × 150–250 ms） | jitter ±30%、stride 50% |
| 正規化 | 控制窗口數 K | 8 | 每語句中位數/σ 正規化 |
| 文本塔 | phoneme 維 / d′ | 32–64 / 256 | L2 正規化 |
| 預測器 | layers | 6–12 | cross-attention |
| 損失 | λ_m / margin m / λ_k | 0.5 / 0.5 / 1.0→0.1 | 正規化後殘差單位 |
| 優化 | AdamW lr（預測器/編碼器） | 1e-4 / 1e-5 | warmup 5%＋cosine；bf16；clip 1.0 |
| 校準 | val occurrences / α grid | ≥5k / {0.5%, 1%, 2%} | isotonic 優先、Platt 備援 |
| 整合 | α_gate grid | {0.1, 0.3, 0.5, 1.0} | val 選定；sparse mask on |
| 評測 | distractor 掃描 N | {0, 500, 1000, 2000, 5000} | §6.4 協議 |
| 重現 | seeds | 每 config ≥3 | config hash 記錄 |

---

*JEPA-Bias 論文提案（Markdown 詳細版 v2.3）｜整理：Jarvis（Hermes Agent）｜2026-12-20 起、v2.2 pivot 2026-12-24、v2.3 bilingual scope 修正 2026-12-24｜基礎：Contextual Biasing ASR Survey v3 ＋ 2025–2026 JEPA 進展檢索 ＋ novelty/baseline-audit 查證（2026-12-24）｜所有 venue 截稿日為往年慣例推估，投稿前請查官方 CFP*