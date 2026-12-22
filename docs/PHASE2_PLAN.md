# PreVer-Bias Phase 2 詳細實驗計畫
## Mode B 改進（1/2/3/6）+ Competitive Parity + 完整實驗

**版本** v1.0 ・ **日期** 2026-12-22 ・ **對應** proposal §4.2/§6.5/§6.6 + `docs/EXPERIMENT_PLAN.md`（Phase 1）+ `docs/benchmarks.md`（SOTA registry）
**算力** RTX PRO 6000 Blackwell (96GB)，釘定 GPU1（`CUDA_VISIBLE_DEVICES=1`）
**工作流** 本地 `~/PreVer-Bias` develop → `git push` → server `apoman@192.168.39.171:~/PreVer-Bias` pull → run
**資料** `/data/apoman/PreVer-Bias/`（symlink 回 repo）

---

## 0.5 方向更新 v2.0（2026-12-22・用戶指示：ACL 投稿等級・大規模・嚴謹・細節）

**決策**：Mode A + Mode B 都做；**Mode B 擴大規模到足夠大**（用戶提供算力，目標 ACL 投稿）。實驗必须 rigorous + 足够细节 + competitive parity 完整。

### Mode B 規模化学习曲线（Improvement 6・主轴）

| Stage | 预训练数据 | 规模 | 来源 | 状态 |
|---|---|---|---|---|
| A（基线） | rare5k 采样 | 9.75h | `segments/{train,dev}.npz`（现有） | ✅ Mode B AUC 0.51 |
| B | rare5k 全量重切 | ~116h | `data/raw/librispeech_rare5k` parquet（磁盘就绪） | 进行中 |
| C | full LibriSpeech | ~960h | OpenSLR train-clean-100/360 + train-other-500（~61GB・需下载 + FLAC 预处理） | 待下载 |

- 每个 scale：预训练 encoder（大 batch 256+）→ 重训 verifier（**3 seeds {0,1,2}**）→ 评 Mode B AUC + Mode A AUC + Gate 2（present/absent/nearmiss sep）+ E2E。
- **学习曲线判据（S-e）**：Mode B AUC vs scale 趋势 + seed variance + AUC bootstrap 95% CI。无论好坏诚实记录。
- **诚实风险 + 备选槓桿**：ed-1 fundamental 难（近错诱饵差一个音素），纯数据规模未必全救 Mode B。若 960h 仍 < CAR+0.03：(a) 严谨负面结果 + 根因分析；(b) 触发 **ed-3+ 更 distant 诱饵**（反事实间隔可学）或**更大模型**（5.18M→更大，算力允许）作 RQ3 对照。
- Mode A（presence）作为可辩护正面结果并行维持（赢 CAR：Gate2 0.72>0.60、E2E recall 0.335>0.125）。

### ACL rigor 要求（每个实验都要）

1. **多 seeds**：主实验 ≥3 seeds（{0,1,2}），报 mean ± std + seed variance。
2. **统计显著性**：AUC bootstrap 95% CI；Mode A vs CAR、Mode B vs CAR 做 paired test（per-utterance scores，Wilcoxon signed-rank）。
3. **Pre-registration**：成功判据 S-a~S-e 开跑前写死（§0），不 post-hoc 调门槛。
4. **完整消融（RQ3）**：CED on/off、mining、similarity-CNN、scale、mode、anchor、windows × seeds（§7 矩阵）。
5. **Competitive parity 完整**：B-WER/U-WER/R/P/F1/FA/KER vs N（0/100/1000[/5000]）+ 整体 WER + 消融 + 学习曲线（§1.1 对标表全数出现）。
6. **偏差诚实记录**：Whisper bias-list size cap（N=5000 可能撞 prompt token 限制——若撞，诚实记录 + chunked/logit-processor 方案）；alpha_gate grid；ref-text 修复（下）。

### E2E ref-text 修复（parity 正确性硬前提・必须先做）

**问题**（实测确认）：e2e_pos item 的 `it["text"]`（参考文本）**不含被插入的 hotword**（hotword 只插进音频、`pos_span_s` 是音频时间位置）。实测 word='mess'/'minor'/'model' 均不在 ref text。
**后果**：b_wer=0（bias_set 跟 ref token 零交集 → b_tokens=0）、u_wer 飙成整体 WER（hotword 从音频被正确转录但 ref 没它 → 算 insertion error）。recall/F1/FA 有效（量测音频 hotword 识别）。
**修复**：`stage_insert` 把 hotword 按插入位置更新进参考文本（word-level）→ 重建 e2e_pos/e2e_anti → 重跑 E2E → b_wer/u_wer 才有意义。ACL parity 硬前提（reviewer 会查 B-WER）。

### 规模「足够大」的界定（ACL 意义）

- LibriSpeech 全量 ~960h 是 clean read speech 天花板（音素判别最对口）。960h = 基线 100×，学习曲线 9.75h→116h→960h 跨足够 wide、meaningful。
- proposal ambition 1k-10k h：若 960h 不够、需 >1k h，额外 corpora（GigaSpeech ~10k h YouTube audio・较噪）为可选扩展——优先做满 clean 的 960h。

---

## 0. 目標 + 成功判據（pre-registered，開跑前寫死）

**核心目標**
1. 讓 Mode B（音素級精確判别，proposal 招牌）真正 work：gate AUC 顯著 > 0.5 且贏過重建 CAR 基線。
2. **Competitive parity**：對手有哪些數據我們就要有哪些——系統報告與 SOTA 相同的指標（B-WER/U-WER/recall/precision/F1/FA/KER vs N）與資料集。
3. 所有實驗完整 + 足夠細節（多 seeds、完整消融、N-scaling、robustness）。

**成功判據（證偽時如實記錄 + 觸發 proposal §8 備案 / RQ3 結論改寫）**

| # | 判據 | 數值門檻 |
|---|---|---|
| S-a | Mode B（改進後）gate AUC ≥ CAR + margin | AUC ≥ CAR_AUC + 0.03（proposal Gate 2） |
| S-b | Mode B 能分辨 ed-1 近錯誘餌 | present-vs-nearmiss sep ≥ 2σ |
| S-c | E2E biasing 有增益且不傷一般 | B-WER 改善（vs B0）且 U-WER 退化 ≤ 0.2 絕對點（P-b） |
| S-d | N-scaling robust | N: 0→5000 distractors 下 recall 維持 + FA 可控 |
| S-e | 規模化學習曲線 | pretrain scale（9.75h→116h→960h）下 Mode B AUC 趨勢記錄（無論好壞） |

---

## 1. Competitive Parity：對手有哪些數據我們就要有哪些

### 1.1 指標對標表（每個指標都要在我們的結果表出现）

| 指標 | 哪些對手報 | 我們現況（codebase） | 補齊動作 |
|---|---|---|---|
| B-WER / NE-CER / NE-WER | PARCO, PAC, Trie-multi-pron | `e2e_eval.b_wer` 已有，未系統報 | E2E 系統報 + N-scaling（§6） |
| U-WER（無偏） | PAC, Trie-multi-pron | `e2e_eval.u_wer` 已有 | E2E 系統報 |
| Recall / Precision / F1 | UGPCB, PARCO, PAC, H-PRM | `e2e_eval.hotword_recall_f1` 已有 | E2E 系統報 + N-scaling |
| False accept / FA（false alarm） | UGPCB, PARCO | `e2e_eval.anti_context_score` 已有 | anti-context 集系統報 |
| KER（occurrence-level） | GLCLAP-GRPO, KeyASRBench | `e2e_eval.occurrence_ker` 已有 | E2E 系統報 |
| vs N（0/100/1000/5000 distractors） | PARCO, UGPCB, PAC | `build_bias_lists` 有 distractor sampling，無 N-grid | 加 N-scaling grid（§6） |
| 整體 CER / WER | 所有對手 | `e2e_eval.wer` 已有 | E2E 系統報 |
| 消融（component 貢獻） | PARCO, UGPCB | `ablations/runner.py` 框架有 | 完整矩陣（§7） |
| 學習曲線（scale） | proposal S-JEPA 支柱 | pretrain_encoder.py 有 | scale staged（§5） |

### 1.2 資料集對標表

| 資料集 | 哪些對手用 | 我們 | 動作 |
|---|---|---|---|
| LibriSpeech rare words（test-clean/other） | PARCO, PAC, PronCFT, Trie | rare5k（116.72h）✓ | **主 benchmark**（英文 parity 核心） |
| AISHELL-1 + 熱詞集（中文同音） | PARCO, PAC, AFG-Bias, UGPCB | ✗ | **Stage 2**（大戶：中文資料 + 拼音 G2P + 同音詞；§1.3） |
| Anti-context（false accept） | 自建（proposal §6.4，phoneme ed ≤ 2） | e2e 已用 ✓ | 系統報 FA |
| Noise / RIR aug | proposal S2（P9 缺口） | ✗ | build 增廣（§8） |
| OOV test split | PronCFT | rare5k 部分 | 明确 OOV split + R@5 |

### 1.3 差距分析 + 補齊優先級
- **英文（LibriSpeech）**：資料 + 指標機器都齊 → **Stage 1 立即完整做**（改进 1/2/3 + E2E parity + 消融 + N-scaling）。
- **中文（AISHELL-1）**：完整 parity 需要（PARCO/PAC/AFG-Bias/UGPCB 都報），但是大戶（中文語料、拼音 G2P、同音壓力集）→ **Stage 2**（英文做完 + 用戶確認後）。proposal P-c（中文同音軟接地）依赖它。
- **Noise/RIR**：proposal S2 → Stage 1 尾聲 build（CPU 增廣，不搶 GPU）。

- [ ] §1.1 指標全數在最終結果表出现（checker：report 含 B-WER/U-WER/R/P/F1/FA/KER/vs-N/消融）
- [ ] §1.2 LibriSpeech 英文 parity 完整（Stage 1）
- [ ] §1.3 AISHELL-1 中文 parity 決策（Stage 2，用戶確認）

---

## 2. 改進 1：音素級對比損失（PARCO CED）— 首选，直接对症

**根因对症**：Mode B 失敗因為 predictor 分不出 ed-1 近錯詞。PARCO（arXiv 2509.04357）的 Ablation 直接 validates：去掉 CED loss，NE-CER 從 3.56% 退到 4.39%（5000 distractors）。對比損失是強迫模型學習 fine-grained 音素辨別的按時藥。

**設計**（照 PARCO §III-C Contrastive Entity Disambiguation）
- InfoNCE 對比損失：把表示 D 拉向正確詞音素表示 `e_h(pos)`、推離音素相似 hard negatives `{e_h(nm_i)}`：
  `L_CED = -log( exp(sim(D, e_h_pos)/τ) / [exp(sim(D, e_h_pos)/τ) + Σ_i exp(sim(D, e_h_nm_i)/τ)] )`
- `sim` = cosine；`τ` = 溫度（初始掃描 {0.07, 0.1, 0.2}）。
- **Hard negatives**：音素编辑距离 ed-1/2（`hotwords.phoneme_substitution_variants` + `nearmiss.py` CMU retrieval），每正確詞 I ∈ {1, 3} 個（PARCO 用 1-3，例：李玲 Li3Ling2 vs 李宁 Li3Ning2/李琳 Li3Lin2）。
- **表示 D 兩個变体**（消融）：(a) predictor 的 window latent；(b) `e_h` 本身。

**實作（檔案/函數）**
- `src/prever_bias/training/losses.py`：
  - 新增 `contrastive_entity_loss(d_repr, pos_emb, neg_embs, tau) -> Tensor`（InfoNCE，(B,d) vs (B,K,d)）。
  - 加进 `verifier_loss(...)`：新參數 `ced_repr`, `pos_emb`, `neg_embs`, `lam_c`, `tau`；`total += lam_c * l_ced`；`parts["l_ced"]`。
  - **更新 docstring**：現在寫「No contrastive embedding term -- design decision validated by ablation A1」——改進 1 改變這個設計決策，docstring 要改 + 消融 A1 記錄對比（CED on vs off）。
- `src/prever_bias/training/train_verifier.py`：訓練 loop 计算 `e_h(pos)` + `e_h(nm_i)`（phoneme tower），選定表示 D，传进 `verifier_loss`。
- `experiments/train_verifier_exp.py`：加 `--lam-c`、`--ced-tau`、`--ced-repr {latent,eh}` flags + EXP_CONFIG 对应栏位。

**超參掃描**：τ ∈ {0.07, 0.1, 0.2}、I ∈ {1, 3}、lam_c ∈ {0.5, 1.0}、D ∈ {latent, e_h}。先單變數扫（固定其他），再组合最佳。

**實驗 + 成功判據**
- 主實驗：CED on/off × seeds {0,1,2}（pretrained encoder + 修正 SNR 資料）。
- 量測：Mode B AUC、present-vs-nearmiss sep、l_margin/l_ced 曲線、ed-1 子集 AUC。
- 判據：S-a（AUC ≥ CAR+0.03）、S-b（ed-1 sep ≥ 2σ）。

- [x] §2 losses.py 加 `contrastive_entity_loss` + `verifier_loss` 整合 + docstring 更新（smoke-tested：CED 4.21 random / 0.0009 aligned、grad OK、backward-compat 验证）
- [x] §2 train_verifier.py 训练 loop 计算 e_h(pos/neg) + 传 CED（ced_proj projection d_model→d_out、score() 回传 ced_anchor/e_h_pos/neg_embs、verifier_loss 整合、build_param_groups 加 ced_proj）
- [x] §2 train_verifier_exp.py 加 --lam-c/--ced-tau flags（--ced-repr 被 projection 设计取代：表示固定为 pooled predictor 投影到 e_h 空间）
- [x] §2 unit test（CED loss smoke-tested：4.21 random / 0.0009 aligned、grad OK、整合 on/off backward-compat、209 tests 绿）
- [ ] §2 超參掃描（τ/I/lam_c/D）
- [ ] §2 主實驗 CED on/off × 3 seeds + 記錄 AUC/sep

---

## 3. 改進 2：迭代 hard-negative mining（H-PRM）

**設計**（照 H-PRM arXiv 2508.18295 §3.3 iterative hard-sample mining）
- 多階段渐进加难：
  - Stage 1（易）：初始 near-miss（ed-2 为主）+ 正样本（可模拟 ASR MER 2-20% 错误）。
  - Stage 2（中）：動態 hard negatives——用当前 model 检索「预测残差最接近正确词」的 near-miss（top-1 检索错 → 负样本对）。
  - Stage 3（难）：ed-1 + 字符级增广变体（robustness）。
- 与改进 1 协同：CED loss 的 hard negatives 用 mining 出来的（而非固定）。

**實作（檔案/函數）**
- 新 module `src/prever_bias/training/mining.py`：`HardNegativeMiner`
  - `mine(model, batch, pool) -> hardest_negatives`：用当前 model 对候选 near-miss 打分（残差），选最难的 I 个。
  - 候選生成：`hotwords.phoneme_substitution_variants`（ed-1/2 变体）+ `nearmiss.py`（CMU retrieval）。
- `train_verifier.py`：每固定 steps（如 500）用 miner 更新 negative pool；記錄 mining 階段。
- `experiments/train_verifier_exp.py`：加 `--mining {none,fixed,iterative}` + `--mine-every` flags。

**實驗 + 成功判據**
- mining {none, fixed, iterative} × seeds {0,1,2}（可与改进 1 组合：CED + mining）。
- 量測：Mode B AUC（特别是 ed-1 子集 sep）、训练稳定性（l_ced 曲线）。
- 判據：S-b（ed-1 sep）；記錄 mining 階段是否讓 ed-1 可學。

- [ ] §3 mining.py `HardNegativeMiner` + 候選生成整合
- [ ] §3 train_verifier.py 整合 miner（每 N steps 更新 pool）
- [ ] §3 train_verifier_exp.py 加 --mining/--mine-every flags
- [ ] §3 unit test（miner 选 hardest 正确）
- [ ] §3 實驗 mining {none,fixed,iterative} × 3 seeds（+ 与 CED 组合）

---

## 4. 改進 3：音素相似度矩陣 + CNN 分類器（H-PRM 替代機制）

**設計**（照 H-PRM §3.2）——替代脆弱的残差反事实，用直接音素模式匹配
- 洞察：音素相似時「音频段 vs 词音素」相似度矩陣呈清楚 **diagonal bright line**；否則 **disordered**。
- 步驟：
  1. 音频段 → encoder → audio latent frames `(T, d)`。
  2. 词音素 → phoneme tower → 音素 embeddings `(P, d)`（P = 音素数）。
  3. 相似度矩陣 `(T, P)` = cosine(audio_frames, phoneme_embs)。
  4. 2D CNN `(T,P)` → scalar 分數（present likelihood）。
- 與残差 Mode A/B **並行**：替代机制 + 融合变体（残差 ⊕ CNN）。

**實作（檔案/函數）**
- 新 module `src/prever_bias/models/similarity_classifier.py`：`PhonemeSimilarityCNN`
  - `forward(audio_latents (B,T,d), phoneme_embs (B,P,d)) -> (B,) score`：建 (T,P) cosine 矩陣 → 2D CNN（數層 conv+pool）→ scalar。
- `train_verifier.py` / 新訓練路徑：binary CE（present vs absent/nearmiss）或 ranking loss（present > nearmiss）。
- `scoring.py`：加 `score_similarity_cnn`（与现有 sliding scoring 并行）。
- `experiments/train_verifier_exp.py`：加 `--sim-classifier {off,on,fusion}` flags。

**實驗 + 成功判據**
- similarity-CNN vs 残差 Mode A/B vs fusion × seeds {0,1,2}。
- 量測：AUC（特别是 ed-1 nearmiss 判别）、對 confusable 的稳健性。
- 判據：S-a/S-b；記錄 CNN 机制是否比残差反事实更稳健。

- [x] §4 similarity_classifier.py `PhonemeSimilarityCNN`
- [ ] §4 訓練路徑（binary CE / ranking loss）
- [ ] §4 scoring.py `score_similarity_cnn`
- [ ] §4 train_verifier_exp.py 加 --sim-classifier flags
- [ ] §4 實驗 CNN vs 残差 vs fusion × 3 seeds

---

## 5. 改進 6：規模化預訓練（scaled pretraining）

**現況**：pretrain 只用了 rare5k train crops ≈ 9.75h。proposal 目標 1k-10k h。staged 規模化（單實驗室可行上限 = full LibriSpeech ~960h）。

| Stage | 資料 | 規模 | 倍數 | 預訓練成本估算 |
|---|---|---|---|---|
| A（現） | rare5k train crops | 9.75h | 1x | 10k steps ≈ 7min（已做） |
| B | rare5k full | 116.72h | 12x | proportional ~1.5h 或减 steps |
| C | full LibriSpeech（clean-100/360 + other-500） | ~960h | ~100x | 需估算（proportional ~12h，或固定 epochs 减 steps） |

**诚实标注**：Stage C（~960h）接近 proposal 1k h 目标下限；1k-10k h 需更大语料（超出单实验室现有 pipeline）——報告如實記錄 achieved scale。

**實作（檔案/函數）**
- `experiments/pretrain_encoder.py`：加 `--data-scale {rare5k-crops,rare5k-full,librispeech-full}` flag + 对应数据路径。
- `scripts/download_datasets.py`：扩展 full LibriSpeech 下载（~960h；先检查 /data 6.6T free 够 + 下载时间）。
- GMM anchors 在 scale 数据上重 fit（`fit_gmm`）。
- 預訓練 steps 策略：固定 epochs（如 1 epoch over scale 数据）或 proportional steps——記錄选择。

**實驗 + 成功判據**
- 學習曲線：pretrained encoder @ {9.75h, 116h, 960h} → verifier Mode B AUC vs scale。
- 判據：S-e（記錄 scale 是否救 Mode B——無論好壞誠實報告）；交互消融（scale × CED，§7 A_new3）。

**資源**：Stage C 下载 + 预訓練 GPU 时间是最大開銷——先做 Stage B（116h，現成資料），Stage C 视时间/资源決定。

- [ ] §5 pretrain_encoder.py 加 --data-scale flags
- [ ] §5 Stage B：rare5k-full（116h）预訓練 + verifier 重训
- [ ] §5 學習曲線記錄（scale vs Mode B AUC）
- [x] §5 full LibriSpeech 下载可行性評估（storage + 时间）
- [ ] §5 Stage C：librispeech-full（~960h）预訓練（视资源）
- [ ] §5 诚实记录 achieved scale vs proposal 1k-10k h

---

## 6. E2E biasing 實驗（competitive parity 核心）

**目標**：拿 B-WER/U-WER/recall/precision/F1/FA/KER vs N——与 PARCO/PAC/UGPCB/Trie 同轴可定位。

**實作（`experiments/run_e2e.py` 扩展）**
- **Gate 修正**（當前用錯分數）：
  - `gate_b3`（PreVer）：改用改进后的 Mode A（`r_a` max-pool）或改进后 Mode B——不再用随机 Mode B `s_max`。
  - `gate_b2`（CAR）：改用 frame-level centered CAR（`car_baseline.build_templates_seq` + `car_score_coverage`），不再用 mean-pool。
- **N-scaling grid**：`build_bias_lists` 加 N ∈ {0, 100, 1000, 5000}（`distractor_sampling` 已有；per-utterance bias list = true word + N seeded distractors）。
- **指标整合**：`evaluate_method` 把 `b_wer`/`u_wer`（`e2e_eval` 已有）加进 results dict（現在只報 recall/F1/KER/FA/pos_wer）。
- **方法对比**：`b0_baseline`（无 biasing）、CAR gate、PreVer gate（Mode A / 改进 Mode B / CNN）、oracle（真值 bias list）。
- **alpha_gate grid**：已有（F1 − anti_FA 选择准则），保留。

**数据集**：e2e_pos（400）、e2e_anti（300）+ N-scaling 变体。LibriSpeech rare words。

**输出**：每个 (method, N) 的 B-WER / U-WER / recall / precision / F1 / FA / KER + 整体 WER。多 seeds {0,1,2}。

**成功判據**：S-c（B-WER 改善 + U-WER ≤ 0.2 退化）、S-d（N-scaling robust）。

- [x] §6 run_e2e.py gate_b3 改用改进后 verifier 分數（Mode A / 改进 Mode B）
- [x] §6 run_e2e.py gate_b2 改用 frame-level CAR
- [x] §6 run_e2e.py 加 N-scaling grid {0,100,1000,5000}
- [x] §6 evaluate_method 整合 b_wer/u_wer 到 results
- [ ] §6 跑 E2E（methods × N × seeds）→ competitive parity 表
- [ ] §6 記錄 S-c/S-d 判據结果

---

## 7. 消融（完整矩陣，每項 × seeds {0,1,2}）

**原有（Phase 1）+ 新增（改进）**

| ID | 變体 | 对应 | 假設 |
|---|---|---|---|
| A1_objective | CED loss on/off | 改進 1 | 對比損失救 Mode B（PARCO 消融同构） |
| A2_mode | Mode A vs B vs A+B fusion | 机制 | presence vs precision vs 融合 |
| A3_anchor | anchor KL on/off | S-JEPA | 軟接地 vs 硬接地；与 scale 交互 |
| A7_windows | window 长度变体 | masking | window 估计影响 |
| A_new1 | mining {none,fixed,iterative} | 改進 2 | 渐进加难让 ed-1 可學 |
| A_new2 | similarity-CNN vs 残差 vs fusion | 改進 3 | 直接音素匹配 vs 残差反事实 |
| A_new3 | pretrain scale {9.75h,116h,960h} | 改進 6 | 規模救 Mode B（學習曲線） |
| A_new4 | CED × mining × scale 组合 | 1+2+6 | 最佳组合 |

**框架**：`ablations/runner.py`（config hash + seed 入账本 ledger）+ `experiments/run_ablations_real.py`。修 Phase 1 遗留 bug（group1 `numpy.ndarray has no attribute dim`）。

- [ ] §7 修 Phase 1 消融遗留 bug（numpy dim）
- [ ] §7 A1（CED on/off）× 3 seeds
- [ ] §7 A2（mode）× 3 seeds
- [ ] §7 A3（anchor）× 3 seeds
- [ ] §7 A7（windows）× 3 seeds
- [ ] §7 A_new1（mining）× 3 seeds
- [ ] §7 A_new2（similarity-CNN）× 3 seeds
- [ ] §7 A_new3（scale 學習曲線）
- [ ] §7 A_new4（组合最佳）× 3 seeds
- [ ] §7 ledger 完整（config hash + seed 入账）

---

## 8. Robustness（噪聲/RIR、anti-context）

- **Noise/RIR aug**（proposal S2，P9 缺口）：build 增广（噪声 SNR 扫描 + RIR 卷积）→ E2E 鲁棒性（对照 UGPCB/PARCO distractor robustness）。
- **Anti-context（false accept）**：系统报 FA（`anti_context_score` 已有）；所有方法同报（proposal 协议）。
- **OOV split + R@5**（对照 PronCFT）：明确 OOV test split。

- [ ] §8 Noise/RIR 增广 build（CPU，不抢 GPU）
- [ ] §8 E2E robustness（噪聲/RIR × methods）
- [ ] §8 Anti-context FA 系统报（所有方法同表）
- [ ] §8 OOV split + R@5

---

## 9. 文獻對比 + 定位 + 統一 harness

**定位节（report）**：SOTA 表带完整条件（base model/资料集/指标/N）+ ⚠ 互不可比标记（benchmarks.md 诚实红线）：
- PARCO（2509.04357）：AISHELL-1 CER 4.22% / DATA2 WER 11.14% @1000 distractors；NE-CER 1.57-3.56% @N=0-5000。
- PAC（2509.12647）：相对 WER −30.2%(LS)/−53.8%(AISHELL)；biased WER −31.8%/−60.5%。
- PronCFT（2610.25766）：OOV recall +23.68pp（59.89→83.57%）。
- UGPCB（Interspeech 2026）：F1 90.81% / recall +16.04% / precision −0.78%。
- H-PRM（2508.18295）：PRR 提升。
- Trie-multi-pron（APSIPA 2025）：LibriSpeech B-WER −43%/−44% / U-WER 不变。
- Score-learning-filtering（2510.23849）：**最接近的方法学对手**（学习 score → 过滤 + shallow fusion + per-token discriminative loss）。
- AFG-Bias（Interspeech 2026，**最直接对手**，benchmarks.md Tier 2 重实作）。

**同轴定位**：我们的 E2E B-WER/recall/F1 vs 文献（带 ⚠ caveat，永不混入统一结果表）。

**统一 harness**：`eval/cbias_harness.py` + `configs/eval_protocol.yaml`——重跑 closest competitors（AFG-Bias、2510.23849）on our conditions（固定 base model/词表/distractor 种子/指标集）。这是 rigorous head-to-head（M3+ 范畴，staged；先 Tier 1 rerun 6 条）。

**Pre-registration**：P-a（B-WER ≥ AFG-Bias 重实作）/ P-b（U-WER ≤ 0.2）/ P-c（中文同音，依赖 Stage 2）/ P-d（FPR@95%recall N≤5000）——`ablations/runner.py` ledger 记录 config hash + seed。

- [ ] §9 文献定位节（SOTA 表 + 条件 + ⚠）写进 report
- [ ] §9 同轴定位（我们 E2E vs 文献，带 caveat）
- [ ] §9 Tier 1 统一 harness 重跑（6 条 baseline）
- [ ] §9 AFG-Bias / 2510.23849 重实作/重跑（closest competitors，视时间）
- [ ] §9 Pre-registration P-a/B/C/D 记录进 ledger

---

## 10. 報告（report.html 更新）

- 更新 `experiments/report_final.py`：加改进结果（Mode B after 1/2/3/6）、E2E competitive parity 表（vs N）、N-scaling 曲线、完整消融、文献定位节、robustness、学习曲线（scale）。
- matplotlib 图表（英文标签，DejaVu 无 CJK glyph；正文繁中浏览器渲染）。
- 诚实分析：什么 work、什么不、vs SOTA、优势/劣势、什么条件改变结论。
- 回答用户五问 + competitive parity 完整性检查。

- [ ] §10 report_final.py 加改进 + E2E parity + N-scaling + 消融 + 文献定位
- [ ] §10 图表更新（matplotlib）
- [ ] §10 诚实分析 + 五问回答更新
- [ ] §10 最终 report.html 交付

---

## 11. 時間線 + 資源 + GPU 預算

**Staged（英文先行，中文 Stage 2）**

| Stage | 内容 | 预估 | GPU |
|---|---|---|---|
| 1a | 改进 1（CED）实作 + 训练 + 消融 | ~0.5 天 | GPU1 训练 |
| 1b | 改进 2（mining）+ 改进 3（CNN）实作 + 训练 | ~0.5-1 天 | GPU1 |
| 1c | E2E parity（gate 修正 + N-scaling）+ 完整消融 | ~0.5 天 | GPU1（Whisper + 训练并行/串行） |
| 1d | 改进 6 Stage B（116h pretrain）+ 学习曲线 | ~0.5 天 | GPU1 |
| 1e | Robustness（noise/RIR）+ 文献定位 + report | ~0.5 天 | CPU 增广 + report |
| 2a | 改进 6 Stage C（960h pretrain，视资源） | ~1-2 天 | GPU1 |
| 2b | AISHELL-1 中文 parity（用户确认后） | ~2-4 天 | GPU1 |

**GPU 并行策略**：改进训练（GPU1）+ E2E Whisper（GPU1，与训练串行或 batch 错峰）+ 数据 prep/mining（CPU 40 核）+ noise 增广（CPU）。榨乾 Pro 6000 但不超订（避免 OOM/降速）。

**资源检查**：/data 6.6T free（full LibriSpeech ~960h 需先估 size + 下载时间）；GPU1 96GB（verifier 5.18M + Whisper-large-v3 同卡需注意显存）。

- [ ] §11 Stage 1a-1e 执行（英文 parity 完整）
- [ ] §11 Stage 2a（960h scale，视资源）
- [ ] §11 Stage 2b（AISHELL-1，用户确认）
- [ ] §11 GPU 并行不超订 + 显存监控

---

## 12. Checkbox 追蹤總表（milestone）

- [x] **M1** 改进 1（CED loss）实作完成 + unit test 绿（209 passed、CED 整合 smoke-tested）
- [ ] **M2** 改进 2（mining）实作完成 + unit test 绿
- [ ] **M3** 改进 3（similarity-CNN）实作完成 + unit test 绿
- [ ] **M4** Mode B（改进后）AUC ≥ CAR + 0.03（S-a）或诚实记录失败
- [ ] **M5** E2E competitive parity 表（B-WER/U-WER/R/P/F1/FA/KER vs N）产出
- [ ] **M6** 完整消融矩阵（A1/A2/A3/A7/A_new1-4）× 3 seeds + ledger
- [ ] **M7** 改进 6 学习曲线（9.75h/116h/960h）
- [ ] **M8** Robustness（noise/RIR/anti-context/OOV）
- [ ] **M9** 文献定位节 + Tier 1 统一 harness 重跑
- [ ] **M10** 最终 report.html（含所有图表 + 诚实分析 + 五问）交付
- [ ] **M11**（Stage 2）AISHELL-1 中文 parity（用户确认）
- [ ] **M12**（Stage 2）960h scale 预訓練（视资源）

**纪律**：每完成一个 checkbox 回去打勾；证伪的判据如实记录（不藏坏结果）；对手自报数字永不进统一结果表（诚实红线）。