# V2.0 實驗計畫：JEPA 校準式預測驗證 × SOTA biasing — 解 precision/false-accept

> **Status**: 🔄 進行中（會隨執行進度更新 checkbox — 做完一項回去打勾）
> **Last updated**: 2026-12-23 01:10 CST（wave-1 完成：P1.x/P2.x/P3.1/P3.2/P3.4 打勾；P3.3 部分（N=500/1000 wave-2 跑中）；結果見 `V2_FULL_EXPERIMENT_PROGRAM.md` WS1 節）
> **主軸**：把 **JEPA 校準式預測驗證器**以 **plug-in 方式加在 SOTA biasing 骨架（AFG-Bias 式 CAR retrieval + 注入凍結 Whisper）之上**，專攻領域公認瓶頸——**precision/false-accept/over-biasing**（當今所有 gating 全是 heuristic、無校準、無 false-accept 概率保證）。不重造 recall/retrieval 紅海。
> **算力**: RTX PRO 6000 Blackwell（97887 MiB），**只用 GPU1**（`CUDA_VISIBLE_DEVICES=1`）；GPU0 他人使用勿動
> **工作流**: 本地 `~/JEPA-Bias` develop → `git push` → server（551a-t, apoman@**192.168.39.171**）`git pull` → 跑實驗
> **資料**: `/data/apoman/JEPA-Bias/`（symlink 回 repo）
> **圖表**: 一律 Python matplotlib（base64 embed 進 HTML report）
> **歷史 plan**（如為歷史記錄）：`archive/PHASE1_MODEB_EXPERIMENT_PLAN.md`（Mode B 診斷）、`archive/PIVOT_EXPERIMENT_PLAN.md`（pivot E2E）、`archive/CONTEXT_DISAMBIQ_PLAN.md`（context 特徵）——其結論已整合進本 plan 与 proposal v2.0

---

## 0. 方向與目標（v2.0）

**問題**（survey §2 G1，proposal §1.2）：contextual biasing 瓶頸已從 recall 轉到 precision，但 2025–2026 所有前沿 gating 全是个別手調 heuristic（AFG-Bias BCE gate、UGPCB entropy gate、Adaptive CATT detector、CTC-WS spotter score）——**無一把校准、無 false-accept 率保證**。

**解法**（本提案）：JEPA 條件式預測殘差 → **校準成 P(在場) 概率** → 在**目標 false-accept 率**下運行的 precision gate，以 **plug-in 加在 SOTA biasing 骨架上**。給領域缺的「概率原理 + false-accept 控制」。

**不做的**（誠實邊界）：
- ❌ near-miss/homophone **聲學**消歧（RC1，expB 決定性：真 w′-inserted 訓練下 pv-nearmiss 0.525、l_disc 平台 0.56）→ 列為 rigorous 負面/邊界結果（§6）。
- ❌ 重造 retrieval/recall（BR-ASR/RECAST 已 SOTA，紅海）。
- ❌ 一昧結合 LLM/SpeechLLM（幻覺/scale collapse/成本；若作接地延伸另論）。

---

## 1. 已有資產（直接复用，不重做）

| 資產 | 狀態 | 位置 |
|------|------|------|
| Mode A presence 闸（disc head） | ✅ present-vs-absent **0.744**、BCE 收斂 ~0.01 | `train_verifier_exp.py`（`--disc-head`） |
| utt-gate（utterance-level presence） | ✅ AUC **0.9877**、TPR 0.815–0.90 @ 1% FPR | pivot 校準产出 |
| CAR 基線（AFG-Bias-style retrieval） | ✅ 已重現（滑窗 cosine + max-mean） | `experiments/car_baseline.py` |
| 校準基建（isotonic/Platt + target-FPR） | ✅ 就緒 | `jepa_bias/models/calibrator.py` |
| E2E 協議（b_tokens>0 修復） | ✅ reference 含 spoken hotword | `experiments/pivot_protocol.py` |
| S-JEPA encoder + 條件式預測器 | ✅ 已預訓練 | `jepa_bias/models/{encoder,predictor}.py` |
| 插入資料管线（train/gate/e2e） | ✅ train=3000/gate=1800/e2e_pos=400/e2e_anti=300 | `experiments/data/inserted/` |

---

## 2. 系統設計（v2.0）

```
bias 詞表 B ──► [SOTA 骨架] CAR retrieval（候選選擇，AFG-Bias-style 滑窗 cosine）
                     │  top-K 候选
                     ▼
              [本提案] JEPA 校準式預測驗證闸
                     │  預測殘差 → 校準 P(在場) → 目標 false-accept 率閾值
                     ▼  （替換/ augment  heuristic gate：CAR cosine / BCE）
              [SOTA 骨架] plug-in 注入凍結 Whisper（logits-domain / shallow fusion）
                     ▼
                  轉寫 → 評測（precision/false-accept 为主）
```

- **SOTA 骨架**（复用）：CAR retrieval 选候选 + plug-in 注入冻结 Whisper（AFG-Bias 已被验证的 plug-and-play 路）。
- **本提案novelty**：把骨架里的 heuristic presence gate 换成 **JEPA 校准式预测验证**（概率原理 + target-FPR 控制）。
- **对比轴**：同一骨架下，heuristic gate（CAR cosine/BCE）vs JEPA 校准 gate——isolates 校准验证的贡献。

---

## 3. 執行階段（全部 checkpoint 化、可中斷重啟；做完打勾）

### Phase 0 — 資產驗證（groundwork）
- [x] **P0.1** CAR 基線在修復後 E2E 協議上跑通（`car_baseline.py`，b_tokens>0 確認）
- [x] **P0.2** Mode A 闸（disc head + utt-gate）checkpoint 载入 + 打分验证
- [x] **P0.3** 校準基建验证（isotonic/Platt fit + target-FPR 阈值 + ECE）
- [x] **P0.4** E2E 協議回归（b_tokens>0、anti-context U-side  intact）

### Phase 1 — SOTA 骨架整合（AFG-Bias-style plug-in）
- [x] **P1.1** CAR retrieval（候選选择）接入 biasing pipeline（top-K 候选 + 分数）——2026-12-22：`car_scores_sliding` 进 v2 harness（`run_v2_core.py`），CAR 臂 + top-K retrieval 诊断（`retrieval_diag__v2.json`：N=100 R@5=0.078/R@50=0.503，骨架瓶頸照實記錄）
- [x] **P1.2** plug-in 注入冻结 Whisper（logits-domain fusion / shallow fusion；AFG-Bias 式 sparse mask 可选）——2026-12-22：whisper-large-v3 frozen + α_gate=4.0 注入；smoke `injection_nonempty=True`；s3 假設快取復用逐-list 验证
- [x] **P1.3** heuristic gate 基线（CAR cosine 阈值 / BCE-style）实作——作为对照（同一骨架）——2026-12-22：`car_word_gate` + `car_utt_gate` 臂（同骨架/同阈值协议，target-FPR quantile）
- [x] **P1.4** 骨架 smoke test：注入生效、b_tokens>0、recall>0——2026-12-22：`smoke__v2.json` pass=True（n_items=12, injection_nonempty=True, recall_always_boost=0.167）

### Phase 2 — JEPA 校準式預測驗證闸（核心 novelty）
- [x] **P2.1** Mode A 预测残差 → presence score（复用 disc head + utt-gate）——2026-12-22：disc-head sliding 分數 + utt-max 統計进 v2 harness（校準 split AUC 0.9761@N=0 / 0.9891@N=100）
- [x] **P2.2** 校準（isotonic/Platt）→ P(在場)（held-out 校準集，與 gate/e2e 詞表 disjoint）——2026-12-22：`fit_all_gates`（isotonic+Platt，CV5 ECE）；pivot_cal split 词表與 e2e disjoint（P0 已验证 0 overlap）；ECE(iso) 0.0385/0.0256 < 0.05
- [x] **P2.3** target-FPR 阈值 → gate 决策（在目标 false-accept 率下运行）——2026-12-22：per-N `threshold_at_fpr`（deploy 1%）；word 闸 CalibratedGate P-阈（raw 空间 1%FPR 不可行→照實記錄）；e2e anti-fire 0.019@1% target（N=100）
- [x] **P2.4** 校准闸接入骨架（替换/ augment P1.3 的 heuristic gate）——2026-12-22：`jepa_word_gate` + `jepa_utt_gate` 臂，同骨架/同 α/同協議對照 car 臂
- [x] **P2.5** ECE + reliability diagram（校準品質）——2026-12-22：`gate_metrics__v2.json` reliability bins + analyze 图（adaptive panels）；ECE 进主表

### Phase 3 — precision/false-accept 評測（核心實驗）
- [x] **P3.1** 指標实作：false-accept rate、recall@fixed-FPR、FPR@95%TPR、ECE、B-WER、overall WER、anti-context score（Zhao 2019）——2026-12-22：全指標进 `gate_metrics__v2.json` + `v2_summary__v2.md`（anti_false_accept 轉寫級 + gate_any_fa_anti candidate 級雙軌；recall@FPR1%/5%、FPR@95%TPR、ECE iso/platt CV5、b_wer/u_wer/overall_wer/anti_bg_wer）
- [x] **P3.2** 主对比（同一骨架/協議）：JEPA 校准闸 vs CAR heuristic 闸 vs no-gate vs always-boost——2026-12-22 wave-1：6 臂（word/utt × jepa/car + no_gate + always_boost）× N∈{0,100} × 3 seeds 全跑完（詳 `V2_FULL_EXPERIMENT_PROGRAM.md` WS1 結果節；主判據 N∈{0,100} GO）
- [~] **P3.3** distractor 扫描 N ∈ {0, 100, 500, 1000}——N∈{0,100} ✓（wave-1 完成）；N=500/1000 跑中（wave-2a 校準打分 + score workers + 主链，watcher 自動化；「N=1000 不消失」判據待此）
- [x] **P3.4** ≥3 seeds {20261221,22,23} + paired bootstrap CI / McNemar——2026-12-22：3 seeds × paired bootstrap（BOOT_N=10000，per-item 配對，pos/anti 分層重取樣）CI 进主表；McNemar 未实作（以 paired bootstrap 覆盖，照實註記）

### Phase 4 — 消融（robustness-first）
- [x] **P4.1** 校准 vs heuristic gate（核心消融）——2026-12-23：核心數據已存在（WS1 六臂 jepa校準闸 vs car heuristic闸 × 全 N × 3 seeds：`gate_metrics__v2.json` + `v2_results__v2.json`，主判據 GO 見 WS1 節）；Phase 4 補 **N=1000 操作點重校準 e2e 重跑**（`v2_phase4_ablations/recal_e2e_results.json`，3 seeds 全實跑）：rank-1% 規則 recall **0.253/0.273/0.280**（mean 0.269，vs inert 0.140；paired Δ CI [+0.073,+0.189] 不含 0）、strict-5% **0.287/0.313/0.327**（mean 0.309，Δ CI [+0.107,+0.236]）；**anti-FA 轉寫級全 seeds 0.000**（precision 控制保持）；overall-WER 代價照實報（rank1pct +0.198 borderline、strict5pct +0.297 FAIL——注入策略成本見 P4.4）
- [x] **P4.2** 闸组件：disc head vs utt-gate vs 残差（哪个 carrying discrimination signal）——2026-12-23：`components_p42.json`（cached blobs，無新 scoring）——**disc head utt-max carrying discrimination signal (AUC)**：校準 split AUC 0.981-0.989（FPR@95TPR 0.055-0.107）、e2e pos-vs-anti AUC 0.981-0.992；CAR retrieval 近 chance（校準 0.571-0.607 / e2e 0.583-0.607，FPR@95TPR 0.80-0.93）；Mode-A 残差弱且**符號反轉**（cached c_ra AUC 0.24-0.32 → 取負 0.68-0.76，仍遠低於 disc；N=0 word-level 0.2383→0.7617）。诚实 coverage gap：per-N 校準 blob 無 ra（scoring 時丢弃）；N=0 e2e anti 行皆空 → None（如实记录，不造假）
- [x] **P4.3** 校準方法：isotonic vs Platt——2026-12-23：引用既有 `gate_metrics__v2.json`（ece_iso_cv5 vs ece_platt_cv5，無新跑）——**Platt 在 utt 闸系统性失敗**：jepa_utt ECE(platt) 0.074-0.130（全 N >0.05 判據 ✗）vs ECE(iso) **0.026-0.044（全 N <0.05 ✓）**；car_utt 兩者皆未校準（0.057-0.076）；word 級兩者皆通過（≤0.0152/0.0026）→ **isotonic 是正確 calibrator**（與 pivot plateau 教訓一致：utt 分數天花板(platform)處 Platt 的 sigmoid 無法表達階梯）
- [x] **P4.4** target-FPR / 阈值 sensitivity（false-accept 控制曲线）——2026-12-23：`recal_frontier.csv` + `recal_thresholds.json` + `policy_cached.json` + `policy_alpha_*`/`policy_topk_*`（GPU 實跑 + cached 分析）：
  - **N=1000 飽和診斷**：strict 規則不可行（2/150 negatives 钉在 ceiling=1.0 → tie mass 1.33% > 1% target → 阈值饱和 → inert）；**rank 規則恢復**（k=⌈0.01×150⌉=2 → thr=1.0，校準 TPR 0.827，achieved FPR 1.33%——+0.33pp overshoot 照實報，ceiling ties 下無法精確命中 1%）；strict-5% 可行（thr=0.99999905，TPR 0.94，FPR 4.67%）
  - **N=100 target-FPR sensitivity**：target 0.25%→10% → 校準 TPR 0.885→0.970、e2e pos-fire 0.881→0.974、anti-fire 0.014→0.128——**分數飽和使 FPR-target 操縱槓桿弱**（收紧 target 幾乎不減 firing）
  - **注入策略 sweep（Ablation B 問答：存在 keeping regression ≤0.2 的 policy 嗎？——存在，但需牺牲部分 recall）**：α sweep N=100×3 seeds 實跑——α=2：recall 0.195-0.200、 regression **+0.021~+0.029 ✓**；α=4（既有）：recall 0.303-0.308、regression +0.235~+0.256 ✗（已知 borderline FAIL）；α=8：「recall」0.525-0.543 但 **WER>2.2（轉寫 destroyed——該 recall 是幻覺插入inflated，诚实标注不可用）**。topK 注入（gate fired → 只注入 disc top-K）：K=10@N=100 regression **+0.044~+0.075 ✓**（recall 0.205-0.223）、K=30 +0.053~+0.087 ✓（recall 0.215-0.238）；**N=1000 組合政策（rank1pct gate + topK）**：K=10 regression **+0.040~+0.051 ✓** 且 recall 0.213-0.233（vs inert 0.140）——大 N 下「recall 恢复 + WER 判據通過」可同時Achieved，代價是 recall 上限受 top-K 覆盖限制（真詞 disc rank：top-10 覆盖仅 ~49-58%@N=100，topk gate_tpr_true 0.40-0.56 vs full-list 0.77-0.96）

### Phase 5 — Benchmarks + SOTA 定位
- [ ] **P5.1** cbias 式協議对齊（固定 base model + 詞表构造 + distractor 种子）
- [ ] **P5.2** SOTA 文獻表（BR-ASR/AFG-Bias/UGPCB/EHRA/NAM+）——**单独列、明确 comparability caveats（不同 dataset，不可直接比）**
- [ ] **P5.3**（stretch）ContextASR-Bench / HearInContext 对齊评测

### Phase 6 — 分析 + 報告（使用者交付物）
- [ ] **P6.1** tables + figures（matplotlib base64 HTML report）：主表（gate 变体 × 指標）、precision-recall/false-accept tradeoff、校準曲線、N-scaling
- [ ] **P6.2** RC1 邊界結果诚实呈现（near-miss 聲學消歧不可行 + context informative vs vacuous delineation）
- [ ] **P6.3** 完整報告：逐條回答研究問題 + Gate 成敗 + SOTA 定位 + 優劣勢 + 什麼條件改變結論

---

## 4. 成功判據（開跑前寫死、可證偽）

- **主判據（Gate-Precision）GO**：同一骨架下，JEPA 校准闸相对 CAR heuristic 闸——
  - false-accept：FPR@95%TPR **降低 ≥30%** 或 ROC-AUC **+0.05 以上**；**且** N=1000 distractor 扫描下增益不消失；**且** 校準後 ECE < 0.05。
  - recall 保持：recall@fixed-FPR 不显著低于 heuristic 闸（或以可接受 recall 代价换大幅 false-accept 下降）。
- **E2E 判據**：B-WER 改善 ≥ strongest heuristic-gate 骨架基线，同时 overall/anti-context WER 退化 ≤ 0.2 绝对点。
- **若 NO-GO**：诚实分析（根因、校准 vs 机制、什么条件改变结论）——仍有 reviewer 价值（Mode A 0.74/0.98 已证 presence 可分；negative 是 boundary 非失败）。

---

## 5. 評測協議（條件對齊硬條款，proposal §6.6.5）

- 所有对比 run **同一骨架/同一 Whisper/同一词表/同一 distractor 种子/同一 seeds/同一 anti-context**——只变 gate（heuristic vs JEPA 校准）。
- 词表隔离：校準集 / gate 集 / e2e 集词表 disjoint blocks（respect train-on-test）。
- 統計：paired bootstrap CI / McNemar；≥3 seeds。
- 文獻数字（Tier 3）**永不进主表**——单独列 + caveat。

---

## 6. 誠實邊界（入論文，非失敗）

- **RC1（near-miss 聲學消歧不可行）**：expB 決定性（真 w′-inserted 訓練 pv-nearmiss 0.525、l_disc 平台 0.56/chance 0.693）+ 五重證據（學習曲線/ED-sweep/D1 probe/Phase 1a/expB）。→ 「聲學模糊、語言消歧」在 context informative 時成立（NM-B head-to-head cloze 0.917/psim 0.983）、random-background insertion 時信息論為空。rigorous delineation。
- **JEPA fine-grained 限制**：Audio-JEPA 自认 weakest on keyword spotting——本提案用 JEPA 做 **presence 验证**（Mode A 有效 0.74/0.98），**不做** fine-grained near-miss 判别（那是边界）。
- **比較邊界**：縮放實驗只與 CAR/AFG-Bias-style 骨架基线比（统一视窗）；完整 SOTA registry 是后续范畴——诚实标注。

---

## 7. 風險與緩解

| 風險 | 緩解 |
|------|------|
| 校准闸 vs heuristic 闸無显著差异 | 诚实 NO-GO 分析；Mode A 0.74/0.98 已证 presence 可分，boundary 仍有价值 |
| plug-in 注入破坏骨架 recall | P1.4 smoke test 早抓；注入强度可调（AFG-Bias α 式） |
| E2E 合成 hotword 被掩蔽 | 已修协议（b_tokens>0）；停頓插入/高 SNR 备选 |
| 時間不夠 | checkpoint 化 + 優先級：Phase 0–3 最高（核心科学問題）、Phase 6 必做（交付物） |
| GPU contention | 钉死 GPU1；多进程共享（95GB 足够） |

---

## 8. 時間預算 + 優先級（使用者時間有限）

1. **最高**：Phase 0–2（资产验证 + 骨架 + 校准闸）——核心 novelty viability
2. **高**：Phase 3（precision/false-accept 评测）——主判据
3. **中**：Phase 4（消融 rigor）
4. **必做**：Phase 6（分析 + 报告 + tables/figures）——使用者交付物，无论如何完成
5. **stretch**：Phase 5.3（外部 benchmark 对齐）