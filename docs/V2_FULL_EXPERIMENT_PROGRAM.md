# V2.0 完整實驗計畫（Full Experiment Program）：JEPA 校準驗證 × SOTA — 多 SOTA 同基準 +  bilingual + scaling laws

> **Status**: 🔄 進行中（會隨執行進度更新 checkbox — 做完打勾）
> **Last updated**: 2026-12-22
> **對應**: proposal v2.0 + `docs/RESEARCH_DIRECTION_SURVEY.md` + `docs/V2_PRECISION_PLAN.md`（核心 Phase 0–3，subagent 跑中）
> **主軸**: JEPA 校準式預測驗證加在 SOTA biasing（AFG-Bias 式 CAR + plug-in）之上、專攻 precision/false-accept。**本計畫扩展至**：多 SOTA 同基準比較 + 英文/簡體中文 bilingual + scaling laws（1k hr）+ 完整評測 suite + tables/figures。
> **算力**: 只用 GPU1（RTX PRO 6000, 95GB）；工作流 本地 → push → server（551a-t, apoman@**192.168.171**→ 正：192.168.39.171）→ pull

---

## 0. 可比性硬條款（ACL rigor，proposal §6.6.5 + 紅線）

「跟 SOTA 在同一基準線比較」的方法論前提：

- **SOTA 自報數字永不直接進我們主表**（base model/詞表/指標不同 → 互不可比）。
- **三層做法**：
  - **Tier 1（rerun）**：可重跑的 SOTA（LM shallow fusion、CTC-WS、base models）在我們**統一 harness**（同資料集/base model/詞表/指標）下重跑——內部公平比較。
  - **Tier 2（reimplement/align）**：AFG-Bias（CAR，已重現）+ 我們校準闸；**條件與其實報條件逐維對齊**（dataset/base model/詞表），使我們數字能放它旁邊比。
  - **Tier 3（cite only）**：BR-ASR/UGPCB/EHRA/NAM+ 等自報數字——**單獨一表 + 明確 comparability caveats**（不可直接比）。
- **條件對齊硬條款**：所有比較 run 同一骨架/同 Whisper/同詞表/同 distractor 种子/同 seeds/同 anti-context——只变方法。

---

## 1. 工作流（Workstreams）

### WS1 — 核心實驗（校準闸 vs heuristic 闸）【wave-1 + wave-2 全部完成；主判據 GO（gate-level 全 N；N=1000 带操作點保留意见）】
- 见 `docs/V2_PRECISION_PLAN.md` Phase 0–3。harness：`experiments/run_v2_core.py`（288 unit tests green）。
- 核心問題：JEPA 校準闸是否勝 heuristic 闸的 precision/false-accept（FPR@95%TPR −30% 或 AUC +0.05、ECE<0.05、recall 保持、N=1000 不消失）。

**【wave-1 結果 2026-12-22 16:54 UTC，N∈{0,100}×3 seeds，全部實跑數字】**

Gate-level（校準 split；isotonic 校準，CV5 ECE；deploy target FPR=1%）：

| gate | AUC | FPR@95%TPR | ECE(iso) | recall@FPR1% |
|---|---|---|---|---|
| jepa_utt N=0 | **0.9761** | **0.1125** | 0.0385 | **0.815** |
| car_utt N=0 | 0.5973 | 0.9225 | 0.0568 | 0.020 |
| jepa_utt N=100 | **0.9891** | **0.0550** | 0.0256 | **0.9075** |
| car_utt N=100 | 0.5819 | 0.8250 | 0.0763 | 0.0275 |
| jepa_word | 0.7612 | 0.4934 | 0.0152 | —（raw 空间 1%FPR 不可行：22.6% 負樣本分數飽和@1.0 → word 闸用校準 P-阈 0.08）|
| car_word | 0.6004 | 0.9314 | 0.0024 | 0.0075 |

E2E（插入音訊，whisper-large-v3 frozen，α_gate=4.0，3 seeds mean±std；400 pos / 300 anti）：

| arm | recall N=0 | recall N=100 | B-WER N=0 | B-WER N=100 | overall WER N=0/100 | anti FA（轉寫級）| gate_any_fa_anti N=100 |
|---|---|---|---|---|---|---|---|
| no_gate | 0.117 | 0.117 | 0.905 | 0.905 | 0.116 | 0.000 | — |
| always_boost（ceiling）| 0.338 | 0.320 | 0.698 | 0.796±0.109 | 0.383/0.396 | 0.000/0.001±0.002 | — |
| car_word_gate | 0.122 | 0.122 | 0.900 | 0.900 | 0.117 | 0.000 | 0.260±0.009 |
| car_utt_gate | 0.125 | 0.120±0.002 | 0.897 | 0.903±0.002 | 0.117/0.127 | 0.000 | 0.016±0.007 |
| jepa_word_gate | 0.173±0.002 | 0.199±0.005 | 0.857±0.003 | 0.833±0.004 | 0.147/0.171 | 0.000 | 0.001±0.002 |
| **jepa_utt_gate** | **0.307±0.002** | **0.304±0.002** | **0.730±0.002** | 0.812±0.110 | 0.328/0.359 | 0.000 | **0.019±0.006** |

paired bootstrap（jepa_utt − car_utt，95% CI）：recall Δ=+0.1817 [+0.1450,+0.2200]（N=0）/ +0.1842 [+0.1475,+0.2217]（N=100）——CI 不含 0；B-WER Δ=−0.1675 [−0.2042,−0.1325]（N=0 顯著）/ −0.0917 [−0.1933,+0.0825]（N=100 **不顯著**，seed 間變異大 ±0.110）。

**判據核對（plan §4，開跑前寫死）**：
- 主判據 Gate-Precision：FPR@95%TPR 降低 −87.8%（N=0）/ −93.3%（N=100）≥30% ✓✓；AUC +0.379/+0.407 ≥ +0.05 ✓✓；ECE(iso) 0.0385/0.0256 < 0.05 ✓；recall 保持（Δrecall CI 不含 0，jepa_utt = always_boost ceiling 的 90-95%）✓ → **N∈{0,100} 主判據 GO**。**N=1000 不消失**：wave-2 已落地 → 最终判決见下方 wave-2 节（precision GO + recall 1% 操作點保留意见）。
- E2E 判據：B-WER 改善 ≥ heuristic 基线——N=0 ✓（heuristic ≈ no_gate 無改善；jepa −0.168 顯著）；N=100 ✗ 不顯著（變異大）。overall WER 退化 ≤0.2 绝对点——**+0.212（N=0）/+0.243（N=100）vs no_gate，超出 0.2 ✗（α=4.0 下 borderline FAIL，照實報）**；anti-background WER 不变（0.026 ✓）。退化來源 = u_wer 0.182→0.60-0.70（注入對背景轉寫的代價）→ α/更嚴 FPR target 的 ablation 列為後續（Phase 4）。
- 誠實註記：① 轉寫級 anti_false_accept 全臂 ≈0（floor effect，與 s3 pivot 一致——frozen Whisper-large-v3 + α=4.0 不在乾淨 anti 音訊插入詞）；precision 區分體現在 gate-level FPR 控制 + candidate 級 anti-fire（car_word 0.260 vs jepa_utt 0.019）。② CAR 骨架自身 retrieval 瓶頸：N=100 時 CAR top-K 只召回真詞 R@5=0.078 / R@50=0.503（heuristic 臂受 gate+retrieval 雙重限制）。③ word 级 JEPA 闸 raw 空间 1%FPR 不可行（分數飽和）→ 部署信号为 utt 级闸（與 s3 結論一致）。

**事故記錄（照實）**：wave-1 calscore 15:51 UTC crash（pivot hybrid 快取名稱慣實不匹配 n21 vs n20，修复 `7a0f549` + 2 回歸測試）；N=100 校準打分未浪費（快取已寫入），15:53 重啟後 ~1 min 通過。wave-1 全链 15:53→16:54 UTC 完成（calscore→score→b0→calibrate→gate-eval→smoke→e2e×3→analyze，全 exit=0）。

**產物**：`outputs/experiments/v2_core/`（`v2_summary__v2.md`、`gate_metrics__v2.json/csv`、`bootstrap_ci__v2.json`、`v2_results__v2*.json/csv`、`calibration_v2__v2.json`、`retrieval_diag__v2.json`、圖）；logs `logs/v2w1_*.log`。

**wave-2（N=500/1000）結果 2026-12-22 22:47 UTC / 12-23 06:47 CST（3 seeds，全實跑，全 stage exit=0，早於 ETA ~08:30-10:30）**：

Gate-level（校準 split；jepa_utt N=500/1000 vs car_utt）：

| gate | AUC | FPR@95%TPR | ECE(iso) | recall@FPR1% | recall@FPR5% |
|---|---|---|---|---|---|
| jepa_utt N=500 | **0.9813** | **0.1000** | 0.0427 | **0.86** | 0.92 |
| car_utt N=500 | 0.5714 | 0.8750 | 0.0658 | 0.005 | 0.035 |
| jepa_utt N=1000 | **0.9819** | **0.1067** | 0.0443 | **0.0**（阈值饱和——见下）| **0.94** |
| car_utt N=1000 | 0.5776 | 0.8000 | 0.0642 | 0.0 | 0.0467 |

E2E（插入音訊，α=4.0，3 seeds；subsets N=500: 250 pos/200 anti，N=1000: 150 pos/100 anti）：

| arm | recall N=500 | recall N=1000 | B-WER N=500/1000 | overall WER N=500/1000 | anti FA（轉寫級）| gate_any_fa_anti N=500/1000 |
|---|---|---|---|---|---|---|
| no_gate | 0.128 | 0.140 | 0.880/0.873 | 0.116/0.140 | 0.000 | — |
| always_boost（ceiling）| 0.321±0.007 | 0.318±0.014 | 0.716/0.744 | 0.384/0.481 | 0.000/0.007±0.005 | — |
| car_word_gate | 0.133 | 0.140 | 0.875/0.873 | 0.117/0.140 | 0.000 | 0.385/0.407 |
| car_utt_gate | 0.128 | 0.140 | 0.880/0.873 | 0.116/0.140 | 0.000 | 0.003/0.003 |
| jepa_word_gate | 0.196±0.009 | 0.202±0.003 | 0.824/0.867 | 0.188/0.260 | 0.000 | 0.013/0.000 |
| **jepa_utt_gate** | **0.285±0.009**（ceiling 89%）| 0.140（= no_gate，闸未触发）| **0.749±0.008**/0.873 | 0.343/0.140 | 0.000 | **0.017/0.000** |

paired bootstrap（jepa_utt − car_utt，95% CI）：recall Δ=+0.1573 [+0.1147,+0.2013]（N=500，不含 0 ✓）/ +0.0000 [0,0]（N=1000，闸未触发）；B-WER Δ=−0.1307 [−0.1720,−0.0920]（N=500 显著 ✓）。overall WER vs no_gate：+0.227（N=500，borderline FAIL 同 wave-1——injection-policy 成本）/ +0.000（N=1000，闸未触发的平凡通过）。anti-background WER 全臂不变（0.028/0.032 ✓）。

**「N=1000 不消失」最终判決（诚实，照實報）**：
- **precision 維度 GO**：anti-FA 轉寫級 0.0000、candidate 級 0.000；判别力 AUC 0.9819 保持、ECE(iso) 0.0443<0.05（harness verdict 原文「survives」）。
- **recall 維度在固定 1% FPR 操作點收益歸零**：校準 split（150 pos/150 neg，小樣本）上 1% target-FPR 阈值饱和到 raw-score 上限（threshold_raw=2.0 → 校準 TPR@1%FPR=0.0）→ e2e 闸完全未触发（gate_tpr_true=0.000，jepa_utt 全指标 = no_gate）。**放寬到 5% FPR 操作點 TPR 即恢复 0.94**（threshold_raw=0.999999）→ 定性：**大 N 操作點/阈值推導問題（含小校準樣本粒度效应），非判别力损失**；大 N 操作點重校準列 Phase 4。
- **CAR retrieval 瓶頸（全 N）**：R@5 = 1.0（N=0）→ 0.0775（N=100）→ 0.024（N=500）→ 0.0（N=1000）；R@50 = 1.0 → 0.5025 → 0.1613 → 0.1067——骨架检索是 recall 第一性瓶颈。

**主判據最终狀態（plan §4）**：FPR@95%TPR −30% 或 AUC +0.05 ✓✓（全 N：−86.7~−93.3% / +0.38~+0.41）；ECE<0.05 ✓（jepa 全 N 0.026-0.044）；recall 保持 ✓（N=0/100/500 CI 不含 0）；N=1000 不消失——precision ✓ + recall 1% 操作點零收益（阈值饱和，5% 操作點恢复）→ **主判據 GO（gate-level 全 N；e2e recall 维度带 N=1000 操作點保留意见，诚实呈现）**。

**產物**：`outputs/experiments/v2_core/`（`v2_summary__v2.md` 全表+verdict、`gate_metrics__v2.{json,csv}`、`bootstrap_ci__v2.json`、`v2_results__v2_tidy.csv`、`retrieval_diag__v2.json`、`figures/v2_*.png` wave-2 完整版）；logs `logs/v2w2_*.log` + `logs/v2_wave2_cont.log`（链尾「WAVE2 CONTINUATION COMPLETE」）。最終報告：`docs/REPORT_V2_FINAL.html`（WS6，由 `scripts/ws6_build_final_report.py` 從產物解析生成）。

### WS2 — 多 SOTA 同基準比較

> **【WS-C C1.4 rescopes（2026-12-25，`docs/BASELINE_FAITHFULNESS_AUDIT.md` §5）】** 本节标题的「多 SOTA」表述已 rescoped：統一 harness 下實際覆盖＝EN {LM-weighted static hotword boosting (ungated)、off-the-shelf CTC spotter-score gate (CTC-WS-inspired)、CAR-style heuristic gate (AFG-Bias-inspired)、controls}＋zh {CAR-style gate、controls}。臂的 display 名稱依 audit relabel（內部 arm keys 不变）；「multi-SOTA」措辭在 WS-A/WS-B 忠实對比落地前不升级。以下 checkbox/狀態記錄為历史文本。
- [ ] **S2.1** Tier 1 rerun：LM shallow fusion、CTC-WS、無 biasing base（統一 harness；cbias/NeMo 或重實作）
- [ ] **S2.2** Tier 2：AFG-Bias CAR（已重現）+ 我們校準闸——同骨架對照（heuristic vs 校準）
- [ ] **S2.3** 完整指標 suite：WER/B-WER/U-WER/anti-context/recall/F1/occurrence-KER + precision（false-accept rate/FPR@95%TPR/ECE）
- [x] **S2.4** Tier 3 文獻表（BR-ASR/UGPCB/EHRA/NAM+ 自報數字 + caveats，**单独列、不进主表**）——產物：`docs/WS2_TIER3_CITATIONS.md` + `outputs/experiments/ws2/ws2_tier3_citations.csv`（由 `experiments/ws2_tier3_citations.py` 從 `benchmarks/registry.py` 單一來源生成；21 條 Tier-3，BR-ASR/UGPCB/EHRA/NAM+ 突出；自報數字照 caveat 隔離、不进主表）
- [ ] **S2.5** distractor 扫描 N∈{0,100,500,1000,2000} + ≥3 seeds + paired bootstrap CI / McNemar

**WS2 运行状态（14:00 CST 如實）**：S2.1/S2.3/S2.5 的实验链已在 server GPU1 启动（`experiments/v2_ws2_chain.sh`，13:37 CST 第 4 次啟動；cache-backed 可续跑）。已完成：LM 词表打分（train-clean-100 transcripts，4,859 词）、β grid 選定 **β=8.0**（F1 0.336 / anti_fa 0.0，grid {1,2,4,8} 上限——如實記錄）、CTC spotter 校準 sanity 全過（decode-CER 選定 blank=0，CER 0.134；per-row spoken-vs-random 控制 AUC 0.816 ≥ 0.65 gate）、hybrid 800-row 校準完成（thr=-3.869，gate AUC 0.6595，FPR@95TPR 0.9399——如實弱）、rare_extra CAR templates **done 3359/3359（0 failed）**。**首批真實結果（13:56 CST，N=0 ×3 seeds 一致）**：lm_shallow_fusion F1 **0.2021** / anti_fa 0.0000；ctc_ws_gate F1 **0.1928** / anti_fa 0.0000（參照：no_gate F1 0.117、always_boost 0.280——LM 臂介於其間，CTC 臂略低；N=100-2000 sweep 進行中）。**如實weak signal**：off-the-shelf wav2vec2-base-960h alignment scores 在本 insertion benchmark 上 pooled query-vs-distractor AUC 僅 ~0.50-0.57（探針實測：所有正規化變體皆然；row 內 query rank 中位 8.5/21）——ctc_ws_gate 臂照樣以 FPR-controlled threshold 跑，結果如實呈現（機件控制 AUC 0.816 證明 DP/blank/forward 機件正常，弱的是 pooled 判別力本身）。結果落地路徑：`outputs/experiments/ws2/`（md+csv）+ `docs/WS2_TIER3_CITATIONS.md`；表格完成後本節勾選 S2.1/S2.3/S2.5。

### WS3 — Bilingual（英文 + 簡體中文）
- [x] **S3.1** 英文：LibriSpeech rare5k（已有，116.72h）——`data/hf/librispeech_rare5k/`（36,801 utt / 116.72h，conversion_stats 2026-12-21）+ `experiments/data/inserted/`（train 3000 / gate 1800 / e2e_pos 400 / e2e_anti 300）；词表隔离 0 overlap 已由 WS1 Phase 0 验证（core/rare_pool/distractor pairwise disjoint）
- [x] **S3.2** 簡體中文：AISHELL-1（國語 Mandarin/簡體）——**資料可用性確認 + 下载 + 中文熱詞表构造**（對齊 AFG-Bias AISHELL-1 設定）。**完成 2026-12-22 夜（全量實測，詳見 `docs/WS3_BILINGUAL_DATA_PREP.md`）**：① 可用性確認——OpenSLR-33 官方 tarball（15,582,913,665 B）直连下载完成（8 路并行 resumable，~55 min；gzip/tar/嵌套解压全验证）；**重要发现：HF 镜像 AISHELL/AISHELL-1 只有 100/400 speakers = 不完整**（manifest 已加 WARNING）；官方 split 编码在目录结构（train/dev/test）。② 下载+预处理——verify：141,925 wav 全头部扫描（100% 16 kHz mono 16-bit、0 错误；speakers 340/40/20、轉寫覆蓋 120,098/14,326/7,176 逐 split 精確吻合論文；325 無轉寫 wav 如實記錄）；convert：**141,600 rows / 178.97 h / 20.6 GB unified arrow**（`data/hf/aishell1/`，回读验证通过）；segments：EN-mirror 背景池 aishell_{train,dev,test}.npz（3200/1500/1200）。③ 中文熱詞表——**1500 詞**（jieba POS 專名 10,851 候選 + repo M0 n-gram 池，TRAIN-only 来源）、blocks train 900/val 300/test 300 **disjoint 斷言通過**、distractors 1000 **0 overlap 斷言通過**；SeACo-AISHELL1-NE 對齊資產 verbatim 拷貝 + 計數復驗全 match（1334/600/371、808/400/226）、overlap 如實测量。④ 基建——`scripts/ws3_aishell_download.sh` + `ws3_aishell_prep.py` + `ws3_zh_hotwords.py` + 5 unit tests（suite green）。**Gap（S3.3 前）**：中文插入音頻需 zh TTS voice（server 現只有 Piper en_US）。
- [x] **S3.3** 同方法双语跑（校準闸 vs SOTA baselines，同一 harness）——**完成 2026-12-23（全链真实跑，08:33 UTC / 16:33 CST DONE；产物 `outputs/experiments/v2_ws3_bilingual/`：v2zh_summary md+csv / gate_metrics / bootstrap_ci / bilingual_comparison.{md,csv,json}）**。**协议与 EN 全同**（同 6 臂、同 seeds 20261221-22-23、同 calibration 纪律、同 deployment FPR 1%、zh 用 CER 族指标替代 WER；窗口 (230,320) ms/音节 + CAR 26 帧/音节——实测 TTS 语速校准）。**zh verifier**（config-matched disc-head，train 6.3 min）：gate2 s-AUC **0.5336**（EN 参照 0.5462）vs CAR 0.6299、disc-logit pvr AUC **0.7637**（EN 0.744）、ECE iso 0.0362；verdict go=False 如实记（Mode-B s 曲线 zh 弱于 CAR——disc-head 才是携带信号者，同 EN 结论）。**Gate-level zh vs EN**：jepa_utt_n0 AUC **0.9645**（EN 0.9761）recall@1%FPR 0.6975（EN 0.815）；jepa_word AUC **0.7572**（EN 0.7612）；car_word 0.6622（EN 0.6004）；car_utt_n0 0.6507（EN 0.5973）。**E2E（N∈{0,100}×3 seeds，zh）**：N=0 recall——no_gate 0.302 / always_boost 0.630 / car_word 0.318 / car_utt 0.328 / **jepa_word 0.365 / jepa_utt 0.544**；N=100——jepa_word **0.362±0.014** vs car_word 0.306。**Precision/false-accept 双语方向一致**：gated 臂 anti-FA zh 0.000-0.0033（N=100 均值 0.001±0.002）vs always_boost 0.005±0.006（单 seed 最高 0.0133）；Δrecall(jepa−car) N=0：EN +0.182 / **zh +0.217**（utt）、EN +0.051 / **zh +0.048**（word，bootstrap CI [+0.024,+0.073] 不含 0）——**校準闸的 precision 优势在 zh 复现**。**如实异常**：① zh jepa_utt N=100 闸未触发（recall==no_gate 0.302；utt_n100 recall@1%FPR=0.0——raw-statistic 阈值在 tie 质量上饱和，与 EN N=1000 操作点归零同族病理；N=0 正常触发 recall 0.544）；② zh 基线 recall/CER 更高（no_gate 0.302/0.367 vs EN 0.117/0.116——AISHELL+Whisper 基线更难）；③ retrieval N=100 R@5=0.0917（zh）。**运行方式（用户 12-23 指令）**：GPU0 并行 + serve 保护 watchdog（`experiments/ws3_gpu0_serve_guard.py` + `v2_zh_launch_gpu0.sh`，commit 1020c3b/e18e61a）——guard 对 serve 流量 ~8 次 pause/resume，serve 全程未受扰（VRAM 58.6→60.6GB 渐进 KV warming、free 恒 ≥30GB、util 峰值 0% 即 WS3 被 pause）。修 3 个链上 bug（0cafc3c 长窗口 control-window fallback、e18b964 del torch ×2、e18e61a del ctx_classes）——全部真实踩到真实修。S3.4（zh 同音词压力集）照实 pending。
- [ ] **S3.4**（stretch）中文同音詞壓力集（呼應 CBCB/AFG-Bias；RC1 邊界探索）

### WS4 — Scaling laws（規模從小做到大，最終最大點 = 1k hr）
**原則（使用者指定）：規模從小做到大**——像之前的學習曲線（9.75h → 116h）一样**逐級放大**，每個规模点跑同一校準闸训练/评测协议 + 記錄 precision/false-accept + B-WER，画 scaling 曲線；**最終最大點 = 1k hr data（960h build）**。

**【WS4 status note（2026-12-23 03:00 CST，三点完成）】**
- **S4.2 960h 預訓練已启动**（GPU1，`logs/pretrain_960h_v2.log`）：`segments_960h` build 已驗證完整（train.npz 202.8 GiB、945.1h/262,969 segments、offsets/waveform spot-check 通過；dev 4.7h）；`.cpu()` OOM fix（e32e61d）在 server 代码内（早前 06:02 崩溃 run 实为 SSH 断连 SIGHUP，非 OOM——其 log 显示 posterior 已在 CPU、训练到 step ~599 无 traceback 中断；crash run ckpt 保留为 `encoder_pretrain_960h_crashed_step499/`）。**Step count = 28000 @ batch 1024**（rationale：① 与 proposal §6.7「batch 1024 大規模預訓練」及之前 launch 的 config 一致；② 訓練預算延续學習曲線的 epoch 慣例——9.75h 點 320k draws/8,775 crops = 36.5 epochs、116h 點 3.07M/77,735 = 39.5 epochs、960h 點 28.7M/709,276 = 40.4 epochs，逐點 epoch 數保持 ~36–40，最大规模點不被 under-train；③ 其余超参与 116h run 完全一致：lr 3e-4、ema 0.999、lam_k 1.0→0.1、win_len 32、seed 20261221、splits train,dev；lam_k schedule 为 step/steps 相对，故 schedule 形状不变）。预计 ~2.3h 训练 + ~15min 数据准备。**数据规模实测**（诚实标注，nominal vs measured）：pool span 11.67 / 103.94 / 949.71h，可用 4s-crop 量 9.75 / 86.4 / 788.1h（crops discard remainders；960h build train 945.1h + dev 4.7h）——CSV/图注均记录两套数字。
- **S4.3 gate 协议（三点全同，只变 encoder）**：`train_verifier_exp.py --disc-head --include-negatives --steps 4000`（config-matched 到 0.744 present-vs-rest disc-head 参考 run `verifier_p1_improved`：lam_m 0.5 default、lam_disc 1.0）× seeds {20261221,22,23}（= v1.5 学习曲线 seed 集）× `--pretrained-encoder` = 各规模 encoder ckpt。评测（`experiments/ws4_scaling_analysis.py`）：disc-head AUC present-vs-absent / present-vs-rest / present-vs-nearmiss + FPR@95%TPR + isotonic/Platt 校准（half-split 协议同 `calibrate_and_report`，rng seed 7）ECE + target-FPR（α∈{0.005,0.01,0.02}）闸行为；对照 = CAR（0.5994，同 gate 集）+ random-init disc（0.744）+ v1.5 Mode-B s 曲线（RC1 边界参考）。**B-WER 待核心 subagent（sa-0-bbf3c60a）的 calibrated-gate E2E 集成就绪后复用**（WS4 不阻塞于它）。
- **Ladder runner**：`scripts/ws4_gate_ladder.sh`（serial、resumable）；9h/116h 已 launch（`logs/ws4_gate_ladder_sm.log`），960h 待预训练完成。
- **【中間結果 2026-12-22 14:38，小/中完成】** 9.75h vs 116h（各 3 seeds、同一 gate 协议）：disc pva AUC **0.9921±0.0016 → 0.9965±0.0008**（+0.004，两点皆 ceiling——random-init 参考已 0.9914）；pvr **0.7441±0.0036 → 0.7448±0.0013**（flat，= random-init 0.744）；near-miss pvn **0.4962±0.0059 → 0.4931±0.0030**（chance 水平，RC1 边界随规模不变）；FPR@95%TPR(pva) 0.0155 → 0.0139（flat；final 3-seed mean——0.0166 为 2-seed 中期快照，01:55 更正）；ECE(iso,pva) **0.0206 → 0.0151**（改善、皆 <0.05）；**calibrated gate TPR@1%FPR 0.8384 → 0.8807**（+0.042，固定 false-accept 下 recall 微升）。初步判读：presence 判别已 ceiling，scaling 的可见信号在 gate 操作点（TPR@FPR）与校准质量——960h 点（预训练 87.9% @01:25，ETA ~02:20-02:40 CST；chain 接续 → 数字 ~03:00-03:30 CST）看是否延续。**B-WER**：核心 harness `run_v2_core.py`（04039fc）已 probe `--stage verify` 接受 ws4 gate checkpoint（checkpoint 载入验证通过 14:44；verify stage 全程因 CPU-bound protocol regression 未完——核心 agent 正自跑其 pipeline（tag v2），per-scale B-WER 复用留给其 E2E 集成，WS4 不阻塞）。
- **【960h 自動完成鏈 17:00 状态】** 960h 預訓練跑中（**step 22,499/28,000 = 80.4% @ 16:54**，l_pred 3.55 / l_anchor 0.50 / anchor_ent 98% —— 與 116h trajectory 一致、無坍縮；GPU1 與核心 agent pipeline（5-6 procs）共享——rate 0.3-1.0s/step 浮動、当前 contention 下 ETA ~18:15）。`scripts/ws4_chain_960h.sh`（server pid 810172、setsid 不離線、活验证 @ 16:55）会在 pretrain 结束後自動：① 驗證 history.json+ckpt → ② `ws4_gate_ladder.sh 960h`（3 seeds、同一 gate 协议，~30min）→ ③ `ws4_scaling_analysis.py`（全 9 runs → 最终 CSV+PNG，~18:50 完成）。**最終 artifact 路徑**：`outputs/experiments/ws4_scaling/{ws4_gate_scaling_runs.csv, ws4_gate_scaling_summary.csv, scaling_curves.png}` + `logs/ws4_chain_960h.log`（鏈 log 含最終 summary）。任何人可在 server 一句話重算：`cd ~/JEPA-Bias && .venv-gpu/bin/python experiments/ws4_scaling_analysis.py`。**注意**：server git 與 origin 已 diverge（核心 agent 直接在 server commit 了 ws1 progress/wave-2 watcher 等）——ws4 脚本/分析在 server 工作樹已验证為最新（pool_crops_hours/ece_pva/rand_init 全在）；divergence 不影響 ws4 管線，但 server 下次 pull 需 merge/rebase（核心 agent 自理）。
- **【960h 完成 + 三点 final（2026-12-22 18:52 UTC / 12-23 02:52 CST）】** 960h 預訓練完成（28000 steps / 258.3 min，l_pred 收斂 ~3.47、anchor_ent 98%，無坍縮；history.json + ckpt chain 自動驗證通過）→ chain 自動接：gate ladder 3 seeds（18:16:38→18:52:07，s20261221/22/23 全 exit=0，~11-13 min/seed）+ `ws4_scaling_analysis.py`（9 runs → 最終 CSV+PNG，18:52:09；chain log 以 "done" 結束）。**三点 final**（3 seeds mean±std；pool span 11.67/103.94/949.71h、4s-crop 9.75/86.4/788.1h）：disc pva AUC 0.9921±0.0016 → 0.9965±0.0008 → **0.9961±0.0003**（ceiling 由第三点确认；960h≈116h）；pvr 0.7441→0.7448→0.7474（mild drift ≈ random-init 0.744）；near-miss pvn 0.4962→0.4931→**0.4986**（**三点皆 chance——RC1 scale-invariant 由最終最大規模点确认**）；FPR@95%TPR(pva) 0.0155/0.0139/0.0167；ECE(iso,pva) 0.0206/0.0151/0.0215（皆 <0.05，**無單調趨勢——「隨規模改善」在第三点不成立，照實更正**）；ECE(platt) 0.0225/0.0186/0.0214；**校準闸 TPR@1%FPR 0.8384±0.041 → 0.8807±0.027 → 0.8729±0.003**（9h→116h mild gain 在 960h 保持；116h≈960h plateau；**960h seed 變異緊 ~10×**——操作點穩定性隨規模提升）；Mode-B 式 s AUC(p-v-r)（CSV `auc_s_pvr_mean`）0.526→0.518→0.511（≈ chance，RC1 邊界不隨規模改善；v1.5 曲線参考 0.527/0.515 無 960h 點）。**結論**：「flat-at-ceiling + mild operating-point gain（其後 plateau）+ 操作點穩定性隨規模提升 + RC1 scale-invariant」；「960h 延續還是 plateau」的答案 = **plateau**。Backstop 獨立復驗（03:00 CST）：CSV 拉回本地 per-scale 重算 mean/std（ddof=0）對照 summary + chain 輸出一致 ✓；新 scaling_curves.png 目检 4 panel × 3 點渲染完整。**B-WER**：per-scale 仍 deferred to WS1 e2e integration（by design）。

- [x] **S4.1** **規模梯隊规划 + 小/中规模先跑**：小（9.75h，encoder 已有）→ 中（116h，encoder 已有）→ 大（960h/1k hr，需重跑預訓練）；小/中两級可先跑（不等 960h）——**完成 2026-12-22**：梯隊规划见上 status note；9.75h/116h gate ladder 各 3 seeds 跑完（`ws4_gate_9h_s*`/`ws4_gate_116h_s*`，exit=0），中間結果见 status note
- [x] **S4.2** **960h（1k hr）encoder 預訓練重跑**（最大规模点；build 已存在：`experiments/data/` train.npz ~202.8GB/~945h；`.cpu()` OOM fix commit e32e61d；**GPU1 与 WS1 协调**——95GB 可共存、compute cycles 共享、监控 utilization）——**完成 2026-12-22 18:16 UTC**：28000 steps / 258.3 min（l_pred ~3.47 / anchor_ent 98%，無坍縮）；history.json + ckpt chain 自動驗證通過（見上 status note 完成 bullet）
- [x] **S4.3** 各规模点（9.75h/116h/960h）校準闸训练/评测（需 WS1 harness 就绪；9.75h/116h 先跑，960h 等预训练完成）——**完成 18:52 UTC**：960h gate ladder 3 seeds 全 exit=0（三点 × 3 seeds = 9 runs 齐；同一 gate 协议）
- [x] **S4.4** scaling 曲線：**9.75h → 116h → 960h（1k hr，最終最大點）**（預訓練數據規模 vs precision/false-accept + B-WER）——**完成 18:52 UTC**：三点 `scaling_curves.png`（4-panel）+ `ws4_gate_scaling_runs.csv`（9 runs）+ `ws4_gate_scaling_summary.csv`（3 行）；per-scale B-WER deferred to WS1 e2e integration（by design，非曲線遺漏）
- [ ] **S4.5**（stretch）bias 词表规模 scaling（N）+ model size scaling

### WS5 — 完整評測 suite
- [x] **S5.1** cbias 式統一協議（固定 base model + 詞表构造 + distractor 种子）——2026-12-23：`src/jepa_bias/eval/cbias_harness.py` 扩展 per-item bias 模式（`Sample.bias_words` + `SampleRunner` hook + per-item anti-context FA；全局模式不变，向后兼容，+3 integration tests）+ `experiments/run_ws5_suite.py --stage protocol`：固定 base model（whisper-large-v3）/rare5k 词表构造/distractor 种子（20261221-22-23）下**重放全部真实 cached decodes**——6 臂 × N∈{0,100,500,1000} + 2 个 N=1000 recal 变体 = 26 rows，0 missing cells；harness 重放与 v2_core 原始结果**数字一致**（cross-validation：jepa_utt N=100 recall 0.3042、N=1000 inert 0.14、recal_rank1pct 0.2689、recal_strict5pct 0.3089 ✓）；`--stage conditions` 机器对齐 ledger（`ws5_conditions_alignment.json`）：cbias_unified profile 3 violations 如实记录（beam 未跑、distractor sweep N∈{2000,5000} 超词表池 1500 上限、vocab_protocol 仅 EN 块）——其他 profile 的 dataset/model violations 亦如实列出
- [x] **S5.2** 指標實作完整（含 occurrence 級 KER、anti-context（Zhao 2019）、RTF 延遲）——2026-12-23：`--stage audit`（`ws5_metrics_audit.json`）：16 项 listed metrics 中 **11 项 implemented**（wer/b_wer/u_wer/anti_context/occurrence_ker/hotword_recall/hotword_f1/fpr_at_95tpr/roc_auc/ece/rtf），5 项 pending **如实标注 scope 原因**（cer/b_cer→WS3 zh 范围、phrase_wer→dyn-vocab track、mer/b_mer→code-switch 范围）；**RTF 实测（GPU1，`--stage rtf` → `ws5_rtf.json`）**：decode RTF ≈0.0164-0.0173（no_gate/always_boost/gated，N=100 与 N=1000 同量级——injection 几乎不增加 decode 时间）；**gated pipeline RTF 0.234@N=100 / 2.44@N=1000**——gate scoring 是延迟主項（per-item scoring 1.02s@N=100 → **10.2s@N=1000**，O(N) sliding-window 瓶頸，诚实报告：大 N 部署需 scoring 缓存/批量化）；N=1000 gated pass 用 recalibrated rank-1% 阈值计时（strict-1% 是已知 inert 点，两个阈值都记录在 meta）
- [ ] **S5.3**（stretch）更多資料集（Earnings-22 真實域、SlideSpeech 語碼切換）——**诚实标注边界**（缩放实验先主 benchmark）。**状态：pending（未做）**——Earnings-22/SlideSpeech 数据资产未构建，超出 v2.0 主协议范围；照實保留 unchecked
- **诚实备注（S5.1/S5.2 交叉）**：v2.0 数据集每 item 恰 1 个 hotword occurrence → occurrence 級 KER 数值上等于 recall（`1−lost/total` ≡ `preserved/total`）——这是数据集性质非指标重复 bug；KER 的 count-aware 逻辑在 multi-occurrence 数据（WS3 zh / stress sets）才有区分度，实现+单测已就位

### WS6 — Tables + figures + 報告
- [ ] **S6.1** 主表：method × metric（bilingual、多 SOTA、≥3 seeds mean±std）
- [ ] **S6.2** 圖：precision-recall/false-accept tradeoff、校準曲線（reliability）、scaling 曲線、N-scaling、bilingual 对比
- [ ] **S6.3** matplotlib base64 embed HTML report（`make_report.py`/`report_final.py` 路線）
- [ ] **S6.4** 完整報告：逐條回答研究問題 + Gate 成敗 + SOTA 定位 + 優劣勢 + 什麼條件改變結論

---

## 2. 可行性 + 優先級（誠實，使用者時間有限）

| 優先級 | 工作流 | 備註 |
|--------|--------|------|
| **最高（現在跑）** | WS1 核心（跑中）+ WS4 scaling（**小/中 9.75h/116h 先跑 + 960h/1k hr 預訓練先启动**） | scaling 从小做大、1k hr 是最终最大点；960h 长周期先启动 |
| **高** | WS2 多 SOTA（Tier 1/2 + 主 benchmark）、WS3 bilingual（AISHELL-1） | 主比較 + 双语 |
| **中** | WS4.2–4.3 scaling 闸实验、WS5 完整 suite | |
| **必做** | WS6 tables/figures + 報告 | 交付物，无论如何完成 |
| **stretch（诚实标注）** | BR-ASR/UGPCB 完整重現、9-dataset 全 suite | → Tier 3 引用 / 主 benchmark 先 |

**GPU1 共享协调**：WS1（核心，小模型 + Whisper）+ WS4.1（960h 預訓練，~16GB）共存——监控 utilization、必要时错开重负载阶段。

---

## 3. 誠實邊界（入論文，非失敗）

- **RC1**（near-miss 聲學消歧不可行）：expB 決定性 + 五重證據 → rigorous 負面/邊界結果。
- **JEPA fine-grained 限制**（Audio-JEPA 自认 weakest on KSV）：本提案做 **presence 验证**（Mode A 有效 0.74/0.98），不做 fine-grained near-miss 判别。
- **比較邊界**：缩放实验只與 CAR/AFG-Bias-style 骨架基線比（統一視窗）；完整 SOTA registry 是后续范畴——诚实标注。
- **文獻數字（Tier 3）不可與主表直接比**——caveats 白紙黑字。
- **Scaling 边界**：960h scaled 預訓練 vs proposal 完整 1k–10k h；Glas-JEPA 960h/57M 单实验室可行性佐证。

---

## 4. 成功判據（開跑前寫死、可證偽）

- **主判據（Gate-Precision，WS1）**：校準闸 vs heuristic 闸——FPR@95%TPR −30% 或 AUC +0.05、ECE<0.05、recall 保持、N=1000 不消失。
- **多 SOTA（WS2）**：統一 harness 下，校準闸 precision/false-accept 優於 Tier 1/2 baselines；B-WER ≥ strongest baseline、overall/anti-context WER 退化 ≤0.2 绝对点。
- **Bilingual（WS3）**：英文 + 中文双语方向一致（校準闸增益在双语都成立）。
- **Scaling（WS4）**：scaling 曲線诚实呈现（增益是否随規模扩大；若平台期诚实报告——Mode B 学习曲线已示规模救不了不可行机制，但 Mode A/校準闸可能不同）。