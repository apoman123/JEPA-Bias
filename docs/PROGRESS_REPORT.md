# PreVer-Bias v2.0 — 進展報告（living report）

> **用途**：使用者就寢期間的自動進展報告。醒來讀這個就知道所有實驗進展 + 結果 + 诚实状态。
> **Last updated**: 2026-12-23 00:10 CST（WS1 orchestration 接管：wave-1 calscore 失败修复+重启；wave-2a 重启 + wave-2 watcher 就位；wave-1 结果待 analyze）
> **原則**：實驗照實做、照 plan 做（`docs/V2_FULL_EXPERIMENT_PROGRAM.md` + `docs/V2_PRECISION_PLAN.md`），**不偷懶、不造假**。所有數字來自實際 run（server GPU1）。

---

## 方向（定案，使用者確認 2026-12-22）

JEPA 校準式預測驗證闸**加在 SOTA biasing（AFG-Bias 式 CAR retrieval + plug-in 注入凍結 Whisper）之上**，專攻 **precision/false-accept**（全場 heuristic gating → 校準概率闸 + target-FPR 控制）。

- **基座**：AFG-Bias（precision 研究問題 + plug-in 架構的最優適配；最直接對手）。
- **「最好」判定**：WS2 同基準重跑實測（不靠文獻自報排名——不可比）。
- **比較基線**：BR-ASR / UGPCB / GLCLAP / EHRA / VISH / NAM+ / CBCB（Tier 1 重跑 / Tier 2 對齊 / Tier 3 引用+caveats）。
- **Bilingual**：英文 LibriSpeech rare5k + 簡體中文 AISHELL-1。
- **Scaling laws**：規模從小做大（9.75h → 116h → 960h），**最終最大點 = 1k hr data**。
- **誠實邊界**：RC1（near-miss 聲學消歧不可行，expB 決定性）列為 rigorous 負面/邊界結果。

---

## 当前状态（2026-12-23 00:10 CST 更新）

### 跑中的工作（server 進程，GPU1）
| 工作流 | 状态 |
|--------|------|
| **WS1 核心 wave-1**（校準闸 vs heuristic 闸，N∈{0,100}×3 seeds）| 跑中：calscore N=100 ✓ → score ✓（s3 缓存复用）→ b0/e2e 解码中 → calibrate/gate-eval/smoke/analyze 待跑。链：`experiments/v2_wave1.sh`（setsid，log `logs/v2_wave1.log`）|
| **WS1 wave-2a**（N=500/1000 校準打分）| 跑中（15:56 UTC 重启，cache 隔离；log `logs/v2w2a_calscore.log`）|
| **WS1 wave-2 watcher** | 就位（PID 848709）：等 WAVE1 DONE → 等 WAVE2A DONE → wave-2 score workers（3 per-seed）→ wave-2 主链（b0 → e2e×3 → gate-eval → analyze 全 N 合并）|
| **WS4 scaling**（960h 预训练）| 跑中（PID 808843，ETA ~17:00 UTC；勿动）+ WS4 chain（PID 810172，勿动）|

> WS3 bilingual 数据 prep 由另一 subagent 负责（最后已知状态：AISHELL-1 官方 tarball 下载/解压修复中，见其 commit `432cec7`/`b4aa91d`）——细节以其自身报告为准。

### Server（551a-t，apoman@192.168.39.171，GPU1）
- **GPU0 他人使用（basalt serve）——勿动**。GPU1：960h 预训练 + wave-1 + wave-2a 共存（监控 utilization）。
- **事故记录（已修复）**：wave-1 calscore 15:51 UTC crash（exit=1）——`hybrid_blob` 找不到 pivot hybrid 缓存：文件名约定不匹配（pivot 按 distractor 数命名 `..._n20_...`，v2 代码误用总候选数 21 拼 `..._n21_...`）。N=100 校準打分本身已完成并缓存（无 GPU 时间浪费）。修复 `7a0f549`（`HYBRID_N_DISTRACT = HYBRID_N_CAND - 1` + 3 处路径 + 2 个回归测试，288 tests green），15:53 UTC 重启链，calscore ~1 min 通过（缓存命中 + hybrid CAR pass）。
- **待办 sync**：GitHub push 在本会话被 cron 审批策略拦截（`git push origin main` blocked）——本地+server 已同步，push 等使用者/父会话执行。

---

## 计划 + 状态（checkbox 详见 `V2_FULL_EXPERIMENT_PROGRAM.md` / `V2_PRECISION_PLAN.md`）

- [~] **WS1 核心实验**（校準闸 vs heuristic 闸，precision/false-accept）— 跑中（wave-1 解码阶段 + wave-2a 校準打分 + wave-2 watcher；harness 完成、288 tests green）
- [ ] **WS2 多 SOTA 同基准**（Tier 1/2/3 可比性）— 待核心 harness 就绪
- [x] **WS3 Bilingual**（EN rare5k + zh AISHELL-1）— **S3.1/S3.2 数据 prep 完成**（2026-12-22 夜，全量实测见 `docs/WS3_BILINGUAL_DATA_PREP.md`）；S3.3 实验待 harness
- [~] **WS4 Scaling laws**（9.75h → 116h → 960h=1k hr 最终最大点）— 跑中
- [ ] **WS5 完整评测 suite**（WER/B-WER/U-WER/anti-context/recall/F1/KER + precision false-accept/FPR@95%TPR/ECE）
- [ ] **WS6 Tables + figures + report**（matplotlib base64 HTML）

---

## 结果（随实验完成更新——所有数字来自实际 run）

### WS1 核心：校準闸 vs heuristic 闸（precision/false-accept）
> **wave-1 完成（2026-12-22 16:54 UTC，N∈{0,100}×3 seeds，全部實跑）**；wave-2（N=500/1000）跑中。詳表見 `V2_FULL_EXPERIMENT_PROGRAM.md` WS1 節。
>
> **Gate-level（校準 split，deploy FPR=1%）**：jepa_utt N=0/100：AUC **0.9761/0.9891** vs car_utt 0.5973/0.5819；FPR@95%TPR **0.1125/0.0550** vs 0.9225/0.8250（−87.8%/−93.3%，判據 ≥30% ✓✓）；recall@1%FPR **0.815/0.9075** vs 0.020/0.0275；ECE(iso) **0.0385/0.0256** < 0.05 ✓（car 0.0568/0.0763 ✗ 未校準）。jepa_word AUC 0.7612 vs car_word 0.6004（word 级 raw-1%FPR 不可行——分數飽和，部署信号为 utt 闸）。
>
> **E2E（α=4.0，3 seeds）**：jepa_utt_gate recall **0.307±0.002 / 0.304±0.002** = always_boost ceiling（0.338/0.320）的 90-95%，car_utt 仅 0.125/0.120（≈no_gate 0.117）；paired bootstrap Δrecall(jepa−car) +0.182/+0.184，CI 不含 0 ✓。B-WER：N=0 jepa 0.730±0.002（vs car 0.897，Δ 顯著）；N=100 0.812±0.110（Δ CI 含 0，變異大——照實報）。**overall WER 退化 +0.212/+0.243 vs no_gate（>0.2 判據 borderline FAIL @α=4.0，照實報；α/更嚴 FPR ablation 列後續）**；anti-background WER 不变 0.026 ✓。轉寫級 anti_FA 全臂 ≈0（floor effect，與 s3 一致）；candidate 級 anti-fire：car_word 0.260 vs jepa_utt 0.019。
>
> **判據狀態**：主判據（Gate-Precision）N∈{0,100} **GO**；「N=1000 不消失」待 wave-2（wave-2a 校準打分跑中，watcher 自動化接續）。
>
> **事故（照實）**：wave-1 calscore 曾於 15:51 UTC crash（pivot hybrid 快取名稱慣實 n21 vs n20 不匹配）——修复 `7a0f549` + 回归测试，重启后全链 61 min 完成（全 stage exit=0）。

### WS4 Scaling：9.75h → 116h → 960h（1k hr 最终最大点）
> 待结果。核心问题：校準闸 precision/false-accept 是否随 encoder 预训练规模 scale（上升/平台/下降）？
>
> （9.75h/116h ladder 完成后先填；960h 等预训练完成。Mode B 学习曲线保留为 RC1 边界：9.75h 0.5267±0.0105 → 116h 0.5152±0.0133）

### WS2 多 SOTA 同基准
> 待结果（待核心 harness）。统一 harness 下校準闸 vs Tier 1/2 baselines；Tier 3 文献表单独列 + caveats。

### WS3 Bilingual
> **S3.2 中文數據 prep 完成（2026-12-22 夜，全量實測）**：AISHELL-1 官方 OpenSLR-33 全量下载（HF 镜像不完整 100/400 spk → 已绕开 + manifest WARNING）；verify 141,925 wav（100% 16 kHz mono、speakers/轉寫計數逐 split 精確吻合論文）；convert 141,600 rows/178.97 h unified arrow（`data/hf/aishell1/`，回读验证）；背景池 aishell_{train,dev,test}.npz；中文熱詞表 1500 詞（jieba NE + n-gram、TRAIN-only、blocks 900/300/300 disjoint 斷言、distractors 1000 0-overlap）+ SeACo-AISHELL1-NE 對齊資產（計數復驗全 match）。詳見 `docs/WS3_BILINGUAL_DATA_PREP.md`。实验（S3.3）待 harness；gap = 中文插入音頻需 zh TTS voice。双语方向一致性待验证。

---

## 诚实状态

**已完成**：
- Proposal v2.1（方向重新锚定 + 完整实验计划整合 + §6.7 scaling law 重构）
- 完整实验计划（`V2_FULL_EXPERIMENT_PROGRAM.md` WS1–WS6 + `V2_PRECISION_PLAN.md` Phase 0–6）
- docs 清理（9 个旧方向 plan 归檔 `docs/archive/`，git history 保留 + README 索引）
- WS1 Phase 0 资产验证（词表隔离 0 overlap、缓存验证）
- WS1 v2 harness（`run_v2_core.py`：verify/calscore/score/b0/calibrate/gate-eval/smoke/e2e/analyze 全 stage 链 + core-verdict + paired bootstrap + 图；288 unit tests green）+ wave-1 calscore N=100 缓存 + score 缓存（s3 复用）
- WS4 基建（gate ladder runner + scaling-curve analysis + chain script，tests 206 green）+ 960h 预训练启动
- **WS3 S3.2 中文数据 prep 完成**（2026-12-22 夜）：AISHELL-1 官方 OpenSLR-33 全量下载 + 验证（141,925 wav、计数逐 split 吻合论文）+ unified arrow 转换（141,600 rows/178.97h，回读验证）+ EN-mirror 背景池 + 中文热词表 1500 词（disjoint blocks 断言通过）+ SeACo 对齐资产（计数复验全 match）；基建 3 脚本 + 5 unit tests；详见 `docs/WS3_BILINGUAL_DATA_PREP.md`

**进行中**：WS1 wave-1 解码阶段（b0 → e2e×3 seeds → analyze；15:51 UTC 曾因 hybrid 缓存文件名 bug crash，已修复 `7a0f549` + 回归测试并重启——照實记录）、WS1 wave-2a（N=500/1000 校準打分）+ wave-2 watcher、WS4 960h 预训练（~17:00 UTC）+ 9.75h/116h gate ladder。~~WS3 AISHELL-1 数据 prep~~ → **已完成（2026-12-22 夜，S3.2 全量跑完：下载/验证/转换/背景池/热词表，详见 WS3 Bilingual 节）**。

**待办**：WS1 结果提取（wave-1 analyze 落地后填 WS1 结果表 + 打勾 P1.x/P2.x/P3.x）、wave-2（N=500/1000）结果、WS2 多 SOTA（待 harness）、WS5 完整 suite、WS6 最终 report（HTML + tables/figures）、GitHub push（本会话被审批策略拦截，待使用者执行）。

---

## 醒来后怎么读
1. **这个文件**（`docs/PROGRESS_REPORT.md`）= 进展 + 结果 + 诚实状态。
2. **最终 report**（WS6，matplotlib base64 HTML，含 tables + figures）会在结果齐全后生成；路径将更新于此。
3. 所有实验照实做、照 plan 做；negative/plateau 结果诚实呈现（不造假）。
4. 有 blocker（如 AISHELL-1 下载受阻、960h 预训练超时）会诚实记录在「诚实状态」+ 此文件。