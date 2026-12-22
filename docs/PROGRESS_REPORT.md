# PreVer-Bias v2.0 — 進展報告（living report）

> **用途**：使用者就寢期間的自動進展報告。醒來讀這個就知道所有實驗進展 + 結果 + 诚实状态。
> **Last updated**: 2026-12-22 晚（使用者就寢前建立；夜間自動更新）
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

## 当前状态（2026-12-22 晚，就寢前）

### 跑中的工作（3 個 subagent + server 進程）
| 工作流 | Subagent | 状态 |
|--------|----------|------|
| **WS1 核心**（校準闸 vs heuristic 闸）| sa-0-bbf3c60a（deleg_40c86260）| Phase 0 资产验证完成（词表隔离 0 overlap ✓、缓存 ✓）、benchmarking gate throughput、写 v2 harness（校準闸 + E2E）中 |
| **WS4 scaling**（9.75h/116h/960h）| sa-0-cadf3a81（deleg_281d6f58）| 960h 预训练跑中（28000 steps @ batch 1024，CPU 加载阶段）+ 9.75h gate ladder 第一级跑中 + chain 自动化（预训练完成自动接 960h ladder + analysis）|
| **WS3 bilingual 数据 prep** | （本轮新 dispatch）| 可用性确认 ✓（OpenSLR-33 直连可下；**HF 镜像不完整 100/400 spk** → 改官方 tarball）；下载跑中（8 路并行 resumable，~5 MB/s）；中文热词构造器 + prep pipeline 已建成 smoke test ✓；待下载完成跑全量 |

### Server（551a-t，apoman@192.168.39.171，GPU1）
- 960h 预训练 + gate ladder + chain script 跑中（GPU1，`CUDA_VISIBLE_DEVICES=1`，SSH 断线存活）。
- **GPU0 他人使用（basalt serve，PID 227779）——勿动**。GPU1 util 暂时低（13%）预期内（预训练在 CPU 加载阶段）。

---

## 计划 + 状态（checkbox 详见 `V2_FULL_EXPERIMENT_PROGRAM.md` / `V2_PRECISION_PLAN.md`）

- [~] **WS1 核心实验**（校準闸 vs heuristic 闸，precision/false-accept）— 跑中（harness 构建）
- [ ] **WS2 多 SOTA 同基准**（Tier 1/2/3 可比性）— 待核心 harness 就绪
- [~] **WS3 Bilingual**（EN rare5k + zh AISHELL-1）— 数据 prep 跑中；实验待 harness
- [~] **WS4 Scaling laws**（9.75h → 116h → 960h=1k hr 最终最大点）— 跑中
- [ ] **WS5 完整评测 suite**（WER/B-WER/U-WER/anti-context/recall/F1/KER + precision false-accept/FPR@95%TPR/ECE）
- [ ] **WS6 Tables + figures + report**（matplotlib base64 HTML）

---

## 结果（随实验完成更新——所有数字来自实际 run）

### WS1 核心：校準闸 vs heuristic 闸（precision/false-accept）
> 待结果。核心问题：JEPA 校準闸是否胜 heuristic 闸（FPR@95%TPR −30% 或 AUC +0.05、ECE<0.05、recall 保持、N=1000 不消失）？
>
> （harness 就绪 + run 完成后填：方法 × 指标表、≥3 seeds mean±std、paired bootstrap CI）

### WS4 Scaling：9.75h → 116h → 960h（1k hr 最终最大点）
> 待结果。核心问题：校準闸 precision/false-accept 是否随 encoder 预训练规模 scale（上升/平台/下降）？
>
> （9.75h/116h ladder 完成后先填；960h 等预训练完成。Mode B 学习曲线保留为 RC1 边界：9.75h 0.5267±0.0105 → 116h 0.5152±0.0133）

### WS2 多 SOTA 同基准
> 待结果（待核心 harness）。统一 harness 下校準闸 vs Tier 1/2 baselines；Tier 3 文献表单独列 + caveats。

### WS3 Bilingual
> 数据 prep 中（AISHELL-1）。实验待 harness。双语方向一致性待验证。

---

## 诚实状态

**已完成**：
- Proposal v2.1（方向重新锚定 + 完整实验计划整合 + §6.7 scaling law 重构）
- 完整实验计划（`V2_FULL_EXPERIMENT_PROGRAM.md` WS1–WS6 + `V2_PRECISION_PLAN.md` Phase 0–6）
- docs 清理（9 个旧方向 plan 归檔 `docs/archive/`，git history 保留 + README 索引）
- WS1 Phase 0 资产验证（词表隔离 0 overlap、缓存验证）
- WS4 基建（gate ladder runner + scaling-curve analysis + chain script，tests 206 green）+ 960h 预训练启动

**进行中**：WS1 v2 harness、WS4 960h 预训练 + 9.75h/116h gate ladder、WS3 AISHELL-1 数据 prep。

**待办**：WS2 多 SOTA（待 harness）、WS5 完整 suite、WS6 最终 report（HTML + tables/figures）。

---

## 醒来后怎么读
1. **这个文件**（`docs/PROGRESS_REPORT.md`）= 进展 + 结果 + 诚实状态。
2. **最终 report**（WS6，matplotlib base64 HTML，含 tables + figures）会在结果齐全后生成；路径将更新于此。
3. 所有实验照实做、照 plan 做；negative/plateau 结果诚实呈现（不造假）。
4. 有 blocker（如 AISHELL-1 下载受阻、960h 预训练超时）会诚实记录在「诚实状态」+ 此文件。