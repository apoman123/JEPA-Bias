# PreVer-Bias v2.0 — 進展報告（living report）

> **用途**：使用者就寢期間的自動進展報告。醒來讀這個就知道所有實驗進展 + 結果 + 诚实状态。
> **Last updated**: 2026-12-23 13:35 CST（**Phase 4 ablations + WS5 suite 全部完成**：GPU1 實跑 recal e2e ×3 seeds ×2 操作點 + α sweep ×3 seeds ×4 α + topK ×2 K ×3 seeds（N=100）+ 組合政策 topK@N=1000 ×3 seeds + RTF 實測；WS5 unified protocol 26 rows 重放 cross-validation ✓ + conditions ledger + metrics audit；P4.1-P4.4 + S5.1/S5.2 checkboxes 已 check（S5.3 照實 pending）；產物 `outputs/experiments/v2_phase4_ablations/` + `v2_ws5_suite/`；GPU1 現空閑——所有鏈乾淨結束；本地 repo 與 origin 同步、server 已 pull）
> **原則**：實驗照實做、照 plan 做（`docs/V2_FULL_EXPERIMENT_PROGRAM.md` + `docs/V2_PRECISION_PLAN.md`），**不偷懶、不造假**。所有數字來自實際 run（server GPU1）。

---

## ★ 最終報告（WS6 — 已建成，醒來先讀這個）

**路徑**：`docs/REPORT_V2_FINAL.html`（692 KB / 708,704 bytes——11:23 CST 由使用者工作期重建：深色主題 + booktabs 表格 + 手繪 SVG Fig 1（gate-level AUC vs N）；tables + 4 張 figures base64 內嵌，瀏覽器直接打開；由 `scripts/ws6_build_final_report.py` 從 server 實際產物直接解析生成——無手工轉錄、結構+數字+圖片完整性已驗證；12:07 CST 複验：關鍵數字（0.9819 / 0.078 / 0.94 / 960h）+ 4×base64 圖 + SVG Fig 1 均在盤）

**三行摘要**：
1. **WS1 核心主判據 GO（N∈{0,100,500,1000}）**：JEPA 校準 utt 闸全規模 decisively 勝 heuristic CAR 闸（ΔAUC +0.38~+0.41、FPR@95%TPR 降低 86.7-93.3%、ECE(iso) 0.026-0.044 皆 <0.05）；e2e recall 收益 N≤500 保持（Δrecall bootstrap CI 不含 0：+0.182/+0.184/+0.157）。
2. **N=1000 誠實細節（照實報）**：precision 存活（anti-FA 0.0000、判别力 AUC 0.9819 保持）；但固定 1% FPR 操作點下校準阈值饱和到分數上限 → e2e 闸未觸發、recall 收益歸零（= no_gate）；放寬到 5% FPR 操作點即恢復 TPR 0.94——**大 N 操作點需重新校準（列 Phase 4），非判别力损失**。
3. **WS4 scaling（9.75h→116h→960h，三點×3 seeds 全實跑）**：flat-at-ceiling + mild operating-point gain（116h≈960h plateau）+ 960h seed 變異更緊（±0.003 vs ±0.041/±0.027）+ RC1 scale-invariant（near-miss ≈ chance 三點確認）——非「scale rescues」非「scale hurts」。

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

## 当前状态（2026-12-23 11:05 CST 更新）

### 所有自動鏈已完成（GPU1 空闲，utilization 0%、無殘留進程——06:59 CST 實查）
| 工作流 | 状态 |
|--------|------|
| **WS1 核心 wave-1**（校準闸 vs heuristic 闸，N∈{0,100}×3 seeds）| **完成 2026-12-22 16:54 UTC**（主判據 GO；结果已填入下方 WS1 结果节 + `V2_FULL_EXPERIMENT_PROGRAM.md`；产物 `outputs/experiments/v2_core/`；backstop 已对照实际产物独立复验全部数字 ✓）|
| **WS1 核心 wave-2**（N=500/1000 e2e + gate metrics，3 seeds）| **完成 2026-12-22 22:47 UTC / 12-23 06:47 CST（早於 ETA ~08:30-10:30）**。链序（`logs/v2_wave2_cont.log` 尾部实查）：calscore N=1000 完成 → watcher step 2 放行（22:37:54 UTC）→ step 3 无 in-flight score batch → step 4 idempotent top-up（score seed ×3 即时 exit=0，12/12 缓存齐）→ step 5 验证 **12/12** → 主链 `v2_wave2.sh`：score no-op → b0 → e2e ×3（22:46-22:47 UTC 全 exit=0）→ gate-eval → analyze → **「WAVE2 CONTINUATION COMPLETE」**（22:47:33 UTC），全 stage exit=0。**全部数字已落地并拉回本地**（见 WS1 结果节 wave-2 段 + 最终报告）|
| **WS4 scaling（960h）** | **完成 2026-12-22 18:52 UTC / 02:52 CST**：960h 预训练 done（28000 steps / 258.3 min，无坍缩）→ chain 自动接 gate ladder 3 seeds（全 exit=0）+ analysis（9 runs → 最终 CSV+PNG）。三点数字落地 + backstop 独立复验 ✓，见 WS4 结果节 |
| **WS3 S3.2 数据 prep** | **完成 + backstop 独立复验通过**（01:40 CST；全量实测见 `docs/WS3_BILINGUAL_DATA_PREP.md`）；S3.3 实验 = later round（待 harness + zh TTS voice gap）|

> **协调说明（照实）**：三个原始 subagent（WS1/WS3/WS4）为跨会话启动——本会话 delegate list 不显示它们；transcript mtime 证实 WS3/WS4/WS1 分别于 00:17/00:55/01:06 干净完成（各自向父会话交付了 final report）。本会话 dispatch 的 WS1 orchestration continuation（deleg_b5a158c5）亦已完成。server 端 watcher/chain 均由 setsid 脱管运行，全部自然结束（无 kill、无 crash、无重启）。

### Server（551a-t，apoman@192.168.39.171，GPU1）
- **GPU0 他人使用（basalt serve，11:05 複验 62.9 GB 占用——勿动）**。GPU1：**所有链已完成，现空闲**（11:05 CST 複验 utilization 0%、僅 2 MiB、無殘留進程；wave-2 + 960h + score workers 全部自然结束）。
- **事故记录（已修复）**：wave-1 calscore 15:51 UTC crash（exit=1）——`hybrid_blob` 找不到 pivot hybrid 缓存：文件名约定不匹配（pivot 按 distractor 数命名 `..._n20_...`，v2 代码误用总候选数 21 拼 `..._n21_...`）。N=100 校準打分本身已完成并缓存（无 GPU 时间浪费）。修复 `7a0f549`（`HYBRID_N_DISTRACT = HYBRID_N_CAND - 1` + 3 处路径 + 2 个回归测试，288 tests green），15:53 UTC 重启链，calscore ~1 min 通过（缓存命中 + hybrid CAR pass）。
- **推送状态**：先前落後已解决——10:58:31 CST push 成功（git reflog origin/main「update by push」+ fetch 複验 origin/main == `af5fe8f`，含 `6e785a3` wave-2 结果 + 最終報告 + builder script）；⚠️ **本 tick（11:05 CST）11:05 更新 commit 的 push 被 cron 审批策略拦截（照實記錄，未繞路重試）**——本地 main 將 ahead 1，**待使用者 `git push origin main`**。Server git 发散 reconcile 仍待办（见待办节；现在链已跑完，可以安全做——待使用者确认）。

---

## 计划 + 状态（checkbox 详见 `V2_FULL_EXPERIMENT_PROGRAM.md` / `V2_PRECISION_PLAN.md`）

- [x] **WS1 核心实验**（校準闸 vs heuristic 闸，precision/false-accept）— **wave-1 + wave-2 全部完成**：wave-1（16:54 UTC 12-22，N∈{0,100}）+ wave-2（22:47 UTC 12-22 / 06:47 CST 12-23，N=500/1000，全 stage exit=0，12/12 缓存）；主判據 **GO（全 N∈{0,100,500,1000}，gate-level）**——含 N=1000 诚实细节（precision 存活、1% 操作點 recall 收益歸零——见结果节）；harness 完成、288 tests green
- [ ] **WS2 多 SOTA 同基准**（Tier 1/2/3 可比性）— harness 已经 wave-1 验证；dispatch 暂缓（GPU 现已空闲；multi-SOTA 范围待使用者晨间审阅最終報告后定）
- [~] **WS3 Bilingual**（EN rare5k + zh AISHELL-1）— **S3.1/S3.2 数据 prep 完成 + backstop 独立复验**（全量实测见 `docs/WS3_BILINGUAL_DATA_PREP.md`）；S3.3 实验待 harness（+ zh TTS voice gap）
- [x] **WS4 Scaling laws**（9.75h → 116h → 960h=1k hr 最终最大点）— **三点全部完成（18:52 UTC / 02:52 CST；3 scales × 3 seeds 全实跑；flat-at-ceiling + mild operating-point gain（其后 plateau）+ 操作点稳定性随规模提升 + RC1 scale-invariant 960h 确认——见结果节）**；S4.5 stretch（N/model-size scaling）未做；per-scale B-WER deferred to WS1 e2e integration（by design）
- [x] **WS5 完整评测 suite**（WER/B-WER/U-WER/anti-context/recall/F1/KER + precision false-accept/FPR@95%TPR/ECE）— **S5.1/S5.2 完成（2026-12-23）**：unified protocol 26 rows 重放 cross-validation ✓ + conditions ledger + metrics audit（11/16 implemented，5 pending 如实标 scope）+ RTF GPU1 實測（decode ≈0.017；gated pipeline 0.234@N=100 / 2.44@N=1000——scoring 是延迟主項）；S5.3 stretch 照實 pending
- [x] **Phase 4 ablations**（P4.1-P4.4）— **全部完成（2026-12-23，GPU1 實跑 + cached 分析）**：N=1000 重校準 recall 恢复（rank1pct 0.269 / strict5pct 0.309，CI 不含 0，anti-FA 0.000）；注入政策 sweep 找到 ≤0.2 regression 政策（α=2 / topK / rank1pct+topK@N=1000）；P4.2 disc-head carrying signal；P4.3 isotonic 胜 Platt——見結果節 + `V2_PRECISION_PLAN.md` Phase 4
- [x] **WS6 Tables + figures + report**（matplotlib base64 HTML）— **最終版已建成（07:00 CST）：`docs/REPORT_V2_FINAL.html`**（wave-1+wave-2 全 N×6 臂 tables + gate-level 全 N + bootstrap + WS4 三点 + 4 figures base64 内嵌 + N=1000 操作點诚实細節 + caveats + done/pending；由 `scripts/ws6_build_final_report.py` 從產物直接解析生成，結構+數字+圖片驗證通過）；interim 版保留在 `docs/REPORT_v2_INTERIM.html`（歷史記錄）

---

## 结果（随实验完成更新——所有数字来自实际 run）

### WS1 核心：校準闸 vs heuristic 闸（precision/false-accept）
> **wave-1 完成（2026-12-22 16:54 UTC，N∈{0,100}×3 seeds，全部實跑）；wave-2 完成（2026-12-22 22:47 UTC / 12-23 06:47 CST，N=500/1000×3 seeds，早於 ETA ~08:30-10:30）**。詳表見 `V2_FULL_EXPERIMENT_PROGRAM.md` WS1 節 + `docs/REPORT_V2_FINAL.html`。
>
> **Gate-level（校準 split，deploy FPR=1%）**：jepa_utt N=0/100：AUC **0.9761/0.9891** vs car_utt 0.5973/0.5819；FPR@95%TPR **0.1125/0.0550** vs 0.9225/0.8250（−87.8%/−93.3%，判據 ≥30% ✓✓）；recall@1%FPR **0.815/0.9075** vs 0.020/0.0275；ECE(iso) **0.0385/0.0256** < 0.05 ✓（car 0.0568/0.0763 ✗ 未校準）。jepa_word AUC 0.7612 vs car_word 0.6004（word 级 raw-1%FPR 不可行——分數飽和，部署信号为 utt 闸）。
>
> **E2E（α=4.0，3 seeds）**：jepa_utt_gate recall **0.307±0.002 / 0.304±0.002** = always_boost ceiling（0.338/0.320）的 90-95%，car_utt 仅 0.125/0.120（≈no_gate 0.117）；paired bootstrap Δrecall(jepa−car) +0.182/+0.184，CI 不含 0 ✓。B-WER：N=0 jepa 0.730±0.002（vs car 0.897，Δ 顯著）；N=100 0.812±0.110（Δ CI 含 0，變異大——照實報）。**overall WER 退化 +0.212/+0.243 vs no_gate（>0.2 判據 borderline FAIL @α=4.0，照實報；α/更嚴 FPR ablation 列後續）**；anti-background WER 不变 0.026 ✓。轉寫級 anti_FA 全臂 ≈0（floor effect，與 s3 一致）；candidate 級 anti-fire：car_word 0.260 vs jepa_utt 0.019。
>
> **判據狀態（wave-1 当时）**：主判據（Gate-Precision）N∈{0,100} **GO**；「N=1000 不消失」当时待 wave-2 → **wave-2 已落地，最终判決见下方 wave-2 段**（N=0→100 趨勢显示 JEPA 优势扩大：AUC 0.976→0.989、FPR@95TPR 0.113→0.055；N=500/1000 确认同一方向）。
>
> **核心結論（definitive，3 seeds 全實跑）**：**YES——JEPA 校準 utt 闸 decisively 胜 heuristic CAR 闸**，主判據 N∈{0,100} **GO**（Δrecall bootstrap CI 不含 0；candidate 級 anti-fire **0.019±0.006 ≈ target** vs car_word **0.260**、car_utt inert TPR 0.9%）。诚实 caveats 補充（①②見上 E2E 段）：**③ CAR 骨架檢索瓶頸是 recall 上限**（N=100 top-K R@5=0.078／R@50=0.503——限制 recall 的是檢索不是闸）；**⑤ Platt 在 utt 闸失败**（ECE 0.10–0.13）→ **isotonic 是正確 calibrator**。① overall WER 退化 +0.21/+0.24 >0.2 borderline FAIL 源於 injection-policy U-WER 成本（always-boost 同样 +0.267/+0.280）＝骨架/注入策略問題非闸校準（ablation 列 Phase 4）。
>
> **Artifacts**（server `~/PreVer-Bias/outputs/experiments/v2_core/`）：`v2_summary__v2.md`（全表+verdict）、`gate_metrics__v2.json/csv`、`v2_results__v2.json`+`v2_results__v2_tidy.csv`（421 行）、`bootstrap_ci__v2.json`、`calibration_v2__v2.json`、`retrieval_diag__v2.json`、`figures/v2_{n_scaling,reliability,retrieval}__v2.png`、per-seed `v2_results_s{20261221,22,23}__v2.json`。全表見 `V2_FULL_EXPERIMENT_PROGRAM.md` WS1 節。**Backstop 复验（01:40 CST）**：`v2_summary__v2.md` + `gate_metrics__v2.csv` 已拉回本地对照——上表全部数字与产物一致 ✓。
>
> **事故（照實）**：wave-1 calscore 曾於 15:51 UTC crash（pivot hybrid 快取名稱慣實 n21 vs n20 不匹配）——修复 `7a0f549` + 回归测试，重启后全链 61 min 完成（全 stage exit=0）。

> **Wave-2 结果（2026-12-22 22:47 UTC / 12-23 06:47 CST，N=500/1000×3 seeds，全實跑；数字来自 server 产物 `v2_summary__v2.md`/`gate_metrics__v2.json`/`bootstrap_ci__v2.json`/`retrieval_diag__v2.json`，已拉回本地 `outputs/experiments/` 对照）**：
>
> **Gate-level（新点）**：jepa_utt AUC **0.9813（N=500）/ 0.9819（N=1000）** vs car_utt 0.5714/0.5776；FPR@95%TPR **0.100/0.1067** vs 0.875/0.800（降低 −88.6%/−86.7%，判據 ≥30% ✓✓）；ECE(iso) **0.0427/0.0443** <0.05 ✓（car 0.0658/0.0642 ✗ 未校準）；recall@FPR1% 0.86/**0.0** vs 0.005/0.0；recall@FPR5% **0.92/0.94** vs 0.035/0.0467。
> **E2E（α=4.0，3 seeds）**：jepa_utt_gate recall **0.285±0.009（N=500）= always_boost ceiling 0.321 的 89%**（car_utt 仅 0.128）；B-WER 0.749±0.008 vs car 0.880（Δ−0.131 CI [−0.172,−0.092] 显著 ✓）。overall WER +0.227 vs no_gate（borderline FAIL 同 wave-1——injection-policy 成本；always-boost 同样 +0.268）。anti-background WER 不变 0.028 ✓。candidate 級 anti-fire：car_word 0.385 vs jepa_utt 0.017。
> **Δrecall bootstrap（jepa−car，N=500）**：+0.1573 CI [+0.1147,+0.2013] 不含 0 ✓。
> **「N=1000 不消失」最终判決（诚实，照實報）**：**precision 維度 GO**——anti-FA 轉寫級 **0.0000**、candidate 級 **0.000**、判别力 AUC **0.9819** 保持、ECE(iso) 0.0443<0.05（harness verdict 原文：「survives」）；**但 recall 維度在固定 1% FPR 操作點收益歸零**——校準 split（150 pos/150 neg，小樣本）上 1% target-FPR 阈值饱和到 raw-score 上限（threshold_raw=2.0 → 校準 TPR@1%FPR=**0.0**）→ e2e 闸完全未觸發（gate_tpr_true=0.000，jepa_utt 全指标 = no_gate：recall 0.140/b_wer 0.873/u_wer 0.230）；**放寬到 5% FPR 操作點 TPR 即恢復 0.94**（threshold_raw=0.999999）→ 结论：**大 N 下操作點/阈值推導問題（含小校準樣本粒度效應），非判别力损失**；大 N 操作點重校準列 Phase 4。car_utt N=1000 同額未觸發（gate_tpr_true 0.000，AUC 0.5776 ≈ 判别失效）。
> **CAR retrieval 瓶頸（全 N）**：R@5 = 1.0（N=0）→ 0.0775（N=100）→ 0.024（N=500）→ **0.0（N=1000）**；R@50 = 1.0 → 0.5025 → 0.1613 → 0.1067——骨架检索是 recall 的第一性瓶頸（N=1000 即使闸完美觸發，top-50 也只能召回 10.7% 真詞）。
> **主判據最終狀態（plan §4）**：FPR@95%TPR −30% 或 AUC +0.05 ✓✓（全 N，−86.7~−93.3% / +0.38~+0.41）；ECE<0.05 ✓（jepa 全 N 0.026-0.044；car 全 N ✗）；recall 保持 ✓（N=0/100/500，CI 不含 0）；N=1000 不消失——**precision 維度 ✓（anti-FA 0.0000）+ recall 維度 1% 操作點為零收益（阈值饱和，5% 操作點恢復）** → **主判據 GO（gate-level 全 N；e2e recall 维度带 N=1000 操作點保留意见，诚实呈现）**。

### Phase 4 Ablations + WS5 完整 suite（2026-12-23，全部 GPU1 實跑/cached 分析，數字来自 `outputs/experiments/v2_phase4_ablations/` + `v2_ws5_suite/`）

> **Ablation A — N=1000 操作點重校準（P4.1 補強，GPU 實跑 3 seeds × 2 操作點）**：飽和診斷確認——strict 規則在 N=1000 校準 split（150 pos/150 neg）不可行：2 個 negatives 钉在 ceiling=1.0（tie mass 1.33% > 1% target）→ 阈值饱和 → e2e 闸 inert（recall 0.140 = no_gate）。**Rank 規則恢復**（k=⌈0.01×150⌉=2 → thr=1.0）：校準 TPR 0.827 @ achieved FPR 1.33%（+0.33pp overshoot 照實報）；**e2e recall 0.253/0.273/0.280（mean 0.269，paired Δ CI [+0.073,+0.189] 不含 0）**。**Strict-5%**（thr=0.99999905，校準 TPR 0.94 @ FPR 4.67%）：**e2e recall 0.287/0.313/0.327（mean 0.309，Δ CI [+0.107,+0.236]）**。**anti-FA 轉寫級全 seeds 0.000**（precision 控制保持）；candidate 級 anti-fire strict5pct 0.02-0.03。**代價照實報**：full-list 注入下 overall-WER regression rank1pct +0.198（borderline，CI [+0.071,+0.352]）、strict5pct +0.297（FAIL）——注入策略成本，見 Ablation B。
>
> **Ablation B — 注入政策 / overall-WER sweep（P4.4，GPU 實跑）**：α sweep @N=100×3 seeds：α=1 recall 0.1425（≈no_gate）/regression +0.001~+0.007；**α=2 recall 0.195-0.200 / regression +0.021~+0.029 ✓ ≤0.2**；α=4（既有）recall 0.303-0.308 / +0.235~+0.256 ✗；α=8「recall」0.525-0.543 但 WER>2.2（轉寫 destroyed——幻覺插入 inflated，標記不可用）。**Top-K 注入**（gate fired → disc top-K only）@N=100：K=10 regression **+0.044~+0.075 ✓**（recall 0.205-0.223）、K=30 **+0.053~+0.087 ✓**（recall 0.215-0.238）。**組合政策 @N=1000（rank1pct gate + topK，GPU 實跑 3 seeds）**：K=10 **regression +0.040~+0.051 ✓ 且 recall 0.213-0.233**（vs inert 0.140）；K=30 同量級。**結論（诚实）**：**存在** keeping recall gain 且 overall-WER regression ≤0.2 的政策（α=2 / topK-10 / topK-30 / rank1pct+topK@N=1000），代價是 recall 上限受注入覆盖限制（真詞 disc top-10 覆蓋仅 ~49-58% @N=100；topK gate_tpr_true 0.40-0.56 vs full-list 0.77-0.96）——full-list α=4 的高 recall（0.30）与 ≤0.2 判據**不可兼得**。
>
> **P4.2 組件消融（cached，無新 scoring）**：disc head utt-max carrying precision signal（校準 AUC 0.981-0.989 / e2e pos-vs-anti 0.981-0.992）；CAR 近 chance（0.571-0.607）；Mode-A 残差弱且 cached 符號反轉（0.24-0.32 → 取負 0.68-0.76）。Coverage gap 照實記：per-N 校準 blob 無 ra；N=0 e2e anti 行空 → None。
>
> **P4.3 isotonic vs Platt（引用既有 gate_metrics，無新跑）**：Platt 在 utt 闸系统性失敗（ECE 0.074-0.130 全 N ✗）vs isotonic 0.026-0.044 全 N ✓ → isotonic 是正確 calibrator。
>
> **P4.4 FPR-target sensitivity（cached 分析 @N=100）**：target 0.25%→10% → e2e pos-fire 0.881→0.974、anti-fire 0.014→0.128——分數飽和使 target-FPR 操縱槓桿弱。
>
> **WS5 S5.1 unified protocol**：cbias_harness per-item bias 模式扩展（向后兼容 +3 tests）；26 rows（6 臂 × 4 N + 2 recal 变体）重放全部真实 cached decodes，**与 v2_core 原始數字一致**（cross-validation ✓：0.3042/0.14/0.2689/0.3089）；conditions ledger 机器对齐——cbias_unified 3 violations 如实记录（beam 未跑、N∈{2000,5000} 超词表池上限、vocab 仅 EN 块）。
>
> **WS5 S5.2 metrics + RTF（GPU1 實測）**：audit：16 listed 中 11 implemented，5 pending 如实标 scope 原因（cer/phrase_wer/mer 屬 zh/dyn-vocab/code-switch track）。**RTF**：decode ≈0.0164-0.0173（三臂同量级，injection 几乎不增加 decode 時間）；**gated pipeline 0.234@N=100 / 2.44@N=1000**——scoring 是延迟主項（1.02s/item@N=100 → 10.2s/item@N=1000，O(N) sliding-window 瓶頸；大 N 部署需 scoring 缓存/批量化，照實報）。KER 诚实备注：每 item 1 occurrence → KER ≡ recall（数据集性质，非 bug）。

### WS4 Scaling：9.75h → 116h → 960h（1k hr 最终最大点）
> **三点全部完成（3 seeds {20261221,22,23}，全實跑，同一 gate 协议：disc-head 4000 steps、lam_m 0.5、只变 encoder）。960h：预训练 done 18:16 UTC（28000 steps / 258.3 min，无坍缩）→ chain 自动接 gate ladder（18:16:38→18:52:07，3 seeds 全 exit=0）+ analysis（18:52:09，9 runs → 最终 CSV+PNG）。chain log `logs/ws4_chain_960h.log` 以 "done" 结束。**
>
> **核心问题答案（final，3/3 点）**：校準闸 precision/false-accept 效能随 encoder 预训练规模是 **「flat-at-ceiling + mild operating-point gain（其后 plateau）+ 操作点稳定性随规模提升 + RC1 scale-invariant（960h 确认）」**——不是上升判别曲线，也不是 scale 有害。
>
> | 指标（3 seeds mean±std）| 9.75h | 116h | 960h | Δ(960−116) | 参考 |
> |---|---|---|---|---|---|
> | disc AUC present-vs-absent（主）| 0.9921±0.0016 | 0.9965±0.0008 | 0.9961±0.0003 | −0.0004 | random-init 0.9914 |
> | disc AUC present-vs-rest | 0.7441±0.0036 | 0.7448±0.0013 | 0.7474±0.0015 | +0.0026 | random-init 0.744；CAR 0.5994 |
> | disc AUC present-vs-nearmiss（RC1）| 0.4962±0.0059 | 0.4931±0.0030 | 0.4986±0.0029 | +0.0055 | chance 0.5；random-init 0.4967 |
> | FPR@95%TPR（p-v-a，raw logit）| 0.0155 | 0.0139 | 0.0167 | +0.0028 | — |
> | ECE isotonic（P(present)，p-v-a）| 0.0206 | 0.0151 | 0.0215 | +0.0064 | 判據 <0.05 ✓ 三点 |
> | ECE platt（p-v-a）| 0.0225 | 0.0186 | 0.0214 | +0.0028 | ✓ 三点 |
> | **校準闸 TPR @ 1% target-FPR** | 0.8384±0.041 | 0.8807±0.027 | 0.8729±0.003 | −0.0078 | achieved FPR 0.000/0.001/0.000 |
> | Mode B s AUC（v1.5 曲线，context）| 0.527 | 0.515 | —（v1.5 无 960h 点）| — | RC1 边界；见下方 source note |
>
> **解读（诚实，三点齐全）**：① presence-vs-absent 判别在 9.75h **already at ceiling**（0.9921 ≈ random-init 0.9914）——无 headroom 给 scale 提升；116h +0.004 real-but-tiny（ceiling effect）；**960h flat（0.9961 ≈ 116h 0.9965，Δ−0.0004 在 seed 噪声内）——ceiling 由第三点确认**。② present-vs-rest：0.7441→0.7448→0.7474（mild drift，≈ random-init 0.744，被 near-miss floor 主导）。③ **RC1 边界 scale-invariant——最终最大规模点确认**：near-miss 判别三点皆 chance（0.4962→0.4931→0.4986；9.75→949.7h 共 97× 数据救不了声学近错词消歧；consistent with Mode B 五重证据）。④ 校准三点皆保持校准（ECE(iso) 0.0206/0.0151/0.0215，皆 <0.05），但**无单调趋势**——此前「随规模改善」的说法在第三点不成立，照实更正。⑤ scaling 的可见信号在 **gate 操作点**：TPR@1%FPR 0.8384→0.8807→0.8729——9.75h→116h 的 mild gain（+0.042）在 960h 保持（vs 9h +0.035），**116h≈960h（plateau；Δ−0.0078 在 116h seed 变异 ±0.027 内）**；新观察：960h seed 变异显著更紧（±0.003 vs ±0.041/±0.027）——更大规模预训练让闸操作点更稳定。⑥ 对比 Mode B：scale 救不了不可行机制（v1.5 s AUC 0.527→0.515；ws4 gate-set Mode-B 式 s AUC(p-v-r) 0.526→0.518→0.511，不升反微降）；Mode A/校準闸 already feasible at small scale → honest scaling result =「flat at ceiling + mild operating-point gain（其后 plateau）」，非「scale rescues」非「scale hurts」。**此前问题「960h 延续还是 plateau」的答案：plateau**（116h≈960h）。
>
> **Mode B 行 source note（诚实更正）**：表中 0.527/0.515 来自 **v1.5 Mode-B 学习曲线**（scaling_curves.png footer 参考值），非 ws4 CSV；v1.5 曲线无 960h 点。三点可比的 Mode-B 式 s AUC 见 ws4 CSV `auc_s_pvr_mean`：0.526→0.518→0.511（≈ chance，RC1 边界不随规模改善）。
>
> **Artifacts**（server `~/PreVer-Bias`，outputs/ gitignored by convention）：`outputs/experiments/ws4_scaling/ws4_gate_scaling_runs.csv`（**9 runs** 全指标）+ `ws4_gate_scaling_summary.csv`（**3 行** per-scale mean±std）+ `scaling_curves.png`（4-panel：AUC p-v-a/p-v-r、near-miss RC1、ECE、target-FPR gate；random-init+CAR+Mode-B 参考线；**三点 final 版**，18:52 UTC）+ `logs/ws4_chain_960h.log`（鏈 log 含最終 summary）。Server 一句話重算：`cd ~/PreVer-Bias && .venv-gpu/bin/python experiments/ws4_scaling_analysis.py`。**Backstop 复验（03:00 CST）**：CSV 拉回本地、per-scale 重算 mean/std（ddof=0 惯例）对照 summary + chain 输出一致 ✓（960h raw：pva [0.9960, 0.9958, 0.9966]、gate TPR@1% [0.8696, 0.8763, 0.8729]、pvn [0.5022, 0.4952, 0.4983]）；新 scaling_curves.png 目检确认 4 panel × 3 点渲染完整。
>
> **B-WER**：deferred to WS1 core E2E integration（by design）；compatibility verified（`run_v2_core.py --stage verify` accepts ws4 gate checkpoints）。per-scale B-WER = swap `--checkpoint-dir` per scale when e2e stage stable。

### WS2 多 SOTA 同基准
> 待结果。harness 已经 wave-1 端到端验证；dispatch 暂缓理由：GPU 被 wave-2 + 960h 预训练饱和（避免争用拖慢 critical path），且 multi-SOTA 范围（Tier 1 重跑哪些）待使用者晨间审阅 wave-1 结果后定。统一 harness 下校準闸 vs Tier 1/2 baselines；Tier 3 文献表单独列 + caveats。

### WS3 Bilingual
> **S3.2 中文數據 prep 完成（2026-12-22 夜，全量實測）**：AISHELL-1 官方 OpenSLR-33 全量下载（HF 镜像不完整 100/400 spk → 已绕开 + manifest WARNING）；verify 141,925 wav（100% 16 kHz mono、speakers/轉寫計數逐 split 精確吻合論文）；convert 141,600 rows/178.97 h unified arrow（`data/hf/aishell1/`，回读验证）；背景池 aishell_{train,dev,test}.npz；中文熱詞表 1500 詞（jieba NE + n-gram、TRAIN-only、blocks 900/300/300 disjoint 斷言、distractors 1000 0-overlap）+ SeACo-AISHELL1-NE 對齊資產（計數復驗全 match）。詳見 `docs/WS3_BILINGUAL_DATA_PREP.md`。实验（S3.3）待 harness；gap = 中文插入音頻需 zh TTS voice。双语方向一致性待验证。
>
> **Backstop 独立复验（2026-12-23 01:40 CST，全部对照 server 实际产物核验）**：arrow 42 文件回读 141,600 rows ✓（=conversion_stats）/ 178.97h ✓ / 325 无转写跳过 ✓（train 320 + dev 5，与 verify report 一致）/ 热词 JSON 1500 词 + blocks 900/300/300 + distractors 1000 ✓ / SeACo 计数 1334/600/371 + 808/400/226 全 match ✓ / segments 3200/1500/1200 ✓ / 背景池 aishell_{train,dev,test}.npz 存在（534/252/180 MB）✓ / EN 池 train/dev/test.npz 未动 ✓。

---

## 诚实状态

**已完成**：
- Proposal v2.1（方向重新锚定 + 完整实验计划整合 + §6.7 scaling law 重构）
- 完整实验计划（`V2_FULL_EXPERIMENT_PROGRAM.md` WS1–WS6 + `V2_PRECISION_PLAN.md` Phase 0–6）
- docs 清理（9 个旧方向 plan 归檔 `docs/archive/`，git history 保留 + README 索引）
- WS1 Phase 0 资产验证（词表隔离 0 overlap、缓存验证）
- WS1 v2 harness（`run_v2_core.py`：verify/calscore/score/b0/calibrate/gate-eval/smoke/e2e/analyze 全 stage 链 + core-verdict + paired bootstrap + 图；288 unit tests green）
- **WS1 wave-1（N∈{0,100}×3 seeds）全链完成（16:54 UTC）——主判據 GO（结果见上节；15:51 UTC crash → 修复 `7a0f549` + 回归测试照實记录；backstop 对照产物复验 ✓）**
- **WS1 wave-2（N=500/1000×3 seeds）全链完成（22:47 UTC / 06:47 CST，早於 ETA；全 stage exit=0，12/12 缓存；calscore→score→b0→e2e→gate-eval→analyze 無一 crash）——「N=1000 不消失」判據落地（precision GO + recall 1% 操作點保留意见，见结果节）**
- WS4 基建（gate ladder runner + scaling-curve analysis + chain script，tests 206 green）+ **9.75h/116h gate ladder 完成（backstop 对照 CSV 复验 ✓）** + **960h 预训练 + chain 完成（18:52 UTC；三点全部落地；backstop 独立复验 ✓——见 WS4 Scaling 节）**
- **WS3 S3.2 中文数据 prep 完成 + backstop 独立复验通过**（2026-12-22 夜：下载/嵌套解压/验证/转换/背景池/热词表/SeACo 对齐，详见 WS3 Bilingual 节）
- **WS6 interim report**（`docs/REPORT_v2_INTERIM.html`：wave-1 + WS4 **三点** tables + 4 figures base64 内嵌；PENDING 节标注 ETA；02:55 CST 已含 960h——保留作歷史記錄）
- **WS6 FINAL report 已建成（07:00 CST；11:05 複验在盤）**：**`docs/REPORT_V2_FINAL.html`**（676 KB / 691,768 bytes；全 N×6 臂 E2E + gate-level 全 N + bootstrap + retrieval + WS4 三点 + 4 figures base64 + N=1000 操作點細節 + caveats + done/pending；`scripts/ws6_build_final_report.py` 從產物直接解析生成，結構+數字+圖片完整性驗證通過）

**进行中**：**無**——Phase 4 + WS5 所有鏈已完成（2026-12-23 13:2x CST：phase4 chain + ws5 protocol/conditions/audit/rtf 全部干净结束），GPU1 空闲（無殘留進程）。WS2/WS3-S3.3 = later rounds（待使用者晨间审阅最終報告后定范围/排序）。

**待办**：WS2 多 SOTA（harness 已验证——dispatch 暂缓：待使用者晨间审阅最終報告后定 Tier 1 范围）、WS3 S3.3 双语实验（待 harness 集成 + zh TTS voice gap）、WS4 S4.5 stretch（N/model-size scaling）、WS5 S5.3 stretch（Earnings-22/SlideSpeech——数据资产未构建，照實 pending）、最終報告 HTML 重建纳入 Phase-4/WS5 节（builder 已有基础结构，需加新产物解析）、server git 发散 reconcile（功能等价无损失；仍建议使用者确认后再动）。**推送**：Phase-4/WS5 全部 commit 已從本地 push（origin/main = 最新）；server 已 pull 同步。

---

## 醒来后怎么读
1. **最終報告**（`docs/REPORT_V2_FINAL.html`）= 晨间主交付物——wake up 先開這個（瀏覽器直接打開，tables + figures 全在）。**头条（11:05 CST 複验）：wave-2 全鏈完成（06:47 CST，早於 ETA）+ 960h 完成 + 最終報告已建且複验 + 先前 push 已同步（10:58 CST）——所有工作收斂；唯一待辦＝本 tick commit 待使用者 push**。三行摘要見本文件頂部 ★ 节。
2. **这个文件**（`docs/PROGRESS_REPORT.md`）= 進展 + 結果 + 誠實狀態的完整記錄（wave-1/wave-2/WS4 全部数字 + 事故记录 + 待办）。
3. 所有实验照实做、照 plan 做；negative/plateau/borderline 结果诚实呈现（不造假）——特别是 N=1000 操作點细节（§WS1 wave-2 段）与 overall-WER borderline FAIL。
4. 后续（later rounds）：WS2 多 SOTA、WS3 S3.3、WS5、Phase 4 ablation（含大 N 操作點重校準）——待晨间审阅后定；server git reconcile 现在可以安全做（所有链已跑完）。