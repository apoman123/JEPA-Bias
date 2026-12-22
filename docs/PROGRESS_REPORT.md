# PreVer-Bias v2.0 — 進展報告（living report）

> **用途**：使用者就寢期間的自動進展報告。醒來讀這個就知道所有實驗進展 + 結果 + 诚实状态。
> **Last updated**: 2026-12-23 01:55 CST（overnight backstop tick：wave-1 结果独立复验并确认落地；WS3 S3.2 独立复验通过；960h 预训练 87.9%；wave-2/960h chain server 自动化中；interim HTML report `docs/REPORT_v2_INTERIM.html` 已生成）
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

## 当前状态（2026-12-23 01:55 CST 更新）

### 跑中的工作（server 進程，GPU1）
| 工作流 | 状态 |
|--------|------|
| **WS1 核心 wave-1**（校準闸 vs heuristic 闸，N∈{0,100}×3 seeds）| **完成 16:54 UTC**（calscore→score→b0→calibrate→gate-eval→smoke→e2e×3→analyze 全 exit=0；结果已填入下方 WS1 结果节 + `V2_FULL_EXPERIMENT_PROGRAM.md`；产物 `outputs/experiments/v2_core/`；**backstop 已对照实际产物独立复验全部数字 ✓**）|
| **WS1 wave-2a**（N=500/1000 校準打分）| 跑中（15:56 UTC 重启；N=500 400×500 打分中，100% CPU；快取依 (N) 塊落地）|
| **WS1 wave-2 score batch**（3 per-seed workers，N=500/1000 e2e 打分）| 跑中（16:24 UTC 由先前 automation 先行启动；N=500 pos 250×500 打分中；快取依 (seed,N,set) 塊落地，首塊預期 ~17:30-18:30 UTC）|
| **WS1 wave-2 watcher**（race-safe，`v2_wave2_cont.sh`，server PID 858401）| step 2（等 WAVE2A DONE）→ step 3 等 score batch 結束 → step 4 idempotent top-up → step 5 验证 12 个大 N 快取 → wave-2 主链（b0→e2e×3→gate-eval→analyze 全 N 合并）。**wave-2 全部数字 ETA ~04:30-12:00 CST**（两个 subagent 估计分歧：原始 WS1 ~04:30-05:30 / continuation ~09:00-12:00；GPU 共享 + 960h 预训练 contention 是主变量；watcher 自动化就位）|
| **WS4 scaling**（960h 预训练）| 跑中（PID 808843，step 24599/28000 = 87.9% @01:25，~1.0 s/step 受共享减速；ETA ~02:20-02:40 CST；勿动）+ WS4 chain（PID 810172，勿动）自动接 960h gate ladder + analysis → **960h 数字 ~03:00-03:30 CST** |

> **WS3 S3.2 已完成 + backstop 独立复验通过（01:40 CST）**：原始 WS3 subagent 退出前（00:17）已跑完全链路（下载 → 嵌套解压 `432cec7` → verify → convert → segments → 热词 → SeACo 对齐；完成 commit `deee6ab`）。Backstop 将全部声称数字对照 server 实际产物逐一核验（arrow 回读 / 热词 / SeACo / segments / 背景池 / EN 池——见 WS3 结果节）。
> **协调说明（照实）**：三个原始 subagent（WS1/WS3/WS4）为跨会话启动——本会话 delegate list 不显示它们；transcript mtime 证实 WS3/WS4/WS1 分别于 00:17/00:55/01:06 干净完成（各自向父会话交付了 final report）。本 tick 的 WS1 orchestration continuation（wave-1 收尾 + wave-2 自动化）由本会话 dispatch 完成（deleg_b5a158c5，01:24 done）。

### Server（551a-t，apoman@192.168.39.171，GPU1）
- **GPU0 他人使用（basalt serve）——勿动**。GPU1：960h 预训练 + wave-2a + score workers 共存（监控 utilization）。
- **事故记录（已修复）**：wave-1 calscore 15:51 UTC crash（exit=1）——`hybrid_blob` 找不到 pivot hybrid 缓存：文件名约定不匹配（pivot 按 distractor 数命名 `..._n20_...`，v2 代码误用总候选数 21 拼 `..._n21_...`）。N=100 校準打分本身已完成并缓存（无 GPU 时间浪费）。修复 `7a0f549`（`HYBRID_N_DISTRACT = HYBRID_N_CAND - 1` + 3 处路径 + 2 个回归测试，288 tests green），15:53 UTC 重启链，calscore ~1 min 通过（缓存命中 + hybrid CAR pass）。
- **待推送**：origin/main 在 `bb6c9d7`（已有推送发生）；本地 `89f40a2` + 本 tick docs/report commits 待推——cron 会话 `git push` 被审批策略拦截（01:50 再确认），等使用者/父会话执行。Server git 发散 reconcile 仍待办（见待办节；watcher + chain 跑中暂不动 server git）。

---

## 计划 + 状态（checkbox 详见 `V2_FULL_EXPERIMENT_PROGRAM.md` / `V2_PRECISION_PLAN.md`）

- [~] **WS1 核心实验**（校準闸 vs heuristic 闸，precision/false-accept）— **wave-1 完成（16:54 UTC；主判據 GO——见结果节）**；wave-2（N=500/1000）跑中（wave-2a + score workers + watcher 自动化；ETA ~04:30-12:00 CST）；harness 完成、288 tests green
- [ ] **WS2 多 SOTA 同基准**（Tier 1/2/3 可比性）— harness 已经 wave-1 验证；dispatch 暂缓（GPU 被 wave-2 + 960h 饱和；multi-SOTA 范围待使用者晨间审阅 wave-1 结果后定）
- [~] **WS3 Bilingual**（EN rare5k + zh AISHELL-1）— **S3.1/S3.2 数据 prep 完成 + backstop 独立复验**（全量实测见 `docs/WS3_BILINGUAL_DATA_PREP.md`）；S3.3 实验待 harness（+ zh TTS voice gap）
- [~] **WS4 Scaling laws**（9.75h → 116h → 960h=1k hr 最终最大点）— **9.75h/116h 完成（3 seeds，flat-at-ceiling + mild operating-point gain，RC1 scale-invariant）**；960h 预训练 87.9%（ETA ~02:20-02:40 CST）+ chain 自动接后续（960h 数字 ~03:00-03:30 CST 落地）
- [ ] **WS5 完整评测 suite**（WER/B-WER/U-WER/anti-context/recall/F1/KER + precision false-accept/FPR@95%TPR/ECE）
- [ ] **WS6 Tables + figures + report**（matplotlib base64 HTML）— **interim 版已生成：`docs/REPORT_v2_INTERIM.html`**（wave-1 + WS4 两点 tables+figures；wave-2/960h 标注 PENDING）；最终版待结果齐全重新生成

---

## 结果（随实验完成更新——所有数字来自实际 run）

### WS1 核心：校準闸 vs heuristic 闸（precision/false-accept）
> **wave-1 完成（2026-12-22 16:54 UTC，N∈{0,100}×3 seeds，全部實跑）**；wave-2（N=500/1000）跑中。詳表見 `V2_FULL_EXPERIMENT_PROGRAM.md` WS1 節。
>
> **Gate-level（校準 split，deploy FPR=1%）**：jepa_utt N=0/100：AUC **0.9761/0.9891** vs car_utt 0.5973/0.5819；FPR@95%TPR **0.1125/0.0550** vs 0.9225/0.8250（−87.8%/−93.3%，判據 ≥30% ✓✓）；recall@1%FPR **0.815/0.9075** vs 0.020/0.0275；ECE(iso) **0.0385/0.0256** < 0.05 ✓（car 0.0568/0.0763 ✗ 未校準）。jepa_word AUC 0.7612 vs car_word 0.6004（word 级 raw-1%FPR 不可行——分數飽和，部署信号为 utt 闸）。
>
> **E2E（α=4.0，3 seeds）**：jepa_utt_gate recall **0.307±0.002 / 0.304±0.002** = always_boost ceiling（0.338/0.320）的 90-95%，car_utt 仅 0.125/0.120（≈no_gate 0.117）；paired bootstrap Δrecall(jepa−car) +0.182/+0.184，CI 不含 0 ✓。B-WER：N=0 jepa 0.730±0.002（vs car 0.897，Δ 顯著）；N=100 0.812±0.110（Δ CI 含 0，變異大——照實報）。**overall WER 退化 +0.212/+0.243 vs no_gate（>0.2 判據 borderline FAIL @α=4.0，照實報；α/更嚴 FPR ablation 列後續）**；anti-background WER 不变 0.026 ✓。轉寫級 anti_FA 全臂 ≈0（floor effect，與 s3 一致）；candidate 級 anti-fire：car_word 0.260 vs jepa_utt 0.019。
>
> **判據狀態**：主判據（Gate-Precision）N∈{0,100} **GO**；「N=1000 不消失」待 wave-2（wave-2a 校準打分跑中，watcher 自動化接續；N=0→100 趨勢显示 JEPA 优势扩大：AUC 0.976→0.989、FPR@95TPR 0.113→0.055）。
>
> **核心結論（definitive，3 seeds 全實跑）**：**YES——JEPA 校準 utt 闸 decisively 胜 heuristic CAR 闸**，主判據 N∈{0,100} **GO**（Δrecall bootstrap CI 不含 0；candidate 級 anti-fire **0.019±0.006 ≈ target** vs car_word **0.260**、car_utt inert TPR 0.9%）。诚实 caveats 補充（①②見上 E2E 段）：**③ CAR 骨架檢索瓶頸是 recall 上限**（N=100 top-K R@5=0.078／R@50=0.503——限制 recall 的是檢索不是闸）；**⑤ Platt 在 utt 闸失败**（ECE 0.10–0.13）→ **isotonic 是正確 calibrator**。① overall WER 退化 +0.21/+0.24 >0.2 borderline FAIL 源於 injection-policy U-WER 成本（always-boost 同样 +0.267/+0.280）＝骨架/注入策略問題非闸校準（ablation 列 Phase 4）。
>
> **Artifacts**（server `~/PreVer-Bias/outputs/experiments/v2_core/`）：`v2_summary__v2.md`（全表+verdict）、`gate_metrics__v2.json/csv`、`v2_results__v2.json`+`v2_results__v2_tidy.csv`（421 行）、`bootstrap_ci__v2.json`、`calibration_v2__v2.json`、`retrieval_diag__v2.json`、`figures/v2_{n_scaling,reliability,retrieval}__v2.png`、per-seed `v2_results_s{20261221,22,23}__v2.json`。全表見 `V2_FULL_EXPERIMENT_PROGRAM.md` WS1 節。**Backstop 复验（01:40 CST）**：`v2_summary__v2.md` + `gate_metrics__v2.csv` 已拉回本地对照——上表全部数字与产物一致 ✓。
>
> **事故（照實）**：wave-1 calscore 曾於 15:51 UTC crash（pivot hybrid 快取名稱慣實 n21 vs n20 不匹配）——修复 `7a0f549` + 回归测试，重启后全链 61 min 完成（全 stage exit=0）。

### WS4 Scaling：9.75h → 116h → 960h（1k hr 最终最大点）
> **9.75h/116h 两点完成（3 seeds {20261221,22,23}，全實跑，同一 gate 协议：disc-head 4000 steps、lam_m 0.5、只变 encoder）；960h 预训练 87.9%（step 24599/28000 @01:25，ETA ~02:20-02:40 CST）+ chain 自动接后续（960h gate ladder 3 seeds + analysis，数字 ~03:00-03:30 CST 落地）。**
>
> **核心问题答案（provisional，2/3 点；960h pending）**：校準闸 precision/false-accept 效能随 encoder 预训练规模是 **「flat-at-ceiling + mild operating-point gain」**——不是上升判别曲线，也不是 scale 有害。
>
> | 指标（3 seeds mean±std）| 9.75h | 116h | Δ | 参考 |
> |---|---|---|---|---|
> | disc AUC present-vs-absent（主）| 0.9921±0.0016 | 0.9965±0.0008 | +0.004 | random-init 0.9914 |
> | disc AUC present-vs-rest | 0.7441±0.0036 | 0.7448±0.0013 | +0.001 | random-init 0.744；CAR 0.5994 |
> | disc AUC present-vs-nearmiss（RC1）| 0.4962±0.0059 | 0.4931±0.0030 | −0.003 | chance 0.5；random-init 0.4967 |
> | FPR@95%TPR（p-v-a，raw logit）| 0.0155 | 0.0139 | −0.002 | — |
> | ECE isotonic（P(present)，p-v-a）| 0.0206 | 0.0151 | −0.005 | 判據 <0.05 ✓ both |
> | ECE platt（p-v-a）| 0.0225 | 0.0186 | −0.004 | ✓ both |
> | **校準闸 TPR @ 1% target-FPR** | 0.8384±0.041 | 0.8807±0.027 | **+0.042** | achieved FPR 0.000/0.001 |
> | Mode B s AUC（v1.5 曲线，context）| 0.527 | 0.515 | −0.012 | RC1 边界 |
>
> **解读（诚实）**：① presence-vs-absent 判别在 9.75h **already at ceiling**（0.992 ≈ random-init 0.991）——无 headroom 给 scale 提升；116h +0.004 real-but-tiny（ceiling effect）。② present-vs-rest flat（0.744 = random-init），被 near-miss floor 主导。③ **RC1 边界 scale-invariant**：near-miss 判别 stays at chance（0.496→0.493）——encoder 规模救不了声学近错词消歧（consistent with Mode B 五重证据）。④ 随 10.7× data mild 移动的：校准 ECE（−27% rel.）+ **校準闸 TPR @ fixed 1% false-accept（0.838→0.881）**——same precision guarantee 下 slightly better recall。960h 点测试这是否继续或 plateau。⑤ 对比 Mode B：scale 救不了不可行机制（s-AUC 0.527→0.515）；Mode A/校準闸 already feasible at small scale → honest scaling result = 「flat at ceiling + mild operating-point gain」，非「scale rescues」非「scale hurts」。
>
> **Artifacts**（server `~/PreVer-Bias`，outputs/ gitignored by convention）：`outputs/experiments/ws4_scaling/ws4_gate_scaling_runs.csv`（6 runs 全指标）+ `ws4_gate_scaling_summary.csv`（per-scale mean±std）+ `scaling_curves.png`（4-panel：AUC p-v-a/p-v-r、near-miss RC1、ECE、target-FPR gate；random-init+CAR+Mode-B 参考线；3-point final via chain ~03:00-03:30 CST）。**Backstop 复验（01:40 CST）**：summary CSV 已拉回本地——上表数字与 CSV 一致 ✓。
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
- WS4 基建（gate ladder runner + scaling-curve analysis + chain script，tests 206 green）+ **9.75h/116h gate ladder 完成（结果见 WS4 Scaling 节；backstop 对照 CSV 复验 ✓）** + 960h 预训练跑中（87.9%）
- **WS3 S3.2 中文数据 prep 完成 + backstop 独立复验通过**（2026-12-22 夜：下载/嵌套解压/验证/转换/背景池/热词表/SeACo 对齐，详见 WS3 Bilingual 节）
- **WS6 interim report**（`docs/REPORT_v2_INTERIM.html`：wave-1 + WS4 两点 tables + 4 figures base64 内嵌；PENDING 节标注 ETA）

**进行中**：WS1 wave-2（N=500/1000：wave-2a 校準打分 + 3 per-seed score workers + race-safe watcher 自动化；ETA ~04:30-12:00 CST，估计分歧照實呈现）、WS4 960h 预训练（87.9%，step 24599/28000，ETA ~02:20-02:40 CST）+ chain 自动接后续（960h gate ladder + analysis，数字 ~03:00-03:30 CST）。

**待办**：wave-2（N=500/1000）结果（watcher 自动化接续；ETA ~04:30-12:00 CST）、960h scaling 点（chain 接续；~03:00-03:30 CST）、WS2 多 SOTA（harness 已验证——dispatch 暂缓：GPU 饱和 + 待使用者晨间审阅 wave-1 结果后定范围）、WS5 完整 suite、WS6 最终 report（interim 版已生成；最终版待 wave-2 + 960h 落地后重新生成）、server git 发散 reconcile（server 本地有 duplicate-content commits 3df644c≈f014371／12da606≈b6402bc／7a0f549≈66b5f25——功能等价无损失，server pull 前需 reconcile；watcher + chain 跑中暂不动 server git）。**推送**：origin/main 在 `bb6c9d7`；本地 `89f40a2` + 本 tick commits（docs + interim report）待推——cron `git push` 被审批策略拦截（本 tick 再确认），等使用者/父会话推送。

---

## 醒来后怎么读
1. **这个文件**（`docs/PROGRESS_REPORT.md`）= 进展 + 结果 + 诚实状态。
2. **Interim report（本 tick 已生成）**：`docs/REPORT_v2_INTERIM.html`——wave-1 + WS4（9.75h/116h）tables + 4 张 figures（base64 内嵌，浏览器直接打开）；wave-2/960h/WS2-6 节标注 PENDING + ETA。**最终 report**（WS6 完整版，全 tables+figures）待 wave-2 + 960h 落地后重新生成；路径将更新于此。
3. 所有实验照实做、照 plan 做；negative/plateau 结果诚实呈现（不造假）。
4. 有 blocker（如 wave-2 超时、960h 预训练失败）会诚实记录在「诚实状态」+ 此文件。