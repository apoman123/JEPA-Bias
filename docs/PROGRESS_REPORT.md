# PreVer-Bias v2.0 — 進展報告（living report）

> **用途**：使用者就寢期間的自動進展報告。醒來讀這個就知道所有實驗進展 + 結果 + 诚实状态。
> **Last updated**: 2026-12-23 05:58 CST（overnight backstop tick：全链健康复验 ✓——watcher 858401 活（step 2 等 WAVE2A DONE）、3 个 score workers 活（**N=1000 pos 缓存 ×3 已于 05:19-05:21 CST 落地，早于 ETA**；已转 N=1000 anti 打分，CPU time≈elapsed）、calscore N=1000 活（18:52 UTC 启动、~3.1h elapsed）；GPU1 100%、disk 6.5T free、load 4.2；**wave-2 缓存 7/12 落地**（N=500 ×6 + N=1000 pos ×3）；ETA 精化：score batch 全完（N=1000 anti）~06:30 CST（自 ~08:30 提前）、calscore N=1000 ~07:00-07:30 CST（维持）、**wave-2 全部数字 ~08:30-10:30 CST（自 09:30-11:30 收窄）**；无 stall、无 blocker）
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

## 当前状态（2026-12-23 03:56 CST 更新）

### 跑中的工作（server 進程，GPU1）
| 工作流 | 状态 |
|--------|------|
| **WS1 核心 wave-1**（校準闸 vs heuristic 闸，N∈{0,100}×3 seeds）| **完成 16:54 UTC**（结果已填入下方 WS1 结果节 + `V2_FULL_EXPERIMENT_PROGRAM.md`；产物 `outputs/experiments/v2_core/`；**backstop 已对照实际产物独立复验全部数字 ✓**）|
| **WS4 scaling（960h）** | **完成（18:52:09 UTC / 02:52 CST）**：960h 预训练 done（28000 steps / 258.3 min，无坍缩）→ chain 自动接 gate ladder 3 seeds（18:16:38→18:52:07，全 exit=0）+ analysis（9 runs → 最终 CSV+PNG，18:52:09，chain log 以 "done" 结束）。**三点数字落地 + backstop 独立复验 ✓，见 WS4 结果节** |
| **WS1 wave-2a**（N=500/1000 校準打分）| **N=500 完成**（18:52:56 UTC 缓存 `cal_scores_v2_n500__v2.json` 13.2MB，~3h run）；**N=1000 跑中**（300 items × 1000 cands，18:52:56 UTC / 02:52 CST 启动；PID 848493 活 @05:58 CST，~3.1h elapsed、CPU time≈elapsed；按 N=500 实测校准速率 ~1130 item-cands/min 外推 300k 工作量 → ~07:18 CST，**ETA ~07:00-07:30 CST 维持**）。calscore exit=0 后 v2_wave2a.sh 立即打印 "WAVE2A DONE"（已核对脚本）→ watcher step 2 放行 |
| **WS1 wave-2 score batch**（3 per-seed workers，N=500/1000 e2e 打分）| **7/12 缓存已落地**：N=500 pos+anti ×3（18:27 / 19:37-19:38 UTC）+ **N=1000 pos ×3 落地 21:19-21:21 UTC / 05:19-05:21 CST（早于 ETA ~05:30-06:15）**（150×~1000 cands、~102 min；实测吞吐 ~1470 item-cands/min，与 N=500 anti 的 ~1440/min 一致——线性缩放假设成立）；**N=1000 anti 打分中**（100 items × ~1000 cands，21:19-21:21 UTC 启动，3 workers CPU time≈elapsed、GPU1 100%；按 ~1450 item-cands/min → ~69 min，**ETA ~06:28-06:31 CST**）；**score batch 全完（12 缓存）ETA ~06:30 CST**（较上轮 ~08:30 提前——pos 块快于保守估计）|
| **WS1 wave-2 watcher**（race-safe，`v2_wave2_cont.sh`，server PID 858401，**活 @05:58 CST 确认，step 2 等 WAVE2A DONE**）| step 2（等 WAVE2A DONE，~07:00-07:30 CST 放行；10h 窗口至 ~10:54 CST，充裕）→ step 3 等 score batch 結束（6h 窗口，至 ~14:30 CST，充裕；score batch ~06:30 先齐，放行快）→ step 4 idempotent top-up（12 缓存齐则快速 no-op）→ step 5 验证 12 个大 N 快取（**已落 7/12**）→ wave-2 主链 `v2_wave2.sh`（score no-op→b0→e2e×3→gate-eval→analyze 全 N 0/100/500/1000 合并，e2e 用缓存 gate scores 属 metric 级计算，估 1-2.5h，链尾打印 "WAVE2 DONE"）。**wave-2 全部数字 ETA ~08:30-10:30 CST（自上轮 09:30-11:30 收窄——瓶颈改为 calscore N=1000 ~07:18 + 主链时长不确定性）** |

> **WS3 S3.2 已完成 + backstop 独立复验通过（01:40 CST）**：原始 WS3 subagent 退出前（00:17）已跑完全链路（下载 → 嵌套解压 `432cec7` → verify → convert → segments → 热词 → SeACo 对齐；完成 commit `deee6ab`）。Backstop 将全部声称数字对照 server 实际产物逐一核验（arrow 回读 / 热词 / SeACo / segments / 背景池 / EN 池——见 WS3 结果节）。
> **协调说明（照实）**：三个原始 subagent（WS1/WS3/WS4）为跨会话启动——本会话 delegate list 不显示它们；transcript mtime 证实 WS3/WS4/WS1 分别于 00:17/00:55/01:06 干净完成（各自向父会话交付了 final report）。本 tick 的 WS1 orchestration continuation（wave-1 收尾 + wave-2 自动化）由本会话 dispatch 完成（deleg_b5a158c5，01:24 done）。

### Server（551a-t，apoman@192.168.39.171，GPU1）
- **GPU0 他人使用（basalt serve）——勿动**。GPU1：960h 预训练 + wave-2a + score workers 共存（监控 utilization）。
- **事故记录（已修复）**：wave-1 calscore 15:51 UTC crash（exit=1）——`hybrid_blob` 找不到 pivot hybrid 缓存：文件名约定不匹配（pivot 按 distractor 数命名 `..._n20_...`，v2 代码误用总候选数 21 拼 `..._n21_...`）。N=100 校準打分本身已完成并缓存（无 GPU 时间浪费）。修复 `7a0f549`（`HYBRID_N_DISTRACT = HYBRID_N_CAND - 1` + 3 处路径 + 2 个回归测试，288 tests green），15:53 UTC 重启链，calscore ~1 min 通过（缓存命中 + hybrid CAR pass）。
- **推送状态（04:57 CST 更新）**：✅ **`git push` 本 tick 成功**——origin/main 已从 `bb6c9d7` 前进到 `659fe4c`（此前积压的 5 个 commits `89f40a2`/`7c9ff26`/`ce4c114`/`a535116`/`659fe4c` 全部推上，`origin/main..main` = 0）。此前数轮 cron 会话 push 被审批策略拦截的情况本轮未复现。Server git 发散 reconcile 仍待办（见待办节；watcher + chain 跑中暂不动 server git）。

---

## 计划 + 状态（checkbox 详见 `V2_FULL_EXPERIMENT_PROGRAM.md` / `V2_PRECISION_PLAN.md`）

- [~] **WS1 核心实验**（校準闸 vs heuristic 闸，precision/false-accept）— **wave-1 完成（16:54 UTC；主判據 GO——见结果节）**；wave-2（N=500/1000）跑中（**7/12 缓存落地：N=500 全部 6 个 + N=1000 pos ×3（05:19-05:21 CST，早于 ETA）**；calscore N=500 已缓存、N=1000 跑中（ETA ~07:00-07:30）；score workers N=1000 anti 打分中（ETA ~06:30）；watcher 自动化就位；**全部数字 ETA ~08:30-10:30 CST**）；harness 完成、288 tests green
- [ ] **WS2 多 SOTA 同基准**（Tier 1/2/3 可比性）— harness 已经 wave-1 验证；dispatch 暂缓（GPU 被 wave-2 + 960h 饱和；multi-SOTA 范围待使用者晨间审阅 wave-1 结果后定）
- [~] **WS3 Bilingual**（EN rare5k + zh AISHELL-1）— **S3.1/S3.2 数据 prep 完成 + backstop 独立复验**（全量实测见 `docs/WS3_BILINGUAL_DATA_PREP.md`）；S3.3 实验待 harness（+ zh TTS voice gap）
- [x] **WS4 Scaling laws**（9.75h → 116h → 960h=1k hr 最终最大点）— **三点全部完成（18:52 UTC / 02:52 CST；3 scales × 3 seeds 全实跑；flat-at-ceiling + mild operating-point gain（其后 plateau）+ 操作点稳定性随规模提升 + RC1 scale-invariant 960h 确认——见结果节）**；S4.5 stretch（N/model-size scaling）未做；per-scale B-WER deferred to WS1 e2e integration（by design）
- [ ] **WS5 完整评测 suite**（WER/B-WER/U-WER/anti-context/recall/F1/KER + precision false-accept/FPR@95%TPR/ECE）
- [ ] **WS6 Tables + figures + report**（matplotlib base64 HTML）— **interim 版已重新生成（02:55 CST）：`docs/REPORT_v2_INTERIM.html`**（wave-1 + WS4 **三点** tables+figures；wave-2 标注 PENDING + ETA）；最终版（REPORT_V2_FINAL.html）待 wave-2 落地后生成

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
- WS4 基建（gate ladder runner + scaling-curve analysis + chain script，tests 206 green）+ **9.75h/116h gate ladder 完成（backstop 对照 CSV 复验 ✓）** + **960h 预训练 + chain 完成（18:52 UTC；三点全部落地；backstop 独立复验 ✓——见 WS4 Scaling 节）**
- **WS3 S3.2 中文数据 prep 完成 + backstop 独立复验通过**（2026-12-22 夜：下载/嵌套解压/验证/转换/背景池/热词表/SeACo 对齐，详见 WS3 Bilingual 节）
- **WS6 interim report**（`docs/REPORT_v2_INTERIM.html`：wave-1 + WS4 **三点** tables + 4 figures base64 内嵌；PENDING 节标注 ETA；**02:55 CST 已含 960h 重新生成**）

**进行中**：WS1 wave-2（N=500/1000）——**7/12 缓存落地**：N=500 全部 6 个（pos 18:27 UTC + anti 19:37-19:38 UTC）+ **N=1000 pos ×3（21:19-21:21 UTC / 05:19-05:21 CST，早于 ETA ~05:30-06:15；实测吞吐 ~1470 item-cands/min 与 N=500 一致，线性缩放成立）**；**N=1000 anti 打分中**（21:19-21:21 UTC 启动，100×~1000 cands，ETA ~06:28-06:31 CST）→ **score batch 全完（12 缓存）ETA ~06:30 CST（较上轮 ~08:30 提前）**；calscore N=500 已缓存、**N=1000 打分中**（PID 848493 活 @05:58 CST、~3.1h elapsed，ETA ~07:00-07:30 CST 维持——现为关键路径）；watcher（PID 858401，活 @05:58 CST）自动化就位，两者完成后自动接 wave-2 主链（b0→e2e×3→gate-eval→analyze，链尾 "WAVE2 DONE"）→ **wave-2 全部数字 ETA ~08:30-10:30 CST（自 09:30-11:30 收窄）**。05:58 CST 全链健康复验：GPU1 100%、4 个 python 进程 CPU time≈elapsed、watcher 窗口充裕（step 2 至 ~10:54 CST）、disk 6.5T free、load 4.2——无 stall 征兆。

**待办**：wave-2（N=500/1000）结果（watcher 自动化接续；**ETA ~08:30-10:30 CST**——score batch ~06:30 完成后，calscore N=1000（ETA ~07:00-07:30）为关键路径，随后主链 1-2.5h）、WS2 多 SOTA（harness 已验证——dispatch 暂缓：GPU 饱和 + 待使用者晨间审阅 wave-1 结果后定范围）、WS5 完整 suite、WS6 最终 report（interim 版已含 960h；**最终版 REPORT_V2_FINAL.html 待 wave-2 落地后生成**）、server git 发散 reconcile（server 本地有 duplicate-content commits 3df644c≈f014371／12da606≈b6402bc／7a0f549≈66b5f25——功能等价无损失，server pull 前需 reconcile；wave-2 watcher 跑中暂不动 server git）。**推送**：✅ 04:57 CST 本 tick `git push` 成功（origin/main `bb6c9d7`→`659fe4c`，积压 5 commits 全部推上，本地领先 0）——此前各轮 push 被审批策略拦截的情况未再复现；后续 tick 若再被拦会照实记录。

---

## 醒来后怎么读
1. **这个文件**（`docs/PROGRESS_REPORT.md`）= 进展 + 结果 + 诚实状态。**本 tick 头条（05:58 CST）：全链健康 ✓ + 新进展——wave-2 N=1000 pos 缓存 ×3 落地（05:19-05:21 CST，早于 ETA）；7/12 缓存齐；N=1000 anti 打分中（ETA ~06:30 CST，score batch 全完提前自 ~08:30）；calscore N=1000 为关键路径（ETA ~07:00-07:30 CST）；wave-2 全部数字 ETA 收窄至 ~08:30-10:30 CST。** 上一头条：全链健康复验 ✓ + WS4 三点全部落地（960h 02:52 CST）+ backstop 独立复验 ✓。
2. **Interim report（02:55 CST 已含 960h 重新生成）**：`docs/REPORT_v2_INTERIM.html`——wave-1 + WS4（9.75h/116h/960h 三点）tables + 4 张 figures（base64 内嵌，浏览器直接打开）；wave-2/WS2-6 节标注 PENDING + ETA。**最终 report**（WS6 完整版，`docs/REPORT_V2_FINAL.html`）待 wave-2（ETA ~08:30-10:30 CST）落地后生成；路径将更新于此。
3. 所有实验照实做、照 plan 做；negative/plateau 结果诚实呈现（不造假）。
4. 有 blocker（如 wave-2 超时）会诚实记录在「诚实状态」+ 此文件。