# PreVer-Bias Pivot 实验计划（Mode A presence 闸 + LM/上下文消歧 + hybrid biasing）

> **Last updated**: 2026-12-22（pivot 定案日）。本计划是 proposal v1.7 的实验配套，取代旧的 Mode B 反事实差主线（`PHASE1_MODEB_EXPERIMENT_PLAN.md` 保留为 Mode B 负面结果的诊断记录）。
> **主線定位**：Mode A presence 偵測（正面）+ LM/上下文消歧（聲學等價候選的語言消歧）+ hybrid biasing，E2E Whisper biasing vs SOTA-style baselines，ACL 投稿。

---

## 0. 决策背景（为什么 pivot——五重证据，不再 re-litigate）

Mode B（声学近错词判别：区分 hotword w 与声学等价 near-miss w′）**确定走死**，根因 **RC1（声学等价 + encoder 解析度不足）**：S-JEPA 表征 z_W 不携带分离 ed-1/ed-2 近错词的声学信号。

五重独立证据：
1. **学习曲线**（§6.7）：9.75h→116h（10.7×、config-matched、3 seeds）AUC 0.527→0.515，规模救不了。
2. **ED-sweep**：残差差 ~0.03（噪声 std 0.20–0.31），ed-1 甚至反向（r_nm < r_a）。
3. **D1 linear probe**：z_W present-vs-nearmiss 可分性仅 0.54–0.58（train 过拟合 0.93–1.0）。
4. **Phase 1a 三机制**：判别头 / 音素对齐残差 / CED-to-score 全部 present-vs-nearmiss chance-level（disc pv-nm 0.494–0.497）。
5. **expB（决定性）**：用**真正的 w′-inserted 音频**训练判别头（1000 near-miss 负例、零 gate leakage），pv-nearmiss 仍仅 **0.525**、l_disc 平台在 **0.56**（chance 0.693）——**表征里没有分离 w/w′ 的声学信号，多少数据都学不到收敛**。对照：absent-训练的头 BCE 收敛 ~0.01（present-vs-absent 平凡可分）。

**但 Mode A presence 侦测是阳性的**：absent 词可分（disc head present-vs-absent **0.744**；utterance-level 闸更高，见 §5）。近错词 false-accept 问题改由**语言上下文**解决（不是声学）。

→ **Pivot（option A，用户 2026-12-22 定案）**：Mode A presence 闸决定注入哪些 bias 词 + LM/上下文消歧决定声学等价候选 + hybrid biasing。「**声学模糊、语言消歧**」。

---

## 1. Pivot 系统

```
bias 词表 w (query) ──► Mode A acoustic presence gate (calibrated)
                              │  「这段音频里有没有像 w 的词？」
                              ▼  (决定注入哪些 bias 词进 Whisper 解码)
                       Whisper contextual biasing (frozen base model)
                              │
                              ▼  (声学等价 / borderline 候选)
                       LM/上下文消歧 (hybrid)  「语境里是 w 还是 w′？」
                              │
                              ▼
                       最终转写 → 评估
```

- **Mode A presence 闸**（声学子）：校準的 presence 分数决定注入哪些 bias 词（precision-gating）。
- **LM/上下文消歧**（语言子，novel contribution）：对声学等价 / borderline 候选，用语言上下文消歧。
- **hybrid**：闸 + LM 消歧的组合（ablate：gate-only vs gate+LM）。

---

## 2. E2E 协议（关键修复——b_tokens=0 bug）

**Bug（修复前）**：`e2e_pos` 的 reference transcript 是 base utterance 文本（**不含**插入的 hotword）→ b_wer 的 bias-token 计数 = 0 → B-WER 不可测（`u_wer == pos_background_wer` 是铁证）。

**修复**：reference 必须包含被 spoken 的 hotword，使 b_wer / hotword_recall 可测。
- 实现：reference = base text + 插入的 hotword（按音频插入点 pos_span_s 比例映射到文本位置）。
- `pos_offset_diag` 诊断：比例映射有 ~1.6 token 位置噪声 → 采用 **occurrence-level** 评估（以 occurrence 为单位，降低位置噪声影响）。
- **验收硬条款**：`b_tokens > 0` 之前不得信任任何 B-WER 数字。

**U-side（anti-context）保留**：false-accept rate（非 hotword 被错误 bias）+ background WER（anti-context 上的 u_wer）照测——precision 的另一半。

---

## 3. 方法（全部同一固定协议、同一 Whisper、同一 bias 词表）

| 方法 | 说明 | 角色 |
|------|------|------|
| **b0_no_bias** | frozen Whisper，无 biasing | 下界基线 |
| **b1_always_boost** | 所有 bias 词全 boost（over-biasing） | 上界 / 负控制（recall 高但 false-accept/u_wer 差） |
| **b2_car** | CAR gating（`car_baseline.py` 重跑） | SOTA-style acoustic baseline |
| **b3u_utt_gate** | utterance-level Mode A presence 闸（校準） | pivot 声学子 |
| **b3_word_gate** | word-level Mode A presence 闸 | pivot 声学子（细粒度） |
| **hybrid** | gate + LM/上下文消歧 | **pivot 完整系统（novel）** |

**SOTA 比较纪律**（§6.6.5 条件对齐硬条款）：所有方法在**同一数据 / 同一 Whisper / 同一 bias 词表 / 同一 distractor 扫描 / 同一 seeds / 同一 anti-context** 上比较。

---

## 4. 指标（每方法 × 每指标）

| 指标 | 定义 | 侧 |
|------|------|-----|
| **hotword_recall** | hotword occurrence 被正确转写的比例 | B-side（benefit） |
| **hotword_f1** | count-aware F1（recall + precision on hotword） | B-side |
| **B-WER** | biased WER（hotword token 上的 WER，需 b_tokens>0） | B-side |
| **u_wer** | background WER（非 hotword 区域的 WER） | U-side（harm） |
| **pos_background_wer** | pos 集上的 background WER | U-side |
| **anti_false_accept** | anti-context 上 false-accept rate（非 hotword 被 bias） | U-side |
| **overall_wer** | 整体 WER | 综合 |

---

## 5. Mode A 闸校準（calibration）

- **校准集**：held-out `pivot_cal` split（与 e2e 词表 disjoint blocks，respect train-on-test 隔离）。
- **校准器**：isotonic / Platt（`prever_bias.models.calibrator`）。
- **阈值**：target FPR（1% / 5%）→ threshold；报告 ECE + FPR/TPR + operating threshold。
- **已得结果（2026-12-22，full split）**：**utt-gate AUC 0.9877**、TPR 0.815 @ 1% FPR（θ_prob_iso=0.917）、TPR 0.90 @ 1% FPR；θ5*=0.8；word-level band θ*=0.7。
  - 注：utt-gate（utterance-level）远强于 disc head word-level（0.744）——presence 侦测在 utterance-level 更可靠。

---

## 6. 实验矩阵

- **Seeds**：{20261221, 20261222, 20261223}（headline ≥3 seeds；先 1 seed 验证、再 3 seeds headline）。
- **Distractor 扫描（N_SWEEP）**：N ∈ {0, 100, 1000}（bias 词表里 distractor 数量）。
- **Ablations**：
  - gate-only（b3u / b3_word）vs gate+LM（hybrid）——LM 消歧的增益。
  - utt-level vs word-level 闸。
  - always-boost（b1）作为 over-biasing 负控制。
- **统计**：paired bootstrap / McNemar（hotword_recall、false-accept）；3-seed mean ± std。

---

## 7. 成功判据（Gate 3 — pivot go/no-go）

- **主判据**：pivot（hybrid，gate+LM）在**受控 false-accept / background WER 下**的 hotword_recall 显著优于 baselines（b0 / b2_car），且 precision-recall tradeoff 优于 b1_always_boost（拿到接近的 recall、更低的 u_wer / false-accept）。
- **诚实条款**：若 pivot 未优于 baselines，**白纸黑字报告**（rigorous negative/neutral 可接受；fabrication 不可）。Mode B 负面 + 完整诊断链本身是 ACL analysis 贡献。

---

## 8. SOTA 比较（两层，严格分开）

- **Tier 1（apples-to-apples，同协议重跑）**：b0_no_bias、b1_always_boost、b2_car——主表。
- **Tier 3（仅引用，文献数字）**：BR-ASR（2000 words B-WER 2.8%/7.1%）、AFG-Bias FireRedASR（relative CER −51.0%）、EHRA（B-CER 39.16→16.96）、PARCO（arXiv 2509.04357）——**单独列、明确 comparability caveats（不同 dataset/protocol，NOT directly comparable）**，绝不混入 Tier 1 主表。
- AFG-Bias / PARCO 重实作：若 repo 现有件可行则加（Tier 2）；否则仅引用。

---

## 9. Tables + Figures（用户交付物）

- **表 1（主表）**：method × metric（recall / F1 / B-WER / u_wer / false-accept / background-WER / overall-WER），3-seed mean ± std。
- **表 2（校準）**：Mode A 闸 ECE / threshold / FPR-TPR operating points。
- **表 3（文献 context）**：Tier 3 文献数字 + comparability caveats（独立、不混入主表）。
- **图 1**：precision-recall tradeoff（recall vs u_wer / false-accept，b1 always-boost 上界、b0 下界、pivot 点）。
- **图 2**：Mode A 闸 calibration curve（reliability diagram）+ FPR/TPR。
- **图 3**：N-sweep（recall / false-accept vs distractor 数量 N）。
- 惯例：matplotlib，base64-embed 进 HTML report（`make_report.py` / `report_final.py` 路线）。
- 数据 artifacts：`outputs/experiments/pivot_e2e/` 下 tidy CSV/JSON（method, config, metric, value, ci/std）。

---

## 10. 状态（2026-12-22）

- ✅ **E2E 协议修复**：完成（b_wer 可测，b0 b_wer=0.905；occurrence-level 评估）。
- ✅ **Mode A 闸校準**：完成（utt-gate AUC 0.9877、TPR 0.815–0.90 @ 1% FPR）。
- 🔄 **Full 3-seed run**：已启动（PID 773213，est 4–5.5h），GPU1。
- 📊 **Early（N=0, seed 20261221）**：b0 recall 0.1175 / b1 always-boost 0.3375 / **b3u utt-gate 0.2275**（always-boost 2/3 的 recall、一半 u_wer 成本）/ b3 word-level 退化（=b0，诚实负面）；一致性检查通过（与 parity run 完全一致）。
- 🔄 **hybrid（LM 消歧）tuning**：进行中。
- ⏭️ **待办**：full 3-seed 完成 → 主表 + 图 → tables/figures → 整合进 proposal/报告。

---

## 11. 诚实边界

- utt-gate AUC 0.9877 是 **presence 侦测**（词在不在）——不是近错词判别（那被 RC1 封死）。
- word-level 闸目前退化（=b0）——细粒度 presence 不足，utterance-level 更可靠；这是诚实负面、写进报告。
- hybrid 的 LM 消歧设计 + 增益待 full run 确认；若 LM 消歧无增益，hybrid 退化为 gate-only、照实报告。
- 文献数字（Tier 3）不可与主表直接比——comparability caveats 必须白纸黑字。