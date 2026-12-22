# Phase 1 Mode B 改进实验 Plan（v1）

整理：Jarvis（Hermes Agent）｜2026-12-22｜配套：`docs/MODEB_DIAGNOSIS_AND_IMPROVEMENTS.md`（根因诊断）、`docs/proposal.md`（论文）、代码 commit `66e7293`（实现）+ `0fa8d57`（测试）。

本文件是 Phase 1 的**详细实验协议**：测试 4 个 Mode B 改进、判定是否把 near-miss 判别拉起来、以及对应的 ablation / 多 seed / 成功准则 / 决策树。所有改进已 implement（config-gated、默认 off、baseline 保留、233 tests 通过）。

---

## 0. 目标与背景

Mode B（反事实残差差 `s = z(r_nm) − z(r_a)`）在 Gate 2 失败：三类判别 AUC ~0.50–0.52（近随机）、present≈nearmiss、跨 encoder 规模（9.75h 0.527 / 116h 0.515，10.7×、config-matched、3 seeds）与 config（CED、调参）皆然。

根因已诊断（详见 `MODEB_DIAGNOSIS_AND_IMPROVEMENTS.md`，D1–D4 + ED-sweep 五组证据）：
- **RC1 声学等价 + encoder 解析度不足**：gate 近错词全为 phoneme ed-1/ed-2；encoder 表征 z_W 只带微弱信号（linear probe test AUC 0.54–0.58、过拟合）。
- **RC2 残差机制太粗、稀释信号**：`window_residual = mean_over_window(1−cos)`；predictor 确实在用 e_h（ED-sweep pred_sim 随 ED 降），但残差差 r_nm−r_a 始终 ~0.03（噪声 std 0.27），音素级差异被 ~40 帧窗口稀释。
- **RC3 信号埋在噪声**：separation 0.058σ、present-vs-nearmiss 落在 permutation null 内。
- **CED 脱钩**：`contrastive_entity_loss` 训练 `ced_proj(pred_pos)`，但计分的 s 不用 ced_proj。
- **训练丢弃负例**（新发现）：`build_training_batches` 只用 `inserted=True`（2422 阳性），丢弃 578 个未插入负例——Mode B 训练从头缺 explicit 负例监督。

**目标**：用 4 个针对性改进把 present-vs-nearmiss 判别拉起来；能则 Mode B 升格为正面结果，不能则诚实负面 + 诊断贡献入论文。

---

## 1. 四个改进（已实现，commit 66e7293）

| # | 改进 | 机制 | config flag | 对映根因 |
|---|------|------|-------------|----------|
| P1a | **负例纳入训练** | `build_training_batches(include_negatives=True)`：578 未插入项用 `sample_negative_span_s`（随机起始帧 + 音素时长估计、deterministic）建候选窗 + `presence_label`(B,) + **label-aware margin**（负例推 s≤−margin、阳性推 s≥+margin）；batch 确定性 shuffle 混合正负 | `--include-negatives` | 训练丢负例 |
| P1b | **判别式验证头（1b）** | `disc_head` MLP：输入 `[z_W_pooled(d_model), e_h_pos, e_h_nm, e_h_pos−e_h_nm]`（d_model+3·d_out）→ hidden 256 → 1 logit；BCE 训练（`lam_disc`）；`disc_logit/disc_prob` 进 score() | `--disc-head --lam-disc X` | RC2（学习决策边界取代粗残差差） |
| P2 | **音素对齐残差（1a）** | `phoneme_aligned_residual`：按音素数把窗口分段、逐段 (1−cos) 用 max/topk/mean pooling 取代整窗 mean；治稀释 | `--residual-mode phoneme_max` | RC2（稀释） |
| P3 | **CED 接计分（1c）** | `s_contrast = cos(ced_proj(pred_pos), e_h_pos) − cos(ced_proj(pred_pos), e_h_nm)` 进 score() 输出（诊断；lam_c>0 时 ced_proj 才被训练） | （恒计算；需 `--lam-c` 训练 ced_proj） | CED 脱钩 |

**设计注记（review 发现）**：判别头的 `z_W` 是 **detached** encoder target（头的梯度不回传 encoder；encoder 靠 margin/CED 塑形）。这是 trade-off——若头受限可试「梯度回传 encoder」变体（见 §6 决策树）。

**Baseline 保留**：全部 flag 默认 off；默认 config 行为 byte-for-byte 不变（测试验证）。

---

## 2. 实验设计

### 2.1 验证 run（Phase 1a — 进行中，已平行化）
GPU1（95GB RTX PRO 6000）上 **3 个 run 并发**（模型 5.5M params、batch 8、VRAM 占用极小；先前 6 并发跑过 100% GPU）：

| run | config | 目的 |
|-----|--------|------|
| baseline | 默认（无改进） | 对照（已知 ~0.50） |
| improved | `--include-negatives --disc-head --lam-disc 1.0` | 负例 + 判别头 |
| improved+CED | `--include-negatives --disc-head --lam-disc 1.0 --lam-c 1.0` | + CED（测 s_contrast） |

- 统一：4000 steps、seed 20261221、batch 8、EXP_CONFIG、`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2`、`CUDA_VISIBLE_DEVICES=1`。
- 指标：present-vs-rest AUC + **present-vs-nearmiss AUC**（s / disc_logit / s_contrast 各报）、separation、per-class r_a。
- 早期信号：20-step smoke test 判别头 present-vs-rest 已 0.746（待 4000-step 定论）。

**【Phase 1a 驗證結果（2026-12-22，4000 steps、seed 20261221、5 run、bootstrap 95% CI）】**

| run | s pv-rest | s pv-nm | s pvn boot95CI | disc pv-rest | disc pv-nm | disc pvn boot95CI | s_contrast pv-nm |
|-----|-----------|---------|----------------|--------------|------------|-------------------|------------------|
| baseline | 0.5274 | 0.5228 | [0.491, 0.554] | — | — | — | 0.5035 |
| improved（負例+判別頭） | 0.5462 | 0.5354 | [0.504, 0.566] | **0.744** | 0.4967 | [0.464, 0.530] | 0.4903 |
| improved+CED | 0.5604 | 0.5425 | [0.513, 0.574] | 0.7427 | 0.4944 | — | 0.4944 |
| phoneme_max only（P2） | 0.5066 | 0.520 | — | — | — | — | 0.5092 |
| full stack + phoneme_max | 0.5418 | 0.5338 | — | 0.7438 | 0.4955 | — | 0.4903 |

**判定（依 §3 pre-registered 準則）**：present-vs-nearmiss（Mode B 核心）全部落在 chance——判別頭 0.494–0.497（CI [0.464, 0.530] 含 0.5）、s_contrast 0.490–0.499、s delta（+0.013~+0.020）在歷史 seed noise（0.496–0.540）內、CI 與 baseline 重疊 heavily（單 seed、不顯著）→ **< 0.55 負面**。

**三個獨立 mechanism-level failures 強化 RC1（聲學等價是根本限制）**：
1. **判別頭**：strong 解 present-vs-ABSENT（0.744、BCE 收斂 0.70→0.003——pooled z_W 可平凡分離 present/absent）但**精確 chance 於 near-miss**（0.494–0.497）——訓練負例是真 absent（無 w′ 音訊）、頭從沒見過「相似詞在場」負例，且 z_W 無 ed-1/2 判別信號可 latch（RC1/D1 再確認）。
2. **P2 phoneme_max pooling 沒用**（0.520 vs baseline 0.523 alone；0.534 vs 0.535 full stack）——稀釋（RC2）不是唯一瓶頸；**信號根本不在 z_W 裡、沒東西可集中**。
3. **P3 s_contrast 是 chance 即使 l_ced 收斂（0.73→0.03）**——CED 在 ced_proj 空間的 separation 與 presence 不相關。

**正面發現（Mode A territory）**：判別頭 present-vs-rest **0.744**（負例+頭學會 present-vs-absent——presence 檢測改善）；nearmiss 項被誤判為 present-like（w′≈w 聲學等價→false accept，正是 Mode B 難點）。**歷史基線对照**：gate AUC across seeds/configs 0.4964–0.5396；baseline re-run 0.5274 在範圍內、確認 default 保留行為。

**⏭️ 決定性測試（expB、進行中）**：上述負例是 absent 型（無 w′ 音訊）——替代解釋是「頭沒受過 near-miss 訓練」。expB（`build_train_nm.py`、commit 85ef971）生成 train-block words 的 **present（只插 w）+ nearmiss（只插 w′）各 1000**（零 gate leakage）→ 訓練判別頭做 present-vs-nearmiss → held-out gate 評 pv-nearmiss AUC。**若仍 ~0.50 → RC1（encoder 解析度）確認硬限制；若升過 ~0.58 → 之前失敗是數據限制（near-miss 可學）**。

### 2.2 Ablation（Phase 1b — 验证为正后）
Leave-one-out 隔离每个改进的贡献（每 config 1 seed 先筛、胜出的再上多 seed）：

| id | 配置 | 隔离 |
|----|------|------|
| A | baseline（无） | 参照 |
| B | `--include-negatives` | 只负例（label-aware margin） |
| C | `--include-negatives --disc-head` | + 判别头 |
| D | C + `--residual-mode phoneme_max` | + 音素对齐残差 |
| E | C + `--lam-c 1.0` | + CED / s_contrast |
| F | 全开（B+C+D+E） | 组合 |

### 2.3 完整多 seed 实验（Phase 1c — ablation 选出胜出 config 后）
- 胜出 config × ≥3 seeds {20261221, 20261222, 20261223}，GPU1 并发。
- 报 mean±std + paired bootstrap 95% CI vs baseline（proposal §6.5 统计 rigor）。
- 统一 harness（config-matched，§6.6.5）。

---

## 3. 指标与成功准则（pre-registered）

**主指标**：present-vs-nearmiss AUC（Mode B 验收指标——能否区分「真词在场」vs「近错词在场」）。
**次指标**：present-vs-rest AUC、separation（pooled σ）、calibration ECE、per-class r_a、s_contrast AUC。

**成功准则（pre-registered，避免 post-hoc 挪门柱）**：
- **强（Mode B  rescued）**：present-vs-nearmiss AUC ≥ 0.65 且 separation ≥ 2σ → 正面结果，Mode B 升格。
- **中（部分 rescue）**：AUC ≥ 0.60（baseline +0.10）→ 部分有效，报告 + 分析边界。
- **负（未 rescue）**：AUC < 0.55 → 改进救不了 Mode B；诚实负面 + 诊断（RC1/RC2/RC3）贡献入论文，重心回 v1.5 pivot（Mode A + analysis + hybrid）。

**参照基线**：残差差 s ~0.50、CAR 0.599、Gate 2 门槛 CAR+0.03=0.629。

---

## 4. 统计 rigor（沿用 proposal §6.5 / §6.6.5）

- 每 config ≥3 seeds、报 mean±std。
- Paired bootstrap 95% CI（vs baseline）。
- 统一 harness（同 encoder、同 config、只变改进项）。
- AUC 显著性用 permutation baseline（D2 已用：real AUC 须超出 null p95）。
- 所有比较同窗口、同 gate 集（1800 项、present/absent/nearmiss 各 600）。

---

## 5. 精确命令

```bash
# 服务器（apoman@192.168.39.171:~/PreVer-Bias，git pull 到最新）；GPU1 only
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

# Phase 1a 验证（3 run 并发，各自 output-dir）
.venv-gpu/bin/python experiments/train_verifier_exp.py --steps 4000 --seed 20261221 \
    --output-dir outputs/experiments/p1_baseline &
.venv-gpu/bin/python experiments/train_verifier_exp.py --steps 4000 --seed 20261221 \
    --include-negatives --disc-head --lam-disc 1.0 \
    --output-dir outputs/experiments/p1_improved &
.venv-gpu/bin/python experiments/train_verifier_exp.py --steps 4000 --seed 20261221 \
    --include-negatives --disc-head --lam-disc 1.0 --lam-c 1.0 \
    --output-dir outputs/experiments/p1_improved_ced &
wait

# Phase 1b ablation（B–F，见 §2.2；并发）
# Phase 1c 完整多 seed（胜出 config × {20261221,22,23}；并发）
```
结果落 `outputs/experiments/<dir>/gate2_results.json`（含 `modeb` 段：present_vs_rest / present_vs_nearmiss × s/disc_logit/s_contrast）+ `gate2_scores.npz`。

---

## 6. 决策树

```
验证 run（Phase 1a）
├─ improved present-vs-nearmiss AUC ≥ 0.60（正信号）
│   → Phase 1b ablation（隔离贡献）→ 胜出 config → Phase 1c 多 seed → 正面结果入论文
│   → 若判别头受限：试「梯度回传 encoder」变体（z_W 不 detach）/ lam_disc 调参
├─ 0.55 ≤ AUC < 0.60（中间）
│   → 诊断瓶颈：D1 probe 重测（改进后 z_W 可分性是否升）/ ED-sweep 重测（残差差是否随 ED 升）
│   → 考虑：生成 w'-inserted 负例（TTS）做真正的 present-vs-nearmiss 训练 / 判别头变体
└─ AUC < 0.55（负）
    → 诚实负面：改进未 rescue Mode B；RC1（encoder 解析度）为根本限制
    → 重心回 v1.5 pivot：Mode A presence（正面）+ analysis + hybrid（LM 消歧）
    → 诊断（RC1/RC2/RC3 + ED-sweep + 学习曲线）作为 rigorous 贡献入论文
```

---

## 7. 时程（时间压力下）

| 阶段 | 内容 | 预估 |
|------|------|------|
| Phase 1a | 验证 3 run（并发） | ~15 min（进行中） |
| Phase 1b | ablation 6 config（并发） | ~1 hr |
| Phase 1c | 胜出 config × 3 seeds（并发） | ~1–2 hr |
| 文档 + 报告 | proposal / plan / report 更新 | 并行 |

---

## 8. 诚实边界（论文必须白纸黑字）

1. **RC1（encoder 解析度）是根本限制**：改进能榨出「存在的声学信号」（ed-2+、部分 ed-1），但无法 resolve 真正声学全等的 ed-1 同音词——那需要语言上下文（Mode A + LM 消歧，v1.5 pivot）。
2. **578 负例是 absent 型（无 w′ 音频）**：判别头训练的是 present-vs-absent；near-miss 判别是外推（e_h_nm 作为输入特征有望部分迁移）。真正的 present-vs-nearmiss 负例需 TTS 生成 w′-inserted 音频（可选后续工作，较贵）。
3. **若改进未达准则**：诚实报告；诊断（RC1/RC2/RC3 + ED-sweep + 学习曲线 + 判别头/音素对齐/CED 接计分的系统尝试）本身是 rigorous 贡献，符合 ACL 对 analysis paper 的口味。
4. **判别头 detached z_W**：头的梯度不回传 encoder——若需要 encoder 为判别塑形，需试梯度回传变体（ablation 之一）。

---

## 9. Experiment B（2026-12-22）：present-vs-nearmiss 数据限制测试 —— RC1 获决定性验证

**问题**：Phase 1a 判别头用 present-vs-ABSENT 训练（578 负例不含 w′ 音频），pv-nearmiss 0.4967 ~随机。是 **(a) 数据限制**（头没见过 w′ 音频）还是 **(b) RC1 根本性**（w/w′ 声学等价，任何声学方法分不开）？本节是 §6 决策树「生成 w′-inserted 负例做真正 present-vs-nearmiss 训练」分支的执行与判定。

**设计**（干净集，镜像 gate 构造；`experiments/build_train_nm.py`）：
- `inserted/train_nm`：1000 present（`insert_utterance(crop, w, None)` **只插 w**；span=pos 出现；label 1）+ 1000 near-miss（`insert_utterance(crop, None, w′)` **只插 w′**；查询词仍为 w；候选窗锚定 w′ 出现位置——与 gate near-miss 计分构造完全一致；label 0）。
- `inserted/train_nm_abs`：同 1000 present + 1000 absent 负例（无插入、合成随机窗，Phase 1a 同款）——干净 side-by-side 基线。
- Train-block 词（core[0:300]；239 个有 nm 变体：ed-1×135 / ed-2×104），与 gate 词（core[300:400]）**零重叠**（泄漏检查通过）；4 个 piper 训练音色；SNR 5-25dB / speed 0.9-1.1 / RIR 0.3（与 stage_insert 相同）；seed 20261221。
- 训练：`--disc-head --lam-disc 1.0 --train-set train_nm`（4000 steps、batch 8、EXP_CONFIG、seed 20261221——与 Phase 1a 完全一致）；平行跑 `--train-set train_nm_abs` 基线。分析：`experiments/analyze_expB.py`（含 D2 同款 permutation null）。

**结果**（gate 1800 项 held-out；`outputs/experiments/expB_analysis/expb_analysis.json`）：

| run | disc pv-rest | disc pv-nm | disc pv-nm perm-p | l_disc 早→晚 | s pv-nm | s pv-nm perm-p |
|-----|-------------|------------|-------------------|--------------|---------|----------------|
| Phase 1a（absent 负例、原 train 集） | 0.7440 | 0.4967 | 0.565 | 0.154→0.036 | 0.5354 | 0.010 |
| 干净基线（absent 负例、train_nm_abs） | 0.7427 | 0.4929 | 0.675 | 0.161→0.014 | 0.5401 | 0.005 |
| **实验 B（near-miss 负例、train_nm）** | 0.6691 | **0.5250** | **0.065** | **0.704→0.567** | 0.5567 | 0.000 |

ED 分层（disc pv-nm，实验 B）：ed-1（n=748）**0.5454** / ed-2（n=452）**0.4899** —— 无 ed-2 优势（与 D1 表征 probe 的 ed-2>ed-1 模式相反；两层都近随机）。Cross-TTS：disc 0.5262 vs 训练音色 0.5248（平——无信号可泛化）；s 0.5038 vs 0.5676（弱 s 信号部分是音色特异的）。

**判定（依 §3 pre-registered 准则）：RC1 获决定性验证（rc1_fundamental）**——不是数据限制：
1. 即使给予 proper w′ 训练数据（1000 条真实 w′-插入负例），判别头 pv-nearmiss 仅 **0.5250**——低于 0.58-0.60「可学习」门槛、落在 0.50-0.55「RC1 根本」带；permutation p=0.065，**未超 null p95（0.5266）**，不显著。
2. **l_disc 对比是决定性证据**：absent 负例训练的头 BCE 饱和至 ~0.01（present-vs-absent 平凡可分——Mode A 有效的原因）；near-miss 负例训练的头 BCE 停在 **~0.57**（chance=0.693）——表征里不存在能分开 w/w′ 的声学信号，头「想学也学不会」。
3. 数据带来的提升有限但方向一致：disc +0.03（0.497→0.525）、s +0.017（label-aware margin 塑形）、l_disc 从 chance 降至 0.57——有微弱信号，远不足以判别。
4. 代价：near-miss 训练的头 pv-rest 0.743→0.669（学会拒绝含 w′ 的窗口——Mode B 的正确行为，但牺牲 presence 检测）。
5. s 的 0.5567（p=0.000）显著但弱：separation 0.22σ << 2σ 门槛、cross-TTS 崩至 0.504、且 absent 基线同样有 0.54（p=0.005）——非 near-miss 数据所致，不构成 Mode B 救援（与 D2/RC2/RC3 一致）。

**结论**：Mode B 失败**不是数据限制**——是 RC1 声学等价根本限制（ed-1/ed-2 近错词对本 encoder 声学全等）。三重独立证据（判别头 0.525 不显著 / l_disc 高平台 / ED 分层无 ed-2 优势）+ 干净对照（absent 基线复现 Phase 1a 数字 0.493≈0.497）支持 v1.5 pivot：Mode A presence（正面 0.74）+ LM 消歧。复现：`experiments/build_train_nm.py` → `train_verifier_exp.py --train-set train_nm --disc-head --lam-disc 1.0` → `analyze_expB.py`。