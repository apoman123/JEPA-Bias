# Pivot E2E 实验协议（v1，pre-registered）

整理：Jarvis（Hermes Agent）｜2026-12-22｜配套：`docs/proposal.md` v1.7（pivot 定案）、
`docs/MODEB_DIAGNOSIS_AND_IMPROVEMENTS.md`（Mode B 根因）、harness `experiments/run_pivot_e2e.py`。

本文件是 pivot（Mode A presence 闸 + LM/上下文消歧）E2E 评测的**预注册协议**：协议修复、
校准纪律、hybrid 设计、方法清单、seeds/指标/成功准则。执行前先定稿，避免 post-hoc 挪门柱。

---

## 1. 协议修复（b_tokens=0 bug）——最高优先级正确性修复

**Bug**：`build_experiment_data.stage_insert` 的 e2e_pos item 携带 `text` = 基础转写
（**不含**插入的 hotword），而音频**含**该词（overlay 插入于 `pos_span_s`）。用基础文本做
reference 时 `split_errors` 找不到任何 bias token → **b_tokens = 0** → B-WER 恒为 0
（不可测）、hotword-F1 的 precision 被系统性封顶（假设中每个 hotword 副本都被记为
false insertion）。证据：旧 `outputs/experiments/e2e/` 全部 b_wer=0.0、u_wer==pos_background_wer。

**修复（方案 (a)）**：评测 reference = 基础 tokens + hotword token，插入位置按音频插入点
比例映射：`idx = round(pos_span_s[0] / background_duration × n_base_tokens)`
（背景时长取 `segments/test.json` 的 `duration_s`，按 seg_id 查表；缺失时回退音频时长）。
依据：插入管线是 **overlay**（`InsertionPipeline.insert` 把词音频按 SNR 混入背景、不改背景
时长），`pos_span_s[0]` 即背景时间轴上的插入起点；test 转写无词级时间戳，故用均匀语速
近似（文档化偏差：±1–2 词的对齐噪声，影响 u_wer 的少量归因，不影响 b_tokens>0 与
B-WER/recall 的可测性）。

- **b_tokens 验证**：每个 seed × N 配置运行 `pivot_protocol.b_tokens_verification`
  （要求 n_zero_b_tokens == 0；结构上 bias 集与修正 reference 的交集恰为 hotword
  ——distractor 抽样仍按**基础文本**排除、hotword 不在基础文本中（建池已过滤）），
  写入 `outputs/experiments/pivot_e2e/protocol_fix_verification.json`。
- **U-side 不变**：e2e_anti reference 仍为基础文本（无插入）；per-item false-accept
  （Zhao 2019）+ anti background WER 照旧。
- **旧 harness 同步修复**：`run_e2e.py` 的 `evaluate_method` 改用 `text_ref_full`
  （additive；bias-list 构造不变）。
- 方案 (b)（natural-occurrence 子集）不可行：e2e 词池已过滤掉基础转写含 core 词的
  utterance，天然出现子集为空。occurrence-level 指标（recall/KER，count-based、
  位置无关）作为稳健性对照一并报告。

## 2. 校准设计（Mode A disc-head gate）

- **模型**：`outputs/experiments/verifier_p1_improved/checkpoint.pt`（disc head，
  present-vs-absent AUC 0.744；seed 20261221）。计分 = sliding-window max-pool 的
  `disc_prob`（`scoring.score_utterance_sliding` 扩展输出 `disc_max`），与推理分布一致。
- **校准 split（gate 词，与 e2e 词零重叠）**：
  1. `pivot_cal`（**主**）：800 条（present 400 / absent 400），e2e 长度（test-clean 全长
     utterance）、背景分布与 e2e 匹配；seg_id 与 e2e_pos/e2e_anti **utterance-disjoint**；
     插入参数与 e2e_pos 相同（SNR 5–25dB、speed 0.9–1.1、RIR 0.3、20% cross-TTS）。
  2. gate 4s 集（1200 条 present-vs-absent）：对照 split。
- **负例定义**：absent 型（词未在音频中）——与 e2e 的 distractor 分布匹配。**near-miss
  类不参与校准**（声学等价、Mode B 已死——它们是语言消歧的对象，不是 presence gate 的
  负例；仅作诊断报告）。
- **校准器**：isotonic（主）+ Platt（对照）；**ECE 用 5-fold 交叉验证**（in-sample
  isotonic ECE 偏乐观）。阈值 = 原始分数空间最小可行阈值（FPR ≤ target，等价于
  probability 空间 CalibratedGate 规则），报告 target FPR ∈ {1%, 5%} 的 threshold/tpr/fpr。
- **候选级校准**（e2e 决策单元 = 每候选词）：hybrid tuning 时在 pivot_cal 上以
  [query + 20 distractors]/utterance 的候选分布拟合 isotonic（query 词在 present item
  为正、其余为负）——e2e gating 用该候选级校准器。

## 3. LM/上下文消歧（hybrid，novel contribution）

**设计（band rule + 首过转写音素确认）**：「声学模糊、语言消歧」——声学闸负责明确案例，
语言上下文只裁决边界候选。

- 每候选词两个分数：
  - `p(w)`：校准后的 Mode A presence 概率（sliding disc-head max）；
  - `conf(w)`： utterance **无偏首过转写**（Whisper first pass）tokens 与 w 的
    **CMU 音素编辑距离相似度** `max_t phonesim(w, t)`（OOV 字符级回退）——首过转写中
    的音素痕迹（如 hotword 的误听形式）佐证 presence。
- 决策规则（**原始分数空间**——isotonic 是阶梯函数，probability 空间阈值会因平台
  反转 FPR 保证（smoke 实测 24× 违例），故决策用 raw 阈值、概率映射仅作报告）：
  `inject w  iff  s(w) ≥ τ_hi  或  (s(w) ≥ τ_lo 且 conf(w) ≥ θ)`
  - `τ_hi` = target FPR α 的 raw 阈值（与 gate-only 同一运算点，precision 保证不变）；
  - `τ_lo` = 宽松带入口阈值（FPR 25% 处）；
  - `θ` 在 pivot_cal（gate 词）上以**候选级 F1** 网格搜索（0.40–0.90 步长 0.05；
    平局取低 FPR）——零 e2e 词泄漏。
- 消融：b3（gate-only）vs b4（gate+LM）同一 harness、同阈值体系；band stats
  （带内候选数、LM 救回数、救回中的 false-accept 数）随结果报告。

## 4. 方法清单（同一数据 / bias lists / Whisper / 校准纪律 / fusion 路径）

| method | 描述 |
|--------|------|
| `b0_no_bias` | frozen Whisper-large-v3，无 biasing（base） |
| `b1_always_boost` | 全部 bias 词注入（over-biasing 负对照） |
| `b2_car_gate` | CAR 启发式闸（coverage 相似度，同 target-FPR 运算点） |
| `b3_modea_gate` | **pivot**：校准 Mode A disc-head 闸（gate-only） |
| `b4_gate_lm` | **pivot**：闸 + LM/上下文 band rule（hybrid） |

`alpha_gate`（fusion 强度）在 30 pos + 15 anti 子集上网格 {1,2,4,8} 选取
（准则：b1 的 hotword F1 − anti false-accept），**所有 biasing 方法共用**。
AFG-Bias/PARCO 完整复现不在本 repo 可行范围（训练空间不公开/规模不符）→ 文献数字
单独列「literature context」表（不同数据集/协议，**不可直接比较**），不混入 apples-to-apples 表。

## 5. 预注册：seeds、扫描、指标、成功准则

- **Seeds**：bias-list + gate-scoring RNG。先跑 **20261221**（单 seed，pre-registered）；
  headline 比较追加 **{20261221, 20261222, 20261223}**（≥3 seeds，报 mean±std）。
- **N_SWEEP**：N ∈ {0, 100} 全量（400 pos / 300 anti）；N=1000 子集（150 pos / 100 anti，
  文档化：计分成本）。N=0 时 bias list = [true word]（pos）/ []（anti）。
- **gate FPR**：e2e 运算点 α = 1%（precision-gated 系统的主运算点）；5% 作校准报告。
- **指标**：hotword recall、count-aware F1、occurrence KER、B-WER（修正 reference，
  b_tokens>0）、U-WER、pos/anti background WER、anti per-item false-accept、
  pooled overall WER、gate internals（true-word TPR、distractor FPR）。
- **CI**：单 seed 用 item-level paired bootstrap（2000 重采样，pos/anti items）报
  headline 差值 95% CI；多 seed 报 mean±std。
- **成功准则（诚实判定，pre-registered）**：
  - **GO（pivot 胜）**：b4（或 b3）在 α=1% 下 hotword F1/recall 显著高于 b0 与 b2
    （paired bootstrap CI 不含 0），且 anti false-accept ≤ b1 的 1/3、u_wer 不高于
    b0 + 0.02（precision 保证成立）；b4 ≥ b3（LM 消歧非负贡献）。
  - **中性/负面**：若 b3/b4 未达上述（如 gate TPR 过低导致 recall 增益不足，或 LM
    band 无增益），如实报告数字 + 分析（disc-head AUC 0.744 的运算点限制、
    声学模糊案例的边界），不粉饰。

## 6. 产物

- `outputs/experiments/pivot_e2e/pivot_results[_tag].json`（嵌套：meta/protocol/
  calibration/hybrid/alpha_gate/seeds/summary）+ `pivot_results[_tag].json` 的
  tidy CSV（seed × n_bias × method × metric × value）。
- `protocol_fix_verification.json`、`calibration_summary.json`、`hybrid_summary.json`。
- 分析：`experiments/analyze_pivot.py` → `pivot_analysis[_tag].json` + `pivot_summary[_tag].md`。
- 缓存：`outputs/experiments/pivot_e2e/cache/`（gate scores、first-pass hyps、
  hybrid 候选分数——可断点续跑）。

## 7. Mid-flight adaptation（smoke 诊断后的方法补充——透明记录）

Smoke 运行（N=5, 40/30 items）暴露了**词级闸的饱和现象**（诊断数字见
`pivot_summary`/报告）：disc-head sliding 分数在「含插入词音频」上对**任意**候选词
饱和于 ~1.0（e2e pos：真词 frac@1.0 = 0.700 vs distractors 0.706；真词 ≥ max
distractor 仅 19/40 ≈ chance；anti 音频全体 frac@1.0 = 0.007）。机制：disc head
（训练于 train 词、present=真词窗/absent=合成随机窗）学到的捷径是「窗口 z_W 像
TTS 插入词区域」而非「词身份匹配」——与 RC1/D1（z_W 词级信号弱，probe 0.54–0.58）
一致，并被插入协议（合成语音签名）放大。

**处理（不改动预注册的 b3/b4 定义与判定准则）**：
- b3/b4 按预注册原样运行并**如实报告**（词级 1%/5% FPR 运算点在候选分布上不可行
  ——24.6% 负例饱和于 1.0——以及由此的退化行为）；
- **新增探索性方法**（smoke 后加入，标注为 exploratory）：
  - `b3u_modea_utt`：utterance-level 插入检测闸（max 候选分数 ≥ τ_utt 则注入全部
    候选）——Mode A 信号实际有效的层级（pos-vs-anti  utterance AUC ~0.95–0.98）；
  - `b5_utt_lm`：utterance 闸 + LM 词选择（插入检测 且 conf(w) ≥ θ5）——
    「声学模糊、语言消歧」哲学在数据实际支持层级上的落地；
  - τ_utt 与 θ5 均在 pivot_cal（gate 词、utterance-disjoint）上校准/调参，零 e2e 泄漏。
- 饱和诊断（frac@1.0 真词 vs distractor、true ≥ max-distractor、pos_offset_diag）
  作为 rigorous 分析入报告——这是「为什么词级声学闸在此协议下失效」的机制证据。

## 8. 复现

```bash
# server ~/PreVer-Bias, GPU1 only
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv-gpu/bin/python experiments/run_pivot_e2e.py --stage all \
    --seeds 20261221 --n-sweep 0,100 --tag s1        # 单 seed headline
.venv-gpu/bin/python experiments/run_pivot_e2e.py --stage all \
    --seeds 20261221,20261222,20261223 --n-sweep 0,100 --tag s3   # 3 seeds
# N=1000 子集（可选）：--n-sweep 1000 --tag n1000
```