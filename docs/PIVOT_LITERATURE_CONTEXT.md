# Pivot 文献上下文表（literature context — 非直接可比）

整理：Jarvis（Hermes Agent）｜2026-12-22｜用途：论文 related-work / 讨论节的背景参照。

**⚠️ 可比性声明（必读）**：下表数字全部来自各论文**自身**的数据集/协议/指标，与本 repo 的
apples-to-apples 表（`docs/PIVOT_E2E_PLAN.md` 协议：英文 LibriSpeech test-clean 合成插入、
frozen Whisper-large-v3、gate/e2e 词块零重叠、B-WER 修正协议）**不可直接比较**——语言、
底座模型、hotword 来源（天然出现 vs TTS 插入）、bias-list 规模、指标口径（CER vs WER）
均不同。文献数字**绝不**并入主结果表；仅作方向性参照（context，非对照）。
所有数字均经原文/官方页面核实（来源附后）；未能核实的只作定性描述。

## 文献上下文（各自协议下的报告值）

| 方法 | 底座 / 协议 | 数据集 | 报告的关键数字（原文） | 与本工作的关系 |
|------|------------|--------|------------------------|----------------|
| **BR-ASR** (Interspeech 2025, arXiv 2505.19179) | QwenAudio SpeechLLM + bias retrieval（对比学习 + 动态课程学习）；LibriSpeech 上训练/评测 | LibriSpeech test-clean/-other，Rare5k bias words，N≤200k | B-WER SOTA **2.8% / 7.1%**（N=2000，较 prior work 相对改善 45%）；baseline QwenAudio B-WER 8.4%/18.4%；prompt 注入 N≥100 崩溃（幻觉）；200k 名单仅 0.3/2.9% 绝对 WER/B-WER 退化 | **数据族最接近**（同 LibriSpeech+Rare5k）；但底座是微调 SpeechLLM、天然出现协议——与我们的 frozen-Whisper 插入协议不可直接比 |
| **AFG-Bias** (Interspeech 2026, DOI 10.21437/Interspeech.2026-2029) | frozen LLM-ASR（FireRedASR/OSUM/Kimi）+ CAR 检索 + 声控融合门控（plug-and-play） | 中文：AISHELL-1/KeSpeech 训练；SeACo 子集 + 内部金融/医疗集 | 金融 CER **6.04→2.96**（FireRedASR，相对降 51.0%）、Recall/F1 83.5/91.0→90.0/94.7；医疗 6.59→3.38；OSUM 10.93→2.83（相对降 74.1%）；**去门控消融 → 金融 CER 20.18（幻觉）**；1200 干扰词下 CER 3.86%、recall >88% | 本 repo `car_baseline.py` 是其 CAR 思路的简化复现；其「门控必要」消融与我们的 precision-gated 设计同向（声学证据门控抑制幻觉） |
| **PARCO** (arXiv 2509.04357) | phoneme-aware encoding + contrastive entity disambiguation (CED) + entity-level supervision + hierarchical filtering | 中文 AISHELL-1、英文 DATA2（1000 干扰词）、THCHS-30/LibriSpeech（域外） | AISHELL-1 CER **4.22%**；DATA2 WER **11.14%**（1000 干扰词）；LibriSpeech NE-WER 相对降 ~50%（vs base Conformer） | 本 repo 的 CED 实现（Phase-1 改进 1c）受其启发；我们的诊断（s_contrast 与 presence 不相关、CED separation 脱钩）是对其机制假设在 S-JEPA 表征上的独立检验（负面） |
| **EHRA** (RoCLING 2026, aclanthology 2026.rocling-main.20) | frozen Qwen3-ASR-0.6B + 两阶段 hotword retrieval（语义嵌入相似 + Smith-Waterman 拼音对齐 + 多阈值过滤） | 中文 AISHELL-1 | （定性：检索式两阶段框架针对大规模词表的幻觉抑制；具体数字未从原文核实，不列） | 检索/过滤思路与我们的 gate（决定注入哪些词）同属「先验证再注入」家族 |

## 主结果表（apples-to-apples，本协议内）

见 `outputs/experiments/pivot_e2e/`（`pivot_results*.json` + tidy CSV）与父任务绘制的
method × metric 表。该表内所有方法（b0/b1/b2/b3/b4）共享同一数据、bias lists、Whisper、
校准纪律与融合路径——**只有**文献表中的数字可作外部参照，且不进主表。

## 来源（核实日期 2026-12-22）

- BR-ASR: isca-archive.org/interspeech_2025/gong25_interspeech.pdf（全文摘录）；arXiv 2505.19179
- AFG-Bias: isca-archive.org/interspeech_2026/wu26i_interspeech.pdf（全文摘录，含 Table 2/3/4/5）
- PARCO: ar5iv.labs.arxiv.org/html/2509.04357（摘要 + 结果段摘录）
- EHRA: aclanthology.org/2026.rocling-main.20（摘要页；数字未核实 → 定性）