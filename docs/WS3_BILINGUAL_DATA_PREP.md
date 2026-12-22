# WS3 S3.2 — Bilingual Data-Prep Note（英文 + 簡體中文 readiness）

> **Status**: 见下方「最终状态」节（本文件随数据 prep 完成度更新）。
> **Scope**: 只做 data prep（下载 + 预处理 + 中文热词表）。双语实验（S3.3）待 WS1 harness。
> **Last updated**: 2026-12-22（夜间自动更新）

---

## 1. 英文侧（reference — 已有，WS1 验证）

| 资产 | 路径 | 规模 | 状态 |
|---|---|---|---|
| LibriSpeech rare5k arrow | `data/hf/librispeech_rare5k/` | 36,801 utt / 116.72h / 13.4 GB | ✓（conversion_stats 2026-12-21）|
| 背景池 segments | `experiments/data/segments/{train,dev,test}.npz` | EN-mirror | ✓ |
| 词表（隔离验证） | `experiments/data/vocab/vocab.json` | core 500 / distractors 1000 / rare_pool 4859；blocks train 300 / gate 100 / e2e 100 | ✓ WS1 Phase 0 验证 0 overlap |
| 插入集 | `experiments/data/inserted/` | train 3000 / gate 1800 / e2e_pos 400 / e2e_anti 300 | ✓（本夜复验计数一致）|

## 2. 中文侧（AISHELL-1）— 本任务交付

### 2.1 数据可用性确认（2026-12-22 实测）

- **官方源可用**：OpenSLR-33（`https://www.openslr.org/resources/33/`）server 直连 HTTP 200；
  `data_aishell.tgz` = **15,582,913,665 B（14.5 GiB）**、`resource_aishell.tgz` = 1,246,920 B。
  单流实测 ~0.8 MB/s、4 路并行 ~2.7 MB/s、8 路并行实测持续 ~2-5 MB/s → 全量下载数小时级。
- **⚠ 重要发现 — HF 镜像不完整**：`AISHELL/AISHELL-1`（HF）只有 **100/400 speakers**
  （S0002–S0101 tarballs，3.71 GB；HF tree API 2026-12-22 实测）。repo manifest
  （`configs/datasets.yaml`）原指向该镜像且 `size_gb_verified: 3.72`——**该镜像若直接用会静默
  丢 3/4 数据**。本任务改用官方 OpenSLR-33 全量 tarball。
- **Split 来源确认**：官方 archive 在目录结构里编码官方 split
  （`data_aishell/wav/{train,dev,test}/Sxxxx/*.wav`；用 HF 镜像 S0002.tar.gz 实测内部路径
  `train/S0002/...` 验证；wenet/ESPnet recipe 同样 grep `wav/train|dev|test`）。
  论文数字（arXiv:1709.05522 §4）：train 120,098 utt/340 spk、dev 14,326/40、test 7,176/20，
  speaker 不重叠；社区观察 wav 总数 141,925 vs 转写 141,600（差 325，verify 阶段如实报告）。
- **转写格式**：`aishell_transcript_v0.8.txt` = 141,600 行，`<UTT_ID> <空格分词文本>`
  （简体的 v0.8 转写带空格分隔的混合字/词 token——n-gram 与 jieba 输入前需去空格，已处理）。
- **授权**：Apache-2.0 标注（HF mirror）/ OpenSLR「free for academic use」——研究用途合规；
  论文中如实标注来源与条款。

### 2.2 下载 + 预处理 pipeline（本任务新建，全部 additive）

| 脚本 | 功能 |
|---|---|
| `scripts/ws3_aishell_download.sh` | OpenSLR-33 全量 tarball：8 路并行 ranged chunk 下载、逐 chunk 断点续传（自 heal：失败后按磁盘已有字节数续 range）、gzip -t + tar -tzf 完整性验证、解压幂等 |
| `scripts/ws3_aishell_prep.py --stage verify` | 解压树审计：per-split wav/speaker 计数 vs 论文数字、转写双向覆盖、**全部 wav 头部扫描**（16 kHz mono 16-bit PCM 验证——项目标准重采样目标，源生 16 kHz 时 resample 为 no-op 安全网）、时长统计 → `verify_report.json` |
| `scripts/ws3_aishell_prep.py --stage convert` | 解码 → unified HF-arrow schema（`data/hf/aishell1/`，与 EN rare5k 同 layout/同 stats 约定：audio_id/audio_bytes/sampling_rate/text/split/speaker/duration_s/extra），`conversion_stats.json` |
| `scripts/ws3_aishell_prep.py --stage segments` | 背景段池（biasing/插入管线用）：EN `stage_segments` 镜像——train 3200（≥4.3 s）/ dev 1500（≥4.3 s）/ test 1200（≤12 s）、seed 12345；输出 `experiments/data/segments/aishell_<split>.npz(+json)`（新名字，不动 EN 池） |
| `scripts/ws3_zh_hotwords.py` | 中文热词表构造（见 2.3） |
| `tests/unit/test_ws3_data_prep.py` | 5 个 unit tests：blocks 隔离断言、assemble 去重/排序、池耗尽 ValueError、band 检查、转写解析（合成语料，不依赖真实数据）|

VAD 说明：AISHELL-1  utterance 平均 ~4.4 s（150h/120k），天然适配 4 s verifier crops，
**无需额外 VAD 切分**；背景池按 EN 协议做时长过滤（≥4.3 s）即可。

### 2.3 中文热词表（AFG-Bias AISHELL-1 设定对齐）

**对齐依据（2026-12-22 查证）**：
- AFG-Bias（Interspeech 2026, wu26i，ISCA OA 全文已读）：AISHELL-1 上训练、**SeACo-AISHELL1-NE**
  上评测（Dev 1334 utt/600 hotwords/371 R1；Test 808/400/226）；训练期动态抽 1-2 连续字 span
  作 hotword（2-8 字、0.75 概率、0.1 双热词）；distractor 扫描至 ~1200 candidates。
- UGPCB（Interspeech 2026）同样用 SeACo 协议（808 utt test list + SeACo hotword repo）。
- SeACo-Paraformer（ICASSP 2023）开源了这两个子集：`github.com/R1ckShi/SeACo-Paraformer`
  `data/{dev,test}/{uttid,hotword.txt,r1-hotword.txt,text}`——**已 verbatim 下载**到
  `data/raw/seaco_paraformer/`，构造方式 = POS 标注 AISHELL-1 dev/test 转写得命名实体表。

**构造协议（`scripts/ws3_zh_hotwords.py`，确定性、seed=0）**：
1. **来源 = TRAIN split 转写 only**（镜像 EN：rare5k 出自 train-clean-100 转写；train-on-test 纪律）。
2. **实体候选（M1）**：jieba POS 标注，保留 nr（人名）/ns（地名）/nt（机构）/nrt（其他专名）、
   长度 ≥2、纯 CJK、频率排序——与 SeACo 的 POS-NE 构造同谱系。jieba 缺失时 graceful fallback
   到纯 n-gram（M0）并在输出中标注。
3. **n-gram 候选池（repo M0 协议）**：`zh_hotword_candidates`（2-4 字、min_freq≥3、频率排序）。
4. **最终表（默认 1500 词，AFG-Bias 500-2000 band 内）**：实体优先（频率序），n-gram 补足；去重。
5. **Disjoint blocks（EN 镜像）**：频率序 contiguous slices train 60% / val 20% / test 20%
   （EN：core 500 = train 300/gate 100/e2e 100；val↔gate、test↔e2e 角色对应）；
   **pairwise disjointness 用断言验证，不假设**；distractors（1000，EN 镜像）与热词 0 overlap 同样断言。
6. **SeACo 对齐资产**：dev/test hotword+r1+uttid+text verbatim 拷入 `data/vocabs/seaco_aishell1/`，
   计数复验（1334/600/371、808/400/226 全 match ✓）；SeACo 表 vs 我们 blocks 的 overlap 如实测量报告
   （SeACo NE 出自 dev/test 转写、我们出自 train——常见词 incidental overlap 可能存在，不隐藏）。

**输出**：
- `data/vocabs/aishell_hotwords_zh.json` — 权威文件（hotwords + blocks + distractors + stats + construction 元数据 + seaco 对齐/overlap）。
- `experiments/data/vocab/vocab_zh.json` — EN `vocab.json` schema 镜像（core/distractors/rare_pool/blocks/stats），harness 直接消费。

### 2.4 Smoke test（2026-12-22，真实转写子集 + 合成 wav 树，输出丢弃）

- 1,771 条真实 train 转写（S0002–S0006）→ jieba NE 候选 354（样例：中国/北京/浙江/上海/世锦赛/冯德伦/曾康华——专名/地名质量符合预期）；
- n=1500 构建成功：blocks 900/300/300 disjoint ✓、distractors 1000 disjoint ✓；
- SeACo 拷贝 + 计数复验全 match ✓；修复 1 个 bug（SeACo 文件名 `.txt` 扩展名）。

## 3. 双语 harness 需求清单（S3.3 就绪判定）

| 需求 | EN | ZH | 状态 |
|---|---|---|---|
| ASR 数据（unified arrow） | ✓ rare5k 116.72h | ✓ AISHELL-1（convert 后）| 见 §2.2 |
| 热词 blocks（disjoint） | ✓ vocab.json | ✓ aishell_hotwords_zh.json + vocab_zh.json | 见 §2.3 |
| 背景段池 segments npz | ✓ | ✓ aishell_<split>.npz | 见 §2.2 |
| 插入集（inserted/） | ✓ train/gate/e2e_pos/e2e_anti | **待生成**（依赖中文 TTS，见下）| gap |
| 中文 TTS voice（插入音频渲染） | ✓ Piper en_US ×4 + holdout | **缺**：server 只有 Piper en_US voices；选项 = edge-tts zh-CN（该 host 曾被 rate-limit，~850 请求后）/ Piper zh_CN-huayan-medium（质量一般）/ 其他 | **gap/风险** |
| 冻结 base model（zh） | Whisper-large-v3（已有） | 同（Whisper multilingual 支持 zh）| ✓（harness 侧确认）|
| 中文近错词/同音资产（S3.4 stretch） | nm_map/nm_variants（CMU） | pypinyin 已在 venv；repo `zh_homophone_pairs` + `--generate-selfbuilt` 可跑 | 工具就绪，未跑 |

## 4. 诚实状态 + 风险

- **下载**：OpenSLR 直连可用（非 blocked）；速度 ~2-5 MB/s 波动 → 全量数小时。resumable，断线自续。
- **HF 镜像不完整**（100/400 spk）——已绕开；建议后续把 `configs/datasets.yaml` 的 aishell1
  entry 加注（本次未改 manifest，避免与并行 subagent 冲突——留给 harness 侧决定）。
- **141,925 wav vs 141,600 转写**（差 325）：verify 阶段如实报告；convert 跳过无转写 wav 并计数。
- **磁盘**：/data 6.3T free；AISHELL-1 全链路（raw 14.5G + extracted ~20G + arrow ~20G + segments ~2G）≈ 60 GB，无压力。
- **GPU**：本任务纯 I/O + CPU；未占用 GPU0（他人使用中）；GPU1 上 WS1/WS4 负载不受影响（convert 为 CPU/内存密集，server 499G RAM/40 cores 余量充足）。
- **licensing**：OpenSLR-33「free for academic use」/ HF 标 Apache-2.0——研究合规，论文标注。

## 5. 复现命令（server）

```bash
cd ~/PreVer-Bias && git pull --ff-only   # server 有他人 dirty 文件时用 --ff-only，勿 rebase
bash scripts/ws3_aishell_download.sh                     # 下载+解压（可断点续跑）
.venv-gpu/bin/python scripts/ws3_aishell_prep.py --stage verify
.venv-gpu/bin/python scripts/ws3_aishell_prep.py --stage convert
.venv-gpu/bin/python scripts/ws3_aishell_prep.py --stage segments
.venv-gpu/bin/python scripts/ws3_zh_hotwords.py           # 全量热词表 + SeACo 对齐
```