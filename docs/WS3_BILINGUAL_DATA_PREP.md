# WS3 S3.2 — Bilingual Data-Prep Note（英文 + 簡體中文 readiness）

> **Status**: ✅ **中文資料 prep 完成**（2026-12-22 夜：下载 + 验证 + 转换 + 背景池 + 热词表全量跑完，所有数字为实测）。双语实验（S3.3）待 WS1 harness。
> **Scope**: 只做 data prep。本文件随数据 prep 完成度更新。
> **Last updated**: 2026-12-22（全量 pipeline 完成后定稿）

---

## 1. 英文侧（reference — 已有，WS1 验证）

| 资产 | 路径 | 规模 | 状态 |
|---|---|---|---|
| LibriSpeech rare5k arrow | `data/hf/librispeech_rare5k/` | 36,801 utt / 116.72h / 13.4 GB | ✓（conversion_stats 2026-12-21）|
| 背景池 segments | `experiments/data/segments/{train,dev,test}.npz` | EN-mirror | ✓ |
| 词表（隔离验证） | `experiments/data/vocab/vocab.json` | core 500 / distractors 1000 / rare_pool 4859；blocks train 300 / gate 100 / e2e 100 | ✓ WS1 Phase 0 验证 0 overlap |
| 插入集 | `experiments/data/inserted/` | train 3000 / gate 1800 / e2e_pos 400 / e2e_anti 300 | ✓（本夜复验计数一致）|

## 2. 中文侧（AISHELL-1）— 已完成，全部实测数字

### 2.1 数据可用性确认（2026-12-22 实测）

- **官方源可用且已下载完成**：OpenSLR-33（`https://www.openslr.org/resources/33/`）server 直连；
  `data_aishell.tgz` = **15,582,913,665 B（14.51 GiB）** + `resource_aishell.tgz`（1,246,920 B）。
  8 路并行 ranged chunk 下载（`scripts/ws3_aishell_download.sh`，逐 chunk 断点续传、自 heal），
  全程 ~55 min（速率 0.8–7 MB/s 波动）；gzip -t + tar listing 验证通过。
- **⚠ 重要发现 — HF 镜像不完整**：`AISHELL/AISHELL-1`（HF）只有 **100/400 speakers**
  （S0002–S0101 tarballs，3.71 GB；HF tree API 2026-12-22 实测）。repo manifest 原指向该镜像
  （`size_gb_verified: 3.72`）——**直接用会静默丢 3/4 数据**。已在 `configs/datasets.yaml`
  aishell1 entry 加 WARNING + 官方大小（14.51 GiB）+ 指向本 prep pipeline。
- **官方 tarball 结构**：`data_aishell.tgz` = `transcript/aishell_transcript_v0.8.txt` +
  **400 个嵌套 per-speaker tar.gz**（`wav/Sxxxx.tar.gz`，HF 镜像 re-host 的正是这些文件）；
  每个 speaker tarball 内为 `<split>/Sxxxx/BAC009SxxxxWxxxx.wav`——**官方 train/dev/test split
  直接编码在目录结构里**（S0002.tar.gz 实测内部路径 `train/S0002/...`；wenet/ESPnet recipe
  同样 grep `wav/train|dev|test`）。嵌套解压后 `data_aishell/wav/{train,dev,test}/Sxxxx/*.wav`。
- **转写格式**：v0.8 = 141,600 行 `<UTT_ID> <空格分隔文本>`（简体，混合字/词 token 带空格）。
  arrow 中 verbatim 保留（`docs/datasets.md` 约定「原样保留」）；**harness 算 CER 前需去空格**
  （热词/jieba 管线内部已做去空格处理）。
- **授权**：OpenSLR「free for academic use」/ HF 标 Apache-2.0——研究用途合规；论文如实标注。

### 2.2 Verify 结果（`data/raw/aishell1/verify_report.json`，全量 141,925 wav 头部扫描）

| Split | wav 数 | speakers | 有转写 | 无转写 wav | 格式 | 实测时长 |
|---|---|---|---|---|---|---|
| train | 120,418 | **340 ✓** | **120,098 ✓（=论文）** | 320 | 16 kHz/mono/16-bit 100% | 151.254 h |
| dev | 14,331 | **40 ✓** | **14,326 ✓（=论文）** | 5 | 同上 | 18.093 h |
| test | 7,176 | **20 ✓** | **7,176 ✓（=论文）** | 0 | 同上 | 10.030 h |
| 合计 | **141,925** | 400 | 141,600（转写 0 孤儿 ✓）| 325 | 0 header errors | 179.38 h |

- 论文（arXiv:1709.05522）utterance/speaker 计数**逐 split 精确吻合**；wav 总数 141,925 =
  wenet/ESPnet 社区观察值；325 个无转写 wav（320 train + 5 dev）= 141,925 − 141,600，如实记录。
- 论文 Table 4 的 per-split 时长（150/10/5 h）与实测（151.25/18.09/10.03 h）不一致——
  **以实测为准**（总时长 179.38 h ≈ 论文摘要「178 h」✓）。
- **100% 16 kHz mono 16-bit PCM**——项目标准重采样为 no-op 安全网（convert 实测 resampled=0）。

### 2.3 转换结果（unified HF-arrow，`data/hf/aishell1/`）

- **141,600 rows / 178.97 h / 20,651 MB / 42 arrow shards**（与 EN rare5k 同 schema：
  audio_id/audio_bytes/sampling_rate/text/split/speaker/duration_s/extra；`conversion_stats.json` 齐全）。
- 325 无转写 wav 跳过（计数入 stats）；0 resample；转换 368 s。
- **回读验证通过**：`load_from_disk` 141,600 rows；splits = train 120,098 / dev 14,326 / test 7,176（精确）；
  400 speakers；抽 3 条解码 16 kHz 正常、简体的 v0.8 文本 verbatim。

### 2.4 背景段池（`experiments/data/segments/aishell_<split>.npz(+json)`，EN `stage_segments` 镜像）

| 池 | 保留/候选 | 约束 | 大小 |
|---|---|---|---|
| aishell_train | 3,200 / 58,889 | ≥4.3 s（4 s verifier crops）| 534 MB |
| aishell_dev | 1,500 / — | ≥4.3 s | 252 MB |
| aishell_test | 1,200 / 7,171 | ≤12 s | 180 MB |

seed 12345、npz+json layout 与 EN 完全一致（新名字，不动 EN 池）。VAD：AISHELL utterance 平均
~4.5 s 天然适配 4 s crops，无需额外 VAD 切分（时长过滤即可）。

### 2.5 中文热词表（AFG-Bias AISHELL-1 设定对齐）— 全量完成

**对齐依据（2026-12-22 查证）**：
- AFG-Bias（Interspeech 2026, wu26i，ISCA OA 全文已读）：AISHELL-1 上训练、**SeACo-AISHELL1-NE**
  上评测（Dev 1334 utt/600 hotwords/371 R1；Test 808/400/226）；训练期动态抽 1-2 连续字 span
  作 hotword（2-8 字）；distractor 扫描至 ~1200 candidates。UGPCB（Interspeech 2026）同用 SeACo 协议。
- SeACo-Paraformer（ICASSP 2023）开源两个子集（`github.com/R1ckShi/SeACo-Paraformer`）——
  **已 verbatim 下载**至 `data/raw/seaco_paraformer/` 并拷入 `data/vocabs/seaco_aishell1/{dev,test}/`，
  计数复验 **全 match**（dev 1334/600/371、test 808/400/226）。SeACo 构造 = POS 标注 AISHELL-1
  dev/test 转写得命名实体表。

**构造协议（`scripts/ws3_zh_hotwords.py`，确定性、seed=0）**：
1. **来源 = TRAIN split 转写 only**（120,098 条实测；镜像 EN rare5k 出自 train-clean-100；train-on-test 纪律）。
2. **实体候选（M1，jieba POS）**：nr/ns/nt/nrt、长度 ≥2、纯 CJK、频率排序 → **10,851 个候选**
   （样例质量：中国/北京/上海/世锦赛/特斯拉/孙杨/马拉松/华为…——专名/地名/机构符合预期）。
   jieba 缺失时 graceful fallback 纯 n-gram（M0）并标注。
3. **n-gram 候选池（repo M0 协议）**：`zh_hotword_candidates`（2-4 字、min_freq≥3）→ 3,000 个。
4. **最终表 = 1500 词**（AFG-Bias 500-2000 band 内）：实体优先（频率序）+ n-gram 补足，去重。
5. **Disjoint blocks（EN 镜像 60/20/20）**：train 900 / val 300 / test 300（val↔gate、test↔e2e 角色对应）；
   **pairwise disjoint 断言通过**；distractors 1000（EN 镜像）与热词 **0 overlap 断言通过**。
6. **SeACo overlap 如实测量**（SeACo NE 出自 dev/test 转写、我们出自 train——常见实体 incidental
   overlap 存在，不隐藏）：dev-hotword 43/600、dev-R1 5/371、test-hotword 32/400、test-R1 6/226；
   按我们 blocks 分：train(31 dev/23 test/5 R1)、val(5/6/3)、test(7/3/2)——多为 华为/南京/北京站
   类跨 split 常见实体。**SeACo 对齐 run 直接用 SeACo 原表（其协议）；我们的插入 run 用我们 blocks。**

**输出**：
- `data/vocabs/aishell_hotwords_zh.json` — 权威文件（hotwords + blocks + distractors + stats +
  construction 元数据 + seaco_assets 验证 + overlap）。
- `experiments/data/vocab/vocab_zh.json` — EN `vocab.json` schema 镜像（core 1500/distractors 1000/
  rare_pool 3000/blocks 900-300-300/stats），harness 直接消费。
- `data/vocabs/seaco_aishell1/{dev,test}/{uttid,hotword.txt,r1-hotword.txt,text}` — SeACo 原表。

### 2.6 Smoke test（全量前，真实转写子集 + 合成 wav 树，输出丢弃）

1,771 条真实 train 转写（S0002–S0006）→ 354 NE 候选、n=1500 构建成功、blocks/distractors 隔离 ✓、
SeACo 计数复验 ✓；过程中修复 1 bug（SeACo 文件名 `.txt` 扩展名）。

## 3. 双语 harness 需求清单（S3.3 就绪判定）

| 需求 | EN | ZH | 状态 |
|---|---|---|---|
| ASR 数据（unified arrow） | ✓ rare5k 116.72h | ✓ AISHELL-1 178.97h（`data/hf/aishell1/`）| ✓ |
| 热词 blocks（disjoint） | ✓ vocab.json | ✓ aishell_hotwords_zh.json + vocab_zh.json | ✓ |
| 背景段池 segments npz | ✓ | ✓ aishell_<split>.npz | ✓ |
| SeACo 对齐资产（Tier-2 comparability） | —（EN 无 SeACo）| ✓ seaco_aishell1/{dev,test} | ✓ |
| 插入集（inserted/） | ✓ train/gate/e2e_pos/e2e_anti | ✓ `experiments/data/inserted_zh/`：train 3000 / gate 1800（3 類）/ e2e_pos 400（pool=900）/ e2e_anti 300 / pivot_cal 800（2026-12-23 build，`scripts/build_experiment_data_zh.py`）| ✓（2026-12-23 更新）|
| 中文 TTS voice（插入音频渲染） | ✓ Piper en_US ×4 + holdout | ✓ **voice gap 已補**（2026-12-23）：piper `zh_CN-huayan-medium`（錨，3689 詞）+ edge-tts zh-CN ×4（Xiaoxiao/Yunxi/Yunyang 各 3689 + Yunjian holdout 2689）；`scripts/ws3_zh_tts_render.py`（piper Pool-worker 修復 + edge 多遍退避重试）；**failed_total=0**，cache `experiments/data/tts_cache_zh/`。edge rate-limit 风险以 concurrency=4 + 重试吸收（480/480 endurance probe 先行验证）| ✓（2026-12-23 更新）|
| 冻结 base model（zh） | Whisper-large-v3（已有） | 同（Whisper multilingual 支持 zh）| ✓（harness 侧确认）|
| 中文近错词/同音资产（S3.4 stretch） | nm_map/nm_variants（CMU） | ✓ **nm_map 已建**（2026-12-23，`scripts/ws3_zh_nm.py` + pypinyin 0.56.0 TONE3）：1488/1500 覆蓋（99.2%；train 892/900、val 297/300、test 299/300），`experiments/data/vocab/vocab_zh_nm.json`；S3.4 同音压力集工具就绪未跑 | ✓ nm（S3.4 待跑）|
| 转写空格处理 | —（EN 无空格）| v0.8 转写带空格——**CER 计算前去空格**（harness 注意）| 已记录 |

## 4. 诚实状态 + 风险（最终）

- **下载**：✓ 完成（OpenSLR 直连，非 blocked）；resumable chunked，全程验证（gzip/tar/嵌套解压/计数）。
- **HF 镜像不完整**（100/400 spk）——已绕开 + manifest 加 WARNING；`configs/datasets.yaml` 的
  aishell1 `source: hf_snapshot` 保留原样（改 source 会破坏通用下载路径——本 corpus 走专用脚本）。
- **325 无转写 wav**（320 train + 5 dev）：arrow 中跳过、stats 计数、verify 报告——如实记录。
- **论文 Table 4 时长 vs 实测**：以实测为准（179.38 h 总时长；per-split 见 §2.2）。
- **磁盘**：raw（tarball 15.6G + 解压树 ~20G + arrow 20.6G + segments ~1G）≈ 60 GB；/data 6.3T free，无压力。
  chunks（15.6G 冗余）验证后已清理。
- **GPU**：本任务纯 I/O + CPU，未用 GPU（GPU0 他人使用中；GPU1 WS1/WS4 负载不受影响）。
- **licensing**：OpenSLR-33「free for academic use」/ HF 标 Apache-2.0——研究合规，论文标注。
- **git 协调备注**：server 工作树有并行 subagent 的 dirty 文件（v2_*.sh）——server 侧同步用
  `git fetch + git merge --ff-only origin/main`（勿 rebase 他人未提交工作）。

## 5. 复现命令（server）

```bash
cd ~/PreVer-Bias && git fetch origin && git merge --ff-only origin/main   # 勿 rebase（他人 dirty 文件）
bash scripts/ws3_aishell_download.sh                     # 下载+嵌套解压（可断点续跑；已完成的机器会 skip）
.venv-gpu/bin/python scripts/ws3_aishell_prep.py --stage verify    # ~2 min（141,925 wav 头部扫描）
.venv-gpu/bin/python scripts/ws3_aishell_prep.py --stage convert   # ~6 min（141,600 records → arrow）
.venv-gpu/bin/python scripts/ws3_aishell_prep.py --stage segments  # ~8 min（背景池）
.venv-gpu/bin/python scripts/ws3_zh_hotwords.py                         # ~2 min（热词表 + SeACo 对齐）
```

依赖：`.venv-gpu`（torch/numpy/datasets/soundfile/pypinyin 已有）+ jieba（已装 0.42.1；
`pyproject.toml` 新增 optional extra `zh`；缺失时热词构造 fallback M0 n-gram 并标注）。