# 資料集：下載、轉換、對齊（提案 §6.6.1；docs 快照，source of truth 見下）

**Source of truth**：`configs/datasets.yaml`（manifest）＋ `prever_bias.benchmarks.registry.DATASETS`
（程式碼）＋ `configs/eval_protocol.yaml`（協議）。三者 id 由 unit tests 交叉把關
（`tests/unit/test_datasets_manifest.py`）——**實驗與對手用同一批資料集是機械化保證的，不是口頭承諾。**

## 下載統計（2026-12-21 驗證）

| id | 語言 | 角色 | 來源 | 大小 | 狀態 |
|---|---|---|---|---|---|
| `librispeech_rare5k` | en | 主benchmark | HF `openslr/librispeech_asr`（CC-BY-4.0） | 全庫 **123.68 GB**（已驗證）；子集選取 test-clean/test-other/dev-clean/train-clean-100 ≈ 8 GB | downloadable |
| `contextual_earnings22` | en | 真實域遷移 | HF `revdotcom/earnings22` ＋ GitHub revdotcom/speech-datasets | ~119 h、125 mp3（LFS，下載時實測） | downloadable |
| `aishell1` | zh | 國語主benchmark | HF `AISHELL/AISHELL-1`（官方 org，Apache-2.0）；OpenSLR SLR33 | **3.72 GB**（已驗證） | downloadable |
| `st_cmds` | zh | 國語次要 | OpenSLR **SLR38**（Surfingtech；855 說話人、102600 句、~100–110 h） | 下載時實測 | downloadable |
| `wenespeech_subset` | zh | 大詞表 | HF `wenet-e2e/wenetspeech`；OpenSLR SLR121 | 全庫 **354.10 GB**（已驗證）——**只抓 DEV+TEST cuts** | downloadable |
| `slidespeech` | en* | 長上下文簡報（次要） | OpenSLR **SLR144**（阿里雲 OSS tar；只抓音頻、跳影片） | 下載時實測 | downloadable |
| `keyasrbench` | en | occurrence-KER 協議 | arXiv 2611.10852 | — | **pending_release**（2026-12-21 驗證無公開資料；interim 協議先在 Earnings-22＋自建集實作） |
| `musan_noise` | multi | 魯棒性支援（S2） | OpenSLR **SLR17**（只用 noise 子集） | 下載時實測 | downloadable |
| `zh_homophone_stress` | zh | 同音判別 | 自建（pypinyin over AISHELL 池；無時用自帶 fallback 表） | 本地生成 | selfbuilt |
| `anti_context` | en+zh | false accept | 自建（`data/hotwords.py` 近義生成） | 本地生成 | selfbuilt |
| `noise_rir_aug` | en+zh | 魯棒性（S2） | 自建（確定性合成噪聲＋合成 RIR；MUSAN 可用時切片） | 本地生成 | selfbuilt |

\* SlideSpeech 語言：OpenSLR SLR144 描述為英文；SAP²/LLM-HB 用法暗示可能含 zh/CS——M1 複驗（見 `experiment_conditions.md` 待驗證清單）。

**驗證過的全庫大小合計 = 481.50 GB**（123.68＋3.72＋354.10）；靠子集策略，實際下載量遠小
（評測最小集 ≈ 15–25 GB 量級，含 Earnings-22/ST-CMDS/SlideSpeech/MUSAN-noise，下載時實測）。
小時數一律在轉換時計算（`--verify`），不採信宣傳頁數字。

## 對齊矩陣（dataset ↔ 哪些 SOTA 用它 ↔ 驗證我們哪個主張）

| Dataset | 使用它的基線（registry `baselines_using`） | 凸顯我們 work 的哪個主張 |
|---|---|---|
| LibriSpeech＋Rare5k | cbias 統一評測（NGPU-LM/KMP）、Dyn Vocab、SAP²、CTC-WS | 主表 WER/B-WER；Rare5k false-accept 壓力（P3）；RQ2 遷移基線 |
| Contextual Earnings-22 | cbias 統一評測 | RQ2 真實域遷移——cbias 證明排名在此不遷移 |
| AISHELL-1 | AFG-Bias（F1 +5.4）、CBCB、CopyNE、LLM-HB | 國語主表；同音壓力集詞表來源 |
| ST-CMDS | CopyNE | 實體豐富場景對齊（CER/NE-CER） |
| WenetSpeech（DEV+TEST） | Dyn Vocab P&A（-23.49%） | 大詞表短語 WER 對齊 |
| SlideSpeech | SAP²（WER 7.71%、B-WER -41.1%）、LLM-HB | 長上下文簡報場景 |
| KeyASRBench | （協議來源） | occurrence 級 KER（P9）；資料未發布→interim 協議 |
| MUSAN noise | —（無對手做過噪聲評測） | S2：biasing 從無人在噪聲下評（P9 缺口 3）——**我們獨有的凸顯點** |
| 自建三集 | —（Zhao 2019 傳統＋附錄 B） | P-c 同音判別、false-accept 控制、噪聲/遠場——全部與對手集併列回報 |

## HF 格式與統一 schema

所有轉換結果存成 **HuggingFace `datasets` arrow**（`data/hf/<id>/`，任何機器
`Dataset.load_from_disk()` 直接載入，零額外 runtime 依賴）：

```
audio_id       str    deterministic, source-scoped
audio_bytes    bytes  16-bit PCM WAV（mono；soundfile 解碼）
sampling_rate  int    Hz
text           str    參考轉寫（簡體中文原樣保留）
split          str    train/dev/test（依來源慣例）
speaker        str    未知時 ""
duration_s     float
extra          str    JSON（chapter/cut id 等來源 metadata）
```

**刻意不用 `datasets` 的 Audio feature**：其encoder 需要 torchcodec（重、FFmpeg 依賴）；
純 arrow binary 欄位在任何機器都可載入。M1 若必須用 Audio feature 再評估 torchcodec。

## 在別台機器上的操作

```bash
git clone https://github.com/apoman123/PreVer-Bias.git && cd PreVer-Bias
uv sync
uv run python scripts/download_datasets.py --list            # manifest＋統計
uv run python scripts/download_datasets.py --plan            # 下載計劃（含 resume 狀態）
uv run python scripts/download_datasets.py --download        # 全部可下載集（子集策略自動）
uv run python scripts/download_datasets.py --download --ids librispeech_rare5k --max-rows 2000   # 煙霧規模先行
uv run python scripts/download_datasets.py --make-vocabs     # Rare5k / earnings entities / AISHELL 熱詞
uv run python scripts/download_datasets.py --generate-selfbuilt  # 同音壓力集 + anti-context + 噪聲/RIR
uv run python scripts/download_datasets.py --verify          # 驗證 arrow → outputs/dataset_manifest.json
```

特性：resumable（已轉換的 skip，`--force` 重做）、逐 dataset 錯誤隔離、
`--dry-run` 預覽、`--max-rows` 煙霧規模、轉換統計寫 `data/hf/<id>/conversion_stats.json`。

## 詞表構造（--make-vocabs，對齊各對手協議）

- `librispeech_rare5k.json`：Rare5k——train-clean-100 轉寫去掉最常見 5000 詞後的低頻詞
  （Pundak 2018 / Han 2022 譜系，cbias 對齊）；確定性（頻率由高至低、同頻字母序）。
- `earnings_entities.json`：轉寫中非句首大寫專有名詞候選（frequency-ranked）。
- `aishell_hotwords.json`：簡體字元 n-grams（2–4 字、min_freq≥3）候選，對齊 AFG-Bias 500–2000 詞協議；
  M1 換真斷詞/真 G2P。

## 自建資產（--generate-selfbuilt，無網亦可跑）

- `zh_homophone_stress/pairs.json`：pypinyin over AISHELL 字池（無 AISHELL/pypinyin 時用自帶
  13 組 fallback 表，明確標 `source`）；200–500 對、人工確認後進實驗（附錄 B 五步法）。
- `anti_context/near_miss.json`：熱詞 × phoneme ED≤2 近義（`data/hotwords.py`，stub G2P；真 G2P 待 M1）。
- `noise_rir_aug/arrow`：30 條確定性噪聲（white/pink/brown × 10 s）＋ 10 條合成 RIR（seeded）；
  混合由插入管線施加（M1+）。

## 更正日志（2026-12-21）

| 更正 | 依據 |
|---|---|
| ~~LibriSpeech-SEAMLESS~~ → LibriSpeech＋Rare5k（cbias 協議） | survey v3 全文檢索：SEAMLESS 零提及；實際協議是 Rare5k 詞表（Pundak 2018/Han 2022 譜系） |
| SlideSpeech 語言標註 zh_cs → en（待複驗） | OpenSLR SLR144 官方描述為英文音頻語料 |
| KeyASRBench 狀態 → pending_release | arXiv 2611.10852（2026-11）；HF/GitHub 查無公開資料 |
| 新增 st_cmds、musan_noise 兩個 registry entry | CopyNE 對齊需要 ST-CMDS；S2 需要 MUSAN noise |
| LLM-HB 加入基線 registry（tier 3） | survey v3：IS 2026，MER/B-MER/B-CER，AISHELL/SlideSpeech CS 場景 |
| **aishell1 HF 镜像不完整（100/400 speakers）** | HF tree API 2026-12-22 实测：AISHELL/AISHELL-1 仅 S0002–S0101 tarballs（3.71 GB）；官方 OpenSLR-33 data_aishell.tgz = 15,582,913,665 B（400 嵌套 per-speaker tar.gz）。改用 `scripts/ws3_aishell_download.sh` + `ws3_aishell_prep.py`；全量已转换（141,600 rows/178.97h → `data/hf/aishell1/`，2026-12-22） |
| **aishell 热词表升级为 M1（真断词）** | `scripts/ws3_zh_hotwords.py`：jieba POS 專名（nr/ns/nt/nrt）+ M0 n-gram 池 → 1500 词、train 900/val 300/test 300 disjoint blocks + 1000 distractors（断言验证）；SeACo-AISHELL1-NE 原表 verbatim 对齐（`data/vocabs/seaco_aishell1/`）；产物 `data/vocabs/aishell_hotwords_zh.json` + `experiments/data/vocab/vocab_zh.json`（2026-12-22，WS3 S3.2） |