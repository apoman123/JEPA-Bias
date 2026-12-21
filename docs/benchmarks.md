# Benchmarks 與 SOTA 對比 registry（提案 §6.6）

對應論文提案 v1.2 §6.6。**程式碼是 source of truth**：
`src/prever_bias/benchmarks/registry.py`；本文件與提案 §6.6 只是快照。

## 誠實規則（寫進 code 的，不是口號）

1. **不同論文的數字互不可比**（base model/詞表/指標皆不同，survey 證據 1）。
   registry 的 `reported` 欄僅供定位，unit test 強制每條都帶 ⚠ 標記；
   永不混入我們的結果表。
2. 任何聲稱比較的方法必須在統一 harness 下重跑
   （`eval/cbias_harness.py` + `configs/eval_protocol.yaml`）。
3. **tier ↔ strategy 一致性由 `validate_registry()` 強制**：
   tier 1 ↔ rerun（程式碼公開）、tier 2 ↔ reimplement（開放論文 spec 足夠）、
   tier 3 ↔ cite_only（工業內部/待驗證）。
4. **不編造 link**：`url=None` 表示「M1 驗證」，不是「沒有」。test 強制
   url 要嘛 http(s) 要嘛 None。

## 使用方式

```python
from prever_bias.benchmarks import (
    BASELINES, DATASETS, comparison_plan, tier_summary,
    to_markdown_table, validate_registry,
)

assert validate_registry() == []          # CI 常態檢查（unit test 也有）
tier_summary()                            # {1: n, 2: n, 3: n}
plan = comparison_plan(tiers=(1, 2))      # 統一 harness 重跑/重實作清單
print(to_markdown_table(plan, title="Unified harness"))   # 報表骨架
DATASETS["aishell1"].vocab_protocol       # 詞表構造協議
```

## 資料集（9 個，統一協議）

| id | 名稱 | 語言 | 角色 |
|---|---|---|---|
| `librispeech_seamless` | LibriSpeech-SEAMLESS | en | 主benchmark（Rare Words 500/5k，對齊 cbias） |
| `contextual_earnings22` | Contextual Earnings-22 | en | 真實域遷移（RQ2） |
| `aishell1` | AISHELL-1＋熱詞集 | zh | 國語主benchmark（對齊 AFG-Bias） |
| `slidespeech` | SlideSpeech | zh_cs | 語碼切換（對齊 SAP²） |
| `wenespeech_subset` | WenetSpeech 子集 | zh | 大詞表（對齊 Dyn Vocab） |
| `keyasrbench` | KeyASRBench | en | occurrence 級 KER（P9） |
| `zh_homophone_stress` | 自建中文同音詞壓力集 | zh | 同音判別（附錄 B 五步法） |
| `anti_context` | 自建 anti-context 集 | en+zh | false accept（所有方法同報） |
| `noise_rir_aug` | 自建噪聲/RIR 增廣 | en+zh | 魯棒性 S2（P9 缺口） |

協議約束：固定 base model、固定詞表構造、固定 distractor 取樣種子、固定指標集。

## 基線 registry 摘要

- **Tier 1（rerun，6 條）**：CTC-WS（NeMo）、LM shallow fusion/boosting、
  CTC-Assisted LLM（X-LANCE）、base models（Whisper-large-v3 / Parakeet-CTC-0.6B /
  FireRedASR）。
- **Tier 2（reimplement，5 條）**：AFG-Bias（**最直接對手**，ISCA OA）、CBCB、
  Trie deep biasing＋SF（Le 2021）、動態詞表激活、PRISM。
- **Tier 3（cite_only，20 條）**：NAM+、CALM、GLCLAP＋GRPO、RLBR、DARAG、SAP²、
  OWSM-Biasing、DYNAC、WCTC、串流 CTC-WS、IBM cues、UGPCB、PronCFT、多發音 trie、
  Gong prompt injection、Retrieve-and-Copy、VISH、BR-ASR、EHRA、CopyNE。
  其中 VISH/BR-ASR/EHRA/CopyNE/DARAG/FireRedASR 標 `pending_verification`——
  M1 驗證後據實升降 tier。

完整欄位（venue/year/route/reported/notes）見 registry.py；報表骨架用
`to_markdown_table()` 產生。

## Pre-registration（提案 §6.6.4，開跑前寫死）

| # | 預測 | 證偽時 |
|---|---|---|
| P-a | 統一 harness 下 PreVer-Bias B-WER 改善 ≥ AFG-Bias 重實作 | 如實記錄；觸發 §8 備案 |
| P-b | U-WER 退化 ≤ 0.2 絕對點（NAM+ 對照 OOD +20%） | 同上 |
| P-c | 中文同音壓力集：軟接地 ≥ 對比路線 | 同上（RQ3 結論改寫） |
| P-d | FPR@95% recall 在 N ≤ 5000 前不退化 | 同上 |

runner 的 ledger（`ablations/runner.py`）會把 config hash＋seed 入帳本；
prediction 欄位將来由真實管線一併記錄（M3+）。

## M1 驗證清單（升降 tier 的依據）

- [ ] CTC-Assisted LLM：SLAM-LLM 組織下確切 repo＋授權
- [ ] BR-ASR / EHRA / VISH / CopyNE / DARAG：arXiv 頁＋GitHub＋作者頁三查
- [ ] FireRedASR base：repo＋授權＋中文 tokenizer 可用性
- [ ] Dyn Vocab P&A / PRISM / Trie deep biasing：精確出處 link 複驗
- [ ] 各 ISCA link（wu26i、yang24j、le21）：DOI 解析複驗
- [ ] 驗證結果回寫 `registry.py`（code 是 source of truth，文件隨動）