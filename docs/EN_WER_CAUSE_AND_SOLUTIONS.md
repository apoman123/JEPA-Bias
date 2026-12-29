# EN WER 為何比 ZH CER 脆弱——根因與解法

Probe: `experiments/probe_en_zh_wer_cause.py`（CPU，tokenizer + e2e_scores 快取）
Artifact: `outputs/experiments/en_zh_wer_cause_diag.json`
日期：2026-12-29

## 觀察（要解釋的差異）

| | EN（Whisper-large-v3） | ZH（FireRedASR-LLM-L / Qwen2） |
|---|---|---|
| primary α | 2.25 | 3.0 |
| recall | 0.2058 | 0.1933 |
| overall err | WER 0.1397 | CER 0.2666 |
| vs no_gate | ΔWER **+0.0241** | ΔCER **+0.0003** |
| α=4.0 時 | WER 0.3586（Δ +0.2430） | CER 0.2725（Δ +0.0062） |

ZH 用更高的 α 卻幾乎不傷 CER；EN 用較低 α 就傷 WER。不是 gate
（兩軌共用 `injection_lists`：utt gate fire → 注入整個 bias list，
gate_tpr EN 92.1% vs ZH ~79%，差距不足以解釋 80×）。

## 已排除的假設

1. **repetition_penalty**（ZH=3.0、EN 無）：EN α=2.0 時 rep≥2.0
   的 WER 反而 +0.078 更差（0.2181 vs 0.1397）；α=4.0 時改善
   -0.112 但仍 0.246 > 0.20。見 `docs/POLICY_BALANCE_NOTES.md`
   Part 2b。**否證。**
2. **disc-score-scaled α**（per-word 信心縮放）：8 configs 僅 2 個
   在 matched recall 下邊際打穿 uniform frontier（Δ ≤ 0.008），
   其餘更差。**不是有效突破口。**
3. **gate firing 比例**：EN 92.1% vs ZH ~79%，差距 ~13 個百分點，
   不足以解釋 Δ 差距 80×。

## 支持的根因：token 粒度（subword 注入面）

實測（tokenizer only，n=1000 詞）：

| | Whisper BPE（EN） | Qwen2（ZH） |
|---|---|---|
| 每詞平均 token 數 | **5.37** | **1.43** |
| 中位數 | 5.0 | 1.0 |
| 單 token 比例 | 0% | 60.4% |

機制：注入把 +α 加到**每個 bias word 的全部 subword token**。
EN 每個 bias word 平均 5.4 個 subword，100 個 bias word ≈
537 個被 boost 的 token id（去重後仍遠多於 ZH 的 ~143）。
一旦 decoder 進入一個被 boost 的詞，後續每個 subword 也被
boost → 該詞被急著補完並重複產生（runaway completion），
擠掉正確背景詞（U-WER 爆炸）。EN 的 rare5k 詞多為低頻
subword，正常 logit 極低，+α 讓它們在任何位置都突然競爭
激烈 → insertion/substitution。

ZH 熱詞多為單字元 token，本身就是高頻 token，正常情況下
已是高機率候選；+α 對分佈的擾動小得多，且詞長 1-2 token，
沒有「進入後連鎖補完」的放大效應。

次要因素（未隔離驗證）：FireRed 的 Qwen2 LLM 骨幹語言模型
先驗強於 Whisper decoder，logit 擾動較易被吸收；ZH 基座
CER 本身已高（0.2663），但這不影響 Δ 的比較。

## 解法（decode-only，gate 不變）

1. **First-token-only boost**（首選，機制直接對應根因）：
   只 boost 每個 bias word 的**第一個** subword token，進入
   詞後交由聲學/LM 自己補完。預期：保留 recall（詞入口仍被
   吸引），切斷 runaway completion（後續 subword 不再被餵）。
   實作：`build_bias_matrix` 加 `first_token_only` 變體。
   測 α ∈ {2.25, 3.0, 4.0} × first-token-only vs full-subword。
2. **Margin-relative boost**：只在 bias token 的 base logit
   落在當前 top-1 logit 的 Δ 內（詞已 plausible）時加 α，
   否則不加。防止在無關位置劫持解碼。實作：logits_processor
   需先看 base logits 再決定（現 HotwordBiasProcessor 為無條件
   加 bias，需改寫為 margin-aware 變體）。測 Δ ∈ {1.0, 2.0} ×
   α ∈ {3.0, 4.0}。
3. **（已測，次優）top-K 限制**：top-K 5/15/20 × α 2.0/2.5/3.0
   全部低於對應 full-list recall（限制候選數砍掉真詞），
   recall-WER 交換約 1:1，不是突破口。

## 驗收判據

- 若 first-token-only 或 margin-relative 在 matched recall
  （±0.005）下 WER 低於 full-subword α=2.25（0.1397）且
  recall ≥ 0.2058 → 升為新 primary，更新 F.1a。
- 若兩者皆失敗 → 根因維持「token 粒度 + LM 先驗」描述，
  primary 維持 α=2.25，報告誠實記載 EN WER 為注入面固有
  成本（非 gate 缺陷）。
