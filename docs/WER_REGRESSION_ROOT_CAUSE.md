# WER 退化根因分析（EN track, N=100, 3 seeds）

Probe: `experiments/probe_wer_root_cause.py`（CPU-only，純 artifact 拆解）
Artifact: `outputs/experiments/wer_root_cause.json`
日期：2026-12-29

## 結論（先看這裡）

WER 退化**不是 gate 的問題，是注入策略（α）的代價**，且是**所有會 fire
的方法共有的**：

1. **Gate 決策與 α 無關**：α ∈ {1.0, 2.0, 4.0, 8.0} 的 `gate_tpr_true`
   全部 = 0.9208（同一 gate、同一閾值）。WER 隨 α 上升是純注入強度的
   效應，不是 gate 品質。
2. **損傷只發生在 gate fire 的 pos 項**：`anti_background_wer` 在
   α=1.0/2.0/4.0 全部 = 0.0264（與 no_gate 相同）；`pos_background_wer`
   則 0.2402 → 0.2745 → 0.6943 → 4.8079（α=8.0）。gate 不 fire 的 anti
   項完全不受傷。
3. **U-WER 主導 overall WER**：b_wer 隨 α 下降（0.880 → 0.8275 →
   0.8117，熱詞錯誤變少），u_wer 隨 α 爆炸（0.1904 → 0.2311 → 0.7037
   → 5.2341）。熱詞稀少，overall WER ≈ U-WER。
4. **基線的低 WER 是「幾乎不 fire」的假象**：CAR/TCPGen/AFG 的
   Δrecall ≤ +0.0075（recall ≈ no_gate），WER ≈ no_gate 是平凡後果。
   DVPA Δrecall 僅 +0.0508（recall 0.1683）。JEPA α=2.0 Δrecall +0.08。
5. **每單位 recall 的 WER 成本，JEPA α=2.0 與 DVPA 同量級**：
   JEPA α=2.0 cost/recall = 0.30（ΔWER +0.0241 / Δrecall +0.08）；
   DVPA = 0.20（+0.0101 / +0.0508）；always_boost = 1.38；
   v2_core jepa_utt_gate（α=4.0）= 1.30。α=4.0 的差不是方法差，
   是操作點差。

## α 拆解（policy_alpha_results.json，N=100，3 seeds mean）

| α | recall | b_wer | u_wer | pos_bg_wer | anti_bg_wer | overall WER | gate_tpr |
|---|---|---|---|---|---|---|---|
| 1.0 | 0.1425 | 0.8800 | 0.1904 | 0.2402 | 0.0264 | 0.1195 | 0.9208 |
| 2.0 | 0.1975 | 0.8275 | 0.2311 | 0.2745 | 0.0264 | 0.1397 | 0.9208 |
| 4.0 | 0.3042 | 0.8117 | 0.7037 | 0.6943 | 0.0264 | 0.3586 | 0.9208 |
| 8.0 | 0.5308 | 1.6917 | 5.2341 | 4.8079 | 0.0854 | 2.2384 | 0.9208 |

- α=1.0 時 overall WER 0.1195 ≈ no_gate 0.1156（幾乎無損傷），
  recall 已 0.1425 > no_gate 0.1175。
- α=4.0 時 u_wer 0.7037（每 ~2 個背景詞錯 1 個）、pos_bg 0.6943：
  注入的 bias word 在 decode 中過度產生（insertion/substitution），
  擠掉正確背景詞。α=8.0 時 b_wer 也崩（1.6917）——連熱詞本身都
  被 boost 毀掉（重複插入）。
- top-K（α=4.0）：K=10 overall 0.1755 / K=30 0.1903（比 full-list
  0.3586 好，但 recall 也降到 0.2133/0.2258）——限制候選數減少
  損傷，但同時砍掉真詞；不等於更優的 frontier。

## Fired vs unfired（per_item，seed 20261221）

| α | hit（recall=1）pos_wer | miss（recall=0）pos_wer |
|---|---|---|
| 1.0 | 0.5766（n=57） | 0.1777（n=343） |
| 2.0 | 0.7177（n=80） | 0.1804（n=320） |
| 4.0 | 1.6911（n=121） | 0.2634（n=279） |
| 8.0 | 7.0140（n=217） | 2.5257（n=183） |

gate fire 的項目 pos_wer 遠高於未 fire 項目——損傷與注入本身
綁定，而非 gate 選錯項目。miss 項目 pos_wer 隨 α 溫和上升
（0.1777 → 0.2634），表示部分 miss 項 gate 雖未觸發但 bias
word 仍進入 hyp（boost 滲漏到未觸發項），但量級遠小於 hit 項。

## 跨方法 WER 成本（N=100，vs no_gate）

| 方法 | Δrecall | ΔWER | cost/recall | Δu_wer | Δb_wer |
|---|---|---|---|---|---|
| always_boost | +0.2025 | +0.2800 | 1.3827 | +0.6222 | -0.1092 |
| car_word_gate | +0.0050 | +0.0009 | 0.1800 | +0.0024 | -0.0050 |
| car_utt_gate | +0.0025 | +0.0110 | 4.4000 | +0.0191 | -0.0017 |
| jepa_word_gate | +0.0817 | +0.0553 | 0.6769 | +0.1638 | -0.0717 |
| jepa_utt_gate（α=4.0） | +0.1867 | +0.2430 | 1.3016 | +0.5220 | -0.0933 |
| dvpa_conf_gate | +0.0508 | +0.0101 | 0.1988 | +0.0298 | -0.0508 |
| tcpogen_en | +0.0075 | +0.0008 | 0.1067 | +0.0006 | -0.0083 |
| afgbias_en | +0.0025 | -0.0001 | -0.0400 | +0.0003 | -0.0025 |
| **JEPA α=2.0（部署點）** | **+0.0800** | **+0.0241** | **0.3013** | **+0.0494** | **-0.0775** |

JEPA α=2.0 的 Δu_wer（+0.0494）與 DVPA（+0.0298）同量級，
但 Δb_wer（-0.0775）與 Δrecall（+0.08）都更好。低 WER 基線
（CAR/TCPGen/AFG）Δrecall ≈ 0——它們的 WER 好只是因為沒做事。

## 機制解釋（供 reviewer 回應）

logit-fusion 注入在 gate fire 後把 bias word 的 logit 在每個
decode step 抬高 α 倍。Whisper decoder 在 bias word 已被
「餵」進 beam 後，會過度產生它（insertion）或以它取代聲學
相近的正確詞（substitution），並擾動後續 context。損傷幅度
∝ α，且只在 fire 的 pos 項。α=1.0 時幾乎無損傷；α≥4 時
u_wer 爆炸（0.70+）。這是**注入政策的 recall-WER tradeoff
曲線**，不是 gate 判別失敗：gate_tpr 全 α 相同、anti 項
WER 完全平坦。

**限制**：cache 內的 hyps 只有 token 清單（無 refs/metadata），
無法直接量化 insertion vs substitution 的比例；上述機制由
u_wer 爆炸 + b_wer 改善 + pos/anti 分離三項證據推論，未做
逐詞對齊驗證。若 reviewer 追問 ins/sub 拆解，需以 refs
（LibriSpeech test clean）重新對齊 hyps——可作為 follow-up。

## 報告呈現建議

- F.1a 主列維持 α=2.0（WER 0.1397，regression +0.0241）。
- §3 後加 WER 根因拆解表（本文件 α 拆解 + cost/recall 表），
  明確寫「gate 與 α 無關、損傷只在 fired pos 項、基線低 WER
  是不 fire 的假象、JEPA α=2.0 cost/recall 與 DVPA 同量級」。
- §8 caveats 的 Overall-WER 條目補上根因引用（probe artifact）。
