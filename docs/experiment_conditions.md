# 實驗條件對齊（Condition Alignment，提案 §6.6.5）

**rigorous 條款：與對手比較的所有 runs，條件必須與對手的 benchmark 條件逐維一致，
而且這個「一致」是機械化檢查的（CI 檔住），不是文件口頭 agreement。**

## 檔案-map

| 檔案 | 職責 |
|---|---|
| `configs/experiment_conditions.yaml` | 7 個對手條件 profiles（cbias_unified / afg_bias / dyn_vocab / cbcb / sap2 / keyasrbench / llm_hb）＋ our_protocol 偏差規則 |
| `src/jepa_bias/eval/conditions.py` | `load_profiles` / `RunSpec` / `check_alignment` / `check_against_all` / `pending_items` |
| `configs/eval_protocol.yaml` | 統一協議（指標、decoding、distractor 掃描、anti-context、seeds、詞表協議） |
| `tests/unit/test_conditions.py` | 對齊檢查的 unit tests（含「profile 引用的 dataset 必須存在於 registry」） |

## 檢查維度（每維要嘛一致、要嘛明確待驗證，不能默默不同）

1. **Dataset + split**：run 的 dataset 必須在 profile 的 dataset 集合內；profile 釘死的 split 必須吻合。
2. **Base model**：profile 列出的.accept base model 才可比較；base model 全程凍結（`freeze_base_model: true`）。
3. **詞表構造協議**：run 的 vocab_protocol 字串必須與 profile 一致（Rare5k / earnings entities / AFG-Bias 500–2000 詞 / …）。
4. **Distractor 掃描覆蓋**：run 的 N 集合必須覆蓋 profile 的掃描範圍（可延伸、不可縮短）。
5. **指標定義**：profile 要求的每個指標（WER/B-WER/U-WER/anti-context/KER/F1/CER/B-CER/phrase WER/MER…）都必須回報。
6. **解碼模式**：greedy 與 beam **都要報**（cbias 證據：greedy/beam 差距可 >50%，NGPU-LM 的動機）；exact beam width 在待驗證清單。
7. **Seeds**：每 config ≥3（Gate 4）。
8. **Anti-context**：profile 要求時必須回報（Zhao 2019 Convention）。

## 使用方式

```python
from jepa_bias.eval.conditions import RunSpec, check_alignment, load_profiles, pending_items

profiles = load_profiles("configs/experiment_conditions.yaml")
run = RunSpec(
    profile_id="cbias_unified",
    dataset="librispeech_rare5k",
    split="test-clean",
    base_model="whisper-large-v3",
    metrics=("wer", "b_wer", "u_wer", "anti_context"),
    decoding_modes=("greedy", "beam"),
    distractor_ns=(0, 500, 1000, 2000, 5000),
    seeds=3,
    anti_context=True,
    vocab_protocol=profiles["cbias_unified"].vocab_protocol,
)
violations = check_alignment(run, profiles["cbias_unified"])   # [] = 完全對齊
assert not violations, violations                               # CI 同此邏輯
```

## 偏差規則（our_protocol）

- **只允許「宣告的延伸」，不允許「替換」**：
  - distractor 掃描延伸到 N=10000（超出 cbias 的 5000；A12）；
  - 自建壓力集（中文同音、anti-context、噪聲/RIR）**與**對手集併列回報，永不取代；
  - MUSAN 噪聲＋合成 RIR（S2）是新增維度（無對手做過，P9 缺口）。
- 所有偏差進實驗 ledger（config hash＋seed＋dataset manifest 版本；`ablations/runner.py`）。

## 待驗證清單（M1；驗證前受影響的比較降級為 cite-only）

| Profile | 待驗證項 |
|---|---|
| cbias_unified | exact beam widths；Earnings-22 split 慣例；Rare5k tie-breaking 細節 |
| afg_bias | 網域集（finance/medical，如 OSUM）不公開 → Earnings-22 當公開代理（**宣告偏差**）；hotword F1 threshold 慣例 |
| dyn_vocab | ~~exact splits/vocab sizes；phrase WER 定義細節~~ M1 resolved 2026-12-26：Lin et al., Proc. Interspeech 2025 (lin25g; arXiv:2505.23077)；§3.1-3.2 已核實（LS test-clean/other，N∈{100,500,1000}，B-WER/U-WER insertion attribution）|
| cbcb | 級聯 shallow-fusion 強度設定；exact test split |
| sap2 | SlideSpeech 語言組成（OpenSLR 說英文；SAP²/LLM-HB 用法暗示可能 zh/CS）；long-context 段長 |
| keyasrbench | 資料發布狀態（interim：occurrence-KER 在 Earnings-22＋自建集實作） |
| llm_hb | MER normalization 慣例 |

`pending_items(profiles)` 可直接取出这份清單（unit test 覆蓋）。

## 誠實紅線（沿用提案 §6.6.2）

對手自報數字永不進我們的結果表；所有聲稱的比較都是統一 harness 下的重跑數字。