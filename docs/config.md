# 設定檔文件（Config）

三個 YAML：`configs/smoke.yaml`（CI 可跑）、`configs/verifier_base.yaml`（提案 §12/
附錄 D 初始值，GPU 規模）、`configs/eval_protocol.yaml`（評測協議）。

**所有數值都是 starting values，以 val 集校準為準（提案 §12 表頭聲明）。**

## 載入方式

```python
import yaml
from prever_bias.training.train_verifier import VerifierConfig

cfg = yaml.safe_load(open("configs/smoke.yaml", encoding="utf-8"))
vcfg = VerifierConfig.from_dict(cfg)   # section 映射見 docs/config.md#section-映射
```

`VerifierConfig.from_dict` 的 section 優先序（後者覆蓋前者）：

1. 頂層純量 key（`seed` 等，未知 key 忽略）
2. `encoder:` → `d_model/n_layers/n_heads/ffn_mult/patch_frames/n_mels/max_len`
3. `predictor:` → `max_win`、`n_layers`→`pred_n_layers`、`d_hotword`→`d_out`
4. `text_tower:` → `phoneme_dim/char_dim/d_out`
5. `gmm:` → `n_clusters`
6. `training:` → 所有同名 field（最高優先）
7. `frontend:` → `n_mels`

注意：`n_phonemes/n_chars` 由詞表構建後注入（`build_vocab` 的size），不在 YAML 裡。

## smoke.yaml 關鍵值（CI/測試用）

| 鍵 | 值 | 理由 |
|---|---|---|
| `frontend.n_fft/hop/n_mels` | 400 / 160 / 128 | 25 ms / 10 ms 標準前端（附錄 D） |
| `encoder.d_model/n_layers` | 64 / 2 | tiny：CPU 上秒級訓練 |
| `training.steps` | 6 | Gate 0 只驗證機運轉，不驗證收斂 |
| `training.control_windows` | 4 | §12.3 的 K（base 規模为 8） |
| `synthetic_corpus.segment_seconds` | 4.0 | 等長（batch 同長約束） |
| `synthetic_corpus.insertion_rate` | 0.75 | ~75% 語句帶熱詞 |
| `gate.target_fpr` | 0.05 | smoke 用宽 FPR（val 集极小） |
| `gate.min_val_occurrences` | 0 | base 規模應为 5000（§12.4） |

## verifier_base.yaml 重點（提案初始值，待 GPU 跑）

- `encoder`: 12 層 / 768 維（~57M，對齊 GLaS-JEPA）；mask 5–15%、span 10–40 幀
- `predictor`: 8 層 cross-attention（附錄 D 区間 6–12）
- `text_tower`: phoneme 48 維、d'=256、L2 正規化
- `training`: lr 分組 1e-4（predictor/tower）/ 1e-5（encoder）；λm=0.5、margin=0.5；
  anchor 1.0→0.1 前 30% 衰減；bf16；control_windows=8
- `window`: ms_per_phoneme 60–80（中文音節 150–250）、jitter 0.30、stride 0.5
- `data`: 插入時數英 1000h/中 300h、SNR 5–25 dB、速度 0.9–1.1、RIR 30%、
  詞表切分 70/10/20、發聲人 ≥3 且 train/test 保留、cross-TTS test ≥20%、
  挖礦負例混合 0.5
- `fusion.alpha_gate_grid`: {0.1, 0.3, 0.5, 1.0}（val 選定）
- `calibration`: isotonic 優先（≥5000 val occurrences）、Platt 備援、α grid
  {0.005, 0.01, 0.02}
- `eval.max_rtf_overhead`: 1.5（§12.5 延遲目標）

## eval_protocol.yaml

- `metrics`: wer/b_wer/u_wer/anti_context/occurrence_ker/hotword_recall/
  hotword_f1/fpr_at_95tpr/roc_auc/ece/rtf
- `distractor_sweep_n`: [0, 500, 1000, 2000, 5000]（§6.4 掃描協議）
- `anti_context`: Zhao 2019 風格 + phoneme 編輯距離 ≤2 近義
- `datasets`: 英（LibriSpeech-SEAMLESS、Earnings-22）/ 中（AISHELL-1、ST-CMDS、
  同音詞壓力集）
- `base_models`: whisper-large-v3、parakeet-ctc-0.6b、冻結 SpeechLLM
- `seeds_per_config`: 3（Gate 4）
- `reporting`: 強制 U-WER、anti-context、distractor 曲線、occurrence 級（附錄 C）

## 新增設定鍵的規則

1. 先加到 `VerifierConfig` dataclass（附 Google 風格 docstring 更新）。
2. `from_dict` 的 section 映射要對應（不映射的 key 會被忽略——這是刻意設計，
   防止 YAML 拼錯安静生效）。
3. smoke 與 base 兩份都要同步鍵名，值可不同。
4. 在 `docs/config.md`（本檔）記錄理由。